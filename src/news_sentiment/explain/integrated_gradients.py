"""Integrated Gradients explainer for transformer models (Captum), with an occlusion fallback."""

import logging
from dataclasses import dataclass

from news_sentiment.explain.alignment import align_to_words
from news_sentiment.explain.base import BaseExplainer, Explanation, TokenAttribution
from news_sentiment.explain.target import (
    TARGET_SCORE,
    as_weight,
    check_target,
    class_indices,
    target_scorer,
)
from news_sentiment.explain.tokenizer import normalize_whitespace, rebuild_text, tokenize_with_spans
from news_sentiment.models.base import SentimentLabel, SentimentModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IGPieceAttributions:
    """Captum Layer IG output, one entry per tokenizer piece (special tokens included).

    endpoint_gap is F(text) - F(start of the path), where the path starts from the
    baseline's word embeddings at the text's own positions, and sum_error is the sum of the
    weights minus endpoint_gap: the error of the sum over n_steps (ADR-066).
    """

    weights: list[float]
    offsets: list[tuple[int, int]]
    special_mask: list[int]
    endpoint_gap: float
    sum_error: float


def _captum_piece_attributions(
    text: str,
    model: SentimentModel,
    n_steps: int = 50,
    target_label: SentimentLabel | None = None,
) -> IGPieceAttributions | None:
    """Layer Integrated Gradients with Captum, one weight per tokenizer piece.

    The output integrated is P(positive) - P(negative) when target_label is None, else the
    probability of target_label: the sum over the classes class_indices maps to it.

    Returns None, and logs why, if Captum, torch or transformers is missing, the model has no
    Hugging Face pipeline (e.g. VADER; logged at DEBUG, as this is expected), the tokenizer is
    not a fast one, or the Captum run itself fails. The explainer then falls back to
    occlusion and labels the result as an approximation.
    """
    try:
        import torch
        from captum.attr import LayerIntegratedGradients
        from transformers import PreTrainedModel, PreTrainedTokenizer
    except ImportError as exc:
        logger.warning("Integrated Gradients needs captum, torch and transformers: %s", exc)
        return None

    get_pipe = getattr(model, "_get_pipeline", None)
    pipe = get_pipe() if get_pipe is not None else getattr(model, "_pipeline", None)
    if pipe is None:
        logger.debug("Model %r has no Hugging Face pipeline; no gradients to integrate", model.name)
        return None

    try:
        hf_model: PreTrainedModel = pipe.model
        tokenizer: PreTrainedTokenizer = pipe.tokenizer
        if not getattr(tokenizer, "is_fast", False):
            logger.warning(
                "Integrated Gradients needs a fast tokenizer for character offsets; "
                "model %r has a slow one",
                model.name,
            )
            return None

        # Attribute to the word (input) embeddings only. RoBERTa computes position ids from
        # the input ids and skips pad tokens, so in the <pad> baseline the special tokens
        # change position (</s> moves forward); at the output of the full embeddings module
        # they would then differ from the input and receive attribution.
        embedding_layer = hf_model.get_input_embeddings()

        # Resolve label indices dynamically from model.config.label2id
        config = getattr(hf_model, "config", None)
        label2id = getattr(config, "label2id", None) or {}
        norm_label2id = {str(k).lower(): int(v) for k, v in label2id.items()}

        pos_idx = norm_label2id.get("positive")
        neg_idx = norm_label2id.get("negative")

        if pos_idx is None or neg_idx is None:
            id2label = getattr(config, "id2label", None) or {}
            for idx, lbl in id2label.items():
                lbl_lower = str(lbl).lower()
                if lbl_lower == "positive" and pos_idx is None:
                    pos_idx = int(idx)
                elif lbl_lower == "negative" and neg_idx is None:
                    neg_idx = int(idx)

        if (pos_idx is None or neg_idx is None) and hasattr(model, "label_mapping"):
            label_map = getattr(model, "label_mapping", {})
            for raw_k, canonical_v in label_map.items():
                if raw_k in label2id:
                    if canonical_v == "positive" and pos_idx is None:
                        pos_idx = int(label2id[raw_k])
                    elif canonical_v == "negative" and neg_idx is None:
                        neg_idx = int(label2id[raw_k])

        if pos_idx is None:
            pos_idx = 2
        if neg_idx is None:
            neg_idx = 0

        # Model device placement
        device = None
        if hasattr(hf_model, "parameters"):
            try:
                device = next(hf_model.parameters()).device
            except Exception:
                device = None

        target_idx: list[int] | None = None
        if target_label is not None:
            id2label = getattr(config, "id2label", None) or {}
            target_idx = class_indices(
                id2label, getattr(model, "label_mapping", None) or {}, target_label
            )

        # The output integrated: P(positive) - P(negative), or P(target_label)
        def output(logits: torch.Tensor) -> torch.Tensor:
            probs = torch.softmax(logits, dim=-1)
            if target_idx is not None:
                return probs[:, target_idx].sum(dim=-1)
            num_classes = probs.shape[-1]
            if pos_idx < num_classes and neg_idx < num_classes:
                return probs[:, pos_idx] - probs[:, neg_idx]
            if pos_idx < num_classes:
                return probs[:, pos_idx]
            return probs[:, -1]

        def forward_func(inputs: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return output(hf_model(inputs, attention_mask=attention_mask).logits)

        encoded = tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        special_tokens = encoded["special_tokens_mask"]
        if device is not None and getattr(device, "type", "") == "cuda":
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            special_tokens = special_tokens.to(device)

        # Baseline: <pad> for every word piece, special tokens (<s>, </s>, [CLS], [SEP])
        # unchanged. Where input and baseline are equal the attribution is exactly zero, so
        # nothing leaks onto special tokens and is then thrown away.
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = 0
        baselines = torch.where(
            special_tokens.bool(), input_ids, torch.full_like(input_ids, pad_id)
        )

        lig = LayerIntegratedGradients(forward_func, embedding_layer)
        attributions = lig.attribute(
            inputs=input_ids,
            baselines=baselines,
            additional_forward_args=(attention_mask,),
            n_steps=n_steps,
        )

        # The two ends of the path the weights integrate along: the text, and the baseline's
        # word embeddings at the text's own positions, as each step of the path runs. Captum's
        # convergence delta scores the baseline from its token ids instead, and RoBERTa then
        # moves the special tokens (see above), so it is not the error of the sum (ADR-066).
        with torch.no_grad():
            at_text = forward_func(input_ids, attention_mask)
            start = hf_model(
                inputs_embeds=embedding_layer(baselines), attention_mask=attention_mask
            )
            endpoint_gap = float((at_text - output(start.logits)).sum())

        # Sum along embedding dimension
        token_weights = attributions.sum(dim=-1).squeeze(0).detach().cpu().numpy()
        offsets = encoded["offset_mapping"].squeeze(0).tolist()
        special_mask = encoded["special_tokens_mask"].squeeze(0).tolist()
        sum_error = float(sum(float(w) for w in token_weights)) - endpoint_gap
    except Exception as exc:
        logger.warning("Captum Integrated Gradients failed: %s", exc)
        return None

    return IGPieceAttributions(
        weights=[float(w) for w in token_weights],
        offsets=[(int(start), int(end)) for start, end in offsets],
        special_mask=[int(m) for m in special_mask],
        endpoint_gap=endpoint_gap,
        sum_error=sum_error,
    )


def _run_captum_ig(
    text: str,
    model: SentimentModel,
    n_steps: int = 50,
    target: str = TARGET_SCORE,
    target_label: SentimentLabel | None = None,
) -> list[TokenAttribution] | None:
    """Layer Integrated Gradients with Captum, one weight per word of tokenize_with_spans(text).

    Piece attributions are mapped onto words by character offsets: special tokens (found
    with return_special_tokens_mask) and zero-width pieces are skipped, and the rest go
    through align_to_words. target_label is the label explained under the "predicted" target.
    """
    found = _captum_ig(text, model, n_steps, target, target_label)
    return None if found is None else found[0]


def _captum_ig(
    text: str,
    model: SentimentModel,
    n_steps: int,
    target: str,
    target_label: SentimentLabel | None,
) -> tuple[list[TokenAttribution], IGPieceAttributions] | None:
    """_run_captum_ig's word weights, with the piece attributions they came from."""
    ig = _captum_piece_attributions(text, model, n_steps=n_steps, target_label=target_label)
    if ig is None:
        return None

    # A piece that cannot be placed on a word is a bug, not a fallback: let it raise.
    pieces = [
        (start, end, weight)
        for (start, end), is_special, weight in zip(
            ig.offsets, ig.special_mask, ig.weights, strict=True
        )
        if not is_special and end > start
    ]
    spans = tokenize_with_spans(text)
    word_weights = align_to_words(spans, pieces)
    attributions = [
        TokenAttribution(token=span.token, weight=as_weight(target, w))
        for span, w in zip(spans, word_weights, strict=True)
    ]
    return attributions, ig


class IntegratedGradientsExplainer(BaseExplainer):
    """Integrated Gradients explainer for sequence classification models.

    Computes Integrated Gradients of the target (the model score, or the probability of the
    predicted label) with respect to the word embeddings using Captum. Captum sums the
    gradients at n_steps points along the path, so the weights approximate the integral; the
    explanation carries the error of that sum against the two ends of the path (ADR-066),
    not Captum's convergence delta. When Captum, torch, a
    Hugging Face pipeline or a fast tokenizer is not available, it falls back to leave-one-out
    occlusion and labels the result is_approximation=True, approximation_of="occlusion".
    """

    def __init__(self, n_steps: int = 50) -> None:
        self.n_steps = n_steps

    def explain(self, text: str, model: SentimentModel, target: str = TARGET_SCORE) -> Explanation:
        """Generate Integrated Gradients token attributions."""
        check_target(target)
        clean_text = normalize_whitespace(text)
        if not clean_text:
            return Explanation(
                text=text,
                model_name=model.name,
                model_version=model.version,
                method="integrated_gradients",
                prediction_label="neutral",
                prediction_score=0.0,
                attributions=[],
                target=target,
            )

        scorer = target_scorer(clean_text, model, target)
        label = scorer.label if target != TARGET_SCORE else None

        # Try real Captum LayerIntegratedGradients first
        found = _captum_ig(clean_text, model, self.n_steps, target, label)
        if found is not None and len(found[0]) > 0:
            captum_attrs, ig = found
            return Explanation(
                text=text,
                model_name=model.name,
                model_version=model.version,
                method="integrated_gradients",
                prediction_label=scorer.label,
                prediction_score=scorer.prediction.score,
                attributions=captum_attrs,
                target=target,
                ig_endpoint_gap=ig.endpoint_gap,
                ig_sum_error=ig.sum_error,
            )

        # Fallback: leave-one-out occlusion, not a gradient method. Each word's weight is
        # f(text) - f(text without that word), and the result is labelled as such.
        spans = tokenize_with_spans(clean_text)
        every_word = set(range(len(spans)))
        sub_values = scorer.score(
            [rebuild_text(clean_text, spans, every_word - {i}) for i in every_word]
        )
        attributions = [
            TokenAttribution(token=span.token, weight=as_weight(target, scorer.full_value - sub))
            for span, sub in zip(spans, sub_values, strict=True)
        ]

        return Explanation(
            text=text,
            model_name=model.name,
            model_version=model.version,
            method="integrated_gradients",
            prediction_label=scorer.label,
            prediction_score=scorer.prediction.score,
            attributions=attributions,
            is_approximation=True,
            approximation_of="occlusion",
            target=target,
        )
