"""Integrated Gradients explainer for transformer models (Captum), with an occlusion fallback."""

import logging
from dataclasses import dataclass

from news_sentiment.explain.alignment import align_to_words
from news_sentiment.explain.base import BaseExplainer, Explanation, TokenAttribution
from news_sentiment.explain.tokenizer import normalize_whitespace, rebuild_text, tokenize_with_spans
from news_sentiment.models.base import SentimentModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IGPieceAttributions:
    """Captum Layer IG output, one entry per tokenizer piece (special tokens included)."""

    weights: list[float]
    offsets: list[tuple[int, int]]
    special_mask: list[int]
    convergence_delta: float


def _captum_piece_attributions(
    text: str,
    model: SentimentModel,
    n_steps: int = 50,
) -> IGPieceAttributions | None:
    """Layer Integrated Gradients with Captum, one weight per tokenizer piece.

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

        # Forward function outputting P(positive) - P(negative)
        def forward_func(inputs: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            outputs = hf_model(inputs, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            num_classes = probs.shape[-1]
            if pos_idx < num_classes and neg_idx < num_classes:
                return probs[:, pos_idx] - probs[:, neg_idx]
            if pos_idx < num_classes:
                return probs[:, pos_idx]
            return probs[:, -1]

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
        attributions, delta = lig.attribute(
            inputs=input_ids,
            baselines=baselines,
            additional_forward_args=(attention_mask,),
            n_steps=n_steps,
            return_convergence_delta=True,
        )

        # Sum along embedding dimension
        token_weights = attributions.sum(dim=-1).squeeze(0).detach().cpu().numpy()
        offsets = encoded["offset_mapping"].squeeze(0).tolist()
        special_mask = encoded["special_tokens_mask"].squeeze(0).tolist()
        convergence_delta = float(delta.detach().abs().max())
    except Exception as exc:
        logger.warning("Captum Integrated Gradients failed: %s", exc)
        return None

    return IGPieceAttributions(
        weights=[float(w) for w in token_weights],
        offsets=[(int(start), int(end)) for start, end in offsets],
        special_mask=[int(m) for m in special_mask],
        convergence_delta=convergence_delta,
    )


def _run_captum_ig(
    text: str,
    model: SentimentModel,
    n_steps: int = 50,
) -> list[TokenAttribution] | None:
    """Layer Integrated Gradients with Captum, one weight per word of tokenize_with_spans(text).

    Piece attributions are mapped onto words by character offsets: special tokens (found
    with return_special_tokens_mask) and zero-width pieces are skipped, and the rest go
    through align_to_words.
    """
    ig = _captum_piece_attributions(text, model, n_steps=n_steps)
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
    return [
        TokenAttribution(token=span.token, weight=round(w, 4))
        for span, w in zip(spans, word_weights, strict=True)
    ]


class IntegratedGradientsExplainer(BaseExplainer):
    """Integrated Gradients explainer for sequence classification models.

    Computes Integrated Gradients of the model score with respect to the word embeddings
    using Captum. When Captum, torch, a Hugging Face pipeline or a fast tokenizer is not
    available, it falls back to leave-one-out occlusion and labels the result
    is_approximation=True, approximation_of="occlusion".
    """

    def __init__(self, n_steps: int = 50) -> None:
        self.n_steps = n_steps

    def explain(self, text: str, model: SentimentModel) -> Explanation:
        """Generate Integrated Gradients token attributions."""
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
            )

        full_pred = model.predict_one(clean_text)
        full_score = full_pred.score

        # Try real Captum LayerIntegratedGradients first
        captum_attrs = _run_captum_ig(clean_text, model, n_steps=self.n_steps)
        if captum_attrs is not None and len(captum_attrs) > 0:
            return Explanation(
                text=text,
                model_name=model.name,
                model_version=model.version,
                method="integrated_gradients",
                prediction_label=full_pred.label,
                prediction_score=full_score,
                attributions=captum_attrs,
            )

        # Fallback: leave-one-out occlusion, not a gradient method. Each word's weight is
        # score(text) - score(text without that word), and the result is labelled as such.
        spans = tokenize_with_spans(clean_text)
        if not spans:
            return Explanation(
                text=text,
                model_name=model.name,
                model_version=model.version,
                method="integrated_gradients",
                prediction_label=full_pred.label,
                prediction_score=full_score,
                attributions=[],
                is_approximation=True,
                approximation_of="occlusion",
            )

        attributions: list[TokenAttribution] = []
        every_word = set(range(len(spans)))
        for i, span in enumerate(spans):
            sub = rebuild_text(clean_text, spans, every_word - {i})
            sub_score = model.predict_one(sub).score if sub else 0.0
            diff = round(full_score - sub_score, 4)
            attributions.append(TokenAttribution(token=span.token, weight=diff))

        return Explanation(
            text=text,
            model_name=model.name,
            model_version=model.version,
            method="integrated_gradients",
            prediction_label=full_pred.label,
            prediction_score=full_score,
            attributions=attributions,
            is_approximation=True,
            approximation_of="occlusion",
        )
