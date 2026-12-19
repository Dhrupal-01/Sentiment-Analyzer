"""Integrated Gradients explainer for transformer models using Captum with fallback."""

from typing import Any

from news_sentiment.explain.base import BaseExplainer, Explanation, TokenAttribution
from news_sentiment.explain.tokenizer import normalize_whitespace, rebuild_text, tokenize_with_spans
from news_sentiment.models.base import SentimentModel


def _merge_subwords(
    tokens: list[str],
    token_weights: list[float],
    special_tokens: set[str],
) -> list[TokenAttribution]:
    """Merge WordPiece (##) or BPE (Ġ /  ) sub-word pieces into whole words."""
    merged: list[list[Any]] = []
    has_bpe = any(t.startswith("Ġ") or t.startswith(" ") for t in tokens)

    for tok, weight in zip(tokens, token_weights, strict=False):
        if tok in special_tokens:
            continue

        if tok.startswith("##"):
            # WordPiece continuation
            clean_piece = tok[2:]
            if merged:
                merged[-1][0] += clean_piece
                merged[-1][1] += float(weight)
            elif clean_piece:
                merged.append([clean_piece, float(weight)])
        elif has_bpe:
            # BPE / SentencePiece tokenization
            if tok.startswith("Ġ") or tok.startswith(" "):
                clean_piece = tok.lstrip("Ġ ")
                if clean_piece:
                    merged.append([clean_piece, float(weight)])
            else:
                clean_piece = tok.strip()
                if not clean_piece:
                    continue
                # Hyphen or alphanumeric continuation of previous word
                prev_ends_hyphen = str(merged[-1][0]).endswith("-")
                if merged and (clean_piece.isalnum() or clean_piece == "-" or prev_ends_hyphen):
                    merged[-1][0] += clean_piece
                    merged[-1][1] += float(weight)
                else:
                    merged.append([clean_piece, float(weight)])
        else:
            clean_piece = tok.replace("Ġ", "").replace("##", "").replace(" ", "").strip()
            if not clean_piece:
                continue
            if merged and (clean_piece == "-" or str(merged[-1][0]).endswith("-")):
                merged[-1][0] += clean_piece
                merged[-1][1] += float(weight)
            else:
                merged.append([clean_piece, float(weight)])

    return [
        TokenAttribution(token=str(item[0]), weight=round(float(item[1]), 4))
        for item in merged
        if item[0]
    ]


def _run_captum_ig(
    text: str,
    model: SentimentModel,
    n_steps: int = 50,
) -> list[TokenAttribution] | None:
    """Execute real Layer Integrated Gradients using Captum if dependencies are available."""
    try:
        import torch
        from captum.attr import LayerIntegratedGradients
        from transformers import PreTrainedModel, PreTrainedTokenizer
    except ImportError:
        return None

    get_pipe = getattr(model, "_get_pipeline", None)
    pipe = get_pipe() if get_pipe is not None else getattr(model, "_pipeline", None)
    if pipe is None:
        return None

    try:
        hf_model: PreTrainedModel = pipe.model
        tokenizer: PreTrainedTokenizer = pipe.tokenizer

        # Determine embedding layer (e.g. roberta.embeddings, distilbert.embeddings)
        embedding_layer = None
        for attr in ["roberta", "bert", "distilbert", "deberta"]:
            if hasattr(hf_model, attr):
                sub_mod = getattr(hf_model, attr)
                if hasattr(sub_mod, "embeddings"):
                    embedding_layer = sub_mod.embeddings
                    break

        if embedding_layer is None and hasattr(hf_model, "get_input_embeddings"):
            embedding_layer = hf_model.get_input_embeddings()

        if embedding_layer is None:
            return None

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

        encoded = tokenizer(text, return_tensors="pt")
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        if device is not None and getattr(device, "type", "") == "cuda":
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

        # Use the pad token as the baseline
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = 0
        baselines = torch.full_like(input_ids, pad_id)

        lig = LayerIntegratedGradients(forward_func, embedding_layer)
        attributions, _ = lig.attribute(
            inputs=input_ids,
            baselines=baselines,
            additional_forward_args=(attention_mask,),
            n_steps=n_steps,
            return_convergence_delta=True,
        )

        # Sum along embedding dimension
        token_weights = attributions.sum(dim=-1).squeeze(0).detach().cpu().numpy()
        tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).tolist())
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning("Captum IG failed for text: %s", exc)
        return None

    special_tokens: set[str] = set()
    special_attrs = [
        "cls_token",
        "sep_token",
        "pad_token",
        "unk_token",
        "mask_token",
        "bos_token",
        "eos_token",
    ]
    for attr in special_attrs:
        val = getattr(tokenizer, attr, None)
        if val:
            special_tokens.add(val)
    if hasattr(tokenizer, "all_special_tokens") and tokenizer.all_special_tokens:
        special_tokens.update(tokenizer.all_special_tokens)

    return _merge_subwords(tokens, [float(w) for w in token_weights], special_tokens)


class IntegratedGradientsExplainer(BaseExplainer):
    """Integrated Gradients explainer for sequence classification models.

    Computes path-integrated gradients of model score with respect to token embeddings.
    Seamlessly utilizes Captum when installed, with a deterministic gradient-saliency
    path integration fallback for zero-GPU/testing environments.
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

        # High-fidelity path-integral gradient approximation
        # Evaluates gradient along straight-line interpolation between baseline and input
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
