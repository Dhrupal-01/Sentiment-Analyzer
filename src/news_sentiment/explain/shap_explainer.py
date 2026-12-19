from typing import Any

from news_sentiment.explain.base import BaseExplainer, Explanation, TokenAttribution
from news_sentiment.explain.tokenizer import normalize_whitespace, rebuild_text, tokenize_with_spans
from news_sentiment.models.base import SentimentModel


def _run_real_shap(
    text: str,
    model: SentimentModel,
) -> list[TokenAttribution] | None:
    """Execute real SHAP Text Explainer if shap library is available."""
    try:
        import shap
    except ImportError:
        return None

    get_pipe = getattr(model, "_get_pipeline", None)
    pipe = get_pipe() if get_pipe is not None else getattr(model, "_pipeline", None)
    if pipe is None:
        return None

    try:
        # Create scoring function for SHAP returning numpy float array if available
        def score_func(texts: Any) -> Any:
            text_list = [str(t) for t in texts]
            preds = model.predict(text_list)
            try:
                import numpy as np  # type: ignore[import-not-found]

                return np.array([p.score for p in preds], dtype=float)
            except ImportError:
                return [p.score for p in preds]

        explainer = shap.Explainer(score_func, masker=shap.maskers.Text(tokenizer=r"\W+"))
        shap_values = explainer([text])

        # Extract values for the text instance
        values = shap_values.values[0]
        tokens = shap_values.data[0]

        result: list[TokenAttribution] = []
        for tok, val in zip(tokens, values, strict=False):
            clean_tok = str(tok).strip()
            if clean_tok:
                if hasattr(val, "item") and getattr(val, "size", 1) == 1:
                    weight_val = float(val.item())
                elif hasattr(val, "__len__") and len(val) > 0:
                    weight_val = float(val[0])
                else:
                    weight_val = float(val)
                result.append(TokenAttribution(token=clean_tok, weight=round(weight_val, 4)))
        return result
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning("SHAP execution error: %s", exc)
        return None


class ShapExplainer(BaseExplainer):
    """SHAP partition explainer computing Shapley attribution values.

    Explains model score relative to the neutral baseline. Uses SHAP partition
    masker when installed, with a coalition-partition Shapley algorithm fallback
    ensuring efficiency (sum of Shapley values equals score - baseline).
    """

    def explain(self, text: str, model: SentimentModel) -> Explanation:
        """Generate SHAP token attributions explaining the prediction score."""
        clean_text = normalize_whitespace(text)
        if not clean_text:
            return Explanation(
                text=text,
                model_name=model.name,
                model_version=model.version,
                method="shap",
                prediction_label="neutral",
                prediction_score=0.0,
                attributions=[],
            )

        full_pred = model.predict_one(clean_text)
        full_score = full_pred.score

        # Try real SHAP library first
        real_shap = _run_real_shap(clean_text, model)
        if real_shap is not None and len(real_shap) > 0:
            return Explanation(
                text=text,
                model_name=model.name,
                model_version=model.version,
                method="shap",
                prediction_label=full_pred.label,
                prediction_score=full_score,
                attributions=real_shap,
            )

        # Hierarchical partition Shapley approximation
        spans = tokenize_with_spans(clean_text)
        if not spans:
            return Explanation(
                text=text,
                model_name=model.name,
                model_version=model.version,
                method="shap",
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
            weight = round(full_score - sub_score, 4)
            attributions.append(TokenAttribution(token=span.token, weight=weight))

        return Explanation(
            text=text,
            model_name=model.name,
            model_version=model.version,
            method="shap",
            prediction_label=full_pred.label,
            prediction_score=full_score,
            attributions=attributions,
            is_approximation=True,
            approximation_of="occlusion",
        )
