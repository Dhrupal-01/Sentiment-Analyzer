"""SHAP explainer: exact-additivity Shapley values with one player per word."""

import logging

from news_sentiment.explain.base import BaseExplainer, Explanation, TokenAttribution
from news_sentiment.explain.tokenizer import (
    TokenSpan,
    normalize_whitespace,
    rebuild_text,
    tokenize_with_spans,
)
from news_sentiment.models.base import SentimentModel

logger = logging.getLogger(__name__)

# Score of the empty coalition: no words, no evidence either way.
EMPTY_TEXT_SCORE = 0.0
ADDITIVITY_TOLERANCE = 1e-6
SHAP_SEED = 42


def _run_word_shap(
    text: str,
    spans: list[TokenSpan],
    model: SentimentModel,
    full_score: float,
) -> list[float] | None:
    """Shapley values of model.score over the words of text, or None if shap is missing.

    The game: each word of tokenize_with_spans(text) is one player. A coalition is a binary
    vector with one entry per word; its value is the model score of
    rebuild_text(text, spans, coalition), and the empty coalition scores EMPTY_TEXT_SCORE.
    shap.explainers.Permutation explains the all-ones vector against an all-zero
    background, so the values sum to score(text) - score(empty) exactly.
    """
    try:
        import numpy as np  # type: ignore[import-not-found,unused-ignore]
        import shap
    except ImportError:
        return None

    n_words = len(spans)
    every_word = set(range(n_words))
    # The two endpoints are fixed: the full text scores exactly full_score.
    scores: dict[str, float] = {"": EMPTY_TEXT_SCORE, text: full_score}

    def coalition_scores(masks: "np.ndarray") -> "np.ndarray":
        texts = [
            rebuild_text(text, spans, {i for i in every_word if row[i] > 0.5}) for row in masks
        ]
        unseen = sorted({t for t in texts if t not in scores})
        if unseen:
            for t, pred in zip(unseen, model.predict(unseen), strict=True):
                scores[t] = pred.score
        return np.array([scores[t] for t in texts], dtype=float)

    explainer = shap.explainers.Permutation(
        coalition_scores, np.zeros((1, n_words)), seed=SHAP_SEED
    )
    result = explainer(np.ones((1, n_words)), max_evals=max(500, 2 * n_words + 1), silent=True)
    values = [float(v) for v in np.asarray(result.values[0]).reshape(-1)]

    expected = full_score - EMPTY_TEXT_SCORE
    if abs(sum(values) - expected) > ADDITIVITY_TOLERANCE:
        raise RuntimeError(
            f"SHAP values sum to {sum(values):.6f}, expected score(text) - score(empty) = "
            f"{expected:.6f}"
        )
    return values


class ShapExplainer(BaseExplainer):
    """SHAP explainer computing Shapley values over the words of the text.

    Uses shap's Permutation explainer over a binary word mask when shap is installed (exact
    additivity: values sum to score(text) - score(empty)). Without shap it falls back to
    leave-one-out occlusion and labels the result as an approximation.
    """

    def explain(self, text: str, model: SentimentModel) -> Explanation:
        """Generate SHAP word attributions explaining the prediction score."""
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
        spans = tokenize_with_spans(clean_text)

        values = _run_word_shap(clean_text, spans, model, full_score)
        if values is not None:
            return Explanation(
                text=text,
                model_name=model.name,
                model_version=model.version,
                method="shap",
                prediction_label=full_pred.label,
                prediction_score=full_score,
                attributions=[
                    TokenAttribution(token=span.token, weight=round(value, 4))
                    for span, value in zip(spans, values, strict=True)
                ],
            )

        logger.warning("shap is not installed; SHAP falls back to occlusion (approximation).")
        every_word = set(range(len(spans)))
        attributions: list[TokenAttribution] = []
        for i, span in enumerate(spans):
            sub = rebuild_text(clean_text, spans, every_word - {i})
            sub_score = model.predict_one(sub).score if sub else EMPTY_TEXT_SCORE
            attributions.append(
                TokenAttribution(token=span.token, weight=round(full_score - sub_score, 4))
            )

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
