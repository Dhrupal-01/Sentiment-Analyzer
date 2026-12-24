"""SHAP explainer: exact-additivity Shapley values with one player per word."""

import logging

from news_sentiment.explain.base import BaseExplainer, Explanation, TokenAttribution
from news_sentiment.explain.target import (
    TARGET_SCORE,
    TargetScorer,
    as_weight,
    check_target,
    target_scorer,
)
from news_sentiment.explain.tokenizer import (
    TokenSpan,
    normalize_whitespace,
    rebuild_text,
    tokenize_with_spans,
)
from news_sentiment.models.base import SentimentModel

logger = logging.getLogger(__name__)

ADDITIVITY_TOLERANCE = 1e-6
SHAP_SEED = 42


def _run_word_shap(
    text: str,
    spans: list[TokenSpan],
    scorer: TargetScorer,
) -> list[float] | None:
    """Shapley values of the target over the words of text, estimated from sampled
    permutations (an approximation), or None if shap is missing.

    The game: each word of tokenize_with_spans(text) is one player. A coalition is a binary
    vector with one entry per word; its value is scorer.score of
    rebuild_text(text, spans, coalition), the empty coalition included (EMPTY_TEXT_SCORE under
    the "score" target, the model's output for "" under "predicted").
    shap.explainers.Permutation explains the all-ones vector against an all-zero
    background, so the values sum to f(text) - f(empty) exactly. Each value is an estimate:
    within max_evals model calls, shap runs max_evals // (2N + 1) permutations, each forwards
    and backwards, so a longer headline gets fewer.
    """
    try:
        import numpy as np  # type: ignore[import-not-found,unused-ignore]
        import shap
    except ImportError:
        return None

    n_words = len(spans)
    every_word = set(range(n_words))
    # The two endpoints are fixed: the full text scores exactly scorer.full_value.
    (empty_value,) = scorer.score([""])
    scores: dict[str, float] = {"": empty_value, text: scorer.full_value}

    def coalition_scores(masks: "np.ndarray") -> "np.ndarray":
        texts = [
            rebuild_text(text, spans, {i for i in every_word if row[i] > 0.5}) for row in masks
        ]
        unseen = sorted({t for t in texts if t not in scores})
        if unseen:
            for t, value in zip(unseen, scorer.score(unseen), strict=True):
                scores[t] = value
        return np.array([scores[t] for t in texts], dtype=float)

    explainer = shap.explainers.Permutation(
        coalition_scores, np.zeros((1, n_words)), seed=SHAP_SEED
    )
    result = explainer(np.ones((1, n_words)), max_evals=max(500, 2 * n_words + 1), silent=True)
    values = [float(v) for v in np.asarray(result.values[0]).reshape(-1)]

    expected = scorer.full_value - empty_value
    if abs(sum(values) - expected) > ADDITIVITY_TOLERANCE:
        raise RuntimeError(
            f"SHAP values sum to {sum(values):.6f}, expected f(text) - f(empty) = {expected:.6f}"
        )
    return values


class ShapExplainer(BaseExplainer):
    """SHAP explainer estimating Shapley values over the words of the text.

    Uses shap's Permutation explainer over a binary word mask when shap is installed (exact
    additivity: values sum to f(text) - f(empty), where f is the target). Without shap it
    falls back to leave-one-out occlusion and labels the result as an approximation.
    """

    def explain(self, text: str, model: SentimentModel, target: str = TARGET_SCORE) -> Explanation:
        """Generate SHAP word attributions explaining the target."""
        check_target(target)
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
                target=target,
            )

        scorer = target_scorer(clean_text, model, target)
        spans = tokenize_with_spans(clean_text)

        values = _run_word_shap(clean_text, spans, scorer)
        if values is not None:
            return Explanation(
                text=text,
                model_name=model.name,
                model_version=model.version,
                method="shap",
                prediction_label=scorer.label,
                prediction_score=scorer.prediction.score,
                attributions=[
                    TokenAttribution(token=span.token, weight=as_weight(target, value))
                    for span, value in zip(spans, values, strict=True)
                ],
                target=target,
            )

        logger.warning("shap is not installed; SHAP falls back to occlusion (approximation).")
        every_word = set(range(len(spans)))
        sub_values = scorer.score(
            [rebuild_text(clean_text, spans, every_word - {i}) for i in every_word]
        )
        return Explanation(
            text=text,
            model_name=model.name,
            model_version=model.version,
            method="shap",
            prediction_label=scorer.label,
            prediction_score=scorer.prediction.score,
            attributions=[
                TokenAttribution(
                    token=span.token, weight=as_weight(target, scorer.full_value - sub)
                )
                for span, sub in zip(spans, sub_values, strict=True)
            ],
            is_approximation=True,
            approximation_of="occlusion",
            target=target,
        )
