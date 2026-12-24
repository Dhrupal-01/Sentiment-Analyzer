"""Leave-one-out occlusion explainer for lexicon and transformer sentiment models."""

from news_sentiment.explain.base import BaseExplainer, Explanation, TokenAttribution
from news_sentiment.explain.target import TARGET_SCORE, as_weight, check_target, target_scorer
from news_sentiment.explain.tokenizer import normalize_whitespace, rebuild_text, tokenize_with_spans
from news_sentiment.models.base import SentimentModel


class OcclusionExplainer(BaseExplainer):
    """Leave-one-out occlusion explainer.

    Measures attribution as:
        weight_i = f(full text) - f(text without word i)
    where f is the target (news_sentiment.explain.target): the model's score by default, or
    the probability of the label predicted for the full text.

    Faithfully attributes negated phrases (e.g. 'not good') by measuring the score
    shift when the negation particle or modified adjective is occluded.
    """

    def explain(self, text: str, model: SentimentModel, target: str = TARGET_SCORE) -> Explanation:
        """Generate leave-one-out occlusion attributions for the input text."""
        check_target(target)
        clean_text = normalize_whitespace(text)
        if not clean_text:
            return Explanation(
                text=text,
                model_name=model.name,
                model_version=model.version,
                method="occlusion",
                prediction_label="neutral",
                prediction_score=0.0,
                attributions=[],
                target=target,
            )

        scorer = target_scorer(clean_text, model, target)
        spans = tokenize_with_spans(clean_text)

        # One batch: the text without each word in turn (deleting the only word leaves "")
        every_word = set(range(len(spans)))
        occluded = [rebuild_text(clean_text, spans, every_word - {i}) for i in every_word]
        sub_values = scorer.score(occluded)

        attributions = [
            TokenAttribution(token=span.token, weight=as_weight(target, scorer.full_value - sub))
            for span, sub in zip(spans, sub_values, strict=True)
        ]

        return Explanation(
            text=text,
            model_name=model.name,
            model_version=model.version,
            method="occlusion",
            prediction_label=scorer.label,
            prediction_score=scorer.prediction.score,
            attributions=attributions,
            target=target,
        )
