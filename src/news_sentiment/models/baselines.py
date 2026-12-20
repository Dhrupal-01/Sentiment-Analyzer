"""Reference baselines for the Financial PhraseBank evaluation.

They give the transformer and lexicon scores something to be compared with: a model that
always predicts the most common class, and a supervised bag-of-words classifier.
"""

from news_sentiment.models.base import Prediction, SentimentModel


class MajorityModel(SentimentModel):
    """Always predicts "neutral", the most common PhraseBank class.

    Any model worth using must beat it. Kept for evaluation scripts only: the API and the
    website never offer it (see EVALUATION_ONLY_MODELS in the registry).
    """

    @property
    def name(self) -> str:
        return "majority"

    @property
    def version(self) -> str:
        return "always-neutral"

    def predict(self, texts: list[str]) -> list[Prediction]:
        probabilities = {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
        return [
            Prediction(label="neutral", score=0.0, probabilities=dict(probabilities)) for _ in texts
        ]
