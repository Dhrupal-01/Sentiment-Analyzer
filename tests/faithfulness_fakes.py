"""A fake model for the faithfulness tests, whose true word importances are known."""

from news_sentiment.models.base import Prediction, SentimentModel

EFFECTS = {"up": 0.3, "gain": 0.2, "firm": 0.1}


class AdditiveModel(SentimentModel):
    """P(positive) = 0.1 + the sum of each word's effect: every word acts on its own, so the
    true importance of a word is its effect and nothing else.

    It counts its calls and records every text it scores; fail_on makes it raise on a text,
    as a lost Colab runtime would stop a run.
    """

    def __init__(self, fail_on: str | None = None) -> None:
        self.calls = 0
        self.texts: list[str] = []
        self.fail_on = fail_on

    @property
    def name(self) -> str:
        return "additive"

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        if self.fail_on is not None and self.fail_on in texts:
            raise RuntimeError("runtime disconnected")
        self.calls += 1
        self.texts.extend(texts)
        out = []
        for t in texts:
            pos = 0.1 + sum(EFFECTS.get(w, 0.0) for w in t.split())
            probs = {"positive": pos, "neutral": 0.9 - pos, "negative": 0.1}
            label = max(probs, key=lambda k: probs[k])
            out.append(Prediction(label=label, score=pos - 0.1, probabilities=probs))  # type: ignore[arg-type]
        return out
