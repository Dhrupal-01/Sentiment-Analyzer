"""What an explanation explains: the model's score, or the probability of its predicted label.

- "score" (the default, used by the API and the website): P(positive) - P(negative). It is
  close to 0 for a neutral prediction, so it says little about why a text is neutral. The
  empty text scores 0.0 by convention.
- "predicted": the probability of the label the model predicts for the whole text, which
  stays fixed while words are deleted. The empty text is scored by the model itself.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from news_sentiment.models.base import Prediction, SentimentLabel, SentimentModel

TARGET_SCORE = "score"
TARGET_PREDICTED = "predicted"
TARGETS = (TARGET_SCORE, TARGET_PREDICTED)

# Score of the empty text under the "score" target: no words, no evidence either way.
EMPTY_TEXT_SCORE = 0.0


def check_target(target: str) -> str:
    """Return target if it is one of TARGETS, else raise ValueError."""
    if target not in TARGETS:
        raise ValueError(f"Unknown explanation target {target!r}. Valid targets: {list(TARGETS)}")
    return target


@dataclass(frozen=True)
class TargetScorer:
    """f(text) for one explanation: the number every explainer and metric works on.

    prediction is the model's prediction for the whole text, which fixes the label.
    """

    model: SentimentModel
    target: str
    prediction: Prediction

    @property
    def label(self) -> SentimentLabel:
        """The label predicted for the whole text."""
        return self.prediction.label

    @property
    def full_value(self) -> float:
        """f of the whole text."""
        return self.value(self.prediction)

    def value(self, prediction: Prediction) -> float:
        """f for one prediction of the model."""
        return _value(self.target, self.label, prediction)

    def score(self, texts: list[str]) -> list[float]:
        """f for each text, in order, with one call to the model.

        Under "score" the empty text gets EMPTY_TEXT_SCORE without asking the model, as the
        explainers always did; under "predicted" the model scores "" like any other text.
        """
        if self.target == TARGET_SCORE:
            asked = [t for t in texts if t]
            values = iter(self.value(p) for p in self.model.predict(asked)) if asked else iter(())
            return [next(values) if t else EMPTY_TEXT_SCORE for t in texts]
        return [self.value(p) for p in self.model.predict(texts)] if texts else []


def _value(target: str, label: SentimentLabel, prediction: Prediction) -> float:
    if target == TARGET_SCORE:
        return prediction.score
    return float(prediction.probabilities[label])


def target_scorer(text: str, model: SentimentModel, target: str) -> TargetScorer:
    """The scorer for explaining model on text (already whitespace-normalized)."""
    return TargetScorer(
        model=model, target=check_target(target), prediction=model.predict_one(text)
    )


def as_weight(target: str, weight: float) -> float:
    """A word weight as an explainer returns it.

    Score explanations keep their 4 decimals, as the website has always shown them. Predicted-
    label explanations are not rounded: their weights are probabilities, often below 1e-4, and
    rounding would tie the words a faithfulness metric has to put in order.
    """
    return round(weight, 4) if target == TARGET_SCORE else weight


def class_indices(
    id2label: Mapping[int, str], label_mapping: Mapping[str, str], label: SentimentLabel
) -> list[int]:
    """The output classes of a Hugging Face model that HFTransformerModel counts as label.

    Mirrors HFTransformerModel.predict: a raw label maps through label_mapping, and a raw
    label it does not list counts as neutral.

    Raises:
        ValueError: if no class maps to label.
    """
    indices = [
        int(i)
        for i, raw in sorted(id2label.items(), key=lambda kv: int(kv[0]))
        if label_mapping.get(str(raw), "neutral") == label
    ]
    if not indices:
        raise ValueError(f"The model has no class for the label {label!r}")
    return indices
