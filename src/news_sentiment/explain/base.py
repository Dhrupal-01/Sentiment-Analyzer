"""Base dataclasses and interfaces for model explainability and token attributions."""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

from news_sentiment.explain.target import TARGET_SCORE
from news_sentiment.models.base import SentimentModel


@dataclass(frozen=True)
class TokenAttribution:
    """Token-level attribution weight explaining a model's prediction score."""

    token: str
    weight: float

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {"token": self.token, "weight": round(self.weight, 4)}


@dataclass(frozen=True)
class Explanation:
    """Complete feature attribution explanation for a text prediction."""

    text: str
    model_name: str
    model_version: str
    method: str
    prediction_label: str
    prediction_score: float
    attributions: list[TokenAttribution]
    is_approximation: bool = False
    approximation_of: str | None = None
    # What the weights explain (news_sentiment.explain.target): the model's score, or the
    # probability of prediction_label. Not part of to_dict: the API serves score explanations.
    target: str = TARGET_SCORE
    # Integrated Gradients only (ADR-066): F(text) - F(start of the path), and the sum of the
    # weights minus it, the error of the sum over the explainer's steps. Not part of to_dict.
    ig_endpoint_gap: float | None = None
    ig_sum_error: float | None = None

    def top_k(self, k: int = 3, absolute: bool = True) -> list[TokenAttribution]:
        """Extract top-k most influential tokens by weight magnitude."""
        if absolute:
            return sorted(self.attributions, key=lambda a: abs(a.weight), reverse=True)[:k]
        return sorted(self.attributions, key=lambda a: a.weight, reverse=True)[:k]

    def top_k_tokens(self, k: int = 3, absolute: bool = True) -> list[str]:
        """Extract the token strings of the top-k most influential tokens."""
        return [a.token for a in self.top_k(k=k, absolute=absolute)]

    def to_dict(self) -> dict[str, Any]:
        """Convert explanation to JSON-serializable dictionary."""
        return {
            "text": self.text,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "method": self.method,
            "prediction_label": self.prediction_label,
            "prediction_score": round(self.prediction_score, 4),
            "attributions": [asdict(a) for a in self.attributions],
            "top_3_tokens": self.top_k_tokens(k=3),
            "is_approximation": self.is_approximation,
            "approximation_of": self.approximation_of,
        }


class BaseExplainer(ABC):
    """Abstract explainer interface generating token attributions for sentiment models."""

    @abstractmethod
    def explain(self, text: str, model: SentimentModel, target: str = TARGET_SCORE) -> Explanation:
        """Generate token attributions explaining the target ("score" or "predicted").

        Raises:
            ValueError: if target is not one of news_sentiment.explain.target.TARGETS.
        """
        raise NotImplementedError
