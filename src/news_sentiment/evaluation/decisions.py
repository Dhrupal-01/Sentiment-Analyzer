"""Accuracy per company decision, for headlines whose companies may have different labels.

SEntFiN labels each company a headline names, not the headline (ADR-046). A model gives one
label per headline. Each company label is one decision, and the model's label is correct for
the companies that have it. Where the companies disagree ("mixed"), no single label can be
right for all of them, so next to the accuracy stands the ceiling: the share of decisions
that the best single label for each headline gets right. That is the best accuracy any
one-label model could reach on the set.
"""

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

# The "mixed" headlines whose companies include both a positive and a negative label.
POSITIVE_AND_NEGATIVE = "sentfin_mixed_positive_and_negative"


def has_positive_and_negative(entities: dict[str, str]) -> bool:
    """Whether a headline's companies include a positive and a negative label."""
    labels = set(entities.values())
    return "positive" in labels and "negative" in labels


def decision_counts(entities: dict[str, str], predicted: str) -> tuple[int, int, int]:
    """For one headline: decisions the label gets right, the most any one label gets right,
    and the number of decisions."""
    counts = Counter(entities.values())
    return counts[predicted], max(counts.values()), len(entities)


@dataclass(frozen=True)
class DecisionAccuracy:
    """A model's accuracy per company decision on a set, and the one-label ceiling."""

    headlines: int
    decisions: int
    correct: int
    accuracy: float
    ci_low: float
    ci_high: float
    ceiling: float
    n_resamples: int
    seed: int
    confidence_level: float


def decision_accuracy(
    predicted: Sequence[str],
    entities: Sequence[dict[str, str]],
    n_resamples: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> DecisionAccuracy:
    """Accuracy per company decision, with a percentile bootstrap interval.

    The bootstrap resamples whole headlines, so a headline's decisions stay together: they
    share one predicted label and are not independent.
    """
    if len(predicted) != len(entities):
        raise ValueError(f"{len(predicted)} labels for {len(entities)} headlines.")
    if not entities:
        raise ValueError("No headlines to score.")
    counts = [decision_counts(e, p) for e, p in zip(entities, predicted, strict=True)]
    correct = sum(c for c, _, _ in counts)
    best = sum(b for _, b, _ in counts)
    total = sum(t for _, _, t in counts)

    rows = [(c, t) for c, _, t in counts]
    rng = random.Random(seed)
    values = []
    for _ in range(n_resamples):
        sample = rng.choices(rows, k=len(rows))
        values.append(sum(c for c, _ in sample) / sum(t for _, t in sample))
    values.sort()
    alpha = (1.0 - confidence_level) / 2.0
    low = values[int(alpha * n_resamples)]
    high = values[max(0, min(int((1.0 - alpha) * n_resamples) - 1, n_resamples - 1))]

    return DecisionAccuracy(
        headlines=len(entities),
        decisions=total,
        correct=correct,
        accuracy=round(correct / total, 4),
        ci_low=round(low, 4),
        ci_high=round(high, 4),
        ceiling=round(best / total, 4),
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )
