"""Normalized AOPC (Edin et al., arXiv:2408.08137) at word level, by deletion."""

import itertools
from collections.abc import Sequence

import pytest

from news_sentiment.explain.naopc import (
    AopcBounds,
    DeletionGame,
    aopc,
    comprehensiveness_order,
    deletion_curve,
    normalized_aopc,
    sufficiency_order,
)
from news_sentiment.explain.target import target_scorer
from news_sentiment.models.base import Prediction, SentimentModel

# An additive game on 3 words: deleting word i takes WEIGHTS[i] off f, which is 1.0 for the
# whole text. f(x without S) = 1 - sum(WEIGHTS[i] for i in S).
WEIGHTS = (0.5, 0.3, 0.2)


def additive(deleted_sets: Sequence[frozenset[int]]) -> list[float]:
    return [1.0 - sum(WEIGHTS[i] for i in s) for s in deleted_sets]


def test_aopc_is_the_mean_drop_over_every_deletion_step() -> None:
    """Order (0, 1, 2): f falls to 0.5, 0.2, 0.0, so the drops are 0.5, 0.8, 1.0."""
    curve = deletion_curve([0, 1, 2], additive)

    assert curve == pytest.approx([0.5, 0.2, 0.0])
    assert aopc(1.0, curve) == pytest.approx((0.5 + 0.8 + 1.0) / 3)


def test_the_drop_is_signed() -> None:
    """A deletion that raises f counts against the order (Edin et al., eq. 1): no abs()."""
    assert aopc(0.5, [0.9, 0.0]) == pytest.approx(((0.5 - 0.9) + 0.5) / 2)


def test_comprehensiveness_deletes_the_highest_signed_weight_first() -> None:
    """Signed, not absolute: -0.9 argues against the label, so it goes last."""
    assert comprehensiveness_order([0.1, -0.9, 0.4]) == [2, 0, 1]


def test_sufficiency_deletes_the_lowest_signed_weight_first() -> None:
    assert sufficiency_order([0.1, -0.9, 0.4]) == [1, 0, 2]


def test_ties_are_broken_by_word_position() -> None:
    assert comprehensiveness_order([0.2, 0.5, 0.2, 0.5]) == [1, 3, 0, 2]
    assert sufficiency_order([0.2, 0.5, 0.2, 0.5]) == [0, 2, 1, 3]


def _orders_aopc(n: int, scores: object, full: float) -> list[float]:
    return [aopc(full, deletion_curve(list(o), scores)) for o in itertools.permutations(range(n))]


def test_normalized_aopc_puts_the_worst_order_at_0_and_the_best_at_1() -> None:
    values = _orders_aopc(3, additive, 1.0)
    bounds = AopcBounds(lower=min(values), upper=max(values))

    best = aopc(1.0, deletion_curve([0, 1, 2], additive))
    worst = aopc(1.0, deletion_curve([2, 1, 0], additive))
    middle = aopc(1.0, deletion_curve([1, 0, 2], additive))

    assert normalized_aopc(best, bounds) == pytest.approx(1.0)
    assert normalized_aopc(worst, bounds) == pytest.approx(0.0)
    # (0.7 - 17/30) / (23/30 - 17/30): drops 0.3, 0.8, 1.0 against the bounds' 0.2 range
    assert normalized_aopc(middle, bounds) == pytest.approx((2.1 / 3 - 1.7 / 3) / (0.6 / 3))


def test_normalization_removes_the_model_confidence() -> None:
    """The point of normalizing: a model whose f is a*f + b (a > 0), say a more confident one,
    gets other raw AOPCs but the same normalized ones."""

    def scaled(deleted_sets: Sequence[frozenset[int]]) -> list[float]:
        return [0.25 * v + 0.6 for v in additive(deleted_sets)]

    raw = _orders_aopc(3, additive, 1.0)
    other = _orders_aopc(3, scaled, 0.25 + 0.6)
    b_raw = AopcBounds(lower=min(raw), upper=max(raw))
    b_other = AopcBounds(lower=min(other), upper=max(other))

    assert raw != pytest.approx(other)
    assert [normalized_aopc(v, b_raw) for v in raw] == pytest.approx(
        [normalized_aopc(v, b_other) for v in other]
    )


def test_equal_bounds_give_no_value() -> None:
    """A one-word headline has one order, so its bounds are equal and it is left out."""
    assert normalized_aopc(0.3, AopcBounds(lower=0.3, upper=0.3)) is None
    assert normalized_aopc(0.3, AopcBounds(lower=0.3, upper=0.3 + 1e-15)) is None


@pytest.mark.parametrize("value", [0.1, 0.6])
def test_a_value_outside_its_bounds_is_refused_not_clipped(value: float) -> None:
    """Every order's AOPC lies within the bounds, so a value outside them means the bounds
    are wrong; a score outside [0, 1] is never returned."""
    with pytest.raises(ValueError, match="outside its bounds"):
        normalized_aopc(value, AopcBounds(lower=0.2, upper=0.5))


def test_bounds_must_be_ordered() -> None:
    with pytest.raises(ValueError, match="lower"):
        AopcBounds(lower=0.5, upper=0.4)


class _WordModel(SentimentModel):
    """P(positive) is 0.8 if "up" is in the text, else 0.3; records every text it scores."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    @property
    def name(self) -> str:
        return "words"

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        self.seen.extend(texts)
        out = []
        for t in texts:
            pos = 0.8 if "up" in t.split() else 0.3
            out.append(
                Prediction(
                    label="positive" if pos > 0.5 else "neutral",
                    score=pos - 0.1,
                    probabilities={"positive": pos, "neutral": 0.9 - pos, "negative": 0.1},
                )
            )
        return out


def test_the_deletion_game_scores_the_text_without_each_set_of_words() -> None:
    model = _WordModel()
    game = DeletionGame("Shares up , again", target_scorer("Shares up , again", model, "predicted"))

    assert game.n_words == 4
    assert game.full_value == pytest.approx(0.8)
    values = game([frozenset({1}), frozenset({0, 2}), frozenset(range(4))])

    assert values == pytest.approx([0.3, 0.8, 0.3])
    # Rebuilt with the one deletion rule (ADR-033); deleting every word leaves ""
    assert model.seen[-3:] == ["Shares , again", "up again", ""]


def test_the_deletion_game_asks_the_model_once_per_text() -> None:
    model = _WordModel()
    game = DeletionGame("up up down", target_scorer("up up down", model, "predicted"))
    asked_before = len(model.seen)

    game([frozenset({0}), frozenset({1}), frozenset({0})])
    game([frozenset({1})])

    # Deleting either "up" leaves the same text, "up down"
    assert model.seen[asked_before:] == ["up down"]
    assert game.texts_scored == 2  # the full text, then "up down"
