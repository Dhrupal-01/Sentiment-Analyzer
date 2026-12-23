"""Normalized AOPC (Edin et al., ACL 2025, arXiv:2408.08137) at word level, by deletion.

A headline has N words (tokenize_with_spans). An order deletes them one at a time; after k
deletions the model sees the headline without the first k words of the order (rebuilt with
rebuild_text, the one deletion rule of ADR-033), and after N it sees the empty text. With f
the target of the explanation (news_sentiment.explain.target), Edin et al.'s eq. 1 is

    AOPC(order) = (1/N) * sum over k = 1..N of [ f(headline) - f(headline without order[:k]) ]

- comprehensiveness: the order deletes the most important word first (highest signed weight);
  higher is better.
- sufficiency: the order deletes the least important word first; lower is better.

A raw AOPC depends on the model (a confident model has more probability to lose), so it is
normalized by the lowest and highest AOPC any order reaches for that headline and model:

    normalized = (AOPC - lower) / (upper - lower)

0 is the worst order and 1 the best for comprehensiveness; for sufficiency 0 is the best.
The bounds come from news_sentiment.explain.naopc_bounds.
"""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from news_sentiment.explain.target import TargetScorer
from news_sentiment.explain.tokenizer import rebuild_text, tokenize_with_spans

# f(headline without the words in S), for each set S of word indices, in order.
SubsetScores = Callable[[Sequence[frozenset[int]]], list[float]]

# Bounds closer than this are equal up to float rounding: every order has the same AOPC, so
# the headline says nothing about the explanation and is left out (normalized_aopc -> None).
EQUAL_BOUNDS_TOLERANCE = 1e-9

# The random baseline: this many random orders per headline, each seeded on its own.
RANDOM_ORDERS = 10
RANDOM_SEED = 42


@dataclass(frozen=True)
class AopcBounds:
    """The lowest and highest AOPC of any deletion order, for one headline and model."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if self.lower > self.upper + EQUAL_BOUNDS_TOLERANCE:
            raise ValueError(f"lower bound {self.lower} is above upper bound {self.upper}")

    @property
    def equal(self) -> bool:
        """Whether every order has the same AOPC, up to float rounding."""
        return self.upper - self.lower <= EQUAL_BOUNDS_TOLERANCE

    def including(self, values: Sequence[float]) -> "AopcBounds":
        """The bounds widened to cover the AOPC of other orders found for the same headline.

        Each such AOPC is the value of a real order, so the true bounds cover it too.
        """
        return AopcBounds(lower=min(self.lower, *values), upper=max(self.upper, *values))


def comprehensiveness_order(weights: Sequence[float]) -> list[int]:
    """Word indices, most important first: highest signed weight first, ties by position."""
    return sorted(range(len(weights)), key=lambda i: (-weights[i], i))


def sufficiency_order(weights: Sequence[float]) -> list[int]:
    """Word indices, least important first: lowest signed weight first, ties by position.

    This is rank(-e) of Edin et al.'s eq. 3, not the comprehensiveness order reversed: tied
    words keep their positional order in both.
    """
    return sorted(range(len(weights)), key=lambda i: (weights[i], i))


def deletion_curve(order: Sequence[int], scores: SubsetScores) -> list[float]:
    """f after each deletion step: f(headline without order[:k]) for k = 1..N."""
    prefixes = [frozenset(order[:k]) for k in range(1, len(order) + 1)]
    return scores(prefixes)


def aopc(full_value: float, curve: Sequence[float]) -> float:
    """Edin et al.'s eq. 1: the mean of the signed drops f(headline) - curve[k]."""
    if not curve:
        raise ValueError("AOPC needs at least one deletion step")
    return sum(full_value - value for value in curve) / len(curve)


def normalized_aopc(value: float, bounds: AopcBounds) -> float | None:
    """(value - lower) / (upper - lower), or None when the bounds are equal.

    Raises:
        ValueError: if value lies outside the bounds. Every order's AOPC lies between the
            lowest and the highest, so a value outside them means the bounds are wrong.
    """
    if bounds.equal:
        return None
    if not bounds.lower - EQUAL_BOUNDS_TOLERANCE <= value <= bounds.upper + EQUAL_BOUNDS_TOLERANCE:
        raise ValueError(f"AOPC {value} lies outside its bounds [{bounds.lower}, {bounds.upper}]")
    return (value - bounds.lower) / (bounds.upper - bounds.lower)


def random_orders(n_words: int, key: str, count: int = RANDOM_ORDERS) -> list[list[int]]:
    """count random orders of n_words words, order j seeded with f"{RANDOM_SEED}:{key}:{j}".

    key names the headline (its set and id), so every model is scored on the same random
    orders for it. A str seed goes through SHA-512 in random.Random, so the orders are the
    same in every process and on every machine.
    """
    orders = []
    for j in range(count):
        order = list(range(n_words))
        random.Random(f"{RANDOM_SEED}:{key}:{j}").shuffle(order)
        orders.append(order)
    return orders


def random_baseline(
    orders: Sequence[Sequence[int]],
    full_value: float,
    scores: SubsetScores,
    bounds: AopcBounds,
) -> tuple[float | None, float | None]:
    """Mean normalized comprehensiveness and sufficiency of random orders, or (None, None).

    A random order stands for a random ranking e: comprehensiveness deletes it front first,
    and sufficiency, rank(-e), deletes it back first.
    """
    if bounds.equal:
        return None, None
    comp = [normalized_aopc(aopc(full_value, deletion_curve(o, scores)), bounds) for o in orders]
    suff = [
        normalized_aopc(aopc(full_value, deletion_curve(list(o)[::-1], scores)), bounds)
        for o in orders
    ]
    return _mean(comp), _mean(suff)


def _mean(values: Sequence[float | None]) -> float:
    """The mean of normalized scores, which are never None once the bounds differ."""
    if any(v is None for v in values):
        raise ValueError("a normalized score is missing although the bounds differ")
    return sum(v for v in values if v is not None) / len(values)


class DeletionGame:
    """f(headline without S) for sets S of word indices, each distinct text scored once.

    The full headline's value comes from the scorer; every other text is sent to the model
    in one batch per call, and remembered, so orders that pass through the same text (two
    deletion orders, a beam search, the random baseline) never score it twice.
    """

    def __init__(self, text: str, scorer: TargetScorer) -> None:
        self.text = text
        self.spans = tokenize_with_spans(text)
        self.n_words = len(self.spans)
        self.full_value = scorer.full_value
        self._scorer = scorer
        self._every_word = frozenset(range(self.n_words))
        self._values: dict[str, float] = {
            rebuild_text(text, self.spans, set(self._every_word)): scorer.full_value
        }

    @property
    def texts_scored(self) -> int:
        """Distinct texts whose value the game holds, the full headline included."""
        return len(self._values)

    def text_without(self, deleted: frozenset[int]) -> str:
        """The headline without the words in deleted."""
        return rebuild_text(self.text, self.spans, set(self._every_word - deleted))

    def __call__(self, deleted_sets: Sequence[frozenset[int]]) -> list[float]:
        texts = [self.text_without(s) for s in deleted_sets]
        unseen = list(dict.fromkeys(t for t in texts if t not in self._values))
        if unseen:
            for t, value in zip(unseen, self._scorer.score(unseen), strict=True):
                self._values[t] = value
        return [self._values[t] for t in texts]
