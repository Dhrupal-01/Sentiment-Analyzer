"""The lowest and highest AOPC any deletion order reaches, for one headline and model.

AOPC(order) = f(headline) - (1/N) * sum over k of f(headline without order[:k]), so the
highest AOPC is the order whose chain of deleted sets has the smallest sum of f, and the
lowest the one with the largest. Only the sets along the chain matter, not how each was
reached, which gives two searches:

- exact_bounds: dynamic programming over all 2^N sets of words. Exact, and for short
  headlines only (it scores every subset).
- beam_bounds: Edin et al.'s beam search (arXiv:2408.08137, Algorithm 1), run once per bound.
  Each step extends every kept order by every word not yet deleted, and keeps the beam_size
  best. Two orders that reach the same set have the same future, so only the better one is
  kept: the beam holds beam_size distinct sets. One batch of model calls per step.
"""

import itertools
from dataclasses import dataclass

from news_sentiment.explain.naopc import AopcBounds, SubsetScores

# 2^12 = 4,096 texts per headline and model: the exact search gives the bounds of headlines of
# 12 words or fewer, and the check of the beam on 10 words or fewer (ADR-063).
MAX_EXACT_WORDS = 12


@dataclass(frozen=True)
class BoundSearch:
    """The bounds, and a deletion order that reaches each."""

    bounds: AopcBounds
    lower_order: tuple[int, ...]
    upper_order: tuple[int, ...]


def exact_bounds(n_words: int, full_value: float, scores: SubsetScores) -> BoundSearch:
    """The exact bounds over all n_words! orders, by dynamic programming over word sets.

    For each set S of deleted words, low[S] and high[S] are the smallest and largest sum of
    f along a chain of single deletions from the full headline to S.

    Raises:
        ValueError: if n_words > MAX_EXACT_WORDS.
    """
    if n_words > MAX_EXACT_WORDS:
        raise ValueError(
            f"The exact search scores all 2^N sets of words; {n_words} words is over the "
            f"limit of {MAX_EXACT_WORDS}"
        )
    sets = [
        frozenset(c)
        for k in range(1, n_words + 1)
        for c in itertools.combinations(range(n_words), k)
    ]
    value = dict(zip(sets, scores(sets), strict=True))
    empty: frozenset[int] = frozenset()
    low: dict[frozenset[int], tuple[float, tuple[int, ...]]] = {empty: (0.0, ())}
    high: dict[frozenset[int], tuple[float, tuple[int, ...]]] = {empty: (0.0, ())}
    for s in sets:  # by size, so every s - {i} is done before s
        reach = [(i, s - {i}) for i in sorted(s)]
        low[s] = min((low[p][0] + value[s], low[p][1] + (i,)) for i, p in reach)
        high[s] = max((high[p][0] + value[s], high[p][1] + (i,)) for i, p in reach)
    every = frozenset(range(n_words))
    return _search(n_words, full_value, high[every], low[every])


def beam_bounds(
    n_words: int, full_value: float, scores: SubsetScores, beam_size: int
) -> BoundSearch:
    """Bounds found by a beam search of beam_size, one search per bound.

    Every order it returns is a real order, so the bounds lie inside the exact ones.
    """
    if beam_size < 1:
        raise ValueError(f"beam_size must be at least 1, got {beam_size}")
    lowest = _beam(n_words, scores, beam_size, largest=True)
    highest = _beam(n_words, scores, beam_size, largest=False)
    return _search(n_words, full_value, lowest, highest)


def _beam(
    n_words: int, scores: SubsetScores, beam_size: int, largest: bool
) -> tuple[float, tuple[int, ...]]:
    """The chain with the smallest (or largest) sum of f the beam finds, and its order."""
    sign = -1.0 if largest else 1.0
    beam: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]  # (sum of f so far, order)
    for _ in range(n_words):
        extended = [order + (j,) for _, order in beam for j in range(n_words) if j not in order]
        totals = {order: total for total, order in beam}
        new_sets = list(dict.fromkeys(frozenset(order) for order in extended))
        value = dict(zip(new_sets, scores(new_sets), strict=True))
        best: dict[frozenset[int], tuple[float, tuple[int, ...]]] = {}
        for order in extended:
            reached = frozenset(order)
            candidate = (totals[order[:-1]] + value[reached], order)
            # Ties go to the earliest order, so the search is deterministic.
            if reached not in best or _key(candidate, sign) < _key(best[reached], sign):
                best[reached] = candidate
        beam = sorted(best.values(), key=lambda c: _key(c, sign))[:beam_size]
    return beam[0]


def _key(candidate: tuple[float, tuple[int, ...]], sign: float) -> tuple[float, tuple[int, ...]]:
    return sign * candidate[0], candidate[1]


def _search(
    n_words: int,
    full_value: float,
    largest: tuple[float, tuple[int, ...]],
    smallest: tuple[float, tuple[int, ...]],
) -> BoundSearch:
    """Turn the chains with the largest and smallest sums of f into AOPC bounds."""
    lower = full_value - largest[0] / n_words
    upper = full_value - smallest[0] / n_words
    return BoundSearch(
        bounds=AopcBounds(lower=lower, upper=upper),
        lower_order=largest[1],
        upper_order=smallest[1],
    )
