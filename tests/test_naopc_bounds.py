"""The lowest and highest AOPC of any deletion order: exact search and beam search."""

import itertools
import math
import random
from collections.abc import Sequence

import pytest

from news_sentiment.explain.naopc import AopcBounds, aopc, deletion_curve
from news_sentiment.explain.naopc_bounds import MAX_EXACT_WORDS, beam_bounds, exact_bounds


def random_game(n: int, seed: int) -> tuple[float, object]:
    """f(headline without S) drawn at random for every set S: no structure a search can lean
    on, so only a search that really tries the orders finds the bounds."""
    rng = random.Random(seed)
    table = {
        frozenset(s): rng.random()
        for k in range(n + 1)
        for s in itertools.combinations(range(n), k)
    }

    def scores(deleted_sets: Sequence[frozenset[int]]) -> list[float]:
        return [table[s] for s in deleted_sets]

    return table[frozenset()], scores


def brute_force(n: int, full: float, scores: object) -> tuple[float, float]:
    values = [aopc(full, deletion_curve(list(o), scores)) for o in itertools.permutations(range(n))]
    return min(values), max(values)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_exact_search_finds_the_bounds_of_every_order(n: int, seed: int) -> None:
    full, scores = random_game(n, seed)

    found = exact_bounds(n, full, scores)

    assert (found.bounds.lower, found.bounds.upper) == pytest.approx(brute_force(n, full, scores))


@pytest.mark.parametrize("n", [3, 5, 6])
def test_each_search_returns_an_order_that_reaches_its_bound(n: int) -> None:
    full, scores = random_game(n, seed=7)

    for found in (exact_bounds(n, full, scores), beam_bounds(n, full, scores, beam_size=2)):
        assert sorted(found.lower_order) == list(range(n))
        assert aopc(full, deletion_curve(found.lower_order, scores)) == pytest.approx(
            found.bounds.lower
        )
        assert aopc(full, deletion_curve(found.upper_order, scores)) == pytest.approx(
            found.bounds.upper
        )


@pytest.mark.parametrize("seed", range(5))
def test_a_beam_stays_inside_the_exact_bounds(seed: int) -> None:
    """Every order the beam finds is a real order, so it can only fall short of the bounds."""
    full, scores = random_game(7, seed)
    exact = exact_bounds(7, full, scores).bounds

    for beam_size in (1, 2, 5):
        beam = beam_bounds(7, full, scores, beam_size=beam_size).bounds
        assert exact.lower - 1e-12 <= beam.lower <= beam.upper <= exact.upper + 1e-12


@pytest.mark.parametrize("seed", range(3))
def test_a_beam_wide_enough_to_hold_every_set_is_exact(seed: int) -> None:
    """A beam keeps one entry per set of deleted words (the best way to reach it), and with
    room for every set of each size it searches everything."""
    n = 6
    full, scores = random_game(n, seed)

    beam = beam_bounds(n, full, scores, beam_size=math.comb(n, n // 2)).bounds
    exact = exact_bounds(n, full, scores).bounds

    assert (beam.lower, beam.upper) == pytest.approx((exact.lower, exact.upper))


def test_a_wider_beam_finds_what_a_greedy_search_misses() -> None:
    """Deleting word 0 first drops f most, but then nothing else drops it; deleting 1 and 2
    first drops it more over the whole order. Greedy (beam 1) takes 0, a beam of 2 does not."""
    table = {
        frozenset(): 1.0,
        frozenset({0}): 0.5,
        frozenset({1}): 0.6,
        frozenset({2}): 0.9,
        frozenset({0, 1}): 0.5,
        frozenset({0, 2}): 0.5,
        frozenset({1, 2}): 0.0,
        frozenset({0, 1, 2}): 0.0,
    }

    def scores(deleted_sets: Sequence[frozenset[int]]) -> list[float]:
        return [table[s] for s in deleted_sets]

    greedy = beam_bounds(3, 1.0, scores, beam_size=1)
    wider = beam_bounds(3, 1.0, scores, beam_size=2)

    assert greedy.upper_order[0] == 0
    assert wider.upper_order == (1, 2, 0)
    assert wider.bounds.upper > greedy.bounds.upper
    assert wider.bounds.upper == pytest.approx(exact_bounds(3, 1.0, scores).bounds.upper)


def test_the_beam_asks_for_one_batch_per_deletion_step_and_bound() -> None:
    full, scores = random_game(5, seed=3)
    batches: list[int] = []

    def counting(deleted_sets: Sequence[frozenset[int]]) -> list[float]:
        batches.append(len(deleted_sets))
        return scores(deleted_sets)  # type: ignore[operator]

    beam_bounds(5, full, counting, beam_size=3)

    assert len(batches) == 2 * 5


def test_the_exact_search_refuses_long_headlines() -> None:
    """2^N sets: the exact search is for the check on short headlines only."""
    full, scores = random_game(3, seed=0)
    with pytest.raises(ValueError, match="exact"):
        exact_bounds(MAX_EXACT_WORDS + 1, full, scores)


def test_bounds_can_take_in_orders_found_elsewhere() -> None:
    """Any order's AOPC is a real value, so the bounds widen to cover it."""
    bounds = AopcBounds(lower=0.2, upper=0.6)

    assert bounds.including([0.3, 0.5]) == bounds
    assert bounds.including([0.1, 0.7]) == AopcBounds(lower=0.1, upper=0.7)
