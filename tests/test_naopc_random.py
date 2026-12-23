"""The random baseline: 10 random word orders per headline, each with its own seed."""

import pytest

from news_sentiment.explain.naopc import (
    RANDOM_ORDERS,
    AopcBounds,
    aopc,
    deletion_curve,
    normalized_aopc,
    random_baseline,
    random_orders,
)
from tests.test_naopc import additive


def test_each_order_is_a_permutation_with_its_own_seed() -> None:
    orders = random_orders(8, key="sentfin_single_test:25")

    assert len(orders) == RANDOM_ORDERS == 10
    assert all(sorted(o) == list(range(8)) for o in orders)
    assert len({tuple(o) for o in orders}) == 10


def test_the_orders_depend_on_the_headline_only() -> None:
    """Every model sees the same random orders for a headline, so they can be compared."""
    assert random_orders(8, key="a:1") == random_orders(8, key="a:1")
    assert random_orders(8, key="a:1") != random_orders(8, key="a:2")


def test_the_seeds_are_fixed_strings_so_the_orders_never_change() -> None:
    """random.Random seeds a str through SHA-512, so these orders are the same in every
    Python process and on every machine. The value is pinned from the implementation, so a
    change to the seeding shows up here."""
    assert random_orders(5, key="x:1")[0] == random_orders(5, key="x:1", count=1)[0]
    assert random_orders(5, key="x:1", count=1)[0] == [4, 3, 0, 1, 2]


def test_the_baseline_is_the_mean_normalized_score_of_the_orders() -> None:
    """Comprehensiveness deletes each random order front first; sufficiency deletes it back
    first, as rank(-e) would for a random ranking e."""
    bounds = AopcBounds(lower=1.7 / 3, upper=2.3 / 3)
    orders = random_orders(3, key="k:1", count=4)

    comp, suff = random_baseline(orders, 1.0, additive, bounds)

    expected_comp = [
        normalized_aopc(aopc(1.0, deletion_curve(o, additive)), bounds) for o in orders
    ]
    expected_suff = [
        normalized_aopc(aopc(1.0, deletion_curve(o[::-1], additive)), bounds) for o in orders
    ]
    assert comp == pytest.approx(sum(expected_comp) / 4)  # type: ignore[arg-type]
    assert suff == pytest.approx(sum(expected_suff) / 4)  # type: ignore[arg-type]
    assert comp + suff == pytest.approx(1.0)  # additive game: reversing mirrors the curve


def test_the_baseline_has_no_value_when_the_bounds_are_equal() -> None:
    assert random_baseline([[0]], 1.0, additive, AopcBounds(lower=0.5, upper=0.5)) == (None, None)
