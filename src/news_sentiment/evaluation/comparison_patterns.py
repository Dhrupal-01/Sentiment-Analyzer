"""A frozen rule that sorts figure comparisons by whether a word gives the direction.

A sentence is a comparison when it holds at least two figures (a number with a currency or a
unit) and a comparison marker ("compared with", "vs", "a year ago", "YoY", or "from" followed
by a figure). A comparison then falls in one group, checked in this order:

1. ``direction_word``: a word gives the direction ("rose", "fell", "widened", "zooms").
2. ``sign_contrast``: a loss word and a profit word, so a loss is set against a profit.
3. ``number_only``: the reader must compare the figures to know the direction.

Every other sentence is ``not_a_comparison``. The rule names no sentence: it is word lists
and the patterns built from them (ADR-045). It was written after seeing the fine-tuned
model's errors on the Financial PhraseBank test split, so on that split it is a description,
not a test.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from typing import Any

NUMBER_ONLY = "number_only"
DIRECTION_WORD = "direction_word"
SIGN_CONTRAST = "sign_contrast"
NOT_A_COMPARISON = "not_a_comparison"
GROUPS = (NUMBER_ONLY, DIRECTION_WORD, SIGN_CONTRAST, NOT_A_COMPARISON)

COMPARISON_MARKERS = (
    "compared to",
    "compared with",
    "as compared",
    "in comparison",
    "versus",
    "vs",
    "v/s",
    "year ago",
    "year-ago",
    "year earlier",
    "year-earlier",
    "last year",
    "previous year",
    "prior year",
    "preceding year",
    "the year before",
    "same period",
    "same quarter",
    "corresponding period",
    "corresponding quarter",
    "year-on-year",
    "year on year",
    "y-o-y",
    "yoy",
    "quarter-on-quarter",
    "quarter on quarter",
    "q-o-q",
    "qoq",
    "sequentially",
    "previous quarter",
    "preceding quarter",
    "last quarter",
)
DIRECTION_WORDS = (
    "rise", "rises", "rose", "risen", "rising",
    "fall", "falls", "fell", "fallen", "falling",
    "up", "down", "higher", "lower", "above", "below",
    "increase", "increases", "increased", "increasing",
    "decrease", "decreases", "decreased", "decreasing",
    "grow", "grows", "grew", "grown", "growing", "growth",
    "decline", "declines", "declined", "declining",
    "drop", "drops", "dropped", "dropping",
    "jump", "jumps", "jumped",
    "improve", "improves", "improved", "improvement",
    "widen", "widens", "widened",
    "narrow", "narrows", "narrowed",
    "swing", "swings", "swung",
    "slip", "slips", "slipped",
    "halve", "halves", "halved",
    "double", "doubles", "doubled",
    "triple", "triples", "tripled",
    "surge", "surges", "surged",
    "plunge", "plunges", "plunged",
    "climb", "climbs", "climbed",
    "soar", "soars", "soared",
    "gain", "gains", "gained",
    "zoom", "zooms", "zoomed",
    "slump", "slumps", "slumped",
    "tank", "tanks", "tanked",
    "rally", "rallies", "rallied",
    "dip", "dips", "dipped",
    "slide", "slides", "slid",
    "tumble", "tumbles", "tumbled",
    "plummet", "plummets", "plummeted",
    "sink", "sinks", "sank",
    "shrink", "shrinks", "shrank", "shrunk",
    "spike", "spikes", "spiked",
    "skyrocket", "skyrockets", "skyrocketed",
    "crash", "crashes", "crashed",
    "rebound", "rebounds", "rebounded",
    "recover", "recovers", "recovered",
    "expand", "expands", "expanded",
    "shed", "sheds",
    "hike", "hikes", "hiked",
    "ease", "eases", "eased",
)  # fmt: skip
CURRENCIES = ("eur", "euro", "euros", "usd", "us$", "$", "€", "£", "₹", "rs", "rs.", "inr")
UNITS = (
    "mn",
    "mln",
    "million",
    "millions",
    "bn",
    "billion",
    "billions",
    "crore",
    "crores",
    "cr",
    "lakh",
    "lakhs",
    "%",
    "percent",
    "per cent",
    "pct",
    "eur",
    "euro",
    "euros",
    "usd",
    "cent",
    "cents",
    "bps",
    "basis points",
    "points",
    "pts",
)
LOSS_WORDS = ("loss", "losses", "deficit")
PROFIT_WORDS = (
    "profit",
    "profits",
    "income",
    "earnings",
    "ebit",
    "ebitda",
    "eps",
    "pat",
    "pbt",
    "surplus",
)

MIN_NUMBER_ONLY = 30
N_RESAMPLES = 10_000
SEED = 42
CONFIDENCE_LEVEL = 0.95


def _alternation(words: Sequence[str]) -> str:
    """Longest first, so "per cent" wins over "per"; a space matches any run of spaces."""
    return "|".join(
        re.escape(w).replace(r"\ ", r"\s+") for w in sorted(words, key=len, reverse=True)
    )


def _word_pattern(words: Sequence[str]) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-])(?:{_alternation(words)})(?![\w-])", re.IGNORECASE)


_NUMBER = r"\d[\d,]*(?:\s?\.\d+)?"
_FIGURE = (
    rf"(?<![a-z])(?:{_alternation(CURRENCIES)})\s*\(?\)?\s*{_NUMBER}"
    rf"|{_NUMBER}\s*(?:{_alternation(UNITS)})(?![a-z])"
)
FIGURE = re.compile(_FIGURE, re.IGNORECASE)
COMPARISON = _word_pattern(COMPARISON_MARKERS)
FROM_FIGURE = re.compile(rf"\bfrom\s+(?:\S+\s+){{0,4}}?(?:{_FIGURE})", re.IGNORECASE)
DIRECTION = _word_pattern(DIRECTION_WORDS)
LOSS = _word_pattern(LOSS_WORDS)
PROFIT = _word_pattern(PROFIT_WORDS)


def rule() -> dict[str, Any]:
    """The rule as data, for the report: what it checks and every word list it uses."""
    return {
        "comparison": (
            "at least two figures (a number with a currency or a unit) and a comparison "
            "marker, or the word 'from' with a figure within the next four words"
        ),
        "groups_in_order": [
            f"{DIRECTION_WORD}: a direction word",
            f"{SIGN_CONTRAST}: a loss word and a profit word",
            f"{NUMBER_ONLY}: neither",
        ],
        "word_lists": {
            "comparison_markers": list(COMPARISON_MARKERS),
            "direction_words": list(DIRECTION_WORDS),
            "currencies": list(CURRENCIES),
            "units": list(UNITS),
            "loss_words": list(LOSS_WORDS),
            "profit_words": list(PROFIT_WORDS),
        },
    }


def classify(text: str) -> str | None:
    """The comparison group of a sentence, or None when it is not a comparison."""
    if len(FIGURE.findall(text)) < 2:
        return None
    if not (COMPARISON.search(text) or FROM_FIGURE.search(text)):
        return None
    if DIRECTION.search(text):
        return DIRECTION_WORD
    if LOSS.search(text) and PROFIT.search(text):
        return SIGN_CONTRAST
    return NUMBER_ONLY


def _is_swap(gold: str, predicted: str) -> bool:
    return {gold, predicted} == {"positive", "negative"}


def error_rate_difference_ci(
    errors_a: Sequence[int],
    errors_b: Sequence[int],
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
    confidence_level: float = CONFIDENCE_LEVEL,
) -> tuple[float, list[float]]:
    """Error rate of A minus that of B, with a percentile bootstrap CI.

    A and B are different sentences, so each group is resampled on its own.
    """
    rng = random.Random(seed)
    n_a, n_b = len(errors_a), len(errors_b)
    diffs = sorted(
        sum(rng.choices(errors_a, k=n_a)) / n_a - sum(rng.choices(errors_b, k=n_b)) / n_b
        for _ in range(n_resamples)
    )
    alpha = (1.0 - confidence_level) / 2.0
    low = diffs[int(alpha * n_resamples)]
    high = diffs[max(0, min(int((1.0 - alpha) * n_resamples) - 1, n_resamples - 1))]
    return sum(errors_a) / n_a - sum(errors_b) / n_b, [low, high]


def analyze(
    item_ids: Sequence[int],
    texts: Sequence[str],
    gold: Sequence[str],
    predicted: Sequence[str],
    min_number_only: int = MIN_NUMBER_ONLY,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Group every sentence, count each group's errors, and run the ADR-045 test."""
    if not len(item_ids) == len(texts) == len(gold) == len(predicted):
        raise ValueError("item_ids, texts, gold and predicted must have the same length")

    groups: dict[str, dict[str, Any]] = {
        name: {"item_ids": [], "error_ids": [], "positive_negative_swaps": 0} for name in GROUPS
    }
    errors: list[dict[str, Any]] = []
    indicators: dict[str, list[int]] = {name: [] for name in GROUPS}
    for item_id, text, g, p in zip(item_ids, texts, gold, predicted, strict=True):
        group = classify(text) or NOT_A_COMPARISON
        entry = groups[group]
        entry["item_ids"].append(item_id)
        indicators[group].append(int(g != p))
        if g != p:
            swap = _is_swap(g, p)
            entry["error_ids"].append(item_id)
            entry["positive_negative_swaps"] += int(swap)
            errors.append(
                {
                    "item_id": item_id,
                    "gold": g,
                    "predicted": p,
                    "group": group,
                    "positive_negative_swap": swap,
                }
            )
    for entry in groups.values():
        count, n_errors = len(entry["item_ids"]), len(entry["error_ids"])
        entry["count"] = count
        entry["errors"] = n_errors
        entry["error_rate"] = n_errors / count if count else None

    n_number_only, n_direction = len(indicators[NUMBER_ONLY]), len(indicators[DIRECTION_WORD])
    test: dict[str, Any] = {
        "compares": f"{NUMBER_ONLY} error rate minus {DIRECTION_WORD} error rate",
        "method": "percentile bootstrap, each group resampled on its own",
        "confidence_level": CONFIDENCE_LEVEL,
        "resamples": n_resamples,
        "seed": seed,
        "min_number_only": min_number_only,
        "claim_allowed": False,
        "difference": None,
        "ci_95": None,
    }
    if n_number_only < min_number_only:
        test["reason"] = (
            f"{n_number_only} {NUMBER_ONLY} comparisons, fewer than {min_number_only}: "
            "counts are reported and no claim is made"
        )
    elif n_direction == 0:
        test["reason"] = f"no {DIRECTION_WORD} comparisons to compare with"
    else:
        difference, ci = error_rate_difference_ci(
            indicators[NUMBER_ONLY], indicators[DIRECTION_WORD], n_resamples, seed
        )
        test.update(claim_allowed=True, difference=difference, ci_95=ci, reason="")

    return {
        "sample_size": len(item_ids),
        "errors": {
            "total": len(errors),
            "positive_negative_swaps": sum(e["positive_negative_swap"] for e in errors),
            "outside_number_only": sum(e["group"] != NUMBER_ONLY for e in errors),
            "items": errors,
        },
        "groups": groups,
        "test": test,
    }
