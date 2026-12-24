"""Means, intervals and comparisons of normalized AOPC over headlines (ADR-052, ADR-057).

A unit of resampling is a headline. It carries the sum and count of its values: one value
for a single model, or one per model when the four models are averaged, so every resample
draws whole headlines with all their models' values (ADR-052). A headline whose bounds are
equal for a model has no value for it and is left out for that model only.

In a stratified sample (the Financial PhraseBank test split, ADR-057) a mean is the mean of
each stratum weighted by its share of the full split, and each resample draws within each
stratum. Intervals follow metrics.py: random.Random(seed), rng.choices, and the
int(alpha * B) and int((1 - alpha) * B) - 1 order statistics of the sorted resamples.
"""

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from news_sentiment.evaluation.faithfulness import (
    PHRASEBANK_KEY,
    RANDOM,
    SENTFIN_KEY,
    SET_KEYS,
    SHORT_KEY,
)
from news_sentiment.explain.naopc import AopcBounds

SINGLE_RESAMPLES = 1_000  # a single mean, as in ADR-016
COMPARISON_RESAMPLES = 10_000  # a difference, as in ADR-052
SEED = 42
CONFIDENCE = 0.95
BEAM_TOLERANCE = 0.01
METRICS = ("comprehensiveness", "sufficiency")
POOLED = "pooled"
MAIN_METRIC = "comprehensiveness"
MAIN_MODEL = "fine_tuned"
MAIN_METHOD_PAIRS = (
    ("shap", "integrated_gradients"),
    ("occlusion", "integrated_gradients"),
    ("occlusion", "shap"),
)
# Comparisons 4 to 6: fine_tuned, each of these methods, short PhraseBank minus SEntFiN
MAIN_SET_METHODS = ("occlusion", "integrated_gradients", "shap")
# The exploratory model difference: the model trained on SEntFiN minus the one trained on
# the PhraseBank (prediction 3 of ADR-051).
MODEL_PAIR = ("fine_tuned_sentfin", "fine_tuned")
# The share of headlines whose IG sum is off by more than this, relative to F(headline) -
# F(start of the path), is reported per model and set, as exploratory (ADR-066).
IG_ERROR_LIMIT = 0.05

# stratum -> one (sum of values, number of values) per headline
Units = dict[str, list[tuple[float, int]]]
Records = Mapping[str, Mapping[str, Sequence[dict[str, Any]]]]


def units_of(values: Mapping[str, Sequence[Sequence[float]]]) -> Units:
    """Units from each headline's values, leaving out headlines that have none."""
    return {s: [(sum(v), len(v)) for v in headlines if v] for s, headlines in values.items()}


def estimate(units: Units, shares: Mapping[str, float]) -> float | None:
    """The mean of each stratum over all its values, weighted by the stratum's share.

    None if a stratum with a share has no value: the mean of the full set is then unknown.
    """
    total = 0.0
    for stratum, share in shares.items():
        found = units.get(stratum, [])
        count = sum(n for _, n in found)
        if count == 0:
            return None
        total += share * sum(x for x, _ in found) / count
    return total


def _resample(units: Units, rng: random.Random) -> Units:
    return {s: rng.choices(u, k=len(u)) for s, u in units.items()}


def bootstrap_samples(
    statistic: Callable[[random.Random], float | None], resamples: int, seed: int
) -> list[float]:
    """The statistic on `resamples` resamples drawn from one random.Random(seed), sorted."""
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        value = statistic(rng)
        if value is None:  # cannot happen: every stratum resampled keeps its size
            raise ValueError("a resample has a stratum without values")
        samples.append(value)
    return sorted(samples)


def _result(
    mean: float | None, samples: list[float], n: int, headlines: int, resamples: int, seed: int
) -> dict[str, Any]:
    if mean is None or not samples:
        low = high = None
    else:
        alpha = (1.0 - CONFIDENCE) / 2.0
        low = samples[int(alpha * resamples)]
        high = samples[max(0, min(int((1.0 - alpha) * resamples) - 1, resamples - 1))]
    return {
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
        "n": n,
        "headlines": headlines,
        "resamples": resamples,
        "seed": seed,
        "confidence": CONFIDENCE,
    }


def _counts(units: Units) -> tuple[int, int]:
    return sum(n for u in units.values() for _, n in u), sum(len(u) for u in units.values())


def interval(
    units: Units, shares: Mapping[str, float], resamples: int = SINGLE_RESAMPLES, seed: int = SEED
) -> dict[str, Any]:
    """A mean with its bootstrap interval, resampling headlines within each stratum."""
    mean = estimate(units, shares)
    samples = (
        []
        if mean is None
        else bootstrap_samples(lambda rng: estimate(_resample(units, rng), shares), resamples, seed)
    )
    return _result(mean, samples, *_counts(units), resamples, seed)


def difference_interval(
    units_a: Units,
    shares_a: Mapping[str, float],
    units_b: Units,
    shares_b: Mapping[str, float],
    resamples: int = COMPARISON_RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Mean of a minus mean of b for two different sets, each resampled on its own."""
    a, b = estimate(units_a, shares_a), estimate(units_b, shares_b)
    mean = None if a is None or b is None else a - b

    def statistic(rng: random.Random) -> float | None:
        ra = estimate(_resample(units_a, rng), shares_a)
        rb = estimate(_resample(units_b, rng), shares_b)
        return None if ra is None or rb is None else ra - rb

    samples = [] if mean is None else bootstrap_samples(statistic, resamples, seed)
    n_a, h_a = _counts(units_a)
    n_b, h_b = _counts(units_b)
    return {**_result(mean, samples, n_a + n_b, h_a + h_b, resamples, seed), "n_a": n_a, "n_b": n_b}


class _Table:
    """The records of one run, by model and set, with each headline's values to hand."""

    def __init__(self, sets: Mapping[str, Mapping[str, Any]], records: Records) -> None:
        self.models = list(records)
        self.shares = {key: dict(sets[key]["shares"]) for key in SET_KEYS}
        short_ids = set(sets[SHORT_KEY]["ids"])
        self.records: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for model, by_set in records.items():
            self.records[model] = {
                PHRASEBANK_KEY: list(by_set[PHRASEBANK_KEY]),
                SHORT_KEY: [r for r in by_set[PHRASEBANK_KEY] if r["id"] in short_ids],
                SENTFIN_KEY: list(by_set[SENTFIN_KEY]),
            }

    def _stratum(self, set_key: str, record: dict[str, Any]) -> str:
        shares = self.shares[set_key]
        return "all" if list(shares) == ["all"] else str(record["stratum"])

    def values(
        self, models: Sequence[str], set_key: str, value: Callable[[dict[str, Any]], float | None]
    ) -> Units:
        """One unit per headline, holding the value of each model it is defined for."""
        by_id: dict[Any, tuple[str, list[float]]] = {}
        for model in models:
            for r in self.records[model][set_key]:
                stratum, found = by_id.setdefault(r["id"], (self._stratum(set_key, r), []))
                v = value(r)
                if v is not None:
                    found.append(v)
        grouped: dict[str, list[list[float]]] = {s: [] for s in self.shares[set_key]}
        for stratum, found in by_id.values():
            grouped.setdefault(stratum, []).append(found)
        return units_of(grouped)

    def by_headline(self, model: str, set_key: str) -> dict[Any, dict[str, Any]]:
        return {r["id"]: r for r in self.records[model][set_key]}


def _score(method: str, metric: str) -> Callable[[dict[str, Any]], float | None]:
    def value(r: dict[str, Any]) -> float | None:
        v = r["methods"][method][metric]
        return None if v is None else float(v)

    return value


def _difference(a: str, b: str, metric: str) -> Callable[[dict[str, Any]], float | None]:
    def value(r: dict[str, Any]) -> float | None:
        va, vb = r["methods"][a][metric], r["methods"][b][metric]
        return None if va is None or vb is None else float(va) - float(vb)

    return value


def _excludes_zero(result: dict[str, Any]) -> bool | None:
    if result["ci_low"] is None:
        return None
    return bool(result["ci_low"] > 0 or result["ci_high"] < 0)


def summarize(
    sets: Mapping[str, Mapping[str, Any]],
    records: Records,
    methods: Sequence[str],
    single_resamples: int = SINGLE_RESAMPLES,
    comparison_resamples: int = COMPARISON_RESAMPLES,
) -> dict[str, Any]:
    """Every score, comparison and check of a run, from its headline records.

    `sets` gives each set's strata shares and the short set's ids; `records` maps model ->
    run set -> the records of evaluate_headline (with id and stratum).
    """
    table = _Table(sets, records)
    all_methods = [*methods, RANDOM]
    groups: dict[str, list[str]] = {m: [m] for m in table.models}
    groups[POOLED] = table.models

    scores: dict[str, Any] = {}
    for name, models in groups.items():
        scores[name] = {
            set_key: {
                method: {
                    metric: interval(
                        table.values(models, set_key, _score(method, metric)),
                        table.shares[set_key],
                        single_resamples,
                    )
                    for metric in METRICS
                }
                for method in all_methods
            }
            for set_key in SET_KEYS
        }

    comparisons: list[dict[str, Any]] = []

    def add(entry: dict[str, Any], result: dict[str, Any], main_id: str | None) -> None:
        comparisons.append(
            {
                "id": main_id,
                "kind": "main" if main_id else "exploratory",
                **entry,
                **result,
                "ci_excludes_zero": _excludes_zero(result),
            }
        )

    # Methods against each other and against random word orders, paired by headline
    pairs = [*MAIN_METHOD_PAIRS, *((m, RANDOM) for m in methods)]
    pairs = [(a, b) for a, b in pairs if a in all_methods and b in all_methods]
    for name, models in groups.items():
        for set_key in SET_KEYS:
            for metric in METRICS:
                for a, b in pairs:
                    main_id = None
                    if (name, set_key, metric) == (POOLED, SENTFIN_KEY, MAIN_METRIC) and (
                        a,
                        b,
                    ) in MAIN_METHOD_PAIRS:
                        main_id = f"main_{MAIN_METHOD_PAIRS.index((a, b)) + 1}"
                    units = table.values(models, set_key, _difference(a, b, metric))
                    add(
                        {
                            "type": "methods",
                            "model": name,
                            "set": set_key,
                            "metric": metric,
                            "a": a,
                            "b": b,
                        },
                        interval(units, table.shares[set_key], comparison_resamples),
                        main_id,
                    )

    # Short PhraseBank sentences minus SEntFiN, each set resampled on its own
    for name, models in groups.items():
        for metric in METRICS:
            for method in methods:
                main_id = None
                if (name, metric) == (MAIN_MODEL, MAIN_METRIC) and method in MAIN_SET_METHODS:
                    main_id = f"main_{4 + MAIN_SET_METHODS.index(method)}"
                value = _score(method, metric)
                add(
                    {
                        "type": "sets",
                        "model": name,
                        "method": method,
                        "metric": metric,
                        "a": SHORT_KEY,
                        "b": SENTFIN_KEY,
                    },
                    difference_interval(
                        table.values(models, SHORT_KEY, value),
                        table.shares[SHORT_KEY],
                        table.values(models, SENTFIN_KEY, value),
                        table.shares[SENTFIN_KEY],
                        comparison_resamples,
                    ),
                    main_id,
                )

    # Comparisons 4 to 6 again, on the headlines whose bounds are exact (ADR-063, exploratory)
    if MAIN_MODEL in table.models:
        for method in MAIN_SET_METHODS:
            if method not in methods:
                continue
            value = _exact_only(_score(method, MAIN_METRIC))
            add(
                {
                    "type": "sets_exact_bounds",
                    "model": MAIN_MODEL,
                    "method": method,
                    "metric": MAIN_METRIC,
                    "a": SHORT_KEY,
                    "b": SENTFIN_KEY,
                },
                difference_interval(
                    table.values([MAIN_MODEL], SHORT_KEY, value),
                    table.shares[SHORT_KEY],
                    table.values([MAIN_MODEL], SENTFIN_KEY, value),
                    table.shares[SENTFIN_KEY],
                    comparison_resamples,
                ),
                None,
            )

    # The model trained on SEntFiN minus the one trained on the PhraseBank, paired by headline
    a_model, b_model = MODEL_PAIR
    if a_model in table.models and b_model in table.models:
        for set_key in SET_KEYS:
            ra, rb = table.by_headline(a_model, set_key), table.by_headline(b_model, set_key)
            for metric in METRICS:
                for method in methods:
                    value = _score(method, metric)
                    grouped: dict[str, list[list[float]]] = {s: [] for s in table.shares[set_key]}
                    for hid, rec in ra.items():
                        if hid not in rb:
                            continue
                        va, vb = value(rec), value(rb[hid])
                        diff = [] if va is None or vb is None else [va - vb]
                        grouped.setdefault(table._stratum(set_key, rec), []).append(diff)
                    add(
                        {
                            "type": "models",
                            "set": set_key,
                            "method": method,
                            "metric": metric,
                            "a": a_model,
                            "b": b_model,
                            "model": None,
                        },
                        interval(units_of(grouped), table.shares[set_key], comparison_resamples),
                        None,
                    )

    # A main comparison whose model did not run is still listed, without a value
    found = {c["id"] for c in comparisons if c["id"]}
    for i in range(1, 7):
        if f"main_{i}" not in found:
            comparisons.append({"id": f"main_{i}", "kind": "main", "mean": None, "not_run": True})

    excluded: dict[str, dict[str, int]] = {
        m: {s: sum(bool(r["bounds"]["equal"]) for r in table.records[m][s]) for s in SET_KEYS}
        for m in table.models
    }
    excluded[POOLED] = {s: sum(excluded[m][s] for m in table.models) for s in SET_KEYS}

    return {
        "metrics": list(METRICS),
        "methods": all_methods,
        "models": table.models,
        "pooled_models": table.models,
        "intervals": {
            "single": {"resamples": single_resamples, "seed": SEED, "confidence": CONFIDENCE},
            "comparisons": {
                "resamples": comparison_resamples,
                "seed": SEED,
                "confidence": CONFIDENCE,
            },
        },
        "scores": scores,
        "excluded": excluded,
        "comparisons": comparisons,
        "beam_check": _beam_check(table),
        "ig_sum": _ig_sums(table),
        "exact_bounds": {key: _exact_share(table, key) for key in SET_KEYS},
        "widened": {
            m: {s: _widened(table.records[m][s]) for s in (PHRASEBANK_KEY, SENTFIN_KEY)}
            for m in table.models
        },
    }


def _is_exact(r: dict[str, Any]) -> bool:
    return bool(r["bounds"]["source"] == "exact")


def _exact_only(
    value: Callable[[dict[str, Any]], float | None],
) -> Callable[[dict[str, Any]], float | None]:
    def only(r: dict[str, Any]) -> float | None:
        return value(r) if _is_exact(r) else None

    return only


def _exact_share(table: _Table, set_key: str) -> dict[str, Any]:
    """How many headlines of a set have exact bounds, and their share of the set, weighted
    by stratum like every score. A headline's length, not the model, decides it."""
    units = table.values(table.models, set_key, lambda r: 1.0 if _is_exact(r) else 0.0)
    headlines = [u for found in units.values() for u in found]
    return {
        "headlines": len(headlines),
        "exact": sum(total > 0 for total, _ in headlines),
        "share": estimate(units, table.shares[set_key]),
    }


def _widened(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How often an order already scored lay beyond the search's own bounds and moved one.

    Only a beam bound can move; an exact one that did would be counted apart, not hidden."""
    beam = [r for r in records if not _is_exact(r)]
    return {
        "count": sum(bool(r["bounds"]["widened"]) for r in beam),
        "max_by": max((float(r["bounds"]["widened_by"]) for r in beam), default=0.0),
        "beam_headlines": len(beam),
        "exact_widened": sum(bool(r["bounds"]["widened"]) for r in records if _is_exact(r)),
    }


def _score_shift(r: dict[str, Any]) -> float | None:
    """The largest change in any normalized score of a headline had the beam's bounds,
    moved out to the orders scored, normalized it instead of the exact ones (ADR-063).

    None if those bounds are equal: the beam alone would have left the headline out."""
    b = r["bounds"]
    lower = min(b["beam_lower"], b["seen_lower"])
    upper = max(b["beam_upper"], b["seen_upper"])
    if AopcBounds(lower=lower, upper=upper).equal:  # the same rule as normalized_aopc
        return None
    shifts = [0.0]
    for scores in r["methods"].values():
        for metric in METRICS:
            used = scores[metric]
            if used is not None:
                with_beam = (scores[f"{metric}_aopc"] - lower) / (upper - lower)
                shifts.append(abs(with_beam - used))
    return max(shifts)


def _beam_check(table: _Table) -> dict[str, Any]:
    """How far the beam's own bounds fell from the exact ones, on every headline where both
    searches ran (10 words or fewer)."""
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for model in table.models:
        by_model[model] = {}
        for set_key in (PHRASEBANK_KEY, SENTFIN_KEY):
            both = [
                r
                for r in table.records[model][set_key]
                if r["exact"] is not None and r["bounds"]["beam_lower"] is not None
            ]
            gaps = [
                max(
                    abs(r["bounds"]["beam_lower"] - r["exact"]["lower"]),
                    abs(r["bounds"]["beam_upper"] - r["exact"]["upper"]),
                )
                for r in both
            ]
            shifts = [_score_shift(r) for r in both if not r["bounds"]["equal"]]
            by_model[model][set_key] = {
                "checked": len(gaps),
                "max_gap": max(gaps, default=0.0),
                "over_tolerance": sum(g > BEAM_TOLERANCE for g in gaps),
                "max_score_difference": max((x for x in shifts if x is not None), default=0.0),
                "left_out_by_beam": sum(x is None for x in shifts),
            }
    cells = [c for m in by_model.values() for c in m.values()]
    over = sum(c["over_tolerance"] for c in cells)
    return {
        "tolerance": BEAM_TOLERANCE,
        "by_model": by_model,
        "checked": sum(c["checked"] for c in cells),
        "max_gap": max((c["max_gap"] for c in cells), default=0.0),
        "max_score_difference": max((c["max_score_difference"] for c in cells), default=0.0),
        "over_tolerance": over,
        "passed": over == 0,
    }


def _weighted_median(pairs: Sequence[tuple[float, float]]) -> float | None:
    """The median of (value, weight) pairs: the value at which the cumulative weight passes
    half, or the mean of two values when it reaches half exactly between them."""
    if not pairs:
        return None
    ordered = sorted(pairs)
    half = sum(w for _, w in ordered) / 2
    cumulative = 0.0
    for i, (value, weight) in enumerate(ordered):
        cumulative += weight
        if math.isclose(cumulative, half, rel_tol=1e-9) and i + 1 < len(ordered):
            return (value + ordered[i + 1][0]) / 2
        if cumulative > half:
            return value
    return ordered[-1][0]


def _relative_error(r: dict[str, Any]) -> float | None:
    check = r.get("ig_sum")
    return None if check is None else check["relative_error"]


def _ig_sum(table: _Table, model: str, set_key: str) -> dict[str, Any] | None:
    """The error of IG's sum on one model and set: the median of its size relative to
    F(headline) - F(start of the path) and the share above IG_ERROR_LIMIT, each stratum
    weighted by its share like every score, and the headlines where it is undefined."""
    records = [r for r in table.records[model][set_key] if r.get("ig_sum") is not None]
    if not records:
        return None
    shares = table.shares[set_key]
    by_stratum: dict[str, list[float]] = {}
    for r in records:
        relative = _relative_error(r)
        if relative is not None:
            by_stratum.setdefault(table._stratum(set_key, r), []).append(relative)
    complete = all(by_stratum.get(stratum) for stratum in shares)
    weighted = [
        (v, share / len(by_stratum[stratum]))
        for stratum, share in shares.items()
        for v in by_stratum.get(stratum, [])
    ]

    def above(r: dict[str, Any]) -> float | None:
        relative = _relative_error(r)
        return None if relative is None else float(relative > IG_ERROR_LIMIT)

    return {
        "headlines": len(records),
        "undefined": sum(_relative_error(r) is None for r in records),
        "median": _weighted_median(weighted) if complete else None,
        "share_above": estimate(table.values([model], set_key, above), shares),
    }


def _ig_sums(table: _Table) -> dict[str, Any] | None:
    """The error of IG's sum per model and set, for the models IG ran on (ADR-066)."""
    by_model = {m: {s: _ig_sum(table, m, s) for s in SET_KEYS} for m in table.models}
    ran = {m: sets for m, sets in by_model.items() if any(v is not None for v in sets.values())}
    return {"limit": IG_ERROR_LIMIT, "models": ran} if ran else None
