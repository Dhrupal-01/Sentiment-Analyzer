"""Means, intervals and comparisons of normalized AOPC (ADR-052, ADR-057)."""

import inspect
import random
from typing import Any

import pytest

from news_sentiment.evaluation.faithfulness_stats import (
    COMPARISON_RESAMPLES,
    SEED,
    SINGLE_RESAMPLES,
    estimate,
    interval,
    summarize,
)

PB, SHORT, SF = "financial_phrasebank_test", "financial_phrasebank_short", "sentfin_single_test"
METHODS = ("occlusion", "integrated_gradients", "shap")


def _record(
    i: int,
    values: dict[str, float | None],
    stratum: str = "all",
    exact_gap: float | None = None,
    widened_by: float = 0.0,
    upper_gap: float = 0.0,
    beam: bool = True,
) -> dict[str, Any]:
    """A headline record as evaluate_headline writes it, with comprehensiveness `values`
    per method and sufficiency 1 - value under the beam's bounds [0.2, 0.8].

    With exact_gap the exact bounds are [0.2 - exact_gap, 0.8 + upper_gap] and normalize the
    scores (ADR-063); beam=False leaves out the beam, as on headlines of 11 and 12 words.
    """
    equal = all(v is None for v in values.values())
    exact = None
    if exact_gap is not None:
        exact = {"lower": 0.2 - exact_gap, "upper": 0.8 + upper_gap}
    used = exact or {"lower": 0.2, "upper": 0.8}

    def normalized(aopc: float) -> float:
        return (aopc - used["lower"]) / (used["upper"] - used["lower"])

    methods: dict[str, dict[str, Any]] = {}
    for m, v in values.items():
        comp = 0.5 if v is None else 0.2 + 0.6 * v
        suff = 0.5 if v is None else 0.2 + 0.6 * (1 - v)
        methods[m] = {
            "comprehensiveness": None if v is None else normalized(comp),
            "sufficiency": None if v is None else normalized(suff),
            "comprehensiveness_aopc": comp,
            "sufficiency_aopc": suff,
        }
    seen = [a for r in methods.values() for k, a in r.items() if k.endswith("_aopc")]
    return {
        "id": i,
        "stratum": stratum,
        "methods": methods,
        "bounds": {
            "source": "beam" if exact is None else "exact",
            "lower": used["lower"],
            "upper": used["upper"],
            "seen_lower": min(seen),
            "seen_upper": max(seen),
            "beam_lower": 0.2 if beam else None,
            "beam_upper": 0.8 if beam else None,
            "equal": equal,
            "widened": widened_by > 1e-12,
            "widened_by": widened_by,
        },
        "exact": exact,
    }


def _values(
    occ: float | None, ig: float | None, shap: float | None, rnd: float | None = 0.3
) -> dict[str, float | None]:
    return {"occlusion": occ, "integrated_gradients": ig, "shap": shap, "random": rnd}


def test_a_stratified_mean_weights_each_stratum_by_its_share() -> None:
    units = {"short": [(1.0, 1), (0.0, 1)], "long": [(1.0, 1)]}

    assert estimate(units, {"short": 0.25, "long": 0.75}) == pytest.approx(0.875)


def test_a_pooled_mean_is_over_every_headline_and_model_pair() -> None:
    """A headline brings one value per model it is defined for: (1.5 from two) and 0.5."""
    assert estimate({"all": [(1.5, 2), (0.5, 1)]}, {"all": 1.0}) == pytest.approx(2.0 / 3.0)


def test_resampling_stays_within_each_stratum() -> None:
    """Every resample keeps each stratum's size, so constant strata give no spread at all."""
    units = {"short": [(0.0, 1)] * 5, "long": [(1.0, 1)] * 3}
    shares = {"short": 0.5, "long": 0.5}

    result = interval(units, shares, resamples=200, seed=42)

    assert (result["mean"], result["ci_low"], result["ci_high"]) == (0.5, 0.5, 0.5)


def test_the_interval_follows_the_percentile_convention_of_metrics_py() -> None:
    """random.Random(seed), rng.choices, the int(alpha * B) and int((1 - alpha) * B) - 1
    order statistics: as bootstrap_macro_f1_ci does."""
    source = random.Random(7)
    values = [source.random() for _ in range(15)]
    rng = random.Random(42)
    expected = sorted(sum(rng.choices(values, k=15)) / 15 for _ in range(1000))
    # Neighbouring order statistics differ, so an index off by one would be caught
    assert expected[24] != expected[25] != expected[26]
    assert expected[973] != expected[974] != expected[975]

    result = interval({"all": [(v, 1) for v in values]}, {"all": 1.0}, resamples=1000, seed=42)

    assert result["ci_low"] == pytest.approx(expected[25])
    assert result["ci_high"] == pytest.approx(expected[974])
    assert result["resamples"] == 1000 and result["seed"] == 42


def _summary(
    records: dict[str, dict[str, list[dict[str, Any]]]], short_ids: list[int]
) -> dict[str, Any]:
    sets = {
        PB: {"shares": {"all": 1.0}},
        SF: {"shares": {"all": 1.0}},
        SHORT: {"shares": {"all": 1.0}, "ids": short_ids},
    }
    return summarize(sets, records, METHODS, single_resamples=500, comparison_resamples=2000)


def test_the_resamples_are_those_of_adr_016_and_adr_052() -> None:
    defaults = inspect.signature(summarize).parameters

    assert defaults["single_resamples"].default == SINGLE_RESAMPLES == 1_000
    assert defaults["comparison_resamples"].default == COMPARISON_RESAMPLES == 10_000
    assert SEED == 42


def _two_models() -> dict[str, dict[str, list[dict[str, Any]]]]:
    pb = [_record(i, _values(0.5 + i / 100, 0.4, 0.6)) for i in range(1, 6)]
    sf = [_record(i, _values(0.3 + i / 100, 0.2, 0.5)) for i in range(10, 16)]
    sf.append(_record(99, _values(None, None, None, None)))  # equal bounds: left out
    return {m: {PB: list(pb), SF: list(sf)} for m in ("fine_tuned", "roberta")}


def test_the_six_main_comparisons_are_the_ones_adr_052_fixed() -> None:
    results = _summary(_two_models(), short_ids=[1, 2, 3])

    main = {c["id"]: c for c in results["comparisons"] if c["kind"] == "main"}
    assert sorted(main) == [f"main_{i}" for i in range(1, 7)]
    for i, (a, b) in enumerate(
        [
            ("shap", "integrated_gradients"),
            ("occlusion", "integrated_gradients"),
            ("occlusion", "shap"),
        ],
        start=1,
    ):
        c = main[f"main_{i}"]
        assert (c["type"], c["model"], c["set"], c["metric"], c["a"], c["b"]) == (
            "methods",
            "pooled",
            SF,
            "comprehensiveness",
            a,
            b,
        )
        assert c["resamples"] == 2000
    for i, method in enumerate(METHODS, start=4):
        c = main[f"main_{i}"]
        assert (c["type"], c["model"], c["metric"], c["method"]) == (
            "sets",
            "fine_tuned",
            "comprehensiveness",
            method,
        )
        assert (c["a"], c["b"]) == (SHORT, SF)
    others = [c for c in results["comparisons"] if c["kind"] != "main"]
    assert others and {c["kind"] for c in others} == {"exploratory"}
    assert all(c.get("id") is None for c in others)


def test_paired_method_differences_and_the_values_they_come_from() -> None:
    results = _summary(_two_models(), short_ids=[1, 2, 3])

    shap_ig = next(c for c in results["comparisons"] if c["id"] == "main_1")
    # SHAP is 0.3 above IG on every SEntFiN headline, for both models: no spread
    assert (shap_ig["mean"], shap_ig["ci_low"], shap_ig["ci_high"]) == pytest.approx(
        (0.3, 0.3, 0.3)
    )
    assert shap_ig["n"] == 12  # 6 headlines x 2 models; the one with equal bounds is left out
    assert shap_ig["ci_excludes_zero"] is True
    score = results["scores"]["fine_tuned"][SF]["shap"]["comprehensiveness"]
    assert score["mean"] == pytest.approx(0.5)
    assert score["resamples"] == 500
    assert results["excluded"]["fine_tuned"][SF] == 1
    assert results["excluded"]["pooled"][SF] == 2


def test_the_set_difference_resamples_each_set_on_its_own() -> None:
    """Short PhraseBank minus SEntFiN: the sets share no headline, so nothing is paired."""
    results = _summary(_two_models(), short_ids=[1, 2, 3])

    c = next(c for c in results["comparisons"] if c["id"] == "main_5")  # IG: 0.4 - 0.2
    assert (c["mean"], c["ci_low"], c["ci_high"]) == pytest.approx((0.2, 0.2, 0.2))
    occlusion = next(c for c in results["comparisons"] if c["id"] == "main_4")
    short_mean = sum(0.5 + i / 100 for i in (1, 2, 3)) / 3
    sentfin_mean = sum(0.3 + i / 100 for i in range(10, 16)) / 6
    assert occlusion["mean"] == pytest.approx(short_mean - sentfin_mean)
    assert occlusion["ci_low"] < occlusion["mean"] < occlusion["ci_high"]


def test_the_short_set_is_the_phrasebank_records_with_its_ids() -> None:
    results = _summary(_two_models(), short_ids=[1, 2, 3])

    occ = results["scores"]["fine_tuned"][SHORT]["occlusion"]["comprehensiveness"]
    assert occ["mean"] == pytest.approx((0.51 + 0.52 + 0.53) / 3)
    assert occ["n"] == 3


def test_sufficiency_and_random_are_reported_as_well() -> None:
    results = _summary(_two_models(), short_ids=[1, 2, 3])

    suff = results["scores"]["roberta"][SF]["integrated_gradients"]["sufficiency"]
    assert suff["mean"] == pytest.approx(0.8)
    rand = results["scores"]["pooled"][SF]["random"]["comprehensiveness"]
    assert rand["mean"] == pytest.approx(0.3)
    vs_random = [
        c
        for c in results["comparisons"]
        if c["type"] == "methods" and c["b"] == "random" and c["model"] == "fine_tuned"
    ]
    assert len(vs_random) == 3 * 3 * 2  # methods x sets x metrics


def test_the_model_difference_pairs_the_same_headlines() -> None:
    records = _two_models()
    sf = [_record(r["id"], _values(0.9, 0.9, 0.55)) for r in records["fine_tuned"][SF]]
    records["fine_tuned_sentfin"] = {PB: records["fine_tuned"][PB], SF: sf}

    results = _summary(records, short_ids=[1])

    c = next(
        c
        for c in results["comparisons"]
        if c["type"] == "models"
        and c["set"] == SF
        and c["method"] == "shap"
        and c["metric"] == "comprehensiveness"
    )
    assert (c["a"], c["b"], c["kind"]) == ("fine_tuned_sentfin", "fine_tuned", "exploratory")
    assert c["mean"] == pytest.approx(0.05)
    assert c["n"] == 6  # fine_tuned's equal-bounds headline has no pair


def test_the_pooled_scores_name_the_models_they_pool() -> None:
    results = _summary(_two_models(), short_ids=[1])

    assert results["pooled_models"] == ["fine_tuned", "roberta"]


def test_the_beam_check_counts_every_gap_above_the_tolerance() -> None:
    records = _two_models()
    records["fine_tuned"][SF][0] = _record(10, _values(0.5, 0.5, 0.5, 0.5), exact_gap=0.02)
    records["fine_tuned"][SF][1] = _record(11, _values(0.5, 0.5, 0.5, 0.5), exact_gap=0.001)
    records["fine_tuned"][SF][2] = _record(
        12, _values(0.5, 0.5, 0.5, 0.5), exact_gap=0.0, upper_gap=0.015
    )

    check = _summary(records, short_ids=[1])["beam_check"]

    assert check["tolerance"] == 0.01
    assert {
        k: v for k, v in check["by_model"]["fine_tuned"][SF].items() if k != "max_score_difference"
    } == {
        "checked": 3,
        "max_gap": pytest.approx(0.02),
        "over_tolerance": 2,  # the lower bound of 10 and the upper bound of 12
        "left_out_by_beam": 0,
    }
    assert check["checked"] == 3 and check["over_tolerance"] == 2
    assert check["passed"] is False
    # ADR-063: what the gap would do to a normalized score. Every AOPC of headline 10 is 0.5,
    # which sits at 0.32 / 0.62 of the exact [0.18, 0.8] it is scored by, but at 0.5 of the
    # beam's [0.2, 0.8]; headline 12's moves less.
    expected = abs(0.5 - (0.5 - 0.18) / (0.8 - 0.18))
    assert check["by_model"]["fine_tuned"][SF]["max_score_difference"] == pytest.approx(expected)
    assert check["max_score_difference"] == pytest.approx(expected)


def test_widened_bounds_are_counted() -> None:
    records = _two_models()
    records["roberta"][PB][0] = _record(1, _values(0.5, 0.5, 0.5), widened_by=0.003)
    records["roberta"][PB][1] = _record(2, _values(0.5, 0.5, 0.5), exact_gap=0.0, beam=False)

    widened = _summary(records, short_ids=[1])["widened"]

    # How often an order already scored moved a beam bound, of the headlines with beam bounds
    assert widened["roberta"][PB] == {
        "count": 1,
        "max_by": pytest.approx(0.003),
        "beam_headlines": 4,
        "exact_widened": 0,
    }
    assert widened["fine_tuned"][PB] == {
        "count": 0,
        "max_by": 0.0,
        "beam_headlines": 5,
        "exact_widened": 0,
    }


def test_an_exact_bound_that_moved_is_counted_apart() -> None:
    """No order can score beyond the exact bounds, so one that did is shown, not hidden."""
    records = _two_models()
    records["roberta"][PB][0] = _record(1, _values(0.5, 0.5, 0.5), exact_gap=0.0, widened_by=0.01)

    widened = _summary(records, short_ids=[1])["widened"]["roberta"][PB]

    assert (widened["count"], widened["exact_widened"], widened["beam_headlines"]) == (0, 1, 4)


def test_a_headline_the_beam_alone_would_have_left_out_is_counted() -> None:
    """Every order seen and the beam score 0.5, so the beam's bounds are equal; the exact
    ones are not, and the headline has scores."""
    r = _record(10, _values(0.5, 0.5, 0.5, 0.5), exact_gap=0.1, upper_gap=0.1)
    r["bounds"].update({"beam_lower": 0.5, "beam_upper": 0.5})
    records = _two_models()
    records["fine_tuned"][SF][0] = r

    check = _summary(records, short_ids=[1])["beam_check"]["by_model"]["fine_tuned"][SF]

    assert check["left_out_by_beam"] == 1
    assert check["max_score_difference"] == 0.0


def test_beam_bounds_equal_up_to_rounding_count_as_equal() -> None:
    """Bounds 1e-15 apart are equal for normalized_aopc (EQUAL_BOUNDS_TOLERANCE), so the
    beam alone would have left the headline out, and its rounding noise is no score shift."""
    r = _record(10, _values(0.5, 0.5, 0.5, 0.5), exact_gap=0.1, upper_gap=0.1)
    r["bounds"].update({"beam_lower": 0.5, "beam_upper": 0.5 + 1e-15})
    records = _two_models()
    records["fine_tuned"][SF][0] = r

    check = _summary(records, short_ids=[1])["beam_check"]["by_model"]["fine_tuned"][SF]

    assert check["left_out_by_beam"] == 1
    assert check["max_score_difference"] == 0.0


def test_the_beam_is_checked_only_where_both_searches_ran() -> None:
    """Headlines of 11 and 12 words have exact bounds and no beam (ADR-063)."""
    records = _two_models()
    records["fine_tuned"][SF][0] = _record(10, _values(0.5, 0.5, 0.5, 0.5), exact_gap=0.05)
    records["fine_tuned"][SF][1] = _record(
        11, _values(0.5, 0.5, 0.5, 0.5), exact_gap=0.2, beam=False
    )

    check = _summary(records, short_ids=[1])["beam_check"]["by_model"]["fine_tuned"][SF]

    assert check["checked"] == 1
    assert check["max_gap"] == pytest.approx(0.05)


def test_the_score_difference_moves_the_beam_out_to_the_orders_seen() -> None:
    """As evaluate_headline would have: the beam's [0.2, 0.8], with an order seen at 0.85,
    becomes [0.2, 0.85], against the exact [0.2, 0.9] the scores use."""
    r = _record(10, _values(0.5, 0.5, 0.5, 0.5), exact_gap=0.0, upper_gap=0.1)
    r["methods"]["random"]["comprehensiveness_aopc"] = 0.85
    r["methods"]["random"]["comprehensiveness"] = (0.85 - 0.2) / 0.7
    r["bounds"]["seen_upper"] = 0.85
    records = _two_models()
    records["fine_tuned"][SF][0] = r

    check = _summary(records, short_ids=[1])["beam_check"]["by_model"]["fine_tuned"][SF]

    # The largest move is the order seen at 0.85: the top of [0.2, 0.85], 0.65/0.7 of the
    # exact range. Unmoved, the beam's [0.2, 0.8] would have put it at 0.65/0.6 instead.
    assert check["max_score_difference"] == pytest.approx(1 - 0.65 / 0.7)


def test_the_share_of_exact_bounds_is_weighted_like_every_score() -> None:
    """PhraseBank: the short stratum (a quarter of the split) has exact bounds, the long one
    beam bounds, so a quarter of the split has exact bounds."""
    pb = [
        _record(1, _values(0.5, 0.5, 0.5), "short", exact_gap=0.0),
        _record(2, _values(0.5, 0.5, 0.5), "short", exact_gap=0.0, beam=False),
        _record(3, _values(0.5, 0.5, 0.5), "long"),
    ]
    sf = [_record(10, _values(0.5, 0.5, 0.5), exact_gap=0.0), _record(11, _values(0.5, 0.5, 0.5))]
    sets = {
        PB: {"shares": {"short": 0.25, "long": 0.75}},
        SF: {"shares": {"all": 1.0}},
        SHORT: {"shares": {"all": 1.0}, "ids": [1, 2]},
    }
    records = {m: {PB: list(pb), SF: list(sf)} for m in ("fine_tuned", "roberta")}

    share = summarize(sets, records, METHODS, 50, 50)["exact_bounds"]

    assert share[PB] == {"headlines": 3, "exact": 2, "share": pytest.approx(0.25)}
    assert share[SHORT] == {"headlines": 2, "exact": 2, "share": pytest.approx(1.0)}
    assert share[SF] == {"headlines": 2, "exact": 1, "share": pytest.approx(0.5)}


def test_comparisons_4_to_6_are_rerun_on_headlines_with_exact_bounds_only() -> None:
    """Exploratory (ADR-063): fine_tuned, short PhraseBank minus SEntFiN, each method, on
    the headlines whose bounds are exact. Here 0.9 - 0.5, where all headlines give 0.5 - 0.25."""
    pb = [
        _record(1, _values(0.9, 0.9, 0.9), exact_gap=0.0),
        _record(2, _values(0.1, 0.1, 0.1)),
    ]
    sf = [_record(10, _values(0.5, 0.5, 0.5), exact_gap=0.0), _record(11, _values(0.0, 0.0, 0.0))]
    records = {m: {PB: list(pb), SF: list(sf)} for m in ("fine_tuned", "roberta")}

    results = _summary(records, short_ids=[1, 2])

    only = [c for c in results["comparisons"] if c.get("type") == "sets_exact_bounds"]
    assert [(c["model"], c["method"], c["metric"]) for c in only] == [
        ("fine_tuned", m, "comprehensiveness") for m in METHODS
    ]
    for c in only:
        assert c["kind"] == "exploratory" and c["id"] is None
        assert (c["a"], c["b"]) == (SHORT, SF)
        assert c["mean"] == pytest.approx(0.4)
    assert next(c for c in results["comparisons"] if c["id"] == "main_4")["mean"] == (
        pytest.approx(0.25)
    )


def test_a_stratified_sample_is_weighted_in_every_score() -> None:
    pb = [_record(1, _values(1.0, 1.0, 1.0), "short"), _record(2, _values(0.0, 0.0, 0.0), "long")]
    pb.append(_record(3, _values(0.0, 0.0, 0.0), "long"))
    records = {"fine_tuned": {PB: pb, SF: [_record(10, _values(0.5, 0.5, 0.5))]}}
    sets = {
        PB: {"shares": {"short": 0.4, "long": 0.6}},
        SF: {"shares": {"all": 1.0}},
        SHORT: {"shares": {"all": 1.0}, "ids": [1]},
    }

    results = summarize(sets, records, METHODS, single_resamples=200, comparison_resamples=200)

    pb_score = results["scores"]["fine_tuned"][PB]["shap"]["comprehensiveness"]
    assert pb_score["mean"] == pytest.approx(0.4)  # not the unweighted 1/3
    assert results["scores"]["fine_tuned"][SHORT]["shap"]["comprehensiveness"]["mean"] == 1.0


def test_the_pooled_bootstrap_draws_whole_headlines() -> None:
    """ADR-052: each drawn headline brings its values for all four models. Here the models
    agree on every headline, so the four models add no information: the interval is that of
    10 values of +1 or -1, whose 97.5th percentile is 0.6. Drawing (headline, model) pairs
    on their own would treat them as 40 values and give about 0.3."""
    sf = [_record(i, _values(0.0, *((0.0, 1.0) if i % 2 == 0 else (1.0, 0.0)))) for i in range(10)]
    records = {m: {PB: sf, SF: sf} for m in ("a", "b", "c", "d")}

    main_1 = next(c for c in _summary(records, [0])["comparisons"] if c["id"] == "main_1")

    assert main_1["n"] == 40
    assert main_1["ci_high"] == pytest.approx(0.6)


def _with_ig(record: dict[str, Any], relative: float | None) -> dict[str, Any]:
    """The record with the error of IG's sum, at `relative` of a gap of 0.2 (ADR-066)."""
    error = 0.001 if relative is None else 0.2 * relative
    gap = 0.0 if relative is None else 0.2
    return {
        **record,
        "ig_sum": {"endpoint_gap": gap, "sum_error": error, "relative_error": relative},
    }


def test_the_error_of_igs_sum_is_summarized_per_model_and_set() -> None:
    """The median relative error and the share above the 5% limit, over the headlines where
    it is defined; a headline whose two ends score alike is counted apart."""
    pb = [
        _with_ig(_record(i, _values(0.5, 0.4, 0.6)), rel)
        for i, rel in enumerate([0.01, 0.02, 0.08, 0.10, None], start=1)
    ]
    sf = [_with_ig(_record(i, _values(0.3, 0.2, 0.5)), 0.03) for i in range(10, 13)]
    summary = _summary({"fine_tuned": {PB: pb, SF: sf}}, short_ids=[1, 2, 3])

    check = summary["ig_sum"]
    assert check["limit"] == 0.05
    assert check["models"]["fine_tuned"][PB] == {
        "headlines": 5,
        "undefined": 1,
        "median": pytest.approx(0.05),  # between 0.02 and 0.08
        "share_above": pytest.approx(0.5),
    }
    assert check["models"]["fine_tuned"][SHORT]["median"] == pytest.approx(0.02)
    assert check["models"]["fine_tuned"][SF]["share_above"] == 0.0


def test_the_error_of_igs_sum_is_weighted_by_stratum_like_every_score() -> None:
    """Under the sample of ADR-057 each stratum counts by its share of the set."""
    pb = [
        _with_ig(_record(1, _values(0.5, 0.4, 0.6), stratum="short"), 0.01),
        _with_ig(_record(2, _values(0.5, 0.4, 0.6), stratum="short"), 0.02),
        _with_ig(_record(3, _values(0.5, 0.4, 0.6), stratum="long"), 0.08),
    ]
    sf = [_with_ig(_record(10, _values(0.3, 0.2, 0.5)), 0.03)]
    sets = {
        PB: {"shares": {"short": 0.25, "long": 0.75}},
        SF: {"shares": {"all": 1.0}},
        SHORT: {"shares": {"all": 1.0}, "ids": [1, 2]},
    }
    summary = summarize(sets, {"fine_tuned": {PB: pb, SF: sf}}, METHODS, 100, 100)

    pb_check = summary["ig_sum"]["models"]["fine_tuned"][PB]
    assert pb_check["share_above"] == pytest.approx(0.75)
    assert pb_check["median"] == pytest.approx(0.08)  # the long stratum holds 3/4 of the weight


def test_without_integrated_gradients_there_is_no_ig_summary() -> None:
    assert _summary(_two_models(), short_ids=[1, 2])["ig_sum"] is None
