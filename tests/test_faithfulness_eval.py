"""The faithfulness evaluation of one headline, and the sets and samples it runs on."""

import json
import random
from pathlib import Path

import pytest

from news_sentiment.evaluation.faithfulness import (
    PHRASEBANK_TEST,
    SENTFIN_TEST,
    CachedModel,
    EvalConfig,
    evaluate_headline,
    load_sets,
    short_limit,
)
from news_sentiment.explain.base import Explanation, TokenAttribution
from news_sentiment.explain.naopc_bounds import MAX_EXACT_WORDS
from news_sentiment.explain.tokenizer import tokenize_with_spans
from news_sentiment.models.base import SentimentModel
from tests.faithfulness_fakes import EFFECTS, AdditiveModel, GroupModel, group_text

CONFIG = EvalConfig(methods=("occlusion", "shap"), beam_size=2)


def test_a_method_that_finds_the_true_effects_scores_1_and_0() -> None:
    """On an additive model, occlusion and SHAP give each word its effect, so deleting by
    their weights is the best order for comprehensiveness and the worst for sufficiency."""
    record = evaluate_headline("up gain firm today", "s:1", AdditiveModel(), CONFIG)

    assert record["label"] == "positive"
    assert record["n_words"] == 4
    for method in ("occlusion", "shap"):
        assert record["methods"][method]["comprehensiveness"] == pytest.approx(1.0)
        assert record["methods"][method]["sufficiency"] == pytest.approx(0.0)
    random_comp = record["methods"]["random"]["comprehensiveness"]
    assert 0.0 < random_comp < 1.0


def test_random_orders_are_scored_front_first_and_back_first() -> None:
    """On an additive model, deleting an order back first mirrors deleting it front first,
    so each random order's normalized comprehensiveness and sufficiency sum to 1, and so do
    their means. Scoring sufficiency front first as well would break that."""
    record = evaluate_headline("up gain firm today", "s:1", AdditiveModel(), CONFIG)
    scores = record["methods"]["random"]

    assert scores["comprehensiveness"] + scores["sufficiency"] == pytest.approx(1.0)
    assert scores["comprehensiveness"] != pytest.approx(0.5)


def test_the_bounds_are_checked_against_the_exact_search_on_short_headlines() -> None:
    record = evaluate_headline("up gain firm today", "s:1", AdditiveModel(), CONFIG)

    assert record["exact"]["lower"] == pytest.approx(record["bounds"]["beam_lower"])
    assert record["exact"]["upper"] == pytest.approx(record["bounds"]["beam_upper"])
    assert record["bounds"]["widened"] is False


def test_long_headlines_get_no_exact_search() -> None:
    text = " ".join(["up", "gain", "firm"] + [f"w{i}" for i in range(10)])  # 13 words
    record = evaluate_headline(text, "s:2", AdditiveModel(), CONFIG)

    assert record["n_words"] == 13
    assert record["exact"] is None
    assert record["bounds"]["source"] == "beam"


def test_headlines_of_12_words_or_fewer_are_normalized_by_the_exact_bounds() -> None:
    """A beam of 2, drawn to the small drops of the other words, misses the best order of
    deleting a, b and c first; the exact bounds are the ones used (ADR-063)."""
    record = evaluate_headline(group_text(5), "s:4", GroupModel(), CONFIG)
    bounds, exact = record["bounds"], record["exact"]

    assert record["n_words"] == 8
    assert bounds["source"] == "exact"
    assert bounds["beam_upper"] < exact["upper"] - 0.1  # the beam, run for the check, missed
    assert (bounds["lower"], bounds["upper"]) == pytest.approx((exact["lower"], exact["upper"]))
    for method in ("occlusion", "shap"):
        scores = record["methods"][method]
        for metric in ("comprehensiveness", "sufficiency"):
            expected = (scores[f"{metric}_aopc"] - exact["lower"]) / (
                exact["upper"] - exact["lower"]
            )
            assert scores[metric] == pytest.approx(expected)


@pytest.mark.parametrize("n", [9, 10])
def test_headlines_of_10_words_or_fewer_get_the_beam_check(n: int) -> None:
    """The check runs on 10 words or fewer: both searches run, and the exact one is used."""
    text = " ".join(["up", "gain", "firm"] + [f"w{i}" for i in range(n - 3)])

    record = evaluate_headline(text, "s:5", AdditiveModel(), CONFIG)

    assert record["n_words"] == n
    assert record["bounds"]["source"] == "exact" and record["exact"] is not None
    assert record["bounds"]["beam_lower"] is not None
    assert record["bounds"]["beam_upper"] is not None


@pytest.mark.parametrize("n", [11, 12])
def test_headlines_of_11_and_12_words_get_exact_bounds_and_no_beam(n: int) -> None:
    """The beam is checked against the exact bounds on 10 words or fewer only (ADR-055), so
    above that it is not run where the bounds are exact."""
    text = " ".join(["up", "gain", "firm"] + [f"w{i}" for i in range(n - 3)])

    record = evaluate_headline(text, "s:5", AdditiveModel(), CONFIG)

    assert record["n_words"] == n
    assert record["bounds"]["source"] == "exact"
    assert record["exact"] is not None
    assert record["bounds"]["beam_lower"] is None and record["bounds"]["beam_upper"] is None


def test_beam_bounds_move_out_to_every_order_scored() -> None:
    """On 13 words the beam of 2 misses again, but SHAP deletes a, b and c first for
    comprehensiveness: the upper bound becomes the AOPC of that order (ADR-063)."""
    record = evaluate_headline(group_text(10), "s:6", GroupModel(), CONFIG)
    b = record["bounds"]
    aopcs = [v for m in record["methods"].values() for k, v in m.items() if k.endswith("_aopc")]

    assert record["n_words"] == 13 and b["source"] == "beam" and record["exact"] is None
    # "random" holds the mean of its orders, so every value here lies within the orders seen
    assert b["seen_lower"] <= min(aopcs) and b["seen_upper"] >= max(aopcs)
    assert b["lower"] == min(b["beam_lower"], b["seen_lower"])
    assert b["upper"] == max(b["beam_upper"], b["seen_upper"])
    assert b["upper"] == pytest.approx(record["methods"]["shap"]["comprehensiveness_aopc"])
    assert b["upper"] > b["beam_upper"] + 0.1
    assert b["widened"] is True


def test_a_random_order_beyond_every_other_moves_the_bound_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On 13 words the beam of 2 misses deleting a, b and c first, and here no method's order
    does it either: occlusion's weights put the group in the middle. A random order that
    deletes the group first scores above every other order, so the upper bound moves out to
    it and every normalized score stays between 0 and 1 (ADR-063)."""
    import news_sentiment.evaluation.faithfulness as faithfulness

    text = group_text(10)  # a b c d0 ... d9
    middle = [0.5, 0.5, 0.5] + [1.0] * 5 + [0.0] * 5
    monkeypatch.setattr(faithfulness, "_weights", lambda *args: (middle, None))
    group_first = list(range(13))
    monkeypatch.setattr(faithfulness, "random_orders", lambda n, key: [group_first] * 10)
    config = EvalConfig(methods=("occlusion",), beam_size=2)

    record = evaluate_headline(text, "s:7", GroupModel(), config)

    b, scores = record["bounds"], record["methods"]
    assert b["source"] == "beam"
    assert b["upper"] == pytest.approx(scores["random"]["comprehensiveness_aopc"])
    assert b["upper"] > max(b["beam_upper"], *scores["occlusion"].values()) + 0.1
    assert b["widened"] is True
    assert scores["random"]["comprehensiveness"] == pytest.approx(1.0)
    for method in scores.values():
        assert 0.0 <= method["comprehensiveness"] <= 1.0
        assert 0.0 <= method["sufficiency"] <= 1.0


def test_the_beam_is_checked_only_where_the_bounds_are_exact() -> None:
    assert EvalConfig().exact_bounds_words == MAX_EXACT_WORDS == 12
    assert EvalConfig().beam_size == 10  # the fallback of the rule fixed before the check
    with pytest.raises(ValueError, match="exact"):
        EvalConfig(exact_max_words=13)
    with pytest.raises(ValueError, match="exact"):
        EvalConfig(exact_bounds_words=MAX_EXACT_WORDS + 1)


def test_a_headline_whose_orders_all_score_alike_is_left_out() -> None:
    """One word has one order, so its bounds are equal and no score is defined."""
    record = evaluate_headline("up", "s:3", AdditiveModel(), CONFIG)

    assert record["bounds"]["equal"] is True
    assert record["methods"]["occlusion"]["comprehensiveness"] is None
    assert record["methods"]["random"]["comprehensiveness"] is None


def test_an_explainer_that_falls_back_to_an_approximation_stops_the_run() -> None:
    """Integrated Gradients needs a Hugging Face model; on any other it labels its occlusion
    fallback an approximation, which must never be scored under IG's name."""
    config = EvalConfig(methods=("integrated_gradients",), beam_size=2)

    with pytest.raises(RuntimeError, match="approximation"):
        evaluate_headline("up gain", "s:4", AdditiveModel(), config)


def test_the_cached_model_scores_each_text_once_and_passes_everything_else_through() -> None:
    inner = AdditiveModel()
    cached = CachedModel(inner)

    first = cached.predict(["up", "gain", "up"])
    second = cached.predict(["gain", "firm"])

    assert inner.calls == 2
    assert [p.probabilities["positive"] for p in first + second] == pytest.approx(
        [0.4, 0.3, 0.4, 0.3, 0.2]
    )
    assert cached.name == "additive" and cached.version == "1"
    assert cached.calls == 2  # passed through to the wrapped model


def _sentfin_space_words() -> list[int]:
    with SENTFIN_TEST.open(encoding="utf-8") as f:
        return [len(json.loads(line)["text"].split()) for line in f if line.strip()]


def test_short_means_no_longer_than_the_longest_sentfin_headline() -> None:
    assert short_limit() == max(_sentfin_space_words()) == 19


def test_the_full_sets_hold_every_test_headline() -> None:
    sets = load_sets(sample_size=0)

    assert len(sets["financial_phrasebank_test"].headlines) == 342
    assert len(sets["sentfin_single_test"].headlines) == 1190
    assert sets["financial_phrasebank_test"].shares == {"all": 1.0}
    assert len(sets["financial_phrasebank_short"].headlines) == 146


def test_the_sample_keeps_every_short_phrasebank_sentence_and_weights_the_rest() -> None:
    sets = load_sets(sample_size=200)
    phrasebank = sets["financial_phrasebank_test"]
    short = sets["financial_phrasebank_short"]

    assert len(phrasebank.headlines) == 200
    assert len(short.headlines) == 146
    assert {h.id for h in short.headlines} <= {h.id for h in phrasebank.headlines}
    assert {h.stratum for h in phrasebank.headlines} == {"short", "long"}
    assert phrasebank.shares == pytest.approx({"short": 146 / 342, "long": 196 / 342})
    assert short.shares == {"all": 1.0}


def test_the_sample_is_a_seeded_random_sample() -> None:
    """Seed 42: the long PhraseBank sentences and the SEntFiN headlines are drawn with
    random.Random(42).sample, so anyone can draw the same ones again."""
    sets = load_sets(sample_size=200)
    with PHRASEBANK_TEST.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    long_ids = [r["id"] for r in rows if len(r["text"].split()) > 19]
    with SENTFIN_TEST.open(encoding="utf-8") as f:
        sentfin_ids = [json.loads(line)["id"] for line in f if line.strip()]

    expected_long = set(random.Random(42).sample(long_ids, 200 - 146))
    expected_sentfin = set(random.Random(42).sample(sentfin_ids, 200))
    got_long = {h.id for h in sets["financial_phrasebank_test"].headlines if h.stratum == "long"}

    assert got_long == expected_long
    assert {h.id for h in sets["sentfin_single_test"].headlines} == expected_sentfin
    assert load_sets(sample_size=200) == sets


def test_a_sample_too_small_for_the_short_sentences_is_refused() -> None:
    with pytest.raises(ValueError, match="short"):
        load_sets(sample_size=100)


def test_the_sets_can_come_from_other_files(tmp_path: Path) -> None:
    """Used by the runtime estimate, which times validation headlines, never test ones."""
    fpb = tmp_path / "fpb.jsonl"
    sf = tmp_path / "sf.jsonl"
    fpb.write_text('{"id": 1, "text": "a b"}\n{"id": 2, "text": "a b c"}\n', encoding="utf-8")
    sf.write_text('{"id": 7, "text": "x y"}\n', encoding="utf-8")

    sets = load_sets(sample_size=0, phrasebank_path=fpb, sentfin_path=sf)

    assert [h.id for h in sets["financial_phrasebank_test"].headlines] == [1, 2]
    # Short now means no longer than the 2 words of this SEntFiN file's longest headline
    assert [h.id for h in sets["financial_phrasebank_short"].headlines] == [1]


def test_the_worked_example_shows_each_deletion_and_matches_the_record() -> None:
    """Occlusion ranks up (0.3), gain (0.2), firm (0.1), today (0); deleting them in that
    order takes P(positive) from 0.7 to 0.4, 0.2, 0.1 and 0.1: drops of 0.3, 0.5, 0.6 and
    0.6, whose mean is the AOPC. No order does better, so the score is 1."""
    from news_sentiment.evaluation.faithfulness import worked_example

    example = worked_example("up gain firm today", "s:1", AdditiveModel(), CONFIG, "occlusion")
    record = evaluate_headline("up gain firm today", "s:1", AdditiveModel(), CONFIG)

    assert example["words"] == ["up", "gain", "firm", "today"]
    assert example["order"] == ["up", "gain", "firm", "today"]
    assert [s["deleted"] for s in example["steps"]] == ["up", "gain", "firm", "today"]
    assert [s["text"] for s in example["steps"]] == ["gain firm today", "firm today", "today", ""]
    assert [s["probability"] for s in example["steps"]] == pytest.approx([0.4, 0.2, 0.1, 0.1])
    assert [s["drop"] for s in example["steps"]] == pytest.approx([0.3, 0.5, 0.6, 0.6])
    assert example["full_value"] == pytest.approx(0.7)
    assert example["aopc"] == pytest.approx(0.5)
    assert example["aopc"] == pytest.approx(
        record["methods"]["occlusion"]["comprehensiveness_aopc"]
    )
    assert example["bounds"] == pytest.approx(
        {"lower": record["bounds"]["lower"], "upper": record["bounds"]["upper"]}
    )
    assert example["normalized"] == pytest.approx(
        record["methods"]["occlusion"]["comprehensiveness"]
    )
    assert example["best_order"] == ["up", "gain", "firm", "today"]
    assert example["worst_order"][0] == "today"


class _SteppedIG:
    """Integrated Gradients as the explainer reports it: weights, and the error of their sum
    against the two ends of the path (ADR-066). The fake model has no gradients."""

    def __init__(self, gap: float, error: float) -> None:
        self.gap, self.error = gap, error

    def explain(self, text: str, model: SentimentModel, target: str) -> Explanation:
        words = [s.token for s in tokenize_with_spans(text)]
        return Explanation(
            text=text,
            model_name=model.name,
            model_version=model.version,
            method="integrated_gradients",
            prediction_label="positive",
            prediction_score=0.0,
            attributions=[TokenAttribution(token=w, weight=EFFECTS.get(w, 0.0)) for w in words],
            target=target,
            ig_endpoint_gap=self.gap,
            ig_sum_error=self.error,
        )


@pytest.mark.parametrize(
    ("gap", "error", "relative"), [(0.2, -0.004, 0.02), (-0.5, 0.05, 0.1), (0.0, 0.001, None)]
)
def test_the_record_keeps_the_error_of_igs_sum_relative_to_the_ends_of_its_path(
    monkeypatch: pytest.MonkeyPatch, gap: float, error: float, relative: float | None
) -> None:
    """Per headline and model: the error of IG's sum, and its size relative to
    F(headline) - F(start of the path), undefined when the two ends score alike."""
    import news_sentiment.evaluation.faithfulness as faithfulness

    real = faithfulness.get_explainer
    stepped = _SteppedIG(gap, error)
    monkeypatch.setattr(
        faithfulness,
        "get_explainer",
        lambda m: stepped if m == "integrated_gradients" else real(m),
    )
    config = EvalConfig(methods=("occlusion", "integrated_gradients"), beam_size=2)

    record = evaluate_headline("up gain firm", "s:1", AdditiveModel(), config)

    check = record["ig_sum"]
    assert (check["endpoint_gap"], check["sum_error"]) == (gap, error)
    if relative is None:
        assert check["relative_error"] is None
    else:
        assert check["relative_error"] == pytest.approx(relative)
    assert evaluate_headline("up gain firm", "s:1", AdditiveModel(), CONFIG)["ig_sum"] is None
