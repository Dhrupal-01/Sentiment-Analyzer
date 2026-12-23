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
from tests.faithfulness_fakes import AdditiveModel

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


def test_the_bounds_are_checked_against_the_exact_search_on_short_headlines() -> None:
    record = evaluate_headline("up gain firm today", "s:1", AdditiveModel(), CONFIG)

    assert record["exact"]["lower"] == pytest.approx(record["bounds"]["beam_lower"])
    assert record["exact"]["upper"] == pytest.approx(record["bounds"]["beam_upper"])
    assert record["bounds"]["widened"] is False


def test_long_headlines_get_no_exact_search() -> None:
    text = " ".join(["up", "gain", "firm"] + [f"w{i}" for i in range(8)])  # 11 words
    record = evaluate_headline(text, "s:2", AdditiveModel(), CONFIG)

    assert record["n_words"] == 11
    assert record["exact"] is None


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
