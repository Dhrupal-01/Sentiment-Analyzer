"""Result table 2: accuracy per company decision, next to the best a one-label model can do.

The fixture headlines are made-up strings for the tests only; they are not SEntFiN rows.
"""

import json
import random
from pathlib import Path

import pytest

from news_sentiment.evaluation.decisions import (
    POSITIVE_AND_NEGATIVE,
    decision_accuracy,
    decision_counts,
    has_positive_and_negative,
)
from news_sentiment.evaluation.sentfin import load_set, sentfin_dir


def test_a_decision_is_correct_when_the_headline_label_matches_the_company_label() -> None:
    assert decision_counts({"A": "positive", "B": "negative"}, "positive") == (1, 1, 2)
    assert decision_counts({"A": "positive", "B": "positive", "C": "neutral"}, "neutral") == (
        1,
        2,
        3,
    )
    assert decision_counts({"A": "negative"}, "negative") == (1, 1, 1)


def test_the_ceiling_of_headlines_with_one_label_each_is_one() -> None:
    entities = [{"A": "positive"}, {"B": "neutral", "C": "neutral"}]

    result = decision_accuracy(["negative", "neutral"], entities, n_resamples=50)

    assert result.ceiling == 1.0
    assert result.accuracy == pytest.approx(2 / 3, abs=1e-4)
    assert (result.headlines, result.decisions) == (2, 3)


def _reference_interval(rows: list[tuple[int, int]], n: int, seed: int) -> tuple[float, float]:
    """Resample whole headlines: all of a headline's decisions move together."""
    rng = random.Random(seed)
    values = []
    for _ in range(n):
        sample = rng.choices(rows, k=len(rows))
        values.append(sum(c for c, _ in sample) / sum(t for _, t in sample))
    values.sort()
    return values[int(0.025 * n)], values[int(0.975 * n) - 1]


def test_accuracy_interval_resamples_whole_headlines() -> None:
    entities = [
        {"A": "positive", "B": "negative"},
        {"C": "positive", "D": "neutral", "E": "neutral"},
        {"F": "negative"},
        {"G": "neutral", "H": "positive"},
        {"I": "negative", "J": "negative"},
    ]
    predicted = ["positive", "neutral", "positive", "neutral", "negative"]

    result = decision_accuracy(predicted, entities, n_resamples=300, seed=5)

    rows = [decision_counts(e, p)[::2] for e, p in zip(entities, predicted, strict=True)]
    low, high = _reference_interval(rows, 300, seed=5)
    assert (result.ci_low, result.ci_high) == (round(low, 4), round(high, 4))
    assert result.accuracy == round((1 + 2 + 0 + 1 + 2) / 10, 4)
    assert result.ceiling == round((1 + 2 + 1 + 1 + 2) / 10, 4)
    assert (result.n_resamples, result.seed, result.confidence_level) == (300, 5, 0.95)


def test_positive_and_negative_means_both_labels_among_the_companies() -> None:
    assert has_positive_and_negative({"A": "positive", "B": "negative", "C": "neutral"})
    assert not has_positive_and_negative({"A": "positive", "B": "neutral"})
    assert POSITIVE_AND_NEGATIVE == "sentfin_mixed_positive_and_negative"


def test_the_mixed_set_has_as_many_positive_and_negative_headlines_as_its_metadata() -> None:
    """Reads the committed headline labels only: no model runs."""
    directory = sentfin_dir()
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    mixed = load_set(directory / "mixed.jsonl")

    count = sum(has_positive_and_negative(r["entities"]) for r in mixed)

    assert count == meta["sets"]["mixed"]["with_positive_and_negative"]


# --------------------------------------------------------------------------------------
# The saved results
# --------------------------------------------------------------------------------------


def test_saved_results_give_each_model_decision_accuracy_on_four_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir_fixture: Path
) -> None:
    from tests.test_sentfin_evaluation import NamedModel, _runner

    runner = _runner(tmp_path, monkeypatch)
    results = runner.run_all_evaluations(models=[NamedModel()], sentfin_dir=sentfin_dir_fixture)

    json_path, _ = runner.save_reports(results)

    saved = json.loads(json_path.read_text(encoding="utf-8"))["sentfin_decision_accuracy"]
    sets = saved["sets"]
    assert list(sets) == [
        "sentfin_single_test",
        "sentfin_agree",
        "sentfin_mixed",
        "sentfin_mixed_positive_and_negative",
    ]
    # The test double always says "positive".
    assert sets["sentfin_single_test"]["models"]["fixed"]["accuracy"] == round(1 / 3, 4)
    assert sets["sentfin_single_test"]["ceiling"] == 1.0
    assert sets["sentfin_agree"]["models"]["fixed"]["accuracy"] == 0.5
    assert sets["sentfin_agree"]["ceiling"] == 1.0
    assert sets["sentfin_mixed"]["models"]["fixed"]["accuracy"] == 0.5
    assert sets["sentfin_mixed"]["ceiling"] == 0.5
    pos_neg = sets["sentfin_mixed_positive_and_negative"]
    assert (pos_neg["headlines"], pos_neg["decisions"]) == (1, 2)
    assert pos_neg["models"]["fixed"]["accuracy"] == 0.5
    assert (saved["n_resamples"], saved["seed"]) == (1000, 42)


def test_no_decision_accuracy_without_sentfin_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_sentfin_evaluation import NamedModel, _runner

    runner = _runner(tmp_path, monkeypatch)
    json_path, _ = runner.save_reports(runner.run_all_evaluations(models=[NamedModel()]))

    assert "sentfin_decision_accuracy" not in json.loads(json_path.read_text())


@pytest.fixture
def sentfin_dir_fixture(tmp_path: Path) -> Path:
    from tests.test_sentfin_evaluation import AGREE, MIXED, SINGLE_TEST, _write

    directory = tmp_path / "sentfin"
    directory.mkdir()
    _write(directory / "test.jsonl", SINGLE_TEST)
    _write(directory / "agree.jsonl", AGREE)
    _write(directory / "mixed.jsonl", MIXED)
    return directory
