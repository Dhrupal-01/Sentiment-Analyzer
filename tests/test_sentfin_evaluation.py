"""Models are scored on the SEntFiN sets, each under its own key (ADR-049).

The fixture headlines below are made-up strings for the tests only; they are not SEntFiN rows.
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from news_sentiment.evaluation.benchmarks import BenchmarkItem
from news_sentiment.evaluation.contamination import check_contamination
from news_sentiment.evaluation.runner import (
    SENTFIN_KEYS,
    BenchmarkRunner,
    ModelEvaluationOutput,
    PredictionOnlyOutput,
)
from news_sentiment.models.base import Prediction, SentimentModel

SINGLE_TEST = [
    {"id": 1, "text": "alpha up", "label": "positive", "entities": {"Alpha": "positive"}},
    {"id": 2, "text": "beta flat", "label": "neutral", "entities": {"Beta": "neutral"}},
    {"id": 3, "text": "gamma down", "label": "negative", "entities": {"Gamma": "negative"}},
]
AGREE = [
    {
        "id": 10,
        "text": "alpha and beta up",
        "label": "positive",
        "entities": {"Alpha": "positive", "Beta": "positive"},
    },
    {
        "id": 11,
        "text": "gamma and delta flat",
        "label": "neutral",
        "entities": {"Gamma": "neutral", "Delta": "neutral"},
    },
]
MIXED = [
    {
        "id": 20,
        "text": "alpha up, beta down",
        "entities": {"Alpha": "positive", "Beta": "negative"},
    },
    {
        "id": 21,
        "text": "gamma up, delta flat",
        "entities": {"Gamma": "positive", "Delta": "neutral"},
    },
]


TRAIN = [
    {"id": 30, "text": "delta up", "label": "positive", "entities": {"Delta": "positive"}},
    {"id": 31, "text": "eta down", "label": "negative", "entities": {"Eta": "negative"}},
]
VAL = [{"id": 40, "text": "theta flat", "label": "neutral", "entities": {"Theta": "neutral"}}]


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def sentfin_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "sentfin"
    directory.mkdir()
    _write(directory / "train.jsonl", TRAIN)
    _write(directory / "val.jsonl", VAL)
    _write(directory / "test.jsonl", SINGLE_TEST)
    _write(directory / "agree.jsonl", AGREE)
    _write(directory / "mixed.jsonl", MIXED)
    return directory


class NamedModel(SentimentModel):
    """Always predicts positive, under any name."""

    def __init__(self, name: str = "fixed") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        probabilities = {"negative": 0.0, "neutral": 0.0, "positive": 1.0}
        return [Prediction(label="positive", score=1.0, probabilities=probabilities) for _ in texts]


def _fpb_items() -> list[BenchmarkItem]:
    labels = ["positive", "neutral", "negative"]
    return [BenchmarkItem(id=i, text=f"sentence {i}", label=labels[i % 3]) for i in range(6)]


def _runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BenchmarkRunner:
    runner = BenchmarkRunner(output_dir=tmp_path / "out")
    monkeypatch.setattr(runner, "load_financial_phrasebank_test", _fpb_items)
    return runner


def test_runner_scores_each_model_on_the_sentfin_sets_under_their_own_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir: Path
) -> None:
    runner = _runner(tmp_path, monkeypatch)

    results = runner.run_all_evaluations(models=[NamedModel()], sentfin_dir=sentfin_dir)

    assert SENTFIN_KEYS == ("sentfin_single_test", "sentfin_agree", "sentfin_mixed")
    assert set(results) == {"financial_phrasebank", *SENTFIN_KEYS}
    single, agree = results["sentfin_single_test"][0], results["sentfin_agree"][0]
    assert isinstance(single, ModelEvaluationOutput)
    assert single.item_ids == [1, 2, 3]
    assert single.true_labels == ["positive", "neutral", "negative"]
    assert single.metrics.sample_size == 3
    assert isinstance(agree, ModelEvaluationOutput)
    assert agree.item_ids == [10, 11]
    assert agree.true_labels == ["positive", "neutral"]


def test_mixed_headlines_get_predictions_and_no_headline_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir: Path
) -> None:
    """A "mixed" headline has a label per company and none of its own (ADR-046)."""
    runner = _runner(tmp_path, monkeypatch)

    results = runner.run_all_evaluations(models=[NamedModel()], sentfin_dir=sentfin_dir)

    (mixed,) = results["sentfin_mixed"]
    assert isinstance(mixed, PredictionOnlyOutput)
    assert mixed.item_ids == [20, 21]
    assert mixed.predicted_labels == ["positive", "positive"]
    assert not hasattr(mixed, "metrics")


def test_models_trained_on_sentfin_are_scored_on_sentfin_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir: Path
) -> None:
    runner = _runner(tmp_path, monkeypatch)
    models = [NamedModel("fixed"), NamedModel("tfidf_logreg_sentfin")]

    results = runner.run_all_evaluations(models=models, sentfin_dir=sentfin_dir)

    assert [o.model_name for o in results["financial_phrasebank"]] == ["fixed"]
    for key in SENTFIN_KEYS:
        assert [o.model_name for o in results[key]] == ["fixed", "tfidf_logreg_sentfin"]


def test_runner_leaves_sentfin_out_without_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _runner(tmp_path, monkeypatch)

    results = runner.run_all_evaluations(models=[NamedModel()])

    assert set(results) == {"financial_phrasebank"}


def test_finbert_is_contaminated_on_the_phrasebank_only() -> None:
    """Its model card names the PhraseBank as its labelled data, not SEntFiN (ADR-049)."""
    assert check_contamination("finbert", "financial_phrasebank").is_contaminated
    for key in SENTFIN_KEYS:
        assert not check_contamination("finbert", key).is_contaminated


def test_reports_record_the_hash_of_every_dataset_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir: Path
) -> None:
    runner = _runner(tmp_path, monkeypatch)
    results = runner.run_all_evaluations(models=[NamedModel()], sentfin_dir=sentfin_dir)

    json_path, _ = runner.save_reports(results)

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    hashes = saved["provenance"]["dataset_sha256_by_key"]
    for key, name in zip(SENTFIN_KEYS, ("test", "agree", "mixed"), strict=True):
        digest = hashlib.sha256((sentfin_dir / f"{name}.jsonl").read_bytes()).hexdigest()
        assert hashes[key] == digest
    assert saved["sentfin_mixed"][0]["predicted_labels"] == ["positive", "positive"]
    assert "metrics" not in saved["sentfin_mixed"][0]


def test_runner_markdown_names_the_sentfin_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir: Path
) -> None:
    runner = _runner(tmp_path, monkeypatch)
    results = runner.run_all_evaluations(models=[NamedModel("finbert")], sentfin_dir=sentfin_dir)

    text = runner.render_markdown_report(results)

    assert "SEntFiN single (test, N=3)" in text
    assert "SEntFiN agree (N=2)" in text
    sentfin_rows = [line for line in text.splitlines() if line.startswith("| SEntFiN")]
    assert sentfin_rows
    assert all("ontaminated" not in line for line in sentfin_rows)


def _evaluate_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "evaluate.py",
        "--models",
        "fixed",
        "--output-dir",
        str(tmp_path),
        "--docs-path",
        str(tmp_path / "EVALUATION.md"),
        *extra,
    ]


def test_evaluate_main_scores_the_sentfin_sets_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir: Path
) -> None:
    import scripts.evaluate as evaluate

    monkeypatch.setattr(evaluate, "init_db", lambda: None)
    monkeypatch.setattr(evaluate, "ensure_financial_phrasebank", lambda: {})
    monkeypatch.setattr(evaluate, "get_model", lambda name: NamedModel(name))
    monkeypatch.setattr(evaluate, "list_models", lambda: ["fixed"])
    monkeypatch.setattr(
        BenchmarkRunner, "load_financial_phrasebank_test", lambda self: _fpb_items()
    )
    monkeypatch.setattr(sys, "argv", _evaluate_argv(tmp_path, "--sentfin-dir", str(sentfin_dir)))

    assert evaluate.main() == 0

    saved = json.loads((tmp_path / "benchmark_results.json").read_text(encoding="utf-8"))
    for key in SENTFIN_KEYS:
        assert [o["model_name"] for o in saved[key]] == ["fixed"]
    assert "sentfin" not in saved.get("not_run", {})


def test_evaluate_main_records_sentfin_as_not_run_when_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.evaluate as evaluate

    monkeypatch.setattr(evaluate, "init_db", lambda: None)
    monkeypatch.setattr(evaluate, "ensure_financial_phrasebank", lambda: {})
    monkeypatch.setattr(evaluate, "get_model", lambda name: NamedModel(name))
    monkeypatch.setattr(evaluate, "list_models", lambda: ["fixed"])
    monkeypatch.setattr(
        BenchmarkRunner, "load_financial_phrasebank_test", lambda self: _fpb_items()
    )
    monkeypatch.setattr(sys, "argv", _evaluate_argv(tmp_path, "--no-sentfin"))

    assert evaluate.main() == 0

    saved = json.loads((tmp_path / "benchmark_results.json").read_text(encoding="utf-8"))
    assert not set(SENTFIN_KEYS) & set(saved)
    assert saved["not_run"]["sentfin"] == "not requested in this run (--no-sentfin given)"


def test_fine_tuned_is_also_run_on_every_single_headline_for_the_adr_045_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir: Path
) -> None:
    """Its predictions on train, val and test are kept for that test only, not as a result."""
    runner = _runner(tmp_path, monkeypatch)
    models = [NamedModel("fine_tuned"), NamedModel("vader")]
    results = runner.run_all_evaluations(models=models, sentfin_dir=sentfin_dir)

    json_path, _ = runner.save_reports(results)

    assert "sentfin_single_all" not in results
    saved = json.loads(json_path.read_text(encoding="utf-8"))["sentfin_single_all"]
    assert saved["model_name"] == "fine_tuned"
    assert saved["item_ids"] == [30, 31, 40, 1, 2, 3]
    assert saved["true_labels"] == [
        "positive",
        "negative",
        "neutral",
        "positive",
        "neutral",
        "negative",
    ]
    assert saved["predicted_labels"] == ["positive"] * 6
    assert "metrics" not in saved
    assert "ADR-045" in saved["used_by"]


def test_evaluate_main_needs_every_sentfin_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir: Path
) -> None:
    import scripts.evaluate as evaluate

    (sentfin_dir / "train.jsonl").unlink()
    monkeypatch.setattr(evaluate, "init_db", lambda: None)
    monkeypatch.setattr(evaluate, "ensure_financial_phrasebank", lambda: {})
    monkeypatch.setattr(evaluate, "get_model", lambda name: NamedModel(name))
    monkeypatch.setattr(evaluate, "list_models", lambda: ["fixed"])
    monkeypatch.setattr(
        BenchmarkRunner, "load_financial_phrasebank_test", lambda self: _fpb_items()
    )
    monkeypatch.setattr(sys, "argv", _evaluate_argv(tmp_path, "--sentfin-dir", str(sentfin_dir)))

    assert evaluate.main() == 0

    saved = json.loads((tmp_path / "benchmark_results.json").read_text(encoding="utf-8"))
    assert "train.jsonl" in saved["not_run"]["sentfin"]
