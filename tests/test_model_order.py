"""Every report table lists the models in one shared order, with honest training labels."""

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from news_sentiment.evaluation.benchmarks import BenchmarkItem
from news_sentiment.evaluation.runner import BenchmarkRunner, ModelEvaluationOutput
from news_sentiment.models.base import Prediction, SentimentModel
from news_sentiment.models.catalog import DISPLAY_NAMES, MODEL_ORDER, TRAINING, ordered

# Deliberately out of order, as a run with --models in any order would give them.
RUN_ORDER = ["finbert", "vader", "tfidf_logreg", "majority", "roberta"]
EXPECTED = ["majority", "tfidf_logreg", "vader", "roberta", "finbert"]


class NamedModel(SentimentModel):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        probabilities = {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
        return [Prediction(label="neutral", score=0.0, probabilities=probabilities) for _ in texts]


def _results(tmp_path: Path) -> dict[str, list[ModelEvaluationOutput]]:
    runner = BenchmarkRunner(output_dir=tmp_path)
    labels = ["positive", "neutral", "negative"]
    items = [BenchmarkItem(id=i, text=f"sentence {i}", label=labels[i % 3]) for i in range(9)]
    outputs = [
        runner.evaluate_model_on_dataset(NamedModel(n), "financial_phrasebank", items)
        for n in RUN_ORDER
    ]
    return {"financial_phrasebank": outputs}


def _rows(text: str) -> dict[str, str]:
    """The first table row (Markdown or LaTeX) naming each model, by display name or `key`."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        if not (line.startswith("|") or " & " in line):
            continue
        for key in RUN_ORDER:
            if key not in found and (DISPLAY_NAMES[key] in line or f"`{key}`" in line):
                found[key] = line
    return found


def _assert_order_and_labels(text: str) -> None:
    rows = _rows(text)
    positions = [text.index(rows[k]) for k in EXPECTED]
    assert positions == sorted(positions), f"rows out of order in:\n{text}"
    assert "zero-shot" not in rows["tfidf_logreg"].lower()
    assert "zero-shot" not in rows["majority"].lower()
    assert TRAINING["tfidf_logreg"] in rows["tfidf_logreg"]
    assert TRAINING["majority"] in rows["majority"]
    assert TRAINING["roberta"] in rows["roberta"]


def test_the_catalog_covers_every_registered_model() -> None:
    # A fresh interpreter: other tests register throwaway models in this one.
    code = "from news_sentiment.models.registry import list_models; print(*list_models())"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert set(MODEL_ORDER) == set(out.stdout.split())
    assert set(DISPLAY_NAMES) == set(MODEL_ORDER) == set(TRAINING)
    assert ordered(RUN_ORDER) == EXPECTED
    assert ordered(["zeta", "vader", "alpha"]) == ["vader", "alpha", "zeta"]


def test_runner_report_follows_the_shared_order(tmp_path: Path) -> None:
    results = _results(tmp_path)

    _assert_order_and_labels(BenchmarkRunner(output_dir=tmp_path).render_markdown_report(results))


def test_evaluation_docs_follow_the_shared_order(tmp_path: Path) -> None:
    from scripts.evaluate import build_evaluation_docs_markdown

    data = {k: [asdict(o) for o in v] for k, v in _results(tmp_path).items()}

    _assert_order_and_labels(build_evaluation_docs_markdown(data))


def test_report_figures_tables_follow_the_shared_order(tmp_path: Path) -> None:
    from scripts.report_figures import generate_benchmark_table

    data = {k: [asdict(o) for o in v] for k, v in _results(tmp_path).items()}
    latex, md = generate_benchmark_table(data)
    _assert_order_and_labels(latex)
    _assert_order_and_labels(md)


def test_the_faithfulness_tables_follow_the_shared_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.report_figures import generate_faithfulness_table

    from tests.faithfulness_fakes import fake_run

    # Run in the reverse of MODEL_ORDER: the results file lists fine_tuned first
    faith = fake_run(tmp_path, monkeypatch, names=("fine_tuned", "roberta"))
    assert list(faith["models"]) == ["fine_tuned", "roberta"]

    for text in generate_faithfulness_table(faith):
        lines = [line for line in text.splitlines() if line.startswith("|") or " & " in line]
        first = {
            key: next(i for i, line in enumerate(lines) if DISPLAY_NAMES[key] in line)
            for key in ("roberta", "fine_tuned")
        }
        assert first["roberta"] < first["fine_tuned"], text


def test_check_claims_tables_follow_the_shared_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.check_claims as check_claims

    data: dict[str, Any] = {k: [asdict(o) for o in v] for k, v in _results(tmp_path).items()}
    data["provenance"] = {"run_mode": "real"}
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "benchmark_results.json").write_text(json.dumps(data))
    monkeypatch.setattr(check_claims, "REPORTS_DIR", tmp_path)

    _assert_order_and_labels(check_claims.generate_readme_results())
    _assert_order_and_labels(check_claims.generate_report_benchmark())


def test_models_trained_on_sentfin_are_named_and_labelled() -> None:
    """They are scored on the SEntFiN sets only (ADR-049), and their label says so."""
    from news_sentiment.models.catalog import SENTFIN_TRAINED

    assert {"tfidf_logreg_sentfin", "fine_tuned_sentfin"} <= SENTFIN_TRAINED
    assert SENTFIN_TRAINED.issubset(MODEL_ORDER)
    for name in SENTFIN_TRAINED:
        assert "SEntFiN" in TRAINING[name]
        assert "SEntFiN" in DISPLAY_NAMES[name]


@pytest.mark.parametrize("name", MODEL_ORDER)
def test_check_claims_reads_each_display_name_as_its_own_model(name: str) -> None:
    """A table row is checked against the model it names, and no other."""
    from scripts.check_claims import _models_named

    assert _models_named(DISPLAY_NAMES[name]) == [name]
