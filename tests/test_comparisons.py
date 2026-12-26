"""The PhraseBank comparisons fixed in ADR-039: paired bootstrap, FinBERT left out."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from news_sentiment.evaluation.benchmarks import BenchmarkItem
from news_sentiment.evaluation.comparisons import compare_models
from news_sentiment.evaluation.metrics import paired_bootstrap_macro_f1_difference
from news_sentiment.evaluation.runner import BenchmarkRunner, ModelEvaluationOutput
from news_sentiment.models.base import Prediction, SentimentModel

LABELS = ["neutral"] * 6 + ["positive"] * 3 + ["negative"] * 3
# What each test double predicts for the twelve sentences above.
PREDICTIONS = {
    "majority": ["neutral"] * 12,
    "tfidf_logreg": ["neutral"] * 5 + ["positive"] * 4 + ["negative"] * 3,
    "vader": ["positive"] * 6 + ["positive"] * 3 + ["neutral"] * 3,
    "roberta": ["neutral"] * 6 + ["positive"] * 3 + ["negative"] * 2 + ["neutral"],
    "finbert": list(LABELS),
}


class ScriptedModel(SentimentModel):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        labels = PREDICTIONS[self._name][: len(texts)]
        return [Prediction(label=lab, score=0.0, probabilities={}) for lab in labels]  # type: ignore[arg-type]


def _items() -> list[BenchmarkItem]:
    return [BenchmarkItem(id=100 + i, text=f"s{i}", label=lab) for i, lab in enumerate(LABELS)]


def _outputs(tmp_path: Path, names: list[str]) -> list[ModelEvaluationOutput]:
    runner = BenchmarkRunner(output_dir=tmp_path)
    return [
        runner.evaluate_model_on_dataset(ScriptedModel(n), "financial_phrasebank", _items())
        for n in names
    ]


def _pairs(comparisons: list[dict[str, Any]], kind: str) -> list[tuple[str, str]]:
    return [(c["model_a"], c["model_b"]) for c in comparisons if c["kind"] == kind]


def test_evaluation_keeps_each_sentence_prediction(tmp_path: Path) -> None:
    (out,) = _outputs(tmp_path, ["tfidf_logreg"])

    assert out.item_ids == [it.id for it in _items()]
    assert out.true_labels == LABELS
    assert out.predicted_labels == PREDICTIONS["tfidf_logreg"]


def test_main_and_exploratory_comparisons_follow_adr_039(tmp_path: Path) -> None:
    outputs = _outputs(tmp_path, ["finbert", "vader", "roberta", "majority", "tfidf_logreg"])

    comparisons = compare_models(outputs, n_resamples=200)

    assert _pairs(comparisons, "main") == [
        ("roberta", "tfidf_logreg"),
        ("fine_tuned", "tfidf_logreg"),
        ("vader", "majority"),
    ]
    assert _pairs(comparisons, "exploratory") == [
        ("tfidf_logreg", "majority"),
        ("vader", "tfidf_logreg"),
        ("roberta", "majority"),
        ("roberta", "vader"),
    ]
    assert not any("finbert" in (c["model_a"], c["model_b"]) for c in comparisons)


def test_a_comparison_holds_the_paired_bootstrap_result(tmp_path: Path) -> None:
    outputs = _outputs(tmp_path, ["roberta", "tfidf_logreg"])

    (main, missing_ft, missing_vader) = [c for c in compare_models(outputs) if c["kind"] == "main"]

    expected = paired_bootstrap_macro_f1_difference(
        LABELS, PREDICTIONS["roberta"], PREDICTIONS["tfidf_logreg"]
    )
    assert main == {"model_a": "roberta", "model_b": "tfidf_logreg", "kind": "main"} | asdict(
        expected
    )
    assert main["n_resamples"] == 10_000
    assert missing_ft["not_run"] == "fine_tuned was not evaluated in this run"
    assert missing_vader["not_run"] == "majority, vader were not evaluated in this run"
    assert "difference" not in missing_ft


def test_comparisons_refuse_predictions_for_different_sentences(tmp_path: Path) -> None:
    a, b = _outputs(tmp_path, ["roberta", "tfidf_logreg"])
    shifted = ModelEvaluationOutput(**{**a.__dict__, "item_ids": [i + 1 for i in a.item_ids]})

    with pytest.raises(ValueError, match="same test sentences"):
        compare_models([shifted, b])


def test_saved_reports_hold_the_comparisons_and_show_finbert_apart(tmp_path: Path) -> None:
    runner = BenchmarkRunner(output_dir=tmp_path)
    outputs = _outputs(tmp_path, ["finbert", "vader", "majority"])

    json_path, md_path = runner.save_reports({"financial_phrasebank": outputs})
    data = json.loads(json_path.read_text())
    md = md_path.read_text()

    assert _pairs(data["comparisons"], "main")[2] == ("vader", "majority")
    assert "finbert" not in json.dumps(data["comparisons"])
    _assert_finbert_apart(md)


def test_evaluation_docs_show_the_comparisons_and_finbert_apart(tmp_path: Path) -> None:
    from scripts.evaluate import build_evaluation_docs_markdown

    runner = BenchmarkRunner(output_dir=tmp_path)
    json_path, _ = runner.save_reports(
        {"financial_phrasebank": _outputs(tmp_path, ["finbert", "vader", "majority"])}
    )

    _assert_finbert_apart(build_evaluation_docs_markdown(json.loads(json_path.read_text())))


def _assert_finbert_apart(md: str) -> None:
    """FinBERT's row sits under its own contamination heading, after every other model."""
    lines = md.splitlines()
    finbert_rows = [i for i, line in enumerate(lines) if line.startswith("|") and "finbert" in line]
    other_rows = [i for i, line in enumerate(lines) if line.startswith("|") and "`vader`" in line]
    heading = next(i for i, line in enumerate(lines) if "Contaminated:" in line)
    assert finbert_rows and other_rows
    assert max(other_rows[:1]) < heading < min(finbert_rows)
    # The comparisons table follows, with the main comparison and its interval.
    comparison = next(line for line in lines if "`vader` vs `majority`" in line)
    assert "Main" in comparison
    assert "[" in comparison
    assert "not run" in next(line for line in lines if "`fine_tuned` vs `tfidf_logreg`" in line)


# --------------------------------------------------------------------------------------
# The documents generated from reports/ (check_claims.py and report_figures.py)
# --------------------------------------------------------------------------------------

RUN = ["finbert", "vader", "roberta", "majority", "tfidf_logreg"]


def _reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[str, Any]]:
    """A reports/ tree from a real save_reports run, with check_claims pointed at it."""
    import scripts.check_claims as check_claims

    runner = BenchmarkRunner(output_dir=tmp_path / "reports" / "eval")
    json_path, _ = runner.save_reports({"financial_phrasebank": _outputs(tmp_path, RUN)})
    monkeypatch.setattr(check_claims, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(check_claims, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(check_claims, "README_FILE", tmp_path / "README.md")
    monkeypatch.setattr(check_claims, "DOCS_DIR", tmp_path / "docs")
    return check_claims, json.loads(json_path.read_text())


def _main(data: dict[str, Any], a: str, b: str) -> dict[str, Any]:
    return next(c for c in data["comparisons"] if (c["model_a"], c["model_b"]) == (a, b))


def _assert_finbert_after_heading(text: str, finbert: str = "FinBERT") -> None:
    lines = text.splitlines()
    heading = next(i for i, line in enumerate(lines) if "Contaminated:" in line)
    rows = [i for i, line in enumerate(lines) if finbert in line and ("|" in line or "&" in line)]
    others = [i for i, line in enumerate(lines) if "VADER" in line and ("|" in line or "&" in line)]
    assert rows and others
    assert others[0] < heading < rows[0]


def test_readme_and_report_show_finbert_apart_and_the_comparisons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_claims, data = _reports(tmp_path, monkeypatch)
    main = _main(data, "roberta", "tfidf_logreg")
    row = (
        f"| Twitter-RoBERTa vs TF-IDF + logistic regression | Main | {main['macro_f1_a']:.3f} | "
        f"{main['macro_f1_b']:.3f} | {main['difference']:+.3f} "
        f"[{main['ci_low']:+.3f}, {main['ci_high']:+.3f}] |"
    )

    for text in (check_claims.generate_readme_results(), check_claims.generate_report_benchmark()):
        _assert_finbert_after_heading(text)
        assert row in text
        assert "not run: fine_tuned was not evaluated in this run" in text
        assert not any("FinBERT vs" in line or "vs FinBERT" in line for line in text.splitlines())


def test_latex_summary_and_audit_give_the_main_comparisons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_claims, data = _reports(tmp_path, monkeypatch)
    main = _main(data, "vader", "majority")

    tex = check_claims.generate_tex_benchmark_summary()
    audit = check_claims.generate_audit_numbers()

    assert f"${main['difference']:+.3f}$ [95\\% CI: ${main['ci_low']:+.3f}, " in tex
    assert "contaminated" in tex.split("FinBERT")[1].split(".")[0].lower()
    assert "| Macro-F1 difference (VADER vs Majority baseline) |" in audit
    assert f"{main['difference']:+.3f} [{main['ci_low']:+.3f}, {main['ci_high']:+.3f}]" in audit


def test_report_figures_tables_show_finbert_apart_and_the_comparisons(tmp_path: Path) -> None:
    from scripts.report_figures import generate_benchmark_table, generate_comparison_table

    from news_sentiment.evaluation.tables import tex_escape

    runner = BenchmarkRunner(output_dir=tmp_path)
    json_path, _ = runner.save_reports({"financial_phrasebank": _outputs(tmp_path, RUN)})
    data = json.loads(json_path.read_text())
    main = _main(data, "roberta", "tfidf_logreg")

    for text in generate_benchmark_table(data):
        _assert_finbert_after_heading(text)
    latex, md = generate_comparison_table(data)
    shown = f"{main['difference']:+.3f} [{main['ci_low']:+.3f}, {main['ci_high']:+.3f}]"
    assert tex_escape(shown) in latex
    assert "Twitter-RoBERTa vs TF-IDF + logistic regression" in md
    assert "FinBERT" not in latex.split("\\caption")[0] + md.split("*")[0]


def test_comparison_numbers_in_documents_must_come_from_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_claims, data = _reports(tmp_path, monkeypatch)
    main = _main(data, "roberta", "tfidf_logreg")
    real = f"| `roberta` vs `tfidf_logreg` | Main | {main['difference']:+.3f} |"
    made_up = f"| `roberta` vs `tfidf_logreg` | Main | {main['difference'] + 0.111:+.3f} |"
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "x.md").write_text(f"{real}\n{made_up}\n", encoding="utf-8")

    errors = check_claims.check_model_numbers()

    assert [e.split(":")[1] for e in errors] == ["2"]


def test_the_generated_latex_summary_passes_the_number_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A main comparison that was not run names fine_tuned; no number may share its line."""
    check_claims, _ = _reports(tmp_path, monkeypatch)
    (tmp_path / "docs").mkdir()
    summary = check_claims.generate_tex_benchmark_summary()
    (tmp_path / "docs" / "x.tex").write_text(summary + "\n", encoding="utf-8")

    assert "fine\\_tuned was not evaluated" in summary
    assert check_claims.check_model_numbers() == []
