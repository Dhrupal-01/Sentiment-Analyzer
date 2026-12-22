"""Result table 2: accuracy per company decision, next to the best a one-label model can do.

The fixture headlines are made-up strings for the tests only; they are not SEntFiN rows.
"""

import json
import random
from pathlib import Path
from typing import Any

import pytest

from news_sentiment.evaluation.decisions import (
    POSITIVE_AND_NEGATIVE,
    decision_accuracy,
    decision_counts,
    has_positive_and_negative,
)
from news_sentiment.evaluation.runner import BenchmarkRunner
from news_sentiment.evaluation.sentfin import load_set, sentfin_dir
from news_sentiment.models.base import Prediction, SentimentModel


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


# --------------------------------------------------------------------------------------
# Result table 2 in the documents
# --------------------------------------------------------------------------------------


class NeutralModel(SentimentModel):
    """Always predicts neutral: right for 1 of the 4 "mixed" decisions in the fixture."""

    @property
    def name(self) -> str:
        return "fine_tuned"

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        return [Prediction(label="neutral", score=0.0, probabilities={}) for _ in texts]


def _saved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sentfin: Path,
    models: list[SentimentModel] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """reports/ from a run on the fixture sets, with check_claims pointed at it."""
    import scripts.check_claims as check_claims

    from tests.test_sentfin_evaluation import NamedModel, _fpb_items

    runner = BenchmarkRunner(output_dir=tmp_path / "reports" / "eval")
    monkeypatch.setattr(runner, "load_financial_phrasebank_test", _fpb_items)
    models = models or [NamedModel("fine_tuned"), NamedModel("finbert")]
    json_path, _ = runner.save_reports(
        runner.run_all_evaluations(models=models, sentfin_dir=sentfin)
    )
    monkeypatch.setattr(check_claims, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(check_claims, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(check_claims, "README_FILE", tmp_path / "README.md")
    monkeypatch.setattr(check_claims, "DOCS_DIR", tmp_path / "docs")
    (tmp_path / "docs").mkdir()
    return check_claims, json.loads(json_path.read_text(encoding="utf-8"))


def test_table_two_gives_the_ceiling_then_each_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir_fixture: Path
) -> None:
    from news_sentiment.evaluation.tables import decision_table

    _, data = _saved(tmp_path, monkeypatch, sentfin_dir_fixture)
    fine_tuned = {
        name: s["models"]["fine_tuned"]
        for name, s in data["sentfin_decision_accuracy"]["sets"].items()
    }

    lines = decision_table(data)

    assert lines[0] == (
        "| Model | SEntFiN single test (3 headlines, 3 decisions) "
        "| Agree (2 headlines, 4 decisions) | Mixed (2 headlines, 4 decisions) "
        "| Mixed, positive and negative (1 headlines, 2 decisions) |"
    )
    assert lines[2] == "| Ceiling: best one-label model | 1.000 | 1.000 | 0.500 | 0.500 |"
    cells = [
        f"{v['accuracy']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]" for v in fine_tuned.values()
    ]
    assert f"| Fine-tuned DistilRoBERTa | {' | '.join(cells)} |" in lines
    notes = " ".join(line for line in lines if line.startswith("*"))
    assert "resamples of whole headlines" in notes
    assert "exploratory (ADR-049)" in notes


def test_table_two_is_absent_without_decision_results() -> None:
    from news_sentiment.evaluation.tables import decision_table

    assert decision_table({"financial_phrasebank": []}) == []


def test_generated_documents_carry_table_two_and_pass_the_number_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir_fixture: Path
) -> None:
    import scripts.evaluate as evaluate
    from scripts.report_figures import generate_decision_table

    check_claims, data = _saved(tmp_path, monkeypatch, sentfin_dir_fixture)
    ceiling = "| Ceiling: best one-label model |"
    latex, md = generate_decision_table(data)
    documents = {
        "readme.md": check_claims.generate_readme_results(),
        "report.md": check_claims.generate_report_benchmark(),
        "evaluation.md": evaluate.build_evaluation_docs_markdown(data),
        "table.md": md,
    }

    for name, text in documents.items():
        assert ceiling in text, name
        (tmp_path / "docs" / name).write_text(text + "\n", encoding="utf-8")
    assert "Ceiling: best one-label model & 1.000" in latex
    (tmp_path / "docs" / "table.tex").write_text(latex + "\n", encoding="utf-8")
    audit = check_claims.generate_audit_numbers()
    assert "| SEntFiN Decision Accuracy, Mixed (Fine-tuned DistilRoBERTa) |" in audit
    (tmp_path / "docs" / "audit.md").write_text(audit + "\n", encoding="utf-8")
    assert check_claims.check_model_numbers() == []


def test_decision_numbers_in_documents_must_come_from_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir_fixture: Path
) -> None:
    check_claims, data = _saved(tmp_path, monkeypatch, sentfin_dir_fixture, [NeutralModel()])
    mixed = data["sentfin_decision_accuracy"]["sets"]["sentfin_mixed"]["models"]["fine_tuned"]
    assert mixed["accuracy"] == 0.25
    lines = [
        f"| Fine-tuned DistilRoBERTa | {mixed['accuracy']:.3f} |",
        f"| Fine-tuned DistilRoBERTa | {mixed['accuracy'] + 0.123:.3f} |",
    ]
    (tmp_path / "docs" / "x.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    errors = check_claims.check_model_numbers()

    assert [e.split(":")[1] for e in errors] == ["2"]


def test_result_table_two_spans_both_columns_like_the_benchmark_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_dir_fixture: Path
) -> None:
    """Five columns of scores with intervals do not fit one IEEE column."""
    from scripts.report_figures import generate_decision_table

    _, data = _saved(tmp_path, monkeypatch, sentfin_dir_fixture)
    latex = generate_decision_table(data)[0]

    assert latex.startswith("\\begin{table*}[t]")
    assert latex.endswith("\\end{table*}")
