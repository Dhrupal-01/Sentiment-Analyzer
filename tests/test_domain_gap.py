"""Result table 1: the drop from the PhraseBank test split to SEntFiN single test (ADR-049)."""

import json
import random
from pathlib import Path
from typing import Any

import pytest

from news_sentiment.evaluation.benchmarks import BenchmarkItem
from news_sentiment.evaluation.metrics import (
    compute_classification_metrics,
    independent_bootstrap_macro_f1_difference,
)
from news_sentiment.evaluation.runner import BenchmarkRunner, EvaluationOutput
from news_sentiment.models.base import Prediction, SentimentModel

CLASSES = ["positive", "neutral", "negative"]


def _macro_f1(rows: list[tuple[str, str]]) -> float:
    f1s = []
    for c in CLASSES:
        tp = sum(1 for t, p in rows if t == c and p == c)
        fp = sum(1 for t, p in rows if t != c and p == c)
        fn = sum(1 for t, p in rows if t == c and p != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(f1s) / len(f1s)


def _reference(
    a: list[tuple[str, str]], b: list[tuple[str, str]], n: int, seed: int
) -> tuple[float, float]:
    """Each resample draws set A, then set B, each from itself, with replacement."""
    rng = random.Random(seed)
    diffs = sorted(
        _macro_f1(rng.choices(a, k=len(a))) - _macro_f1(rng.choices(b, k=len(b))) for _ in range(n)
    )
    return diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


SET_A = list(
    zip(
        ["positive"] * 4 + ["neutral"] * 4 + ["negative"] * 4,
        ["positive"] * 4 + ["neutral"] * 3 + ["negative"] + ["negative"] * 4,
        strict=True,
    )
)
SET_B = list(
    zip(
        ["positive"] * 5 + ["neutral"] * 6 + ["negative"] * 4,
        ["neutral"] * 2 + ["positive"] * 3 + ["neutral"] * 4 + ["positive"] * 2 + ["negative"] * 4,
        strict=True,
    )
)


def _drop(a: list[tuple[str, str]], b: list[tuple[str, str]], n: int = 400) -> Any:
    return independent_bootstrap_macro_f1_difference(
        [t for t, _ in a], [p for _, p in a], [t for t, _ in b], [p for _, p in b], n, seed=7
    )


def test_drop_resamples_each_set_on_its_own() -> None:
    result = _drop(SET_A, SET_B)

    low, high = _reference(SET_A, SET_B, 400, seed=7)
    assert result.ci_low == pytest.approx(round(low, 4))
    assert result.ci_high == pytest.approx(round(high, 4))
    assert result.macro_f1_a == pytest.approx(round(_macro_f1(SET_A), 4))
    assert result.macro_f1_b == pytest.approx(round(_macro_f1(SET_B), 4))
    assert result.difference == pytest.approx(round(_macro_f1(SET_A) - _macro_f1(SET_B), 4))
    assert (result.n_resamples, result.seed, result.confidence_level) == (400, 7, 0.95)


def test_drop_accepts_sets_of_different_sizes_and_refuses_an_empty_one() -> None:
    assert len(SET_A) != len(SET_B)
    with pytest.raises(ValueError, match="empty"):
        _drop(SET_A, [])


def test_drop_of_two_perfect_sets_is_zero() -> None:
    perfect_a = [(t, t) for t, _ in SET_A]
    perfect_b = [(t, t) for t, _ in SET_B]

    result = _drop(perfect_a, perfect_b)

    assert (result.difference, result.ci_low, result.ci_high) == (0.0, 0.0, 0.0)


# --------------------------------------------------------------------------------------
# The saved results: which models get a drop, and which kind it is
# --------------------------------------------------------------------------------------

FPB_LABELS = ["neutral"] * 6 + ["positive"] * 3 + ["negative"] * 3
SENTFIN_LABELS = ["neutral"] * 4 + ["positive"] * 4 + ["negative"] * 4


class EchoModel(SentimentModel):
    """Predicts each sentence's label from its text: correct on 'gold:' texts, else neutral."""

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        labels = [t.split(":")[1] if t.startswith("gold:") else "neutral" for t in texts]
        return [Prediction(label=lab, score=0.0, probabilities={}) for lab in labels]  # type: ignore[arg-type]


def _results(tmp_path: Path, names: list[str]) -> tuple[BenchmarkRunner, dict[str, Any]]:
    runner = BenchmarkRunner(output_dir=tmp_path)
    fpb = [
        BenchmarkItem(id=i, text=f"gold:{lab}:{i}", label=lab) for i, lab in enumerate(FPB_LABELS)
    ]
    sentfin = [
        BenchmarkItem(id=100 + i, text=f"s{i}", label=lab) for i, lab in enumerate(SENTFIN_LABELS)
    ]
    results: dict[str, list[EvaluationOutput]] = {
        "financial_phrasebank": [],
        "sentfin_single_test": [],
    }
    for name in names:
        model = EchoModel(name)
        if name != "tfidf_logreg_sentfin":
            results["financial_phrasebank"].append(
                runner.evaluate_model_on_dataset(model, "financial_phrasebank", fpb)
            )
        results["sentfin_single_test"].append(
            runner.evaluate_model_on_dataset(model, "sentfin_single_test", sentfin)
        )
    return runner, results


def test_saved_results_give_the_drop_of_each_model_scored_on_both_sets(tmp_path: Path) -> None:
    names = ["majority", "fine_tuned", "finbert", "tfidf_logreg_sentfin"]
    runner, results = _results(tmp_path, names)

    json_path, _ = runner.save_reports(results)

    drops = json.loads(json_path.read_text(encoding="utf-8"))["phrasebank_to_sentfin_drop"]
    assert drops["from"] == "financial_phrasebank"
    assert drops["to"] == "sentfin_single_test"
    models = drops["models"]
    assert set(models) == {"majority", "fine_tuned", "finbert"}
    assert models["fine_tuned"]["kind"] == "main"
    assert models["majority"]["kind"] == "exploratory"
    fpb_f1 = compute_classification_metrics(FPB_LABELS, FPB_LABELS).macro_f1
    sentfin_f1 = compute_classification_metrics(SENTFIN_LABELS, ["neutral"] * 12).macro_f1
    assert models["fine_tuned"]["macro_f1_a"] == pytest.approx(fpb_f1)
    assert models["fine_tuned"]["macro_f1_b"] == pytest.approx(sentfin_f1)
    assert models["fine_tuned"]["difference"] == pytest.approx(round(fpb_f1 - sentfin_f1, 4))
    assert models["fine_tuned"]["n_resamples"] == 10_000
    assert models["fine_tuned"]["seed"] == 42


def test_finbert_drop_is_not_reported(tmp_path: Path) -> None:
    """Its PhraseBank score was measured on its own training data (ADR-049)."""
    runner, results = _results(tmp_path, ["fine_tuned", "finbert"])

    json_path, _ = runner.save_reports(results)

    finbert = json.loads(json_path.read_text())["phrasebank_to_sentfin_drop"]["models"]["finbert"]
    assert "difference" not in finbert
    assert "Financial PhraseBank" in finbert["not_reported"]


def test_no_drop_without_sentfin_results(tmp_path: Path) -> None:
    runner, results = _results(tmp_path, ["fine_tuned"])
    del results["sentfin_single_test"]

    json_path, _ = runner.save_reports(results)

    assert "phrasebank_to_sentfin_drop" not in json.loads(json_path.read_text())


def test_main_drop_is_kept_as_not_run_when_fine_tuned_was_not_evaluated(tmp_path: Path) -> None:
    runner, results = _results(tmp_path, ["majority"])

    json_path, _ = runner.save_reports(results)

    models = json.loads(json_path.read_text())["phrasebank_to_sentfin_drop"]["models"]
    assert models["fine_tuned"] == {
        "kind": "main",
        "not_run": "fine_tuned was not evaluated on both sets in this run",
    }


# --------------------------------------------------------------------------------------
# The comparisons on SEntFiN single test fixed in ADR-049
# --------------------------------------------------------------------------------------

SENTFIN_NAMES = ["majority", "tfidf_logreg", "fine_tuned", "finbert", "tfidf_logreg_sentfin"]


def _sentfin_comparisons(tmp_path: Path) -> list[dict[str, Any]]:
    runner, results = _results(tmp_path, SENTFIN_NAMES)
    json_path, _ = runner.save_reports(results)
    comparisons: list[dict[str, Any]] = json.loads(json_path.read_text())["sentfin_comparisons"]
    return comparisons


def test_sentfin_main_comparisons_follow_adr_049(tmp_path: Path) -> None:
    comparisons = _sentfin_comparisons(tmp_path)

    main = [(c["model_a"], c["model_b"]) for c in comparisons if c["kind"] == "main"]
    assert main == [
        ("fine_tuned", "tfidf_logreg"),
        ("fine_tuned_sentfin", "fine_tuned"),
        ("fine_tuned_sentfin", "tfidf_logreg_sentfin"),
    ]
    not_run = {(c["model_a"], c["model_b"]): c.get("not_run") for c in comparisons}
    assert not_run[("fine_tuned", "tfidf_logreg")] is None
    assert not_run[("fine_tuned_sentfin", "fine_tuned")] == (
        "fine_tuned_sentfin was not evaluated in this run"
    )


def test_finbert_takes_part_in_the_sentfin_comparisons(tmp_path: Path) -> None:
    """It is contaminated on the PhraseBank only (ADR-049), so on SEntFiN it is compared."""
    comparisons = _sentfin_comparisons(tmp_path)

    exploratory = {(c["model_a"], c["model_b"]) for c in comparisons if c["kind"] == "exploratory"}
    assert ("finbert", "fine_tuned") in exploratory
    assert ("tfidf_logreg_sentfin", "finbert") in exploratory
    assert ("fine_tuned", "tfidf_logreg") not in exploratory


def test_a_sentfin_comparison_holds_the_paired_bootstrap_result(tmp_path: Path) -> None:
    from news_sentiment.evaluation.metrics import paired_bootstrap_macro_f1_difference

    runner, results = _results(tmp_path, SENTFIN_NAMES)
    by_name = {o.model_name: o for o in results["sentfin_single_test"]}
    json_path, _ = runner.save_reports(results)
    saved = json.loads(json_path.read_text())["sentfin_comparisons"]

    entry = next(c for c in saved if (c["model_a"], c["model_b"]) == ("fine_tuned", "tfidf_logreg"))
    expected = paired_bootstrap_macro_f1_difference(
        by_name["fine_tuned"].true_labels,
        by_name["fine_tuned"].predicted_labels,
        by_name["tfidf_logreg"].predicted_labels,
    )
    assert entry["difference"] == expected.difference
    assert (entry["ci_low"], entry["ci_high"]) == (expected.ci_low, expected.ci_high)


def test_phrasebank_comparisons_still_follow_adr_039(tmp_path: Path) -> None:
    runner, results = _results(tmp_path, SENTFIN_NAMES)
    json_path, _ = runner.save_reports(results)

    saved = json.loads(json_path.read_text())["comparisons"]
    main = [(c["model_a"], c["model_b"]) for c in saved if c["kind"] == "main"]
    assert main == [
        ("roberta", "tfidf_logreg"),
        ("fine_tuned", "tfidf_logreg"),
        ("vader", "majority"),
    ]
    assert all("finbert" not in (c["model_a"], c["model_b"]) for c in saved)


# --------------------------------------------------------------------------------------
# check_claims: SEntFiN numbers in the documents must come from reports/
# --------------------------------------------------------------------------------------


class ScriptedModel(SentimentModel):
    """Correct on the PhraseBank; on SEntFiN correct if trained on it, else always neutral."""

    def __init__(self, name: str, version: str = "1") -> None:
        self._name = name
        self._version = version

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    def predict(self, texts: list[str]) -> list[Prediction]:
        labels = []
        for text in texts:
            gold = text.split(":")[1]
            correct = text.startswith("fpb:") or self._name.endswith("_sentfin")
            labels.append(gold if correct else "neutral")
        return [Prediction(label=lab, score=0.0, probabilities={}) for lab in labels]  # type: ignore[arg-type]


SEEDED_SHA = "ab" * 32


def _claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentfin_model: bool = False
) -> tuple[Any, dict[str, Any]]:
    """reports/ from a save_reports run on both sets, with check_claims pointed at it.

    The model fine-tuned on SEntFiN is not run, unless sentfin_model: then it is scored with
    weights whose SHA-256 is SEEDED_SHA.
    """
    import scripts.check_claims as check_claims

    runner = BenchmarkRunner(output_dir=tmp_path / "reports" / "eval")
    fpb = [
        BenchmarkItem(id=i, text=f"fpb:{lab}:{i}", label=lab) for i, lab in enumerate(FPB_LABELS)
    ]
    sentfin = [
        BenchmarkItem(id=100 + i, text=f"sf:{lab}:{i}", label=lab)
        for i, lab in enumerate(SENTFIN_LABELS)
    ]
    results: dict[str, list[EvaluationOutput]] = {
        "financial_phrasebank": [],
        "sentfin_single_test": [],
    }
    names = ["majority", "tfidf_logreg", "fine_tuned", "finbert", "tfidf_logreg_sentfin"]
    if sentfin_model:
        names.append("fine_tuned_sentfin")
    for name in names:
        version = f"{name}@sha256:{SEEDED_SHA}" if name == "fine_tuned_sentfin" else "1"
        model = ScriptedModel(name, version)
        if not name.endswith("_sentfin"):
            results["financial_phrasebank"].append(
                runner.evaluate_model_on_dataset(model, "financial_phrasebank", fpb)
            )
        results["sentfin_single_test"].append(
            runner.evaluate_model_on_dataset(model, "sentfin_single_test", sentfin)
        )
    not_run = {} if sentfin_model else {"fine_tuned_sentfin": "no weights"}
    json_path, _ = runner.save_reports(results, not_run=not_run)
    monkeypatch.setattr(check_claims, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(check_claims, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(check_claims, "README_FILE", tmp_path / "README.md")
    monkeypatch.setattr(check_claims, "DOCS_DIR", tmp_path / "docs")
    (tmp_path / "docs").mkdir()
    return check_claims, json.loads(json_path.read_text())


def _error_lines(check_claims: Any, tmp_path: Path, *lines: str) -> list[str]:
    (tmp_path / "docs" / "x.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [e.split(":")[1] for e in check_claims.check_model_numbers()]


def test_number_check_tells_the_sentfin_baseline_from_the_phrasebank_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_claims, data = _claims(tmp_path, monkeypatch)
    by_name = {o["model_name"]: o for o in data["sentfin_single_test"]}
    # The lower end of each model's own interval: comparisons hold their macro-F1 for both.
    own = by_name["tfidf_logreg_sentfin"]["metrics"]["bootstrap_ci_macro_f1"][0]
    other = by_name["tfidf_logreg"]["metrics"]["bootstrap_ci_macro_f1"][0]
    assert f"{own:.3f}" != f"{other:.3f}"

    errors = _error_lines(
        check_claims,
        tmp_path,
        f"| TF-IDF + logistic regression (SEntFiN) | {own:.3f} |",
        f"| TF-IDF + logistic regression (SEntFiN) | {other:.3f} |",
        f"| `tfidf_logreg_sentfin` | {own:.3f} |",
    )

    assert errors == ["2"]


def test_drop_numbers_in_documents_must_come_from_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_claims, data = _claims(tmp_path, monkeypatch)
    drop = data["phrasebank_to_sentfin_drop"]["models"]["fine_tuned"]
    real = f"{drop['difference']:+.3f} [{drop['ci_low']:+.3f}, {drop['ci_high']:+.3f}]"

    errors = _error_lines(
        check_claims,
        tmp_path,
        f"| Fine-tuned DistilRoBERTa | {real} |",
        f"| Fine-tuned DistilRoBERTa | {drop['difference'] - 0.111:+.3f} |",
    )

    assert errors == ["2"]


def test_sentfin_comparison_numbers_count_as_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_claims, data = _claims(tmp_path, monkeypatch)
    entry = next(
        c
        for c in data["sentfin_comparisons"]
        if (c["model_a"], c["model_b"]) == ("tfidf_logreg_sentfin", "finbert")
    )

    errors = _error_lines(
        check_claims,
        tmp_path,
        f"| `tfidf_logreg_sentfin` vs `finbert` | Exploratory | {entry['difference']:+.3f} |",
    )

    assert errors == []


# --------------------------------------------------------------------------------------
# Result table 1 in the documents
# --------------------------------------------------------------------------------------


def _row(lines: list[str], name: str) -> str:
    return next(line for line in lines if line.startswith(f"| {name} |"))


def _cell(entry: dict[str, Any]) -> str:
    m = entry["metrics"]
    lo, hi = m["bootstrap_ci_macro_f1"]
    return f"{m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]"


def test_table_one_gives_both_test_sets_and_the_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from news_sentiment.evaluation.tables import domain_gap_table

    _, data = _claims(tmp_path, monkeypatch)
    fpb = {o["model_name"]: o for o in data["financial_phrasebank"]}
    sentfin = {o["model_name"]: o for o in data["sentfin_single_test"]}
    drop = data["phrasebank_to_sentfin_drop"]["models"]["fine_tuned"]

    lines = domain_gap_table(data)

    assert "Financial PhraseBank test (N=12)" in lines[0]
    assert "SEntFiN single test (N=12)" in lines[0]
    assert _row(lines, "Fine-tuned DistilRoBERTa") == (
        f"| Fine-tuned DistilRoBERTa | Trained on PhraseBank train | {_cell(fpb['fine_tuned'])} | "
        f"{_cell(sentfin['fine_tuned'])} | {drop['difference']:+.3f} "
        f"[{drop['ci_low']:+.3f}, {drop['ci_high']:+.3f}] (main) |"
    )
    assert _row(lines, "FinBERT") == (
        f"| FinBERT | Trained on PhraseBank | {_cell(fpb['finbert'])} (contaminated) | "
        f"{_cell(sentfin['finbert'])} | not reported |"
    )
    assert _row(lines, "TF-IDF + logistic regression (SEntFiN)") == (
        "| TF-IDF + logistic regression (SEntFiN) | Trained on SEntFiN single train | — | "
        f"{_cell(sentfin['tfidf_logreg_sentfin'])} | — |"
    )
    from news_sentiment.models.catalog import display_name

    not_run_cells = _row(lines, display_name("fine_tuned_sentfin")).strip("|").split("|")
    assert not_run_cells[3].strip() == "not run"
    assert "Constant baseline (always neutral)" in _row(lines, "Majority baseline")


def test_table_one_notes_say_how_the_drop_was_resampled_and_who_is_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from news_sentiment.evaluation.tables import domain_gap_table

    _, data = _claims(tmp_path, monkeypatch)

    notes = " ".join(line for line in domain_gap_table(data) if line.startswith("*"))

    assert "draw each test set on its own" in notes
    assert "ADR-049" in notes
    assert "its drop is not reported" in notes
    assert "most common label in SEntFiN single train is positive" in notes
    assert "not evaluated in this run: fine_tuned_sentfin (no weights)" in notes.replace("`", "")


def test_table_one_is_absent_without_sentfin_results() -> None:
    from news_sentiment.evaluation.tables import domain_gap_table

    assert domain_gap_table({"financial_phrasebank": []}) == []


def test_generated_documents_carry_table_one_and_pass_the_number_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.evaluate as evaluate
    from scripts.report_figures import generate_domain_gap_table

    check_claims, data = _claims(tmp_path, monkeypatch)
    drop = data["phrasebank_to_sentfin_drop"]["models"]["fine_tuned"]
    shown = f"{drop['difference']:+.3f} [{drop['ci_low']:+.3f}, {drop['ci_high']:+.3f}]"
    tex_shown = f"${drop['difference']:+.3f}$ [95\\% CI: ${drop['ci_low']:+.3f}, "
    latex, md = generate_domain_gap_table(data)
    documents = {
        "readme.md": check_claims.generate_readme_results(),
        "report.md": check_claims.generate_report_benchmark(),
        "audit.md": check_claims.generate_audit_numbers(),
        "evaluation.md": evaluate.build_evaluation_docs_markdown(data),
        "table.md": md,
        "table.tex": latex,
        "summary.tex": check_claims.generate_tex_benchmark_summary(),
    }

    for name, text in documents.items():
        assert (tex_shown if name == "summary.tex" else shown) in text, name
        (tmp_path / "docs" / name).write_text(text + "\n", encoding="utf-8")
    assert "### Comparisons (SEntFiN Single Test)" in documents["readme.md"]
    assert "fixed in ADR-049" in documents["readme.md"]
    assert check_claims.check_model_numbers() == []


# The model fine-tuned on SEntFiN: its seeds' mean and std next to its best seed (as Phase 1B
# shows them for the model fine-tuned on the PhraseBank), from reports/training_sentfin/.


def _seed_summary(tmp_path: Path, sha: str = SEEDED_SHA, run_mode: str = "real") -> None:
    path = tmp_path / "reports" / "training_sentfin" / "run_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "provenance": {"run_mode": run_mode},
        "dataset": "sentfin_single",
        "best_seed": 43,
        "seeds": [42, 43, 44],
        "sentfin_single_test_metrics": {
            "macro_f1_mean": 0.7777,
            "macro_f1_std": 0.0123,
            "accuracy_mean": 0.7,
            "accuracy_std": 0.01,
        },
        "best_checkpoint_sha256": sha,
    }
    path.write_text(json.dumps(summary), encoding="utf-8")


def _seeds_cell(row: str) -> str:
    """The cell after the SEntFiN score: model, training, PhraseBank, SEntFiN, seeds, drop."""
    return row.strip("|").split("|")[4].strip()


def test_table_one_shows_the_sentfin_model_seed_mean_and_std_next_to_its_best_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from news_sentiment.models.catalog import display_name

    check_claims, data = _claims(tmp_path, monkeypatch, sentfin_model=True)
    _seed_summary(tmp_path)
    best = next(o for o in data["sentfin_single_test"] if o["model_name"] == "fine_tuned_sentfin")
    name = display_name("fine_tuned_sentfin")

    for doc in (check_claims.generate_readme_results(), check_claims.generate_report_benchmark()):
        # Result table 1 only: the PhraseBank benchmark table before it has rows of its own.
        lines = doc.split("Result Table 1")[1].splitlines()
        assert (
            "| SEntFiN single test (N=12) | SEntFiN single test, 3 seeds (μ ± σ) | Drop, "
            in next(line for line in lines if "Financial PhraseBank test (N=" in line)
        )
        assert f"| {_cell(best)} | 0.778 ± 0.012 | — |" in _row(lines, name)
        assert _seeds_cell(_row(lines, "Fine-tuned DistilRoBERTa")) == "—"
        assert _seeds_cell(_row(lines, "TF-IDF + logistic regression (SEntFiN)")) == "—"
        assert (
            f"*{name} is seed 43 of seeds 42, 43, 44, chosen on SEntFiN validation Macro-F1; "
            "SEntFiN test played no part in the choice." in doc
        )
    assert (
        f"{name} is seed 43 of seeds 42, 43, 44, chosen on SEntFiN validation Macro-F1; over the "
        "3 seeds, its SEntFiN single test Macro-F1 is $0.778 \\pm 0.012$"
        in check_claims.generate_tex_benchmark_summary()
    )


def test_sentfin_seed_mean_and_std_pass_the_number_check_and_others_do_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_claims, _ = _claims(tmp_path, monkeypatch, sentfin_model=True)
    _seed_summary(tmp_path)
    for name, text in {
        "readme.md": check_claims.generate_readme_results(),
        "report.md": check_claims.generate_report_benchmark(),
        "summary.tex": check_claims.generate_tex_benchmark_summary(),
    }.items():
        (tmp_path / "docs" / name).write_text(text + "\n", encoding="utf-8")

    assert check_claims.check_model_numbers() == []
    errors = _error_lines(
        check_claims, tmp_path, "| DistilRoBERTa fine-tuned on SEntFiN | 0.779 ± 0.012 |"
    )
    assert errors == ["1"]


@pytest.mark.parametrize(
    "summary",
    [
        pytest.param({"sha": "cd" * 32}, id="other weights"),
        pytest.param({"run_mode": "dry_run"}, id="not a real run"),
        pytest.param(None, id="no summary"),
    ],
)
def test_sentfin_seed_stats_are_left_out_unless_the_summary_is_of_the_scored_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, summary: dict[str, str] | None
) -> None:
    check_claims, _ = _claims(tmp_path, monkeypatch, sentfin_model=True)
    if summary is not None:
        _seed_summary(tmp_path, **summary)

    assert "seeds (μ ± σ)" not in check_claims.generate_readme_results()
    assert "seeds (μ ± σ)" not in check_claims.generate_report_benchmark()
    assert "SEntFiN validation" not in check_claims.generate_tex_benchmark_summary()


def test_report_figures_writes_no_domain_gap_table_without_sentfin() -> None:
    from scripts.report_figures import generate_domain_gap_table

    assert generate_domain_gap_table({"financial_phrasebank": []}) == ("", "")


# --------------------------------------------------------------------------------------
# docs/EVALUATION.md says what was run on real headlines, and nothing is left "pending"
# --------------------------------------------------------------------------------------


def _intro(doc: str) -> str:
    return doc.split("## 2.")[0]


def test_evaluation_doc_names_sentfin_once_models_ran_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.evaluate as evaluate

    _, data = _claims(tmp_path, monkeypatch)
    doc = evaluate.build_evaluation_docs_markdown(data)

    assert "SEntFiN" in _intro(doc)
    assert "Result Table 1" in _intro(doc)
    assert "None has been run yet" not in doc
    assert "pending" not in doc.lower()


def test_evaluation_doc_gives_the_reason_sentfin_was_not_run() -> None:
    import scripts.evaluate as evaluate

    reason = "not requested in this run (--no-sentfin given)"
    doc = evaluate.build_evaluation_docs_markdown(
        {"financial_phrasebank": [], "not_run": {"sentfin": reason}}
    )

    assert f"Not run: {reason}." in _intro(doc)
    assert "Result Table 1" not in _intro(doc)


def test_evaluation_doc_says_the_in_domain_set_was_dropped() -> None:
    import scripts.evaluate as evaluate

    doc = evaluate.build_evaluation_docs_markdown({"financial_phrasebank": []})

    assert "ADR-047" in _intro(doc)
    assert "None has been run yet" not in doc


def test_evaluation_doc_says_finbert_is_contaminated_on_the_phrasebank_only() -> None:
    """ADR-049: on SEntFiN it takes part in the comparisons; its drop is not reported."""
    import scripts.evaluate as evaluate

    doc = evaluate.build_evaluation_docs_markdown({"financial_phrasebank": []})
    notice = next(line for line in doc.splitlines() if "Contamination Notice" in line)

    assert "left out of every comparison on the Financial PhraseBank" in notice
    assert "ADR-049" in notice


def test_evaluation_doc_describes_sentfin_and_its_labels() -> None:
    import scripts.evaluate as evaluate

    doc = evaluate.build_evaluation_docs_markdown({"financial_phrasebank": []})
    section = doc.split("### 2.3 SEntFiN 1.0")[1].split("\n## ")[0]

    assert "doi.org/10.1002/asi.24634" in section
    assert "MIT" in section
    assert "The Economic Times" in section
    assert "a company, not the headline" in section
    assert "docs/DATA_CARD.md" in section


def test_evaluation_doc_without_a_training_summary_says_nothing_is_pending() -> None:
    import scripts.evaluate as evaluate

    doc = evaluate.build_evaluation_docs_markdown({"financial_phrasebank": []})

    assert "pending" not in doc.lower()


# --------------------------------------------------------------------------------------
# The domain-gap figure: both test sets, for each model whose drop is reported
# --------------------------------------------------------------------------------------


def _figure(data: dict[str, Any]) -> str:
    from scripts.report_figures import generate_tikz_figures

    return generate_tikz_figures({}, {}, {}, data)["fig_domain_gap.tex"]


def test_domain_gap_figure_plots_both_test_sets_for_each_reported_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, data = _claims(tmp_path, monkeypatch)
    figure = _figure(data)
    plot = figure.split("\\caption")[0]

    for name, display in (("majority", "Majority baseline"), ("fine_tuned", "Fine-tuned")):
        fpb = next(o for o in data["financial_phrasebank"] if o["model_name"] == name)
        sentfin = next(o for o in data["sentfin_single_test"] if o["model_name"] == name)
        assert f"{display}" in plot
        assert f", {fpb['metrics']['macro_f1']:.3f})" in plot
        assert f", {sentfin['metrics']['macro_f1']:.3f})" in plot
    assert "FinBERT" not in plot
    assert "(SEntFiN)" not in plot
    assert "SEntFiN single test" in plot
    assert "pending" not in figure.lower()
    assert "\\label{fig:domain_gap}" in figure


def test_domain_gap_figure_without_sentfin_gives_the_reason() -> None:
    reason = "not requested in this run (--no-sentfin given)"
    figure = _figure({"financial_phrasebank": [], "not_run": {"sentfin": reason}})

    assert "Not run: not requested in this run" in figure
    assert "pending" not in figure.lower()
    assert "\\label{fig:domain_gap}" in figure


def test_tex_sentence_for_a_model_not_run_ends_with_one_full_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A saved reason that ends with a full stop gets no second one."""
    from news_sentiment.evaluation.tables import domain_gap_tex_sentences

    _, data = _claims(tmp_path, monkeypatch)
    data["not_run"] = {"fine_tuned_sentfin": "Could not load: no weights."}

    sentences = domain_gap_tex_sentences(data)

    assert "DistilRoBERTa fine-tuned on SEntFiN was not run: Could not load: no weights." in (
        sentences
    )


def test_result_table_one_spans_both_columns_like_the_benchmark_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Five columns of scores with intervals do not fit one IEEE column."""
    from scripts.report_figures import generate_domain_gap_table

    _, data = _claims(tmp_path, monkeypatch)
    latex = generate_domain_gap_table(data)[0]

    assert latex.startswith("\\begin{table*}[t]")
    assert latex.endswith("\\end{table*}")
