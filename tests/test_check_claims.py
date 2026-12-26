"""Tests for scripts/check_claims.py marker synchronisation."""

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from news_sentiment.evaluation import faithfulness_tables as tables
from tests.faithfulness_fakes import fake_run

GENERATED_DOCS = (
    "README.md",
    "docs/MODEL_CARD.md",
    "docs/TRAINING.md",
    "docs/AUDIT.md",
    "docs/DATA_CARD.md",
    "docs/report/REPORT.md",
    "docs/report/main.tex",
    "docs/EXPLAINABILITY.md",
)
PHRASEBANK = "data/benchmarks/financial_phrasebank"
SENTFIN = "data/benchmarks/sentfin"


def _copy_generated_docs(repo: Path, dest: Path) -> None:
    for name in GENERATED_DOCS:
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(repo / name, dest / name)
    for data in (PHRASEBANK, SENTFIN):
        shutil.copytree(repo / data, dest / data, ignore=shutil.ignore_patterns("raw"))


def _use_tree(monkeypatch: pytest.MonkeyPatch, check_claims: object, root: Path) -> None:
    monkeypatch.setattr(check_claims, "ROOT_DIR", root)
    monkeypatch.setattr(check_claims, "REPORTS_DIR", root / "reports")
    monkeypatch.setattr(check_claims, "README_FILE", root / "README.md")
    monkeypatch.setattr(check_claims, "DOCS_DIR", root / "docs")


def test_update_handles_backslashes_in_generated_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real training results render LaTeX such as $\\mu \\pm \\sigma$; --update must not crash."""
    import scripts.check_claims as check_claims

    repo = Path.cwd()
    shutil.copytree(repo / "reports", tmp_path / "reports")
    (tmp_path / "docs").mkdir()
    _copy_generated_docs(repo, tmp_path)

    split = {"macro_f1_mean": 0.8, "macro_f1_std": 0.01, "accuracy_mean": 0.85}
    split["accuracy_std"] = 0.01
    seed_row = {"seed": 42, "val_macro_f1": 0.8, "val_accuracy": 0.85}
    seed_row.update({"test_macro_f1": 0.8, "test_accuracy": 0.85, "checkpoint_path": "x"})
    summary = {
        "provenance": {"run_mode": "real"},
        "best_seed": 42,
        "per_seed_results": [seed_row],
        "validation_metrics": split,
        "financial_phrasebank_test_metrics": split,
        "in_domain_news_test_metrics": None,
        "domain_gap": None,
    }
    (tmp_path / "reports" / "training").mkdir(exist_ok=True)
    (tmp_path / "reports" / "training" / "run_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )

    monkeypatch.setattr(check_claims, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(check_claims, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(check_claims, "README_FILE", tmp_path / "README.md")
    monkeypatch.setattr(check_claims, "DOCS_DIR", tmp_path / "docs")

    assert "\\mu" in check_claims.generate_model_card_results()

    check_claims.check_marker_sections(update=True)

    assert check_claims.check_marker_sections(update=False) == []
    card = (tmp_path / "docs" / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "$\\mu \\pm \\sigma$" in card


def test_check_claims_fails_on_local_home_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path under a home directory in reports/ or docs/ would publish a local username."""
    import scripts.check_claims as check_claims

    (tmp_path / "reports" / "eval").mkdir(parents=True)
    (tmp_path / "docs" / "report").mkdir(parents=True)
    (tmp_path / "reports" / "eval" / "a.json").write_text('{"why": "C:\\\\Users\\\\bob\\\\m"}')
    (tmp_path / "docs" / "b.md").write_text("weights in /Users/alice/models\n")
    (tmp_path / "docs" / "report" / "c.tex").write_text("cache at /home/carol/.cache\n")
    (tmp_path / "docs" / "clean.md").write_text("weights in models/fine_tuned/best\n")
    monkeypatch.setattr(check_claims, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(check_claims, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(check_claims, "DOCS_DIR", tmp_path / "docs")

    errors = check_claims.check_no_local_paths()

    assert len(errors) == 3
    joined = "\n".join(errors)
    for name in ("reports/eval/a.json", "docs/b.md", "docs/report/c.tex"):
        assert name in joined
    assert "clean.md" not in joined


def test_report_audit_and_latex_numbers_are_generated_from_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed result in reports/ makes REPORT.md, main.tex and AUDIT.md stale until --update."""
    import scripts.check_claims as check_claims

    repo = Path.cwd()
    shutil.copytree(repo / "reports", tmp_path / "reports")
    _copy_generated_docs(repo, tmp_path)
    _use_tree(monkeypatch, check_claims, tmp_path)
    assert check_claims.check_marker_sections(update=False) == []

    bench_path = tmp_path / "reports" / "eval" / "benchmark_results.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    vader = bench["financial_phrasebank"][0]
    vader["metrics"]["accuracy"] = 0.6123
    vader["error_analysis"]["total_errors"] = 133
    bench_path.write_text(json.dumps(bench), encoding="utf-8")
    # A normalized AOPC results file, written by the real script on made-up headlines
    faith = fake_run(tmp_path, monkeypatch)

    stale = "\n".join(check_claims.check_marker_sections(update=False))
    for name in (
        "README.md",
        "docs/report/REPORT.md",
        "docs/report/main.tex",
        "docs/AUDIT.md",
        "docs/EXPLAINABILITY.md",
    ):
        assert name in stale

    check_claims.check_marker_sections(update=True)

    assert check_claims.check_marker_sections(update=False) == []
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    report = (tmp_path / "docs/report/REPORT.md").read_text(encoding="utf-8")
    tex = (tmp_path / "docs/report/main.tex").read_text(encoding="utf-8")
    audit = (tmp_path / "docs/AUDIT.md").read_text(encoding="utf-8")
    explain = (tmp_path / "docs/EXPLAINABILITY.md").read_text(encoding="utf-8")
    for text, accuracy in ((report, "61.2%"), (tex, "61.2\\%"), (audit, "61.2%")):
        assert accuracy in text
    assert "| 133 |" in audit
    assert tables.explainability_results(faith) in explain
    assert tables.worked_example_section(faith) in explain
    assert "\n".join(tables.readme_section(faith)) in readme
    assert tables.report_section(faith) in report
    assert tables.tex_summary(faith) in tex
    assert tables.audit_rows(faith) and all(row in audit for row in tables.audit_rows(faith))
    for text in (readme, report, tex, audit, explain):
        assert tables.PENDING not in text and "% Faithful" not in text


@pytest.mark.parametrize("ig", [False, True])
def test_every_generated_faithfulness_number_passes_the_number_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ig: bool
) -> None:
    """Once the documents are generated from normalized AOPC results, the number check
    finds each of their numbers in reports/: in Table 3, the comparisons, the exclusions,
    the beam check, the worked example and, where IG ran, the error of its sum."""
    import scripts.check_claims as check_claims

    repo = Path.cwd()
    shutil.copytree(repo / "reports", tmp_path / "reports")
    _copy_generated_docs(repo, tmp_path)
    shutil.copy(repo / "docs/DECISIONS.md", tmp_path / "docs/DECISIONS.md")
    _use_tree(monkeypatch, check_claims, tmp_path)
    faith = fake_run(tmp_path, monkeypatch, ig=ig)
    assert (faith["results"]["ig_sum"] is not None) == ig
    check_claims.check_marker_sections(update=True)
    assert check_claims.check_marker_sections(update=False) == []

    assert _on_generated_lines(check_claims.check_model_numbers(), tmp_path) == []

    # A wrong number in a generated section is still caught
    report = tmp_path / "docs/report/REPORT.md"
    text = report.read_text(encoding="utf-8")
    first = re.compile(r"\d\.\d{3}").search(text, text.index("BEGIN:generated:report_faithfulness"))
    assert first is not None
    report.write_text(text[: first.start()] + "9.999" + text[first.end() :], encoding="utf-8")
    assert _on_generated_lines(check_claims.check_model_numbers(), tmp_path) != []


def _on_generated_lines(errors: list[str], root: Path) -> list[str]:
    """The errors on a line of a generated section. Prose outside the markers, such as the
    conclusion, cites the real run, which a test of a made-up run replaces; the tests of the
    conclusion and of the faithfulness prose check it against the real run."""
    kept = []
    for error in errors:
        rel, line = error.split(":", 2)[:2]
        text = (root / rel).read_text(encoding="utf-8")
        spans = [
            (text[: m.start()].count("\n") + 1, text[: m.end()].count("\n") + 1)
            for m in GENERATED.finditer(text)
        ]
        if any(first <= int(line) <= last for first, last in spans):
            kept.append(error)
    return kept


def test_the_old_faithfulness_run_is_shown_nowhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A results file without normalized AOPC results gives the pending line, and none of its
    numbers or models not run (ADR-062)."""
    import scripts.check_claims as check_claims

    old = {
        "models": {"vader": {"occlusion": {"deletion_aopc_gain": 0.2725, "pct_faithful": 73.3}}},
        "not_run": {"finbert": "not requested in this run"},
    }
    path = tmp_path / "reports" / "explainability" / "faithfulness_results.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(old), encoding="utf-8")
    _use_tree(monkeypatch, check_claims, tmp_path)

    readme = check_claims.generate_readme_results()

    assert tables.PENDING in readme
    for text in (
        readme,
        check_claims.generate_report_faithfulness(),
        check_claims.generate_tex_faithfulness_summary(),
        check_claims.generate_audit_numbers(),
    ):
        assert "0.2725" not in text and "73.3" not in text
        assert "% Faithful" not in text and "Percent Faithful" not in text
    assert "- `finbert`" not in readme  # the old run's models not run


def test_readme_lists_the_models_reports_record_as_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The README's not-run list comes from not_run in reports/, with each reason."""
    import scripts.check_claims as check_claims

    repo = Path.cwd()
    shutil.copytree(repo / "reports", tmp_path / "reports")
    _use_tree(monkeypatch, check_claims, tmp_path)
    bench_path = tmp_path / "reports" / "eval" / "benchmark_results.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    bench["not_run"] = {"roberta": "Could not load: no weights"}
    bench_path.write_text(json.dumps(bench), encoding="utf-8")

    readme = check_claims.generate_readme_results()

    assert "- `roberta`: Could not load: no weights" in readme
    assert "PyTorch/transformers" not in readme


def test_latex_end_markers_comment_out_nothing() -> None:
    """In LaTeX, % comments out the rest of its line, so a marker line must hold only the marker."""
    import re

    tex = Path("docs/report/main.tex").read_text(encoding="utf-8")
    markers = re.findall(r"^%.*generated:.*$", tex, flags=re.MULTILINE)

    assert markers
    assert [m for m in markers if not re.fullmatch(r"% (BEGIN|END):generated:\w+", m)] == []


def _tree_with_doc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, doc: str, name: str = "docs/x.md"
) -> object:
    import scripts.check_claims as check_claims

    shutil.copytree(Path.cwd() / "reports", tmp_path / "reports")
    (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / name).write_text(doc, encoding="utf-8")
    _use_tree(monkeypatch, check_claims, tmp_path)
    return check_claims


def _without_faithfulness(tmp_path: Path) -> None:
    """Remove the copied faithfulness results, so a test about other numbers does not depend
    on the values the real run holds."""
    (tmp_path / "reports" / "explainability" / "faithfulness_results.json").unlink(missing_ok=True)


def _keep_only(tmp_path: Path, keep: list[str], not_run: list[str]) -> None:
    """Make the copied benchmark results hold only `keep`, with `not_run` recorded as not run,
    so a test does not depend on which models the real reports/ hold.

    The copied faithfulness results go as well: their averages over the models cannot be cut
    down to `keep`, so no kept model may have them.
    """
    faith_path = tmp_path / "reports" / "explainability" / "faithfulness_results.json"
    if faith_path.exists():
        faith = json.loads(faith_path.read_text(encoding="utf-8"))
        scored = set((faith.get("results") or {}).get("scores", {}))
        assert not scored & set(keep), f"faithfulness results for kept models {scored & set(keep)}"
    _without_faithfulness(tmp_path)
    bench_path = tmp_path / "reports" / "eval" / "benchmark_results.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    for key, items in list(bench.items()):
        if isinstance(items, list) and key != "comparisons":
            bench[key] = [i for i in items if i.get("model_name") in keep]
    bench.pop("comparisons", None)
    bench.pop("sentfin_comparisons", None)
    by_model = [
        bench.get("without_near_duplicates", {}).get("models", {}),
        bench.get("phrasebank_to_sentfin_drop", {}).get("models", {}),
        *(s["models"] for s in bench.get("sentfin_decision_accuracy", {}).get("sets", {}).values()),
    ]
    for models in by_model:
        for name in list(models):
            if name not in keep:
                del models[name]
    if bench.get("sentfin_single_all", {}).get("model_name") not in keep:
        bench.pop("sentfin_single_all", None)
    bench["not_run"] = dict.fromkeys(not_run, "not requested in this run")
    bench_path.write_text(json.dumps(bench), encoding="utf-8")
    # The training summary also gives fine_tuned results, so it goes when fine_tuned is kept out.
    if "fine_tuned" not in keep:
        shutil.rmtree(tmp_path / "reports" / "training", ignore_errors=True)


def test_numbers_for_a_model_that_did_not_run_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model under not_run has no results, so no document may give numbers for it."""
    doc = "\n".join(
        [
            "| `roberta` | `occlusion` | 0.1111 | 1.0% |",
            "FinBERT reached a Macro-F1 of 0.2222 here.",
            "Fine-tuned DistilRoBERTa & 0.3333 & 0.4444 \\\\",
            "FinBERT (Araci, 2019), arXiv:1908.10063, has about 110M parameters.",
            "FinBERT's faithfulness is in Section 7.2, and its accuracy in Section~4.1.",
            "- `roberta`: not requested in this run",
        ]
    )
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)
    _keep_only(tmp_path, ["vader"], ["roberta", "finbert", "fine_tuned"])

    errors = check_claims.check_model_numbers()

    assert len(errors) == 3
    assert "docs/x.md:1" in errors[0] and "'roberta'" in errors[0] and "not_run" in errors[0]
    assert "docs/x.md:2" in errors[1] and "'finbert'" in errors[1]
    assert "docs/x.md:3" in errors[2] and "'fine_tuned'" in errors[2]


def test_a_reported_model_row_must_match_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Numbers in a model's table row must be values from its entries in reports/."""
    doc = "\n".join(
        [
            "| VADER | 59.1% | 0.507 [0.446, 0.569] | 140 |",
            "| VADER (Baseline) | 54.7% | 0.507 [0.447, 0.564] | 155 |",
            "| `vader` | `shap` | 59.1% |",
        ]
    )
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc, "CHANGELOG.md")

    errors = check_claims.check_model_numbers()

    assert [e.split(":")[1] for e in errors] == ["2", "2", "2", "2", "3"]
    assert {"'54.7%'", "'0.447'", "'0.564'", "'155'"} <= {e.split()[-1] for e in errors[:4]}
    assert "'shap'" in errors[4]


def test_a_real_result_is_never_banned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A model can really score 0.875: if reports/ say so, the documents may say so too."""
    check_claims = _tree_with_doc(tmp_path, monkeypatch, "| VADER | 87.5% | 0.875 |")
    bench_path = tmp_path / "reports" / "eval" / "benchmark_results.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    vader = next(i for i in bench["financial_phrasebank"] if i["model_name"] == "vader")
    vader["metrics"].update(accuracy=0.875, macro_f1=0.875)
    bench_path.write_text(json.dumps(bench), encoding="utf-8")

    assert check_claims.check_model_numbers() == []
    assert not hasattr(check_claims, "FORBIDDEN_PATTERN")


def test_the_documents_in_the_repository_pass() -> None:
    import scripts.check_claims as check_claims

    assert check_claims.check_model_numbers() == []


def test_prose_results_for_a_model_must_come_from_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sentence naming a model with results and a metric may only use its numbers in reports/."""
    doc = "\n".join(
        [
            "VADER reaches 71.9% accuracy.",
            "",
            "On the test split, VADER has a Macro-F1",
            "of 0.612, which is not in reports/.",
            "",
            "VADER has a Macro-F1 of 0.612.",
            "% BEGIN:generated:x",
            "VADER reaches 71.9% accuracy",
            "",
            "VADER reaches 59.1% accuracy and a Macro-F1 of 0.507 [95% CI: 0.446, 0.569].",
            "",
            "VADER uses thresholds of ±0.05: positive if the compound score is at least 0.05.",
            "",
            "Its deletion AOPC gain was +0.2725 for VADER occlusion: the old run, no longer read.",
        ]
    )
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)

    errors = check_claims.check_model_numbers()

    assert errors == [
        "docs/x.md:1: a number not in reports/ for vader '71.9%'",
        "docs/x.md:3: a number not in reports/ for vader '0.612'",
        "docs/x.md:6: a number not in reports/ for vader '0.612'",
        "docs/x.md:8: a number not in reports/ for vader '71.9%'",
        "docs/x.md:14: a number not in reports/ for vader '+0.2725'",
    ]


def _faith_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, doc: str, ig: bool = False
) -> tuple[Any, Any]:
    """A tree with the real reports/, a normalized AOPC results file from the real script on
    made-up headlines (roberta and fine_tuned, with IG if ig), the real DECISIONS.md and
    `doc`."""
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)
    faith = fake_run(tmp_path, monkeypatch, ig=ig)
    shutil.copy(Path.cwd() / "docs/DECISIONS.md", tmp_path / "docs/DECISIONS.md")
    return check_claims, faith


def _faith_cell(r: dict[str, Any], sign: str = "") -> str:
    def f(x: float) -> str:
        return format(0.0 if abs(x) < 0.0005 else x, f"{sign}.3f")

    return f"{f(r['mean'])} [{f(r['ci_low'])}, {f(r['ci_high'])}]"


def test_a_faithfulness_row_must_match_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows of Table 3 are checked against the model they name, the pooled rows against the
    pooled results, and a method a model has no results for is caught."""
    import scripts.check_claims as cc

    check_claims, faith = _faith_tree(tmp_path, monkeypatch, "")
    scores = faith["results"]["scores"]
    shap = _faith_cell(scores["roberta"]["sentfin_single_test"]["shap"]["comprehensiveness"])
    rnd = _faith_cell(scores["roberta"]["sentfin_single_test"]["random"]["comprehensiveness"])
    pooled = _faith_cell(scores["pooled"]["sentfin_single_test"]["occlusion"]["comprehensiveness"])
    doc = "\n".join(
        [
            f"| Twitter-RoBERTa | SHAP | {shap} |",
            f"| Twitter-RoBERTa | Random orders | {rnd} |",
            f"| Averaged over the two models | Occlusion | {pooled} |",
            "| Twitter-RoBERTa | Integrated Gradients | 0.4321 |",
            "| Averaged over the two models | Occlusion | 0.4321 |",
            "| VADER | Random orders | 59.1% |",
        ]
    )
    (tmp_path / "docs/x.md").write_text(doc, encoding="utf-8")

    errors = [e for e in cc.check_model_numbers() if e.startswith("docs/x.md")]

    assert errors == [
        "docs/x.md:4: no faithfulness results in reports/ for roberta with 'integrated_gradients'",
        "docs/x.md:4: a number not in reports/ for roberta '0.4321'",
        "docs/x.md:5: a number not in reports/ for pooled '0.4321'",
        "docs/x.md:6: no faithfulness results in reports/ for vader with 'random'",
    ]
    assert check_claims is cc


def test_a_faithfulness_result_in_prose_must_be_in_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.check_claims as cc

    _, faith = _faith_tree(tmp_path, monkeypatch, "")
    results = faith["results"]
    v = results["scores"]["roberta"]["sentfin_single_test"]["shap"]["comprehensiveness"]["mean"]
    main_3 = next(c for c in results["comparisons"] if c["id"] == "main_3")
    doc = "\n".join(
        [
            f"Twitter-RoBERTa reaches a normalized comprehensiveness of {v:.3f} with SHAP.",
            "",
            "Averaged over the two models, occlusion minus SHAP in normalized comprehensiveness "
            f"was {main_3['mean']:+.3f}.",
            "",
            "Twitter-RoBERTa reaches a normalized sufficiency of 0.4321.",
            "",
            "Averaged over the two models, the normalized comprehensiveness was 0.4321.",
        ]
    )
    (tmp_path / "docs/x.md").write_text(doc, encoding="utf-8")

    errors = [e for e in cc.check_model_numbers() if e.startswith("docs/x.md")]

    assert errors == [
        "docs/x.md:5: a number not in reports/ for roberta '0.4321'",
        "docs/x.md:7: a number not in reports/ for pooled '0.4321'",
    ]


def test_a_partial_faithfulness_run_in_reports_fails_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of only the first headlines of each set is a test of the code, not a result."""
    import scripts.check_claims as cc

    _faith_tree(tmp_path, monkeypatch, "")
    path = tmp_path / "reports/explainability/faithfulness_results.json"
    assert cc.check_reports_provenance() == []
    faith = json.loads(path.read_text(encoding="utf-8"))
    faith["config"]["limit_per_set"] = 2
    path.write_text(json.dumps(faith), encoding="utf-8")

    errors = cc.check_reports_provenance()

    assert errors == [
        "reports/explainability/faithfulness_results.json is a partial run "
        "(limit_per_set 2), not a result"
    ]


def test_each_part_of_the_faithfulness_results_may_be_cited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each part of the results that the generated sections print is read, for the model it
    belongs to: a comparison (for both models, when it compares two), the exclusions, the
    beam check, the bounds moved out and the worked example. Each part gets a value of its
    own, which nothing else in reports/ holds."""
    check_claims = _tree_with_doc(tmp_path, monkeypatch, "")
    fake_run(tmp_path, monkeypatch, ("fine_tuned", "fine_tuned_sentfin"))
    path = tmp_path / "reports/explainability/faithfulness_results.json"
    faith = json.loads(path.read_text(encoding="utf-8"))
    results = faith["results"]
    next(c for c in results["comparisons"] if c["id"] == "main_3")["mean"] = 0.7771
    next(c for c in results["comparisons"] if c.get("type") == "models")["mean"] = 0.6661
    results["excluded"]["fine_tuned"]["sentfin_single_test"] = 98765
    results["beam_check"]["by_model"]["fine_tuned"]["sentfin_single_test"]["max_gap"] = 0.0617
    results["widened"]["fine_tuned"]["sentfin_single_test"]["max_by"] = 0.0529
    faith["worked_example"].update(model="fine_tuned", full_value=0.8642)
    path.write_text(json.dumps(faith), encoding="utf-8")
    doc = "\n".join(
        [
            "| Averaged over the two models | 0.7771 |",
            "| `fine_tuned_sentfin` | 0.6661 |",
            "| Fine-tuned DistilRoBERTa | 0.6661 |",
            "| Fine-tuned DistilRoBERTa | 98765 | 0.0617 | 0.0529 |",
            "| Fine-tuned DistilRoBERTa | 0.8642 |",
            "| Averaged over the two models | 0.0617 |",
        ]
    )
    (tmp_path / "docs/x.md").write_text(doc, encoding="utf-8")

    errors = [e for e in check_claims.check_model_numbers() if e.startswith("docs/x.md")]

    assert errors == ["docs/x.md:6: a number not in reports/ for pooled '0.0617'"]


def test_the_old_runs_models_not_run_are_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a results file with normalized AOPC results says which models did not run."""
    doc = "FinBERT reached a Macro-F1 of 0.2222 here."
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)
    _keep_only(tmp_path, ["vader"], [])
    old = {"models": {"vader": {}}, "not_run": {"finbert": "not requested in this run"}}
    path = tmp_path / "reports/explainability/faithfulness_results.json"
    path.write_text(json.dumps(old), encoding="utf-8")

    assert check_claims.check_model_numbers() == [
        "docs/x.md:1: numbers for 'finbert', which has no results in reports/"
    ]


def test_the_owners_predictions_may_be_quoted_where_adr_051_is_cited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-051's own lines and a sentence citing it as the prediction may use the values its
    text block quotes; any other sentence may not, and a citing sentence only those values.
    (A made-up ADR-051 with a value no report holds, so only the rule can let it pass.)"""
    doc = "\n".join(
        [
            "As predicted in ADR-051, fine_tuned would reach a normalized comprehensiveness of "
            "about 0.0123.",
            "",
            "Fine-tuned DistilRoBERTa reached a normalized comprehensiveness of 0.0123.",
            "",
            "ADR-051 predicted a normalized comprehensiveness of about 0.0456.",
        ]
    )
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)
    decisions = "\n".join(
        [
            "## ADR-051: Predictions",
            "```text",
            "1. fine_tuned, SHAP, PhraseBank test, normalized comprehensiveness: about",
            "   0.0123. Reason: none.",
            "```",
            "",
            "## ADR-052: Later",
            "Fine-tuned DistilRoBERTa reached a normalized comprehensiveness of 0.0123.",
        ]
    )
    (tmp_path / "docs/DECISIONS.md").write_text(decisions, encoding="utf-8")

    assert check_claims.check_model_numbers() == [
        "docs/DECISIONS.md:8: a number not in reports/ for fine_tuned '0.0123'",
        "docs/x.md:3: a number not in reports/ for fine_tuned '0.0123'",
        "docs/x.md:5: a number not in reports/ or ADR-051 for the predictions in ADR-051 '0.0456'",
    ]


def test_the_numbers_of_the_bounds_checks_may_be_cited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sentence about the exact bounds or the beam may use the checks' values and the
    tolerance, and is checked even when it names no model. It may not use a model's scores
    without naming the model (ADR-064)."""
    import scripts.check_claims as cc

    _, faith = _faith_tree(tmp_path, monkeypatch, "")
    results = faith["results"]
    share = results["exact_bounds"]["sentfin_single_test"]["share"]
    score = results["scores"]["roberta"]["sentfin_single_test"]["random"]["comprehensiveness"]
    random_mean = f"{score['mean']:.3f}"
    assert not cc._matches_a_value(random_mean, cc._bounds_values())
    doc = "\n".join(
        [
            f"Of SEntFiN single test, {share:.1%} of the headlines had exact bounds.",
            "",
            "The beam missed the exact bounds by more than 0.01 on no headline.",
            "",
            "The beam missed the exact bounds by up to 0.4321.",
            "",
            f"The beam missed the exact bounds by up to {random_mean}.",
            "",
            f"With the beam, Twitter-RoBERTa's random orders score {random_mean} in "
            "normalized comprehensiveness.",
        ]
    )
    (tmp_path / "docs/x.md").write_text(doc, encoding="utf-8")

    errors = [e for e in cc.check_model_numbers() if e.startswith("docs/x.md")]

    assert errors == [
        "docs/x.md:5: a number not in reports/ for the checks of the bounds '0.4321'",
        f"docs/x.md:7: a number not in reports/ for the checks of the bounds '{random_mean}'",
    ]


def test_the_summary_of_the_validation_beam_check_may_be_cited_but_not_its_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-063 says the numbers of the notebook's beam check on validation headlines can be
    cited from reports/: its summary per width, not each headline's gap (ADR-064)."""
    import scripts.check_claims as cc

    _faith_tree(tmp_path, monkeypatch, "")
    record = {"set": "sentfin_single_test", "id": 7, "beam": {"10": {"gap": 0.2468}}}
    check = {
        "tolerance": 0.01,
        "beam_sizes": [1, 10],
        "models": {
            "roberta": {
                "headlines": 1,
                "by_beam_size": {"10": {"max_gap": 0.4321, "over_tolerance": 1}},
                "records": [record],
            }
        },
    }
    path = tmp_path / "reports" / "explainability" / "beam_check_val.json"
    path.write_text(json.dumps(check), encoding="utf-8")
    doc = "\n".join(
        [
            "On validation, the beam of width 10 missed the exact bounds by up to 0.4321.",
            "",
            "On one validation headline the beam missed the exact bounds by 0.2468.",
        ]
    )
    (tmp_path / "docs/x.md").write_text(doc, encoding="utf-8")

    errors = [e for e in cc.check_model_numbers() if e.startswith("docs/x.md")]

    assert errors == ["docs/x.md:3: a number not in reports/ for the checks of the bounds '0.2468'"]


def test_a_number_about_the_error_of_igs_sum_must_be_in_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sum error is a model's result (ADR-066): a sentence naming the model may give its
    median from reports/, and nothing else."""
    doc = "\n".join(
        [
            "Twitter-RoBERTa's sum error has a median of 4.000% on SEntFiN single test.",
            "",
            "Twitter-RoBERTa's sum error has a median of 9.876% on SEntFiN single test.",
        ]
    )
    check_claims, faith = _faith_tree(tmp_path, monkeypatch, doc, ig=True)
    assert faith["results"]["ig_sum"]["models"]["roberta"]["sentfin_single_test"][
        "median"
    ] == pytest.approx(0.04)

    errors = [e for e in check_claims.check_model_numbers() if e.startswith("docs/x.md")]

    assert errors == ["docs/x.md:3: a number not in reports/ for roberta '9.876%'"]


def test_per_sentence_scores_are_not_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only metrics, error counts and faithfulness values count, not each sentence's score."""
    doc = "| VADER | 0.296 |"
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)

    assert check_claims.check_model_numbers() == [
        "docs/x.md:1: a number not in reports/ for vader '0.296'"
    ]


def test_split_counts_in_the_docs_are_generated_from_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed split count in metadata.json makes every split description stale."""
    import scripts.check_claims as check_claims

    repo = Path.cwd()
    shutil.copytree(repo / "reports", tmp_path / "reports")
    _copy_generated_docs(repo, tmp_path)
    _use_tree(monkeypatch, check_claims, tmp_path)
    assert check_claims.check_marker_sections(update=False) == []

    meta_path = tmp_path / PHRASEBANK / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["split_counts"]["train"] = 1500
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    stale = "\n".join(check_claims.check_marker_sections(update=False))
    for name in (
        "docs/DATA_CARD.md",
        "docs/MODEL_CARD.md",
        "docs/TRAINING.md",
        "docs/report/REPORT.md",
        "docs/report/main.tex",
    ):
        assert name in stale

    check_claims.check_marker_sections(update=True)

    assert check_claims.check_marker_sections(update=False) == []
    for name in ("docs/DATA_CARD.md", "docs/TRAINING.md", "docs/report/main.tex"):
        assert "1,500" in (tmp_path / name).read_text(encoding="utf-8")


def test_data_card_lists_removed_and_near_duplicate_sentences() -> None:
    import scripts.check_claims as check_claims

    card = check_claims.generate_data_card_splits()

    assert "id 1026 (copy of test id 1027)" in card
    assert "id 625 (copy of validation id 626)" in card
    assert "validation 163 and test 165" in card


def test_data_card_describes_the_three_sentfin_sets() -> None:
    import scripts.check_claims as check_claims

    card = check_claims.generate_data_card_sentfin()

    assert "10,753 rows" in card and "13 left out" in card and "10621" in card
    assert "7,906 headlines: 2,837 positive, 2,693 neutral, 2,376 negative" in card
    assert "1,608 headlines: 523 positive, 752 neutral, 333 negative" in card
    assert "1,226 headlines" in card
    assert "156 have both a positive and a negative company" in card
    assert "Train ($N=5,532$), Validation ($N=1,184$), Test ($N=1,190$)" in card
    assert "1147 (neutral) and 4262 (negative), both in train" in card
    assert card.count(", both in ") == 8
    assert "23 `single` headlines" in card


def test_a_stale_sentfin_number_in_the_data_card_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.check_claims as check_claims

    shutil.copytree(Path("reports"), tmp_path / "reports")
    _copy_generated_docs(Path.cwd(), tmp_path)
    _use_tree(monkeypatch, check_claims, tmp_path)
    card = tmp_path / "docs" / "DATA_CARD.md"
    card.write_text(card.read_text(encoding="utf-8").replace("7,906", "7,960"), encoding="utf-8")

    errors = check_claims.check_marker_sections()

    assert [e for e in errors if "data_card_sentfin" in e]


def test_numbers_for_the_majority_baseline_need_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A made-up majority row fails until reports/ hold its results; the word alone does not."""
    doc = "\n".join(
        [
            "| `majority` | 61.4% | 0.254 |",
            "| Majority baseline | 61.4% | 0.254 |",
            "Accuracy hides majority-class collapse (61.4% neutral).",
        ]
    )
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)
    _keep_only(tmp_path, ["vader"], [])

    errors = check_claims.check_model_numbers()

    assert [e.split(":")[1] for e in errors] == ["1", "2"]
    assert all("'majority'" in e for e in errors)


def test_a_made_up_tfidf_logreg_row_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Before tfidf_logreg had an alias, this invented row passed the check."""
    doc = "\n".join(["| `tfidf_logreg` | 88.6% | 0.826 |", "TF-IDF reaches a macro-F1 of 0.826."])
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)
    _keep_only(tmp_path, ["vader"], [])

    errors = check_claims.check_model_numbers()

    assert [e.split(":")[1] for e in errors] == ["1", "2"]
    assert all("'tfidf_logreg'" in e for e in errors)


# --------------------------------------------------------------------------------------
# The fine-tuned row: best seed chosen on validation, seed mean ± std, no near-duplicates
# --------------------------------------------------------------------------------------


def _reports_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> object:
    import scripts.check_claims as check_claims

    shutil.copytree(Path.cwd() / "reports", tmp_path / "reports")
    _use_tree(monkeypatch, check_claims, tmp_path)
    return check_claims


def _row(text: str, model: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(f"| **{model}**"))


def test_results_table_gives_the_seed_mean_and_std_next_to_the_best_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_claims = _reports_tree(tmp_path, monkeypatch)
    summary = json.loads((tmp_path / "reports/training/run_summary.json").read_text())
    test = summary["financial_phrasebank_test_metrics"]

    readme = check_claims.generate_readme_results()
    row = _row(readme, "Fine-tuned DistilRoBERTa")

    assert f"{test['macro_f1_mean']:.3f} ± {test['macro_f1_std']:.3f}" in row
    assert f"seed {summary['best_seed']}" in readme
    assert "chosen on validation Macro-F1" in readme
    assert "± " not in _row(readme, "VADER")  # only the fine-tuned model has seeds


def test_results_table_gives_scores_without_the_test_near_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_claims = _reports_tree(tmp_path, monkeypatch)
    bench = json.loads((tmp_path / "reports/eval/benchmark_results.json").read_text())
    section = bench["without_near_duplicates"]

    readme = check_claims.generate_readme_results()
    report = check_claims.generate_report_benchmark()

    n = section["models"]["fine_tuned"]["sample_size"]
    assert f"without near-duplicates (N={n})" in readme
    for name, scores in section["models"].items():
        lo, hi = scores["bootstrap_ci_macro_f1"]
        cell = f"{scores['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]"
        display = check_claims._model_name(name)
        assert cell in _row(readme, display)
        assert cell in next(
            line for line in report.splitlines() if line.startswith(f"| {display} |")
        )


def test_seed_statistics_need_the_evaluated_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seed statistics belong to the run whose best weights are the evaluated fine_tuned model."""
    check_claims = _reports_tree(tmp_path, monkeypatch)
    summary_path = tmp_path / "reports/training/run_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["best_checkpoint_sha256"] = "0" * 64
    summary_path.write_text(json.dumps(summary))

    row = _row(check_claims.generate_readme_results(), "Fine-tuned DistilRoBERTa")

    assert "±" not in row
    assert "chosen on validation" not in check_claims.generate_readme_results()


def test_the_tex_summary_and_model_card_give_the_seed_choice_and_near_duplicate_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_claims = _reports_tree(tmp_path, monkeypatch)
    bench = json.loads((tmp_path / "reports/eval/benchmark_results.json").read_text())
    scores = bench["without_near_duplicates"]["models"]["fine_tuned"]

    tex = check_claims.generate_tex_benchmark_summary()
    card = check_claims.generate_model_card_results()

    for text in (tex, card):
        assert "chosen on validation Macro-F1" in text
        assert f"{scores['macro_f1']:.3f}" in text


def test_documents_may_cite_the_scores_without_near_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = json.loads(Path("reports/eval/benchmark_results.json").read_text())
    scores = bench["without_near_duplicates"]["models"]["fine_tuned"]
    lo, hi = scores["bootstrap_ci_macro_f1"]
    doc = (
        f"| Fine-tuned DistilRoBERTa | {scores['accuracy'] * 100:.1f}% | "
        f"{scores['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}] |"
    )
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)

    assert check_claims.check_model_numbers() == []


# --------------------------------------------------------------------------------------
# Numbers that are not model results: the Result Table 2 ceiling and the owner's prediction
# (ADR-048). Each is checked only in a sentence that says what it is (ADR-050).
# --------------------------------------------------------------------------------------

ADR_048 = (
    "## ADR-048: The Owner's Prediction for SEntFiN, Recorded Before Any Run\n"
    '- **Prediction**: Asked for "your prediction for SEntFiN", the owner answered, verbatim: '
    '"about {value}".\n'
)


def _ceilings(root: Path) -> dict[str, float]:
    bench = json.loads((root / "reports/eval/benchmark_results.json").read_text())
    sets = bench["sentfin_decision_accuracy"]["sets"]
    return {name: entry["ceiling"] for name, entry in sets.items()}


def test_a_number_called_the_ceiling_must_be_a_result_table_2_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mixed = _ceilings(Path.cwd())["sentfin_mixed"]
    other = round(mixed + 0.1, 3)
    assert f"{other:.3f}" not in {f"{c:.3f}" for c in _ceilings(Path.cwd()).values()}
    doc = "\n\n".join(
        [
            "A single label per headline can reach an accuracy per company decision of at most "
            f"{mixed:.3f}, the ceiling in Result Table 2.",
            # No metric word and no model: the sentence is checked because it says "ceiling".
            f"On mixed headlines one label per headline gets at most {other:.3f}, the ceiling.",
        ]
    )
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)

    assert check_claims.check_model_numbers() == [
        f"docs/x.md:3: a number not in reports/ for the Result Table 2 ceilings '{other:.3f}'"
    ]


def test_the_ceilings_are_read_from_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = "One label per headline can get at most 0.600 of the decisions right, the ceiling."
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)
    assert len(check_claims.check_model_numbers()) == 1

    path = tmp_path / "reports/eval/benchmark_results.json"
    bench = json.loads(path.read_text())
    bench["sentfin_decision_accuracy"]["sets"]["sentfin_mixed"]["ceiling"] = 0.6
    path.write_text(json.dumps(bench))

    assert check_claims.check_model_numbers() == []


def test_the_prediction_is_accepted_only_where_adr_048_is_cited_as_the_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = "\n\n".join(
        [
            'The prediction recorded before any run (ADR-048), "about 0.65", named no model.',
            "That interval lies wholly above the 0.65 predicted in ADR-048.",
            "The prediction in ADR-048 was 0.66.",
            "The fine-tuned DistilRoBERTa's Macro-F1 lies wholly above 0.65.",
        ]
    )
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)
    _without_faithfulness(tmp_path)
    (tmp_path / "docs/DECISIONS.md").write_text(ADR_048.format(value="0.65"), encoding="utf-8")

    assert check_claims.check_model_numbers() == [
        "docs/x.md:5: a number not in reports/ or ADR-048 for the prediction in ADR-048 '0.66'",
        "docs/x.md:7: a number not in reports/ for fine_tuned '0.65'",
    ]


@pytest.mark.parametrize(
    "decisions",
    [pytest.param(ADR_048.format(value="0.70"), id="ADR-048 says another value"), None],
)
def test_the_prediction_must_be_the_one_adr_048_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decisions: str | None
) -> None:
    doc = 'The prediction recorded before any run (ADR-048), "about 0.65", named no model.'
    check_claims = _tree_with_doc(tmp_path, monkeypatch, doc)
    if decisions is not None:
        (tmp_path / "docs/DECISIONS.md").write_text(decisions, encoding="utf-8")

    assert check_claims.check_model_numbers() == [
        "docs/x.md:1: a number not in reports/ or ADR-048 for the prediction in ADR-048 '0.65'"
    ]


CONCLUSIONS = {
    "docs/report/REPORT.md": ("## 10. Conclusion", "\n---"),
    "docs/report/main.tex": ("\\section{Conclusion}", "\\bibliographystyle"),
}


def _assert_every_number_is_checked(
    name: str, section: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> int:
    """Each number of `section`, changed to an impossible value, makes the check fail.
    Returns how many numbers the section holds."""
    import re

    import scripts.check_claims as check_claims

    repo = Path.cwd()
    tokens = list(check_claims.RESULT_NUMBER.finditer(section))
    # Every decimal in the section is one the check reads, so none escapes the test. The
    # number of a section (Section 7.2) is not a result.
    assert len(tokens) == len(re.findall(r"\d+\.\d+", SECTION_REFS.sub("", section)))
    if not tokens:
        return 0

    (tmp_path / "docs").mkdir()
    shutil.copy(repo / "docs/DECISIONS.md", tmp_path / "docs/DECISIONS.md")
    (tmp_path / "README.md").write_text("", encoding="utf-8")
    monkeypatch.setattr(check_claims, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(check_claims, "README_FILE", tmp_path / "README.md")
    monkeypatch.setattr(check_claims, "DOCS_DIR", tmp_path / "docs")
    doc = tmp_path / "docs" / Path(name).name
    doc.write_text(section, encoding="utf-8")
    assert check_claims.check_model_numbers() == []

    for match in tokens:
        token = match.group()
        wrong = (token[0] if token[0] in "+-" else "") + "9.999"
        doc.write_text(section[: match.start()] + wrong + section[match.end() :], encoding="utf-8")
        errors = check_claims.check_model_numbers()
        named = (f"'{wrong}'", f"'{wrong}%'")  # a percentage is named with its sign
        found = any(n in e for e in errors for n in named)
        assert found, f"{token} at {match.start()} is unchecked"
    return len(tokens)


def test_a_checked_percentage_counts_as_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """check_claims names a percentage with its sign ('9.999%'), so a section that gives one
    must pass the test of its numbers when the check catches it. 1.0% is the beam's tolerance."""
    section = "The beam must match the exact bounds within 1.0% of the explained probability."

    assert _assert_every_number_is_checked("docs/x.md", section, tmp_path, monkeypatch) == 1


@pytest.mark.parametrize("name", list(CONCLUSIONS))
def test_every_number_in_the_conclusion_is_checked(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each number of the conclusion, changed to an impossible value, makes the check fail."""
    start, end = CONCLUSIONS[name]
    section = (Path.cwd() / name).read_text(encoding="utf-8").split(start, 1)[1].split(end, 1)[0]
    if _assert_every_number_is_checked(name, section, tmp_path, monkeypatch) == 0:
        assert "[YOUR CONCLUSION]" in section, "the conclusion holds no number to check"


SECTION_REFS = re.compile(r"\bSections?[ ~]\d+\.\d+")
FAITHFULNESS_PROSE = {
    "docs/report/REPORT.md": ("## 7. Explainability and Faithfulness", "\n## Discussion"),
    "docs/report/main.tex": (
        "\\section{Explainability and Faithfulness}",
        "\\section{Discussion}",
    ),
    "docs/EXPLAINABILITY.md": ("## 1. The Question", "\n## References"),
}
GENERATED = re.compile(
    r"(<!-- BEGIN:generated:(\w+) -->).*?(<!-- END:generated:\2 -->)"
    r"|(% BEGIN:generated:(\w+)).*?(% END:generated:\5)",
    re.DOTALL,
)


@pytest.mark.parametrize("name", list(FAITHFULNESS_PROSE))
def test_every_number_in_the_faithfulness_prose_is_checked(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same for the prose of the faithfulness sections. The generated sections are left
    out: the marker check regenerates each of their numbers from reports/."""
    start, end = FAITHFULNESS_PROSE[name]
    text = (Path.cwd() / name).read_text(encoding="utf-8")
    assert start in text and end in text
    section = text.split(start, 1)[1].split(end, 1)[0]
    prose = GENERATED.sub("", section)
    assert "generated:" not in prose
    # A heading's own number ("### 7.1") is not a result; the check skips it the same way
    prose = re.sub(r"(?m)^(\s*#+\s*)[\d.]+\s", r"\1", prose)

    _assert_every_number_is_checked(name, prose, tmp_path, monkeypatch)
