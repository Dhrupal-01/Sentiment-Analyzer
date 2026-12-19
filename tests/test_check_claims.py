"""Tests for scripts/check_claims.py marker synchronisation."""

import json
import shutil
from pathlib import Path

import pytest

GENERATED_DOCS = (
    "README.md",
    "docs/MODEL_CARD.md",
    "docs/TRAINING.md",
    "docs/AUDIT.md",
    "docs/report/REPORT.md",
    "docs/report/main.tex",
)


def _copy_generated_docs(repo: Path, dest: Path) -> None:
    for name in GENERATED_DOCS:
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(repo / name, dest / name)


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
    faith_path = tmp_path / "reports" / "explainability" / "faithfulness_results.json"
    faith = json.loads(faith_path.read_text(encoding="utf-8"))
    faith["models"]["vader"]["occlusion"]["deletion_aopc_gain"] = 0.1234
    faith_path.write_text(json.dumps(faith), encoding="utf-8")

    stale = "\n".join(check_claims.check_marker_sections(update=False))
    for name in ("docs/report/REPORT.md", "docs/report/main.tex", "docs/AUDIT.md"):
        assert name in stale

    check_claims.check_marker_sections(update=True)

    assert check_claims.check_marker_sections(update=False) == []
    report = (tmp_path / "docs/report/REPORT.md").read_text(encoding="utf-8")
    tex = (tmp_path / "docs/report/main.tex").read_text(encoding="utf-8")
    audit = (tmp_path / "docs/AUDIT.md").read_text(encoding="utf-8")
    for text, accuracy in ((report, "61.2%"), (tex, "61.2\\%"), (audit, "61.2%")):
        assert accuracy in text
        assert "+0.1234" in text
        assert "133" in text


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
