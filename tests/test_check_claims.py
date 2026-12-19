"""Tests for scripts/check_claims.py marker synchronisation."""

import json
import shutil
from pathlib import Path

import pytest


def test_update_handles_backslashes_in_generated_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real training results render LaTeX such as $\\mu \\pm \\sigma$; --update must not crash."""
    import scripts.check_claims as check_claims

    repo = Path.cwd()
    shutil.copytree(repo / "reports", tmp_path / "reports")
    (tmp_path / "docs").mkdir()
    shutil.copy(repo / "README.md", tmp_path / "README.md")
    for name in ("MODEL_CARD.md", "TRAINING.md"):
        shutil.copy(repo / "docs" / name, tmp_path / "docs" / name)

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
