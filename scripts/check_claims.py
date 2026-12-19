#!/usr/bin/env python3
"""scripts/check_claims.py - Verify research claims, provenance, and generated marker sections.

Ensures:
1. Every file under reports/ has provenance.run_mode == "real".
2. No fabricated/simulated metrics or forbidden strings appear in README.md, docs/, or reports/.
3. All <!-- BEGIN:generated:NAME --> sections match the authoritative generator output.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
README_FILE = ROOT_DIR / "README.md"
DOCS_DIR = ROOT_DIR / "docs"

FORBIDDEN_PATTERN = re.compile(
    r"(?:0\.144|16\.8%|0\.898|91\.2|0\.738|0\.875|0\.814|dry_run_simulation)"
)


def load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_reports_provenance() -> list[str]:
    """Verify that every JSON and CSV file under reports/ has run_mode == 'real'."""
    errors: list[str] = []
    json_files = list(REPORTS_DIR.glob("**/*.json"))

    if not json_files:
        errors.append("No reports JSON files found under reports/")
        return errors

    for jf in json_files:
        try:
            data = load_json(jf)
        except Exception as e:
            errors.append(f"Failed to parse JSON file {jf}: {e}")
            continue

        prov = data.get("provenance")
        if not prov:
            errors.append(f"Missing provenance block in {jf.relative_to(ROOT_DIR)}")
            continue

        if not isinstance(prov, dict):
            errors.append(f"Provenance block in {jf.relative_to(ROOT_DIR)} is not a dict")
            continue

        run_mode = prov.get("run_mode")
        if run_mode != "real":
            errors.append(
                f"Invalid provenance.run_mode '{run_mode}' in "
                f"{jf.relative_to(ROOT_DIR)} (must be 'real')"
            )

        # Check required fields
        required_fields = [
            "git_commit",
            "run_mode",
            "model_id",
            "model_revision",
            "dataset",
            "dataset_sha256",
            "created_at",
        ]
        for rf in required_fields:
            if rf not in prov:
                errors.append(f"Missing provenance field '{rf}' in {jf.relative_to(ROOT_DIR)}")

    csv_files = list(REPORTS_DIR.glob("**/*.csv"))
    for cf in csv_files:
        try:
            with open(cf, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row_idx, row in enumerate(reader, start=1):
                    rm = row.get("run_mode")
                    if rm != "real":
                        errors.append(
                            f"Invalid run_mode '{rm}' in "
                            f"{cf.relative_to(ROOT_DIR)} row {row_idx} (must be 'real')"
                        )
        except Exception as e:
            errors.append(f"Failed to read CSV file {cf}: {e}")

    return errors


def check_forbidden_patterns() -> list[str]:
    """Scan README.md, docs/, and reports/ for unsupported fabricated numbers."""
    errors: list[str] = []
    targets: list[Path] = [README_FILE]

    if DOCS_DIR.exists():
        targets.extend(DOCS_DIR.glob("**/*.md"))
        targets.extend(DOCS_DIR.glob("**/*.tex"))

    if REPORTS_DIR.exists():
        targets.extend(REPORTS_DIR.glob("**/*.json"))
        targets.extend(REPORTS_DIR.glob("**/*.md"))
        targets.extend(REPORTS_DIR.glob("**/*.csv"))

    for target in targets:
        if not target.is_file():
            continue
        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for i, line in enumerate(content.splitlines(), start=1):
            match = FORBIDDEN_PATTERN.search(line)
            if match:
                rel = target.relative_to(ROOT_DIR)
                errors.append(f"Forbidden pattern '{match.group()}' at {rel}:{i}: {line.strip()}")

    return errors


# One or two backslashes: JSON files store a Windows path as C:\\Users
LOCAL_PATH_PATTERN = re.compile(r"/Users/|/home/|C:\\{1,2}Users", re.IGNORECASE)


def check_no_local_paths() -> list[str]:
    """Fail if any text file in reports/ or docs/ contains a home-directory path.

    Such paths publish a local username (e.g. a model-loading error that names
    /Users/<name>/...). Scripts redact them before writing; this catches any that slip by.
    """
    errors: list[str] = []
    for base in (REPORTS_DIR, DOCS_DIR):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for i, line in enumerate(content.splitlines(), start=1):
                match = LOCAL_PATH_PATTERN.search(line)
                if match:
                    rel = path.relative_to(ROOT_DIR)
                    errors.append(f"Local home-directory path '{match.group()}' at {rel}:{i}")
    return errors


def generate_readme_results() -> str:
    """Generate the markdown content between <!-- BEGIN:generated:results --> markers."""
    bench_file = REPORTS_DIR / "eval" / "benchmark_results.json"
    faith_file = REPORTS_DIR / "explainability" / "faithfulness_results.json"

    bench_data = load_json(bench_file) if bench_file.exists() else {}
    faith_data = load_json(faith_file) if faith_file.exists() else {}

    lines: list[str] = []

    # 1. Benchmark Results
    lines.append("### Benchmark Results (Financial PhraseBank Test Split)")
    lines.append("")
    lines.append("| Model | Accuracy | Macro-F1 (95% CI) | Status |")
    lines.append("| :--- | :---: | :---: | :--- |")

    fpb_items = bench_data.get("financial_phrasebank", [])
    for item in fpb_items:
        m_name = item.get("model_name", "")
        metrics = item.get("metrics", {})
        acc = f"{metrics.get('accuracy', 0.0) * 100:.1f}%"
        f1 = f"{metrics.get('macro_f1', 0.0):.3f}"
        ci = metrics.get("bootstrap_ci_macro_f1", [0.0, 0.0])
        display_name = f"**{m_name.upper()} (Lexicon)**" if m_name == "vader" else f"**{m_name}**"
        lines.append(
            f"| {display_name} | {acc} | {f1} [{ci[0]:.3f}, {ci[1]:.3f}] | Evaluated (real) |"
        )

    if not fpb_items:
        lines.append("| *Pending real evaluation runs* | --- | --- | --- |")

    lines.append("")

    # 2. Explainability Faithfulness
    lines.append("### Explainability Faithfulness (Financial PhraseBank Test Split)")
    lines.append("")
    lines.append(
        "| Model | Method | Deletion AOPC | Random Baseline | Faithfulness Gain | % Faithful |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")

    faith_models = faith_data.get("models", {})
    for m_key, m_dict in faith_models.items():
        m_name = m_key.upper()
        for meth_key, res in m_dict.items():
            meth_name = "Leave-One-Out Occlusion" if meth_key == "occlusion" else meth_key.title()
            del_aopc = f"{res.get('deletion_aopc', 0.0):.4f}"
            rand_aopc = f"{res.get('random_deletion_aopc', 0.0):.4f}"
            gain = f"{res.get('deletion_aopc_gain', 0.0):+.4f}"
            pct = f"{res.get('pct_faithful', 0.0):.1f}%"
            lines.append(
                f"| **{m_name}** | {meth_name} | {del_aopc} | {rand_aopc} | {gain} | {pct} |"
            )

    if not faith_models:
        lines.append("| *Pending real faithfulness runs* | --- | --- | --- | --- | --- |")

    lines.append("")

    # 3. Planned, Not Yet Run
    lines.append("### Planned, Not Yet Run")
    lines.append(
        "- **Twitter-RoBERTa**: Evaluation pending environment with "
        "PyTorch/transformers dependencies and model weights."
    )
    lines.append(
        "- **FinBERT**: Evaluation pending environment with "
        "PyTorch/transformers dependencies and model weights."
    )
    lines.append(
        "- **Fine-Tuned DistilRoBERTa**: Real multi-seed training runs "
        "pending GPU/compute execution."
    )
    lines.append("- **In-domain headlines**: Not run. No human-annotated in-domain set exists yet.")

    return "\n".join(lines)


def generate_model_card_results() -> str:
    """Generate markdown content between <!-- BEGIN:generated:model_card_results --> markers."""
    summary_file = REPORTS_DIR / "training" / "run_summary.json"
    if not summary_file.exists():
        return (
            "*Real multi-seed fine-tuning runs and evaluation remain pending execution via "
            "`notebooks/02_finetune.ipynb`.*"
        )

    try:
        data = load_json(summary_file)
    except Exception:
        return (
            "*Real multi-seed fine-tuning runs and evaluation remain pending execution via "
            "`notebooks/02_finetune.ipynb`.*"
        )

    if data.get("provenance", {}).get("run_mode") != "real" and data.get("mode") != "real":
        return (
            "*Real multi-seed fine-tuning runs and evaluation remain pending execution via "
            "`notebooks/02_finetune.ipynb`.*"
        )

    lines: list[str] = [
        "### Multi-Seed Variance & Validation Checkpoint Selection",
        "",
        "| Seed | Val Macro-F1 | Val Acc | FPB Test Macro-F1 | FPB Test Acc |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in data.get("per_seed_results", []):
        seed = r.get("seed", "")
        v_f1 = f"{r.get('val_macro_f1', 0.0):.4f}"
        v_acc = f"{r.get('val_accuracy', 0.0) * 100:.1f}%"
        t_f1 = f"{r.get('test_macro_f1', 0.0):.4f}"
        t_acc = f"{r.get('test_accuracy', 0.0) * 100:.1f}%"
        lines.append(f"| {seed} | {v_f1} | {v_acc} | {t_f1} | {t_acc} |")

    v = data.get("validation_metrics") or {}
    t = data.get("financial_phrasebank_test_metrics") or {}
    v_mean = f"{v.get('macro_f1_mean', 0.0):.3f} ± {v.get('macro_f1_std', 0.0):.3f}"
    v_acc_m = f"{v.get('accuracy_mean', 0.0) * 100:.1f}% ± {v.get('accuracy_std', 0.0) * 100:.1f}%"
    t_mean = f"{t.get('macro_f1_mean', 0.0):.3f} ± {t.get('macro_f1_std', 0.0):.3f}"
    t_acc_m = f"{t.get('accuracy_mean', 0.0) * 100:.1f}% ± {t.get('accuracy_std', 0.0) * 100:.1f}%"
    lines.append(
        f"| **Summary ($\\mu \\pm \\sigma$)** | **{v_mean}** | **{v_acc_m}** | "
        f"**{t_mean}** | **{t_acc_m}** |"
    )

    lines.extend(["", "### Results", "", f"- **Best Seed**: {data.get('best_seed', 'N/A')}"])
    lines.append(f"- **FPB Test Macro-F1**: {t_mean}")

    # In-domain rows only when an in-domain set was actually evaluated (never 0.000).
    id_m = data.get("in_domain_news_test_metrics")
    gap = data.get("domain_gap")
    if id_m:
        id_mean = f"{id_m['macro_f1_mean']:.3f} ± {id_m['macro_f1_std']:.3f}"
        lines.append(f"- **In-domain Macro-F1**: {id_mean}")
    if id_m and gap:
        lines.append(
            f"- **Macro-F1 Drop ($\\Delta_{{\\text{{domain}}}}$)**: "
            f"{gap['macro_f1_drop']:+.3f} ({gap['relative_f1_degradation_pct']:.1f}% relative drop)"
        )

    return "\n".join(lines)


def generate_training_results() -> str:
    """Generate markdown content between <!-- BEGIN:generated:training_results --> markers."""
    summary_file = REPORTS_DIR / "training" / "run_summary.json"
    pending_msg = (
        "*Real multi-seed training metrics pending execution via `notebooks/02_finetune.ipynb`.*"
    )
    if not summary_file.exists():
        return pending_msg

    try:
        data = load_json(summary_file)
    except Exception:
        return pending_msg

    if data.get("provenance", {}).get("run_mode") != "real" and data.get("mode") != "real":
        return pending_msg

    lines: list[str] = [
        "### Multi-Seed Training Metrics (Financial PhraseBank)",
        "",
        "| Seed | Val Macro-F1 | Val Acc | Test Macro-F1 | Test Acc | Checkpoint |",
        "| :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for r in data.get("per_seed_results", []):
        seed = r.get("seed", "")
        v_f1 = f"{r.get('val_macro_f1', 0.0):.4f}"
        v_acc = f"{r.get('val_accuracy', 0.0) * 100:.1f}%"
        t_f1 = f"{r.get('test_macro_f1', 0.0):.4f}"
        t_acc = f"{r.get('test_accuracy', 0.0) * 100:.1f}%"
        ckpt = r.get("checkpoint_path", "")
        lines.append(f"| {seed} | {v_f1} | {v_acc} | {t_f1} | {t_acc} | `{ckpt}` |")

    v = data.get("validation_metrics", {})
    t = data.get("financial_phrasebank_test_metrics", {})
    v_mean = f"{v.get('macro_f1_mean', 0.0):.3f} ± {v.get('macro_f1_std', 0.0):.3f}"
    v_acc_m = f"{v.get('accuracy_mean', 0.0) * 100:.1f}% ± {v.get('accuracy_std', 0.0) * 100:.1f}%"
    t_mean = f"{t.get('macro_f1_mean', 0.0):.3f} ± {t.get('macro_f1_std', 0.0):.3f}"
    t_acc_m = f"{t.get('accuracy_mean', 0.0) * 100:.1f}% ± {t.get('accuracy_std', 0.0) * 100:.1f}%"
    lines.append(
        f"| **Summary ($\\mu \\pm \\sigma$)** | **{v_mean}** | **{v_acc_m}** | "
        f"**{t_mean}** | **{t_acc_m}** | `models/fine_tuned/best` |"
    )

    return "\n".join(lines)


def check_marker_sections(update: bool = False) -> list[str]:
    """Verify that all generated marker sections match their programmatic generator."""
    errors: list[str] = []

    sections = [
        (README_FILE, "results", generate_readme_results),
        (DOCS_DIR / "MODEL_CARD.md", "model_card_results", generate_model_card_results),
        (DOCS_DIR / "TRAINING.md", "training_results", generate_training_results),
    ]

    for target_file, marker_name, generator_fn in sections:
        if not target_file.exists():
            errors.append(f"{target_file.relative_to(ROOT_DIR)} not found")
            continue

        file_text = target_file.read_text(encoding="utf-8")
        marker_pattern = re.compile(
            rf"<!-- BEGIN:generated:{marker_name} -->\n(.*?)\n<!-- END:generated:{marker_name} -->",
            re.DOTALL,
        )
        match = marker_pattern.search(file_text)

        if not match:
            errors.append(
                f"{target_file.relative_to(ROOT_DIR)} does not contain "
                f"<!-- BEGIN:generated:{marker_name} --> marker section"
            )
            continue

        expected = generator_fn()
        actual = match.group(1).strip()

        if actual != expected.strip():
            if update:
                replacement = (
                    f"<!-- BEGIN:generated:{marker_name} -->\n"
                    f"{expected}\n<!-- END:generated:{marker_name} -->"
                )
                # A function replacement is inserted verbatim; a string would be parsed for
                # escapes and crash on LaTeX such as \mu ("bad escape \m").
                new_text = marker_pattern.sub(lambda _m, text=replacement: text, file_text)
                target_file.write_text(new_text, encoding="utf-8")
                rel_path = target_file.relative_to(ROOT_DIR)
                print(f"Updated {rel_path} generated {marker_name} marker section.")
            else:
                rel_path = target_file.relative_to(ROOT_DIR)
                errors.append(
                    f"{rel_path} '{marker_name}' section does not match generator. "
                    "Run 'python scripts/check_claims.py --update' to sync."
                )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Check claims and generated sections.")
    parser.add_argument("--update", action="store_true", help="Update generated marker sections.")
    args = parser.parse_args()

    all_errors: list[str] = []

    print("[1/4] Checking reports provenance...")
    prov_errors = check_reports_provenance()
    all_errors.extend(prov_errors)
    if not prov_errors:
        print("  ✓ All reports files have provenance.run_mode == 'real'")

    print("[2/4] Checking for forbidden unsupported metrics...")
    pattern_errors = check_forbidden_patterns()
    all_errors.extend(pattern_errors)
    if not pattern_errors:
        print("  ✓ No forbidden unsupported metrics found across README, docs, and reports")

    print("[3/4] Checking for local home-directory paths...")
    path_errors = check_no_local_paths()
    all_errors.extend(path_errors)
    if not path_errors:
        print("  ✓ No /Users/, /home/ or C:\\Users paths in reports/ or docs/")

    print("[4/4] Checking generated marker sections...")
    marker_errors = check_marker_sections(update=args.update)
    all_errors.extend(marker_errors)
    if not marker_errors:
        print("  ✓ Generated marker sections are in sync with reports")

    if all_errors:
        print(f"\nFAILED with {len(all_errors)} error(s):")
        for err in all_errors:
            print(f"  - {err}")
        return 1

    print("\nAll claims and provenance checks PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
