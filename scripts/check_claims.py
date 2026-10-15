#!/usr/bin/env python3
"""scripts/check_claims.py - Verify research claims, provenance, and generated marker sections.

Ensures:
1. Every file under reports/ has provenance.run_mode == "real".
2. No fabricated/simulated metrics or forbidden strings appear in README.md, docs/, or reports/.
3. All <!-- BEGIN:generated:NAME --> sections match the authoritative generator output.
"""

from __future__ import annotations

import argparse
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
    """Verify that every JSON file under reports/ has provenance.run_mode == 'real'."""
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
    lines.append(
        "- **In-Domain News Benchmark**: Benchmark evaluation pending independent human annotation."
    )

    return "\n".join(lines)


def check_marker_sections(update: bool = False) -> list[str]:
    """Verify that all generated marker sections match their programmatic generator."""
    errors: list[str] = []
    if not README_FILE.exists():
        errors.append("README.md not found")
        return errors

    readme_text = README_FILE.read_text(encoding="utf-8")
    marker_pattern = re.compile(
        r"<!-- BEGIN:generated:results -->\n(.*?)\n<!-- END:generated:results -->",
        re.DOTALL,
    )
    match = marker_pattern.search(readme_text)

    if not match:
        errors.append("README.md does not contain <!-- BEGIN:generated:results --> marker section")
        return errors

    expected = generate_readme_results()
    actual = match.group(1).strip()

    if actual != expected.strip():
        if update:
            new_text = marker_pattern.sub(
                f"<!-- BEGIN:generated:results -->\n{expected}\n<!-- END:generated:results -->",
                readme_text,
            )
            README_FILE.write_text(new_text, encoding="utf-8")
            print("Updated README.md generated results marker section.")
        else:
            errors.append(
                "README.md results section does not match generated output. "
                "Run 'python scripts/check_claims.py --update' to sync."
            )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Check claims and generated sections.")
    parser.add_argument("--update", action="store_true", help="Update generated marker sections.")
    args = parser.parse_args()

    all_errors: list[str] = []

    print("[1/3] Checking reports provenance...")
    prov_errors = check_reports_provenance()
    all_errors.extend(prov_errors)
    if not prov_errors:
        print("  ✓ All reports files have provenance.run_mode == 'real'")

    print("[2/3] Checking for forbidden unsupported metrics...")
    pattern_errors = check_forbidden_patterns()
    all_errors.extend(pattern_errors)
    if not pattern_errors:
        print("  ✓ No forbidden unsupported metrics found across README, docs, and reports")

    print("[3/3] Checking generated marker sections...")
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
