#!/usr/bin/env python3
"""scripts/check_claims.py - Verify research claims, provenance, and generated marker sections.

Ensures:
1. Every file under reports/ has provenance.run_mode == "real".
2. No fabricated/simulated metrics or forbidden strings appear in README.md, docs/, or reports/.
3. All <!-- BEGIN:generated:NAME --> sections (% BEGIN:generated:NAME in LaTeX) match the
   authoritative generator output.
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

    # 3. Not run, as the reports record it
    lines.append("### Not Run")
    for label, data, rel in (
        ("Evaluation", bench_data, "reports/eval/benchmark_results.json"),
        ("Faithfulness", faith_data, "reports/explainability/faithfulness_results.json"),
    ):
        not_run = data.get("not_run") or {}
        if not_run:
            lines.extend(["", f"{label} (`{rel}`):"])
            lines.extend(f"- `{name}`: {reason}" for name, reason in sorted(not_run.items()))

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


MODEL_NAMES = {
    "vader": "VADER",
    "roberta": "Twitter-RoBERTa",
    "finbert": "FinBERT",
    "fine_tuned": "Fine-tuned DistilRoBERTa",
}
METHOD_NAMES = {
    "occlusion": "Occlusion",
    "integrated_gradients": "Integrated Gradients",
    "shap": "SHAP",
}
ERRORS_PENDING = "*Pending real evaluation runs.*"


def _model_name(key: str) -> str:
    return MODEL_NAMES.get(key, key)


def _benchmark() -> dict[str, Any]:
    path = REPORTS_DIR / "eval" / "benchmark_results.json"
    return load_json(path) if path.exists() else {}


def _faithfulness() -> dict[str, Any]:
    path = REPORTS_DIR / "explainability" / "faithfulness_results.json"
    return load_json(path) if path.exists() else {}


def _fpb_results() -> list[dict[str, Any]]:
    """Financial PhraseBank results of models that were evaluated on at least one sentence."""
    items = _benchmark().get("financial_phrasebank", [])
    return [i for i in items if i.get("metrics", {}).get("sample_size", 0) > 0]


def _faithfulness_rows() -> list[tuple[str, str, dict[str, Any]]]:
    rows = []
    for model_key, methods in _faithfulness().get("models", {}).items():
        for method_key, values in methods.items():
            rows.append((model_key, method_key, values))
    return rows


def _faithfulness_scope() -> str:
    """What the faithfulness run covered: N sentences, K deletion steps (same in LaTeX)."""
    meta = _faithfulness().get("metadata", {})
    n, k = meta.get("num_samples"), meta.get("max_steps")
    return f"first $N={n}$ sentences of the Financial PhraseBank test split, $K={k}$"


def _error_findings(item: dict[str, Any], latex: bool = False) -> list[str]:
    """The four factual error findings for one model, as list items without numbering."""
    ea = item["error_analysis"]
    total = ea["total_errors"]
    counts = ea["category_counts"]
    name = _model_name(item["model_name"])
    pct = 100 * counts.get("domain_terms", 0) / total if total else 0.0
    pct_str = f"{pct:.1f}\\%" if latex else f"{pct:.1f}%"

    def bold(text: str) -> str:
        return f"\\textbf{{{text}}}" if latex else f"**{text}**"

    def errors(n: int) -> str:
        return f"{n} error" if n == 1 else f"{n} errors"

    return [
        f"{bold('Domain Terminology')}: On Financial PhraseBank, domain terms accounted for "
        f"{counts.get('domain_terms', 0)} of {name}'s {total} misclassifications ({pct_str}).",
        f"{bold('Negation and Inversion')}: Syntactic negations accounted for "
        f"{errors(counts.get('negation', 0))}.",
        f"{bold('Neutral Reporting of Negative Events')}: Factual financial disclosures "
        f"accounted for {errors(counts.get('neutral_reporting_of_negative_events', 0))}.",
        f"{bold('Residual Category (Other)')}: {counts.get('other', 0)} of the {total} errors "
        "matched no category rule.",
    ]


def generate_report_benchmark() -> str:
    """REPORT.md Table 1: benchmark results on Financial PhraseBank."""
    items = _fpb_results()
    if not items:
        return ERRORS_PENDING
    lines = [
        "| Model | Accuracy | Macro-F1 (95% CI) | Status |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for item in items:
        m = item["metrics"]
        lo, hi = m["bootstrap_ci_macro_f1"]
        status = (
            "Contaminated"
            if item.get("contamination", {}).get("is_contaminated")
            else "Uncontaminated"
        )
        lines.append(
            f"| {_model_name(item['model_name'])} | {m['accuracy'] * 100:.1f}% | "
            f"{m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}] | {status} |"
        )
    n = items[0]["metrics"]["sample_size"]
    lines.extend(
        [
            "",
            f"*Table 1: Benchmark Performance on Financial PhraseBank (test, $N={n}$). Macro-F1 "
            "is reported with 95% empirical percentile bootstrap confidence intervals "
            "($B=1,000$). Models not listed were not run.*",
        ]
    )
    return "\n".join(lines)


def generate_report_faithfulness() -> str:
    """REPORT.md Table 3: explanation faithfulness."""
    rows = _faithfulness_rows()
    if not rows:
        return "*Pending real faithfulness runs.*"
    lines = [
        "| Model | Method | Deletion AOPC | Random Baseline | Gain (Δ_AOPC) | Insertion AOPC "
        "| Faithful (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for model_key, method_key, v in rows:
        lines.append(
            f"| {_model_name(model_key)} | {METHOD_NAMES.get(method_key, method_key)} | "
            f"{v['deletion_aopc']:.4f} | {v['random_deletion_aopc']:.4f} | "
            f"**{v['deletion_aopc_gain']:+.4f}** | {v['insertion_aopc']:.4f} | "
            f"{v['pct_faithful']:.1f}% |"
        )
    lines.extend(
        [
            "",
            f"*Table 3: Explanation Faithfulness on the {_faithfulness_scope()}. "
            "Models not listed were not run.*",
        ]
    )
    return "\n".join(lines)


def generate_report_errors() -> str:
    """REPORT.md Table 5 and the factual findings that follow it."""
    items = [i for i in _fpb_results() if i.get("error_analysis")]
    if not items:
        return ERRORS_PENDING
    lines = [
        "| Evaluation Set | Total Errors | Negation | Domain Terms | Sarcasm | Mixed "
        "| Neutral/Neg | Other |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for item in items:
        ea = item["error_analysis"]
        c = ea["category_counts"]
        lines.append(
            f"| {_model_name(item['model_name'])} (FPB) | {ea['total_errors']} | "
            f"{c.get('negation', 0)} | {c.get('domain_terms', 0)} | {c.get('sarcasm', 0)} | "
            f"{c.get('mixed_sentiment', 0)} | "
            f"{c.get('neutral_reporting_of_negative_events', 0)} | {c.get('other', 0)} |"
        )
    n = items[0]["metrics"]["sample_size"]
    lines.extend(
        [
            "",
            f"*Table 5: Classification Error Distribution on Financial PhraseBank ($N={n}$).*",
            "",
            "### 8.1 Factual Findings across Failure Modes",
        ]
    )
    for item in items:
        if len(items) > 1:
            lines.extend(["", f"**{_model_name(item['model_name'])}**", ""])
        lines.extend(f"{i}. {f}" for i, f in enumerate(_error_findings(item), start=1))
    return "\n".join(lines)


def generate_tex_benchmark_summary() -> str:
    """main.tex: the sentence giving each model's Financial PhraseBank result."""
    items = _fpb_results()
    if not items:
        return "Financial PhraseBank evaluations remain pending real runs."
    sentences = []
    for item in items:
        m = item["metrics"]
        lo, hi = m["bootstrap_ci_macro_f1"]
        sentences.append(
            f"On the Financial PhraseBank test split ($N={m['sample_size']}$), "
            f"{_model_name(item['model_name'])} achieved {m['accuracy'] * 100:.1f}\\% accuracy "
            f"and a Macro-F1 of ${m['macro_f1']:.3f}$ [95\\% CI: ${lo:.3f}, {hi:.3f}$]."
        )
    return " ".join(sentences)


def generate_tex_faithfulness_summary() -> str:
    """main.tex: the sentence giving each faithfulness result."""
    rows = _faithfulness_rows()
    if not rows:
        return "Faithfulness evaluations remain pending real runs."
    sentences = [f"Faithfulness is measured on the {_faithfulness_scope()}."]
    for model_key, method_key, v in rows:
        sentences.append(
            f"{_model_name(model_key)} {METHOD_NAMES.get(method_key, method_key)} achieved a "
            f"Deletion AOPC of ${v['deletion_aopc']:.4f}$ compared to a random baseline of "
            f"${v['random_deletion_aopc']:.4f}$, yielding a Faithfulness Gain of "
            f"$\\Delta_{{\\text{{AOPC}}}} = {v['deletion_aopc_gain']:+.4f}$ with "
            f"{v['pct_faithful']:.1f}\\% of sentences showing a greater degradation than "
            "random deletion."
        )
    return " ".join(sentences)


def generate_tex_error_findings() -> str:
    """main.tex: the enumerated factual error findings."""
    items = [i for i in _fpb_results() if i.get("error_analysis")]
    if not items:
        return "Error analysis remains pending real evaluation runs."
    lines = ["\\begin{enumerate}"]
    for item in items:
        lines.extend(f"    \\item {f}" for f in _error_findings(item, latex=True))
    lines.append("\\end{enumerate}")
    return "\n".join(lines)


def generate_audit_numbers() -> str:
    """AUDIT.md: every result number the documents cite, with the file it comes from."""
    bench_src = "`reports/eval/benchmark_results.json` | `scripts/evaluate.py`"
    faith_src = "`reports/explainability/faithfulness_results.json` | `scripts/faithfulness.py`"
    docs = "`README.md`, `docs/EVALUATION.md`, `docs/report/`"
    lines = [
        "| Claimed Metric | Source Document | Value | Traceable Artifact Source "
        "| Generating Script |",
        "|---|---|:---:|---|---|",
    ]
    for item in _fpb_results():
        name = _model_name(item["model_name"])
        m = item["metrics"]
        lo, hi = m["bootstrap_ci_macro_f1"]
        lines.append(
            f"| FPB Test Accuracy ({name}) | {docs} | {m['accuracy'] * 100:.1f}% | {bench_src} |"
        )
        lines.append(
            f"| FPB Test Macro-F1 ({name}) | {docs} | {m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{bench_src} |"
        )
        if item.get("error_analysis"):
            lines.append(
                f"| FPB Test Errors ({name}) | `docs/EVALUATION.md`, `docs/report/` | "
                f"{item['error_analysis']['total_errors']} | {bench_src} |"
            )
    fdocs = "`README.md`, `docs/EXPLAINABILITY.md`, `docs/report/`"
    for model_key, method_key, v in _faithfulness_rows():
        label = f"{_model_name(model_key)} {METHOD_NAMES.get(method_key, method_key)}"
        lines.extend(
            [
                f"| Deletion AOPC ({label}) | {fdocs} | {v['deletion_aopc']:.4f} | {faith_src} |",
                f"| Random Deletion Baseline ({label}) | {fdocs} | "
                f"{v['random_deletion_aopc']:.4f} | {faith_src} |",
                f"| Faithfulness Gain ({label}) | {fdocs} | {v['deletion_aopc_gain']:+.4f} | "
                f"{faith_src} |",
                f"| Percent Faithful ({label}) | {fdocs} | {v['pct_faithful']:.1f}% | "
                f"{faith_src} |",
            ]
        )
    return "\n".join(lines)


def _marker_pattern(marker_name: str, latex: bool) -> tuple[re.Pattern[str], str, str]:
    """The regex for a marker section, and its begin and end lines."""
    if latex:
        begin, end = f"% BEGIN:generated:{marker_name}", f"% END:generated:{marker_name}"
    else:
        begin, end = (
            f"<!-- BEGIN:generated:{marker_name} -->",
            f"<!-- END:generated:{marker_name} -->",
        )
    return re.compile(rf"{re.escape(begin)}\n(.*?)\n{re.escape(end)}", re.DOTALL), begin, end


def check_marker_sections(update: bool = False) -> list[str]:
    """Verify that all generated marker sections match their programmatic generator."""
    errors: list[str] = []

    report = DOCS_DIR / "report" / "REPORT.md"
    tex = DOCS_DIR / "report" / "main.tex"
    sections = [
        (README_FILE, "results", generate_readme_results),
        (DOCS_DIR / "MODEL_CARD.md", "model_card_results", generate_model_card_results),
        (DOCS_DIR / "TRAINING.md", "training_results", generate_training_results),
        (DOCS_DIR / "AUDIT.md", "audit_numbers", generate_audit_numbers),
        (report, "report_benchmark", generate_report_benchmark),
        (report, "report_faithfulness", generate_report_faithfulness),
        (report, "report_errors", generate_report_errors),
        (tex, "tex_benchmark_summary", generate_tex_benchmark_summary),
        (tex, "tex_faithfulness_summary", generate_tex_faithfulness_summary),
        (tex, "tex_error_findings", generate_tex_error_findings),
    ]

    for target_file, marker_name, generator_fn in sections:
        if not target_file.exists():
            errors.append(f"{target_file.relative_to(ROOT_DIR)} not found")
            continue

        file_text = target_file.read_text(encoding="utf-8")
        marker_pattern, begin, end = _marker_pattern(marker_name, target_file.suffix == ".tex")
        match = marker_pattern.search(file_text)

        if not match:
            errors.append(
                f"{target_file.relative_to(ROOT_DIR)} does not contain {begin} marker section"
            )
            continue

        expected = generator_fn()
        actual = match.group(1).strip()

        if actual != expected.strip():
            if update:
                replacement = f"{begin}\n{expected}\n{end}"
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
