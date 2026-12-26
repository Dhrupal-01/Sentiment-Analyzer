#!/usr/bin/env python3
"""scripts/report_figures.py - Generate the LaTeX tables of the technical report.

Extracts all quantitative metrics from reports/ artifacts and dynamically
generates publication-ready LaTeX tables.
NO numbers are hardcoded or entered by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from news_sentiment.evaluation import faithfulness_tables
from news_sentiment.evaluation.comparisons import (
    CONTAMINATED_HEADING,
    render_comparisons_markdown,
)
from news_sentiment.evaluation.tables import (
    decision_cells,
    decision_notes,
    decision_table,
    domain_gap_cells,
    domain_gap_header,
    domain_gap_notes,
    domain_gap_table,
    tex_escape,
)
from news_sentiment.models.catalog import display_name, ordered, training_label

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
REPORT_DOCS_DIR = ROOT_DIR / "docs" / "report"
TABLES_DIR = REPORT_DOCS_DIR / "tables"


def load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def generate_benchmark_table(data: dict[str, Any]) -> tuple[str, str]:
    """Generate Table 1: Model Benchmark Performance Comparison (LaTeX & Markdown)."""
    fpb_models = {item["model_name"]: item for item in data.get("financial_phrasebank", [])}
    indomain_models = {item["model_name"]: item for item in data.get("in_domain", [])}

    rows_latex: list[str] = []
    rows_md: list[str] = []
    contaminated_latex: list[str] = []
    contaminated_md: list[str] = []
    for key in ordered([*fpb_models, *indomain_models]):
        is_contaminated = bool(
            (fpb_models.get(key) or {}).get("contamination", {}).get("is_contaminated")
        )
        name = display_name(key)
        fpb_item = fpb_models.get(key)
        indomain_item = indomain_models.get(key)

        if not fpb_item and not indomain_item:
            continue

        if fpb_item:
            m = fpb_item["metrics"]
            fpb_acc = f"{m['accuracy'] * 100:.1f}\\%"
            fpb_acc_md = f"{m['accuracy'] * 100:.1f}%"
            ci = m["bootstrap_ci_macro_f1"]
            fpb_f1 = f"{m['macro_f1']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
            contam = (
                "\\textbf{Contaminated}*"
                if fpb_item.get("contamination", {}).get("is_contaminated")
                else training_label(key)
            )
            contam_md = (
                "**Contaminated***"
                if fpb_item.get("contamination", {}).get("is_contaminated")
                else training_label(key)
            )
        else:
            fpb_acc = "---"
            fpb_acc_md = "---"
            fpb_f1 = "---"
            contam = "---"
            contam_md = "---"

        if indomain_item:
            m = indomain_item["metrics"]
            in_acc = f"{m['accuracy'] * 100:.1f}\\%"
            in_acc_md = f"{m['accuracy'] * 100:.1f}%"
            ci = m["bootstrap_ci_macro_f1"]
            in_f1 = f"{m['macro_f1']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
        else:
            in_acc = "---"
            in_acc_md = "---"
            in_f1 = "---"

        (contaminated_latex if is_contaminated else rows_latex).append(
            f"{name} & {fpb_acc} & {fpb_f1} & {in_acc} & {in_f1} & {contam} \\\\"
        )
        (contaminated_md if is_contaminated else rows_md).append(
            f"| {name} | {fpb_acc_md} | {fpb_f1} | {in_acc_md} | {in_f1} | {contam_md} |"
        )
    if contaminated_latex:
        heading = CONTAMINATED_HEADING.strip("*")
        rows_latex.extend(["\\midrule", f"\\multicolumn{{6}}{{l}}{{\\textit{{{heading}}}}} \\\\"])
        rows_latex.extend(contaminated_latex)

    fpb_sizes = [item["metrics"]["sample_size"] for item in fpb_models.values()]
    fpb_caption = f"($N={max(fpb_sizes)}$)" if fpb_sizes else "(not run)"
    in_sizes = [item["metrics"]["sample_size"] for item in data.get("in_domain", [])]
    in_domain_caption = (
        f"in-domain headlines ($N={max(in_sizes)}$)"
        if in_sizes
        else "in-domain headlines (not run)"
    )
    latex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\small\n"
        f"\\caption{{Benchmark Performance across Financial PhraseBank {fpb_caption} and "
        f"{in_domain_caption}. "
        "Macro-F1 is reported with 95\\% empirical percentile bootstrap confidence intervals "
        "($B=1,000$). *FinBERT was pre-trained/fine-tuned directly on Financial PhraseBank "
        "(in-sample contaminated).}\n"
        "\\label{tab:benchmark}\n"
        "\\begin{tabular}{lccccr}\n"
        "\\toprule\n"
        "\\textbf{Model} & \\multicolumn{2}{c}{\\textbf{Financial PhraseBank (Test)}} & "
        "\\multicolumn{2}{c}{\\textbf{In-domain headlines}} & \\textbf{Status} \\\\\n"
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n"
        "& Accuracy & Macro-F1 (95\\% CI) & Accuracy & Macro-F1 (95\\% CI) & \\\\\n"
        "\\midrule\n" + "\n".join(rows_latex) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}"
    )

    md_header = (
        "| Model | FPB Accuracy | FPB Macro-F1 (95% CI) | News Accuracy | "
        "News Macro-F1 (95% CI) | Status |\n"
        "| :--- | :---: | :---: | :---: | :---: | :--- |\n"
    )
    md = md_header + "\n".join(rows_md)
    if contaminated_md:
        md += f"\n\n{CONTAMINATED_HEADING}\n\n" + md_header + "\n".join(contaminated_md)

    return latex, md


def generate_comparison_table(data: dict[str, Any]) -> tuple[str, str]:
    """The paired-bootstrap comparisons on Financial PhraseBank (LaTeX & Markdown)."""
    comparisons = data.get("comparisons") or []
    rows = []
    for c in comparisons:
        pair = f"{display_name(c['model_a'])} vs {display_name(c['model_b'])}"
        kind = c["kind"].capitalize()
        if "difference" in c:
            rows.append(
                f"{pair} & {kind} & {c['macro_f1_a']:.3f} & {c['macro_f1_b']:.3f} & "
                + tex_escape(f"{c['difference']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]")
                + " \\\\"
            )
        else:
            reason = c["not_run"].replace("_", "\\_")
            rows.append(f"{pair} & {kind} & \\multicolumn{{3}}{{l}}{{not run: {reason}}} \\\\")
    if not rows:
        rows.append("\\multicolumn{5}{c}{\\textit{Pending real evaluation runs}} \\\\")
    run = next((c for c in comparisons if "n_resamples" in c), None)
    method = (
        f"paired bootstrap of {run['n_resamples']:,} resamples of the same test sentences, "
        f"seed {run['seed']}"
        if run
        else "paired bootstrap of the same test sentences"
    )
    latex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\footnotesize\n"
        f"\\caption{{Macro-F1 differences ($A - B$) on the Financial PhraseBank test split, "
        f"{method}, with 95\\% percentile intervals. The main comparisons were fixed before "
        "any run (ADR-039); the others are exploratory. The contaminated model is left out.}\n"
        "\\label{tab:comparisons}\n"
        "\\begin{tabular}{llccc}\n"
        "\\toprule\n"
        "\\textbf{Comparison ($A$ vs $B$)} & \\textbf{Kind} & \\textbf{F1 $A$} & "
        "\\textbf{F1 $B$} & \\textbf{$A - B$ [95\\% CI]} \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}"
    )
    md = (
        "\n".join(render_comparisons_markdown(comparisons, name=display_name))
        if comparisons
        else "*Pending real evaluation runs.*"
    )
    return latex, md


def generate_domain_gap_table(data: dict[str, Any]) -> tuple[str, str]:
    """Result table 1: the PhraseBank and SEntFiN scores and the drop (LaTeX & Markdown).

    Two empty strings when no model was scored on SEntFiN: main() then writes no file.
    """
    rows = domain_gap_cells(data)
    if not rows:
        return "", ""
    header = " & ".join(f"\\textbf{{{tex_escape(h)}}}" for h in domain_gap_header(data))
    body = "\n".join(" & ".join(tex_escape(c) for c in cells) + " \\\\" for _, cells in rows)
    notes = " ".join(tex_escape(n) for n in domain_gap_notes(data))
    latex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\footnotesize\n"
        "\\caption{Result table 1: Macro-F1 on the Financial PhraseBank test split and on "
        f"SEntFiN single test, and the drop between them. {notes}}}\n"
        "\\label{tab:domain_gap}\n"
        "\\begin{tabular}{llccc}\n"
        "\\toprule\n" + header + " \\\\\n"
        "\\midrule\n" + body + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}"
    )
    return latex, "\n".join(domain_gap_table(data))


def generate_decision_table(data: dict[str, Any]) -> tuple[str, str]:
    """Result table 2: accuracy per company decision and the ceiling (LaTeX & Markdown).

    Two empty strings without decision results: main() then writes no file.
    """
    header, rows = decision_cells(data)
    if not rows:
        return "", ""
    head = " & ".join(f"\\textbf{{{tex_escape(h)}}}" for h in header)
    body = "\n".join(" & ".join(tex_escape(c) for c in cells) + " \\\\" for _, cells in rows)
    notes = " ".join(tex_escape(n) for n in decision_notes(data))
    latex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\footnotesize\n"
        "\\caption{Result table 2: accuracy per company decision on SEntFiN, next to the "
        f"best a one-label model could score. {notes}}}\n"
        "\\label{tab:mixed}\n"
        "\\begin{tabular}{l" + "c" * (len(header) - 1) + "}\n"
        "\\toprule\n" + head + " \\\\\n"
        "\\midrule\n" + body + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}"
    )
    return latex, "\n".join(decision_table(data))


def generate_faithfulness_table(data: dict[str, Any]) -> tuple[str, str]:
    """Table 3: normalized comprehensiveness, in LaTeX across both columns, and the Markdown
    of REPORT.md's Table 3. Both say the run is pending until faithfulness results exist."""
    return faithfulness_tables.tex_table(data), faithfulness_tables.report_section(data) + "\n"


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading report data artifacts...")
    bench_data = (
        load_json(REPORTS_DIR / "eval" / "benchmark_results.json")
        if (REPORTS_DIR / "eval" / "benchmark_results.json").exists()
        else {}
    )
    faith_data = (
        load_json(REPORTS_DIR / "explainability" / "faithfulness_results.json")
        if (REPORTS_DIR / "explainability" / "faithfulness_results.json").exists()
        else {}
    )
    print("Generating LaTeX tables...")
    tab_bench_tex, _ = generate_benchmark_table(bench_data)
    (TABLES_DIR / "table_benchmark.tex").write_text(tab_bench_tex, encoding="utf-8")

    tab_gap_tex, _ = generate_domain_gap_table(bench_data)
    if tab_gap_tex:
        (TABLES_DIR / "table_domain_gap.tex").write_text(tab_gap_tex, encoding="utf-8")

    tab_mixed_tex, _ = generate_decision_table(bench_data)
    if tab_mixed_tex:
        (TABLES_DIR / "table_mixed.tex").write_text(tab_mixed_tex, encoding="utf-8")

    tab_comp_tex, _ = generate_comparison_table(bench_data)
    (TABLES_DIR / "table_comparisons.tex").write_text(tab_comp_tex, encoding="utf-8")

    tab_faith_tex, _ = generate_faithfulness_table(faith_data)
    (TABLES_DIR / "table_faithfulness.tex").write_text(tab_faith_tex, encoding="utf-8")

    print("Tables updated successfully.")


if __name__ == "__main__":
    main()
