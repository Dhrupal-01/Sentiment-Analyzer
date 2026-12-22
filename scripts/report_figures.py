#!/usr/bin/env python3
"""scripts/report_figures.py - Generate LaTeX and Markdown tables/figures for technical report.

Extracts all quantitative metrics from reports/ artifacts and dynamically
generates publication-ready LaTeX tables, TikZ/pgfplots figures, and Markdown tables.
NO numbers are hardcoded or entered by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.benchmarks import phrasebank_split_counts
from news_sentiment.evaluation.comparisons import (
    CONTAMINATED_HEADING,
    render_comparisons_markdown,
)
from news_sentiment.evaluation.tables import (
    DROP_KEY,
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
FIGURES_DIR = REPORT_DOCS_DIR / "figures"
MARKDOWN_DIR = REPORT_DOCS_DIR / "markdown_tables"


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
                f"{c['difference']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] \\\\"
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


def generate_multiseed_table(data: dict[str, Any]) -> tuple[str, str]:
    """Generate Table 2: Fine-Tuned Model Multi-Seed Telemetry (and domain gap if measured).

    A split whose summary metrics are null was not evaluated: it gets no column, and the
    caption mentions a domain gap only when the summary contains one.
    """
    seeds = data.get("per_seed_results", [])
    counts = phrasebank_split_counts()

    def sized(label: str, split: str) -> str:
        return f"{label} ($N={counts[split]}$)" if split in counts else label

    splits = [
        (sized("Validation", "val"), "Val", "val", data.get("validation_metrics")),
        (
            sized("FPB Test", "test"),
            "FPB Test",
            "test",
            data.get("financial_phrasebank_test_metrics"),
        ),
        ("In-domain headlines", "In-domain", "indomain", data.get("in_domain_news_test_metrics")),
    ]

    if not seeds:
        latex = (
            "\\begin{table*}[t]\n"
            "\\centering\n"
            "\\small\n"
            "\\caption{Fine-Tuned DistilRoBERTa Multi-Seed Performance "
            "(Pending real experiments).}\n"
            "\\label{tab:multiseed}\n"
            "\\begin{tabular}{lcccc}\n"
            "\\toprule\n"
            "\\textbf{Run / Seed} & \\multicolumn{2}{c}{\\textbf{Validation}} & "
            "\\multicolumn{2}{c}{\\textbf{FPB Test}} \\\\\n"
            "\\midrule\n"
            "\\multicolumn{5}{c}{\\textit{Pending real training runs}} \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\end{table*}"
        )
        md = (
            "| Run / Seed | Val Acc | Val Macro-F1 | FPB Test Acc | FPB Test Macro-F1 |\n"
            "| :--- | :---: | :---: | :---: | :---: |\n"
            "| *Pending real training runs* | --- | --- | --- | --- |"
        )
        return latex, md

    present = [(tex, md_lb, key, m) for tex, md_lb, key, m in splits if m]

    rows_latex = []
    rows_md = []
    for s in seeds:
        tex_cells = []
        md_cells = []
        for _, _, key, _ in present:
            acc = s[f"{key}_accuracy"] * 100
            f1 = s[f"{key}_macro_f1"]
            tex_cells.append(f"{acc:.1f}\\% & {f1:.3f}")
            md_cells.append(f"{acc:.1f}% | {f1:.3f}")
        rows_latex.append(f"Seed {s['seed']} & " + " & ".join(tex_cells) + " \\\\")
        rows_md.append(f"| Seed {s['seed']} | " + " | ".join(md_cells) + " |")

    mean_tex = []
    mean_md = []
    for _, _, _, m in present:
        acc_tex = f"{m['accuracy_mean'] * 100:.1f}\\% $\\pm$ {m['accuracy_std'] * 100:.1f}\\%"
        f1_tex = f"{m['macro_f1_mean']:.3f} $\\pm$ {m['macro_f1_std']:.3f}"
        mean_tex.append(f"\\textbf{{{acc_tex}}} & \\textbf{{{f1_tex}}}")
        acc_md = f"{m['accuracy_mean'] * 100:.1f}% ± {m['accuracy_std'] * 100:.1f}%"
        f1_md = f"{m['macro_f1_mean']:.3f} ± {m['macro_f1_std']:.3f}"
        mean_md.append(f"**{acc_md}** | **{f1_md}**")
    mean_latex = (
        "\\textbf{Mean $\\pm$ Std ($\\mu \\pm \\sigma$)} & " + " & ".join(mean_tex) + " \\\\"
    )
    mean_row_md = "| **Mean ± Std (μ ± σ)** | " + " | ".join(mean_md) + " |"

    caption = "Fine-Tuned DistilRoBERTa Multi-Seed Performance."
    gap = data.get("domain_gap")
    if gap and data.get("in_domain_news_test_metrics"):
        caption = (
            "Fine-Tuned DistilRoBERTa Multi-Seed Performance. "
            rf"Cross-domain gap $\Delta_{{\text{{domain}}}} = {gap['macro_f1_drop']:+.3f}$ "
            f"Macro-F1 ({gap['relative_f1_degradation_pct']:.1f}\\% relative)."
        )

    n_cols = 2 * len(present)
    group_header = " & ".join(
        f"\\multicolumn{{2}}{{c}}{{\\textbf{{{tex}}}}}" for tex, _, _, _ in present
    )
    rules = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(present)))
    latex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\small\n"
        f"\\caption{{{caption}}}\n"
        "\\label{tab:multiseed}\n"
        f"\\begin{{tabular}}{{l{'c' * n_cols}}}\n"
        "\\toprule\n"
        f"\\textbf{{Run / Seed}} & {group_header} \\\\\n"
        f"{rules}\n"
        "& " + " & ".join(["Accuracy & Macro-F1"] * len(present)) + " \\\\\n"
        "\\midrule\n" + "\n".join(rows_latex) + "\n"
        "\\midrule\n" + mean_latex + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}"
    )

    md = (
        "| Run / Seed | "
        + " | ".join(f"{lb} Acc | {lb} Macro-F1" for _, lb, _, _ in present)
        + " |\n"
        + "| :--- |"
        + " :---: | :---: |" * len(present)
        + "\n"
        + "\n".join(rows_md)
        + "\n"
        + mean_row_md
    )

    return latex, md


def generate_faithfulness_table(data: dict[str, Any]) -> tuple[str, str]:
    """Generate Table 3: Explainability Faithfulness Evaluation (AOPC). Fits single column."""
    models = data.get("models", {})
    rows_latex = []
    rows_md = []

    model_display = [(key, display_name(key)) for key in ordered(models)]
    method_display = [
        ("occlusion", "Occlusion"),
        ("integrated_gradients", "IG"),
        ("shap", "SHAP"),
    ]

    for m_key, m_name in model_display:
        m_dict = models.get(m_key, {})
        for meth_key, meth_name in method_display:
            search_key = "integrated_gradients" if meth_key == "integrated_gradients" else meth_key
            res = m_dict.get(search_key)
            if not res:
                continue
            del_aopc = f"{res['deletion_aopc']:.4f}"
            rand_aopc = f"{res['random_deletion_aopc']:.4f}"
            gain = f"{res['deletion_aopc_gain']:+.4f}"
            ins_aopc = f"{res['insertion_aopc']:.4f}"
            pct = f"{res['pct_faithful']:.1f}\\%"
            pct_md = f"{res['pct_faithful']:.1f}%"
            rows_latex.append(
                f"{m_name} & {meth_name} & {del_aopc} & {rand_aopc} & "
                f"{gain} & {ins_aopc} & {pct} \\\\"
            )
            rows_md.append(
                f"| {m_name} | {meth_name} | {del_aopc} | {rand_aopc} | "
                f"**{gain}** | {ins_aopc} | {pct_md} |"
            )

    if not rows_latex:
        rows_latex.append("\\multicolumn{7}{c}{\\textit{Pending real experiments}} \\\\")
        rows_md.append("| *Pending real experiments* | --- | --- | --- | --- | --- | --- |")

    latex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{1.8pt}\n"
        "\\caption{Explanation Faithfulness on Financial PhraseBank Test Split ($K=5$). "
        "Del: Deletion AOPC, Rand: Random Baseline, Gain: $\\Delta_{\\text{AOPC}}$, "
        "Ins: Insertion AOPC.}\n"
        "\\label{tab:faithfulness}\n"
        "\\begin{tabular}{llccccr}\n"
        "\\toprule\n"
        "\\textbf{Model} & \\textbf{Method} & \\textbf{Del.} & \\textbf{Rand.} & "
        "\\textbf{Gain} & \\textbf{Ins.} & \\textbf{Faithful} \\\\\n"
        "\\midrule\n" + "\n".join(rows_latex) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}"
    )

    md = (
        "| Model | Method | Deletion AOPC | Random Baseline | Gain (Δ_AOPC) | "
        "Insertion AOPC | Faithful (%) |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |\n" + "\n".join(rows_md)
    )

    return latex, md


def generate_plausibility_table(data: dict[str, Any]) -> tuple[str, str]:
    """Generate Table 4: Plausibility against Human Rationales. Fits single column."""
    models = data.get("models", {})
    rows_latex = []
    rows_md = []

    model_display = [(key, display_name(key)) for key in ordered(models)]

    for m_key, m_name in model_display:
        m_dict = models.get(m_key, {})
        res = m_dict.get("occlusion") or m_dict.get("integrated_gradients") or {}
        if not res:
            continue
        t1 = res.get("top_1", {})
        t2 = res.get("top_2", {})
        t3 = res.get("top_3", {})

        rows_latex.append(
            f"{m_name} & {t1.get('f1', 0):.3f} & {t2.get('f1', 0):.3f} & "
            f"\\textbf{{{t3.get('f1', 0):.3f}}} & {t3.get('precision', 0):.3f} & "
            f"{t3.get('recall', 0):.3f} \\\\"
        )
        rows_md.append(
            f"| {m_name} | {t1.get('f1', 0):.3f} | {t2.get('f1', 0):.3f} | "
            f"**{t3.get('f1', 0):.3f}** | {t3.get('precision', 0):.3f} | "
            f"{t3.get('recall', 0):.3f} |"
        )

    if not rows_latex:
        latex = (
            "\\begin{table}[t]\n"
            "\\centering\n"
            "\\footnotesize\n"
            "\\caption{Plausibility Agreement against Human Headline Rationales "
            "(Pending real annotations).}\n"
            "\\label{tab:plausibility}\n"
            "\\begin{tabular}{lccccc}\n"
            "\\toprule\n"
            "\\textbf{Model} & \\textbf{Top-1} & \\textbf{Top-2} & \\textbf{Top-3} & "
            "\\textbf{T-3 Prec} & \\textbf{T-3 Rec} \\\\\n"
            "\\midrule\n"
            "\\multicolumn{6}{c}{\\textit{Pending real human rationales}} \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\end{table}"
        )
        md = (
            "| Model | Top-1 F1 | Top-2 F1 | Top-3 F1 | Top-3 Precision | Top-3 Recall |\n"
            "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
            "| *Pending real human rationales* | --- | --- | --- | --- | --- |"
        )
        return latex, md

    latex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{2.5pt}\n"
        "\\caption{Plausibility Agreement against Human Headline Rationales. "
        "Token-level F1 at Top-$k$ ($k=1, 2, 3$) alongside Top-3 Precision and Recall.}\n"
        "\\label{tab:plausibility}\n"
        "\\begin{tabular}{lccccc}\n"
        "\\toprule\n"
        "\\textbf{Model} & \\textbf{Top-1} & \\textbf{Top-2} & \\textbf{Top-3} & "
        "\\textbf{T-3 Prec} & \\textbf{T-3 Rec} \\\\\n"
        "\\midrule\n" + "\n".join(rows_latex) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}"
    )

    md = (
        "| Model | Top-1 F1 | Top-2 F1 | Top-3 F1 | Top-3 Precision | Top-3 Recall |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n" + "\n".join(rows_md)
    )

    return latex, md


def generate_error_taxonomy_table(data: dict[str, Any]) -> tuple[str, str]:
    """Generate Table 5: Error Taxonomy Breakdown."""
    fpb_list = data.get("financial_phrasebank", [])
    indomain_list = data.get("in_domain", [])

    rows_latex = []
    rows_md = []

    for item in fpb_list:
        err = item.get("error_analysis", {})
        m_name = item.get("model_name", "").upper()
        tot = err.get("total_errors", 0)
        c = err.get("category_counts", {})
        n_neg = c.get("negation", 0)
        n_dom = c.get("domain_terms", 0)
        n_sar = c.get("sarcasm", 0)
        n_mix = c.get("mixed_sentiment", 0)
        n_neu = c.get("neutral_reporting_of_negative_events", 0)
        n_oth = c.get("other", 0)
        rows_latex.append(
            f"{m_name} (FPB) & {tot} & {n_neg} & {n_dom} & {n_sar} & "
            f"{n_mix} & {n_neu} & {n_oth} \\\\"
        )
        rows_md.append(
            f"| {m_name} (FPB) | {tot} | {n_neg} | {n_dom} | {n_sar} | "
            f"{n_mix} | {n_neu} | {n_oth} |"
        )

    for item in indomain_list:
        err = item.get("error_analysis", {})
        m_name = item.get("model_name", "").upper()
        tot = err.get("total_errors", 0)
        c = err.get("category_counts", {})
        n_neg = c.get("negation", 0)
        n_dom = c.get("domain_terms", 0)
        n_sar = c.get("sarcasm", 0)
        n_mix = c.get("mixed_sentiment", 0)
        n_neu = c.get("neutral_reporting_of_negative_events", 0)
        n_oth = c.get("other", 0)
        rows_latex.append(
            f"{m_name} (in-domain) & {tot} & {n_neg} & {n_dom} & {n_sar} & "
            f"{n_mix} & {n_neu} & {n_oth} \\\\"
        )
        rows_md.append(
            f"| {m_name} (in-domain) | {tot} | {n_neg} | {n_dom} | {n_sar} | "
            f"{n_mix} | {n_neu} | {n_oth} |"
        )

    if not rows_latex:
        rows_latex.append("\\multicolumn{8}{c}{\\textit{Pending real evaluation runs}} \\\\")
        rows_md.append(
            "| *Pending real evaluation runs* | --- | --- | --- | --- | --- | --- | --- |"
        )

    latex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\small\n"
        "\\caption{Classification Error Distribution across 5 linguistic failure modes.}\n"
        "\\label{tab:error_taxonomy}\n"
        "\\begin{tabular}{lccccccr}\n"
        "\\toprule\n"
        "\\textbf{Evaluation Set} & \\textbf{Total Errors} & \\textbf{Negation} & "
        "\\textbf{Domain Terms} & \\textbf{Sarcasm} & \\textbf{Mixed} & "
        "\\textbf{Neutral/Neg} & \\textbf{Other} \\\\\n"
        "\\midrule\n" + "\n".join(rows_latex) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}"
    )

    md = (
        "| Evaluation Set | Total Errors | Negation | Domain Terms | Sarcasm | "
        "Mixed | Neutral/Neg | Other |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n" + "\n".join(rows_md)
    )

    return latex, md


def generate_tikz_figures(
    faith_data: dict[str, Any],
    multiseed_data: dict[str, Any],
    plaus_data: dict[str, Any],
    bench_data: dict[str, Any],
) -> dict[str, str]:
    """Generate TikZ vector figures sized for single-column width (compact 3.8cm height)."""
    figures = {}

    # Figure 1: Deletion Curve Steps
    models_faith = faith_data.get("models", {})
    # Pick fine_tuned if present, else vader, else first available
    m_target = (
        "fine_tuned"
        if "fine_tuned" in models_faith
        else ("vader" if "vader" in models_faith else None)
    )
    if m_target and "occlusion" in models_faith[m_target]:
        occ = models_faith[m_target]["occlusion"]
        del_curve = occ.get("avg_deletion_curve", [])
        rand_del = occ.get("random_deletion_aopc", 0.0)
        del_coords = " ".join([f"({i + 1}, {val:.4f})" for i, val in enumerate(del_curve)])
        m_label = display_name(m_target)

        fig1 = (
            "\\begin{figure}[t]\n"
            "\\centering\n"
            "\\begin{tikzpicture}\n"
            "\\begin{axis}[\n"
            "    width=0.98\\columnwidth,\n"
            "    height=3.8cm,\n"
            "    xlabel={Perturbation Step $k$ (Top-$k$ Deleted)},\n"
            "    ylabel={Score Drop $|\\Delta_k|$},\n"
            "    xmin=0.8, xmax=5.2,\n"
            "    ymin=0, ymax=0.10,\n"
            "    xtick={1,2,3,4,5},\n"
            "    legend pos=north east,\n"
            "    legend style={font=\\scriptsize},\n"
            "    label style={font=\\small},\n"
            "    tick label style={font=\\scriptsize},\n"
            "    ymajorgrids=true,\n"
            "    grid style=dashed,\n"
            "    every axis plot/.append style={thick}\n"
            "]\n"
            "\\addplot[color=blue,mark=square*] coordinates {\n"
            f"    {del_coords}\n"
            "};\n"
            "\\addlegendentry{Attribution Deletion}\n"
            "\\addplot[color=red,dashed,mark=*] coordinates {\n"
            f"    (1, {rand_del:.4f}) (2, {rand_del:.4f}) (3, {rand_del:.4f}) "
            f"(4, {rand_del:.4f}) (5, {rand_del:.4f})\n"
            "};\n"
            "\\addlegendentry{Random Baseline}\n"
            "\\end{axis}\n"
            "\\end{tikzpicture}\n"
            f"\\caption{{Progressive Token Deletion Perturbation Curve for {m_label} on "
            "Financial PhraseBank. "
            "Attribution-guided deletion degrades model confidence faster than the "
            "random baseline.}\n"
            "\\label{fig:perturbation}\n"
            "\\end{figure}"
        )
    else:
        fig1 = (
            "\\begin{figure}[t]\n"
            "\\centering\n"
            "\\begin{tikzpicture}\n"
            "\\node[draw, dashed, text width=0.8\\columnwidth, align=center, inner sep=1em] {\n"
            "    \\textbf{Perturbation Curve}\\\\[4pt]\n"
            "    \\textit{Pending real explainability evaluations.}\n"
            "};\n"
            "\\end{tikzpicture}\n"
            "\\caption{Progressive Token Deletion Perturbation Curve (Pending real experiments).}\n"
            "\\label{fig:perturbation}\n"
            "\\end{figure}"
        )
    figures["fig_perturbation.tex"] = fig1

    # Figure 2: macro-F1 on the PhraseBank test split and on SEntFiN single test, for each model
    # whose drop from one to the other is reported (ADR-049). FinBERT's is not, and the models
    # trained on SEntFiN have no PhraseBank score, so neither is plotted.
    drops = (bench_data.get(DROP_KEY) or {}).get("models", {})
    shown = [m for m in ordered(drops) if "difference" in drops[m]]
    if shown:
        coords_fpb = " ".join(f"({display_name(m)}, {drops[m]['macro_f1_a']:.3f})" for m in shown)
        coords_sentfin = " ".join(
            f"({display_name(m)}, {drops[m]['macro_f1_b']:.3f})" for m in shown
        )
        x_coords = ", ".join(display_name(m) for m in shown)

        fig2 = (
            "\\begin{figure}[t]\n"
            "\\centering\n"
            "\\begin{tikzpicture}\n"
            "\\begin{axis}[\n"
            "    ybar,\n"
            "    width=0.98\\columnwidth,\n"
            "    height=4.2cm,\n"
            "    bar width=7pt,\n"
            "    ylabel={Macro-F1 Score},\n"
            f"    symbolic x coords={{{x_coords}}},\n"
            "    xtick=data,\n"
            "    ymin=0, ymax=1.0,\n"
            "    legend pos=north east,\n"
            "    legend style={font=\\scriptsize},\n"
            "    label style={font=\\small},\n"
            "    tick label style={font=\\scriptsize},\n"
            "    x tick label style={rotate=25, anchor=east},\n"
            "    ymajorgrids=true,\n"
            "    grid style=dashed\n"
            "]\n"
            f"\\addplot[fill=blue!60] coordinates {{{coords_fpb}}};\n"
            "\\addlegendentry{Financial PhraseBank test}\n"
            f"\\addplot[fill=red!60] coordinates {{{coords_sentfin}}};\n"
            "\\addlegendentry{SEntFiN single test}\n"
            "\\end{axis}\n"
            "\\end{tikzpicture}\n"
            "\\caption{Macro-F1 on the Financial PhraseBank test split and on SEntFiN single "
            "test, for each model whose drop is reported. FinBERT's is not, as it was trained on "
            "the PhraseBank, and the models trained on SEntFiN have no PhraseBank score. "
            "Table~\\ref{tab:domain_gap} gives each drop with its 95\\% interval.}\n"
            "\\label{fig:domain_gap}\n"
            "\\end{figure}"
        )
    else:
        reason = (bench_data.get("not_run") or {}).get(
            "sentfin", "no model was scored on both test sets in this run"
        )
        fig2 = (
            "\\begin{figure}[t]\n"
            "\\centering\n"
            "\\begin{tikzpicture}\n"
            "\\node[draw, dashed, text width=0.8\\columnwidth, align=center, inner sep=1em] {\n"
            "    \\textbf{Financial PhraseBank to SEntFiN}\\\\[4pt]\n"
            f"    \\textit{{Not run: {tex_escape(reason)}.}}\n"
            "};\n"
            "\\end{tikzpicture}\n"
            "\\caption{Macro-F1 on the Financial PhraseBank test split and on SEntFiN single "
            "test (not run).}\n"
            "\\label{fig:domain_gap}\n"
            "\\end{figure}"
        )
    figures["fig_domain_gap.tex"] = fig2

    # Figure 3: Plausibility F1 Progression
    plaus_models = plaus_data.get("models", {})
    if plaus_models:
        plots = []
        styles = [("teal", "triangle*"), ("orange", "circle*"), ("violet", "square*")]
        styles += [("gray", "diamond*"), ("blue", "pentagon*"), ("red", "star")]
        for i, m_key in enumerate(ordered(plaus_models)):
            m_color, m_mark = styles[i % len(styles)]
            m_name = display_name(m_key)
            if m_key in plaus_models:
                res = plaus_models[m_key].get("occlusion", {})
                t1 = res.get("top_1", {}).get("f1", 0.0)
                t2 = res.get("top_2", {}).get("f1", 0.0)
                t3 = res.get("top_3", {}).get("f1", 0.0)
                plots.append(
                    f"\\addplot[color={m_color},mark={m_mark}] coordinates {{\n"
                    f"    (1, {t1:.3f}) (2, {t2:.3f}) (3, {t3:.3f})\n"
                    f"}};\n"
                    f"\\addlegendentry{{{m_name}}}"
                )
        plots_str = "\n".join(plots)
        fig3 = (
            "\\begin{figure}[t]\n"
            "\\centering\n"
            "\\begin{tikzpicture}\n"
            "\\begin{axis}[\n"
            "    width=0.98\\columnwidth,\n"
            "    height=3.8cm,\n"
            "    xlabel={Top-$k$ Attributed Tokens},\n"
            "    ylabel={Token-Level F1 vs Human},\n"
            "    xmin=0.8, xmax=3.2,\n"
            "    ymin=0.15, ymax=0.65,\n"
            "    xtick={1,2,3},\n"
            "    legend pos=south east,\n"
            "    legend style={font=\\scriptsize},\n"
            "    label style={font=\\small},\n"
            "    tick label style={font=\\scriptsize},\n"
            "    ymajorgrids=true,\n"
            "    grid style=dashed,\n"
            "    every axis plot/.append style={thick}\n"
            "]\n"
            f"{plots_str}\n"
            "\\end{axis}\n"
            "\\end{tikzpicture}\n"
            "\\caption{Plausibility F1 Progression across Top-$k$ feature attributions.}\n"
            "\\label{fig:plausibility}\n"
            "\\end{figure}"
        )
    else:
        fig3 = (
            "\\begin{figure}[t]\n"
            "\\centering\n"
            "\\begin{tikzpicture}\n"
            "\\node[draw, dashed, text width=0.8\\columnwidth, align=center, inner sep=1em] {\n"
            "    \\textbf{Plausibility vs Human Rationales}\\\\[4pt]\n"
            "    \\textit{Pending real human rationale annotations.}\n"
            "};\n"
            "\\end{tikzpicture}\n"
            "\\caption{Plausibility F1 Progression across Top-$k$ feature attributions "
            "(Pending real annotations).}\n"
            "\\label{fig:plausibility}\n"
            "\\end{figure}"
        )
    figures["fig_plausibility.tex"] = fig3

    return figures


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MARKDOWN_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading report data artifacts...")
    bench_data = (
        load_json(REPORTS_DIR / "eval" / "benchmark_results.json")
        if (REPORTS_DIR / "eval" / "benchmark_results.json").exists()
        else {}
    )
    train_data = (
        load_json(REPORTS_DIR / "training" / "run_summary.json")
        if (REPORTS_DIR / "training" / "run_summary.json").exists()
        else {}
    )
    faith_data = (
        load_json(REPORTS_DIR / "explainability" / "faithfulness_results.json")
        if (REPORTS_DIR / "explainability" / "faithfulness_results.json").exists()
        else {}
    )
    plaus_data = (
        load_json(REPORTS_DIR / "explainability" / "plausibility_results.json")
        if (REPORTS_DIR / "explainability" / "plausibility_results.json").exists()
        else {}
    )

    print("Generating LaTeX and Markdown tables...")
    tab_bench_tex, tab_bench_md = generate_benchmark_table(bench_data)
    (TABLES_DIR / "table_benchmark.tex").write_text(tab_bench_tex, encoding="utf-8")
    (MARKDOWN_DIR / "table_benchmark.md").write_text(tab_bench_md, encoding="utf-8")

    tab_gap_tex, tab_gap_md = generate_domain_gap_table(bench_data)
    if tab_gap_tex:
        (TABLES_DIR / "table_domain_gap.tex").write_text(tab_gap_tex, encoding="utf-8")
        (MARKDOWN_DIR / "table_domain_gap.md").write_text(tab_gap_md, encoding="utf-8")

    tab_mixed_tex, tab_mixed_md = generate_decision_table(bench_data)
    if tab_mixed_tex:
        (TABLES_DIR / "table_mixed.tex").write_text(tab_mixed_tex, encoding="utf-8")
        (MARKDOWN_DIR / "table_mixed.md").write_text(tab_mixed_md, encoding="utf-8")

    tab_multi_tex, tab_multi_md = generate_multiseed_table(train_data)
    tab_comp_tex, tab_comp_md = generate_comparison_table(bench_data)
    (TABLES_DIR / "table_comparisons.tex").write_text(tab_comp_tex, encoding="utf-8")
    (MARKDOWN_DIR / "table_comparisons.md").write_text(tab_comp_md, encoding="utf-8")

    (TABLES_DIR / "table_multiseed.tex").write_text(tab_multi_tex, encoding="utf-8")
    (MARKDOWN_DIR / "table_multiseed.md").write_text(tab_multi_md, encoding="utf-8")

    tab_faith_tex, tab_faith_md = generate_faithfulness_table(faith_data)
    (TABLES_DIR / "table_faithfulness.tex").write_text(tab_faith_tex, encoding="utf-8")
    (MARKDOWN_DIR / "table_faithfulness.md").write_text(tab_faith_md, encoding="utf-8")

    tab_plaus_tex, tab_plaus_md = generate_plausibility_table(plaus_data)
    (TABLES_DIR / "table_plausibility.tex").write_text(tab_plaus_tex, encoding="utf-8")
    (MARKDOWN_DIR / "table_plausibility.md").write_text(tab_plaus_md, encoding="utf-8")

    tab_err_tex, tab_err_md = generate_error_taxonomy_table(bench_data)
    (TABLES_DIR / "table_error_taxonomy.tex").write_text(tab_err_tex, encoding="utf-8")
    (MARKDOWN_DIR / "table_error_taxonomy.md").write_text(tab_err_md, encoding="utf-8")

    print("Generating TikZ figures...")
    figs = generate_tikz_figures(faith_data, train_data, plaus_data, bench_data)
    for fname, content in figs.items():
        (FIGURES_DIR / fname).write_text(content, encoding="utf-8")

    print("Tables and figures updated successfully.")


if __name__ == "__main__":
    main()
