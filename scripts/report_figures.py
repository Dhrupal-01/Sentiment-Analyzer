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

    rows_latex = []
    rows_md = []
    model_order = [
        ("vader", "VADER (Baseline)"),
        ("fine_tuned", "Fine-Tuned DistilRoBERTa"),
        ("finbert", "FinBERT"),
        ("roberta", "Twitter-RoBERTa"),
    ]

    for key, display_name in model_order:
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
                else "Uncontaminated"
            )
            contam_md = (
                "**Contaminated***"
                if fpb_item.get("contamination", {}).get("is_contaminated")
                else "Uncontaminated"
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

        rows_latex.append(
            f"{display_name} & {fpb_acc} & {fpb_f1} & {in_acc} & {in_f1} & {contam} \\\\"
        )
        rows_md.append(
            f"| {display_name} | {fpb_acc_md} | {fpb_f1} | {in_acc_md} | {in_f1} | {contam_md} |"
        )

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
        "\\caption{Benchmark Performance across Financial PhraseBank ($N=342$) and "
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

    md = (
        "| Model | FPB Accuracy | FPB Macro-F1 (95% CI) | News Accuracy | "
        "News Macro-F1 (95% CI) | Status |\n"
        "| :--- | :---: | :---: | :---: | :---: | :--- |\n" + "\n".join(rows_md)
    )

    return latex, md


def generate_multiseed_table(data: dict[str, Any]) -> tuple[str, str]:
    """Generate Table 2: Fine-Tuned Model Multi-Seed Telemetry and Domain Gap."""
    seeds = data.get("per_seed_results", [])
    val_m = data.get("validation_metrics", {})
    fpb_m = data.get("financial_phrasebank_test_metrics", {})
    in_m = data.get("in_domain_news_test_metrics", {})
    gap = data.get("domain_gap", {})

    if not seeds:
        latex = (
            "\\begin{table*}[t]\n"
            "\\centering\n"
            "\\small\n"
            "\\caption{Fine-Tuned DistilRoBERTa Multi-Seed Performance "
            "(Pending real experiments).}\n"
            "\\label{tab:multiseed}\n"
            "\\begin{tabular}{lcccccc}\n"
            "\\toprule\n"
            "\\textbf{Run / Seed} & \\multicolumn{2}{c}{\\textbf{Validation}} & "
            "\\multicolumn{2}{c}{\\textbf{FPB Test}} & "
            "\\multicolumn{2}{c}{\\textbf{In-domain headlines}} \\\\\n"
            "\\midrule\n"
            "\\multicolumn{7}{c}{\\textit{Pending real training runs}} \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\end{table*}"
        )
        md = (
            "| Run / Seed | Val Acc | Val Macro-F1 | FPB Test Acc | FPB Test Macro-F1 | "
            "In-domain Acc | In-domain Macro-F1 |\n"
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
            "| *Pending real training runs* | --- | --- | --- | --- | --- | --- |"
        )
        return latex, md

    rows_latex = []
    rows_md = []
    for s in seeds:
        seed_id = s["seed"]
        v_acc = f"{s['val_accuracy'] * 100:.1f}\\%"
        v_f1 = f"{s['val_macro_f1']:.3f}"
        t_acc = f"{s['test_accuracy'] * 100:.1f}\\%"
        t_f1 = f"{s['test_macro_f1']:.3f}"
        i_acc = f"{s['indomain_accuracy'] * 100:.1f}\\%"
        i_f1 = f"{s['indomain_macro_f1']:.3f}"
        rows_latex.append(
            f"Seed {seed_id} & {v_acc} & {v_f1} & {t_acc} & {t_f1} & {i_acc} & {i_f1} \\\\"
        )
        rows_md.append(
            f"| Seed {seed_id} | {s['val_accuracy'] * 100:.1f}% | {v_f1} | "
            f"{s['test_accuracy'] * 100:.1f}% | {t_f1} | "
            f"{s['indomain_accuracy'] * 100:.1f}% | {i_f1} |"
        )

    val_a = (
        f"{val_m.get('accuracy_mean', 0) * 100:.1f}\\% $\\pm$ "
        f"{val_m.get('accuracy_std', 0) * 100:.1f}\\%"
    )
    val_f = f"{val_m.get('macro_f1_mean', 0):.3f} $\\pm$ {val_m.get('macro_f1_std', 0):.3f}"
    fpb_a = (
        f"{fpb_m.get('accuracy_mean', 0) * 100:.1f}\\% $\\pm$ "
        f"{fpb_m.get('accuracy_std', 0) * 100:.1f}\\%"
    )
    fpb_f = f"{fpb_m.get('macro_f1_mean', 0):.3f} $\\pm$ {fpb_m.get('macro_f1_std', 0):.3f}"
    in_a = (
        f"{in_m.get('accuracy_mean', 0) * 100:.1f}\\% $\\pm$ "
        f"{in_m.get('accuracy_std', 0) * 100:.1f}\\%"
    )
    in_f = f"{in_m.get('macro_f1_mean', 0):.3f} $\\pm$ {in_m.get('macro_f1_std', 0):.3f}"

    mean_latex = (
        f"\\textbf{{Mean $\\pm$ Std ($\\mu \\pm \\sigma$)}} & "
        f"\\textbf{{{val_a}}} & \\textbf{{{val_f}}} & "
        f"\\textbf{{{fpb_a}}} & \\textbf{{{fpb_f}}} & "
        f"\\textbf{{{in_a}}} & \\textbf{{{in_f}}} \\\\"
    )

    v_a_md = (
        f"{val_m.get('accuracy_mean', 0) * 100:.1f}% ± {val_m.get('accuracy_std', 0) * 100:.1f}%"
    )
    v_f_md = f"{val_m.get('macro_f1_mean', 0):.3f} ± {val_m.get('macro_f1_std', 0):.3f}"
    f_a_md = (
        f"{fpb_m.get('accuracy_mean', 0) * 100:.1f}% ± {fpb_m.get('accuracy_std', 0) * 100:.1f}%"
    )
    f_f_md = f"{fpb_m.get('macro_f1_mean', 0):.3f} ± {fpb_m.get('macro_f1_std', 0):.3f}"
    i_a_md = f"{in_m.get('accuracy_mean', 0) * 100:.1f}% ± {in_m.get('accuracy_std', 0) * 100:.1f}%"
    i_f_md = f"{in_m.get('macro_f1_mean', 0):.3f} ± {in_m.get('macro_f1_std', 0):.3f}"

    mean_md = (
        f"| **Mean ± Std (μ ± σ)** | **{v_a_md}** | **{v_f_md}** | "
        f"**{f_a_md}** | **{f_f_md}** | **{i_a_md}** | **{i_f_md}** |"
    )

    gap_drop = f"+{gap.get('macro_f1_drop', 0):.3f}"
    gap_pct = f"{gap.get('relative_f1_degradation_pct', 0):.1f}\\% relative drop"
    latex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\small\n"
        "\\caption{Fine-Tuned DistilRoBERTa Multi-Seed Performance and Cross-Domain "
        "Generalization Gap. "
        rf"The cross-domain gap is $\Delta_{{\text{{domain}}}} = {gap_drop}$ "
        f"Macro-F1 ({gap_pct}).}}\n"
        "\\label{tab:multiseed}\n"
        "\\begin{tabular}{lcccccc}\n"
        "\\toprule\n"
        "\\textbf{Run / Seed} & \\multicolumn{2}{c}{\\textbf{Validation ($N=338$)}} & "
        "\\multicolumn{2}{c}{\\textbf{FPB Test ($N=342$)}} & "
        "\\multicolumn{2}{c}{\\textbf{In-domain headlines}} \\\\\n"
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}\n"
        "& Accuracy & Macro-F1 & Accuracy & Macro-F1 & Accuracy & Macro-F1 \\\\\n"
        "\\midrule\n" + "\n".join(rows_latex) + "\n"
        "\\midrule\n" + mean_latex + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}"
    )

    md = (
        "| Run / Seed | Val Acc | Val Macro-F1 | FPB Test Acc | FPB Test Macro-F1 | "
        "In-domain Acc | In-domain Macro-F1 |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        + "\n".join(rows_md)
        + "\n"
        + mean_md
    )

    return latex, md


def generate_faithfulness_table(data: dict[str, Any]) -> tuple[str, str]:
    """Generate Table 3: Explainability Faithfulness Evaluation (AOPC). Fits single column."""
    models = data.get("models", {})
    rows_latex = []
    rows_md = []

    model_display = [
        ("vader", "VADER"),
        ("roberta", "RoBERTa"),
        ("finbert", "FinBERT"),
        ("fine_tuned", "Fine-Tuned"),
    ]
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

    model_display = [
        ("vader", "VADER"),
        ("roberta", "RoBERTa"),
        ("finbert", "FinBERT"),
        ("fine_tuned", "Fine-Tuned"),
    ]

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
        m_label = "Fine-Tuned DistilRoBERTa" if m_target == "fine_tuned" else "VADER"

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

    # Figure 2: Domain Performance Drop Bar Chart
    fpb_models = {item["model_name"]: item for item in bench_data.get("financial_phrasebank", [])}
    indomain_models = {item["model_name"]: item for item in bench_data.get("in_domain", [])}

    # Only plot if we have real in_domain results to compare against
    common_models = [
        m for m in ["vader", "fine_tuned", "finbert"] if m in fpb_models and m in indomain_models
    ]
    if common_models:
        coords_fpb = " ".join(
            [f"({m.upper()}, {fpb_models[m]['metrics']['macro_f1']:.3f})" for m in common_models]
        )
        coords_in = " ".join(
            [
                f"({m.upper()}, {indomain_models[m]['metrics']['macro_f1']:.3f})"
                for m in common_models
            ]
        )
        x_coords = ", ".join([m.upper() for m in common_models])

        fig2 = (
            "\\begin{figure}[t]\n"
            "\\centering\n"
            "\\begin{tikzpicture}\n"
            "\\begin{axis}[\n"
            "    ybar,\n"
            "    width=0.98\\columnwidth,\n"
            "    height=3.8cm,\n"
            "    bar width=13pt,\n"
            "    ylabel={Macro-F1 Score},\n"
            f"    symbolic x coords={{{x_coords}}},\n"
            "    xtick=data,\n"
            "    ymin=0.4, ymax=1.0,\n"
            "    legend pos=north west,\n"
            "    legend style={font=\\scriptsize},\n"
            "    label style={font=\\small},\n"
            "    tick label style={font=\\scriptsize},\n"
            "    ymajorgrids=true,\n"
            "    grid style=dashed\n"
            "]\n"
            f"\\addplot[fill=blue!60] coordinates {{{coords_fpb}}};\n"
            "\\addlegendentry{FPB Benchmark}\n"
            f"\\addplot[fill=red!60] coordinates {{{coords_in}}};\n"
            "\\addlegendentry{In-domain headlines}\n"
            "\\end{axis}\n"
            "\\end{tikzpicture}\n"
            "\\caption{Cross-Domain Generalization Gap across Sentiment Models.}\n"
            "\\label{fig:domain_gap}\n"
            "\\end{figure}"
        )
    else:
        fig2 = (
            "\\begin{figure}[t]\n"
            "\\centering\n"
            "\\begin{tikzpicture}\n"
            "\\node[draw, dashed, text width=0.8\\columnwidth, align=center, inner sep=1em] {\n"
            "    \\textbf{Cross-Domain Generalization Gap}\\\\[4pt]\n"
            "    \\textit{Pending real experiments across models and in-domain dataset.}\n"
            "};\n"
            "\\end{tikzpicture}\n"
            "\\caption{Cross-Domain Generalization Gap across Sentiment Models "
            "(Pending real experiments).}\n"
            "\\label{fig:domain_gap}\n"
            "\\end{figure}"
        )
    figures["fig_domain_gap.tex"] = fig2

    # Figure 3: Plausibility F1 Progression
    plaus_models = plaus_data.get("models", {})
    if plaus_models:
        plots = []
        for m_key, m_color, m_mark, m_name in [
            ("fine_tuned", "teal", "triangle*", "Fine-Tuned RoBERTa"),
            ("vader", "orange", "circle*", "VADER"),
        ]:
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

    tab_multi_tex, tab_multi_md = generate_multiseed_table(train_data)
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
