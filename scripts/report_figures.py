#!/usr/bin/env python3
"""scripts/report_figures.py - Write the LaTeX tables of docs/report/main.tex.

Every number is read from reports/. None is hardcoded or entered by hand. The Markdown tables
of docs/report/REPORT.md come from the same rows, through scripts/check_claims.py.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from news_sentiment.evaluation import faithfulness_tables
from news_sentiment.evaluation.report_tables import appendix_tables
from news_sentiment.evaluation.tables import (
    SEEDED_SENTFIN_MODEL,
    SeedStats,
    decision_cells,
    domain_gap_cells,
    sentfin_seed_stats,
    tex_escape,
)
from news_sentiment.models.catalog import display_name

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
TABLES_DIR = ROOT_DIR / "docs" / "report" / "tables"


def _wrapped(share: float) -> str:
    """A column of text that wraps, as a share of the page's width."""
    return f">{{\\raggedright\\arraybackslash}}p{{{share}\\textwidth}}"


def load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tex_table(
    header: list[str], rows: list[list[str]], caption: str, label: str, columns: str
) -> str:
    """A table across both columns of the page. The caption is plain text."""
    head = " & ".join(h if h.startswith("\\shortstack") else tex_escape(h) for h in header)
    body = "\n".join(" & ".join(tex_escape(c) for c in row) + " \\\\" for row in rows)
    return (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{{tex_escape(caption)}}}\n"
        f"\\label{{{label}}}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        f"\\begin{{tabular}}{{{columns}}}\n"
        f"\\toprule\n{head} \\\\\n"
        f"\\midrule\n{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
    )


def generate_domain_gap_table(data: dict[str, Any], seeds: SeedStats | None = None) -> str:
    """Result table 1: the PhraseBank and SEntFiN scores and the drop. "" without SEntFiN.

    With seeds, the caption gives the mean and standard deviation over the seeds of the model
    fine-tuned on SEntFiN.
    """
    rows = [[cells[0], *cells[2:]] for _, cells in domain_gap_cells(data)]
    if not rows:
        return ""

    def size(key: str) -> int:
        return max(e["metrics"]["sample_size"] for e in data[key])

    caption = (
        "Macro-F1 with its 95% interval on the Financial PhraseBank test split "
        f"(N={size('financial_phrasebank')}) and on SEntFiN single test "
        f"(N={size('sentfin_single_test')}), and the drop between them. The drop marked main was "
        "fixed as the main result before any SEntFiN run (ADR-049); the others are exploratory."
    )
    if any("contaminated" in cell for row in rows for cell in row):
        caption += (
            " FinBERT was trained on the PhraseBank, so its score there is contaminated and its "
            "drop is not reported."
        )
    if seeds:
        caption += (
            f" Over its {len(seeds['seeds'])} seeds, {display_name(SEEDED_SENTFIN_MODEL)} scores "
            f"{seeds['mean']:.3f} ± {seeds['std']:.3f} on SEntFiN single test."
        )
    header = ["Model", "PhraseBank test", "SEntFiN single test", "Drop, PhraseBank − SEntFiN"]
    return tex_table(header, rows, caption, "tab:domain_gap", "lccc")


def generate_decision_table(data: dict[str, Any]) -> str:
    """Accuracy per company decision and the ceiling. "" without results."""
    header, rows = decision_cells(data)
    if not rows:
        return ""
    # "Agree (1608 headlines, 3659 decisions)" is too wide for one line of the header.
    stacked = [
        re.sub(
            r"^(.*?) \((\d+) headlines, (\d+) decisions\)$",
            r"\\shortstack{\1\\\\\2 headlines,\\\\\3 decisions}",
            title,
        )
        for title in header
    ]
    caption = (
        "Accuracy per company decision on SEntFiN, with 95% intervals from "
        "resamples of whole headlines. Each company label is one decision. The ceiling is the "
        "best score that one label per headline can reach. The last column is the part of mixed "
        "whose companies include both a positive and a negative label. Every result here is "
        "exploratory (ADR-049)."
    )
    cells = [c for _, c in rows]
    return tex_table(stacked, cells, caption, "tab:mixed", "l" + "c" * (len(header) - 1))


def generate_faithfulness_table(data: dict[str, Any]) -> str:
    """Result table 3: normalized comprehensiveness. It says so when nothing was run."""
    return faithfulness_tables.tex_table(data)


# The columns of each table of Appendix B: the text wraps, the numbers do not.
APPENDIX_COLUMNS = {
    "comparisons": _wrapped(0.4) + "lccc",
    "sentfin_comparisons": _wrapped(0.4) + "lccc",
    "faithfulness_main": _wrapped(0.36) + _wrapped(0.2) + "cc",
    "faithfulness_differences": _wrapped(0.18) + _wrapped(0.16) + "ccc",
    "faithfulness_ig_sum": "lccc",
}


def generate_appendix_tables(bench: dict[str, Any], faith: dict[str, Any]) -> dict[str, str]:
    """Appendix B: every paired comparison, by file name."""
    return {
        f"table_{t.name}.tex": tex_table(
            t.header, t.rows, t.caption, f"tab:{t.name}", APPENDIX_COLUMNS[t.name]
        )
        for t in appendix_tables(bench, faith)
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    def report(*parts: str) -> dict[str, Any]:
        path = REPORTS_DIR.joinpath(*parts)
        return load_json(path) if path.exists() else {}

    bench = report("eval", "benchmark_results.json")
    faith = report("explainability", "faithfulness_results.json")
    tables = {
        "table_domain_gap.tex": generate_domain_gap_table(
            bench, seeds=sentfin_seed_stats(REPORTS_DIR, bench)
        ),
        "table_mixed.tex": generate_decision_table(bench),
        "table_faithfulness.tex": generate_faithfulness_table(faith),
        **generate_appendix_tables(bench, faith),
    }
    for name, text in tables.items():
        if text:
            (TABLES_DIR / name).write_text(text, encoding="utf-8")
    print(f"Wrote {sum(bool(t) for t in tables.values())} tables to {TABLES_DIR.name}/.")


if __name__ == "__main__":
    main()
