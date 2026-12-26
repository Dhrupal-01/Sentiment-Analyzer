"""The generated parts of the report: its main results in words and its appendix of tables.

docs/report/main.tex (through scripts/report_figures.py) and docs/report/REPORT.md (through
scripts/check_claims.py) are both written from what this module returns, so the two cannot
differ. Every number is a value read from reports/.
"""

from dataclasses import dataclass
from typing import Any

from news_sentiment.evaluation import faithfulness_tables as faithfulness
from news_sentiment.evaluation.comparisons import render_comparisons_markdown
from news_sentiment.evaluation.tables import sentfin_comparison_lines
from news_sentiment.models.catalog import display_name


@dataclass(frozen=True)
class Table:
    """A table of the appendix. Its cells and caption are plain text."""

    name: str
    header: list[str]
    rows: list[list[str]]
    caption: str

    def markdown(self, number: str) -> list[str]:
        """The table and its caption, as REPORT.md shows them."""
        lines = [self.header, *self.rows]
        shown = ["| " + " | ".join(cells) + " |" for cells in lines]
        return [shown[0], "|" + " --- |" * len(self.header), *shown[1:], "", self._title(number)]

    def _title(self, number: str) -> str:
        return f"*Table {number}: {self.caption}*"


def _table(name: str, lines: list[str], caption: str) -> Table | None:
    """A Table from the lines of a Markdown table, its bold marks dropped."""
    rows = [
        [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]
        for line in lines
        if line.startswith("|")
    ]
    return Table(name, rows[0], rows[2:], caption) if rows else None


def _comparisons(name: str, lines: list[str], where: str) -> Table | None:
    """The paired comparisons on one test set; the caption is the note under their table."""
    note = lines[-1].strip("*") if lines else ""
    return _table(name, lines, f"Every pair of models compared on {where}. {note}")


def appendix_tables(bench: dict[str, Any], faith: dict[str, Any]) -> list[Table]:
    """Tables B1 to B5, in order. A table without results is left out."""
    fpb = render_comparisons_markdown(bench.get("comparisons") or [], name=display_name)
    tables = [
        _comparisons("comparisons", fpb, "the PhraseBank test split"),
        _comparisons("sentfin_comparisons", sentfin_comparison_lines(bench), "SEntFiN single test"),
    ]
    if faithfulness.has_results(faith):
        tables += [
            _table("faithfulness_main", *faithfulness.main_comparisons(faith)),
            _table("faithfulness_differences", *faithfulness.method_differences(faith)),
            _table("faithfulness_ig_sum", *faithfulness.ig_sum_error(faith)),
        ]
    return [table for table in tables if table]


def _listed(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def main_results(bench: dict[str, Any], faith: dict[str, Any]) -> list[str]:
    """The main comparisons of ADR-049 and ADR-052, one sentence per family.

    The numbers are in a sentence that names their models, so the number check reads them. A
    comparison that was not run has a sentence of its own, with the reason.
    """
    main = [c for c in bench.get("sentfin_comparisons") or [] if c["kind"] == "main"]
    run = [
        f"{c['difference']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] for "
        f"{display_name(c['model_a'])} minus {display_name(c['model_b'])}"
        for c in main
        if "difference" in c
    ]
    sentences = []
    if run:
        sentences.append(
            "In the main comparisons on SEntFiN single test (ADR-049), the Macro-F1 difference is "
            f"{_listed(run)}."
        )
    for c in main:
        if "not_run" in c:
            sentences.append(
                f"The main comparison of {display_name(c['model_a'])} with "
                f"{display_name(c['model_b'])} was not run: {c['not_run'].rstrip('.')}."
            )
    return [*sentences, *faithfulness.main_sentences(faith)]
