"""Appendix B holds every paired comparison, the same in REPORT.md and in main.tex."""

import json
from pathlib import Path

import pytest
import scripts.check_claims as check_claims
import scripts.report_figures as report_figures

from news_sentiment.evaluation.report_tables import Table, appendix_tables, main_results
from news_sentiment.evaluation.tables import tex_escape

BENCH = json.loads(Path("reports/eval/benchmark_results.json").read_text(encoding="utf-8"))
FAITH = json.loads(
    Path("reports/explainability/faithfulness_results.json").read_text(encoding="utf-8")
)
TABLES = appendix_tables(BENCH, FAITH)
REPORT = Path("docs/report")


def test_the_appendix_has_a_row_for_every_paired_comparison() -> None:
    by_name = {t.name: t for t in TABLES}

    assert list(by_name) == list(report_figures.APPENDIX_COLUMNS)
    assert len(by_name["comparisons"].rows) == len(BENCH["comparisons"])
    assert len(by_name["sentfin_comparisons"].rows) == len(BENCH["sentfin_comparisons"])
    # The six main comparisons of ADR-052, then 4 to 6 on exact bounds only
    assert [row[0][0] for row in by_name["faithfulness_main"].rows] == list("123456456")


@pytest.mark.parametrize("table", TABLES, ids=lambda t: t.name)
def test_both_versions_of_the_report_hold_each_row_and_caption(table: Table) -> None:
    markdown = (REPORT / "REPORT.md").read_text(encoding="utf-8")
    latex = (REPORT / "tables" / f"table_{table.name}.tex").read_text(encoding="utf-8")

    assert table.caption in markdown and tex_escape(table.caption) in latex
    for row in table.rows:
        assert "| " + " | ".join(row) + " |" in markdown
        assert " & ".join(tex_escape(cell) for cell in row) in latex


def test_the_latex_tables_are_what_the_script_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table edited by hand, or left behind by an older script, fails here."""
    monkeypatch.setattr(report_figures, "TABLES_DIR", tmp_path)
    report_figures.main()

    written = {p.name: p.read_text(encoding="utf-8") for p in tmp_path.iterdir()}
    committed = {p.name: p.read_text(encoding="utf-8") for p in (REPORT / "tables").iterdir()}
    assert written == committed


def test_a_main_comparison_that_was_not_run_gets_its_reason_and_no_number() -> None:
    bench = json.loads(json.dumps(BENCH))
    first = next(c for c in bench["sentfin_comparisons"] if c["kind"] == "main")
    for key in ("difference", "ci_low", "ci_high"):
        del first[key]
    first["not_run"] = "no weights."

    sentences = main_results(bench, FAITH)

    assert sentences[1].endswith("was not run: no weights.")
    assert not check_claims.RESULT_NUMBER.search(sentences[1])
