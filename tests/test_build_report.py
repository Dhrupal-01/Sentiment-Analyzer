"""scripts/build_report.py fails on what a finished PDF hides. No LaTeX runs here: CI's
report job compiles the real main.tex."""

import subprocess
from pathlib import Path
from typing import Any

import pytest
import scripts.build_report as build_report

GOOD_AUX = r"\newlabel{end:body}{{VI}{4}{Acknowledgements}{section*.1}{}}"
GOOD_LOG = "LaTeX Font Warning: Font shape `TU/ptm/m/n' undefined\nOutput written on main.xdv\n"


def test_a_clean_build_has_no_problem() -> None:
    assert build_report.problems(GOOD_LOG, GOOD_AUX) == []


@pytest.mark.parametrize(
    "line",
    [
        "Overfull \\hbox (56.1pt too wide) in paragraph at lines 7--28",
        "Missing character: There is no − (U+2212) in font ptmr8t!",
        "LaTeX Warning: Reference `tab:gone' on page 3 undefined on input line 90.",
        "LaTeX Warning: Citation `nobody1999' on page 1 undefined on input line 9.",
        "LaTeX Warning: Label `tab:mixed' multiply defined.",
        "! Missing $ inserted.",
    ],
)
def test_each_hidden_problem_is_found(line: str) -> None:
    assert build_report.problems(f"{GOOD_LOG}{line}\n", GOOD_AUX) == [line]


def test_a_fifth_page_of_body_is_a_problem() -> None:
    (problem,) = build_report.problems(GOOD_LOG, GOOD_AUX.replace("{4}", "{5}"))

    assert "page 5" in problem and "may take 4" in problem


def test_a_body_without_its_end_label_cannot_pass() -> None:
    (problem,) = build_report.problems(GOOD_LOG, "")

    assert "end:body" in problem


def test_the_label_stands_between_the_last_words_of_the_body_and_the_references() -> None:
    tex = Path("docs/report/main.tex").read_text(encoding="utf-8")
    after = tex.split("\\label{end:body}\n")[1].strip()

    assert after.startswith("\\bibliographystyle")
    assert "11pt" in tex.split("\n\\usepackage")[0]
    # Nothing may win pages by moving the margins or the line spacing
    for trick in ("geometry", "\\textheight", "\\textwidth}", "\\linespread", "\\baselinestretch"):
        assert trick not in tex.split("\\begin{document}")[0]


@pytest.mark.parametrize(("log", "code"), [(GOOD_LOG, 0), (GOOD_LOG + "! Emergency stop.\n", 1)])
def test_the_script_ends_with_an_error_when_the_build_has_a_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: str, code: int
) -> None:
    def fake_run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        (tmp_path / "main.log").write_text(log, encoding="utf-8")
        (tmp_path / "main.aux").write_text(GOOD_AUX, encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(build_report, "ROOT_DIR", tmp_path.parent)
    monkeypatch.setattr(build_report, "BUILD_DIR", tmp_path)
    monkeypatch.setattr(build_report.subprocess, "run", fake_run)

    assert build_report.main() == code
