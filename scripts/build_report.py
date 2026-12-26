#!/usr/bin/env python3
"""scripts/build_report.py - Compile docs/report/main.tex and check what a PDF hides.

tectonic stops on a LaTeX error, but not on text that runs outside the margins, on a glyph
the font does not have, or on a reference or citation that resolves to nothing. This script
fails on those too, and when the body of the report (everything before the references) takes
more than four pages. The PDF goes to build/report/, which git ignores.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MAIN_TEX = ROOT_DIR / "docs" / "report" / "main.tex"
BUILD_DIR = ROOT_DIR / "build" / "report"
MAX_BODY_PAGES = 4
# What the log says when the PDF is not right. A font shape that is replaced by a near one is
# not among them: "Font shape ... undefined" loses no text.
PROBLEMS = re.compile(
    r"^(?:Overfull \\[hv]box.*|Missing character.*|! .*"
    r"|(?:LaTeX|Package natbib) Warning: (?:Reference|Citation).*undefined.*"
    r"|LaTeX Warning: There were undefined references\."
    r"|LaTeX Warning: Label .* multiply defined.*)$",
    re.MULTILINE,
)
# \label{end:body} stands after the last line of the body: {section}{page}{...}
_BODY_END = re.compile(r"\\newlabel\{end:body\}\{\{[^}]*\}\{(\d+)\}")


def body_pages(aux: str) -> int | None:
    """The page the body ends on, from the .aux file."""
    match = _BODY_END.search(aux)
    return int(match[1]) if match else None


def problems(log: str, aux: str) -> list[str]:
    """Everything wrong with a finished build."""
    found = sorted(set(PROBLEMS.findall(log)))
    pages = body_pages(aux)
    if pages is None:
        found.append("main.tex has no \\label{end:body}, so the body cannot be measured")
    elif pages > MAX_BODY_PAGES:
        found.append(f"the body ends on page {pages}; it may take {MAX_BODY_PAGES}")
    return found


def main() -> int:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    options = ["--keep-logs", "--keep-intermediates", "--outdir", str(BUILD_DIR)]
    try:
        run = subprocess.run(["tectonic", *options, str(MAIN_TEX)], check=False)
    except FileNotFoundError:
        print("tectonic is not installed: https://tectonic-typesetting.github.io")
        return 1
    if run.returncode != 0:
        return run.returncode
    log = (BUILD_DIR / "main.log").read_text(encoding="utf-8", errors="replace")
    aux = (BUILD_DIR / "main.aux").read_text(encoding="utf-8")
    found = problems(log, aux)
    for problem in found:
        print(f"  - {problem}")
    if found:
        return 1
    pdf = (BUILD_DIR / "main.pdf").relative_to(ROOT_DIR)
    print(f"Wrote {pdf}; the body ends on page {body_pages(aux)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
