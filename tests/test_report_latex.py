"""The LaTeX of docs/report/ compiles and prints its numbers properly."""

import re
from pathlib import Path

import pytest

REPORT = Path("docs/report")
TEX_FILES = [REPORT / "main.tex", *sorted((REPORT / "tables").glob("*.tex"))]


def _typeset(path: Path) -> str:
    """The text LaTeX prints: without comments, file names, labels and references."""
    text = re.sub(r"(?m)^%.*$", "", path.read_text(encoding="utf-8"))
    return re.sub(r"\\(?:input|label|ref|cite|url|bibliography)\{[^}]*\}", "", text)


@pytest.mark.parametrize("path", TEX_FILES, ids=lambda p: p.name)
def test_every_underscore_outside_maths_is_escaped(path: Path) -> None:
    """A bare underscore stops the build: "Missing $ inserted"."""
    text = re.sub(
        r"\\begin\{equation\}.*?\\end\{equation\}|(?<!\\)\$.*?(?<!\\)\$",
        "",
        _typeset(path),
        flags=re.DOTALL,
    )

    assert re.findall(r"\S*(?<!\\)_\S*", text) == []


@pytest.mark.parametrize("path", TEX_FILES, ids=lambda p: p.name)
def test_a_negative_number_has_a_minus_sign_not_a_hyphen(path: Path) -> None:
    text = re.sub(r"\$[^$]*\$", "", _typeset(path))

    assert re.findall(r"(?<![\w.\-])-\d[\d.]*", text) == []
