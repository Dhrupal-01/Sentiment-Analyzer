"""The report cites only what references.bib holds, and both versions list the same works."""

import re
from pathlib import Path

REPORT = Path("docs/report")
BIB = (REPORT / "references.bib").read_text(encoding="utf-8")


def _entries() -> dict[str, str]:
    return {m[1]: m[0] for m in re.finditer(r"@\w+\{([^,]+),.*?\n\}", BIB, re.DOTALL)}


def _field(entry: str, name: str) -> str:
    match = re.search(rf"(?m)^\s*{name}\s*=\s*\{{(.*)\}},?$", entry)
    assert match, f"no {name} in {entry}"
    return re.sub(r"[{}]", "", match[1])


def test_every_citation_has_an_entry_and_every_entry_is_cited() -> None:
    tex = (REPORT / "main.tex").read_text(encoding="utf-8")
    cited = {key for keys in re.findall(r"\\cite\{([^}]+)\}", tex) for key in keys.split(",")}

    assert cited
    assert cited == set(_entries())


def test_the_markdown_report_lists_the_same_works() -> None:
    text = (REPORT / "REPORT.md").read_text(encoding="utf-8").split("\n## References\n")[1]
    listed = [
        line for line in re.split(r"\n#|\n---", text)[0].splitlines() if line.startswith("- ")
    ]

    assert len(listed) == len(_entries())
    for entry in _entries().values():
        title, year = _field(entry, "title"), _field(entry, "year")
        assert [line for line in listed if title in line and f"({year})" in line], title
