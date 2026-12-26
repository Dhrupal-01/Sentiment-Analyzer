"""The README is short and in the order the author asked for, and links in the docs work."""

import re
from pathlib import Path

import pytest

README = Path("README.md")
TEXT = README.read_text(encoding="utf-8")
IN_ORDER = (
    "# Do sentiment models",
    "On SEntFiN's Indian financial headlines",  # the finding, pinned in test_approved_text.py
    "https://dhrupal-01.github.io/Sentiment-Analyzer/",
    "](.github/live-site.png)",
    "<!-- BEGIN:generated:results -->",
    "## Rerun it",
    "## Limits",
    "## AI assistance",
)


def test_the_readme_has_fewer_than_600_words() -> None:
    assert len(TEXT.split()) < 600


def test_the_readme_says_things_in_the_order_the_author_asked_for() -> None:
    positions = [TEXT.index(part) for part in IN_ORDER]

    assert positions == sorted(positions)


@pytest.mark.parametrize(
    "document",
    ["README.md", *sorted(str(p) for p in Path("docs").rglob("*.md"))],
)
def test_every_relative_link_points_to_a_file_and_a_heading(document: str) -> None:
    path = Path(document)
    for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://")):
            continue
        name, _, anchor = target.partition("#")
        file = path.parent / name if name else path
        assert file.exists(), f"{document}: {target}"
        if anchor:
            headings = re.findall(r"(?m)^#+ (.*)$", file.read_text(encoding="utf-8"))
            slugs = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
            assert anchor in slugs, f"{document}: {target}"
