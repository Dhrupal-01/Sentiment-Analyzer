"""Every number in the README's and the report's prose has a source, and an invented one fails."""

import re
from pathlib import Path

import pytest
import scripts.check_claims as check_claims

from news_sentiment.evaluation import prose_numbers

DOCUMENTS = ("README.md", "docs/report/REPORT.md", "docs/report/main.tex")
NUMBERS, _, _ = check_claims._reported_results()


def _errors(name: str, text: str) -> list[str]:
    """What the two checks of a document's prose say about `text`."""
    lines = prose_numbers.prose(text).splitlines()
    rel = Path(name)
    return [
        *check_claims._check_prose_results(rel, lines, NUMBERS),
        *check_claims.prose_number_errors(rel, text, NUMBERS),
    ]


@pytest.mark.parametrize("name", DOCUMENTS)
def test_every_number_in_the_prose_changed_to_an_impossible_value_is_caught(name: str) -> None:
    """Whole numbers included: sizes, settings, years and pointers as well as scores."""
    text = Path(name).read_text(encoding="utf-8")
    prose = prose_numbers.prose(text)
    shown = prose_numbers._IDENTIFIERS.sub(prose_numbers._blank, prose)
    tokens = list(prose_numbers.NUMBER.finditer(shown))

    assert _errors(name, text) == []
    assert len(tokens) > (100 if name.startswith("docs/") else 10)
    for match in tokens:
        # As many digits as before, so that a year stays a year. No pointer points to 0.
        digit = "0" if len(match.group()) == 1 and match.group() != "0" else "9"
        wrong = re.sub(r"\d", digit, match.group())
        # Its paragraph is enough: the checks read one sentence at a time
        start = prose.rfind("\n\n", 0, match.start()) + 1
        end = prose.find("\n\n", match.end())
        changed = prose[start : match.start()] + wrong + prose[match.end() : end]
        line = prose[: match.start()].count("\n") + 1
        assert _errors(name, changed), f"{name}:{line}: {match.group()} is unchecked"


def test_no_number_hides_among_the_identifiers() -> None:
    """What the check skips as an identifier is an ADR, a citation, a name, code or a link."""
    skipped = set()
    for name in DOCUMENTS:
        text = prose_numbers.prose(Path(name).read_text(encoding="utf-8"))
        skipped |= {m.group() for m in prose_numbers._IDENTIFIERS.finditer(text)}
    numbered = {s for s in skipped if re.search(r"\d", s)}
    known = re.compile(
        r"ADR-0\d\d|F1|SEntFiN 1\.0|\((?:[A-Z][^()]*, )?20\d\d\)|\((?:[A-Z][^()]*, )?1994\)"
        r"|\]\([^)]*\)|https://\S+|Python 3\.11"  # link targets, and a version
        r"|\\cite\{[a-z]+\d{4}[a-z]+\}|\$S_k\$|\\setcounter\{table\}\{0\}"
    )

    assert numbered and [s for s in numbered if not known.fullmatch(s)] == []


def test_a_new_number_without_a_source_is_an_error() -> None:
    text = "## 4. Results\n\nWe asked 37 readers.\n\nA beam search of width 12 is used (ADR-063).\n"

    assert _errors("docs/x.md", text) == [
        "docs/x.md:3: '37' has no source (see evaluation/prose_numbers.py)",
        "docs/x.md:5: '12' is not what faithfulness_results.json says",
    ]


# --------------------------------------------------------------------------------------
# REPORT.md says what main.tex says
# --------------------------------------------------------------------------------------

REFERENCE = {
    "tab:domain_gap": "1",
    "tab:mixed": "2",
    "tab:faithfulness": "3",
    "tab:comparisons": "B1",
    "tab:sentfin_comparisons": "B2",
    "tab:faithfulness_main": "B3",
    "tab:faithfulness_differences": "B4",
    "tab:faithfulness_ig_sum": "B5",
    "app:conclusions": "A",
    "app:comparisons": "B",
    "sec:limitations": "6",
}


def _sentences(text: str) -> list[str]:
    """The paragraphs of the report without markup, headings, citations or signs that differ."""
    text = re.sub(r"\\(?:begin|end)\{enumerate\}|\\label\{[^}]*\}|\\item\b", "\n\n", text)
    text = re.sub(r"(?m)^\\(?:setcounter|renewcommand|input|appendix|clearpage).*$", "\n", text)
    text = re.sub(r"\\ref\{([^}]*)\}", lambda m: REFERENCE[m[1]], text)
    text = re.sub(r"~?\\cite\{[^}]*\}", "", text)
    text = re.sub(r" \((?:[A-Z][^()]*, )?(?:19|20)\d\d\)", "", text)
    text = re.sub(r"\\(?:textbf|texttt|emph)\{([^}]*)\}", r"\1", text).replace("\\_", "_")
    for old, new in (("$-$", "-"), ("−", "-"), ("$\\pm$", "±"), ("\\%", "%"), ("``", '"')):
        text = text.replace(old, new)
    text = re.sub(r"\*\*|`|(?<!\w)\*(?=\w)|(?<=\w)\*(?!\w)", "", text.replace("''", '"'))
    paragraphs = [" ".join(p.replace("~", " ").split()) for p in re.split(r"\n\s*\n", text)]
    kept = [p for p in paragraphs if p and not re.match(r"#|---|\\(?!begin)", p)]
    return re.split(r"(?<=[.?:]) ", " ".join(kept))


def test_both_versions_of_the_report_say_the_same() -> None:
    markdown = Path("docs/report/REPORT.md").read_text(encoding="utf-8")
    latex = Path("docs/report/main.tex").read_text(encoding="utf-8")
    markdown = re.sub(r"(?m)^#(?!# References).*$", "", markdown[markdown.index("## Abstract") :])
    latex = re.sub(r"\\section\*?\{[^}]*\}", "\n\n", latex[latex.index("\\begin{abstract}") :])
    latex = re.sub(r"\\(?:begin|end)\{abstract\}", "\n\n", latex)
    # The PDF's tables are files of their own; tests/test_report_tables.py compares them
    generated = {}
    for name, text in (("REPORT.md", markdown), ("main.tex", latex)):
        for section in ("splits", "main_results"):
            text = re.sub(rf"(?m)^.*(?:BEGIN|END):generated:\w+_{section}\b.*$", "\n\n", text)
        text = re.sub(r"\\\[|\\\]|\$\$(.*?)\$\$", r"\n\n\1\n\n", text)
        text = re.sub(r"(?s)\\begin\{equation\}(.*?)\\end\{equation\}", r"\n\n\1\n\n", text)
        # Its own code blanks the other generated sections, tables and references
        generated[name] = _sentences(prose_numbers.prose(text))

    assert generated["REPORT.md"] == generated["main.tex"]
    assert len(generated["main.tex"]) > 100


@pytest.mark.parametrize(
    ("name", "table"),
    [
        ("README.md", "| Crowd | 0.98 |"),
        ("docs/report/REPORT.md", "| Crowd | 0.98 |"),
        ("docs/report/main.tex", "\\begin{tabular}{lc}\nCrowd & 0.98 \\\\\n\\end{tabular}"),
    ],
)
def test_a_table_outside_the_generated_sections_is_an_error(name: str, table: str) -> None:
    text = Path(name).read_text(encoding="utf-8")
    end = text.rindex("\\end{document}") if name.endswith(".tex") else len(text)

    errors = _errors(name, text[:end] + f"\n{table}\n" + text[end:])

    assert [e for e in errors if "table is not generated" in e]


@pytest.mark.parametrize("claim", ["It is 40x faster.", "It read 31K headlines.", "The 3rd run."])
def test_a_number_with_letters_after_it_is_still_a_number(claim: str) -> None:
    assert _errors("docs/x.md", claim + "\n")
