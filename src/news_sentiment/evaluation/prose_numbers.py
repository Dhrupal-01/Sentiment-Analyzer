"""Every number in the report's prose has a source.

scripts/check_claims.py compares the scores in a sentence that names a model and a metric with
reports/. This module covers the rest of the README and of both versions of the report: the
sizes, settings, years and pointers, whole numbers included. A number that is neither a score
the sentence rule reads nor one of the facts below is an error, so none can be typed in
without saying where it comes from.
"""

import inspect
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

WORDS = {
    word: n
    for n, word in enumerate(
        ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), start=1
    )
}
_WORD = "|".join(WORDS)
NUMBER = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?")

# What holds digits but states no number: blanked before the numbers are looked for.
_IDENTIFIERS = re.compile(
    r"\\setcounter\{table\}\{0\}|\\(?:cite|label|ref|input|texttt|renewcommand|begin|end)\{[^}]*\}"
    r"|`[^`]*`"  # code
    r"|\]\([^)]*\)|https?://\S+"  # link targets
    r"|\$-\$|\$\\pm\$|\$[^$]+\$"  # maths; the two signs first, as numbers stand between them
    r"|\((?:[A-Z][^()]*, )?(?:19|20)\d\d\)"  # the year of a citation: (Edin et al., 2025)
    r"|\bADR-\d+|\bF1\b|\bSEntFiN 1\.0|\bT4\b|\bint8\b|\bPython 3\.\d+|\bNode\.js \d+"
)
_COMMENT_OR_BLOCK = re.compile(
    r"<!-- BEGIN:generated:(\w+) -->.*?<!-- END:generated:\1 -->"
    r"|% BEGIN:generated:(\w+).*?% END:generated:\2"
    r"|\\begin\{equation\}.*?\\end\{equation\}|\$\$.*?\$\$|```.*?```"
    r"|(?m:^%[^\n]*$)",  # DOTALL: a dot would run past the end of the comment
    re.DOTALL,
)
_TABLE_ROW = re.compile(r"(?m)^\s*\|.*$|\\begin\{tabular\}")
# The number of a heading or of a list item
_ENUMERATOR = re.compile(r"(?m)^(\s*(?:#+ )?)\d+\.(?= )")


@dataclass(frozen=True)
class Fact:
    """A phrase that states numbers, and the values each of them may have.

    When ordered, the first number must be the first value, the second the second, and so on.
    """

    phrase: re.Pattern[str]
    values: Callable[[Path], list[float]]
    source: str
    ordered: bool = False


def _load(path: Path) -> dict[str, Any]:
    return _load_version(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=16)
def _load_version(path: Path, _modified: int) -> dict[str, Any]:
    """Read once per version of the file: a document states dozens of facts."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _faith(root: Path) -> dict[str, Any]:
    return _load(root / "reports/explainability/faithfulness_results.json")


def _config(*keys: str) -> Callable[[Path], list[float]]:
    return lambda root: [float(_faith(root)["config"][k]) for k in keys]


def _splits(name: str) -> Callable[[Path], list[float]]:
    def values(root: Path) -> list[float]:
        counts = _load(root / "data/benchmarks" / name / "metadata.json")["split_counts"]
        return [float(counts[key]) for key in ("train", "val", "test")]

    return values


def _synthetic(root: Path) -> list[float]:
    path = root / "data/benchmarks/synthetic_dev_set.jsonl"
    return [float(sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line))]


def _years(root: Path) -> list[float]:
    """The period of SEntFiN's headlines, as ADR-047 records it from the dataset's paper."""
    text = (root / "docs/DECISIONS.md").read_text(encoding="utf-8")
    section = text.split("## ADR-047", 1)[1].split("\n## ", 1)[0]
    match = re.search(r"SEntFiN's, which are from (\d{4}) to (\d{4})", section)
    return [float(year) for year in match.groups()] if match else []


def _level(root: Path) -> list[float]:
    return [100 * _faith(root)["results"]["intervals"]["single"]["confidence"]]


def _ig_steps(_: Path) -> list[float]:
    from news_sentiment.explain.integrated_gradients import _run_captum_ig

    default = inspect.signature(_run_captum_ig).parameters["n_steps"].default
    return [float(default)]


def _seeds(root: Path) -> list[float]:
    return [
        float(len(_load(root / "reports" / folder / "run_summary.json")["seeds"]))
        for folder in ("training", "training_sentfin")
    ]


def _between(low: int, high: int) -> Callable[[Path], list[float]]:
    return lambda _: [float(n) for n in range(low, high + 1)]


def _fact(
    phrase: str, values: Callable[[Path], list[float]], source: str, ordered: bool = False
) -> Fact:
    return Fact(re.compile(phrase.replace("WORD", _WORD), re.IGNORECASE), values, source, ordered)


FACTS = (
    _fact(
        r"([\d,]+) for training, ([\d,]+) for validation and ([\d,]+) for testing",
        _splits("sentfin"),
        "data/benchmarks/sentfin/metadata.json",
        ordered=True,
    ),
    _fact(r"(\d{4}) (?:to|and) (\d{4})", _years, "ADR-047", ordered=True),
    _fact(r"([\d,]+) author-written headlines", _synthetic, "synthetic_dev_set.jsonl"),
    _fact(r"([\d.]+)\\?% (?:confidence interval|interval|CI)", _level, "faithfulness_results.json"),
    _fact(r"sum over (\d+) steps", _ig_steps, "explain/integrated_gradients.py"),
    _fact(
        r"(?:headlines of|above) (\d+) words(?: or fewer)?",
        _config("exact_bounds_words"),
        "faithfulness_results.json, exact_bounds_words",
    ),
    _fact(
        r"(?:those of|sentences of|within) (\d+) words",
        lambda root: [float(_faith(root)["sets"]["financial_phrasebank_short"]["max_space_words"])],
        "faithfulness_results.json, max_space_words",
    ),
    _fact(r"beam search of width (\d+)", _config("beam_size"), "faithfulness_results.json"),
    _fact(r"sample of (\d+) headlines", _config("sample_size"), "faithfulness_results.json"),
    _fact(r"\bseed (\d+)", _config("sample_seed"), "faithfulness_results.json"),
    _fact(r"\b(WORD) random orders", _config("random_orders"), "faithfulness_results.json"),
    _fact(r"\b(WORD) seeds", _seeds, "run_summary.json"),
    _fact(
        r"\b(?:over (?:the )?(WORD) models|(WORD) transformers)\b",
        lambda root: [float(len(_faith(root)["results"]["pooled_models"]))],
        "faithfulness_results.json, pooled_models",
    ),
    _fact(
        r"\bSo (0) is the worst order and (1) the best", _between(0, 1), "the metric", ordered=True
    ),
    # Pointers: they must point at something that exists
    _fact(r"\bcomparisons? (\d)(?: to (\d))?", _between(1, 6), "ADR-052"),
    _fact(r"\bpredictions? (\d)(?: (?:and|to) (\d))?", _between(1, 4), "ADR-051"),
    _fact(r"\bitems? (\d)(?: to (\d))?", _between(1, 9), "the list of limits"),
    _fact(r"\bTables? (\d)(?:, (\d))?(?: (?:and|to) (\d))?", _between(1, 3), "the tables"),
    _fact(r"\bSections? (\d)", _between(1, 6), "the sections"),
)


def _blank(match: re.Match[str]) -> str:
    """Spaces in place of the text, its line breaks kept, so that no position moves."""
    return re.sub(r"[^\n]", " ", match.group())


def prose(text: str) -> str:
    """The prose of a document: no generated section, table, maths, code, reference list
    or number of a heading or list item. Each line keeps its place."""
    if "\\begin{document}" in text:
        start = text.index("\\begin{abstract}")
        text = re.sub(r"[^\n]", " ", text[:start]) + text[start:]
    text = re.sub(r"(?ms)^## References$.*?(?=^---$|\Z)", _blank, text)
    for not_prose in (_COMMENT_OR_BLOCK, _TABLE_ROW, _ENUMERATOR):
        text = not_prose.sub(_blank, text)
    return text


def typed_tables(text: str) -> list[int]:
    """The lines of a document that start a table outside its generated sections."""
    kept = _COMMENT_OR_BLOCK.sub(_blank, text)
    lines = [kept[: m.start()].count("\n") + 1 for m in _TABLE_ROW.finditer(kept)]
    return [line for line in lines if line - 1 not in lines]


def _value(token: str) -> float:
    word = WORDS.get(token.lower())
    return float(word if word is not None else token.replace(",", ""))


def unsourced_numbers(
    sentence: str, root: Path, is_score: Callable[[int], bool]
) -> Iterator[tuple[str, str]]:
    """The numbers of one sentence without a source, each with what is wrong with it.

    is_score says whether the number at a position is one the sentence rule has compared with
    reports/ already.
    """
    shown = _IDENTIFIERS.sub(_blank, sentence)
    sourced: set[int] = set()
    for fact in FACTS:
        for match in fact.phrase.finditer(shown):
            allowed = fact.values(root)
            for group in range(1, (match.lastindex or 0) + 1):
                if match.group(group) is None:
                    continue
                sourced.add(match.start(group))
                right = allowed[group - 1 : group] if fact.ordered else allowed
                if _value(match.group(group)) not in right:
                    yield match.group(group), f"is not what {fact.source} says"
    for match in NUMBER.finditer(shown):
        if match.start() not in sourced and not is_score(match.start()):
            yield (
                match.group(),
                "has no source (see evaluation/prose_numbers.py)",
            )
