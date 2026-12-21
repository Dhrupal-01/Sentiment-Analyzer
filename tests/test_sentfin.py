"""Tests for the SEntFiN parser and its sets.

The small CSV rows below are fixtures written for these tests, never reported as headlines.
Tests that need the real file read the copy in data/benchmarks/sentfin.
"""

import logging
from collections import Counter
from pathlib import Path

import pytest

from news_sentiment.evaluation import sentfin

RAW = Path("data/benchmarks/sentfin/raw/SEntFiN.csv")
HEADER = "S No.,Title,Decisions,Words\n"


def _csv(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "sentfin.csv"
    path.write_text(HEADER + "".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def test_decisions_are_read_as_a_dict_of_company_labels() -> None:
    assert sentfin.parse_decisions("{'Acme': 'neutral'}") == {"Acme": "neutral"}
    assert sentfin.parse_decisions("{'Acme': 'positive', 'Zed': 'negative'}") == {
        "Acme": "positive",
        "Zed": "negative",
    }


@pytest.mark.parametrize(
    "raw",
    [
        "{'Zed's': 'neutral'}",  # an unescaped apostrophe, the fault in the real file
        "",
        "neutral",
        "['neutral']",
        "{}",
        "{'Acme': 'bullish'}",
        "{'Acme': None}",
        "{1: 'neutral'}",
        "{[]: 'neutral'}",
    ],
)
def test_anything_else_is_refused(raw: str) -> None:
    with pytest.raises(ValueError):
        sentfin.parse_decisions(raw)


def test_code_in_the_file_is_never_run(tmp_path: Path) -> None:
    marker = tmp_path / "ran"

    with pytest.raises(ValueError):
        sentfin.parse_decisions(f"{{'Acme': open({str(marker)!r}, 'w').name}}")

    assert not marker.exists()


def test_rows_that_do_not_parse_are_logged_and_left_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _csv(
        tmp_path,
        "1,Acme wins an order,{'Acme': 'positive'},4",
        "2,Zed's rating is cut,{'Zed's': 'negative'},4",
    )

    with caplog.at_level(logging.WARNING):
        rows, unparsed = sentfin.read_rows(path)

    assert rows == [sentfin.SentfinRow(1, "Acme wins an order", {"Acme": "positive"})]
    assert unparsed == [2]
    assert "2" in caplog.text


def test_a_file_with_other_columns_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.csv"
    path.write_text("id,text\n1,x\n", encoding="utf-8")

    with pytest.raises(ValueError, match="columns"):
        sentfin.read_rows(path)


@pytest.mark.parametrize(
    ("entities", "expected"),
    [
        ({"A": "neutral"}, "single"),
        ({"A": "neutral", "B": "neutral"}, "agree"),
        ({"A": "neutral", "B": "positive"}, "mixed"),
        ({"A": "negative", "B": "positive", "C": "positive"}, "mixed"),
    ],
)
def test_the_set_follows_from_the_companies_and_their_labels(
    entities: dict[str, str], expected: str
) -> None:
    assert sentfin.set_of(sentfin.SentfinRow(1, "x", entities)) == expected


def test_the_real_file_has_the_expected_counts() -> None:
    rows, unparsed = sentfin.read_rows(RAW)
    sets = {name: [r for r in rows if sentfin.set_of(r) == name] for name in sentfin.SETS}

    assert len(rows) + len(unparsed) == 10_753
    assert len(unparsed) == 13
    assert {name: len(members) for name, members in sets.items()} == {
        "single": 7_906,
        "agree": 1_608,
        "mixed": 1_226,
    }
    assert Counter(label for r in sets["single"] for label in r.entities.values()) == {
        "positive": 2_837,
        "neutral": 2_693,
        "negative": 2_376,
    }
    both = [r for r in sets["mixed"] if {"positive", "negative"} <= set(r.entities.values())]
    assert len(both) == 156
    assert len(rows) - len({r.text for r in rows}) == 67
