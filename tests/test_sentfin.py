"""Tests for the SEntFiN parser and its sets.

The small CSV rows below are fixtures written for these tests, never reported as headlines.
Tests that need the real file read the copy in data/benchmarks/sentfin.
"""

import json
import logging
from collections import Counter
from pathlib import Path

import pytest

from news_sentiment.evaluation import sentfin
from news_sentiment.evaluation.benchmarks import near_duplicate_key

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


def _name(n: int) -> str:
    """A title made of letters only, so no two are near-duplicates (the rule drops digits)."""
    return "Company " + "".join(chr(ord("a") + int(d)) for d in str(n))


def _single(n: int, label: str, text: str | None = None) -> sentfin.SentfinRow:
    return sentfin.SentfinRow(n, text or _name(n), {"Acme": label})


def _many_single() -> list[sentfin.SentfinRow]:
    return [
        _single(n, label)
        for start, label in ((1000, "positive"), (2000, "neutral"), (3000, "negative"))
        for n in range(start, start + 100)
    ]


def test_each_label_is_split_70_15_15() -> None:
    rows = _many_single()
    label_of = {r.id: r.entities["Acme"] for r in rows}

    splits = sentfin.split_single(rows, keys_in_other_sets=set())

    assert sorted(i for ids in splits.values() for i in ids) == sorted(label_of)
    for name, size in (("train", 70), ("val", 15), ("test", 15)):
        assert Counter(label_of[i] for i in splits[name]) == dict.fromkeys(sentfin.LABELS, size)


def test_the_split_depends_only_on_the_rows_and_the_seed() -> None:
    rows = _many_single()

    splits = sentfin.split_single(rows, keys_in_other_sets=set())

    assert sentfin.split_single(rows[::-1], keys_in_other_sets=set()) == splits
    assert sentfin.split_single(rows, keys_in_other_sets=set(), seed=7) != splits


def test_near_duplicates_stay_on_the_same_side_even_with_different_labels() -> None:
    pairs = []
    for n in range(100, 140):
        pairs.append(_single(n, "neutral", f"{_name(n)} at Rs 5"))
        pairs.append(_single(n + 500, "negative", f"{_name(n)} at Rs 7"))

    splits = sentfin.split_single(_many_single() + pairs, keys_in_other_sets=set())

    side = {i: name for name, ids in splits.items() for i in ids}
    assert all(side[n] == side[n + 500] for n in range(100, 140))
    assert {side[n] for n in range(100, 140)} == {"train", "val", "test"}


def test_a_headline_also_in_another_set_goes_to_test() -> None:
    rows = _many_single()
    shared = {near_duplicate_key(rows[n].text) for n in (0, 1, 2, 150)}

    splits = sentfin.split_single(rows, keys_in_other_sets=shared)

    assert {rows[n].id for n in (0, 1, 2, 150)} <= set(splits["test"])
    assert {name: len(ids) for name, ids in splits.items()} == {"train": 210, "val": 45, "test": 45}


def _small_dataset(tmp_path: Path) -> Path:
    """A data directory with 60 one-company rows and a few that need special handling."""
    labels = ("positive", "neutral", "negative")
    lines = [f"{n},{_name(n)},{{'Acme': '{labels[n % 3]}'}},2" for n in range(100, 160)]
    lines += [
        "200,Zed's rating is cut,{'Zed's': 'negative'},4",
        "201,Acme and Zed both rise,\"{'Acme': 'positive', 'Zed': 'positive'}\",5",
        "202,Acme overtakes Zed,\"{'Acme': 'positive', 'Zed': 'negative'}\",3",
        "203,Acme overtakes Zed,{'Acme': 'positive'},3",
        "204,Flat day for Acme,{'Acme': 'neutral'},4",
        "205,Flat day for Acme,{'Acme': 'negative'},4",
    ]
    (tmp_path / "raw").mkdir()
    _csv(tmp_path / "raw", *lines).rename(tmp_path / "raw" / "SEntFiN.csv")
    return tmp_path


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_sets_are_written_with_their_labels(tmp_path: Path) -> None:
    dest = _small_dataset(tmp_path)

    sentfin.write_sets(dest, phrasebank_texts=["Net sales rose ."])

    rows = {name: _jsonl(dest / f"{name}.jsonl") for name in ("train", "val", "test")}
    assert sum(len(r) for r in rows.values()) == 63
    assert all(r["label"] == r["entities"]["Acme"] for name in rows for r in rows[name])  # type: ignore[index]
    assert _jsonl(dest / "agree.jsonl") == [
        {
            "id": 201,
            "text": "Acme and Zed both rise",
            "label": "positive",
            "entities": {"Acme": "positive", "Zed": "positive"},
        }
    ]
    # No label: the file gives none for the headline, only one for each company.
    assert _jsonl(dest / "mixed.jsonl") == [
        {
            "id": 202,
            "text": "Acme overtakes Zed",
            "entities": {"Acme": "positive", "Zed": "negative"},
        }
    ]


def test_the_metadata_records_what_was_left_out_moved_or_in_conflict(tmp_path: Path) -> None:
    dest = _small_dataset(tmp_path)

    sentfin.write_sets(dest, phrasebank_texts=[])

    metadata = json.loads((dest / "metadata.json").read_text(encoding="utf-8"))
    splits = json.loads((dest / "splits.json").read_text(encoding="utf-8"))
    assert metadata["rows"] == 66
    assert metadata["unparsed_ids"] == [200]
    assert metadata["sets"]["single"]["count"] == 63
    assert metadata["sets"]["agree"] == {"count": 1, "labels": {"positive": 1}}
    assert metadata["sets"]["mixed"] == {"count": 1, "with_positive_and_negative": 1}
    assert metadata["repeated_titles"] == 2
    assert metadata["split_counts"] == {k: len(v) for k, v in splits["splits"].items()}
    assert splits["moved_to_test"] == [203]
    assert 203 in splits["splits"]["test"]
    (conflict,) = splits["conflicting_labels"]
    assert conflict["ids"] == [204, 205]
    assert conflict["labels"] == ["neutral", "negative"]
    assert {204, 205} <= set(splits["splits"][conflict["split"]])


@pytest.mark.parametrize("sentence", ["Flat day for Acme", "FLAT DAY for Acme 2 ."])
def test_a_headline_that_is_also_in_phrasebank_is_an_error(tmp_path: Path, sentence: str) -> None:
    dest = _small_dataset(tmp_path)

    with pytest.raises(ValueError, match="PhraseBank"):
        sentfin.write_sets(dest, phrasebank_texts=[sentence])

    assert not (dest / "test.jsonl").exists()
