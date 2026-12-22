"""SEntFiN 1.0: Indian financial headlines with a sentiment label for each company they name.

A label describes one company (or index, sector or commodity), not the headline. A headline
that names one of them is in the set ``single``. One that names several is in ``agree`` when
all its labels are the same, and in ``mixed`` when they differ. Only ``single`` is split into
train, validation and test; the other two are for testing only (ADR-046).
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from news_sentiment.config.logging import get_logger
from news_sentiment.evaluation.benchmarks import DATA_DIR, NEAR_DUPLICATE_RULE, near_duplicate_key

logger = get_logger(__name__)

COLUMNS = ["S No.", "Title", "Decisions", "Words"]
LABELS = ("negative", "neutral", "positive")
SETS = ("single", "agree", "mixed")
RAW_FILE = Path("raw") / "SEntFiN.csv"
SEED = 42
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
SENTFIN_DIR = DATA_DIR / "sentfin"


def sentfin_dir() -> Path:
    """The prepared SEntFiN sets: under the working directory, else under the repo root."""
    for directory in (SENTFIN_DIR, Path(__file__).resolve().parents[3] / SENTFIN_DIR):
        if (directory / "metadata.json").is_file():
            return directory
    return SENTFIN_DIR


def load_set(path: Path) -> list[dict[str, Any]]:
    """The records of one set file: id, text, entities, and a label except in "mixed"."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def sentfin_split_counts(directory: Path | None = None) -> dict[str, int]:
    """Headlines per split of "single", from metadata.json; empty if it is missing."""
    meta = (directory or sentfin_dir()) / "metadata.json"
    if not meta.is_file():
        return {}
    counts: dict[str, int] = json.loads(meta.read_text(encoding="utf-8"))["split_counts"]
    return counts


@dataclass(frozen=True)
class SentfinRow:
    """One headline: its "S No.", its title, and the label of each company."""

    id: int
    text: str
    entities: dict[str, str]


def parse_decisions(raw: str) -> dict[str, str]:
    """The company labels in a "Decisions" cell, which holds a Python dict as text.

    ast.literal_eval reads literals only, so nothing in the file can run. Raises ValueError
    for anything but a dict from company names to the three labels.
    """
    try:
        value = ast.literal_eval(raw)
    except (SyntaxError, TypeError, ValueError) as exc:
        raise ValueError(f"not a Python literal: {raw!r}") from exc
    if not isinstance(value, dict) or not value:
        raise ValueError(f"not a dict of company labels: {raw!r}")
    for company, label in value.items():
        if not isinstance(company, str) or label not in LABELS:
            raise ValueError(f"not a company with one of {LABELS}: {raw!r}")
    return value


def read_rows(path: Path) -> tuple[list[SentfinRow], list[int]]:
    """The rows of SEntFiN.csv, and the "S No." of every row whose labels do not parse."""
    rows: list[SentfinRow] = []
    unparsed: list[int] = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"expected the columns {COLUMNS}, found {reader.fieldnames}")
        for record in reader:
            row_id = int(record["S No."])
            try:
                entities = parse_decisions(record["Decisions"])
            except ValueError as exc:
                logger.warning("SEntFiN row %d left out: %s", row_id, exc)
                unparsed.append(row_id)
                continue
            rows.append(SentfinRow(row_id, record["Title"].strip(), entities))
    return rows, unparsed


def set_of(row: SentfinRow) -> str:
    """The set a headline belongs to: "single", "agree" or "mixed"."""
    if len(row.entities) == 1:
        return "single"
    return "agree" if len(set(row.entities.values())) == 1 else "mixed"


def _near_duplicate_groups(rows: Iterable[SentfinRow]) -> list[list[SentfinRow]]:
    """Rows grouped by near-duplicate key, in id order."""
    groups: dict[str, list[SentfinRow]] = {}
    for row in sorted(rows, key=lambda r: r.id):
        groups.setdefault(near_duplicate_key(row.text), []).append(row)
    return list(groups.values())


def _label(row: SentfinRow) -> str:
    """The label shared by every company of a "single" or "agree" headline."""
    (label,) = set(row.entities.values())
    return label


def split_single(
    rows: Iterable[SentfinRow], keys_in_other_sets: Collection[str], seed: int = SEED
) -> dict[str, list[int]]:
    """Split the "single" headlines 70/15/15 within each label. Returns ids per split.

    Near-duplicates are moved as one group, so they never fall on two sides; a group counts
    under the label of its first row. A group whose key is also in another set goes to test,
    because the other sets are test only.
    """
    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    by_label: dict[str, list[list[SentfinRow]]] = {label: [] for label in LABELS}
    for group in _near_duplicate_groups(rows):
        by_label[_label(group[0])].append(group)

    rng = random.Random(seed)
    for groups in by_label.values():
        n = sum(len(group) for group in groups)
        remaining = {"train": int(n * TRAIN_RATIO), "val": int(n * VAL_RATIO)}
        free = []
        for group in groups:
            if near_duplicate_key(group[0].text) in keys_in_other_sets:
                splits["test"].extend(row.id for row in group)
            else:
                free.append(group)
        rng.shuffle(free)
        for group in free:
            side = next((name for name, left in remaining.items() if left > 0), "test")
            splits[side].extend(row.id for row in group)
            if side in remaining:
                remaining[side] -= len(group)
    return {name: sorted(ids) for name, ids in splits.items()}


def _conflicting_labels(
    rows: Iterable[SentfinRow], splits: dict[str, list[int]]
) -> list[dict[str, Any]]:
    """The "single" titles that appear more than once with different labels."""
    side = {row_id: name for name, ids in splits.items() for row_id in ids}
    by_title: dict[str, list[SentfinRow]] = {}
    for row in rows:
        by_title.setdefault(row.text, []).append(row)
    return [
        {
            "ids": [r.id for r in copies],
            "labels": [_label(r) for r in copies],
            "split": side[copies[0].id],
        }
        for copies in by_title.values()
        if len({_label(r) for r in copies}) > 1
    ]


def _refuse_phrasebank_overlap(rows: Iterable[SentfinRow], phrasebank_texts: list[str]) -> None:
    keys = {near_duplicate_key(text) for text in phrasebank_texts}
    shared = [row.id for row in rows if near_duplicate_key(row.text) in keys]
    if shared:
        raise ValueError(f"SEntFiN rows that are also in the Financial PhraseBank: {shared}")


def _record(row: SentfinRow) -> dict[str, Any]:
    """A JSONL record. A "mixed" headline has no label of its own, so none is written."""
    record: dict[str, Any] = {"id": row.id, "text": row.text}
    if set_of(row) != "mixed":
        record["label"] = _label(row)
    return {**record, "entities": row.entities}


def write_sets(data_dir: Path, phrasebank_texts: list[str]) -> dict[str, Any]:
    """Write the sets, splits.json and metadata.json from raw/SEntFiN.csv. Returns metadata.

    Raises ValueError, before writing anything, if a headline is also in the PhraseBank.
    """
    raw_file = data_dir / RAW_FILE
    rows, unparsed = read_rows(raw_file)
    _refuse_phrasebank_overlap(rows, phrasebank_texts)

    sets = {name: [r for r in rows if set_of(r) == name] for name in SETS}
    other_keys = {near_duplicate_key(r.text) for r in (*sets["agree"], *sets["mixed"])}
    splits = split_single(sets["single"], other_keys)
    by_id = {r.id: r for r in rows}

    def label_counts(members: Iterable[SentfinRow]) -> dict[str, int]:
        return dict(sorted(Counter(_label(r) for r in members).items()))

    files = {name: [by_id[i] for i in ids] for name, ids in splits.items()}
    files |= {"agree": sets["agree"], "mixed": sets["mixed"]}
    for name, members in files.items():
        lines = [json.dumps(_record(r), ensure_ascii=False) + "\n" for r in members]
        (data_dir / f"{name}.jsonl").write_text("".join(lines), encoding="utf-8")

    split_record = {
        "seed": SEED,
        "splits": splits,
        "near_duplicate_rule": NEAR_DUPLICATE_RULE,
        "near_duplicate_groups": [
            [r.id for r in group]
            for group in _near_duplicate_groups(sets["single"])
            if len(group) > 1
        ],
        "moved_to_test": [r.id for r in sets["single"] if near_duplicate_key(r.text) in other_keys],
        "conflicting_labels": _conflicting_labels(sets["single"], splits),
    }
    both = {"positive", "negative"}
    metadata: dict[str, Any] = {
        "dataset_name": "SEntFiN 1.0",
        "source_citation": (
            "Sinha, A., Kedas, S., Kumar, R., & Malo, P. (2022). SEntFiN 1.0: Entity-aware "
            "sentiment analysis for financial news. Journal of the Association for Information "
            "Science and Technology, 73(9), 1314-1335."
        ),
        "source_url": "https://github.com/pyRis/SEntFiN",
        "license": "MIT (see LICENSE)",
        "sha256": hashlib.sha256(raw_file.read_bytes()).hexdigest(),
        "rows": len(rows) + len(unparsed),
        "unparsed_ids": unparsed,
        "repeated_titles": len(rows) - len({r.text for r in rows}),
        "sets": {
            "single": {"count": len(sets["single"]), "labels": label_counts(sets["single"])},
            "agree": {"count": len(sets["agree"]), "labels": label_counts(sets["agree"])},
            "mixed": {
                "count": len(sets["mixed"]),
                "with_positive_and_negative": sum(
                    both <= set(r.entities.values()) for r in sets["mixed"]
                ),
            },
        },
        "seed": SEED,
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "split_labels": {name: label_counts(files[name]) for name in splits},
        "phrasebank_sentences_checked": len(phrasebank_texts),
    }
    for name, content in (("splits", split_record), ("metadata", metadata)):
        text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
        (data_dir / f"{name}.json").write_text(text, encoding="utf-8")
    return metadata
