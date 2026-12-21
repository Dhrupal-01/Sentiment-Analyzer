"""SEntFiN 1.0: Indian financial headlines with a sentiment label for each company they name.

A label describes one company (or index, sector or commodity), not the headline. A headline
that names one of them is in the set ``single``. One that names several is in ``agree`` when
all its labels are the same, and in ``mixed`` when they differ.
"""

from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
from pathlib import Path

from news_sentiment.config.logging import get_logger

logger = get_logger(__name__)

COLUMNS = ["S No.", "Title", "Decisions", "Words"]
LABELS = ("negative", "neutral", "positive")
SETS = ("single", "agree", "mixed")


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
