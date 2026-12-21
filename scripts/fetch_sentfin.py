#!/usr/bin/env python3
"""Download SEntFiN 1.0 (MIT licence) at a pinned commit, check it, and write its sets.

Sinha, A., Kedas, S., Kumar, R., & Malo, P. (2022). SEntFiN 1.0: Entity-aware sentiment
analysis for financial news. JASIST, 73(9), 1314-1335. https://doi.org/10.1002/asi.24634

The licence notice is saved next to the data, as the licence requires. The sets and their
split are defined in news_sentiment.evaluation.sentfin (ADR-046).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import httpx

from news_sentiment.evaluation.benchmarks import load_benchmark_split
from news_sentiment.evaluation.sentfin import write_sets

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT_DIR / "data" / "benchmarks" / "sentfin"
PHRASEBANK_DIR = ROOT_DIR / "data" / "benchmarks" / "financial_phrasebank"

COMMIT = "eba43610fe3cb57a3e5773cd6c037da1f8992ad5"
BASE_URL = f"https://raw.githubusercontent.com/pyRis/SEntFiN/{COMMIT}"
# Name in the repository: where it is saved, and the SHA-256 it must have
FILES = {
    "SEntFiN.csv": (
        "raw/SEntFiN.csv",
        "570af7ba58f724f3fcc414dd5ba80da5b1a3b342134d76c6ebdf53a32c54a92f",
    ),
    "LICENSE": (
        "LICENSE",
        "961d32986ac3fa2fe2e55ebc7bbae1ba8d632412e98493d73bdf59f0ad8fc65f",
    ),
}


def _has_sha256(path: Path, expected: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected


def download(dest_dir: Path, client: httpx.Client) -> None:
    """Save every file that is missing or changed. Write nothing unless all hashes match."""
    checked: dict[Path, bytes] = {}
    for name, (relative_path, expected) in FILES.items():
        path = dest_dir / relative_path
        if _has_sha256(path, expected):
            continue
        response = client.get(f"{BASE_URL}/{name}")
        response.raise_for_status()
        actual = hashlib.sha256(response.content).hexdigest()
        if actual != expected:
            raise ValueError(f"{name}: SHA-256 is {actual}, expected {expected}")
        checked[path] = response.content
    for path, content in checked.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args(argv)

    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        download(args.dest, client)
    for relative_path, expected in FILES.values():
        print(f"{relative_path}: SHA-256 {expected} OK")

    phrasebank = [
        item.text
        for split in ("train", "val", "test")
        for item in load_benchmark_split(PHRASEBANK_DIR / f"{split}.jsonl")
    ]
    metadata = write_sets(args.dest, phrasebank)
    print(f"{metadata['rows']} rows, {len(metadata['unparsed_ids'])} left out (do not parse)")
    for name, entry in metadata["sets"].items():
        print(f"  {name}: {entry}")
    print(f"  single split: {metadata['split_counts']}")
    print(f"No headline is among {len(phrasebank)} Financial PhraseBank sentences")
    return 0


if __name__ == "__main__":
    sys.exit(main())
