"""Benchmark dataset management for Financial PhraseBank and in-domain evaluation."""

import hashlib
import json
import random
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path("data/benchmarks")
FPB_DIR = DATA_DIR / "financial_phrasebank"
FPB_RAW_URL = (
    "https://raw.githubusercontent.com/maxwellsarpong/NLP-financial-text-processing-dataset/"
    "master/Sentences_AllAgree.txt"
)

# Author-written headlines for pipeline tests only. Never a benchmark, never in a result.
SYNTHETIC_DEV_SET_PATH = DATA_DIR / "synthetic_dev_set.jsonl"
SYNTHETIC_PROVIDER = "synthetic_dev_set"

# Reason recorded under "not_run" for a model that a script run was not asked to evaluate
NOT_REQUESTED_REASON = "not requested in this run"

_HOME_DIRS = re.compile(r"(?:/Users/|/home/)[^/\s'\"]+|[A-Za-z]:\\Users\\[^\\\s'\"]+")


def redact_local_paths(text: str) -> str:
    """Remove local directories from text that is written to reports/ or docs/.

    The repository root becomes a relative path and any home directory becomes "~", so a
    load error such as "missing in '/Users/<name>/repo/models/x'" publishes no username.
    """
    root = str(Path.cwd().resolve())
    text = text.replace(root + "/", "").replace(root + "\\", "").replace(root, ".")
    text = text.replace(str(Path.home()), "~")
    return _HOME_DIRS.sub("~", text)


def reject_synthetic_dataset(path: Path) -> None:
    """Raise ValueError if path is the synthetic dev set, which must never be evaluated."""
    if path.resolve() == SYNTHETIC_DEV_SET_PATH.resolve() or path.name == (
        SYNTHETIC_DEV_SET_PATH.name
    ):
        raise ValueError(
            f"{path} is the synthetic dev set (author-written, for tests only). "
            "It must never be evaluated or reported as in-domain data."
        )


NEAR_DUPLICATE_RULE = (
    "lower-case, then keep only the letters a-z (drops numbers, spaces, punctuation)"
)


def near_duplicate_key(text: str) -> str:
    """Key under which two sentences count as near-duplicates.

    Sentences such as "EUR 109mn" and "EUR 91.6 mn" differ only in numbers, spacing or
    punctuation; they get the same key.
    """
    return re.sub(r"[^a-z]", "", text.lower())


@dataclass(frozen=True)
class BenchmarkItem:
    """A single labeled sentence in a benchmark dataset."""

    id: int
    text: str
    label: str  # positive, neutral, negative


def phrasebank_dir() -> Path:
    """The prepared PhraseBank split: under the working directory, else under the repo root."""
    for directory in (FPB_DIR, Path(__file__).resolve().parents[3] / FPB_DIR):
        if (directory / "metadata.json").is_file():
            return directory
    return FPB_DIR


def phrasebank_split_counts(fpb_dir: Path | None = None) -> dict[str, int]:
    """Sentences per split ("train", "val", "test") as metadata.json records them.

    Read from the data rather than typed into code or docs, so the counts cannot go stale.
    Empty if the split has not been prepared.
    """
    metadata = (fpb_dir or phrasebank_dir()) / "metadata.json"
    if not metadata.is_file():
        return {}
    counts = json.loads(metadata.read_text(encoding="utf-8"))["split_counts"]
    return {name: int(n) for name, n in counts.items()}


def near_duplicate_test_ids(fpb_dir: Path | None = None) -> list[int]:
    """Test sentences that are near-duplicates of a train sentence, as splits.json lists them.

    Empty if the split has not been prepared.
    """
    splits_file = (fpb_dir or phrasebank_dir()) / "splits.json"
    if not splits_file.is_file():
        return []
    splits = json.loads(splits_file.read_text(encoding="utf-8"))
    return sorted(int(e["test"]) for e in splits.get("near_duplicates", {}).get("test_train", []))


def ensure_financial_phrasebank(
    dest_dir: Path | None = None,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    force: bool = False,
) -> dict[str, Path]:
    """Ensure Financial PhraseBank (AllAgree subset) is downloaded and split deterministically.

    Choice Justification:
    The 100% agreement subset (AllAgree) ensures unambiguous, zero-noise ground-truth
    sentiment where all 5-8 annotators reached complete consensus. Lower agreement subsets
    introduce human annotator variance and subjectivity into model benchmarking.

    Args:
        dest_dir: Target directory (defaults to data/benchmarks/financial_phrasebank).
        seed: Random seed for deterministic train/val/test partitioning.
        train_ratio: Fraction for training split (default 0.70).
        val_ratio: Fraction for validation split (default 0.15).
        test_ratio: Fraction for testing split (default 0.15).
        force: Rebuild the split files even if they exist.

    Returns:
        Dictionary mapping split names to their jsonl file paths.
    """
    target_dir = dest_dir or FPB_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = target_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_file = raw_dir / "Sentences_AllAgree.txt"

    train_file = target_dir / "train.jsonl"
    val_file = target_dir / "val.jsonl"
    test_file = target_dir / "test.jsonl"
    splits_file = target_dir / "splits.json"
    metadata_file = target_dir / "metadata.json"

    # If already prepared, return immediately
    if not force and train_file.exists() and val_file.exists() and test_file.exists():
        return {
            "train": train_file,
            "val": val_file,
            "test": test_file,
        }

    # 1. Download raw file if not present (checking local repo file first)
    if not raw_file.exists():
        repo_raw = Path("data/benchmarks/financial_phrasebank/raw/Sentences_AllAgree.txt")
        if repo_raw.exists():
            content = repo_raw.read_bytes()
            raw_file.write_bytes(content)
        else:
            req = urllib.request.Request(FPB_RAW_URL, headers={"User-Agent": "NewsSentiment/0.1.0"})
            with urllib.request.urlopen(req) as resp:
                content = resp.read()
            raw_file.write_bytes(content)
    else:
        content = raw_file.read_bytes()

    sha256 = hashlib.sha256(content).hexdigest()

    # 2. Parse sentences and labels
    lines = content.decode("utf-8", errors="replace").strip().split("\n")
    items: list[BenchmarkItem] = []
    class_counts: dict[str, int] = {}

    for idx, line in enumerate(lines):
        line = line.strip()
        if not line or "@" not in line:
            continue
        text, raw_label = line.rsplit("@", 1)
        label = raw_label.strip().lower()
        items.append(BenchmarkItem(id=idx, text=text.strip(), label=label))
        class_counts[label] = class_counts.get(label, 0) + 1

    # 3. Deterministic stratification/splitting by class with fixed seed
    rng = random.Random(seed)
    class_indices: dict[str, list[int]] = {}
    for item in items:
        class_indices.setdefault(item.label, []).append(item.id)

    train_ids: list[int] = []
    val_ids: list[int] = []
    test_ids: list[int] = []

    for label_indices in class_indices.values():
        shuffled = list(label_indices)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_ids.extend(shuffled[:n_train])
        val_ids.extend(shuffled[n_train : n_train + n_val])
        test_ids.extend(shuffled[n_train + n_val :])

    train_ids.sort()
    val_ids.sort()
    test_ids.sort()

    item_by_id = {it.id: it for it in items}

    # A sentence in validation or test must not also be in train. Drop its train copy only,
    # so the evaluation splits stay as they are.
    removed_from_train = _train_copies_of(item_by_id, train_ids, {"val": val_ids, "test": test_ids})
    removed_ids = {r["id"] for r in removed_from_train}
    train_ids = [i for i in train_ids if i not in removed_ids]

    # Save splits ID mapping, with what was removed and the near-duplicates that remain
    splits_data = {
        "seed": seed,
        "splits": {
            "train": train_ids,
            "val": val_ids,
            "test": test_ids,
        },
        "removed_from_train": removed_from_train,
        "near_duplicate_rule": NEAR_DUPLICATE_RULE,
        "near_duplicates": {
            "test_train": _near_duplicates(item_by_id, ("test", test_ids), ("train", train_ids)),
            "val_train": _near_duplicates(item_by_id, ("val", val_ids), ("train", train_ids)),
            "val_test": _near_duplicates(item_by_id, ("val", val_ids), ("test", test_ids)),
        },
    }
    splits_file.write_text(json.dumps(splits_data, indent=2), encoding="utf-8")

    # Save JSONL files
    def _save_jsonl(path: Path, ids: list[int]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item_id in ids:
                it = item_by_id[item_id]
                f.write(json.dumps({"id": it.id, "text": it.text, "label": it.label}) + "\n")

    _save_jsonl(train_file, train_ids)
    _save_jsonl(val_file, val_ids)
    _save_jsonl(test_file, test_ids)

    # Save metadata
    metadata = {
        "dataset_name": "Financial PhraseBank",
        "subset": "Sentences_AllAgree (100% agreement)",
        "source_citation": (
            "Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). "
            "Good debt or bad debt: Detecting semantic orientations in economic texts. "
            "Journal of the Association for Information Science and Technology, 65(4), 782-796."
        ),
        "source_url": FPB_RAW_URL,
        "license": (
            "Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)"
        ),
        "sha256": sha256,
        "seed": seed,
        "total_samples": len(items),
        "split_counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "class_distribution_all": class_counts,
        "justification": (
            "Selected the 100% agreement subset (AllAgree) to establish an unambiguous, zero-noise "
            "gold standard. Sentences with lower agreement (50%, 66%, 75%) contain subjective or "
            "ambiguous framing that introduces inter-annotator noise. Unanimous consensus "
            "guarantees that evaluation errors reflect true model classification failure."
        ),
    }
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "train": train_file,
        "val": val_file,
        "test": test_file,
    }


def _train_copies_of(
    item_by_id: dict[int, BenchmarkItem], train_ids: list[int], others: dict[str, list[int]]
) -> list[dict[str, object]]:
    """Train sentences whose exact text is also in another split, with the id they copy."""
    first_by_text: dict[str, tuple[str, int]] = {}
    for split_name, ids in others.items():
        for item_id in ids:
            first_by_text.setdefault(item_by_id[item_id].text, (split_name, item_id))
    removed: list[dict[str, object]] = []
    for item_id in train_ids:
        match = first_by_text.get(item_by_id[item_id].text)
        if match:
            removed.append({"id": item_id, "duplicate_of": {"split": match[0], "id": match[1]}})
    return removed


def _near_duplicates(
    item_by_id: dict[int, BenchmarkItem], split: tuple[str, list[int]], ref: tuple[str, list[int]]
) -> list[dict[str, object]]:
    """Each sentence of one split with the ids in another split that share its near-dup key."""
    (name, ids), (ref_name, ref_ids) = split, ref
    by_key: dict[str, list[int]] = {}
    for ref_id in ref_ids:
        by_key.setdefault(near_duplicate_key(item_by_id[ref_id].text), []).append(ref_id)
    found: list[dict[str, object]] = []
    for item_id in ids:
        matches = by_key.get(near_duplicate_key(item_by_id[item_id].text))
        if matches:
            found.append({name: item_id, ref_name: matches})
    return found


def load_benchmark_split(split_file: Path) -> list[BenchmarkItem]:
    """Load benchmark items from a jsonl split file."""
    if not split_file.exists():
        raise FileNotFoundError(f"Benchmark file not found: {split_file}")

    items: list[BenchmarkItem] = []
    with split_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            items.append(BenchmarkItem(id=data["id"], text=data["text"], label=data["label"]))
    return items
