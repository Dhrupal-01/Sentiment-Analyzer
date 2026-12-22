#!/usr/bin/env python3
"""Sort a model's test predictions by the comparison rule and count each group's errors.

Reads the predictions that scripts/evaluate.py wrote to reports/eval/benchmark_results.json
and the sentences of the split they were made on, applies the frozen rule in
news_sentiment.evaluation.comparison_patterns, and writes the counts, the errors and the
ADR-045 test to reports/error_analysis/comparison_patterns.json.

With --counts-only it reads the headline text of the SEntFiN sets and nothing else (no labels,
no predictions, no model) and writes each set's groups to
reports/error_analysis/sentfin_comparison_counts.json.

With --sentfin-single it runs the ADR-045 test as recorded: on the PhraseBank fine-tuned
model's labels for every SEntFiN "single" headline (train, val and test), which
scripts/evaluate.py saves under "sentfin_single_all", and writes
reports/error_analysis/sentfin_comparison_patterns.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.comparison_patterns import (
    GROUPS,
    MIN_NUMBER_ONLY,
    NOT_A_COMPARISON,
    NUMBER_ONLY,
    analyze,
    classify,
    rule,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARK = ROOT_DIR / "reports" / "eval" / "benchmark_results.json"
DEFAULT_DATASET = ROOT_DIR / "data" / "benchmarks" / "financial_phrasebank" / "test.jsonl"
DEFAULT_OUTPUT = ROOT_DIR / "reports" / "error_analysis" / "comparison_patterns.json"
DEFAULT_SENTFIN_DIR = ROOT_DIR / "data" / "benchmarks" / "sentfin"
DEFAULT_COUNTS_OUTPUT = ROOT_DIR / "reports" / "error_analysis" / "sentfin_comparison_counts.json"
DEFAULT_SINGLE_OUTPUT = ROOT_DIR / "reports" / "error_analysis" / "sentfin_comparison_patterns.json"
SINGLE_ALL_KEY = "sentfin_single_all"
# The commit at which ADR-045 froze the word lists; recorded with the result, as it asks.
RULE_FROZEN_AT = "e52d413"
SINGLE_SPLITS = ("train", "val", "test")
SENTFIN_SETS = (*SINGLE_SPLITS, "agree", "mixed")


def _git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT_DIR
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display(path: Path) -> str:
    """A path relative to the repository, or only its name, never a home directory."""
    try:
        return str(path.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return path.name


def _rows(paths: list[Path]) -> dict[int, dict[str, Any]]:
    return {
        r["id"]: r
        for path in paths
        for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    }


def _analyze_entry(entry: dict[str, Any], rows: dict[int, dict[str, Any]], source: str) -> Any:
    """The rule's counts and test for one model's predictions, after checking them."""
    ids = entry["item_ids"]
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"Item ids not in {source}: {missing[:5]}")
    differing = [i for i, g in zip(ids, entry["true_labels"], strict=True) if rows[i]["label"] != g]
    if differing:
        raise SystemExit(f"Gold labels differ from {source} for ids {differing[:5]}")
    return analyze(
        ids, [rows[i]["text"] for i in ids], entry["true_labels"], entry["predicted_labels"]
    )


def build_report(benchmark: Path, dataset: Path, key: str, model: str) -> dict[str, Any]:
    results = json.loads(benchmark.read_text(encoding="utf-8"))
    entries = [e for e in results.get(key) or [] if e.get("model_name") == model]
    if not entries:
        raise SystemExit(f"No results for model '{model}' under '{key}' in {_display(benchmark)}")
    entry = entries[0]

    result = _analyze_entry(entry, _rows([dataset]), _display(dataset))
    return {
        "provenance": {
            "git_commit": _git_commit(),
            "run_mode": "real",
            "model_id": model,
            "model_revision": entry.get("model_version", "unknown"),
            "dataset": _display(dataset),
            "dataset_sha256": _sha256(dataset),
            "predictions": _display(benchmark),
            "predictions_sha256": _sha256(benchmark),
            "created_at": datetime.now(UTC).isoformat(),
        },
        "benchmark": key,
        "rule": rule(),
        **result,
    }


def build_single_report(benchmark: Path, sentfin_dir: Path, model: str) -> dict[str, Any]:
    """The ADR-045 test on every SEntFiN "single" headline, as the ADR records it."""
    results = json.loads(benchmark.read_text(encoding="utf-8"))
    entry = results.get(SINGLE_ALL_KEY)
    if not entry:
        raise SystemExit(f"No predictions under '{SINGLE_ALL_KEY}' in {_display(benchmark)}")
    if entry.get("model_name") != model:
        raise SystemExit(
            f"ADR-045 tests '{model}', but the predictions under '{SINGLE_ALL_KEY}' are "
            f"from '{entry.get('model_name')}'."
        )
    files = {split: sentfin_dir / f"{split}.jsonl" for split in SINGLE_SPLITS}
    result = _analyze_entry(entry, _rows(list(files.values())), _display(sentfin_dir))
    return {
        "provenance": {
            "git_commit": _git_commit(),
            "run_mode": "real",
            "model_id": model,
            "model_revision": entry.get("model_version", "unknown"),
            "dataset": f"{_display(sentfin_dir)} (single: train, val, test)",
            "dataset_sha256": {split: _sha256(path) for split, path in files.items()},
            "predictions": _display(benchmark),
            "predictions_sha256": _sha256(benchmark),
            "created_at": datetime.now(UTC).isoformat(),
        },
        "benchmark": SINGLE_ALL_KEY,
        "rule": rule(),
        "rule_frozen_at": RULE_FROZEN_AT,
        **result,
    }


def _group_ids(path: Path) -> dict[str, list[int]]:
    """The ids of a set's headlines by comparison group. Only "id" and "text" are read."""
    groups: dict[str, list[int]] = {name: [] for name in GROUPS}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        groups[classify(row["text"]) or NOT_A_COMPARISON].append(row["id"])
    return groups


def build_counts(sentfin_dir: Path) -> dict[str, Any]:
    """Each SEntFiN set's comparison groups, and the totals over all "single" headlines."""
    files = {name: sentfin_dir / f"{name}.jsonl" for name in SENTFIN_SETS}
    ids = {name: _group_ids(path) for name, path in files.items()}
    totals = {group: sum(len(ids[split][group]) for split in SINGLE_SPLITS) for group in GROUPS}
    return {
        "provenance": {
            "git_commit": _git_commit(),
            "run_mode": "real",
            "reads": "headline text only: no labels, no predictions, no model",
            "model_id": None,
            "model_revision": None,
            "dataset": _display(sentfin_dir),
            "dataset_sha256": {name: _sha256(path) for name, path in files.items()},
            "created_at": datetime.now(UTC).isoformat(),
        },
        "rule": rule(),
        "single_total": {
            "sample_size": sum(totals.values()),
            "counts": totals,
            "min_number_only": MIN_NUMBER_ONLY,
            "minimum_met": totals[NUMBER_ONLY] >= MIN_NUMBER_ONLY,
        },
        "sets": {
            name: {
                "sample_size": sum(len(members) for members in groups.values()),
                "groups": {g: {"count": len(m), "item_ids": m} for g, m in groups.items()},
            }
            for name, groups in ids.items()
        },
    }


def _write_counts(sentfin_dir: Path, output: Path) -> None:
    report = build_counts(sentfin_dir)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    # One line per id list: most headlines are not comparisons, and an id per line hides the rest
    text = re.sub(
        r"\[[\d,\s]+\]", lambda m: f"[{', '.join(re.findall(r'[0-9]+', m.group()))}]", text
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n", encoding="utf-8")

    print(f"Wrote {_display(output)}")
    for name, entry in report["sets"].items():
        print(f"  {name}: { ({g: v['count'] for g, v in entry['groups'].items()}) }")
    print(f"  all single headlines: {report['single_total']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--benchmark-key", default="financial_phrasebank")
    parser.add_argument("--model", default="fine_tuned")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--counts-only",
        action="store_true",
        help="Count the groups in the SEntFiN sets from headline text, without any model.",
    )
    parser.add_argument("--sentfin-dir", type=Path, default=DEFAULT_SENTFIN_DIR)
    parser.add_argument(
        "--sentfin-single",
        action="store_true",
        help="Run the ADR-045 test on every SEntFiN single headline (train, val and test).",
    )
    args = parser.parse_args(argv)

    if args.counts_only:
        _write_counts(args.sentfin_dir, args.output or DEFAULT_COUNTS_OUTPUT)
        return 0

    if args.sentfin_single:
        output = args.output or DEFAULT_SINGLE_OUTPUT
        report = build_single_report(args.benchmark, args.sentfin_dir, args.model)
    else:
        output = args.output or DEFAULT_OUTPUT
        report = build_report(args.benchmark, args.dataset, args.benchmark_key, args.model)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")

    groups = report["groups"]
    print(f"Wrote {_display(output)}")
    for name, group in groups.items():
        print(f"  {name}: {group['count']} sentences, {group['errors']} errors")
    print(f"  test: {report['test']['reason'] or report['test']['ci_95']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
