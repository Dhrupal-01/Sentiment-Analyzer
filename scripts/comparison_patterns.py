#!/usr/bin/env python3
"""Sort a model's test predictions by the comparison rule and count each group's errors.

Reads the predictions that scripts/evaluate.py wrote to reports/eval/benchmark_results.json
and the sentences of the split they were made on, applies the frozen rule in
news_sentiment.evaluation.comparison_patterns, and writes the counts, the errors and the
ADR-045 test to reports/error_analysis/comparison_patterns.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.comparison_patterns import analyze, rule

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARK = ROOT_DIR / "reports" / "eval" / "benchmark_results.json"
DEFAULT_DATASET = ROOT_DIR / "data" / "benchmarks" / "financial_phrasebank" / "test.jsonl"
DEFAULT_OUTPUT = ROOT_DIR / "reports" / "error_analysis" / "comparison_patterns.json"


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


def build_report(benchmark: Path, dataset: Path, key: str, model: str) -> dict[str, Any]:
    results = json.loads(benchmark.read_text(encoding="utf-8"))
    entries = [e for e in results.get(key) or [] if e.get("model_name") == model]
    if not entries:
        raise SystemExit(f"No results for model '{model}' under '{key}' in {_display(benchmark)}")
    entry = entries[0]

    rows = {
        r["id"]: r
        for r in (json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines())
    }
    ids = entry["item_ids"]
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"Item ids not in {_display(dataset)}: {missing[:5]}")
    differing = [i for i, g in zip(ids, entry["true_labels"], strict=True) if rows[i]["label"] != g]
    if differing:
        raise SystemExit(f"Gold labels differ from {_display(dataset)} for ids {differing[:5]}")

    result = analyze(
        ids, [rows[i]["text"] for i in ids], entry["true_labels"], entry["predicted_labels"]
    )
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--benchmark-key", default="financial_phrasebank")
    parser.add_argument("--model", default="fine_tuned")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    report = build_report(args.benchmark, args.dataset, args.benchmark_key, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")

    groups = report["groups"]
    print(f"Wrote {_display(args.output)}")
    for name, group in groups.items():
        print(f"  {name}: {group['count']} sentences, {group['errors']} errors")
    print(f"  test: {report['test']['reason'] or report['test']['ci_95']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
