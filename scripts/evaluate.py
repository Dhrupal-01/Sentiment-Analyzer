#!/usr/bin/env python3
"""Score the sentiment models on the benchmark sets and write the results to reports/eval/."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.benchmarks import (
    NOT_REQUESTED_REASON,
    ensure_financial_phrasebank,
    redact_local_paths,
    reject_synthetic_dataset,
)
from news_sentiment.evaluation.runner import (
    SENTFIN_FILES,
    BenchmarkRunner,
)
from news_sentiment.evaluation.sentfin import sentfin_dir
from news_sentiment.models.base import SentimentModel
from news_sentiment.models.registry import get_model, list_models
from news_sentiment.storage.database import init_db


def main() -> int:
    """CLI execution entrypoint for model evaluation pipeline."""
    parser = argparse.ArgumentParser(description="Evaluate sentiment models on benchmark datasets.")
    parser.add_argument(
        "--models",
        default="vader,roberta,finbert,fine_tuned",
        help="Comma-separated model names (default: vader,roberta,finbert,fine_tuned).",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/eval",
        help="Directory to save output evaluation reports.",
    )
    parser.add_argument(
        "--in-domain-path",
        default=None,
        help="Optional human-annotated in-domain JSONL. Not evaluated unless given.",
    )
    parser.add_argument(
        "--sentfin-dir",
        default=None,
        help="Directory of the SEntFiN sets (default: data/benchmarks/sentfin).",
    )
    parser.add_argument(
        "--no-sentfin",
        action="store_true",
        help="Score the models on the Financial PhraseBank only, not on the SEntFiN sets.",
    )
    args = parser.parse_args()

    in_domain_path = Path(args.in_domain_path) if args.in_domain_path else None
    if in_domain_path is not None:
        try:
            reject_synthetic_dataset(in_domain_path)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    init_db()
    output_dir = Path(args.output_dir)

    # 1. Ensure Financial PhraseBank is initialized
    print("Preparing Financial PhraseBank benchmark dataset...")
    ensure_financial_phrasebank()

    # 2. Check for training summary
    summary_path = Path("reports/training/run_summary.json")
    training_summary: dict[str, Any] | None = None
    if summary_path.exists():
        try:
            with summary_path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
            is_real = (
                loaded.get("provenance", {}).get("run_mode") == "real"
                or loaded.get("run_mode") == "real"
                or loaded.get("mode") == "real"
            )
            if is_real:
                training_summary = loaded
                print(f"Loaded verified training run summary from: {summary_path}")
            else:
                print(f"Ignoring unverified/simulated training summary from: {summary_path}")
        except Exception as exc:
            print(f"Warning: Failed to load training run summary: {exc}")

    # 3. Resolve requested models
    model_names = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    available_models: list[SentimentModel] = []
    not_run: dict[str, str] = {
        name: NOT_REQUESTED_REASON for name in list_models() if name not in model_names
    }
    if in_domain_path is None:
        not_run["in_domain_benchmark"] = f"{NOT_REQUESTED_REASON} (no --in-domain-path given)"

    # The SEntFiN sets are scored by default, so a rerun never drops their results silently.
    sentfin_path: Path | None = None
    if args.no_sentfin:
        not_run["sentfin"] = f"{NOT_REQUESTED_REASON} (--no-sentfin given)"
    else:
        sentfin_path = Path(args.sentfin_dir) if args.sentfin_dir else sentfin_dir()
        needed = ["train.jsonl", "val.jsonl", *SENTFIN_FILES.values()]
        missing = [name for name in needed if not (sentfin_path / name).is_file()]
        if missing:
            not_run["sentfin"] = redact_local_paths(
                f"SEntFiN set files not found in {sentfin_path}: {', '.join(missing)}"
            )
            sentfin_path = None

    for name in model_names:
        try:
            m = get_model(name)
            # Test that model can actually predict
            m.predict_one("Test check")
            available_models.append(m)
            print(f"Loaded model: '{m.name}' (v{m.version})")
        except (RuntimeError, ImportError, OSError) as exc:
            not_run[name] = redact_local_paths(f"Could not load: {exc}")
            print(
                f"Skipping model '{name}': {exc} (optional [ml] extra not installed or no weights)"
            )
        except KeyError:
            print(f"Skipping unknown model '{name}'. Available: {list_models()}")

    if not available_models:
        print("Error: No models available for evaluation.", file=sys.stderr)
        return 1

    # 4. Execute benchmark runner
    runner = BenchmarkRunner(output_dir=output_dir)

    datasets = "Financial PhraseBank" + (f" and {in_domain_path}" if in_domain_path else "")
    datasets += " and the SEntFiN sets" if sentfin_path else ""
    print(f"\nRunning model evaluations on {datasets}...")
    results = runner.run_all_evaluations(
        models=available_models,
        reference_file=in_domain_path,
        sentfin_dir=sentfin_path,
    )

    # 5. Save reports
    json_path, md_path = runner.save_reports(
        results, training_summary=training_summary, not_run=not_run
    )
    print(f"Saved machine-readable results to: {json_path}")
    print(f"Saved evaluation markdown report to: {md_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
