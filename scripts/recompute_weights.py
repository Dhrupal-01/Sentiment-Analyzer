#!/usr/bin/env python3
"""The word weights of the faithfulness run's SEntFiN sample, recomputed for the site (ADR-069).

The faithfulness run (scripts/faithfulness.py) saved each headline's scores and bounds, but
not the explainers' word weights. This script recomputes them for the models it is given
(by default the two fine-tuned models) on the headlines that run sampled from SEntFiN single
test, with the code and settings of that run, and writes them to reports/demo/.

It refuses weights, data or code that differ from the run's, and checks the result twice:
  - every explanation: the AOPC of its deletion order, normalized by the bounds the run
    saved, against the run's normalized comprehensiveness (the replay);
  - the first --check-headlines headlines per model: the run's whole evaluation again,
    bounds included, against the run's normalized comprehensiveness (the check).
A difference above --tolerance fails the check, and the file says so.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.faithfulness import (
    SENTFIN_KEY,
    SENTFIN_TEST,
    CachedModel,
    EvalConfig,
    _weights,
    evaluate_headline,
)
from news_sentiment.explain.naopc import (
    AopcBounds,
    DeletionGame,
    aopc,
    comprehensiveness_order,
    deletion_curve,
    normalized_aopc,
)
from news_sentiment.explain.target import target_scorer
from news_sentiment.explain.tokenizer import normalize_whitespace
from news_sentiment.models.base import SentimentModel
from news_sentiment.models.registry import get_model

DEFAULT_MODELS = "fine_tuned,fine_tuned_sentfin"
HEADLINES_DIR = Path("reports/explainability/headlines")
OUTPUT = Path("reports/demo/explanations.json")
# The run's own value: scripts/faithfulness.py --batch-size, which the notebook left at 64.
BATCH_SIZE = 64
CHECK_HEADLINES = 5
CHECK_TOLERANCE = 1e-4
# The code the explanations come from: it must be the run's.
CODE_PATH = "src/news_sentiment"
LIBRARIES = ("torch", "transformers", "captum", "shap", "numpy")


class SetupMismatch(Exception):
    """The weights, data or code differ from those of the run."""


def get_git_commit() -> str:
    """The current commit, or "unknown" outside a git checkout."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return res.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def same_code(commit: str) -> bool:
    """Whether CODE_PATH in the working tree is as it was at commit."""
    res = subprocess.run(
        ["git", "diff", "--quiet", commit, "--", CODE_PATH], capture_output=True, check=False
    )
    if res.returncode not in (0, 1):
        raise SetupMismatch(f"git could not compare {CODE_PATH} with commit {commit}")
    return res.returncode == 0


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def library_versions() -> dict[str, str]:
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def device_name() -> str:
    """Where the Hugging Face models run, as scripts/faithfulness.py names it."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return "cpu"


def run_config(fingerprint: dict[str, Any]) -> EvalConfig:
    """The EvalConfig the run used, from its checkpoint's fingerprint."""
    saved = fingerprint["config"]
    return EvalConfig(
        methods=tuple(saved["methods"]),
        beam_size=saved["beam_size"],
        exact_max_words=saved["exact_max_words"],
        target=saved["target"],
        exact_bounds_words=saved["exact_bounds_words"],
    )


def check_setup(
    checkpoint: dict[str, Any], model: SentimentModel, sentfin_path: Path, path: Path
) -> None:
    """Raise SetupMismatch unless the weights, data and code are the run's."""
    fp = checkpoint["fingerprint"]
    if not checkpoint.get("complete"):
        raise SetupMismatch(f"{path} is not a finished run")
    if fp["set"] != SENTFIN_KEY:
        raise SetupMismatch(f"{path} holds {fp['set']}, not {SENTFIN_KEY}")
    if model.version != fp["model_version"]:
        raise SetupMismatch(
            f"{model.name} is {model.version}, but the run explained {fp['model_version']}"
        )
    if file_sha256(sentfin_path) != fp["dataset_sha256"]:
        raise SetupMismatch(f"{sentfin_path} is not the file the run read")
    if not same_code(fp["git_commit"]):
        raise SetupMismatch(f"{CODE_PATH} has changed since the run's commit {fp['git_commit']}")


def _normalized(value: float, bounds: AopcBounds) -> float | None:
    """normalized_aopc, but a value outside the saved bounds gives a score outside 0 to 1
    instead of an error: it means the weights are not the run's, which the gap then shows."""
    if bounds.equal:
        return None
    if bounds.lower <= value <= bounds.upper:
        return normalized_aopc(value, bounds)
    return (value - bounds.lower) / (bounds.upper - bounds.lower)


def recompute(record: dict[str, Any], model: SentimentModel, config: EvalConfig) -> dict[str, Any]:
    """One headline's word weights per method, as the run computed them, and the replay.

    The calls follow the run's evaluate_headline: one cached model for the headline, the
    full text scored first, then each method's weights. The replay deletes the words in each
    method's order and normalizes that AOPC by the bounds the run saved.
    """
    clean = normalize_whitespace(record["text"])
    cached = CachedModel(model)
    scorer = target_scorer(clean, cached, config.target)
    game = DeletionGame(clean, scorer)
    words = [span.token for span in game.spans]
    saved = record["bounds"]
    bounds = AopcBounds(lower=saved["lower"], upper=saved["upper"])
    weights: dict[str, list[float]] = {}
    replay_gap: dict[str, float | None] = {}
    for method in config.methods:
        w, _ = _weights(method, clean, cached, config.target)
        if len(w) != len(words):
            raise ValueError(f"{method} gave {len(w)} weights for {len(words)} words: {clean!r}")
        weights[method] = w
        replayed = _normalized(
            aopc(game.full_value, deletion_curve(comprehensiveness_order(w), game)), bounds
        )
        run_score = record["methods"][method]["comprehensiveness"]
        replay_gap[method] = (
            None if replayed is None or run_score is None else abs(replayed - run_score)
        )
    return {
        "id": record["id"],
        "text": record["text"],
        "label": scorer.label,
        "label_matches_run": scorer.label == record["label"],
        "words": words,
        "weights": weights,
        "replay_gap": replay_gap,
    }


def check(record: dict[str, Any], model: SentimentModel, config: EvalConfig) -> dict[str, Any]:
    """The run's evaluation of one headline again: each method's normalized
    comprehensiveness against the run's."""
    again = evaluate_headline(record["text"], f"{SENTFIN_KEY}:{record['id']}", model, config)
    gaps: dict[str, float | None] = {}
    for method in config.methods:
        new = again["methods"][method]["comprehensiveness"]
        old = record["methods"][method]["comprehensiveness"]
        gaps[method] = None if new is None or old is None else abs(new - old)
    return {
        "id": record["id"],
        "label_matches_run": again["label"] == record["label"],
        "comprehensiveness_gap": gaps,
    }


def _over(gaps: dict[str, float | None], tolerance: float) -> bool:
    return any(g is not None and g > tolerance for g in gaps.values())


def _largest(values: list[float | None]) -> float:
    return max((v for v in values if v is not None), default=0.0)


def model_result(
    name: str,
    checkpoint: dict[str, Any],
    path: Path,
    model: SentimentModel,
    check_headlines: int,
    tolerance: float,
) -> dict[str, Any]:
    """Everything the output holds for one model, with whether it passed."""
    config = run_config(checkpoint["fingerprint"])
    records = checkpoint["records"]
    rows = []
    for i, record in enumerate(records, start=1):
        rows.append(recompute(record, model, config))
        if i % 20 == 0 or i == len(records):
            print(f"  {name}: {i}/{len(records)} recomputed")
    checked = [check(r, model, config) for r in records[:check_headlines]]
    check_gap = _largest([g for c in checked for g in c["comprehensiveness_gap"].values()])
    replay_gap = _largest([g for r in rows for g in r["replay_gap"].values()])
    labels_match = all(r["label_matches_run"] for r in rows) and all(
        c["label_matches_run"] for c in checked
    )
    return {
        "model_version": model.version,
        "set": SENTFIN_KEY,
        "source": str(path),
        "source_sha256": file_sha256(path),
        "run_git_commit": checkpoint["fingerprint"]["git_commit"],
        "run_devices": checkpoint["provenance"]["devices"],
        "methods": list(config.methods),
        "target": config.target,
        "check": {
            "headlines": [c["id"] for c in checked],
            "largest_gap": check_gap,
            "per_headline": checked,
            "passed": len(checked) == min(check_headlines, len(records))
            and check_gap <= tolerance
            and all(c["label_matches_run"] for c in checked),
        },
        "replay": {
            "headlines": len(rows),
            "largest_gap": replay_gap,
            "over_tolerance": sum(1 for r in rows if _over(r["replay_gap"], tolerance)),
        },
        "labels_match_run": labels_match,
        "records": rows,
    }


def write_json_atomic(path: Path, data: Any) -> None:
    text = json.dumps(data, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=DEFAULT_MODELS, help="Comma-separated model names.")
    parser.add_argument("--headlines-dir", default=str(HEADLINES_DIR))
    parser.add_argument("--sentfin-path", default=str(SENTFIN_TEST))
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--check-headlines", type=int, default=CHECK_HEADLINES)
    parser.add_argument("--tolerance", type=float, default=CHECK_TOLERANCE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    results: dict[str, Any] = {}
    for name in names:
        path = Path(args.headlines_dir) / f"{name}__{SENTFIN_KEY}.json"
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        model = get_model(name)
        if hasattr(model, "batch_size"):
            model.batch_size = args.batch_size
        try:
            check_setup(checkpoint, model, Path(args.sentfin_path), path)
        except SetupMismatch as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        results[name] = model_result(
            name, checkpoint, path, model, args.check_headlines, args.tolerance
        )
    passed = all(r["check"]["passed"] and r["labels_match_run"] for r in results.values())
    output = {
        "provenance": {
            "git_commit": get_git_commit(),
            "run_mode": "real",
            "model_id": ",".join(results),
            "model_revision": ",".join(r["model_version"] for r in results.values()),
            "created_at": datetime.now(UTC).isoformat(),
            "device": device_name(),
            "libraries": library_versions(),
            "dataset": SENTFIN_KEY,
            "dataset_sha256": file_sha256(Path(args.sentfin_path)),
        },
        "recomputed": (
            "The faithfulness run saved no word weights. These were recomputed after it, on "
            "the device above, with the run's code, weights, data and settings."
        ),
        "settings": {
            "batch_size": args.batch_size,
            "check_headlines": args.check_headlines,
            "tolerance": args.tolerance,
        },
        "passed": passed,
        "models": results,
    }
    write_json_atomic(Path(args.output), output)
    for name, r in results.items():
        print(
            f"{name}: check {'passed' if r['check']['passed'] else 'FAILED'} "
            f"(largest gap {r['check']['largest_gap']:.2e} on {len(r['check']['headlines'])} "
            f"headlines), replay largest gap {r['replay']['largest_gap']:.2e}"
        )
    print(f"Wrote {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
