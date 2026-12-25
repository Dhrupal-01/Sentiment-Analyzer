#!/usr/bin/env python3
"""Faithfulness of explanations by normalized AOPC, per model and set (ADR-052 to ADR-058).

Every headline of every model and set is evaluated by news_sentiment.evaluation.faithfulness
and saved to a checkpoint as soon as it is done, so a lost runtime loses at most the
headline it was on. A rerun resumes from the checkpoints; one made with another setup (code,
model, data, beam) is refused, never mixed in, unless --restart is given. A finished model
and set is copied to reports/explainability/headlines/, and faithfulness_results.json lists
them with the run's provenance and every model that did not run, with its reason.

Three checks run instead of the evaluation and write only to the path they are given:
  --estimate-runtime PATH  times validation headlines and extrapolates: an estimate
  --beam-check PATH        compares beam sizes with the exact search on validation headlines
  --compare-to DIR         reruns the first headlines of a saved run and compares every value
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.benchmarks import NOT_REQUESTED_REASON, redact_local_paths
from news_sentiment.evaluation.faithfulness import (
    APPROXIMATIONS,
    BEAM_SIZE,
    EXACT_MAX_WORDS,
    EXAMPLE_METHOD,
    EXAMPLE_MODEL,
    PHRASEBANK_KEY,
    PHRASEBANK_TEST,
    PHRASEBANK_VAL,
    RUN_SET_KEYS,
    SAMPLE_SEED,
    SENTFIN_KEY,
    SENTFIN_TEST,
    SENTFIN_VAL,
    SHORT_KEY,
    EvalConfig,
    Headline,
    HeadlineSet,
    beam_stability,
    bound_gaps,
    check_methods,
    estimate_seconds,
    evaluate_headline,
    example_record,
    load_sets,
    short_limit,
    worked_example,
)
from news_sentiment.evaluation.faithfulness_stats import summarize
from news_sentiment.explain.naopc import RANDOM_ORDERS, RANDOM_SEED
from news_sentiment.explain.target import TARGET_PREDICTED
from news_sentiment.models.base import SentimentModel
from news_sentiment.models.registry import get_model, list_models

DEFAULT_MODELS = "roberta,finbert,fine_tuned,fine_tuned_sentfin"
DEFAULT_METHODS = "occlusion,integrated_gradients,shap"
# The sample the prompt names for a run too long for a T4; the runtime estimate prices it.
PLANNED_SAMPLE_SIZE = 200
ESTIMATE_HEADLINES = 5
BEAM_CHECK_HEADLINES = 50
BEAM_TOLERANCE = 0.01
LIBRARIES = ("torch", "transformers", "captum", "shap", "numpy")
# Written by the old script, for the deletion-gain run with its "Faithful (%)" column; nothing
# writes it now, so a run removes it from the output folder (ADR-062).
OLD_RUN_FILES = ("explainability_report.md",)


# The owner's rule: every headline, unless the full run would take over 3 hours on a T4;
# then a fixed sample of PLANNED_SAMPLE_SIZE per set (ADR-061).
AUTO_LIMIT_HOURS = 3
AUTO_DEVICE = "T4"
AUTO_RULE = (
    f"every headline if the full run's estimate on a {AUTO_DEVICE} is at most "
    f"{AUTO_LIMIT_HOURS} hours, else a fixed sample of {PLANNED_SAMPLE_SIZE} per set"
)


class CheckpointMismatch(Exception):
    """A checkpoint was made with another setup, so its results cannot be resumed."""


class EstimateMismatch(Exception):
    """The runtime estimate cannot decide this run's sample size."""


def _sample_size(value: str) -> int | str:
    return value if value == "auto" else int(value)


def resolve_sample_size(
    args: argparse.Namespace, config: EvalConfig, models: list[str]
) -> tuple[int, dict[str, Any] | None]:
    """The sample size to run, and with --sample-size auto the rule and estimate behind it.

    Raises:
        EstimateMismatch: if the estimate was not measured on a T4, for this setup, or for
            every model of the run: the rule is never applied to a guess.
    """
    if args.sample_size != "auto":
        return int(args.sample_size), None
    if not args.from_estimate:
        raise EstimateMismatch(
            "--sample-size auto needs --from-estimate PATH, a runtime estimate measured on a "
            f"{AUTO_DEVICE}; or pass --sample-size yourself and record why"
        )
    if not Path(args.from_estimate).exists():
        raise EstimateMismatch(
            f"no runtime estimate at {args.from_estimate}: write one on a {AUTO_DEVICE} with "
            "--estimate-runtime first"
        )
    estimate = _read_json(Path(args.from_estimate))
    if AUTO_DEVICE not in estimate["device"]:
        raise EstimateMismatch(
            f"the estimate was measured on {estimate['device']}, not a {AUTO_DEVICE}; the "
            f"rule is stated for a {AUTO_DEVICE}, so pass --sample-size yourself and record why"
        )
    differ = [k for k, v in config.as_dict().items() if estimate["config"].get(k) != v]
    if differ:
        raise EstimateMismatch(f"the estimate was made with another {', '.join(differ)}")
    missing = [m for m in models if m not in estimate["models"]]
    if missing:
        raise EstimateMismatch(
            f"the estimate has no time for {', '.join(repr(m) for m in missing)}"
        )

    def hours(kind: str) -> float:
        seconds = sum(estimate["models"][m]["estimated_seconds"][kind]["total"] for m in models)
        return float(seconds) / 3600

    full = hours("full")
    size = 0 if full <= AUTO_LIMIT_HOURS else PLANNED_SAMPLE_SIZE
    return size, {
        "rule": AUTO_RULE,
        "limit_hours": AUTO_LIMIT_HOURS,
        "estimated_hours_full": full,
        "estimated_hours_sample": hours("sample"),
        "device": estimate["device"],
        "estimate_git_commit": estimate["provenance"]["git_commit"],
        "chosen": "every headline" if size == 0 else f"a sample of {size} per set",
    }


def get_git_commit() -> str:
    """The current commit, or "unknown" outside a git checkout."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return res.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def get_file_sha256(path: Path) -> str:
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
    """Where the Hugging Face models run: the first GPU if there is one (as in transformer.py)."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return "cpu"


def ensure_models_available(
    requested: list[str],
) -> tuple[dict[str, SentimentModel], dict[str, str]]:
    """Load the requested models, without surrogate fallbacks.

    A requested model that cannot be loaded is skipped with its error; every registered
    model that was not requested is recorded as not requested. Both go under 'not_run'.
    """
    models: dict[str, SentimentModel] = {}
    skipped: dict[str, str] = {
        name: NOT_REQUESTED_REASON for name in list_models() if name not in requested
    }

    for name in requested:
        try:
            m = get_model(name)
            m.predict_one("test")
            models[name] = m
            print(f"Loaded real model: '{m.name}' (v{m.version})")
        except Exception as exc:
            skipped[name] = redact_local_paths(f"Could not load: {exc}")
            print(f"Skipping model '{name}': {exc} (not run)")

    return models, skipped


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON so that a crash mid-write leaves the old file whole: a temporary file is
    written in full, then renamed over it."""
    text = json.dumps(data, indent=2)  # fails here, before anything is touched
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_name(model_name: str, set_key: str) -> str:
    return f"{model_name}__{set_key}.json"


def _flatten(value: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _flatten(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(value, list):
        yield prefix, value
    else:
        yield prefix, value


def fingerprint(
    model: SentimentModel, hset: HeadlineSet, config: dict[str, Any], dataset_sha256: str
) -> dict[str, Any]:
    """Everything a checkpoint's results depend on. A checkpoint is resumed only if every
    field is equal, so results made by other code, weights, data or settings never mix."""
    return {
        "git_commit": get_git_commit(),
        "model": model.name,
        "model_version": model.version,
        "set": hset.key,
        "dataset_sha256": dataset_sha256,
        "headline_ids": [h.id for h in hset.headlines],
        "config": config,
        "libraries": library_versions(),
    }


def load_checkpoint(path: Path, fp: dict[str, Any], restart: bool) -> dict[str, Any] | None:
    """The checkpoint to resume, None to start afresh.

    Raises:
        CheckpointMismatch: if the checkpoint was made with another setup and restart is off.
    """
    if not path.exists() or restart:
        return None
    saved: dict[str, Any] = _read_json(path)
    if saved.get("fingerprint") != fp:
        old = dict(_flatten(saved.get("fingerprint", {})))
        new = dict(_flatten(fp))
        differ = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        raise CheckpointMismatch(
            f"{path} was made with another setup (it differs in {', '.join(differ)}). "
            "Delete it or pass --restart to evaluate that model and set again."
        )
    return saved


def _provenance(
    model: SentimentModel, hset: HeadlineSet, dataset_sha256: str, devices: list[str]
) -> dict[str, Any]:
    return {
        "git_commit": get_git_commit(),
        "run_mode": "real",
        "model_id": model.name,
        "model_revision": model.version,
        "dataset": hset.key,
        "dataset_sha256": dataset_sha256,
        "created_at": datetime.now(UTC).isoformat(),
        "devices": devices,
        "libraries": library_versions(),
    }


def evaluate_set(
    model: SentimentModel,
    hset: HeadlineSet,
    config: EvalConfig,
    path: Path,
    fp: dict[str, Any],
    dataset_sha256: str,
    saved: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate the headlines of a set that the checkpoint does not hold yet, saving the
    checkpoint after each one. Returns the finished checkpoint."""
    records: list[dict[str, Any]] = list(saved["records"]) if saved else []
    devices: list[str] = list(saved["provenance"]["devices"]) if saved else []
    if device_name() not in devices:
        devices.append(device_name())
    done = {r["id"] for r in records}
    todo = [h for h in hset.headlines if h.id not in done]
    print(f"  {model.name} on {hset.key}: {len(done)} saved, {len(todo)} to go")

    def save(complete: bool) -> dict[str, Any]:
        checkpoint = {
            "provenance": _provenance(model, hset, dataset_sha256, devices),
            "fingerprint": fp,
            "complete": complete,
            "records": records,
        }
        write_json_atomic(path, checkpoint)
        return checkpoint

    for i, h in enumerate(todo, start=1):
        record = evaluate_headline(h.text, h.key, model, config)
        records.append(
            {
                "id": h.id,
                "text": h.text,
                "n_space_words": h.n_space_words,
                "stratum": h.stratum,
                **record,
            }
        )
        save(complete=False)
        if i % 10 == 0 or i == len(todo):
            print(f"    {len(records)}/{len(hset.headlines)}")
    order = {h.id: i for i, h in enumerate(hset.headlines)}
    records.sort(key=lambda r: order[r["id"]])
    return save(complete=True)


def _limit(sets: dict[str, HeadlineSet], limit: int) -> dict[str, HeadlineSet]:
    """The first `limit` headlines of each set the models run on, for quick runs."""
    if limit <= 0:
        return sets
    out = {
        key: HeadlineSet(key, sets[key].headlines[:limit], sets[key].shares) for key in RUN_SET_KEYS
    }
    kept = {h.id for h in out[PHRASEBANK_KEY].headlines}
    short = sets[SHORT_KEY]
    out[SHORT_KEY] = HeadlineSet(
        SHORT_KEY, tuple(h for h in short.headlines if h.id in kept), short.shares
    )
    return out


def _set_info(hset: HeadlineSet) -> dict[str, Any]:
    strata: dict[str, int] = {}
    for h in hset.headlines:
        strata[h.stratum] = strata.get(h.stratum, 0) + 1
    return {
        "n": len(hset.headlines),
        "ids": [h.id for h in hset.headlines],
        "strata": strata,
        "shares": hset.shares,
    }


def _requested(text: str) -> list[str]:
    return [m.strip().lower() for m in text.split(",") if m.strip()]


def _load_models(args: argparse.Namespace) -> tuple[dict[str, SentimentModel], dict[str, str]]:
    """The requested models that load, and why each other one does not run.

    A model in the --not-run file is not loaded at all and keeps the reason given there: the
    notebook rules out weights that are not the ones a model's results came from.
    """
    ruled_out: dict[str, str] = _read_json(Path(args.not_run)) if args.not_run else {}
    requested = _requested(args.models)
    models, not_run = ensure_models_available([m for m in requested if m not in ruled_out])
    for name in requested:
        if name in ruled_out:
            not_run[name] = redact_local_paths(str(ruled_out[name]))
            print(f"Skipping model '{name}': {not_run[name]} (not run)")
    for model in models.values():
        if hasattr(model, "batch_size") and args.batch_size > 0:
            model.batch_size = args.batch_size
    return models, not_run


def run(args: argparse.Namespace) -> int:
    config = EvalConfig(methods=tuple(_requested(args.methods)), beam_size=args.beam_size)
    paths = {
        PHRASEBANK_KEY: Path(args.phrasebank_path),
        SENTFIN_KEY: Path(args.sentfin_path),
    }
    shas = {key: get_file_sha256(p) for key, p in paths.items()}
    models, not_run = _load_models(args)
    try:
        sample_size, sample_rule = resolve_sample_size(args, config, list(models))
    except EstimateMismatch as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Sample size: {sample_size or 'every headline'}"
        + (f" ({sample_rule['chosen']})" if sample_rule else "")
    )
    sets = _limit(
        load_sets(sample_size, paths[PHRASEBANK_KEY], paths[SENTFIN_KEY]),
        args.limit_per_set,
    )
    run_config = {
        **config.as_dict(),
        "sample_size": sample_size,
        "sample_rule": sample_rule,
        "sample_seed": SAMPLE_SEED,
        "random_orders": RANDOM_ORDERS,
        "random_seed": RANDOM_SEED,
        "limit_per_set": args.limit_per_set,
    }
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    finished: dict[str, dict[str, dict[str, Any]]] = {}
    try:
        for name, model in models.items():
            plans = []
            for key in RUN_SET_KEYS:
                fp = fingerprint(model, sets[key], run_config, shas[key])
                path = checkpoint_dir / _file_name(name, key)
                plans.append((key, fp, path, load_checkpoint(path, fp, args.restart)))
            pending = []
            for key, _, _, saved in plans:
                done = {r["id"] for r in saved["records"]} if saved else set()
                pending += [h for h in sets[key].headlines if h.id not in done]
            if pending:
                reason = check_methods(pending[0].text, model, config.methods, config.target)
                if reason is not None:
                    not_run[name] = reason
                    print(f"Skipping model '{name}': {reason} (not run)", file=sys.stderr)
                    continue
            finished[name] = {}
            for key, fp, path, saved in plans:
                if saved and saved["complete"]:
                    print(f"  {name} on {key}: finished before, resumed from {path}")
                    finished[name][key] = saved
                else:
                    finished[name][key] = evaluate_set(
                        model, sets[key], config, path, fp, shas[key], saved
                    )
    except CheckpointMismatch as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not finished:
        print("Error: no requested model could be evaluated; nothing written.", file=sys.stderr)
        return 1

    headlines_dir = output_dir / "headlines"
    written = set()
    models_out: dict[str, Any] = {}
    devices: list[str] = []
    for name, by_set in finished.items():
        models_out[name] = {"version": models[name].version, "sets": {}}
        for key, checkpoint in by_set.items():
            file_name = _file_name(name, key)
            write_json_atomic(headlines_dir / file_name, checkpoint)
            written.add(file_name)
            devices += [d for d in checkpoint["provenance"]["devices"] if d not in devices]
            models_out[name]["sets"][key] = {
                "file": f"headlines/{file_name}",
                "n": len(checkpoint["records"]),
                "seconds": sum(r["seconds"] for r in checkpoint["records"]),
            }
    for old in headlines_dir.glob("*__*.json"):
        if old.name not in written:  # from an earlier run, and not part of this one
            old.unlink()
    for name in OLD_RUN_FILES:
        (output_dir / name).unlink(missing_ok=True)

    summary = {
        "provenance": {
            "git_commit": get_git_commit(),
            "run_mode": "real",
            "model_id": ",".join(finished),
            "model_revision": ",".join(models[n].version for n in finished),
            "dataset": ",".join(RUN_SET_KEYS),
            "dataset_sha256": ",".join(shas[k] for k in RUN_SET_KEYS),
            "dataset_sha256_by_key": shas,
            "created_at": datetime.now(UTC).isoformat(),
            "devices": devices,
            "libraries": library_versions(),
        },
        "config": run_config,
        "sets": {
            **{key: _set_info(sets[key]) for key in RUN_SET_KEYS},
            SHORT_KEY: {
                **_set_info(sets[SHORT_KEY]),
                "part_of": PHRASEBANK_KEY,
                "max_space_words": short_limit(paths[SENTFIN_KEY]),
            },
        },
        "models": models_out,
        "not_run": not_run,
        "approximations": {m: APPROXIMATIONS[m] for m in config.methods if m in APPROXIMATIONS},
    }
    if EXAMPLE_MODEL in finished and EXAMPLE_METHOD in config.methods:
        chosen = example_record(finished[EXAMPLE_MODEL][SENTFIN_KEY]["records"])
        if chosen is not None:
            key = f"{SENTFIN_KEY}:{chosen['id']}"
            summary["worked_example"] = {
                "model": EXAMPLE_MODEL,
                "set": SENTFIN_KEY,
                "id": chosen["id"],
                **worked_example(
                    chosen["text"], key, models[EXAMPLE_MODEL], config, EXAMPLE_METHOD
                ),
            }
    records = {
        name: {k: c["records"] for k, c in by_set.items()} for name, by_set in finished.items()
    }
    summary["results"] = summarize(summary["sets"], records, config.methods)
    write_json_atomic(output_dir / "faithfulness_results.json", summary)
    estimate_copy = output_dir / "runtime_estimate.json"
    if sample_rule is not None:  # the estimate that chose the sample size, as it was
        write_json_atomic(estimate_copy, _read_json(Path(args.from_estimate)))
    elif estimate_copy.exists():  # from an earlier run, and not part of this one
        estimate_copy.unlink()
    print(f"Saved {output_dir / 'faithfulness_results.json'}")
    return 0


def summarize_only(args: argparse.Namespace) -> int:
    """Recompute the results of a saved run from its headline files, with no model.

    The run's provenance is kept; results_git_commit names the code that computed them.
    """
    output_dir = Path(args.output_dir)
    path = output_dir / "faithfulness_results.json"
    summary = _read_json(path)
    records = {
        name: {
            key: _read_json(output_dir / s["file"])["records"] for key, s in info["sets"].items()
        }
        for name, info in summary["models"].items()
    }
    summary["results"] = summarize(summary["sets"], records, summary["config"]["methods"])
    summary["provenance"]["results_git_commit"] = get_git_commit()
    write_json_atomic(path, summary)
    print(f"Recomputed the results in {path}")
    return 0


# Each validation split by the test set it stands in for. The validation headlines are loaded
# under the test sets' keys, so their records name their split by these keys instead.
VAL_SET_KEYS = {PHRASEBANK_KEY: "financial_phrasebank_val", SENTFIN_KEY: "sentfin_single_val"}


def _val_sets(args: argparse.Namespace) -> dict[str, HeadlineSet]:
    return load_sets(0, Path(args.val_phrasebank_path), Path(args.val_sentfin_path))


def _seeded(headlines: tuple[Headline, ...], count: int) -> list[Headline]:
    return random.Random(SAMPLE_SEED).sample(list(headlines), min(count, len(headlines)))


def estimate_runtime(args: argparse.Namespace) -> int:
    """Time a seeded draw of validation headlines per set and scale to the test sets.

    Test headlines are never timed: the run must not be planned on what it measures.
    """
    config = EvalConfig(methods=tuple(_requested(args.methods)), beam_size=args.beam_size)
    val = _val_sets(args)
    count = args.limit_per_set or ESTIMATE_HEADLINES
    timed_sets = {key: _seeded(val[key].headlines, count) for key in RUN_SET_KEYS}
    test_paths = (Path(args.phrasebank_path), Path(args.sentfin_path))
    targets = {
        "full": load_sets(0, *test_paths),
        "sample": load_sets(PLANNED_SAMPLE_SIZE, *test_paths),
    }

    models, not_run = _load_models(args)
    out: dict[str, Any] = {}
    for name, model in models.items():
        timed = []
        estimated: dict[str, dict[str, Any]] = {}
        for key, headlines in timed_sets.items():
            for h in headlines:
                record = evaluate_headline(h.text, h.key, model, config)
                timed.append(
                    {
                        "set": VAL_SET_KEYS[key],
                        "id": h.id,
                        "n_words": h.n_words,
                        "seconds": record["seconds"],
                        "texts_scored": record["texts_scored"],
                    }
                )
        for target, sets in targets.items():
            by_set: dict[str, float] = {}
            for key in RUN_SET_KEYS:
                pairs = [
                    (t["n_words"], t["seconds"]) for t in timed if t["set"] == VAL_SET_KEYS[key]
                ]
                by_set[key] = estimate_seconds(pairs, [h.n_words for h in sets[key].headlines])
            estimated[target] = {"total": sum(by_set.values()), "by_set": by_set}
        out[name] = {"timed": timed, "estimated_seconds": estimated}
        print(f"{name}: about {estimated['full']['total'] / 3600:.1f} h for the full sets")

    write_json_atomic(
        Path(args.estimate_runtime),
        {
            "provenance": _val_provenance(args, {m: models[m] for m in out}),
            "is_estimate": True,
            "method": (
                "seconds per squared word of the timed validation headlines, times the sum "
                "of squared word counts of each test set (estimate_seconds)"
            ),
            "device": device_name(),
            "config": {**config.as_dict(), "planned_sample_size": PLANNED_SAMPLE_SIZE},
            "timed_per_set": count,
            "models": out,
            "not_run": {k: v for k, v in not_run.items() if v != NOT_REQUESTED_REASON},
            "git_commit": get_git_commit(),
        },
    )
    return 0


def _val_provenance(args: argparse.Namespace, models: dict[str, SentimentModel]) -> dict[str, Any]:
    """Provenance of an output measured on the validation splits, as reports/ requires."""
    val_paths = {
        VAL_SET_KEYS[PHRASEBANK_KEY]: Path(args.val_phrasebank_path),
        VAL_SET_KEYS[SENTFIN_KEY]: Path(args.val_sentfin_path),
    }
    val_shas = {key: get_file_sha256(p) for key, p in val_paths.items()}
    return {
        "git_commit": get_git_commit(),
        "run_mode": "real",
        "model_id": ",".join(models),
        "model_revision": ",".join(m.version for m in models.values()),
        "dataset": ",".join(val_paths),
        "dataset_sha256": ",".join(val_shas.values()),
        "dataset_sha256_by_key": val_shas,
        "created_at": datetime.now(UTC).isoformat(),
        "libraries": library_versions(),
    }


def beam_check(args: argparse.Namespace) -> int:
    """Compare beam sizes with the exact search on validation headlines short enough for it,
    and with the widest beam on a few longer ones."""
    sizes = sorted(int(s) for s in args.beam_sizes.split(","))
    val = _val_sets(args)
    count = args.limit_per_set or BEAM_CHECK_HEADLINES
    short = [
        h
        for key in RUN_SET_KEYS
        for h in _seeded(
            tuple(h for h in val[key].headlines if h.n_words <= EXACT_MAX_WORDS), count
        )
    ]
    long = [
        h
        for key in RUN_SET_KEYS
        for h in _seeded(
            tuple(h for h in val[key].headlines if h.n_words > EXACT_MAX_WORDS), args.long_per_set
        )
    ]
    models, not_run = _load_models(args)
    out: dict[str, Any] = {}

    def summary(records: list[dict[str, Any]], checked: list[int]) -> dict[str, Any]:
        by_size = {}
        for size in checked:
            gaps = [r["beam"][str(size)]["gap"] for r in records]
            by_size[str(size)] = {
                "max_gap": max(gaps, default=0.0),
                "over_tolerance": sum(g > BEAM_TOLERANCE for g in gaps),
            }
        return by_size

    for name, model in models.items():
        records = [
            {
                "set": VAL_SET_KEYS[h.set_key],
                "id": h.id,
                **bound_gaps(h.text, model, sizes, TARGET_PREDICTED),
            }
            for h in short
        ]
        long_records = [
            {"set": VAL_SET_KEYS[h.set_key], "id": h.id, **beam_stability(h.text, model, sizes)}
            for h in long
        ]
        out[name] = {
            "headlines": len(records),
            "by_beam_size": summary(records, sizes),
            "long_headlines": len(long_records),
            "long_by_beam_size": summary(long_records, sizes[:-1]),
            "records": records,
            "long_records": long_records,
        }
        print(f"{name}: exact {out[name]['by_beam_size']}, widest {out[name]['long_by_beam_size']}")
    write_json_atomic(
        Path(args.beam_check),
        {
            "provenance": _val_provenance(args, models),
            "tolerance": BEAM_TOLERANCE,
            "max_words": EXACT_MAX_WORDS,
            "per_set": count,
            "long_per_set": args.long_per_set,
            "beam_sizes": sizes,
            "models": out,
            "not_run": {k: v for k, v in not_run.items() if v != NOT_REQUESTED_REASON},
            "git_commit": get_git_commit(),
        },
    )
    return 0


def _differences(
    saved: dict[str, Any], fresh: dict[str, Any], tolerance: float
) -> Iterator[tuple[str, Any, Any]]:
    old = dict(_flatten(saved))
    for field, value in _flatten(fresh):
        if field == "seconds":
            continue
        before = old.get(field)
        both_numbers = all(
            isinstance(v, int | float) and not isinstance(v, bool) for v in (before, value)
        )
        if both_numbers:
            if abs(before - value) > tolerance:
                yield field, before, value
        elif before != value:
            yield field, before, value


def compare(args: argparse.Namespace) -> int:
    """Rerun the first headlines of each model and set of a saved run, with its settings."""
    root = Path(args.compare_to)
    summary = _read_json(root / "faithfulness_results.json")
    saved_config = summary["config"]
    config = EvalConfig(
        methods=tuple(saved_config["methods"]),
        beam_size=saved_config["beam_size"],
        exact_max_words=saved_config["exact_max_words"],
        exact_bounds_words=saved_config["exact_bounds_words"],
        target=saved_config["target"],
    )
    count = args.limit_per_set or ESTIMATE_HEADLINES
    models, not_run = _load_models(args)
    mismatches = []
    checked = 0
    for name, model in models.items():
        if name not in summary["models"]:
            not_run[name] = "not in the saved run"
            continue
        for key, info in summary["models"][name]["sets"].items():
            for rec in _read_json(root / info["file"])["records"][:count]:
                fresh = evaluate_headline(rec["text"], f"{key}:{rec['id']}", model, config)
                checked += 1
                for field, before, after in _differences(rec, fresh, args.tolerance):
                    mismatches.append(
                        {
                            "model": name,
                            "set": key,
                            "id": rec["id"],
                            "field": field,
                            "saved": before,
                            "fresh": after,
                        }
                    )
    report = {
        "compared_to": str(root),
        "saved_git_commit": summary["provenance"]["git_commit"],
        "git_commit": get_git_commit(),
        "device": device_name(),
        "tolerance": args.tolerance,
        "headlines_checked": checked,
        "mismatches": mismatches,
        "not_run": {k: v for k, v in not_run.items() if v != NOT_REQUESTED_REASON},
    }
    if args.compare_output:
        write_json_atomic(Path(args.compare_output), report)
    if checked == 0:
        print("Error: no headline was compared: no model of the saved run loaded.", file=sys.stderr)
        return 1
    print(
        f"Checked {checked} headlines: {len(mismatches)} values differ by more than "
        f"{args.tolerance}"
    )
    return 0 if not mismatches else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Faithfulness by normalized AOPC.")
    parser.add_argument("--models", default=DEFAULT_MODELS, help="Comma-separated model names.")
    parser.add_argument(
        "--not-run",
        metavar="PATH",
        help="A JSON file of models not to load, each with the reason it does not run.",
    )
    parser.add_argument("--methods", default=DEFAULT_METHODS, help="Comma-separated methods.")
    parser.add_argument(
        "--sample-size",
        type=_sample_size,
        default="auto",
        help="auto (the default): the rule of ADR-061; or headlines per set, 0 for every one.",
    )
    parser.add_argument(
        "--from-estimate",
        metavar="PATH",
        help="With --sample-size auto: a runtime estimate measured on a T4.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=BEAM_SIZE,
        help="Beam width for the bounds above the exact limit (ADR-063).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Texts per transformer batch (0: one call)."
    )
    parser.add_argument("--phrasebank-path", default=str(PHRASEBANK_TEST))
    parser.add_argument("--sentfin-path", default=str(SENTFIN_TEST))
    parser.add_argument("--val-phrasebank-path", default=str(PHRASEBANK_VAL))
    parser.add_argument("--val-sentfin-path", default=str(SENTFIN_VAL))
    parser.add_argument("--output-dir", default="reports/explainability")
    parser.add_argument(
        "--checkpoint-dir",
        default=".checkpoints/faithfulness",
        help="One file per model and set, saved after each headline (never in reports/).",
    )
    parser.add_argument(
        "--restart", action="store_true", help="Discard checkpoints made with another setup."
    )
    parser.add_argument(
        "--limit-per-set", type=int, default=0, help="Only the first N headlines per set."
    )
    parser.add_argument("--estimate-runtime", metavar="PATH", help="Write a runtime estimate.")
    parser.add_argument("--beam-check", metavar="PATH", help="Write the beam-size check.")
    parser.add_argument("--beam-sizes", default="1,2,5,10")
    parser.add_argument(
        "--long-per-set", type=int, default=5, help="Long headlines per set in the beam check."
    )
    parser.add_argument("--compare-to", metavar="DIR", help="A saved run to compare with.")
    parser.add_argument("--compare-output", metavar="PATH", help="Where to write the comparison.")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Recompute the results from the headline files in --output-dir; runs no model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    if args.estimate_runtime:
        code = estimate_runtime(args)
    elif args.beam_check:
        code = beam_check(args)
    elif args.summarize_only:
        code = summarize_only(args)
    elif args.compare_to:
        code = compare(args)
    else:
        code = run(args)
    print(f"Done in {time.perf_counter() - started:.0f} s")
    return code


if __name__ == "__main__":
    sys.exit(main())
