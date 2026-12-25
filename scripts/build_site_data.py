#!/usr/bin/env python3
"""Build the site's data, frontend/public/data/site-data.json, from reports/ and data/ (ADR-072).

Every number the site shows comes from this file, and every number in it from a file in
reports/ that a script wrote, or from data/. The file lists each of those files with its
SHA-256. Before writing, the data is validated against frontend/src/data/site-data.schema.json,
the JSON Schema of the site's zod schema; the site validates it again when it reads it.

The output depends on the inputs only (no dates, no commit), so a test can build it again
and fail if the committed copy differs.

  python scripts/build_site_data.py          write the file
  python scripts/build_site_data.py --check  exit 1 if the committed file is not what the
                                             inputs give
"""

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.faithfulness import SET_KEYS, SHORT_KEY
from news_sentiment.evaluation.faithfulness_stats import MAIN_METHOD_PAIRS, POOLED
from news_sentiment.evaluation.faithfulness_tables import (
    METHOD_TITLES,
    _label,
    _set_titles,
)
from news_sentiment.evaluation.tables import (
    DECISION_SET_TITLES,
    DECISIONS_KEY,
    DROP_KEY,
    FPB_KEY,
    SEEDED_SENTFIN_MODEL,
    SENTFIN_TEST_KEY,
)
from news_sentiment.models.catalog import (
    MODEL_ORDER,
    SENTFIN_TRAINED,
    display_name,
    training_label,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("frontend/public/data/site-data.json")
SCHEMA = Path("frontend/src/data/site-data.schema.json")
SCHEMA_VERSION = 1

BENCHMARK = Path("reports/eval/benchmark_results.json")
SENTFIN_SEEDS = Path("reports/training_sentfin/run_summary.json")
FAITHFULNESS = Path("reports/explainability/faithfulness_results.json")
HEADLINE_RECORDS = "reports/explainability/headlines/{model}__{set}.json"
EXPLANATIONS = Path("reports/demo/explanations.json")
ONNX_CHECK = Path("reports/demo/onnx_check.json")
BROWSER_CHECK = Path("reports/demo/browser_check.json")
HUB_CHECK = Path("reports/demo/hub_check.json")
SENTFIN_DIR = Path("data/benchmarks/sentfin")
PHRASEBANK_DIR = Path("data/benchmarks/financial_phrasebank")

# The owner's choices for the site (ADR-072, ADR-073).
DEFAULT_MODEL = "fine_tuned_sentfin"
LIVE_MODEL_REPO = "Dhrupal-02/distilroberta-sentfin-onnx"
PHRASEBANK_SET = "financial_phrasebank_test"
# SEntFiN's headlines are The Economic Times' text; SEntFiN's authors published them.
SENTFIN_TEXT_OWNER = "The Economic Times"
SENTFIN_SUBSET = 'The test split of the "single" headlines, which name one company (ADR-046)'
PHRASEBANK_LICENCE_URL = "https://creativecommons.org/licenses/by-nc-sa/3.0/"
# Examples for Try a headline: SEntFiN single test headlines, sampled with a fixed seed.
EXAMPLES = 4
EXAMPLE_SEED = 42
FAITHFULNESS_METRIC = "comprehensiveness"


class SiteDataError(Exception):
    """The inputs cannot give the site's data, or the data does not match its schema."""


class Inputs:
    """The files the data is built from, read relative to a root, each hashed once read."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.read: dict[str, str] = {}

    def _path(self, path: Path | str) -> Path:
        full = self.root / path
        if not full.is_file():
            raise SiteDataError(f"{path} is missing")
        self.read[str(path)] = hashlib.sha256(full.read_bytes()).hexdigest()
        return full

    def json(self, path: Path | str) -> Any:
        return json.loads(self._path(path).read_text(encoding="utf-8"))

    def jsonl(self, path: Path | str) -> list[dict[str, Any]]:
        lines = self._path(path).read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def text(self, path: Path | str) -> str:
        return self._path(path).read_text(encoding="utf-8")

    def sources(self) -> list[dict[str, str]]:
        return [{"path": p, "sha256": s} for p, s in sorted(self.read.items())]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SiteDataError(message)


def _scored(benchmark: dict[str, Any], key: str) -> dict[str, dict[str, Any]]:
    return {
        e["model_name"]: e
        for e in benchmark.get(key) or []
        if e.get("metrics", {}).get("sample_size", 0) > 0
    }


def _macro_f1(entry: dict[str, Any]) -> dict[str, float]:
    m = entry["metrics"]
    low, high = m["bootstrap_ci_macro_f1"]
    return {"macro_f1": m["macro_f1"], "ci_low": low, "ci_high": high}


def _one(values: Iterable[Any], what: str) -> Any:
    """The single value that every entry gives, or an error naming what differs."""
    seen = set(values)
    _require(len(seen) == 1, f"the entries give more than one {what}: {sorted(seen)}")
    return seen.pop()


def site_order(benchmark: dict[str, Any]) -> list[str]:
    """Every model scored on SEntFiN single test, by its macro-F1 there, highest first; then
    each model of the catalog that was not run, which the benchmark must list with a reason,
    so that no model leaves the site unseen."""
    sentfin = _scored(benchmark, SENTFIN_TEST_KEY)
    known = {name: i for i, name in enumerate(MODEL_ORDER)}
    scored = sorted(
        sentfin,
        key=lambda k: (-sentfin[k]["metrics"]["macro_f1"], known.get(k, len(known)), k),
    )
    missing = [k for k in MODEL_ORDER if k not in sentfin]
    listed = benchmark.get("not_run") or {}
    unexplained = [k for k in missing if k not in listed]
    _require(
        not unexplained,
        f"{BENCHMARK} neither scored on {SENTFIN_TEST_KEY} nor lists as not run: {unexplained}",
    )
    return scored + missing


def models(order: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "id": key,
            "name": display_name(key),
            "training": training_label(key),
            "trained_on_sentfin": key in SENTFIN_TRAINED,
        }
        for key in order
    ]


def datasets(inputs: Inputs, sentfin_rows: int, phrasebank_rows: int) -> list[dict[str, Any]]:
    sentfin = inputs.json(SENTFIN_DIR / "metadata.json")
    notice = inputs.text(SENTFIN_DIR / "LICENSE").strip()
    phrasebank = inputs.json(PHRASEBANK_DIR / "metadata.json")
    return [
        {
            "key": SENTFIN_TEST_KEY,
            "title": DECISION_SET_TITLES[SENTFIN_TEST_KEY],
            "name": sentfin["dataset_name"],
            "subset": SENTFIN_SUBSET,
            "citation": sentfin["source_citation"],
            "source_url": sentfin["source_url"],
            "licence": notice.splitlines()[0],
            "licence_url": None,
            "licence_notice": notice,
            "text_owner": SENTFIN_TEXT_OWNER,
            "items": sentfin_rows,
        },
        {
            "key": PHRASEBANK_SET,
            "title": "Financial PhraseBank test",
            "name": phrasebank["dataset_name"],
            "subset": phrasebank["subset"],
            "citation": phrasebank["source_citation"],
            "source_url": phrasebank["source_url"],
            "licence": phrasebank["license"],
            "licence_url": PHRASEBANK_LICENCE_URL,
            "licence_notice": None,
            "text_owner": None,
            "items": phrasebank_rows,
        },
    ]


def seed_stats(inputs: Inputs, sentfin: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The seeds of the model fine-tuned on SEntFiN. Their summary must be of the best weights
    the benchmark scored (the check scripts/check_claims.py makes before result table 1 shows
    them); otherwise the build stops, rather than leave the seeds out unseen."""
    summary = inputs.json(SENTFIN_SEEDS)
    test = summary.get("sentfin_single_test_metrics")
    entry = sentfin.get(SEEDED_SENTFIN_MODEL)
    if summary.get("provenance", {}).get("run_mode") != "real" or not test or not entry:
        raise SiteDataError(f"{SENTFIN_SEEDS} holds no real run of the seeds that were scored")
    sha = summary.get("best_checkpoint_sha256")
    _require(
        entry["model_version"] == f"{SEEDED_SENTFIN_MODEL}@sha256:{sha}",
        f"the seeds in {SENTFIN_SEEDS} are of other weights than the {SEEDED_SENTFIN_MODEL} scored",
    )
    return {
        "mean": test["macro_f1_mean"],
        "std": test["macro_f1_std"],
        "seeds": list(summary["seeds"]),
        "best_seed": summary["best_seed"],
    }


def domain_gap(inputs: Inputs, benchmark: dict[str, Any], order: list[str]) -> dict[str, Any]:
    """Result table 1: each model's macro-F1 on both test sets and the drop (ADR-049)."""
    fpb, sentfin = _scored(benchmark, FPB_KEY), _scored(benchmark, SENTFIN_TEST_KEY)
    drops = benchmark[DROP_KEY]["models"]
    seeds = seed_stats(inputs, sentfin)
    rows = []
    for key in order:
        if key in SENTFIN_TRAINED:
            fpb_status, fpb_score = "not_scored", None
        elif key in fpb:
            contaminated = fpb[key]["contamination"]["is_contaminated"]
            fpb_status = "contaminated" if contaminated else "scored"
            fpb_score = _macro_f1(fpb[key])
        else:
            fpb_status, fpb_score = "not_run", None
        drop = drops.get(key)
        reason = None
        if key in SENTFIN_TRAINED:
            drop_status, drop_value = "not_scored", None
        elif drop is None or "not_run" in drop:
            drop_status, drop_value = "not_run", None
        elif "not_reported" in drop:
            drop_status, drop_value, reason = "not_reported", None, drop["not_reported"]
        else:
            drop_status = "reported"
            drop_value = {
                "difference": drop["difference"],
                "ci_low": drop["ci_low"],
                "ci_high": drop["ci_high"],
                "kind": drop["kind"],
            }
        rows.append(
            {
                "model": key,
                "phrasebank": fpb_score,
                "phrasebank_status": fpb_status,
                "sentfin": _macro_f1(sentfin[key]) if key in sentfin else None,
                "seeds": seeds if key == SEEDED_SENTFIN_MODEL else None,
                "drop": drop_value,
                "drop_status": drop_status,
                "drop_reason": reason,
            }
        )
    reported = [d for d in drops.values() if "difference" in d]
    return {
        "phrasebank_items": max(e["metrics"]["sample_size"] for e in fpb.values()),
        "sentfin_items": max(e["metrics"]["sample_size"] for e in sentfin.values()),
        "drop_resamples": _one((d["n_resamples"] for d in reported), "drop resample count"),
        "drop_seed": _one((d["seed"] for d in reported), "drop seed"),
        "drop_confidence": _one((d["confidence_level"] for d in reported), "drop confidence"),
        "rows": rows,
    }


def sentfin_comparisons(benchmark: dict[str, Any]) -> dict[str, Any]:
    """The paired comparisons on SEntFiN single test, main first, as the report orders them."""
    items = benchmark["sentfin_comparisons"]
    fields = ("a", "b", "kind", "macro_f1_a", "macro_f1_b", "difference", "ci_low", "ci_high")
    renamed = {"a": "model_a", "b": "model_b"}
    return {
        "resamples": _one((c["n_resamples"] for c in items), "comparison resample count"),
        "seed": _one((c["seed"] for c in items), "comparison seed"),
        "confidence": _one((c["confidence_level"] for c in items), "comparison confidence"),
        "items": [{f: c[renamed.get(f, f)] for f in fields} for c in items],
    }


def decisions(benchmark: dict[str, Any]) -> dict[str, Any]:
    """Result table 2: accuracy per company decision, with each set's ceiling."""
    report = benchmark[DECISIONS_KEY]
    sets = []
    for key, title in DECISION_SET_TITLES.items():
        s = report["sets"][key]
        sets.append(
            {
                "key": key,
                "title": title,
                "headlines": s["headlines"],
                "decisions": s["decisions"],
                "ceiling": s["ceiling"],
                "models": {
                    m: {"accuracy": v["accuracy"], "ci_low": v["ci_low"], "ci_high": v["ci_high"]}
                    for m, v in s["models"].items()
                },
            }
        )
    return {
        "resamples": report["n_resamples"],
        "seed": report["seed"],
        "confidence": report["confidence_level"],
        "sets": sets,
    }


def faithfulness(faith: dict[str, Any], order: list[str]) -> dict[str, Any]:
    """Table 3: normalized comprehensiveness, the six main comparisons of ADR-052 and the
    exploratory comparisons the report shows next to them."""
    results = faith["results"]
    titles = _set_titles(faith)
    run = set(results["models"])
    model_keys = [k for k in order if k in run] + [POOLED]
    _require(set(model_keys) == run | {POOLED}, "the faithfulness run holds a model not scored")
    scores = []
    for model in model_keys:
        for method in results["methods"]:
            for set_key in SET_KEYS:
                r = results["scores"][model][set_key][method][FAITHFULNESS_METRIC]
                if r.get("mean") is None:
                    continue
                scores.append(
                    {
                        "model": model,
                        "method": method,
                        "set": set_key,
                        "mean": r["mean"],
                        "ci_low": r["ci_low"],
                        "ci_high": r["ci_high"],
                    }
                )
    comparisons = []
    for c in results["comparisons"]:
        if c["metric"] != FAITHFULNESS_METRIC:
            continue
        # As REPORT.md's Table 3: the main comparisons, then, exploratory, the differences
        # between the methods of the main pairs on every model and set, and comparisons
        # 4 to 6 on the headlines with exact bounds only.
        pair = (c["a"], c["b"]) in MAIN_METHOD_PAIRS
        shown = (
            c["kind"] == "main"
            or (c["type"] == "methods" and pair)
            or c["type"] == "sets_exact_bounds"
        )
        if not shown:
            continue
        _require(c.get("mean") is not None, f"comparison {c} has no result")
        comparisons.append(
            {
                "id": int(c["id"].removeprefix("main_")) if c["kind"] == "main" else None,
                "kind": c["kind"],
                "type": c["type"],
                "model": c["model"],
                "set": c.get("set") if c["type"] == "methods" else None,
                "method": c.get("method") if c["type"] != "methods" else None,
                "a": c["a"],
                "b": c["b"],
                "mean": c["mean"],
                "ci_low": c["ci_low"],
                "ci_high": c["ci_high"],
                "ci_excludes_zero": c["ci_excludes_zero"],
            }
        )
    main_ids = sorted(c["id"] for c in comparisons if c["kind"] == "main")
    _require(main_ids == list(range(1, 7)), f"the main comparisons are {main_ids}, not 1 to 6")
    config, intervals = faith["config"], results["intervals"]
    return {
        "metric": FAITHFULNESS_METRIC,
        "sets": [
            {"key": k, "title": titles[k], "headlines": faith["sets"][k]["n"]} for k in SET_KEYS
        ],
        "methods": [
            {
                "key": m,
                "title": METHOD_TITLES[m],
                "approximation": faith["approximations"].get(m),
            }
            for m in results["methods"]
        ],
        "models": model_keys,
        "pooled_title": _label(faith, POOLED),
        "scores": scores,
        "comparisons": comparisons,
        "exact_bounds": [
            {
                "set": k,
                "headlines": results["exact_bounds"][k]["headlines"],
                "exact": results["exact_bounds"][k]["exact"],
                "share": results["exact_bounds"][k]["share"],
            }
            for k in SET_KEYS
        ],
        "sample_size": config["sample_size"],
        "sample_seed": config["sample_seed"],
        "resamples": intervals["single"]["resamples"],
        "confidence": intervals["single"]["confidence"],
        "comparison_resamples": intervals["comparisons"]["resamples"],
        "comparison_confidence": intervals["comparisons"]["confidence"],
        "exact_bounds_words": config["exact_bounds_words"],
        "beam_size": config["beam_size"],
    }


def explore_set(
    benchmark: dict[str, Any], key: str, rows: list[dict[str, Any]], order: list[str]
) -> dict[str, Any]:
    """Every item of a test set with its gold label and each model's label."""
    entries = _scored(benchmark, key)
    keys = [k for k in order if k in entries]
    ids = [r["id"] for r in rows]
    labels = {}
    for k in keys:
        e = entries[k]
        _require(
            sorted(e["item_ids"]) == sorted(ids), f"{k} on {key} scored other items than the set"
        )
        labels[k] = dict(zip(e["item_ids"], e["predicted_labels"], strict=True))
        gold = dict(zip(e["item_ids"], e["true_labels"], strict=True))
        _require(
            all(gold[r["id"]] == r["label"] for r in rows), f"{key}: gold labels differ from data/"
        )
    return {
        "key": PHRASEBANK_SET if key == FPB_KEY else key,
        "models": keys,
        "items": [
            {
                "id": r["id"],
                "text": r["text"],
                "label": r["label"],
                "predictions": [labels[k][r["id"]] for k in keys],
            }
            for r in rows
        ],
    }


def explanations(inputs: Inputs, order: list[str]) -> dict[str, Any]:
    """The recomputed word weights of the faithfulness sample (ADR-069), with each
    headline's normalized comprehensiveness from the faithfulness run.

    A headline's weights are kept only if its model passed the check of ADR-069 and its own
    replay came within the tolerance; otherwise it keeps its scores, without highlights.
    """
    report = inputs.json(EXPLANATIONS)
    tolerance = report["settings"]["tolerance"]
    keys = [k for k in order if k in report["models"]]
    _require(set(keys) == set(report["models"]), f"{EXPLANATIONS} holds a model not scored")
    methods = _one((tuple(report["models"][k]["methods"]) for k in keys), "method list")
    set_key = _one((report["models"][k]["set"] for k in keys), "set")
    items = []
    for key in keys:
        m = report["models"][key]
        model_passed = m["check"]["passed"] is True and m["labels_match_run"] is True
        source = HEADLINE_RECORDS.format(model=key, set=set_key)
        _require(m["source"] == source, f"{key}: recomputed from {m['source']}, not {source}")
        run = {r["id"]: r for r in inputs.json(source)["records"]}
        _require(inputs.read[source] == m["source_sha256"], f"{source} changed since recompute")
        for r in m["records"]:
            record = run[r["id"]]
            _require(record["label"] == r["label"], f"{key} {r['id']}: label differs from run")
            replayed = all(g is None or g <= tolerance for g in r["replay_gap"].values())
            shown = model_passed and r["label_matches_run"] is True and replayed
            items.append(
                {
                    "id": r["id"],
                    "model": key,
                    "label": r["label"],
                    "words": r["words"],
                    "weights": {method: r["weights"][method] for method in methods}
                    if shown
                    else None,
                    "comprehensiveness": {
                        method: record["methods"][method][FAITHFULNESS_METRIC] for method in methods
                    },
                    "bounds": record["bounds"]["source"],
                }
            )
    return {
        "set": set_key,
        "models": keys,
        "methods": list(methods),
        "recomputed": {
            "check_headlines": report["settings"]["check_headlines"],
            "tolerance": report["settings"]["tolerance"],
            "largest_check_gap": max(report["models"][k]["check"]["largest_gap"] for k in keys),
            "largest_replay_gap": max(report["models"][k]["replay"]["largest_gap"] for k in keys),
        },
        "items": items,
    }


def live_model(inputs: Inputs, sentfin_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The browser's model: its file, its drop against PyTorch and the browser check."""
    onnx = inputs.json(ONNX_CHECK)
    browser = inputs.json(BROWSER_CHECK)
    _require(onnx["passed"] is True, f"{ONNX_CHECK} did not pass")
    _require(browser["passed"] is True, f"{BROWSER_CHECK} did not pass")
    int8 = onnx["files"]["int8"]
    _require(
        browser["provenance"]["onnx_sha256"] == int8["sha256"],
        "the browser check and the quality check are about different files",
    )
    results, checked = onnx["results"], browser["results"]
    examples = random.Random(EXAMPLE_SEED).sample(sentfin_rows, EXAMPLES)
    # The site loads the repository at the commit the hub check read, and only if that commit
    # holds the file the two checks measured.
    hub = inputs.json(HUB_CHECK)
    _require(hub["passed"] is True, f"{HUB_CHECK} did not pass")
    _require(hub["repo"] == LIVE_MODEL_REPO, f"{HUB_CHECK} is of another repository")
    on_hub = hub["files"].get(int8["path_in_repo"], {})
    _require(
        hub["provenance"]["onnx_sha256"] == int8["sha256"]
        and on_hub.get("sha256") == int8["sha256"],
        f"{HUB_CHECK} is about another file than the quality check measured",
    )
    return {
        "repo": LIVE_MODEL_REPO,
        "revision": hub["revision"],
        "file": int8["path_in_repo"],
        "bytes": int8["bytes"],
        "sha256": int8["sha256"],
        "headlines": results["headlines"],
        "macro_f1_pytorch": results["pytorch"]["macro_f1"],
        "macro_f1_int8": results["onnx_int8"]["macro_f1"],
        "macro_f1_drop": onnx["macro_f1_drop"],
        "drop_limit": onnx["drop_limit"],
        "labels_as_pytorch": results["onnx_int8"]["labels_as_pytorch"],
        "browser_check": {
            "headlines": checked["headlines"],
            "labels_equal": checked["labels_equal"],
            "largest_probability_gap": checked["largest_probability_gap"],
            "largest_weight_gap": checked["largest_weight_gap"],
            "tolerance": browser["settings"]["tolerance"],
        },
        "examples": [{"id": r["id"], "text": r["text"]} for r in examples],
    }


def build(root: Path = ROOT, inputs: Inputs | None = None) -> dict[str, Any]:
    """The site's data from the files under root; inputs records each file read."""
    inputs = inputs or Inputs(root)
    benchmark = inputs.json(BENCHMARK)
    order = site_order(benchmark)
    _require(
        DEFAULT_MODEL in _scored(benchmark, SENTFIN_TEST_KEY),
        f"the default model {DEFAULT_MODEL} was not scored",
    )
    sentfin_rows = inputs.jsonl(SENTFIN_DIR / "test.jsonl")
    phrasebank_rows = inputs.jsonl(PHRASEBANK_DIR / "test.jsonl")
    faith = inputs.json(FAITHFULNESS)
    _require(SHORT_KEY in faith["sets"], f"{FAITHFULNESS} has no short PhraseBank stratum")
    data: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "scripts/build_site_data.py",
        "sources": [],
        "default_model": DEFAULT_MODEL,
        "models": models(order),
        "datasets": datasets(inputs, len(sentfin_rows), len(phrasebank_rows)),
        "results": {
            "domain_gap": domain_gap(inputs, benchmark, order),
            "sentfin_comparisons": sentfin_comparisons(benchmark),
            "decisions": decisions(benchmark),
            "faithfulness": faithfulness(faith, order),
        },
        "explore": {
            "sets": [
                explore_set(benchmark, SENTFIN_TEST_KEY, sentfin_rows, order),
                explore_set(benchmark, FPB_KEY, phrasebank_rows, order),
            ],
            "explanations": explanations(inputs, order),
        },
        "live_model": live_model(inputs, sentfin_rows),
    }
    data["sources"] = inputs.sources()
    validate(data, json.loads((root / SCHEMA).read_text(encoding="utf-8")))
    return data


def validate(data: dict[str, Any], schema: dict[str, Any]) -> None:
    """Raise SiteDataError, naming every place, if data does not match the site's schema."""
    import jsonschema

    validator = jsonschema.validators.validator_for(schema)(schema)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))
    if errors:
        where = "\n".join(
            f"  {'/'.join(str(p) for p in e.absolute_path) or '(top)'}: {e.message}"
            for e in errors[:20]
        )
        raise SiteDataError(f"the site data does not match {SCHEMA}:\n{where}")


def dumps(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Compare, do not write.")
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args(argv)
    try:
        text = dumps(build(ROOT))
    except SiteDataError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    output = ROOT / args.output
    if args.check:
        if not output.is_file() or output.read_text(encoding="utf-8") != text:
            print(
                f"Error: {args.output} is not what the inputs give; run "
                "python scripts/build_site_data.py",
                file=sys.stderr,
            )
            return 1
        print(f"{args.output} is current")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"Wrote {args.output} ({len(text.encode('utf-8')):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
