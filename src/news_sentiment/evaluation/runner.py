"""End-to-end benchmark evaluation runner and report generation."""

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.benchmarks import (
    SYNTHETIC_PROVIDER,
    BenchmarkItem,
    ensure_financial_phrasebank,
    load_benchmark_split,
    near_duplicate_test_ids,
)
from news_sentiment.evaluation.comparisons import (
    CONTAMINATED_HEADING,
    compare_models,
    phrasebank_to_sentfin_drops,
    render_comparisons_markdown,
)
from news_sentiment.evaluation.contamination import ContaminationStatus, check_contamination
from news_sentiment.evaluation.decisions import (
    POSITIVE_AND_NEGATIVE,
    decision_accuracy,
    has_positive_and_negative,
)
from news_sentiment.evaluation.error_analysis import ErrorAnalysisResult, analyze_model_errors
from news_sentiment.evaluation.metrics import EvaluationReport, compute_classification_metrics
from news_sentiment.evaluation.sentfin import load_set
from news_sentiment.models.base import SentimentModel
from news_sentiment.models.catalog import (
    SENTFIN_MAIN_COMPARISONS,
    SENTFIN_TRAINED,
    ordered,
    training_label,
)
from news_sentiment.storage.database import get_db_session
from news_sentiment.storage.repository import AnnotationRepository


def _get_git_commit() -> str:
    """Retrieve current Git commit SHA."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def _get_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    if not path.exists():
        return "unknown"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


FPB_TEST_PATH = Path("data/benchmarks/financial_phrasebank/test.jsonl")

# The SEntFiN sets every model is scored on, each under its own key (ADR-049), and the file
# of each in data/benchmarks/sentfin/. "single" is scored on its test split only.
SENTFIN_FILES: dict[str, str] = {
    "sentfin_single_test": "test.jsonl",
    "sentfin_agree": "agree.jsonl",
    "sentfin_mixed": "mixed.jsonl",
}
SENTFIN_KEYS: tuple[str, ...] = tuple(SENTFIN_FILES)
# The set whose headlines have a label per company and none of their own (ADR-046).
SENTFIN_MIXED = "sentfin_mixed"
# The ADR-045 test runs on the PhraseBank fine-tuned model's labels for every "single"
# headline (train, val and test): that model saw none of them. Saved under this key for
# scripts/comparison_patterns.py only; it is not a result.
SENTFIN_SINGLE_ALL = "sentfin_single_all"
SINGLE_SPLITS = ("train", "val", "test")
ADR045_MODEL = "fine_tuned"

_TITLES = {
    "financial_phrasebank": "Financial PhraseBank (test, N={n})",
    "in_domain": "In-domain headlines (N={n})",
    "sentfin_single_test": "SEntFiN single (test, N={n})",
    "sentfin_agree": "SEntFiN agree (N={n})",
    "sentfin_mixed": "SEntFiN mixed (N={n})",
}


def dataset_title(ds_name: str, sample_size: int) -> str:
    """Human-readable dataset title; N always comes from the data, never typed by hand."""
    return _TITLES.get(ds_name, f"{ds_name} (N={{n}})").format(n=sample_size)


def _mean_std_strings(m: dict[str, float]) -> tuple[str, str]:
    acc = f"{m['accuracy_mean'] * 100:.1f}% ± {m['accuracy_std'] * 100:.1f}%"
    f1 = f"{m['macro_f1_mean']:.3f} ± {m['macro_f1_std']:.3f}"
    return acc, f1


def render_not_run_markdown(not_run: dict[str, str] | None) -> list[str]:
    """List the models and benchmarks a run did not evaluate, each with its reason."""
    if not not_run:
        return []
    lines = ["", "**Not run** (no results in this report):", ""]
    lines.extend(f"- `{name}`: {reason}" for name, reason in sorted(not_run.items()))
    return lines


def render_training_summary_markdown(summary: dict[str, Any], heading: str = "###") -> list[str]:
    """Render multi-seed training results as Markdown.

    A split whose summary metrics are null (not evaluated) gets no column, and the domain
    gap section appears only when the summary contains one. Nothing is shown as 0.000.
    """
    splits = [
        ("Val", "val", summary.get("validation_metrics")),
        ("FPB Test", "test", summary.get("financial_phrasebank_test_metrics")),
        ("In-domain", "indomain", summary.get("in_domain_news_test_metrics")),
    ]
    present = [(label, key, m) for label, key, m in splits if m]

    header = "| Run / Seed | " + " | ".join(f"{lb} Acc | {lb} Macro-F1" for lb, _, _ in present)
    lines = [
        f"{heading} Multi-Seed Reproducibility",
        "",
        header + " |",
        "| :--- |" + " :---: | :---: |" * len(present),
    ]
    for ps in summary.get("per_seed_results", []):
        cells = [
            f"{ps[f'{key}_accuracy'] * 100:.1f}% | {ps[f'{key}_macro_f1']:.3f}"
            for _, key, _ in present
        ]
        lines.append(f"| Seed `{ps['seed']}` | " + " | ".join(cells) + " |")
    means = []
    for _, _, m in present:
        acc, f1 = _mean_std_strings(m)
        means.append(f"**{acc}** | **{f1}**")
    lines.append("| **Mean ± Std (μ ± σ)** | " + " | ".join(means) + " |")

    gap = summary.get("domain_gap")
    test_m = summary.get("financial_phrasebank_test_metrics")
    id_m = summary.get("in_domain_news_test_metrics")
    if gap and test_m and id_m:
        t_acc, t_f1 = _mean_std_strings(test_m)
        i_acc, i_f1 = _mean_std_strings(id_m)
        lines.extend(
            [
                "",
                f"{heading} Domain Gap",
                "",
                "| Dataset | Macro-F1 (μ ± σ) | Accuracy (μ ± σ) |",
                "| :--- | :---: | :---: |",
                f"| Financial PhraseBank (test) | {t_f1} | {t_acc} |",
                f"| In-domain headlines | {i_f1} | {i_acc} |",
                f"| Gap (Δ_domain) | {gap['macro_f1_drop']:+.3f} "
                f"({gap['relative_f1_degradation_pct']:.1f}% relative) | "
                f"{gap['accuracy_drop'] * 100:+.1f}% |",
            ]
        )
    return lines


@dataclass(frozen=True)
class ModelEvaluationOutput:
    """Evaluation output for a single model on a dataset."""

    model_name: str
    model_version: str
    dataset_name: str
    contamination: ContaminationStatus
    metrics: EvaluationReport
    error_analysis: ErrorAnalysisResult
    # Per sentence, in the same order: kept so models can be compared on the same rows.
    item_ids: list[int] = field(default_factory=list)
    true_labels: list[str] = field(default_factory=list)
    predicted_labels: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PredictionOnlyOutput:
    """A model's label for each headline of a set that has no headline label.

    In SEntFiN "mixed" every headline has a label per company and none of its own, so there
    is nothing to score a headline against. These labels are scored per company decision.
    """

    model_name: str
    model_version: str
    dataset_name: str
    item_ids: list[int]
    predicted_labels: list[str]


EvaluationOutput = ModelEvaluationOutput | PredictionOnlyOutput


def scored(outputs: list[EvaluationOutput]) -> list[ModelEvaluationOutput]:
    """The outputs that were scored against a label per headline."""
    return [o for o in outputs if isinstance(o, ModelEvaluationOutput)]


def scores_without_items(output: ModelEvaluationOutput, excluded_ids: list[int]) -> dict[str, Any]:
    """A model's scores recomputed on its rows minus the excluded sentence ids."""
    drop = set(excluded_ids)
    keep = [i for i, item_id in enumerate(output.item_ids) if item_id not in drop]
    report = compute_classification_metrics(
        [output.true_labels[i] for i in keep], [output.predicted_labels[i] for i in keep]
    )
    return {
        "excluded_item_ids": sorted(drop & set(output.item_ids)),
        "sample_size": report.sample_size,
        "accuracy": report.accuracy,
        "macro_f1": report.macro_f1,
        "bootstrap_ci_macro_f1": list(report.bootstrap_ci_macro_f1),
    }


class BenchmarkRunner:
    """Orchestrates model evaluation across public benchmarks and in-domain annotations."""

    def __init__(self, output_dir: Path = Path("reports/eval")) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # The file each dataset key was read from, so the reports can record its SHA-256.
        self.dataset_files: dict[str, Path] = {}
        # The SEntFiN records by key: their company labels score the models per decision.
        self.sentfin_records: dict[str, list[dict[str, Any]]] = {}
        # Every "single" headline, and the ADR-045 model's labels for them once it has run.
        self.single_all_records: list[dict[str, Any]] = []
        self.single_all_hashes: dict[str, str] = {}
        self.adr045_predictions: dict[str, Any] | None = None

    def load_in_domain_dataset(
        self,
        annotator_id: str | None = None,
        reference_file: Path | None = None,
    ) -> list[BenchmarkItem]:
        """Load in-domain ground truth from database annotations or reference JSONL."""
        if reference_file and reference_file.exists():
            return load_benchmark_split(reference_file)

        # Query human annotations from database
        with get_db_session() as session:
            annos = AnnotationRepository.get_annotations(
                session=session,
                annotator_id=annotator_id,
                exclude_skipped=True,
            )
            items: list[BenchmarkItem] = []
            for a in annos:
                # Synthetic dev-set articles are author-written, never in-domain ground truth.
                if a.article and a.article.provider != SYNTHETIC_PROVIDER:
                    items.append(
                        BenchmarkItem(
                            id=a.article.id,
                            text=a.article.title,
                            label=a.label.lower(),
                        )
                    )
            return items

    def load_sentfin_sets(self, directory: Path) -> dict[str, list[dict[str, Any]]]:
        """The records of each SEntFiN set, by key. Only "mixed" records have no label."""
        sets: dict[str, list[dict[str, Any]]] = {}
        for key, name in SENTFIN_FILES.items():
            path = directory / name
            sets[key] = load_set(path)
            self.dataset_files[key] = path
        self.sentfin_records = sets
        split_paths = [directory / f"{split}.jsonl" for split in SINGLE_SPLITS]
        if all(path.is_file() for path in split_paths):
            self.single_all_records = [r for path in split_paths for r in load_set(path)]
            self.single_all_hashes = {
                split: _get_file_sha256(path)
                for split, path in zip(SINGLE_SPLITS, split_paths, strict=True)
            }
        return sets

    def predict_single_all(self, model: SentimentModel) -> dict[str, Any]:
        """The ADR-045 model's labels for every "single" headline, with the gold labels."""
        records = self.single_all_records
        predictions = model.predict([r["text"] for r in records])
        return {
            "used_by": "the ADR-045 test (scripts/comparison_patterns.py --sentfin-single) only",
            "model_name": model.name,
            "model_version": model.version,
            "splits": list(SINGLE_SPLITS),
            "dataset_sha256": dict(self.single_all_hashes),
            "item_ids": [r["id"] for r in records],
            "true_labels": [r["label"] for r in records],
            "predicted_labels": [p.label for p in predictions],
        }

    def decision_accuracy_report(
        self, results: dict[str, list[EvaluationOutput]]
    ) -> dict[str, Any] | None:
        """Result table 2: each model's accuracy per company decision on SEntFiN single test,
        "agree", "mixed" and the "mixed" headlines with a positive and a negative company,
        each next to the best accuracy a one-label model could reach. None without SEntFiN.
        """
        subsets = [(key, key, False) for key in SENTFIN_KEYS]
        subsets.append((POSITIVE_AND_NEGATIVE, SENTFIN_MIXED, True))
        sets: dict[str, dict[str, Any]] = {}
        settings: dict[str, Any] = {}
        for name, key, both_only in subsets:
            records = self.sentfin_records.get(key)
            outputs = {o.model_name: o for o in results.get(key, [])}
            if not records or not outputs:
                continue
            chosen = [
                r for r in records if not both_only or has_positive_and_negative(r["entities"])
            ]
            ids = [r["id"] for r in chosen]
            entities = [r["entities"] for r in chosen]
            entry: dict[str, Any] = {"models": {}}
            for model_name in ordered(outputs):
                labels = dict(
                    zip(
                        outputs[model_name].item_ids,
                        outputs[model_name].predicted_labels,
                        strict=True,
                    )
                )
                result = decision_accuracy([labels[i] for i in ids], entities)
                entry |= {
                    "headlines": result.headlines,
                    "decisions": result.decisions,
                    "ceiling": result.ceiling,
                }
                entry["models"][model_name] = {
                    "correct": result.correct,
                    "accuracy": result.accuracy,
                    "ci_low": result.ci_low,
                    "ci_high": result.ci_high,
                }
                settings = {
                    "n_resamples": result.n_resamples,
                    "seed": result.seed,
                    "confidence_level": result.confidence_level,
                }
            sets[name] = {k: entry[k] for k in ("headlines", "decisions", "ceiling", "models")}
        if not sets:
            return None
        return {
            "method": (
                "accuracy per company decision: a headline's label is right for each company "
                "that has it; the ceiling is the share of decisions the best single label per "
                "headline gets right; the bootstrap resamples whole headlines"
            ),
            **settings,
            "sets": sets,
        }

    def predict_only(
        self, model: SentimentModel, dataset_name: str, records: list[dict[str, Any]]
    ) -> PredictionOnlyOutput:
        """A model's label for each headline of a set with no headline label."""
        predictions = model.predict([r["text"] for r in records]) if records else []
        return PredictionOnlyOutput(
            model_name=model.name,
            model_version=model.version,
            dataset_name=dataset_name,
            item_ids=[r["id"] for r in records],
            predicted_labels=[p.label for p in predictions],
        )

    def load_financial_phrasebank_test(self) -> list[BenchmarkItem]:
        """Ensure Financial PhraseBank is initialized and load the deterministic test split."""
        splits = ensure_financial_phrasebank()
        return load_benchmark_split(splits["test"])

    def evaluate_model_on_dataset(
        self,
        model: SentimentModel,
        dataset_name: str,
        items: list[BenchmarkItem],
    ) -> ModelEvaluationOutput:
        """Run inference and evaluate metrics for one model on a dataset."""
        contamination = check_contamination(model.name, dataset_name)

        if not items:
            empty_report = compute_classification_metrics([], [])
            empty_errors = analyze_model_errors([], [], [], [], model.name)
            return ModelEvaluationOutput(
                model_name=model.name,
                model_version=model.version,
                dataset_name=dataset_name,
                contamination=contamination,
                metrics=empty_report,
                error_analysis=empty_errors,
            )

        texts = [it.text for it in items]
        y_true = [it.label for it in items]

        # Model inference
        predictions = model.predict(texts)
        y_pred = [p.label for p in predictions]
        scores = [p.score for p in predictions]

        metrics = compute_classification_metrics(y_true, y_pred)
        errors = analyze_model_errors(
            texts=texts,
            y_true=y_true,
            y_pred=y_pred,
            scores=scores,
            model_name=model.name,
        )

        return ModelEvaluationOutput(
            model_name=model.name,
            model_version=model.version,
            dataset_name=dataset_name,
            contamination=contamination,
            metrics=metrics,
            error_analysis=errors,
            item_ids=[it.id for it in items],
            true_labels=list(y_true),
            predicted_labels=list(y_pred),
        )

    def run_all_evaluations(
        self,
        models: list[SentimentModel],
        in_domain_items: list[BenchmarkItem] | None = None,
        annotator_id: str | None = None,
        reference_file: Path | None = None,
        sentfin_dir: Path | None = None,
    ) -> dict[str, list[EvaluationOutput]]:
        """Run all models on Financial PhraseBank and, if a source is given, in-domain data.

        In-domain data is evaluated only when the caller names a source: in_domain_items,
        a reference_file, or an annotator_id for database annotations. There is no implicit
        fallback, so nothing is ever reported as in-domain by accident.

        With sentfin_dir, every model is also scored on the SEntFiN sets, each under its own
        key. Models trained on SEntFiN are scored on those sets only (ADR-049).
        """
        # 1. Financial PhraseBank test split
        fpb_items = self.load_financial_phrasebank_test()
        self.dataset_files["financial_phrasebank"] = FPB_TEST_PATH
        sentfin = self.load_sentfin_sets(sentfin_dir) if sentfin_dir is not None else {}

        # 2. In-domain dataset, only from an explicit source
        id_items: list[BenchmarkItem] | None = in_domain_items
        if id_items is None and (reference_file is not None or annotator_id is not None):
            id_items = self.load_in_domain_dataset(
                annotator_id=annotator_id,
                reference_file=reference_file,
            )

        results: dict[str, list[EvaluationOutput]] = {"financial_phrasebank": []}
        if id_items is not None:
            results["in_domain"] = []
        for key in sentfin:
            results[key] = []

        for model in models:
            if model.name not in SENTFIN_TRAINED:
                res_fpb = self.evaluate_model_on_dataset(
                    model=model,
                    dataset_name="financial_phrasebank",
                    items=fpb_items,
                )
                results["financial_phrasebank"].append(res_fpb)

            if id_items is not None:
                res_id = self.evaluate_model_on_dataset(
                    model=model,
                    dataset_name="in_domain",
                    items=id_items,
                )
                results["in_domain"].append(res_id)

            if model.name == ADR045_MODEL and self.single_all_records:
                self.adr045_predictions = self.predict_single_all(model)

            for key, records in sentfin.items():
                if key == SENTFIN_MIXED:
                    results[key].append(self.predict_only(model, key, records))
                    continue
                items = [
                    BenchmarkItem(id=r["id"], text=r["text"], label=r["label"]) for r in records
                ]
                results[key].append(self.evaluate_model_on_dataset(model, key, items))

        return results

    def save_reports(
        self,
        results: dict[str, list[EvaluationOutput]],
        json_path: Path | None = None,
        md_path: Path | None = None,
        training_summary: dict[str, Any] | None = None,
        not_run: dict[str, str] | None = None,
    ) -> tuple[Path, Path]:
        """Save evaluation results as machine-readable JSON and formatted Markdown.

        not_run maps each model or benchmark that was not evaluated to the reason, and is
        written to the JSON so a missing result is never mistaken for an omission.
        """
        out_json = json_path or (self.output_dir / "benchmark_results.json")
        out_md = md_path or (self.output_dir / "evaluation_report.md")

        fpb_test_path = FPB_TEST_PATH
        model_names: list[str] = []
        model_versions: list[str] = []
        for outputs in results.values():
            for o in outputs:
                if o.model_name not in model_names:
                    model_names.append(o.model_name)
                    model_versions.append(o.model_version)

        provenance = {
            "git_commit": _get_git_commit(),
            "run_mode": "real",
            "model_id": ",".join(model_names) if model_names else "none",
            "model_revision": ",".join(model_versions) if model_versions else "none",
            "dataset": "financial_phrasebank_test",
            "dataset_sha256": _get_file_sha256(fpb_test_path),
            # The file behind every dataset key the results hold.
            "dataset_sha256_by_key": {
                key: _get_file_sha256(path)
                for key, path in self.dataset_files.items()
                if key in results
            },
            "created_at": datetime.now(UTC).isoformat(),
        }

        # Serialized JSON
        serializable: dict[str, Any] = {
            "provenance": provenance,
        }
        for ds_name, outputs in results.items():
            serializable[ds_name] = [asdict(o) for o in outputs]

        if training_summary and (
            training_summary.get("run_mode") == "real" or training_summary.get("mode") == "real"
        ):
            serializable["training_summary"] = training_summary

        comparisons = compare_models(scored(results.get("financial_phrasebank", [])))
        serializable["comparisons"] = comparisons

        if "sentfin_single_test" in results:
            serializable["phrasebank_to_sentfin_drop"] = phrasebank_to_sentfin_drops(
                scored(results.get("financial_phrasebank", [])),
                scored(results["sentfin_single_test"]),
            )
            serializable["sentfin_comparisons"] = compare_models(
                scored(results["sentfin_single_test"]), main=SENTFIN_MAIN_COMPARISONS
            )
        decisions = self.decision_accuracy_report(results)
        if decisions is not None:
            serializable["sentfin_decision_accuracy"] = decisions
        if self.adr045_predictions is not None:
            serializable[SENTFIN_SINGLE_ALL] = self.adr045_predictions

        # The same test rows minus the sentences that are near-duplicates of train sentences
        # (ADR-040): how much of a score could come from sentences close to ones seen in train.
        excluded = near_duplicate_test_ids()
        fpb_scored = [o for o in scored(results.get("financial_phrasebank", [])) if o.item_ids]
        if excluded and fpb_scored:
            serializable["without_near_duplicates"] = {
                "rule": "test sentences listed in splits.json under near_duplicates.test_train",
                "excluded_item_ids": excluded,
                "models": {o.model_name: scores_without_items(o, excluded) for o in fpb_scored},
            }

        if not_run:
            serializable["not_run"] = dict(sorted(not_run.items()))

        out_json.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

        # Also write per-model evaluation JSON files for reports/eval/*.json
        fpb_outputs = scored(results.get("financial_phrasebank", []))
        for o in fpb_outputs:
            per_model_path = self.output_dir / f"{o.model_name}.json"
            model_prov = {
                "git_commit": _get_git_commit(),
                "run_mode": "real",
                "model_id": o.model_name,
                "model_revision": o.model_version,
                "dataset": "financial_phrasebank_test",
                "dataset_sha256": _get_file_sha256(fpb_test_path),
                "created_at": datetime.now(UTC).isoformat(),
            }
            model_data = {
                "provenance": model_prov,
                "model_evaluation": asdict(o),
            }
            per_model_path.write_text(json.dumps(model_data, indent=2), encoding="utf-8")

        # Render Markdown
        md_content = self.render_markdown_report(
            results, training_summary=training_summary, not_run=not_run, comparisons=comparisons
        )
        out_md.write_text(md_content, encoding="utf-8")

        return out_json, out_md

    def render_markdown_report(
        self,
        results: dict[str, list[EvaluationOutput]],
        training_summary: dict[str, Any] | None = None,
        not_run: dict[str, str] | None = None,
        comparisons: list[dict[str, Any]] | None = None,
    ) -> str:
        """Render complete evaluation results into GitHub-flavored Markdown.

        A contaminated model's rows follow the others under their own heading.
        """
        header = [
            "| Dataset | Model | Accuracy | Macro-F1 (95% CI) | Status / Contamination |",
            "| :--- | :--- | :---: | :---: | :--- |",
        ]
        lines: list[str] = [
            "# Model Evaluation and Benchmark Report",
            "",
            "> Automated evaluation report generated by `scripts/evaluate.py`.",
            "",
            "## 1. Executive Summary Table",
            "",
            *header,
        ]

        def row(ds_name: str, o: ModelEvaluationOutput) -> str:
            ds_title = dataset_title(ds_name, o.metrics.sample_size)
            if o.metrics.sample_size == 0:
                return f"| {ds_title} | `{o.model_name}` | N/A | N/A | No annotations present |"
            ci_low, ci_high = o.metrics.bootstrap_ci_macro_f1
            if o.contamination.is_contaminated:
                status_str = "⚠️ **Contaminated** (in-sample training benchmark)"
            else:
                status_str = f"✅ {training_label(o.model_name)}"
            return (
                f"| {ds_title} | `{o.model_name}` | {o.metrics.accuracy * 100:.1f}% | "
                f"{o.metrics.macro_f1:.3f} [{ci_low:.3f}, {ci_high:.3f}] | {status_str} |"
            )

        contaminated: list[str] = []
        for ds_name, outputs in results.items():
            by_name = {o.model_name: o for o in scored(outputs)}
            for o in (by_name[n] for n in ordered(by_name)):
                (contaminated if o.contamination.is_contaminated else lines).append(row(ds_name, o))
        if contaminated:
            lines.extend(["", CONTAMINATED_HEADING, "", *header, *contaminated])

        if comparisons is not None:
            lines.extend(["", "### Comparisons on the Financial PhraseBank Test Split", ""])
            lines.extend(render_comparisons_markdown(comparisons))

        lines.extend(render_not_run_markdown(not_run))

        if training_summary and training_summary.get("validation_metrics"):
            lines.extend(["", "---", "", "## 2. Fine-Tuned Model: Multi-Seed Variance", ""])
            lines.extend(render_training_summary_markdown(training_summary, heading="###"))

        lines.extend(
            [
                "",
                "---",
                "",
                "## 3. Detailed Per-Class Performance",
                "",
            ]
        )

        for ds_name, all_outputs in results.items():
            labelled = scored(all_outputs)
            if not labelled:
                continue
            sizes = [o.metrics.sample_size for o in labelled]
            ds_title = dataset_title(ds_name, max(sizes))
            lines.extend(
                [
                    f"### Dataset: {ds_title}",
                    "",
                ]
            )
            for o in labelled:
                if o.metrics.sample_size == 0:
                    continue
                lines.extend(
                    [
                        f"#### Model: `{o.model_name}` (version: {o.model_version})",
                        "",
                        "| Class | Precision | Recall | F1-Score | Support |",
                        "| :--- | :---: | :---: | :---: | :---: |",
                    ]
                )
                for c_name, c_metric in o.metrics.per_class.items():
                    p_val = f"{c_metric.precision:.3f}"
                    r_val = f"{c_metric.recall:.3f}"
                    f_val = f"{c_metric.f1:.3f}"
                    sup = c_metric.support
                    lines.append(f"| {c_name.capitalize()} | {p_val} | {r_val} | {f_val} | {sup} |")
                cm = o.metrics.confusion_matrix
                lines.extend(
                    [
                        "",
                        "**Confusion Matrix** (Rows: True, Columns: Predicted):",
                        "",
                        "| True \\ Pred | Positive | Neutral | Negative |",
                        "| :--- | :---: | :---: | :---: |",
                        f"| **Positive** | {cm['positive']['positive']} | "
                        f"{cm['positive']['neutral']} | {cm['positive']['negative']} |",
                        f"| **Neutral** | {cm['neutral']['positive']} | "
                        f"{cm['neutral']['neutral']} | {cm['neutral']['negative']} |",
                        f"| **Negative** | {cm['negative']['positive']} | "
                        f"{cm['negative']['neutral']} | {cm['negative']['negative']} |",
                        "",
                    ]
                )

        lines.extend(
            [
                "---",
                "",
                "## 3. Error Analysis Taxonomy Breakdown",
                "",
                "Misclassifications categorized across 5 linguistic failure modes:",
                "",
            ]
        )

        for ds_name, all_outputs in results.items():
            labelled = scored(all_outputs)
            if not labelled:
                continue
            sizes = [o.metrics.sample_size for o in labelled]
            ds_title = dataset_title(ds_name, max(sizes))
            hdr_cols = (
                "| Model | Total Errors | Negation | Domain Terms | Sarcasm | "
                "Mixed Sentiment | Neutral Reporting of Negative Events | Other |"
            )
            lines.extend(
                [
                    f"### {ds_title} Error Distribution",
                    "",
                    hdr_cols,
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for o in labelled:
                if o.metrics.sample_size == 0:
                    continue
                c = o.error_analysis.category_counts
                lines.append(
                    f"| `{o.model_name}` | {o.error_analysis.total_errors} | "
                    f"{c.get('negation', 0)} | {c.get('domain_terms', 0)} | "
                    f"{c.get('sarcasm', 0)} | {c.get('mixed_sentiment', 0)} | "
                    f"{c.get('neutral_reporting_of_negative_events', 0)} | "
                    f"{c.get('other', 0)} |"
                )
            lines.append("")

        lines.extend(
            [
                "### Sampled Error Case Examples",
                "",
            ]
        )
        for ds_name, outputs in results.items():
            for o in scored(outputs):
                has_samples = any(o.error_analysis.samples_by_category.values())
                if not has_samples:
                    continue
                lines.append(f"#### Model `{o.model_name}` on {ds_name}")
                for cat, samples in o.error_analysis.samples_by_category.items():
                    if not samples:
                        continue
                    cat_title = cat.replace("_", " ").title()
                    lines.append(f"\n- **Category: {cat_title}**")
                    for s in samples[:3]:
                        pred_desc = f"Predicted: `{s.pred_label}` (score: {s.pred_score:+.2f})"
                        lines.append(f'  - *"{s.text}"*\n    True: `{s.true_label}` | {pred_desc}')
                lines.append("")

        return "\n".join(lines)
