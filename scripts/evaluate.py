#!/usr/bin/env python3
"""Execute end-to-end sentiment model benchmarking, error analysis, and documentation generation."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.benchmarks import (
    NOT_REQUESTED_REASON,
    ensure_financial_phrasebank,
    phrasebank_split_counts,
    redact_local_paths,
    reject_synthetic_dataset,
)
from news_sentiment.evaluation.comparisons import (
    CONTAMINATED_HEADING,
    render_comparisons_markdown,
)
from news_sentiment.evaluation.runner import (
    SENTFIN_FILES,
    BenchmarkRunner,
    dataset_title,
    render_not_run_markdown,
    render_training_summary_markdown,
)
from news_sentiment.evaluation.sentfin import sentfin_dir
from news_sentiment.evaluation.tables import (
    decision_table,
    domain_gap_table,
    has_sentfin,
    sentfin_comparison_lines,
)
from news_sentiment.models.base import SentimentModel
from news_sentiment.models.catalog import ordered, training_label
from news_sentiment.models.registry import get_model, list_models
from news_sentiment.storage.database import init_db


def _in_model_order(outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {o["model_name"]: o for o in outputs}
    return [by_name[n] for n in ordered(by_name)]


def _sentfin_status(results_data: dict[str, Any]) -> str:
    """Where the SEntFiN results are, or why there are none, as saved in reports/."""
    if not has_sentfin(results_data):
        reason = (results_data.get("not_run") or {}).get("sentfin", "not in this run")
        return f"Not run: {reason}."
    tables = "Result Table 1 (section 5.4)"
    if decision_table(results_data):
        tables += " and Result Table 2 (section 5.5)"
    return f"Results in {tables}."


def build_evaluation_docs_markdown(
    results_data: dict[str, Any],
    training_summary: dict[str, Any] | None = None,
    existing_doc_content: str | None = None,
) -> str:
    """Generate docs/EVALUATION.md markdown with dynamically embedded results tables."""
    counts = phrasebank_split_counts()
    lines: list[str] = [
        "# Model Evaluation, Benchmark Results, and Error Analysis",
        "",
        (
            "> **Empirical Integrity Mandate**: All numerical tables in this document are "
            "automatically generated from `reports/eval/benchmark_results.json` by "
            "`scripts/evaluate.py` via `make eval`. No metrics are manually typed."
        ),
        "",
        "---",
        "",
        "## 1. Research Question & Evaluation Objectives",
        "",
        (
            "The core research question guiding this evaluation is: **How reliable are "
            "off-the-shelf and domain-specialized sentiment models on real-world news "
            "headlines, and what specific linguistic failure modes drive their "
            "misclassifications?**"
        ),
        "",
        "Models are benchmarked against:",
        (
            "1. **Public Domain Benchmark**: Financial PhraseBank (`Sentences_AllAgree`), "
            "testing financial domain sentiment precision."
        ),
        (
            "2. **Indian financial news headlines**: SEntFiN 1.0, labelled by its authors for "
            f"each company a headline names (section 2.3). {_sentfin_status(results_data)}"
        ),
        (
            "3. **In-domain headlines**: evaluated only when a human-annotated set is passed "
            "with `--in-domain-path`. The planned set of fresh headlines was dropped "
            "(ADR-047), so none exists."
        ),
        "",
        "---",
        "",
        "## 2. Dataset Architecture, Splits, and Provenance",
        "",
        "### 2.1 Public Benchmark: Financial PhraseBank",
        (
            "- **Source Citation**: Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. "
            "(2014). *Good debt or bad debt: Detecting semantic orientations in economic texts*. "
            "Journal of the Association for Information Science and Technology, 65(4), 782–796."
        ),
        (
            "- **License**: Creative Commons Attribution-NonCommercial-ShareAlike 3.0 "
            "Unported (`CC BY-NC-SA 3.0`)."
        ),
        (
            "- **Subset Choice Justification**: We exclusively evaluate on the **100% Annotator "
            "Agreement (`Sentences_AllAgree`)** subset (2,264 sentences). While lower-agreement "
            "subsets (50%, 66%, 75%) contain subjective or controversial interpretations that "
            "inject inter-annotator noise, the 100% consensus subset establishes an unambiguous "
            "gold standard where errors reflect genuine model limitations rather than human "
            "disagreement."
        ),
        (
            f"- **Split Protocol**: Deterministic stratified split with fixed seed `42` into "
            f"Train ({counts.get('train', 0):,} sentences), "
            f"Validation ({counts.get('val', 0):,} sentences) and "
            f"Test ({counts.get('test', 0):,} sentences). Train copies of validation and test "
            "sentences are removed from train (ADR-040). Split indices are archived in "
            "`data/benchmarks/financial_phrasebank/splits.json`."
        ),
        (
            "- **Class Distribution (AllAgree)**: Neutral: 1,391 (61.4%), Positive: 570 (25.2%), "
            "Negative: 303 (13.4%)."
        ),
        "",
        "### 2.2 Synthetic Development Set",
        "- **Description**: Synthetic, author-written, for pipeline testing only, not a benchmark.",
        (
            "- **Scope & Stratification**: 300 synthetic headlines author-written across 5 topics: "
            "`markets` (60), `tech` (60), `climate` (60), `politics` (60), and `world` (60)."
        ),
        (
            "- **Status**: Pipeline testing and test-suite fixture only. "
            "Not used as a scientific benchmark."
        ),
        "",
        "### 2.3 SEntFiN 1.0",
        (
            "- **Source Citation**: Sinha, A., Kedas, S., Kumar, R., & Malo, P. (2022). "
            "*SEntFiN 1.0: Entity-aware sentiment analysis for financial news*. JASIST, 73(9), "
            "1314-1335. https://doi.org/10.1002/asi.24634"
        ),
        (
            "- **License**: MIT, from SEntFiN's authors. The headlines are The Economic Times' "
            "text, from 2011 to 2015. The project relies on the authors' published release and "
            "collects nothing from The Economic Times' site (ADR-047)."
        ),
        (
            "- **Labels**: A label describes a company, not the headline; a regulator or "
            "government body is neutral by rule. A headline that names one company is in "
            "`single`, which is split into train, validation and test. One that names several "
            "is in `agree` when their labels are the same and in `mixed` when they differ; "
            "both are for testing only (ADR-046)."
        ),
        (
            "- **Counts**: in `docs/DATA_CARD.md`, generated from "
            "`data/benchmarks/sentfin/metadata.json`."
        ),
        "",
        "---",
        "",
        "## 3. Contamination Policy & Data Leakage Protocol",
        "",
        "> [!IMPORTANT]",
        (
            "> **Contamination Notice**: FinBERT (`ProsusAI/finbert`) was pre-trained "
            "and fine-tuned directly on the Financial PhraseBank training corpus. "
            "Evaluating FinBERT on Financial PhraseBank constitutes an **in-sample evaluation** "
            "and does not measure true generalization. In our reports, FinBERT is explicitly "
            "flagged as **Contaminated**, shown apart from the other models and left out "
            "of every comparison on the Financial PhraseBank. It is contaminated on the "
            "Financial PhraseBank only: on SEntFiN it takes part in the comparisons, and its "
            "drop from the PhraseBank to SEntFiN is not reported (ADR-049)."
        ),
        "",
        "---",
        "",
        "## 4. Evaluation Metrics & Statistical Methodology",
        "",
        "To account for class imbalance, models are evaluated on:",
        "1. **Accuracy**: Overall fraction of correct classifications across all classes.",
        (
            "2. **Macro-F1**: Unweighted arithmetic mean of F1 scores across `positive`, "
            "`neutral`, and `negative` classes, preventing majority-class dominance."
        ),
        "3. **Per-Class Precision, Recall, and F1**: Evaluating class-specific trade-offs.",
        (
            "4. **Bootstrap 95% Confidence Intervals for Macro-F1**: Calculated via non-parametric "
            "empirical percentile bootstrap ($B = 1,000$ resamples with replacement, fixed seed "
            "`42`). The 2.5th and 97.5th percentiles define the interval."
        ),
        "",
        "---",
        "",
        "## 5. Benchmark Performance Results",
        "",
        "### 5.1 Executive Performance Comparison",
        "",
    ]
    header = [
        "| Dataset | Model | Accuracy | Macro-F1 | 95% Bootstrap CI | Evaluation Status |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    lines.extend(header)

    contaminated: list[str] = []
    for ds_key, outputs in results_data.items():
        if ds_key not in ("financial_phrasebank", "in_domain"):
            continue
        for o in _in_model_order(outputs):
            m = o["metrics"]
            ds_name = dataset_title(ds_key, m["sample_size"])
            m_name = o["model_name"]
            c = o["contamination"]
            if m["sample_size"] == 0:
                continue

            acc_str = f"{m['accuracy'] * 100:.1f}%"
            f1_str = f"{m['macro_f1']:.3f}"
            ci_str = f"[{m['bootstrap_ci_macro_f1'][0]:.3f}, {m['bootstrap_ci_macro_f1'][1]:.3f}]"

            if c["is_contaminated"]:
                status_str = "⚠️ **Contaminated** (Trained on benchmark)"
            else:
                status_str = f"✅ {training_label(m_name)}"

            (contaminated if c["is_contaminated"] else lines).append(
                f"| {ds_name} | `{m_name}` | {acc_str} | {f1_str} | {ci_str} | {status_str} |"
            )
    if contaminated:
        lines.extend(["", CONTAMINATED_HEADING, "", *header, *contaminated])

    if "comparisons" in results_data:
        lines.extend(["", "#### Comparisons on the Financial PhraseBank Test Split", ""])
        lines.extend(render_comparisons_markdown(results_data["comparisons"]))

    lines.extend(render_not_run_markdown(results_data.get("not_run")))

    lines.extend(
        [
            "",
            "### 5.2 Detailed Per-Class Metrics and Confusion Matrices",
            "",
        ]
    )

    for ds_key, outputs in results_data.items():
        if ds_key not in ("financial_phrasebank", "in_domain", "sentfin_single_test"):
            continue
        sizes = [o["metrics"]["sample_size"] for o in outputs]
        ds_title = dataset_title(ds_key, max(sizes) if sizes else 0)
        lines.extend([f"#### Dataset: {ds_title}", ""])
        for o in _in_model_order(outputs):
            m = o["metrics"]
            m_name = o["model_name"]
            if m["sample_size"] == 0:
                continue

            lines.extend(
                [
                    f"##### Model: `{m_name}`",
                    "",
                    "| Class | Precision | Recall | F1-Score | Support |",
                    "| :--- | :---: | :---: | :---: | :---: |",
                ]
            )
            for c_name, c_vals in m["per_class"].items():
                lines.append(
                    f"| {c_name.capitalize()} | {c_vals['precision']:.3f} | "
                    f"{c_vals['recall']:.3f} | {c_vals['f1']:.3f} | {c_vals['support']} |"
                )

            cm = m["confusion_matrix"]
            lines.extend(
                [
                    "",
                    "**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):",
                    "",
                    "| True \\ Predicted | Positive | Neutral | Negative |",
                    "| :--- | :---: | :---: | :---: |",
                    (
                        f"| **Positive** | {cm['positive']['positive']} | "
                        f"{cm['positive']['neutral']} | {cm['positive']['negative']} |"
                    ),
                    (
                        f"| **Neutral** | {cm['neutral']['positive']} | "
                        f"{cm['neutral']['neutral']} | {cm['neutral']['negative']} |"
                    ),
                    (
                        f"| **Negative** | {cm['negative']['positive']} | "
                        f"{cm['negative']['neutral']} | {cm['negative']['negative']} |"
                    ),
                    "",
                ]
            )

    if training_summary and training_summary.get("validation_metrics"):
        lines.extend(
            [
                "### 5.3 Fine-Tuned DistilRoBERTa: Multi-Seed Training Variance",
                "",
                (
                    "To guard against cherry-picking a single stochastic checkpoint, "
                    "the fine-tuning pipeline trains across several random seeds using the "
                    "Hugging Face Trainer with validation checkpoint selection. We report "
                    r"sample mean ± standard deviation ($\mu \pm \sigma$) across all runs."
                ),
                "",
            ]
        )
        lines.extend(render_training_summary_markdown(training_summary, heading="####"))
        lines.append("")
    else:
        lines.extend(
            [
                (
                    "### 5.3 Fine-Tuned DistilRoBERTa: Multi-Seed Training Variance & "
                    "Domain Gap Analysis"
                ),
                "",
                (
                    "*No multi-seed training summary was found in "
                    "`reports/training/run_summary.json`.*"
                ),
                "",
            ]
        )

    table_one = domain_gap_table(results_data, name=lambda key: f"`{key}`")
    if table_one:
        lines.extend(
            [
                "### 5.4 Result Table 1: Financial PhraseBank and SEntFiN Single Test",
                "",
                *table_one,
                "",
                "#### Comparisons on SEntFiN Single Test",
                "",
                *sentfin_comparison_lines(results_data),
                "",
            ]
        )
    table_two = decision_table(results_data, name=lambda key: f"`{key}`")
    if table_two:
        lines.extend(
            [
                "### 5.5 Result Table 2: Headlines Whose Companies Have Different Labels",
                "",
                *table_two,
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## 6. Error Analysis: Taxonomy & Linguistic Failure Modes",
            "",
            (
                "Misclassifications are systematically mapped into 5 linguistic and domain "
                "failure modes:"
            ),
            (
                "1. **`neutral_reporting_of_negative_events`**: Objective journalistic "
                "coverage of accidents, crime, natural disasters, or legal disputes where the tone "
                "is neutral but models misclassify as negative due to tragic vocabulary."
            ),
            (
                "2. **`negation`**: Failure to properly invert valence when negating particles "
                "(*not*, *fails to*, *denies*, *despite*) govern the clause."
            ),
            (
                "3. **`domain_terms`**: Specialized industry terminology with double valence "
                "(*recall*, *cuts*, *yield*, *strike*, *rate hike*)."
            ),
            "4. **`sarcasm`**: Scare quotes, ironic juxtaposition, or cynical rhetorical framing.",
            (
                "5. **`mixed_sentiment`**: Multi-clause headlines balancing competing positive "
                "and negative news (*'revenue jumps but guidance cut'*)."
            ),
            "6. **`other`**: General vocabulary ambiguity or subtle semantic shifts.",
            "",
            "### 6.1 Distribution of Error Categories",
            "",
            (
                "| Dataset | Model | Total Errors | Negation | Domain Terms | Sarcasm | "
                "Mixed Sentiment | Neutral Reporting of Negative Events | Other |"
            ),
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for ds_key, outputs in results_data.items():
        if ds_key not in ("financial_phrasebank", "in_domain"):
            continue
        for o in _in_model_order(outputs):
            err = o["error_analysis"]
            ds_name = dataset_title(ds_key, o["metrics"]["sample_size"])
            if o["metrics"]["sample_size"] == 0:
                continue
            counts = err["category_counts"]
            lines.append(
                f"| {ds_name} | `{o['model_name']}` | {err['total_errors']} | "
                f"{counts.get('negation', 0)} | {counts.get('domain_terms', 0)} | "
                f"{counts.get('sarcasm', 0)} | {counts.get('mixed_sentiment', 0)} | "
                f"{counts.get('neutral_reporting_of_negative_events', 0)} | "
                f"{counts.get('other', 0)} |"
            )

    lines.extend(
        [
            "",
            "### 6.2 Sample Misclassified Headlines by Category",
            "",
        ]
    )

    for ds_key, outputs in results_data.items():
        if ds_key not in ("financial_phrasebank", "in_domain"):
            continue
        for o in _in_model_order(outputs):
            err = o["error_analysis"]
            ds_name = dataset_title(ds_key, o["metrics"]["sample_size"])
            m_name = o["model_name"]
            has_samples = any(err["samples_by_category"].values())
            if not has_samples:
                continue
            lines.append(f"#### Model: `{m_name}` on {ds_name}")
            for cat, samples in err["samples_by_category"].items():
                if not samples:
                    continue
                cat_title = cat.replace("_", " ").title()
                lines.append(f"\n- **Category: {cat_title}**")
                for s in samples[:3]:
                    lines.append(
                        f'  - *"{s["text"]}"*\n'
                        f"    Ground Truth: `{s['true_label']}` | "
                        f"Predicted: `{s['pred_label']}` (Score: {s['pred_score']:+.2f})"
                    )
            lines.append("")

    # Look for existing manual observations in existing_doc_content if available
    obs_text = "<!-- Annotator & engineer qualitative observations will be filled in by hand. -->"
    if existing_doc_content:
        b_mark = "<!-- BEGIN:manual:qualitative_observations -->"
        e_mark = "<!-- END:manual:qualitative_observations -->"
        if b_mark in existing_doc_content and e_mark in existing_doc_content:
            extracted = existing_doc_content.split(b_mark)[1].split(e_mark)[0].strip()
            if extracted:
                obs_text = extracted

    lines.extend(
        [
            "---",
            "",
            "## 7. Qualitative Observations (Annotator & Engineer Notes)",
            "",
            "<!-- BEGIN:manual:qualitative_observations -->",
            obs_text,
            "<!-- END:manual:qualitative_observations -->",
            "",
            "---",
            "",
            "## 8. Limitations & Threats to Validity",
            "",
            (
                "1. **Headline Brevity**: Headlines condense complex stories into 10–20 words, "
                "eliminating necessary body-copy context."
            ),
            (
                "2. **Domain Shift**: Models trained on social media text (tweets) carry priors "
                "for conversational emotion, slang, and exclamation that do not transfer cleanly "
                "to formal journalistic journalism."
            ),
            (
                "3. **Labels from SEntFiN's Authors**: The project has no headline labels of its "
                "own (ADR-047). SEntFiN labels a company, not the sentence, and labels regulators "
                "neutral by rule, so the drop from the PhraseBank to SEntFiN mixes two changes, "
                "new headlines and different labelling rules. The drop alone cannot separate them."
            ),
        ]
    )

    return "\n".join(lines)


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
        "--docs-path",
        default="docs/EVALUATION.md",
        help="Path to generate/update the evaluation markdown documentation.",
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
    docs_path = Path(args.docs_path)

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

    # 6. Read back json and generate docs/EVALUATION.md
    with json_path.open("r", encoding="utf-8") as f:
        results_data = json.load(f)

    existing_doc = docs_path.read_text(encoding="utf-8") if docs_path.exists() else None

    doc_content = build_evaluation_docs_markdown(
        results_data,
        training_summary=training_summary,
        existing_doc_content=existing_doc,
    )
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_text(doc_content, encoding="utf-8")
    print(f"Generated evaluation documentation with verified tables in: {docs_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
