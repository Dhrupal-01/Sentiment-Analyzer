#!/usr/bin/env python3
"""Execute explainability evaluations: Faithfulness (AOPC) on benchmark datasets."""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select

from news_sentiment.evaluation.benchmarks import NOT_REQUESTED_REASON, redact_local_paths
from news_sentiment.explain import (
    compute_faithfulness_curves,
    explain_detailed,
)
from news_sentiment.models.base import SentimentModel
from news_sentiment.models.registry import get_model, list_models
from news_sentiment.storage.database import get_db_session, init_db
from news_sentiment.storage.models import Article


def get_git_commit() -> str:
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


def get_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    if not path.exists():
        return "unknown"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read jsonl file into memory."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def check_method_real_support(
    model_name: str, model: SentimentModel, method: str
) -> tuple[bool, str]:
    """Verify that a model x method combination can run real explainability."""
    if method == "occlusion":
        return True, "Supported"

    if method == "integrated_gradients":
        get_pipe = getattr(model, "_get_pipeline", None)
        pipe = get_pipe() if get_pipe is not None else getattr(model, "_pipeline", None)
        if pipe is None:
            return (
                False,
                f"Model '{model_name}' has no PyTorch pipeline/embeddings for Captum",
            )
        try:
            import captum  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            return (
                False,
                "Captum and PyTorch are required (pip install 'news-sentiment[ml,explain]')",
            )
        return True, "Supported"

    if method == "shap":
        get_pipe = getattr(model, "_get_pipeline", None)
        pipe = get_pipe() if get_pipe is not None else getattr(model, "_pipeline", None)
        if pipe is None:
            return (
                False,
                f"Model '{model_name}' has no transformer pipeline for SHAP Text Explainer",
            )
        try:
            import shap  # noqa: F401
        except ImportError:
            return (
                False,
                "shap library is required (pip install 'news-sentiment[explain]')",
            )
        return True, "Supported"

    return False, f"Unknown method '{method}'"


def run_faithfulness_benchmarks(
    models: dict[str, SentimentModel],
    methods: list[str],
    benchmark_samples: list[dict[str, Any]],
    max_steps: int = 5,
    random_samples: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute deletion/insertion curve evaluation across all model x method pairs."""
    results: dict[str, Any] = {
        "metadata": {
            "num_samples": len(benchmark_samples),
            "max_steps": max_steps,
            "random_samples": random_samples,
            "seed": seed,
        },
        "models": {},
        "not_run": {},
    }

    total_evals = len(models) * len(methods) * len(benchmark_samples)
    print(f"\n[Faithfulness] Running up to {total_evals} evaluations...")

    for model_name, model in models.items():
        results["models"][model_name] = {}
        for method in methods:
            is_supported, reason = check_method_real_support(model_name, model, method)
            if not is_supported:
                print(f"  -> Skipping {model_name} with method '{method}': {reason}")
                results["not_run"][f"{model_name}:{method}"] = reason
                continue

            print(f"  -> Evaluating {model_name} with real method: {method}...")
            attr_type = "exact" if method == "occlusion" else "approximation"
            is_exact = method == "occlusion"
            if method == "occlusion":
                approx_details = "Exact leave-one-out sequence perturbation"
            elif method == "integrated_gradients":
                approx_details = "Captum Layer Integrated Gradients, 50 steps, word embeddings"
            else:
                approx_details = "Permutation Shapley values, one player per word"

            del_aopcs: list[float] = []
            rand_del_aopcs: list[float] = []
            gains: list[float] = []
            ins_aopcs: list[float] = []
            rand_ins_aopcs: list[float] = []
            del_curves_acc: list[list[float]] = [[] for _ in range(max_steps)]
            ins_curves_acc: list[list[float]] = [[] for _ in range(max_steps)]

            for sample in benchmark_samples:
                text = sample["text"]
                exp = explain_detailed(text=text, model=model, method=method, use_cache=False)
                if exp.is_approximation and method != "occlusion":
                    raise RuntimeError(
                        f"Explanation for {model_name} ({method}) returned surrogate fallback."
                    )

                res = compute_faithfulness_curves(
                    text=text,
                    attributions=exp.attributions,
                    model=model,
                    max_steps=max_steps,
                    random_samples=random_samples,
                    seed=seed,
                )

                del_aopcs.append(res.deletion_curve.aopc)
                rand_del_aopcs.append(res.random_deletion_aopc)
                gains.append(res.deletion_aopc_gain)
                ins_aopcs.append(res.insertion_curve.aopc)
                rand_ins_aopcs.append(res.random_insertion_aopc)

                for step_idx, score in enumerate(res.deletion_curve.step_scores):
                    if step_idx < max_steps:
                        del_curves_acc[step_idx].append(score)
                for step_idx, score in enumerate(res.insertion_curve.step_scores):
                    if step_idx < max_steps:
                        ins_curves_acc[step_idx].append(score)

            num_s = len(benchmark_samples)
            mean_del_aopc = round(sum(del_aopcs) / num_s, 4) if num_s else 0.0
            mean_rand_del = round(sum(rand_del_aopcs) / num_s, 4) if num_s else 0.0
            mean_gain = round(sum(gains) / num_s, 4) if num_s else 0.0
            mean_ins_aopc = round(sum(ins_aopcs) / num_s, 4) if num_s else 0.0
            mean_rand_ins = round(sum(rand_ins_aopcs) / num_s, 4) if num_s else 0.0
            pos_gains = sum(1 for g in gains if g > 0.0)
            pct_faithful = round((pos_gains / num_s) * 100, 1) if num_s else 0.0

            avg_del_curve = [
                round(sum(steps) / len(steps), 4) if steps else 0.0 for steps in del_curves_acc
            ]
            avg_ins_curve = [
                round(sum(steps) / len(steps), 4) if steps else 0.0 for steps in ins_curves_acc
            ]

            results["models"][model_name][method] = {
                "attribution_type": attr_type,
                "is_exact": is_exact,
                "is_approximation": not is_exact,
                "approximation_details": approx_details,
                "deletion_aopc": mean_del_aopc,
                "random_deletion_aopc": mean_rand_del,
                "deletion_aopc_gain": mean_gain,
                "insertion_aopc": mean_ins_aopc,
                "random_insertion_aopc": mean_rand_ins,
                "pct_faithful": pct_faithful,
                "avg_deletion_curve": avg_del_curve,
                "avg_insertion_curve": avg_ins_curve,
            }

    return results


def run_database_caching_exercise(models: dict[str, SentimentModel]) -> int:
    """Exercise database caching of explanations on ingested articles."""
    init_db()
    with get_db_session() as session:
        articles = list(session.scalars(select(Article).limit(10)).all())
        if not articles:
            return 0
        cached_count = 0
        for art in articles:
            for _m_name, model in models.items():
                for method in ["occlusion", "integrated_gradients", "shap"]:
                    explain_detailed(
                        text=art.title,
                        model=model,
                        method=method,
                        article_id=art.id,
                        session=session,
                        use_cache=True,
                    )
                    cached_count += 1
        return cached_count


# Published under "Case Study" as a real sentence, so it is copied verbatim from the Financial
# PhraseBank test split (id 3). Never add a headline that is not in a real dataset.
CASE_STUDIES: list[dict[str, str]] = [
    {
        "title": "Financial Earnings Growth (Financial PhraseBank test id 3)",
        "text": (
            "Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period "
            "in 2007 representing 7.7 % of net sales ."
        ),
    },
]


def run_case_studies(models: dict[str, SentimentModel]) -> list[dict[str, Any]]:
    """Explain each case-study sentence with every model that ran."""
    studies: list[dict[str, Any]] = []
    for c in CASE_STUDIES:
        text = c["text"]
        study_rows: list[dict[str, Any]] = []
        for m_name, model in models.items():
            for method in ["occlusion"]:
                exp = explain_detailed(text=text, model=model, method=method, use_cache=False)
                sorted_attrs = sorted(exp.attributions, key=lambda a: abs(a.weight), reverse=True)
                top_3 = [(a.token, round(a.weight, 3)) for a in sorted_attrs[:3]]
                study_rows.append(
                    {
                        "model": m_name,
                        "method": method,
                        "score": round(exp.prediction_score, 3),
                        "top_attrs": top_3,
                    }
                )
        studies.append({"title": c["title"], "text": text, "rows": study_rows})

    return studies


def build_explainability_docs_markdown(
    faith_data: dict[str, Any],
    not_run: dict[str, str],
    case_studies: list[dict[str, Any]],
) -> str:
    """Generate docs/EXPLAINABILITY.md with strictly verified results tables and case studies."""
    lines: list[str] = [
        "# Explainability and Faithfulness Evaluation",
        "",
        "> **Empirical Integrity Mandate**: All numerical tables in this document are",
        "> automatically generated from `reports/explainability/` artifacts by",
        "> `scripts/faithfulness.py`. No metrics are manually entered.",
        "",
        "---",
        "",
        "## 1. Executive Summary & Research Question",
        "",
        "In sentiment analysis of financial and general news headlines, black-box predictions are",
        "insufficient for high-stakes operational workflows. Understanding **why** a model",
        "assigned a specific score requires feature attribution methods that are **faithful**",
        "(accurately reflecting the model's internal decision logic).",
        "",
        "This evaluation framework addresses the central research question:",
        "**Faithfulness**: Do attribution weights reflect what genuinely drives predictions,",
        "or do they fail perturbation tests when tokens are deleted or inserted?",
        "",
        "---",
        "",
        "## 2. Unified Explanation Interface",
        "",
        "All models and methods adhere to the unified explainability interface:",
        "",
        "```python",
        "explain(text: str, model: SentimentModel, method: str) -> list[TokenAttribution]",
        "```",
        "",
        "Where each `TokenAttribution(token: str, weight: float)` provides a continuous signed",
        "weight in `[-1.0, 1.0]`:",
        "- **Positive weight ($w_i > 0$)**: The token drives the model toward a positive score.",
        "- **Negative weight ($w_i < 0$)**: The token drives the model toward a negative score.",
        "- **Zero weight ($w_i = 0$)**: The token has negligible impact on the model's output.",
        "",
        "---",
        "",
        "## 3. Implemented Explainers & Mathematical Formulations",
        "",
        "### 3.1 Leave-One-Out Occlusion Explainer",
        "- **Formula**: For a text sequence $T = (t_1, \\dots, t_N)$, the occlusion weight is:",
        "  $$w_i = S(T) - S(T \\setminus \\{t_i\\})$$",
        "  where $S(\\cdot) \\in [-1.0, 1.0]$ is the model's continuous prediction score.",
        "- **Negation Dynamics**: Under leave-one-out occlusion, negation contexts are handled",
        '  correctly. For example, in the phrase `"not good"` ($S = -0.3412$ in VADER):',
        '  - Without `"not"`, the text becomes `"good"` ($S = +0.4404$), yielding',
        "    $w_{\\text{not}} = -0.3412 - (+0.4404) = -0.7816$.",
        '  - Without `"good"`, the text becomes `"not"` ($S = 0.0$), yielding',
        "    $w_{\\text{good}} = -0.3412 - 0.0 = -0.3412$.",
        '  - The negative score is correctly attributed to `"not"` as the inversion operator,',
        '    and `"good"` is **not** presented as positive.',
        "",
        "### 3.2 Integrated Gradients (`captum`)",
        "- **Formula**: Approximates the path integral of gradients along the straight line from a",
        "  baseline embedding $x'$ to input $x$:",
        "  $$\\text{IG}_i(x) = (x_i - x'_i) \\times \\int_{0}^{1} "
        "\\frac{\\partial F(x' + \\alpha (x - x'))}{\\partial x_i} d\\alpha$$",
        "- Implemented via Captum's `LayerIntegratedGradients` on the word embeddings",
        "  (`get_input_embeddings()`), with a `<pad>` baseline that keeps special tokens",
        "  unchanged. Tokenizer pieces are mapped onto words by character offsets.",
        "- Without Captum, a fast tokenizer or a Hugging Face model, the explainer falls back",
        "  to leave-one-out occlusion and labels the result `is_approximation: true`.",
        "",
        "### 3.3 SHAP (`shap`)",
        "- **Formula**: Shapley values with one player per word, so that",
        "  $$\\sum_{i=1}^{N} \\phi_i = S(T) - S(\\emptyset)$$",
        "- Implemented with `shap.explainers.Permutation` over a binary word mask (all-zero",
        "  background, fixed seed); the sum above holds exactly. Without shap, the explainer",
        "  falls back to leave-one-out occlusion and labels the result `is_approximation: true`.",
        "",
        "---",
        "",
        "## 4. Faithfulness Evaluation: Deletion and Insertion Curves (AOPC)",
        "",
        "### 4.1 Methodology & Metric Definition",
        "To test whether attribution weights reflect actual model mechanisms:",
        "- **Deletion Curve**: Progressively delete top-$k$ tokens ($k=1..5$) ranked by $|w_i|$;",
        "  record the score degradation $\\Delta_k = |S_{\\text{full}} - S_{-k}|$.",
        "- **Area Over the Perturbation Curve (AOPC)**:",
        "  $$\\text{AOPC} = \\frac{1}{K} \\sum_{k=1}^{K} |S(T) - S(T^{(k)})|$$",
        "- **Random-Token Baseline**: Average deletion AOPC across 10 random permutations.",
        "- **Faithfulness Gain ($\\Delta_{\\text{AOPC}}$)**: $\\text{AOPC}_{\\text{method}} - "
        "\\text{AOPC}_{\\text{random}}$. Positive gain confirms faithfulness.",
        "",
        "### 4.2 Benchmark Results Table (Financial PhraseBank Test Split)",
        "",
        "| Model | Method | Nature | Del AOPC | Rand AOPC | Gain | Ins AOPC | Faithful (%) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m_name, methods_dict in faith_data.get("models", {}).items():
        for method_name, m_vals in methods_dict.items():
            nature = m_vals.get("attribution_type", "exact").title()
            del_aopc = f"{m_vals['deletion_aopc']:.4f}"
            rand_del = f"{m_vals['random_deletion_aopc']:.4f}"
            gain = f"{m_vals['deletion_aopc_gain']:+.4f}"
            ins_aopc = f"{m_vals['insertion_aopc']:.4f}"
            pct = f"{m_vals['pct_faithful']:.1f}%"
            lines.append(
                f"| `{m_name}` | `{method_name}` | {nature} | {del_aopc} | {rand_del} | "
                f"**{gain}** | {ins_aopc} | {pct} |"
            )

    if not_run:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 5. Planned Evaluations (Not Yet Run)",
                "",
            ]
        )
        for m_name, reason in not_run.items():
            lines.append(f"- **`{m_name}`**: Planned, not yet run ({reason}).")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Case Study with Token Attributions",
            "",
            "Explained by every model in this run. The sentence is copied verbatim from the",
            "Financial PhraseBank test split.",
            "",
        ]
    )

    for cs in case_studies:
        lines.extend(
            [
                f"### Case Study: {cs['title']}",
                f'> Headline: *"{cs["text"]}"*',
                "",
                "| Model | Method | Predicted Score | Top Attributions (Token: Weight) |",
                "| :--- | :--- | :---: | :--- |",
            ]
        )
        for row in cs["rows"]:
            attrs_str = ", ".join(f"`{t}`: {w:+.3f}" for t, w in row["top_attrs"])
            lines.append(
                f"| `{row['model']}` | `{row['method']}` | {row['score']:+.3f} | {attrs_str} |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 7. Database Explanation Caching",
            "",
            "Explanations are cached in SQLite / PostgreSQL via `article_explanations`:",
            "- **Unique Constraint**: `(article_id, model_name, model_version, method)`",
            "- **Stored Data**: Token attributions serialized with exact float weights.",
            "- **Cache Invalidation**: Immutable by default; version changes store new rows.",
        ]
    )

    return "\n".join(lines)


def main() -> int:
    """CLI execution entrypoint for faithfulness evaluations."""
    parser = argparse.ArgumentParser(description="Evaluate explainability faithfulness.")
    parser.add_argument(
        "--models",
        default="vader",
        help="Comma-separated model names (default: vader).",
    )
    parser.add_argument(
        "--methods",
        default="occlusion",
        help="Attribution methods to evaluate (default: occlusion).",
    )
    parser.add_argument(
        "--fpb-test",
        default="data/benchmarks/financial_phrasebank/test.jsonl",
        help="Path to FPB test split.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=60,
        help="Number of benchmark samples (0 for all).",
    )
    parser.add_argument("--max-steps", type=int, default=5, help="Max perturbation steps.")
    parser.add_argument("--random-samples", type=int, default=10, help="Random permutations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", default="reports/explainability", help="Output directory.")
    parser.add_argument("--docs-path", default="docs/EXPLAINABILITY.md", help="Docs file path.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    docs_path = Path(args.docs_path)

    # 1. Initialize models
    print("Initializing sentiment models for explainability...")
    req_models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    eval_models, skipped_models = ensure_models_available(req_models)
    if not eval_models:
        print("Error: No requested models available for evaluation.", file=sys.stderr)
        return 1

    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]

    # 2. Load dataset
    fpb_path = Path(args.fpb_test)
    fpb_samples = load_jsonl(fpb_path)
    if args.sample_size > 0 and len(fpb_samples) > args.sample_size:
        fpb_samples = fpb_samples[: args.sample_size]

    # 3. Faithfulness (AOPC)
    faith_results = run_faithfulness_benchmarks(
        models=eval_models,
        methods=methods,
        benchmark_samples=fpb_samples,
        max_steps=args.max_steps,
        random_samples=args.random_samples,
        seed=args.seed,
    )

    # Provenance block
    faith_results["provenance"] = {
        "git_commit": get_git_commit(),
        "run_mode": "real",
        "model_id": ",".join(eval_models.keys()),
        "model_revision": ",".join(m.version for m in eval_models.values()),
        "dataset": "financial_phrasebank_test",
        "dataset_sha256": get_file_sha256(fpb_path),
        "created_at": datetime.now(UTC).isoformat(),
    }
    # Merge skipped models and methods into not_run
    not_run_all = dict(skipped_models)
    not_run_all.update(faith_results.get("not_run", {}))
    faith_results["not_run"] = not_run_all

    # 4. Case study. Saved with the results, so its numbers in the docs come from reports/.
    case_studies = run_case_studies(eval_models)
    faith_results["case_studies"] = case_studies

    faith_path = output_dir / "faithfulness_results.json"
    faith_path.write_text(json.dumps(faith_results, indent=2), encoding="utf-8")
    print(f"Saved faithfulness results to: {faith_path}")

    # 5. Database Caching Exercise
    cached_n = run_database_caching_exercise(eval_models)
    print(f"Exercised database explanation caching ({cached_n} entries saved/verified).")

    # 6. Generate Documentation
    doc_markdown = build_explainability_docs_markdown(
        faith_data=faith_results,
        not_run=skipped_models,
        case_studies=case_studies,
    )
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_text(doc_markdown, encoding="utf-8")
    print(f"Generated explainability documentation in: {docs_path}")

    report_md_path = output_dir / "explainability_report.md"
    report_md_path.write_text(doc_markdown, encoding="utf-8")
    print(f"Saved explainability report to: {report_md_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
