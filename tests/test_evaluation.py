"""Tests for evaluation metrics, contamination checks, error analysis, and benchmark runner."""

import tempfile
from pathlib import Path

import pytest

from news_sentiment.evaluation.benchmarks import (
    BenchmarkItem,
    ensure_financial_phrasebank,
    load_benchmark_split,
)
from news_sentiment.evaluation.contamination import check_contamination
from news_sentiment.evaluation.error_analysis import (
    analyze_model_errors,
    categorize_misclassification,
)
from news_sentiment.evaluation.metrics import (
    compute_bootstrap_macro_f1_ci,
    compute_classification_metrics,
    compute_confusion_matrix,
)
from news_sentiment.evaluation.runner import BenchmarkRunner
from news_sentiment.models.base import Prediction, SentimentModel


class MockEvalModel(SentimentModel):
    """Deterministic mock model for evaluation testing."""

    def __init__(self, name: str = "mock_model", fixed_pred: str = "positive") -> None:
        self._name = name
        self.fixed_pred = fixed_pred

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return "1.0.0-test"

    def predict(self, texts: list[str]) -> list[Prediction]:
        return [
            Prediction(
                label=self.fixed_pred,  # type: ignore[arg-type]
                score=0.75,
                probabilities={"positive": 0.75, "neutral": 0.15, "negative": 0.10},
            )
            for _ in texts
        ]


# ---------------------------------------------------------------------------
# Contamination Checks
# ---------------------------------------------------------------------------


def test_contamination_detection() -> None:
    """Verify that FinBERT is flagged on Financial PhraseBank, while other models are not."""
    # FinBERT should be flagged
    status_finbert = check_contamination("finbert", "financial_phrasebank")
    assert status_finbert.is_contaminated is True
    assert status_finbert.reason is not None
    assert "fine-tuned directly" in status_finbert.reason

    # VADER should not be contaminated
    status_vader = check_contamination("vader", "financial_phrasebank")
    assert status_vader.is_contaminated is False
    assert status_vader.reason is None

    # RoBERTa should not be contaminated on Financial PhraseBank
    status_roberta = check_contamination("roberta", "financial_phrasebank")
    assert status_roberta.is_contaminated is False

    # In-domain dataset has no model contamination
    status_indomain = check_contamination("finbert", "in_domain")
    assert status_indomain.is_contaminated is False


# ---------------------------------------------------------------------------
# Metrics & Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------


def test_classification_metrics_empty() -> None:
    """Verify empty input handling in classification metrics."""
    res = compute_classification_metrics([], [])
    assert res.sample_size == 0
    assert res.accuracy == 0.0
    assert res.macro_f1 == 0.0
    assert res.bootstrap_ci_macro_f1 == (0.0, 0.0)


def test_classification_metrics_perfect() -> None:
    """Verify metrics on perfect 100% agreement predictions."""
    y = ["positive", "neutral", "negative"] * 10
    res = compute_classification_metrics(y, y, n_bootstrap=200, seed=42)

    assert res.sample_size == 30
    assert res.accuracy == 1.0
    assert res.macro_f1 == 1.0
    assert res.per_class["positive"].precision == 1.0
    assert res.per_class["positive"].recall == 1.0
    assert res.per_class["positive"].f1 == 1.0
    assert res.bootstrap_ci_macro_f1 == (1.0, 1.0)


def test_classification_metrics_partial() -> None:
    """Verify accuracy, macro-F1, and confusion matrix calculation."""
    y_true = ["positive", "neutral", "negative", "neutral"]
    y_pred = ["positive", "positive", "negative", "neutral"]

    res = compute_classification_metrics(y_true, y_pred, n_bootstrap=100, seed=42)
    # 3 correct out of 4 = 75% accuracy
    assert res.accuracy == 0.75
    assert 0.0 < res.macro_f1 < 1.0

    # Check confusion matrix
    cm = res.confusion_matrix
    assert cm["positive"]["positive"] == 1
    assert cm["neutral"]["positive"] == 1
    assert cm["neutral"]["neutral"] == 1
    assert cm["negative"]["negative"] == 1


def test_bootstrap_macro_f1_ci_ordering() -> None:
    """Verify that bootstrap confidence intervals satisfy low <= high."""
    y_true = ["positive", "neutral", "negative"] * 10
    y_pred = ["positive", "negative", "neutral"] * 10

    low, high = compute_bootstrap_macro_f1_ci(
        y_true=y_true,
        y_pred=y_pred,
        classes=["positive", "neutral", "negative"],
        n_bootstrap=100,
        seed=42,
    )
    assert 0.0 <= low <= high <= 1.0


def test_confusion_matrix_structure() -> None:
    """Verify confusion matrix counts."""
    matrix = compute_confusion_matrix(
        y_true=["positive", "neutral"],
        y_pred=["negative", "neutral"],
    )
    assert matrix["positive"]["negative"] == 1
    assert matrix["neutral"]["neutral"] == 1
    assert matrix["positive"]["positive"] == 0


# ---------------------------------------------------------------------------
# Error Analysis & Taxonomy Categorization
# ---------------------------------------------------------------------------


def test_error_taxonomy_categorization() -> None:
    """Verify categorization of misclassifications into the 5 failure modes."""
    # 1. Neutral reporting of negative event
    cat1 = categorize_misclassification(
        text="Earthquake of magnitude 5.8 recorded off coast; police investigate reports",
        true_label="neutral",
        pred_label="negative",
    )
    assert cat1 == "neutral_reporting_of_negative_events"

    # 2. Negation
    cat2 = categorize_misclassification(
        text="Company fails to achieve revenue targets despite strong sales",
        true_label="negative",
        pred_label="positive",
    )
    assert cat2 == "negation"

    # 3. Mixed sentiment
    cat3 = categorize_misclassification(
        text="Quarterly revenue jumps 25% but operating margins compress sharply",
        true_label="negative",
        pred_label="positive",
    )
    assert cat3 == "mixed_sentiment"

    # 4. Domain terms
    cat4 = categorize_misclassification(
        text="Automaker announces global recall of 400,000 hybrid vehicles",
        true_label="negative",
        pred_label="positive",
    )
    assert cat4 == "domain_terms"

    # 5. Sarcasm / scare quotes
    cat5 = categorize_misclassification(
        text="Investors celebrate 'historic' deal that yields minimal gains",
        true_label="negative",
        pred_label="positive",
    )
    assert cat5 == "sarcasm"

    # 6. Other
    cat6 = categorize_misclassification(
        text="A brief sentence with standard vocabulary.",
        true_label="neutral",
        pred_label="positive",
    )
    assert cat6 == "other"


def test_analyze_model_errors_aggregation() -> None:
    """Verify error aggregation and representative sampling."""
    texts = [
        "Company fails to deliver quarterly guidance",
        "Automaker announces recall of vehicles",
        "Routine meeting concludes as expected",
    ]
    y_true = ["negative", "negative", "neutral"]
    y_pred = ["positive", "positive", "neutral"]  # 2 errors, 1 correct
    scores = [0.8, 0.7, 0.0]

    result = analyze_model_errors(texts, y_true, y_pred, scores, model_name="test_model")
    assert result.total_samples == 3
    assert result.total_errors == 2
    assert result.category_counts["negation"] == 1
    assert result.category_counts["domain_terms"] == 1

    # Check sampled headline
    samples = result.samples_by_category["negation"]
    assert len(samples) == 1
    assert samples[0].text == texts[0]
    assert samples[0].true_label == "negative"
    assert samples[0].pred_label == "positive"


# ---------------------------------------------------------------------------
# Benchmark Runner & Datasets
# ---------------------------------------------------------------------------


def test_benchmark_runner_flow() -> None:
    """Verify BenchmarkRunner execution, report saving, and markdown generation."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = BenchmarkRunner(output_dir=Path(tmp_dir))
        model = MockEvalModel("mock_eval", fixed_pred="positive")

        test_items = [
            BenchmarkItem(id=1, text="Great growth and surging profits", label="positive"),
            BenchmarkItem(id=2, text="Terrible bankruptcy and massive losses", label="negative"),
        ]

        # Evaluate on test items
        output = runner.evaluate_model_on_dataset(
            model=model,
            dataset_name="custom_dataset",
            items=test_items,
        )

        assert output.model_name == "mock_eval"
        assert output.metrics.sample_size == 2
        assert output.metrics.accuracy == 0.5  # 1 out of 2 matched
        assert output.error_analysis.total_errors == 1

        # Test report saving
        results = {"custom_dataset": [output]}
        json_file, md_file = runner.save_reports(results)
        assert json_file.exists()
        assert md_file.exists()
        md_text = md_file.read_text(encoding="utf-8")
        assert "Model Evaluation and Benchmark Report" in md_text
        assert "mock_eval" in md_text


def test_financial_phrasebank_loader_splits() -> None:
    """Verify deterministic splits and loading of Financial PhraseBank."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        splits = ensure_financial_phrasebank(dest_dir=Path(tmp_dir), seed=42)
        assert splits["train"].exists()
        assert splits["val"].exists()
        assert splits["test"].exists()

        train_items = load_benchmark_split(splits["train"])
        val_items = load_benchmark_split(splits["val"])
        test_items = load_benchmark_split(splits["test"])

        # 2,264 sentences, less the two train copies of validation and test sentences.
        assert len(train_items) + len(val_items) + len(test_items) == 2262

        # Verify no overlapping IDs across splits
        train_ids = {it.id for it in train_items}
        val_ids = {it.id for it in val_items}
        test_ids = {it.id for it in test_items}

        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)


def test_benchmark_runner_full_suite() -> None:
    """Verify BenchmarkRunner with training summary, empty datasets, and all evaluations."""
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = BenchmarkRunner(output_dir=Path(tmp_dir))
        model = MockEvalModel("mock_eval", fixed_pred="positive")

        # 1. Empty items handling
        empty_out = runner.evaluate_model_on_dataset(model, "empty_ds", [])
        assert empty_out.metrics.sample_size == 0
        assert empty_out.error_analysis.total_errors == 0

        # 2. Reference file loading
        ref_file = Path(tmp_dir) / "ref.jsonl"
        ref_file.write_text(
            '{"id": 1, "text": "Stock surge", "label": "positive"}\n',
            encoding="utf-8",
        )
        items = runner.load_in_domain_dataset(reference_file=ref_file)
        assert len(items) == 1
        assert items[0].text == "Stock surge"

        # 3. run_all_evaluations
        with patch.object(runner, "load_financial_phrasebank_test", return_value=items):
            evals = runner.run_all_evaluations(models=[model], in_domain_items=items)
            assert "financial_phrasebank" in evals
            assert "in_domain" in evals

        # 4. save_reports with full training summary
        train_summary = {
            "validation_metrics": {
                "accuracy_mean": 0.88,
                "accuracy_std": 0.01,
                "macro_f1_mean": 0.86,
                "macro_f1_std": 0.005,
            },
            "financial_phrasebank_test_metrics": {
                "accuracy_mean": 0.86,
                "accuracy_std": 0.01,
                "macro_f1_mean": 0.85,
                "macro_f1_std": 0.002,
            },
            "in_domain_news_test_metrics": {
                "accuracy_mean": 0.74,
                "accuracy_std": 0.01,
                "macro_f1_mean": 0.71,
                "macro_f1_std": 0.006,
            },
            "domain_gap": {
                "macro_f1_drop": 0.14,
                "accuracy_drop": 0.12,
                "relative_f1_degradation_pct": 16.5,
            },
            "per_seed_results": [
                {
                    "seed": 42,
                    "val_accuracy": 0.87,
                    "val_macro_f1": 0.86,
                    "test_accuracy": 0.86,
                    "test_macro_f1": 0.85,
                    "indomain_accuracy": 0.73,
                    "indomain_macro_f1": 0.70,
                }
            ],
        }
        json_path, md_path = runner.save_reports(evals, training_summary=train_summary)
        assert json_path.exists()
        assert md_path.exists()
        md_text = md_path.read_text(encoding="utf-8")
        assert "Multi-Seed Reproducibility" in md_text
        assert "Seed `42`" in md_text


def test_redact_local_paths_removes_home_and_repo_directories() -> None:
    from pathlib import Path

    from news_sentiment.evaluation.benchmarks import redact_local_paths

    repo = Path.cwd().resolve()
    assert redact_local_paths(f"missing in '{repo}/models/fine_tuned/best'") == (
        "missing in 'models/fine_tuned/best'"
    )
    assert redact_local_paths(f"cache at {Path.home()}/.cache/hf") == "cache at ~/.cache/hf"
    assert redact_local_paths("at /home/alice/x and /Users/bob/y") == "at ~/x and ~/y"
    assert redact_local_paths("at C:\\Users\\carol\\z") == "at ~\\z"


def test_phrasebank_split_drops_train_copies_of_evaluation_sentences(tmp_path: Path) -> None:
    """A sentence in validation or test must not also be in train; only train loses it."""
    import json

    splits = ensure_financial_phrasebank(dest_dir=tmp_path, seed=42)
    train, val, test = (load_benchmark_split(splits[k]) for k in ("train", "val", "test"))
    repo = Path("data/benchmarks/financial_phrasebank")

    assert (len(train), len(val), len(test)) == (1582, 338, 342)
    assert splits["test"].read_bytes() == (repo / "test.jsonl").read_bytes()
    assert splits["val"].read_bytes() == (repo / "val.jsonl").read_bytes()
    train_texts = {it.text for it in train}
    assert not train_texts & {it.text for it in val + test}

    record = json.loads((tmp_path / "splits.json").read_text())
    assert record["removed_from_train"] == [
        {"id": 625, "duplicate_of": {"split": "val", "id": 626}},
        {"id": 1026, "duplicate_of": {"split": "test", "id": 1027}},
    ]
    assert 625 not in record["splits"]["train"] and 1026 not in record["splits"]["train"]
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["split_counts"] == {"train": 1582, "val": 338, "test": 342}


def test_phrasebank_split_reports_near_duplicates(tmp_path: Path) -> None:
    """Near-duplicates (same words once numbers, case and punctuation are ignored) are reported."""
    import json

    from news_sentiment.evaluation.benchmarks import near_duplicate_key

    assert near_duplicate_key("EUR 109mn , up") == near_duplicate_key("EUR 91.6 mn, Up")
    assert near_duplicate_key("profit rose") != near_duplicate_key("profit fell")

    ensure_financial_phrasebank(dest_dir=tmp_path, seed=42)
    near = json.loads((tmp_path / "splits.json").read_text())["near_duplicates"]

    assert len(near["test_train"]) == 3
    assert len(near["val_train"]) == 6
    assert near["val_test"] == [{"val": 163, "test": [165]}]
    assert {"test": 165, "train": [66, 160, 162, 168]} in near["test_train"]


def _phrasebank_like_labels() -> list[str]:
    return ["neutral"] * 60 + ["positive"] * 25 + ["negative"] * 15


def test_paired_bootstrap_of_identical_models_is_exactly_zero() -> None:
    from news_sentiment.evaluation.metrics import paired_bootstrap_macro_f1_difference

    y_true = _phrasebank_like_labels()
    y_pred = ["neutral"] * 50 + ["positive"] * 35 + ["negative"] * 15

    result = paired_bootstrap_macro_f1_difference(y_true, y_pred, list(y_pred))

    assert result.difference == 0.0
    assert (result.ci_low, result.ci_high) == (0.0, 0.0)
    assert result.n_resamples == 10_000
    assert result.seed == 42
    assert result.confidence_level == 0.95


def test_paired_bootstrap_shows_an_obviously_better_model() -> None:
    from news_sentiment.evaluation.metrics import (
        compute_classification_metrics,
        paired_bootstrap_macro_f1_difference,
    )

    y_true = _phrasebank_like_labels()
    perfect = list(y_true)
    always_neutral = ["neutral"] * len(y_true)

    better = paired_bootstrap_macro_f1_difference(y_true, perfect, always_neutral)
    worse = paired_bootstrap_macro_f1_difference(y_true, always_neutral, perfect)

    f1_a = compute_classification_metrics(y_true, perfect).macro_f1
    f1_b = compute_classification_metrics(y_true, always_neutral).macro_f1
    assert better.macro_f1_a == f1_a
    assert better.macro_f1_b == f1_b
    assert better.difference == round(f1_a - f1_b, 4)
    assert 0 < better.ci_low <= better.difference <= better.ci_high
    assert worse.difference == -better.difference
    assert worse.ci_high < 0


def test_paired_bootstrap_resamples_the_same_rows_for_both_models() -> None:
    """Paired: one model's errors on a resample move with the other's, so the interval of
    a near-identical pair is far narrower than either model's own interval."""
    from news_sentiment.evaluation.metrics import (
        compute_bootstrap_macro_f1_ci,
        paired_bootstrap_macro_f1_difference,
    )

    y_true = _phrasebank_like_labels()
    y_a = ["neutral"] * 50 + ["positive"] * 35 + ["negative"] * 15
    y_b = list(y_a)
    y_b[0] = "positive"  # one sentence differs

    paired = paired_bootstrap_macro_f1_difference(y_true, y_a, y_b, n_resamples=2000)
    low, high = compute_bootstrap_macro_f1_ci(y_true, y_a, ["positive", "neutral", "negative"])

    assert paired.ci_high - paired.ci_low < (high - low) / 4
    assert paired == paired_bootstrap_macro_f1_difference(y_true, y_a, y_b, n_resamples=2000)


def test_paired_bootstrap_rejects_predictions_for_different_rows() -> None:
    from news_sentiment.evaluation.metrics import paired_bootstrap_macro_f1_difference

    with pytest.raises(ValueError, match="same test rows"):
        paired_bootstrap_macro_f1_difference(["neutral"] * 3, ["neutral"] * 3, ["neutral"] * 2)


# ---------------------------------------------------------------------------
# Scores without the test sentences that are near-duplicates of train sentences
# ---------------------------------------------------------------------------


def test_near_duplicate_test_ids_come_from_splits_json() -> None:
    import json

    from news_sentiment.evaluation.benchmarks import near_duplicate_test_ids, phrasebank_dir

    splits = json.loads((phrasebank_dir() / "splits.json").read_text(encoding="utf-8"))
    expected = sorted(entry["test"] for entry in splits["near_duplicates"]["test_train"])

    assert expected
    assert near_duplicate_test_ids() == expected


def test_near_duplicate_test_ids_are_empty_without_a_split(tmp_path: Path) -> None:
    from news_sentiment.evaluation.benchmarks import near_duplicate_test_ids

    assert near_duplicate_test_ids(tmp_path) == []


def _four_row_output() -> object:
    runner = BenchmarkRunner(output_dir=Path(tempfile.mkdtemp()))
    items = [
        BenchmarkItem(id=1, text="a", label="positive"),
        BenchmarkItem(id=2, text="b", label="negative"),
        BenchmarkItem(id=3, text="c", label="positive"),
        BenchmarkItem(id=4, text="d", label="negative"),
    ]
    return runner.evaluate_model_on_dataset(
        MockEvalModel("mock_eval", fixed_pred="positive"), "financial_phrasebank", items
    )


def test_scores_without_items_drop_only_the_named_rows() -> None:
    from news_sentiment.evaluation.runner import scores_without_items

    scores = scores_without_items(_four_row_output(), [2, 99])  # type: ignore[arg-type]
    expected = compute_classification_metrics(
        ["positive", "positive", "negative"], ["positive", "positive", "positive"]
    )

    assert scores["excluded_item_ids"] == [2]
    assert scores["sample_size"] == 3
    assert scores["accuracy"] == expected.accuracy
    assert scores["macro_f1"] == expected.macro_f1
    assert scores["bootstrap_ci_macro_f1"] == list(expected.bootstrap_ci_macro_f1)


def test_save_reports_writes_scores_without_test_near_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import news_sentiment.evaluation.runner as runner_module

    monkeypatch.setattr(runner_module, "near_duplicate_test_ids", lambda: [2])
    runner = BenchmarkRunner(output_dir=tmp_path)
    json_path, _ = runner.save_reports({"financial_phrasebank": [_four_row_output()]})  # type: ignore[list-item]

    section = json.loads(json_path.read_text(encoding="utf-8"))["without_near_duplicates"]
    assert section["excluded_item_ids"] == [2]
    assert section["models"]["mock_eval"]["sample_size"] == 3
