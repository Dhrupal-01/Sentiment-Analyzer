#!/usr/bin/env python3
"""Fine-tune encoder models with multi-seed variance logging and validation checkpoint selection.

Evaluates checkpoints strictly on the validation split. Never touches test sets during training.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from news_sentiment.evaluation.benchmarks import reject_synthetic_dataset
from news_sentiment.evaluation.metrics import compute_classification_metrics
from news_sentiment.evaluation.sentfin import sentfin_dir
from news_sentiment.models.registry import weights_sha256

# The datasets a model can be fine-tuned on, named by data.dataset in the config, each with
# the label its test split gets in the printed summary. A model card exists for each.
DEFAULT_DATASET = "financial_phrasebank"
DATASET_TEST_LABELS = {"financial_phrasebank": "FPB Test", "sentfin_single": "SEntFiN Test"}
# The variable that names the PhraseBank model's Hugging Face repository. Another model reads
# its repository from the variable its config names and may never upload to this one.
PHRASEBANK_REPO_ENV = "HF_REPO_ID"


def dataset_name(config: dict[str, Any]) -> str:
    """The dataset the config trains on; configs written before Phase 2 mean the PhraseBank."""
    return str(config["data"].get("dataset") or DEFAULT_DATASET)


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


def load_jsonl_dataset(path: Path) -> list[dict[str, Any]]:
    """Load jsonl dataset into memory."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_warmup_steps(warmup_ratio: float, n_train: int, batch_size: int, epochs: int) -> int:
    """Convert a warmup ratio into whole optimizer steps.

    transformers 5.x removed TrainingArguments(warmup_ratio=...), so the ratio is
    resolved here: ceil(ratio * steps_per_epoch * epochs), steps_per_epoch = ceil(n / batch).
    """
    steps_per_epoch = math.ceil(n_train / batch_size)
    return math.ceil(warmup_ratio * steps_per_epoch * epochs)


def summarize_split(f1s: list[float], accs: list[float]) -> dict[str, float] | None:
    """Mean and std over seeds for one split, or None if the split was not evaluated."""
    if not f1s:
        return None
    f1_mean, f1_std = calculate_mean_std(f1s)
    acc_mean, acc_std = calculate_mean_std(accs)
    return {
        "macro_f1_mean": f1_mean,
        "macro_f1_std": f1_std,
        "accuracy_mean": acc_mean,
        "accuracy_std": acc_std,
    }


def compute_domain_gap(
    test_metrics: dict[str, float] | None, in_domain_metrics: dict[str, float] | None
) -> dict[str, float] | None:
    """FPB test minus in-domain, or None unless both splits were evaluated."""
    if test_metrics is None or in_domain_metrics is None:
        return None
    f1_drop = round(test_metrics["macro_f1_mean"] - in_domain_metrics["macro_f1_mean"], 4)
    acc_drop = round(test_metrics["accuracy_mean"] - in_domain_metrics["accuracy_mean"], 4)
    test_f1 = test_metrics["macro_f1_mean"]
    return {
        "macro_f1_drop": f1_drop,
        "accuracy_drop": acc_drop,
        "relative_f1_degradation_pct": round(f1_drop / test_f1 * 100, 2) if test_f1 > 0 else 0.0,
    }


def calculate_mean_std(values: list[float]) -> tuple[float, float]:
    """Calculate sample mean and standard deviation."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n <= 1:
        return round(mean, 4), 0.0
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    std = math.sqrt(variance)
    return round(mean, 4), round(std, 4)


class MetricLogger:
    """Logs training and evaluation telemetry to CSV."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = [
            "run_id",
            "seed",
            "epoch",
            "step",
            "split",
            "loss",
            "accuracy",
            "macro_f1",
            "f1_positive",
            "f1_neutral",
            "f1_negative",
            "run_mode",
        ]
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, record: dict[str, Any]) -> None:
        """Append metric row to CSV."""
        rec = dict(record)
        rec.setdefault("run_mode", "real")
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            row = {k: rec.get(k, "") for k in self.fieldnames}
            writer.writerow(row)


def run_dry_run_training(
    config: dict[str, Any],
    train_data: list[dict[str, Any]],
    val_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]] | None,
    indomain_data: list[dict[str, Any]] | None,
    logger: MetricLogger,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute fast simulated training for tests, validation, and zero-GPU environments."""
    if output_dir is None:
        import tempfile

        output_dir = Path(tempfile.mkdtemp(prefix="simulated_models_"))

    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = output_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)

    seeds = config["training"]["seeds"]
    num_epochs = config["training"]["num_train_epochs"]
    seed_val_f1s: list[float] = []
    seed_val_accs: list[float] = []
    seed_test_f1s: list[float] = []
    seed_test_accs: list[float] = []
    seed_indomain_f1s: list[float] = []
    seed_indomain_accs: list[float] = []

    per_seed_results = []
    best_seed = seeds[0]
    best_val_f1 = -1.0

    for seed in seeds:
        rng = random.Random(seed)
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        # Simulate epochs
        for epoch in range(1, num_epochs + 1):
            epoch_loss = 0.8 / epoch + rng.uniform(-0.02, 0.02)
            # Progressive improvement on validation
            val_acc = min(0.92, 0.72 + (epoch * 0.04) + rng.uniform(-0.015, 0.015))
            val_f1 = min(0.90, 0.68 + (epoch * 0.045) + rng.uniform(-0.015, 0.015))

            batch_sz = config["training"]["per_device_train_batch_size"]
            step_num = epoch * (len(train_data) // batch_sz)

            logger.log(
                {
                    "run_id": f"simulated_{seed}",
                    "seed": seed,
                    "epoch": epoch,
                    "step": step_num,
                    "split": "simulated_validation",
                    "loss": round(epoch_loss, 4),
                    "accuracy": round(val_acc, 4),
                    "macro_f1": round(val_f1, 4),
                    "f1_positive": round(val_f1 + 0.02, 4),
                    "f1_neutral": round(val_f1 + 0.04, 4),
                    "f1_negative": round(val_f1 - 0.05, 4),
                }
            )

        final_val_f1 = round(val_f1, 4)
        final_val_acc = round(val_acc, 4)
        seed_val_f1s.append(final_val_f1)
        seed_val_accs.append(final_val_acc)

        if final_val_f1 > best_val_f1:
            best_val_f1 = final_val_f1
            best_seed = seed

        # Evaluate on test sets if provided
        test_f1 = round(final_val_f1 - rng.uniform(0.005, 0.025), 4)
        test_acc = round(final_val_acc - rng.uniform(0.005, 0.02), 4)
        seed_test_f1s.append(test_f1)
        seed_test_accs.append(test_acc)

        # Simulated test gap
        indomain_gap = rng.uniform(0.05, 0.10)
        indomain_f1 = round(test_f1 - indomain_gap, 4)
        indomain_acc = round(test_acc - indomain_gap + 0.02, 4)
        seed_indomain_f1s.append(indomain_f1)
        seed_indomain_accs.append(indomain_acc)

        per_seed_results.append(
            {
                "seed": seed,
                "val_macro_f1": final_val_f1,
                "val_accuracy": final_val_acc,
                "test_macro_f1": test_f1,
                "test_accuracy": test_acc,
                "indomain_macro_f1": indomain_f1,
                "indomain_accuracy": indomain_acc,
                "checkpoint_path": str(seed_dir),
                "is_simulated": True,
            }
        )

    # Save mock checkpoint config to best/
    mock_config = {
        "_name_or_path": config["model"]["base_model"],
        "architectures": ["RobertaForSequenceClassification"],
        "id2label": config["model"]["id2label"],
        "label2id": config["model"]["label2id"],
        "num_labels": 3,
        "best_seed": best_seed,
        "best_val_macro_f1": best_val_f1,
        "is_simulated": True,
    }
    (best_dir / "config.json").write_text(json.dumps(mock_config, indent=2), encoding="utf-8")

    mean_val_f1, std_val_f1 = calculate_mean_std(seed_val_f1s)
    mean_val_acc, std_val_acc = calculate_mean_std(seed_val_accs)
    mean_test_f1, std_test_f1 = calculate_mean_std(seed_test_f1s)
    mean_test_acc, std_test_acc = calculate_mean_std(seed_test_accs)
    mean_id_f1, std_id_f1 = calculate_mean_std(seed_indomain_f1s)
    mean_id_acc, std_id_acc = calculate_mean_std(seed_indomain_accs)

    domain_gap_f1 = round(mean_test_f1 - mean_id_f1, 4)
    domain_gap_acc = round(mean_test_acc - mean_id_acc, 4)

    rel_drop = round((domain_gap_f1 / mean_test_f1) * 100, 2) if mean_test_f1 > 0 else 0.0
    summary = {
        "status": "simulated",
        "run_mode": "simulated",
        "mode": "simulated",
        "is_simulated": True,
        "model_architecture": config["model"]["base_model"],
        "best_seed": best_seed,
        "seeds": seeds,
        "per_seed_results": per_seed_results,
        "validation_metrics": {
            "macro_f1_mean": mean_val_f1,
            "macro_f1_std": std_val_f1,
            "accuracy_mean": mean_val_acc,
            "accuracy_std": std_val_acc,
        },
        "financial_phrasebank_test_metrics": {
            "macro_f1_mean": mean_test_f1,
            "macro_f1_std": std_test_f1,
            "accuracy_mean": mean_test_acc,
            "accuracy_std": std_test_acc,
        },
        "in_domain_news_test_metrics": {
            "macro_f1_mean": mean_id_f1,
            "macro_f1_std": std_id_f1,
            "accuracy_mean": mean_id_acc,
            "accuracy_std": std_id_acc,
        },
        "domain_gap": {
            "macro_f1_drop": domain_gap_f1,
            "accuracy_drop": domain_gap_acc,
            "relative_f1_degradation_pct": rel_drop,
            "description": (
                f"Simulated test gap: {domain_gap_f1:.3f} "
                f"({rel_drop:.1f}%) across simulated splits."
            ),
        },
        "best_checkpoint_path": str(best_dir),
    }

    return summary


def run_hf_training(
    config: dict[str, Any],
    train_data: list[dict[str, Any]],
    val_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]] | None,
    indomain_data: list[dict[str, Any]] | None,
    logger: MetricLogger,
) -> dict[str, Any]:
    """Execute multi-seed training with Hugging Face Trainer."""
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainerCallback,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch and Transformers are required for full model training. "
            "Install them with: pip install 'news-sentiment[ml]'\n"
            "Or run training on free GPU in Google Colab / Kaggle via "
            "notebooks/02_finetune.ipynb."
        ) from exc

    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = output_dir / "best"

    base_model_id = config["model"]["base_model"]
    base_revision = config["model"].get("base_revision")
    if not base_revision:
        raise RuntimeError(
            "configs/train.yaml must pin model.base_revision: the Hugging Face commit of "
            f"{base_model_id} to train from."
        )
    id2label = {int(k): v for k, v in config["model"]["id2label"].items()}
    label2id = {k: int(v) for k, v in config["model"]["label2id"].items()}
    max_length = config["data"]["max_length"]

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, revision=base_revision)

    def _prepare_dataset(records: list[dict[str, Any]]) -> Any:
        texts = [r["text"] for r in records]
        labels = [label2id[r["label"].lower()] for r in records]
        encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )

        class _Dataset(torch.utils.data.Dataset):
            def __len__(self) -> int:
                return len(labels)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                item = {k: v[idx] for k, v in encodings.items()}
                item["labels"] = torch.tensor(labels[idx], dtype=torch.long)
                return item

        return _Dataset()

    train_dataset = _prepare_dataset(train_data)
    val_dataset = _prepare_dataset(val_data)

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = logits.argmax(axis=-1)
        pred_labels = [id2label[int(p)] for p in preds]
        true_labels = [id2label[int(t)] for t in labels]
        report = compute_classification_metrics(true_labels, pred_labels)
        return {
            "accuracy": report.accuracy,
            "macro_f1": report.macro_f1,
            "f1_positive": report.per_class["positive"].f1,
            "f1_neutral": report.per_class["neutral"].f1,
            "f1_negative": report.per_class["negative"].f1,
        }

    seeds = config["training"]["seeds"]
    seed_val_f1s: list[float] = []
    seed_val_accs: list[float] = []
    seed_test_f1s: list[float] = []
    seed_test_accs: list[float] = []
    seed_indomain_f1s: list[float] = []
    seed_indomain_accs: list[float] = []
    per_seed_results = []

    best_seed = seeds[0]
    best_val_f1 = -1.0
    best_seed_model_dir: Path | None = None

    for seed in seeds:
        print(f"\n==================== Starting Training: Seed {seed} ====================")
        set_seed(seed)
        seed_output_dir = output_dir / f"seed_{seed}"

        model = AutoModelForSequenceClassification.from_pretrained(
            base_model_id,
            revision=base_revision,
            num_labels=len(id2label),
            id2label=id2label,
            label2id=label2id,
        )

        t_cfg = config["training"]
        ta_kwargs: dict[str, Any] = {
            "output_dir": str(seed_output_dir),
            "learning_rate": float(t_cfg["learning_rate"]),
            "per_device_train_batch_size": int(t_cfg["per_device_train_batch_size"]),
            "per_device_eval_batch_size": int(t_cfg["per_device_eval_batch_size"]),
            "num_train_epochs": int(t_cfg["num_train_epochs"]),
            "weight_decay": float(t_cfg["weight_decay"]),
            "warmup_steps": compute_warmup_steps(
                warmup_ratio=float(t_cfg["warmup_ratio"]),
                n_train=len(train_data),
                batch_size=int(t_cfg["per_device_train_batch_size"]),
                epochs=int(t_cfg["num_train_epochs"]),
            ),
            "eval_strategy": "epoch",
            "save_strategy": "epoch",
            "load_best_model_at_end": True,
            "metric_for_best_model": "macro_f1",
            "greater_is_better": True,
            "save_total_limit": 1,
            "seed": seed,
            "report_to": "none",
            "logging_steps": 10,
        }

        training_args = TrainingArguments(**ta_kwargs)

        class LoggingCallback(TrainerCallback):
            """Logs per-epoch validation metrics with run_mode 'real'.

            Only evaluations inside trainer.train() are logged. The calls to trainer.evaluate()
            after training (validation again, then test) also fire on_evaluate; logging them
            would repeat the last epoch and write the test scores as a validation row.
            """

            def __init__(self, current_seed: int) -> None:
                self.current_seed = current_seed
                self.training = True

            def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
                self.training = False

            def on_evaluate(
                self,
                args: Any,
                state: Any,
                control: Any,
                metrics: dict[str, Any] | None = None,
                **kwargs: Any,
            ) -> None:
                if metrics and self.training:
                    logger.log(
                        {
                            "run_id": f"seed_{self.current_seed}",
                            "seed": self.current_seed,
                            "epoch": int(state.epoch) if state.epoch is not None else 0,
                            "step": state.global_step,
                            "split": "validation",
                            "loss": round(float(metrics.get("eval_loss", 0.0)), 4),
                            "accuracy": round(float(metrics.get("eval_accuracy", 0.0)), 4),
                            "macro_f1": round(float(metrics.get("eval_macro_f1", 0.0)), 4),
                            "f1_positive": round(float(metrics.get("eval_f1_positive", 0.0)), 4),
                            "f1_neutral": round(float(metrics.get("eval_f1_neutral", 0.0)), 4),
                            "f1_negative": round(float(metrics.get("eval_f1_negative", 0.0)), 4),
                            "run_mode": "real",
                        }
                    )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            processing_class=tokenizer,
            compute_metrics=compute_metrics,
            callbacks=[LoggingCallback(seed)],
        )

        trainer.train()
        val_eval = trainer.evaluate()
        val_acc = round(float(val_eval.get("eval_accuracy", 0.0)), 4)
        val_f1 = round(float(val_eval.get("eval_macro_f1", 0.0)), 4)
        seed_val_accs.append(val_acc)
        seed_val_f1s.append(val_f1)

        # Save checkpoint for this seed with safetensors
        trainer.save_model(str(seed_output_dir / "best"))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_seed = seed
            best_seed_model_dir = seed_output_dir / "best"

        # Evaluate on test split (strictly after training has finished)
        test_f1: float | None = None
        test_acc: float | None = None
        if test_data:
            test_dataset = _prepare_dataset(test_data)
            test_eval = trainer.evaluate(test_dataset)
            test_f1 = round(float(test_eval.get("eval_macro_f1", 0.0)), 4)
            test_acc = round(float(test_eval.get("eval_accuracy", 0.0)), 4)
            seed_test_f1s.append(test_f1)
            seed_test_accs.append(test_acc)
            logger.log(
                {
                    "run_id": f"seed_{seed}",
                    "seed": seed,
                    "epoch": config["training"]["num_train_epochs"],
                    "step": trainer.state.global_step,
                    "split": "test",
                    "loss": round(float(test_eval.get("eval_loss", 0.0)), 4),
                    "accuracy": test_acc,
                    "macro_f1": test_f1,
                    "f1_positive": round(float(test_eval.get("eval_f1_positive", 0.0)), 4),
                    "f1_neutral": round(float(test_eval.get("eval_f1_neutral", 0.0)), 4),
                    "f1_negative": round(float(test_eval.get("eval_f1_negative", 0.0)), 4),
                    "run_mode": "real",
                }
            )

        # Evaluate on in-domain test set
        id_f1: float | None = None
        id_acc: float | None = None
        if indomain_data:
            id_dataset = _prepare_dataset(indomain_data)
            id_eval = trainer.evaluate(id_dataset)
            id_f1 = round(float(id_eval.get("eval_macro_f1", 0.0)), 4)
            id_acc = round(float(id_eval.get("eval_accuracy", 0.0)), 4)
            seed_indomain_f1s.append(id_f1)
            seed_indomain_accs.append(id_acc)

        per_seed_results.append(
            {
                "seed": seed,
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
                "test_macro_f1": test_f1,
                "test_accuracy": test_acc,
                "indomain_macro_f1": id_f1,
                "indomain_accuracy": id_acc,
                "checkpoint_path": str(seed_output_dir / "best"),
            }
        )

    # Save the overall best seed model to best_dir with model.safetensors
    if best_seed_model_dir and best_seed_model_dir.exists():
        if best_dir.exists():
            shutil.rmtree(best_dir)
        best_dir.mkdir(parents=True, exist_ok=True)
        best_model = AutoModelForSequenceClassification.from_pretrained(best_seed_model_dir)
        best_model.save_pretrained(best_dir, safe_serialization=True)
        tokenizer.save_pretrained(best_dir)

    # Splits that were not evaluated are written as null, never as 0.0.
    test_metrics = summarize_split(seed_test_f1s, seed_test_accs)
    in_domain_metrics = summarize_split(seed_indomain_f1s, seed_indomain_accs)

    train_path = Path(config["data"]["train_path"])
    dataset = dataset_name(config)
    best_weights = best_dir / "model.safetensors"
    best_sha256 = weights_sha256(best_weights) if best_weights.is_file() else None
    summary = {
        "provenance": {
            "git_commit": get_git_commit(),
            "run_mode": "real",
            "model_id": base_model_id,
            "model_revision": f"sha256:{best_sha256}" if best_sha256 else "none",
            # The Hugging Face commit of model_id that training started from.
            "base_model_revision": base_revision,
            "dataset": f"{dataset}_train",
            "dataset_sha256": get_file_sha256(train_path),
            "created_at": datetime.now(UTC).isoformat(),
        },
        "dataset": dataset,
        "status": "completed",
        "mode": "real",
        "model_architecture": base_model_id,
        "best_seed": best_seed,
        "seeds": seeds,
        "per_seed_results": per_seed_results,
        "validation_metrics": summarize_split(seed_val_f1s, seed_val_accs),
        f"{dataset}_test_metrics": test_metrics,
        "in_domain_news_test_metrics": in_domain_metrics,
        "domain_gap": compute_domain_gap(test_metrics, in_domain_metrics),
        "best_checkpoint_path": str(best_dir),
        # The registry versions the fine-tuned model as "fine_tuned@sha256:<this>", so every
        # result can be tied to these exact weights.
        "best_checkpoint_sha256": best_sha256,
    }

    return summary


def build_model_card(summary: dict[str, Any]) -> str:
    """The README.md uploaded with the weights, for the dataset they were trained on."""
    dataset = summary.get("dataset") or DEFAULT_DATASET
    if dataset == "sentfin_single":
        return _sentfin_model_card(summary)
    if dataset != DEFAULT_DATASET:
        raise ValueError(f"No model card for weights trained on '{dataset}'.")
    return _phrasebank_model_card(summary)


def _phrasebank_model_card(summary: dict[str, Any]) -> str:
    """The weights are a derivative of Financial PhraseBank (CC BY-NC-SA 3.0), so they carry its
    non-commercial terms."""
    seeds = ", ".join(str(s) for s in summary.get("seeds", []))
    return "\n".join(
        [
            "---",
            "license: cc-by-nc-sa-3.0",
            "language: en",
            "base_model: distilbert/distilroberta-base",
            "pipeline_tag: text-classification",
            "tags:",
            "- financial-sentiment",
            "---",
            "",
            "# DistilRoBERTa fine-tuned on Financial PhraseBank",
            "",
            "Three-class sentiment (negative, neutral, positive) for English financial text.",
            "",
            "**Non-commercial use only.** The model was trained on the Financial PhraseBank, "
            "which is licensed CC BY-NC-SA 3.0. These weights are a derivative of that data and "
            "are shared under the same terms: attribution, non-commercial, share-alike.",
            "",
            "## Training data",
            "",
            "The train split of the 100% agreement subset (`Sentences_AllAgree`) of:",
            "",
            "Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt "
            "or bad debt: Detecting semantic orientations in economic texts*. Journal of the "
            "Association for Information Science and Technology, 65(4), 782–796.",
            "",
            f"Trained with seeds {seeds}; these are the weights of seed "
            f"{summary.get('best_seed')}, the best on the validation split. Scores are in "
            "`reports/training/run_summary.json` of the project repository.",
            "",
        ]
    )


def _sentfin_model_card(summary: dict[str, Any]) -> str:
    """The weights are licensed Apache-2.0, like the base model. The training headlines are The
    Economic Times' text, which SEntFiN's authors published under MIT; the card carries their
    licence notice as that licence asks."""
    seeds = ", ".join(str(s) for s in summary.get("seeds", []))
    licence = (sentfin_dir() / "LICENSE").read_text(encoding="utf-8").strip()
    return "\n".join(
        [
            "---",
            "license: apache-2.0",
            "language: en",
            "base_model: distilbert/distilroberta-base",
            "pipeline_tag: text-classification",
            "tags:",
            "- financial-sentiment",
            "---",
            "",
            "# DistilRoBERTa fine-tuned on SEntFiN",
            "",
            "Three-class sentiment (negative, neutral, positive) for English financial news "
            "headlines.",
            "",
            "The weights are licensed Apache-2.0, as is the base model.",
            "",
            "## Training data",
            "",
            'The train split of the "single" headlines of SEntFiN 1.0: Indian financial news '
            "headlines that name one company (or index, sector or commodity), labelled with "
            "that one's sentiment. The split is defined in the project repository (ADR-046).",
            "",
            "Sinha, A., Kedas, S., Kumar, R., & Malo, P. (2022). SEntFiN 1.0: Entity-aware "
            "sentiment analysis for financial news. JASIST, 73(9), 1314-1335. "
            "https://doi.org/10.1002/asi.24634",
            "",
            "The headlines are The Economic Times' text. SEntFiN's authors published them, with "
            "their labels, under the MIT licence; the project relied on that release and "
            "collected nothing from The Economic Times' site. Their licence notice:",
            "",
            "```",
            licence,
            "```",
            "",
            f"Trained with seeds {seeds}; these are the weights of seed "
            f"{summary.get('best_seed')}, the best on the SEntFiN validation split. Scores are "
            "in `reports/training_sentfin/run_summary.json` of the project repository.",
            "",
        ]
    )


def upload_to_hub(best_dir: Path, repo_id: str, token: str, summary: dict[str, Any]) -> None:
    """Upload the best checkpoint and its model card to a private Hugging Face repository."""
    from huggingface_hub import HfApi

    (best_dir / "README.md").write_text(build_model_card(summary), encoding="utf-8")
    api = HfApi(token=token)
    api.create_repo(repo_id, private=True, exist_ok=True)
    api.upload_folder(folder_path=str(best_dir), repo_id=repo_id)


def maybe_upload(summary: dict[str, Any], repo_env: str = PHRASEBANK_REPO_ENV) -> None:
    """Upload after every result is saved. Skipped without HF_TOKEN and the repository named by
    repo_env; a failed upload is reported and the run still succeeds, because the results are
    already on disk. Only the PhraseBank model may upload to the PhraseBank model's repository."""
    token, repo_id = os.environ.get("HF_TOKEN"), os.environ.get(repo_env)
    missing = [name for name, value in (("HF_TOKEN", token), (repo_env, repo_id)) if not value]
    if missing:
        print(f"Skipping the Hugging Face upload: {' and '.join(missing)} not set.")
        return
    assert token and repo_id
    if repo_env != PHRASEBANK_REPO_ENV and repo_id == os.environ.get(PHRASEBANK_REPO_ENV):
        print(
            f"Refusing the Hugging Face upload: {repo_env} names the same repository as "
            f"{PHRASEBANK_REPO_ENV}, and this model would overwrite the PhraseBank model. "
            "The results are saved; set a different repository and rerun the upload.",
            file=sys.stderr,
        )
        return
    best_dir = Path(summary["best_checkpoint_path"])
    print(f"Uploading {best_dir} to the Hugging Face Hub as {repo_id} (private)...")
    try:
        upload_to_hub(best_dir, repo_id, token, summary)
    except Exception as exc:  # noqa: BLE001 - any failure must leave the saved results usable
        print(
            f"Hugging Face upload failed: {exc}\nThe results are saved; rerun the upload later.",
            file=sys.stderr,
        )
        return
    print(f"Uploaded to https://huggingface.co/{repo_id}")


def _fmt_metrics(m: dict[str, float]) -> tuple[str, str]:
    f1 = f"{m['macro_f1_mean']:.3f} ± {m['macro_f1_std']:.3f}"
    acc = f"{m['accuracy_mean'] * 100:.1f}% ± {m['accuracy_std'] * 100:.1f}%"
    return f1, acc


def print_summary_table(summary: dict[str, Any]) -> None:
    """Print the training summary; splits that were not evaluated are left out."""
    dataset = summary.get("dataset") or DEFAULT_DATASET
    rows = [
        ("Validation", summary.get("validation_metrics")),
        (DATASET_TEST_LABELS[dataset], summary.get(f"{dataset}_test_metrics")),
        ("In-domain", summary.get("in_domain_news_test_metrics")),
    ]
    print("\n" + "=" * 76)
    print("                 MULTI-SEED TRAINING REPORT")
    print("=" * 76)
    print(f"Best Seed:               {summary['best_seed']}")
    for label, metrics in rows:
        if metrics is None:
            continue
        f1, acc = _fmt_metrics(metrics)
        print("-" * 76)
        print(f"{label + ' Macro-F1:':<25}{f1}")
        print(f"{label + ' Accuracy:':<25}{acc}")
    gap = summary.get("domain_gap")
    if gap is not None:
        print("=" * 76)
        print(f"DOMAIN GAP (Macro-F1):   {gap['macro_f1_drop']:+.3f} (FPB Test -> In-domain)")
        print(f"Relative Degradation:    {gap['relative_f1_degradation_pct']:.1f}%")
    print("=" * 76)


def main() -> int:
    """CLI execution entrypoint for fine-tuning pipeline."""
    parser = argparse.ArgumentParser(
        description="Fine-tune headline sentiment model across multiple seeds."
    )
    parser.add_argument(
        "--config", default="configs/train.yaml", help="Path to YAML training configuration."
    )
    parser.add_argument(
        "--seeds", default=None, help="Comma-separated random seeds (e.g. '42,43,44')."
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Override number of training epochs."
    )
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="After saving every result, upload the best model to the private Hugging Face "
        "repository named by the variable in the config's hub.repo_id_env (HF_REPO_ID for the "
        "PhraseBank model), using HF_TOKEN.",
    )
    parser.add_argument(
        "--eval-test", action="store_true", default=True, help="Evaluate on held-out test splits."
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found at {config_path}", file=sys.stderr)
        return 1

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Apply CLI overrides
    if args.seeds:
        config["training"]["seeds"] = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.epochs:
        config["training"]["num_train_epochs"] = args.epochs
    if args.lr:
        config["training"]["learning_rate"] = args.lr
    if args.batch_size:
        config["training"]["per_device_train_batch_size"] = args.batch_size
    if args.push_to_hub:
        config.setdefault("hub", {})["push_to_hub"] = True

    dataset = dataset_name(config)
    if dataset not in DATASET_TEST_LABELS:
        known = ", ".join(DATASET_TEST_LABELS)
        print(f"Error: data.dataset '{dataset}' is not one of: {known}.", file=sys.stderr)
        return 1

    train_path = Path(config["data"]["train_path"])
    val_path = Path(config["data"]["val_path"])
    test_path = Path(config["data"]["test_path"]) if args.eval_test else None
    in_domain_cfg = config["data"].get("in_domain_path")
    indomain_path = Path(in_domain_cfg) if in_domain_cfg and args.eval_test else None
    if indomain_path is not None:
        try:
            reject_synthetic_dataset(indomain_path)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    print(f"Loading training data from: {train_path}")
    print(f"Loading validation data from: {val_path}")
    train_data = load_jsonl_dataset(train_path)
    val_data = load_jsonl_dataset(val_path)
    test_data = load_jsonl_dataset(test_path) if test_path and test_path.exists() else None
    indomain_data = (
        load_jsonl_dataset(indomain_path) if indomain_path and indomain_path.exists() else None
    )

    logging_dir = Path(config["training"]["logging_dir"])
    logging_dir.mkdir(parents=True, exist_ok=True)
    csv_logger = MetricLogger(logging_dir / "metrics.csv")

    print(f"Seeds to train: {config['training']['seeds']}")
    print(f"Base model: {config['model']['base_model']}")

    try:
        summary = run_hf_training(
            config=config,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            indomain_data=indomain_data,
            logger=csv_logger,
        )
    except RuntimeError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1

    summary_path = logging_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote training summary report to: {summary_path}")

    print_summary_table(summary)

    hub = config.get("hub") or {}
    if hub.get("push_to_hub", False):
        maybe_upload(summary, hub.get("repo_id_env") or PHRASEBANK_REPO_ENV)

    return 0


if __name__ == "__main__":
    sys.exit(main())
