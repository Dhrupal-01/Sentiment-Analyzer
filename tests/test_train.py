"""Tests for fine-tuning configuration, training pipeline, multi-seed math, and registry."""

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from scripts.train import (
    MetricLogger,
    calculate_mean_std,
    compute_warmup_steps,
    load_jsonl_dataset,
    run_dry_run_training,
)

from news_sentiment.models.registry import get_model_domain, list_models
from news_sentiment.models.transformer import HFTransformerModel


def test_train_config_structure() -> None:
    """Verify that configs/train.yaml conforms to expected schema and hyperparameters."""
    config_path = Path("configs/train.yaml")
    assert config_path.exists(), "configs/train.yaml must exist."

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Model specs
    assert config["model"]["base_model"] == "distilbert/distilroberta-base"
    assert config["model"]["base_revision"] == "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"
    assert config["model"]["num_labels"] == 3
    assert config["model"]["id2label"] == {0: "negative", 1: "neutral", 2: "positive"}
    assert config["model"]["label2id"] == {"negative": 0, "neutral": 1, "positive": 2}

    # Data paths
    assert Path(config["data"]["train_path"]).exists()
    assert Path(config["data"]["val_path"]).exists()
    assert Path(config["data"]["test_path"]).exists()
    assert config["data"]["in_domain_path"] is None

    # Training parameters
    training_cfg = config["training"]
    assert training_cfg["learning_rate"] == 2.0e-5
    assert training_cfg["num_train_epochs"] == 4
    assert training_cfg["per_device_train_batch_size"] == 16
    assert training_cfg["metric_for_best_model"] == "macro_f1"
    assert training_cfg["load_best_model_at_end"] is True
    assert training_cfg["seeds"] == [42, 43, 44]


def _config(name: str) -> dict[str, Any]:
    with Path("configs", name).open(encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)
    return config


def test_the_sentfin_config_changes_only_the_data_the_folders_and_the_repo() -> None:
    """Same base model, revision and hyperparameters as the PhraseBank run (ADR-049)."""
    phrasebank, sentfin = _config("train.yaml"), _config("train_sentfin.yaml")

    assert sentfin["model"] == phrasebank["model"]
    folders = ("output_dir", "logging_dir")
    same = {k: v for k, v in sentfin["training"].items() if k not in folders}
    assert same == {k: v for k, v in phrasebank["training"].items() if k not in folders}
    assert sentfin["data"]["max_length"] == phrasebank["data"]["max_length"]
    assert sentfin["data"]["in_domain_path"] is None


def test_the_sentfin_config_trains_on_sentfin_single_and_picks_its_seed_on_validation() -> None:
    data = _config("train_sentfin.yaml")["data"]

    assert data["dataset"] == "sentfin_single"
    assert data["train_path"] == "data/benchmarks/sentfin/train.jsonl"
    assert data["val_path"] == "data/benchmarks/sentfin/val.jsonl"
    assert data["test_path"] == "data/benchmarks/sentfin/test.jsonl"
    assert all(Path(data[k]).is_file() for k in ("train_path", "val_path", "test_path"))


def test_the_sentfin_model_never_overwrites_the_phrasebank_model() -> None:
    """Its own weights folder, reports folder and Hub repository variable."""
    phrasebank, sentfin = _config("train.yaml"), _config("train_sentfin.yaml")

    assert sentfin["training"]["output_dir"] == "models/fine_tuned_sentfin"
    assert sentfin["training"]["logging_dir"] == "reports/training_sentfin"
    assert sentfin["hub"] == {"push_to_hub": False, "repo_id_env": "HF_SENTFIN_REPO_ID"}
    for key in ("output_dir", "logging_dir"):
        assert sentfin["training"][key] != phrasebank["training"][key]
    ignored = Path(".gitignore").read_text(encoding="utf-8").splitlines()
    assert "models/fine_tuned_sentfin/" in ignored


def test_calculate_mean_std() -> None:
    """Test sample mean and standard deviation statistical calculations."""
    # Empty
    assert calculate_mean_std([]) == (0.0, 0.0)

    # Single value
    assert calculate_mean_std([0.85]) == (0.85, 0.0)

    # Identical values
    assert calculate_mean_std([0.80, 0.80, 0.80]) == (0.80, 0.0)

    # Varied values: [1.0, 2.0, 3.0] -> mean 2.0, sample std 1.0
    mean, std = calculate_mean_std([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert std == 1.0

    # Rounded floats
    mean, std = calculate_mean_std([0.854, 0.862, 0.858])
    assert mean == 0.858
    assert std == 0.004


def test_load_jsonl_dataset(tmp_path: Path) -> None:
    """Test JSONL dataset loader and error handling."""
    dummy_file = tmp_path / "sample.jsonl"
    dummy_file.write_text(
        '{"id": "1", "text": "First", "label": "positive"}\n'
        '{"id": "2", "text": "Second", "label": "neutral"}\n',
        encoding="utf-8",
    )

    records = load_jsonl_dataset(dummy_file)
    assert len(records) == 2
    assert records[0]["text"] == "First"
    assert records[1]["label"] == "neutral"

    # Non-existent file
    with pytest.raises(FileNotFoundError):
        load_jsonl_dataset(tmp_path / "non_existent.jsonl")


def test_metric_logger(tmp_path: Path) -> None:
    """Test metric logger CSV writing and appending."""
    csv_file = tmp_path / "metrics.csv"
    logger = MetricLogger(csv_file)

    logger.log(
        {
            "run_id": "seed_42",
            "seed": 42,
            "epoch": 1,
            "step": 50,
            "split": "validation",
            "loss": 0.42,
            "accuracy": 0.85,
            "macro_f1": 0.83,
        }
    )

    assert csv_file.exists()
    lines = csv_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    assert "run_id,seed,epoch" in lines[0]
    assert "seed_42,42,1,50,validation,0.42,0.85,0.83" in lines[1]


def test_run_dry_run_training(tmp_path: Path) -> None:
    """Test end-to-end simulated training pipeline and summary metrics."""
    out_dir = tmp_path / "models"
    log_dir = tmp_path / "reports"
    csv_file = log_dir / "metrics.csv"

    config: dict[str, Any] = {
        "model": {
            "base_model": "distilbert/distilroberta-base",
            "id2label": {0: "negative", 1: "neutral", 2: "positive"},
            "label2id": {"negative": 0, "neutral": 1, "positive": 2},
        },
        "training": {
            "output_dir": str(out_dir),
            "logging_dir": str(log_dir),
            "num_train_epochs": 2,
            "per_device_train_batch_size": 4,
            "seeds": [42, 43],
        },
    }

    train_data = [{"text": f"text {i}", "label": "neutral"} for i in range(12)]
    val_data = [{"text": f"val {i}", "label": "positive"} for i in range(6)]
    test_data = [{"text": f"test {i}", "label": "negative"} for i in range(6)]
    indomain_data = [{"text": f"id {i}", "label": "positive"} for i in range(6)]

    logger = MetricLogger(csv_file)
    summary = run_dry_run_training(
        config=config,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        indomain_data=indomain_data,
        logger=logger,
        output_dir=out_dir,
    )

    assert summary["status"] == "simulated"
    assert summary["mode"] == "simulated"
    assert summary["seeds"] == [42, 43]
    assert len(summary["per_seed_results"]) == 2

    # Validation and test metrics computed
    assert summary["validation_metrics"]["macro_f1_mean"] > 0.70
    assert summary["financial_phrasebank_test_metrics"]["macro_f1_mean"] > 0.70
    assert summary["in_domain_news_test_metrics"]["macro_f1_mean"] > 0.50

    # Domain gap quantified
    gap = summary["domain_gap"]
    assert gap["macro_f1_drop"] > 0.05
    assert gap["relative_f1_degradation_pct"] > 5.0
    assert "Simulated test gap" in gap["description"]

    # Mock checkpoint config saved to best/
    best_config = out_dir / "best" / "config.json"
    assert best_config.exists()
    cfg_obj = json.loads(best_config.read_text(encoding="utf-8"))
    assert cfg_obj["num_labels"] == 3


def test_fine_tuned_model_registry() -> None:
    """Verify fine_tuned model discovery and metadata in the model registry."""
    registered = list_models()
    assert "fine_tuned" in registered

    domain_doc = get_model_domain("fine_tuned")
    assert "Financial PhraseBank" in domain_doc
    assert "DistilRoBERTa" in domain_doc


def test_fine_tuned_model_inference_mock(tmp_path: Path) -> None:
    """Verify fine-tuned model inference with simulated pipeline factory."""

    def mock_factory(model_id: str, revision: str) -> Any:
        def _pipe(texts: list[str]) -> list[list[dict[str, Any]]]:
            return [
                [
                    {"label": "LABEL_2", "score": 0.88},  # positive
                    {"label": "LABEL_1", "score": 0.08},  # neutral
                    {"label": "LABEL_0", "score": 0.04},  # negative
                ]
                for _ in texts
            ]

        return _pipe

    model = HFTransformerModel(
        model_id=str(tmp_path),
        name="fine_tuned",
        pipeline_factory=mock_factory,
        label_mapping={
            "LABEL_0": "negative",
            "LABEL_1": "neutral",
            "LABEL_2": "positive",
        },
    )

    preds = model.predict(["Corporate earnings jump 25%"])
    assert len(preds) == 1
    p = preds[0]
    assert p.label == "positive"
    assert round(p.score, 2) == 0.84  # 0.88 - 0.04
    assert p.probabilities["positive"] == 0.88


def test_run_hf_training_on_tiny_local_model(tmp_path: Path) -> None:
    """The real Trainer path must run on every supported transformers version (4.57 to 5.x)."""
    from scripts.train import run_hf_training

    from tests.tiny_roberta import (
        build_tiny_roberta,
        load_phrasebank_train,
        require_ml_stack,
        tiny_train_config,
    )

    require_ml_stack()
    base_dir = build_tiny_roberta(tmp_path / "tiny_base")
    config = tiny_train_config(base_dir, tmp_path)
    records = load_phrasebank_train()

    summary = run_hf_training(
        config=config,
        train_data=records[:64],
        val_data=records[64:96],
        test_data=None,
        indomain_data=None,
        logger=MetricLogger(tmp_path / "metrics.csv"),
    )

    best_dir = Path(config["training"]["output_dir"]) / "best"
    assert summary["status"] == "completed"
    assert (best_dir / "model.safetensors").is_file()
    assert (best_dir / "tokenizer.json").is_file()
    weights_hash = hashlib.sha256((best_dir / "model.safetensors").read_bytes()).hexdigest()
    assert summary["best_checkpoint_sha256"] == weights_hash
    assert summary["provenance"]["model_revision"] == f"sha256:{weights_hash}"


def test_run_hf_training_loads_the_pinned_base_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The base model and tokenizer load at the pinned revision, and the summary records it."""
    import transformers
    from scripts.train import run_hf_training

    from tests.tiny_roberta import (
        build_tiny_roberta,
        load_phrasebank_train,
        require_ml_stack,
        tiny_train_config,
    )

    require_ml_stack()
    base_dir = build_tiny_roberta(tmp_path / "tiny_base")
    config = tiny_train_config(base_dir, tmp_path)
    pinned = config["model"]["base_revision"]
    records = load_phrasebank_train()

    seen: list[tuple[str, Any]] = []
    for cls_name in ("AutoTokenizer", "AutoModelForSequenceClassification"):
        cls = getattr(transformers, cls_name)
        original = cls.from_pretrained

        def spy(path: Any, *args: Any, _name: str = cls_name, _orig: Any = original, **kw: Any):
            if str(path) == str(base_dir):
                seen.append((_name, kw.get("revision")))
            return _orig(path, *args, **kw)

        monkeypatch.setattr(cls, "from_pretrained", spy)

    summary = run_hf_training(
        config=config,
        train_data=records[:64],
        val_data=records[64:96],
        test_data=None,
        indomain_data=None,
        logger=MetricLogger(tmp_path / "metrics.csv"),
    )

    assert ("AutoTokenizer", pinned) in seen
    assert ("AutoModelForSequenceClassification", pinned) in seen
    assert all(revision == pinned for _, revision in seen)
    assert summary["provenance"]["base_model_revision"] == pinned


def test_run_hf_training_refuses_an_unpinned_base_model(tmp_path: Path) -> None:
    from scripts.train import run_hf_training

    from tests.tiny_roberta import require_ml_stack, tiny_train_config

    require_ml_stack()
    config = tiny_train_config(tmp_path / "unused", tmp_path)
    del config["model"]["base_revision"]

    with pytest.raises(RuntimeError, match="base_revision"):
        run_hf_training(
            config=config,
            train_data=[],
            val_data=[],
            test_data=None,
            indomain_data=None,
            logger=MetricLogger(tmp_path / "metrics.csv"),
        )


@pytest.fixture(scope="module")
def tiny_two_epoch_metrics(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The metrics.csv rows of a 2-epoch tiny run that is also scored on a test split."""
    from scripts.train import run_hf_training

    from tests.tiny_roberta import (
        build_tiny_roberta,
        load_phrasebank_train,
        require_ml_stack,
        tiny_train_config,
    )

    require_ml_stack()
    tmp_path = tmp_path_factory.mktemp("two_epochs")
    config = tiny_train_config(build_tiny_roberta(tmp_path / "tiny_base"), tmp_path)
    config["training"]["num_train_epochs"] = 2
    records = load_phrasebank_train()
    csv_path = tmp_path / "metrics.csv"

    run_hf_training(
        config=config,
        train_data=records[:64],
        val_data=records[64:96],
        # Mostly negative, unlike the all-positive validation slice, so the scores differ.
        test_data=records[-32:],
        indomain_data=None,
        logger=MetricLogger(csv_path),
    )

    with csv_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_metrics_csv_never_labels_test_scores_as_validation(
    tiny_two_epoch_metrics: list[dict[str, str]],
) -> None:
    """The test evaluation after training is one `test` row, never also a `validation` row."""
    splits = [row["split"] for row in tiny_two_epoch_metrics]
    assert splits.count("test") == 1
    assert splits.count("validation") == 2  # one per epoch, nothing more

    test_row = next(r for r in tiny_two_epoch_metrics if r["split"] == "test")
    scores = ("loss", "accuracy", "macro_f1", "f1_positive", "f1_neutral", "f1_negative")
    for row in tiny_two_epoch_metrics:
        if row["split"] == "validation":
            assert [row[k] for k in scores] != [test_row[k] for k in scores]


def test_metrics_csv_logs_the_last_epoch_once(
    tiny_two_epoch_metrics: list[dict[str, str]],
) -> None:
    """The validation run after training repeats the last epoch, so it is not logged again."""
    epochs = [
        (row["seed"], row["epoch"])
        for row in tiny_two_epoch_metrics
        if row["split"] == "validation"
    ]
    assert epochs == [("42", "1"), ("42", "2")]


def test_compute_warmup_steps() -> None:
    """warmup_steps = ceil(ratio * ceil(n_train / batch) * epochs)."""
    # 1582 PhraseBank train rows, batch 16 -> 99 steps/epoch; 4 epochs -> 396; 10% -> 39.6 -> 40
    assert compute_warmup_steps(0.1, n_train=1582, batch_size=16, epochs=4) == 40
    # Partial last batch counts as a step: ceil(64 / 16) = 4, ceil(65 / 16) = 5
    assert compute_warmup_steps(0.5, n_train=65, batch_size=16, epochs=1) == 3
    assert compute_warmup_steps(0.0, n_train=64, batch_size=16, epochs=3) == 0


# --------------------------------------------------------------------------------------
# Upload to the Hugging Face Hub: after every result is saved, never instead of it
# --------------------------------------------------------------------------------------


def _run_main_with_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    upload: Any,
    env: dict[str, str],
    repo_id_env: str | None = None,
) -> tuple[int, Path]:
    import sys

    import scripts.train as train

    with Path("configs/train.yaml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["training"]["logging_dir"] = str(tmp_path / "logs")
    if repo_id_env is not None:
        config["hub"]["repo_id_env"] = repo_id_env
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    best_dir = tmp_path / "best"
    best_dir.mkdir()
    summary = {
        "best_seed": 42,
        "seeds": [42, 43, 44],
        "validation_metrics": None,
        "financial_phrasebank_test_metrics": None,
        "in_domain_news_test_metrics": None,
        "domain_gap": None,
        "best_checkpoint_path": str(best_dir),
    }

    monkeypatch.setattr(train, "run_hf_training", lambda **kw: dict(summary))
    monkeypatch.setattr(train, "upload_to_hub", upload)
    for name in ("HF_TOKEN", "HF_REPO_ID", "HF_SENTFIN_REPO_ID"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(cfg_path), "--push-to-hub"])
    return train.main(), tmp_path / "logs" / "run_summary.json"


def test_a_failed_upload_keeps_the_saved_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def failing_upload(best_dir: Path, repo_id: str, token: str, summary: dict[str, Any]) -> None:
        seen["summary_saved_first"] = (tmp_path / "logs" / "run_summary.json").exists()
        raise RuntimeError("401 Unauthorized: bad token")

    env = {"HF_TOKEN": "hf_x", "HF_REPO_ID": "someone/model"}
    code, summary_path = _run_main_with_upload(tmp_path, monkeypatch, failing_upload, env)

    assert code == 0
    assert seen["summary_saved_first"] is True
    assert summary_path.exists()
    assert "401 Unauthorized: bad token" in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["HF_TOKEN", "HF_REPO_ID"])
def test_the_upload_is_skipped_without_a_token_or_a_repo_id(
    missing: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []
    env = {"HF_TOKEN": "hf_x", "HF_REPO_ID": "someone/model"}
    del env[missing]

    code, summary_path = _run_main_with_upload(
        tmp_path, monkeypatch, lambda *a, **kw: calls.append("upload"), env
    )

    assert code == 0
    assert calls == []
    assert summary_path.exists()
    assert missing in capsys.readouterr().out


def test_the_upload_gets_the_repo_id_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, str, str]] = []
    env = {"HF_TOKEN": "hf_x", "HF_REPO_ID": "someone/model"}

    def upload(best_dir: Path, repo_id: str, token: str, summary: dict[str, Any]) -> None:
        calls.append((best_dir, repo_id, token))

    code, _ = _run_main_with_upload(tmp_path, monkeypatch, upload, env)

    assert code == 0
    assert calls == [(tmp_path / "best", "someone/model", "hf_x")]
    with Path("configs/train.yaml").open(encoding="utf-8") as f:
        assert "hub_model_id" not in (yaml.safe_load(f).get("hub") or {})


def test_the_phrasebank_config_names_its_dataset_and_its_repo_variable() -> None:
    with Path("configs/train.yaml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert config["data"]["dataset"] == "financial_phrasebank"
    assert config["hub"]["repo_id_env"] == "HF_REPO_ID"


def test_an_upload_reads_the_repo_from_the_variable_the_config_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    env = {"HF_TOKEN": "hf_x", "HF_REPO_ID": "someone/phrasebank", "HF_SENTFIN_REPO_ID": "a/b"}

    def upload(best_dir: Path, repo_id: str, token: str, summary: dict[str, Any]) -> None:
        calls.append(repo_id)

    code, _ = _run_main_with_upload(tmp_path, monkeypatch, upload, env, "HF_SENTFIN_REPO_ID")

    assert code == 0
    assert calls == ["a/b"]


def test_an_upload_never_falls_back_to_the_phrasebank_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[str] = []
    env = {"HF_TOKEN": "hf_x", "HF_REPO_ID": "someone/phrasebank"}

    code, summary_path = _run_main_with_upload(
        tmp_path, monkeypatch, lambda *a, **kw: calls.append("upload"), env, "HF_SENTFIN_REPO_ID"
    )

    assert code == 0
    assert calls == []
    assert summary_path.exists()
    assert "HF_SENTFIN_REPO_ID" in capsys.readouterr().out


def test_an_upload_refuses_the_repo_of_the_phrasebank_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The SEntFiN model must not overwrite the PhraseBank model on the Hub."""
    calls: list[str] = []
    same = "someone/model"
    env = {"HF_TOKEN": "hf_x", "HF_REPO_ID": same, "HF_SENTFIN_REPO_ID": same}

    code, summary_path = _run_main_with_upload(
        tmp_path, monkeypatch, lambda *a, **kw: calls.append("upload"), env, "HF_SENTFIN_REPO_ID"
    )

    assert code == 0
    assert calls == []
    assert summary_path.exists()
    err = capsys.readouterr().err
    assert "HF_SENTFIN_REPO_ID" in err and "HF_REPO_ID" in err


def test_training_refuses_a_dataset_it_has_no_model_card_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    import scripts.train as train

    with Path("configs/train.yaml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["data"]["dataset"] = "some_other_set"
    config["training"]["logging_dir"] = str(tmp_path / "logs")
    config["training"]["output_dir"] = str(tmp_path / "models")
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    ran: list[str] = []
    monkeypatch.setattr(train, "run_hf_training", lambda **kw: ran.append("train"))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(cfg_path)])

    assert train.main() == 1
    assert ran == []
    assert "some_other_set" in capsys.readouterr().err


def test_run_hf_training_names_the_dataset_it_trained_on(tmp_path: Path) -> None:
    from scripts.train import run_hf_training

    from tests.tiny_roberta import (
        build_tiny_roberta,
        load_phrasebank_train,
        require_ml_stack,
        tiny_train_config,
    )

    require_ml_stack()
    base_dir = build_tiny_roberta(tmp_path / "tiny_base")
    config = tiny_train_config(base_dir, tmp_path)
    config["data"]["dataset"] = "sentfin_single"
    records = load_phrasebank_train()

    summary = run_hf_training(
        config=config,
        train_data=records[:64],
        val_data=records[64:96],
        test_data=records[96:128],
        indomain_data=None,
        logger=MetricLogger(tmp_path / "metrics.csv"),
    )

    assert summary["dataset"] == "sentfin_single"
    assert summary["provenance"]["dataset"] == "sentfin_single_train"
    assert summary["sentfin_single_test_metrics"]["macro_f1_mean"] >= 0
    assert "financial_phrasebank_test_metrics" not in summary


def test_the_sentfin_model_card_is_apache_and_carries_the_data_licence() -> None:
    """The headlines are The Economic Times' text, published by SEntFiN's authors under MIT."""
    from scripts.train import build_model_card

    card = build_model_card({"best_seed": 43, "seeds": [42, 43, 44], "dataset": "sentfin_single"})
    front_matter = card.split("---")[1]
    licence = Path("data/benchmarks/sentfin/LICENSE").read_text(encoding="utf-8")

    assert "license: apache-2.0" in front_matter
    assert "# DistilRoBERTa fine-tuned on SEntFiN" in card
    assert "The Economic Times" in card
    assert "Copyright (c) 2021 Ankur Sinha, Satishwar Kedas, Rishu Kumar, Pekka Malo" in card
    assert all(line in card for line in licence.splitlines())
    assert "reports/training_sentfin/run_summary.json" in card
    assert "cc-by-nc" not in card


def test_the_hub_model_card_says_non_commercial() -> None:
    from scripts.train import build_model_card

    card = build_model_card({"best_seed": 43, "seeds": [42, 43, 44]})
    front_matter = card.split("---")[1]

    assert "license: cc-by-nc-sa-3.0" in front_matter
    assert "non-commercial" in card.lower()
    assert "Financial PhraseBank" in card
    assert "Malo" in card


def test_the_model_card_doc_says_the_weights_are_non_commercial() -> None:
    card = Path("docs/MODEL_CARD.md").read_text(encoding="utf-8")
    license_line = next(line for line in card.splitlines() if line.startswith("- **License**"))

    assert "non-commercial" in license_line.lower()
    assert "Apache" not in license_line
    assert "Dhrupal-01/" not in card
