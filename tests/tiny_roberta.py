"""Build a tiny, randomly initialised RoBERTa (or BERT) on disk for offline pipeline tests.

Nothing here downloads anything: the tokenizer (byte-level BPE for RoBERTa,
WordPiece for BERT) is trained on the Financial PhraseBank train split that
ships with the repository, and the model weights are random. The model is only
a vehicle for exercising code paths; its predictions mean nothing.
"""

import importlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

PHRASEBANK_TRAIN = Path("data/benchmarks/financial_phrasebank/train.jsonl")
ML_MODULES = ("torch", "transformers", "tokenizers", "captum", "shap")


def require_ml_stack() -> None:
    """Skip when the ML extras are missing locally; fail instead when running in CI."""
    require_modules(*ML_MODULES)


def require_modules(*names: str) -> None:
    """Skip when a module is missing locally; fail instead when running in CI.

    A skipped smoke test in CI would look green while testing nothing, so the
    `CI` environment variable (set by GitHub Actions) turns a skip into a failure.
    """
    missing = []
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if not missing:
        return
    msg = f"Not installed: {', '.join(missing)}"
    if os.environ.get("CI"):
        pytest.fail(f"{msg}. These tests must run in CI, not skip.")
    pytest.skip(msg)


def load_phrasebank_train() -> list[dict[str, str]]:
    """Load the Financial PhraseBank train split records."""
    with PHRASEBANK_TRAIN.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tiny_train_config(base_model_dir: Path, work_dir: Path) -> dict[str, Any]:
    """Return configs/train.yaml with paths, size and seeds overridden for a tiny run."""
    with Path("configs/train.yaml").open(encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)
    config["model"]["base_model"] = str(base_model_dir)
    config["data"]["max_length"] = 64
    config["training"].update(
        {
            "num_train_epochs": 1,
            "per_device_train_batch_size": 16,
            "per_device_eval_batch_size": 32,
            "seeds": [42],
            "output_dir": str(work_dir / "fine_tuned"),
            "logging_dir": str(work_dir / "training_logs"),
        }
    )
    config["hub"]["push_to_hub"] = False
    return config


def build_tiny_roberta(target_dir: Path, seed: int = 0, initializer_range: float = 0.02) -> Path:
    """Write a tiny random RoBERTa masked-LM checkpoint and its tokenizer to target_dir.

    initializer_range is the std of the random weights; raise it to get a model whose
    output actually depends on its input (the default 0.02 gives a near-constant score).
    """
    import torch
    from tokenizers import ByteLevelBPETokenizer, processors
    from transformers import RobertaConfig, RobertaForMaskedLM, RobertaTokenizerFast

    target_dir.mkdir(parents=True, exist_ok=True)
    specials = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]

    bpe = ByteLevelBPETokenizer(trim_offsets=True)
    bpe.train_from_iterator(
        [r["text"] for r in load_phrasebank_train()],
        vocab_size=4000,
        special_tokens=specials,
        show_progress=False,
    )
    bpe.post_processor = processors.RobertaProcessing(
        ("</s>", bpe.token_to_id("</s>")),
        ("<s>", bpe.token_to_id("<s>")),
        trim_offsets=True,
    )
    raw_path = target_dir / "raw_tokenizer.json"
    bpe.save(str(raw_path))

    tokenizer = RobertaTokenizerFast(
        tokenizer_file=str(raw_path),
        bos_token="<s>",
        eos_token="</s>",
        sep_token="</s>",
        cls_token="<s>",
        unk_token="<unk>",
        pad_token="<pad>",
        mask_token="<mask>",
    )
    tokenizer.save_pretrained(target_dir)
    raw_path.unlink()

    torch.manual_seed(seed)
    config = RobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=130,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        initializer_range=initializer_range,
    )
    RobertaForMaskedLM(config).save_pretrained(target_dir)
    return target_dir


def build_tiny_classifier(target_dir: Path, seed: int = 0, initializer_range: float = 0.02) -> Path:
    """Write a tiny random RoBERTa sequence classifier (labels as in configs/train.yaml)."""
    import torch
    from transformers import AutoTokenizer, RobertaForSequenceClassification

    base_dir = build_tiny_roberta(
        target_dir / "base", seed=seed, initializer_range=initializer_range
    )
    torch.manual_seed(seed)
    model = RobertaForSequenceClassification.from_pretrained(
        base_dir,
        num_labels=3,
        id2label={0: "negative", 1: "neutral", 2: "positive"},
        label2id={"negative": 0, "neutral": 1, "positive": 2},
    )
    out_dir = target_dir / "classifier"
    model.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)
    return out_dir


def build_tiny_bert_classifier(
    target_dir: Path, seed: int = 0, initializer_range: float = 0.02
) -> Path:
    """Write a tiny random BERT sequence classifier and its WordPiece tokenizer (labels as in
    configs/train.yaml). FinBERT is a BERT: unlike RoBERTa, its position ids do not depend on
    the token ids."""
    import torch
    from tokenizers import BertWordPieceTokenizer
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    target_dir.mkdir(parents=True, exist_ok=True)
    wordpiece = BertWordPieceTokenizer(lowercase=True)
    wordpiece.train_from_iterator(
        [r["text"] for r in load_phrasebank_train()], vocab_size=4000, show_progress=False
    )
    wordpiece.save_model(str(target_dir))
    tokenizer = BertTokenizerFast(vocab_file=str(target_dir / "vocab.txt"), do_lower_case=True)

    torch.manual_seed(seed)
    config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=128,
        pad_token_id=tokenizer.pad_token_id,
        initializer_range=initializer_range,
        num_labels=3,
        id2label={0: "negative", 1: "neutral", 2: "positive"},
        label2id={"negative": 0, "neutral": 1, "positive": 2},
    )
    out_dir = target_dir / "classifier"
    BertForSequenceClassification(config).save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir
