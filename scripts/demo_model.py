#!/usr/bin/env python3
"""The live demo's model: DistilRoBERTa fine-tuned on SEntFiN, as int8 ONNX (ADR-070, 071).

  export  Export the weights to ONNX, quantize the weights to int8 and check the int8
          model's macro-F1 on SEntFiN single test against the PyTorch model's. Writes the
          check to reports/demo/onnx_check.json, and the folder to upload to Hugging Face (the
          int8 model, its config, its tokenizer files and a model card) to a gitignored
          folder. Exits 1 if macro-F1 drops by more than --drop-limit.
  hub-check
          Read the public Hugging Face repository the site loads the model from, at the commit
          its main branch points to, and check that it holds only the model, its config, its
          tokenizer files and its card, that its model file is the one the quality check
          measured, and that the other files are the ones the browser check ran. Writes
          reports/demo/hub_check.json, with the commit the site then loads. Exits 1 unless all
          of that holds.
  browser-check
          Score SEntFiN single test headlines, sampled with a fixed seed, in headless Chrome
          through the site's own code (frontend/scripts/browser-check.mjs), and compare the
          labels, probabilities and occlusion weights with Python's ONNX path and the
          project's OcclusionExplainer. Writes reports/demo/browser_check.json. Exits 1 unless
          everything matches within --tolerance and the page asked no other host for anything.

The quantization is weight-only: the activations stay float32, so the site's onnxruntime-web
and Python's onnxruntime compute the same graph up to float rounding. Every text is scored
alone, in a batch of one, as the site scores it.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

from news_sentiment.evaluation.metrics import DEFAULT_CLASSES, compute_classification_metrics
from news_sentiment.evaluation.sentfin import sentfin_dir
from news_sentiment.explain.occlusion import OcclusionExplainer
from news_sentiment.explain.target import TARGET_PREDICTED
from news_sentiment.explain.tokenizer import normalize_whitespace
from news_sentiment.models.base import Prediction, SentimentLabel, SentimentModel
from news_sentiment.models.catalog import display_name
from news_sentiment.models.registry import get_model

MODEL = "fine_tuned_sentfin"
WEIGHTS_DIR = Path("models/fine_tuned_sentfin/best")
# The folder to upload: gitignored, like every model folder.
HF_DIR = Path("models/fine_tuned_sentfin_onnx")
# The float32 export, which the int8 model is made from; it is not uploaded.
BUILD_DIR = Path("models/fine_tuned_sentfin_onnx_build")
# transformers.js loads onnx/model_int8.onnx for dtype "int8".
INT8_FILE = "onnx/model_int8.onnx"
FILES_TO_UPLOAD = ("config.json", "tokenizer.json", "tokenizer_config.json")
SENTFIN_TEST = Path("data/benchmarks/sentfin/test.jsonl")
BENCHMARK = Path("reports/eval/benchmark_results.json")
SET_KEY = "sentfin_single_test"
REPORT = Path("reports/demo/onnx_check.json")
OPSET = 18
# The owner's limit: a larger drop stops the demo until the owner decides.
DROP_LIMIT = 0.01
# Symmetric int8 uses -127..127, so a weight and its negation get steps of the same size.
INT8_MAX = 127
LAST_AXIS = "int8_last_axis"
# Python's ONNX path runs the graph as written, as onnxruntime-web does (ADR-071).
SESSION_CONFIG = {"session.disable_quant_qdq": "1"}
# The browser check (ADR-071): the owner's number of headlines and tolerance.
BROWSER_REPORT = Path("reports/demo/browser_check.json")
BROWSER_HEADLINES = 50
BROWSER_SEED = 42
BROWSER_TOLERANCE = 1e-3
FRONTEND_DIR = Path("frontend")
BROWSER_DRIVER = "scripts/browser-check.mjs"
LABEL_ORDER: tuple[SentimentLabel, ...] = ("positive", "neutral", "negative")
LIBRARIES = ("torch", "transformers", "onnx", "onnxscript", "onnxruntime", "numpy")
PROJECT_URL = "https://github.com/Dhrupal-01/Sentiment-Analyzer"

# The public repository the site loads the live model from, and what it may hold.
HUB_REPO = "Dhrupal-02/distilroberta-sentfin-onnx"
HUB_API = "https://huggingface.co/api/models"
HUB_REPORT = Path("reports/demo/hub_check.json")
HUB_CARD = "README.md"
HUB_FILES = frozenset({".gitattributes", HUB_CARD, INT8_FILE, *FILES_TO_UPLOAD})
HUB_USER_AGENT = "news-sentiment-demo-check"


class WeightsMismatch(Exception):
    """The weights are not the ones the evaluation scored."""


class BrowserFailed(Exception):
    """The browser check could not run."""


def get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return res.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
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


def write_json_atomic(path: Path, data: Any) -> None:
    text = json.dumps(data, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def evaluated_entry(benchmark: dict[str, Any]) -> dict[str, Any]:
    """The model's entry on SEntFiN single test in the benchmark results."""
    for entry in benchmark[SET_KEY]:
        if entry["model_name"] == MODEL:
            result: dict[str, Any] = entry
            return result
    raise WeightsMismatch(f"{BENCHMARK} holds no {MODEL} result on {SET_KEY}")


def check_weights(weights: Path, entry: dict[str, Any]) -> str:
    """The weights' SHA-256, if they are the ones the benchmark scored."""
    sha = file_sha256(weights)
    if entry["model_version"] != f"{MODEL}@sha256:{sha}":
        raise WeightsMismatch(
            f"{weights} has SHA-256 {sha}, but the benchmark scored {entry['model_version']}"
        )
    return sha


class Session(Protocol):
    def run(self, output_names: list[str], feeds: dict[str, Any]) -> list[Any]: ...


class OnnxModel(SentimentModel):
    """An ONNX sequence classifier behind the project's model interface: Python's ONNX path.

    Each text is tokenized and run alone. Its probabilities are the softmax of the logits,
    labelled by the model's id2label, and its label is the most probable one in
    LABEL_ORDER, as HFTransformerModel picks it.
    """

    def __init__(
        self,
        session: Session,
        tokenize: Callable[[str], dict[str, Any]],
        id2label: dict[int, SentimentLabel],
        version: str,
    ) -> None:
        self._session = session
        self._tokenize = tokenize
        self._id2label = id2label
        self._version = version

    @property
    def name(self) -> str:
        return f"{MODEL}_onnx"

    @property
    def version(self) -> str:
        return self._version

    def probabilities(self, text: str) -> dict[SentimentLabel, float]:
        import numpy as np

        feeds = {k: np.asarray(v, dtype=np.int64) for k, v in self._tokenize(text).items()}
        logits = np.asarray(self._session.run(["logits"], feeds)[0][0], dtype=np.float64)
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        return {self._id2label[i]: float(p) for i, p in enumerate(probs)}

    def predict(self, texts: list[str]) -> list[Prediction]:
        out = []
        for text in texts:
            probs = self.probabilities(text)
            ordered = {label: probs[label] for label in LABEL_ORDER}
            label = max(ordered, key=lambda k: ordered[k])
            score = ordered["positive"] - ordered["negative"]
            out.append(Prediction(label=label, score=score, probabilities=ordered))
        return out


def onnx_session(model_file: Path) -> Any:
    """An onnxruntime session that computes the graph as written (ADR-071).

    By default, native onnxruntime fuses each DequantizeLinear and MatMul into a MatMulNBits
    kernel that quantizes the activations to int8; onnxruntime-web, which the site runs,
    does not. SESSION_CONFIG turns that fusion off, so both compute the same float graph.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    for key, value in SESSION_CONFIG.items():
        options.add_session_config_entry(key, value)
    return ort.InferenceSession(str(model_file), options, providers=["CPUExecutionProvider"])


def load_onnx_model(model_file: Path, folder: Path) -> OnnxModel:
    """Python's ONNX path for the model file, with the tokenizer and config in folder."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(folder))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in config["id2label"].items()}
    session = onnx_session(model_file)

    def tokenize(text: str) -> dict[str, Any]:
        enc = tokenizer([text], truncation=True, return_tensors="np")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    version = f"{MODEL}_onnx@sha256:{file_sha256(model_file)}"
    return OnnxModel(session, tokenize, id2label, version)


def export_float32(weights_dir: Path, out_file: Path) -> None:
    """The weights as an ONNX model of the logits, for any number of texts and tokens."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model = AutoModelForSequenceClassification.from_pretrained(str(weights_dir)).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(weights_dir))

    class Logits(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    example = tokenizer(["An example headline", "A second, longer example"], padding=True)
    args = (torch.tensor(example["input_ids"]), torch.tensor(example["attention_mask"]))
    batch, tokens = torch.export.Dim("batch"), torch.export.Dim("tokens")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        Logits().eval(),
        args,
        str(out_file),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={
            "input_ids": {0: batch, 1: tokens},
            "attention_mask": {0: batch, 1: tokens},
        },
        opset_version=OPSET,
        dynamo=True,
    )


def _symmetric_int8(weights: Any, over: int) -> tuple[Any, Any]:
    """The weights as int8 and one float32 scale per slice, reduced over axis `over`."""
    import numpy as np

    scale = np.abs(weights).max(axis=over) / INT8_MAX
    scale = np.where(scale == 0, 1, scale).astype(np.float32)
    steps = np.round(weights / np.expand_dims(scale, over))
    return np.clip(steps, -INT8_MAX, INT8_MAX).astype(np.int8), scale


def quantize_int8(float_file: Path, int8_file: Path) -> None:
    """Weight-only int8: the weights are stored as int8, every activation stays float32.

    Each MatMul weight gets one scale per output column and a DequantizeLinear in front of
    its MatMul. Each embedding table gets one scale per row: the model gathers the int8 rows
    and their scales, then multiplies them back into float32. The classification head's two
    Gemm layers stay float32. With no activation quantized, the model computes the same on
    every backend up to float rounding (ADR-071).
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(float_file))
    graph = model.graph
    weights = {init.name: init for init in graph.initializer}

    def is_matrix(name: str) -> bool:
        init = weights.get(name)
        return init is not None and len(init.dims) == 2 and init.data_type == TensorProto.FLOAT

    def gather_axis(node: Any) -> int:
        return next((a.i for a in node.attribute if a.name == "axis"), 0)

    added: list[Any] = []
    dequantized: dict[str, str] = {}
    tables: set[str] = set()
    nodes: list[Any] = []
    for original in graph.node:
        node = onnx.NodeProto()
        node.CopyFrom(original)
        if node.op_type == "MatMul" and is_matrix(node.input[1]):
            name = node.input[1]
            if name not in dequantized:
                q, scale = _symmetric_int8(numpy_helper.to_array(weights[name]), over=0)
                added += [
                    numpy_helper.from_array(q, f"{name}_int8"),
                    numpy_helper.from_array(scale, f"{name}_scale"),
                ]
                dequantized[name] = f"{name}_dequantized"
                nodes.append(
                    helper.make_node(
                        "DequantizeLinear",
                        [f"{name}_int8", f"{name}_scale"],
                        [dequantized[name]],
                        axis=1,
                        name=f"{name}_DequantizeLinear",
                    )
                )
            node.input[1] = dequantized[name]
            nodes.append(node)
        elif node.op_type == "Gather" and is_matrix(node.input[0]) and gather_axis(node) == 0:
            name, ids, out = node.input[0], node.input[1], node.output[0]
            if name not in tables:
                q, scale = _symmetric_int8(numpy_helper.to_array(weights[name]), over=1)
                added += [
                    numpy_helper.from_array(q, f"{name}_int8"),
                    numpy_helper.from_array(scale, f"{name}_scale"),
                ]
                tables.add(name)
            nodes += [
                helper.make_node("Gather", [f"{name}_int8", ids], [f"{out}_int8_rows"], axis=0),
                helper.make_node("Gather", [f"{name}_scale", ids], [f"{out}_scales"], axis=0),
                helper.make_node(
                    "Unsqueeze", [f"{out}_scales", LAST_AXIS], [f"{out}_scales_per_row"]
                ),
                helper.make_node(
                    "Cast", [f"{out}_int8_rows"], [f"{out}_rows"], to=TensorProto.FLOAT
                ),
                helper.make_node("Mul", [f"{out}_rows", f"{out}_scales_per_row"], [out]),
            ]
        else:
            nodes.append(node)
    if tables:
        added.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), LAST_AXIS))

    used = {name for node in nodes for name in node.input}
    kept = [init for init in graph.initializer if init.name in used]
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.initializer[:]
    graph.initializer.extend(kept + added)
    onnx.checker.check_model(model)
    int8_file.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(int8_file))


def _metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float]:
    report = compute_classification_metrics(list(y_true), list(y_pred))
    return {"macro_f1": report.macro_f1, "accuracy": report.accuracy}


def unrounded_macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Macro-F1 as compute_classification_metrics computes it, before it rounds."""
    scores = []
    for c in DEFAULT_CLASSES:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred, strict=True))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred, strict=True))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred, strict=True))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


def compare(
    y_true: Sequence[str],
    reference: Sequence[Prediction],
    candidate: Sequence[Prediction],
) -> dict[str, Any]:
    """The candidate's scores, and how far it is from the reference, headline by headline."""
    gaps = [
        max(abs(r.probabilities[k] - c.probabilities[k]) for k in LABEL_ORDER)
        for r, c in zip(reference, candidate, strict=True)
    ]
    return {
        **_metrics(y_true, [c.label for c in candidate]),
        "labels_as_pytorch": sum(
            r.label == c.label for r, c in zip(reference, candidate, strict=True)
        ),
        "largest_probability_gap": max(gaps, default=0.0),
    }


def quality(
    y_true: Sequence[str],
    pytorch: Sequence[Prediction],
    float32: Sequence[Prediction],
    int8: Sequence[Prediction],
    report_labels: Sequence[str],
    drop_limit: float,
) -> dict[str, Any]:
    """The macro-F1 of each path on the same headlines, and the int8 model's drop."""
    torch_metrics = _metrics(y_true, [p.label for p in pytorch])
    results = {
        "headlines": len(y_true),
        "pytorch": {
            **torch_metrics,
            "labels_as_benchmark": sum(
                p.label == r for p, r in zip(pytorch, report_labels, strict=True)
            ),
        },
        "onnx_float32": compare(y_true, pytorch, float32),
        "onnx_int8": compare(y_true, pytorch, int8),
    }
    # The limit is checked on the unrounded drop: the rounded macro-F1 values can hide a drop
    # just over it.
    drop = unrounded_macro_f1(y_true, [p.label for p in pytorch]) - unrounded_macro_f1(
        y_true, [p.label for p in int8]
    )
    return {
        "results": results,
        "macro_f1_drop": round(drop, 4),
        "drop_limit": drop_limit,
        "passed": drop <= drop_limit,
    }


def _session_config_text() -> str:
    return ", ".join(f'"{k}": "{v}"' for k, v in SESSION_CONFIG.items())


def model_card(check: dict[str, Any], licence: str) -> str:
    """The README.md of the Hugging Face repository, its numbers read from the check."""
    results = check["results"]
    int8 = check["files"]["int8"]
    return "\n".join(
        [
            "---",
            "license: apache-2.0",
            "language: en",
            "base_model: distilbert/distilroberta-base",
            "library_name: transformers.js",
            "pipeline_tag: text-classification",
            "tags:",
            "- financial-sentiment",
            "- onnx",
            "---",
            "",
            f"# {display_name(MODEL)}: ONNX, int8",
            "",
            "Three-class sentiment (negative, neutral, positive) for English financial news "
            "headlines, for the browser. The project's live demo loads it with transformers.js "
            "and runs it on the visitor's device.",
            "",
            f"This repository holds only the ONNX model (`{INT8_FILE}`), its `config.json`, its "
            "tokenizer files and this card.",
            "",
            "The weights are licensed Apache-2.0, as is the base model.",
            "",
            "## How it differs from the evaluated model",
            "",
            "It is the model the project evaluated, exported to ONNX with its weights "
            "quantized to int8 (weight-only: symmetric, one scale per output column of each "
            "linear layer and per row of the embedding tables; the classification head and "
            "every activation stay float32). "
            f"On the {results['headlines']} headlines of SEntFiN single test, its macro-F1 is "
            f"{results['onnx_int8']['macro_f1']:.4f}, against "
            f"{results['pytorch']['macro_f1']:.4f} for the PyTorch weights: a drop of "
            f"{check['macro_f1_drop']:.4f}. It gives the PyTorch model's label on "
            f"{results['onnx_int8']['labels_as_pytorch']} of them. "
            f"The file is {int8['bytes']:,} bytes, SHA-256 `{int8['sha256']}`. These numbers "
            f"are in `reports/demo/onnx_check.json` of the [project repository]({PROJECT_URL}).",
            "",
            "These numbers are for the graph as written, as onnxruntime-web computes it. Native "
            "onnxruntime fuses each DequantizeLinear and MatMul into a kernel that quantizes the "
            "activations to int8, which changes the scores; to get these numbers natively, set "
            f"the session config entry {_session_config_text()}.",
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
            licence.strip(),
            "```",
            "",
        ]
    )


def export(args: argparse.Namespace) -> int:
    weights_dir, hf_dir, build_dir = Path(args.weights_dir), Path(args.hf_dir), Path(args.build_dir)
    entry = evaluated_entry(json.loads(Path(args.benchmark).read_text(encoding="utf-8")))
    try:
        weights_sha = check_weights(weights_dir / "model.safetensors", entry)
    except WeightsMismatch as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    float_file = build_dir / "model.onnx"
    int8_file = hf_dir / INT8_FILE
    print(f"Exporting {weights_dir} to {float_file}")
    export_float32(weights_dir, float_file)
    print(f"Quantizing to {int8_file}")
    quantize_int8(float_file, int8_file)
    for name in FILES_TO_UPLOAD:
        shutil.copyfile(weights_dir / name, hf_dir / name)

    rows = read_jsonl(Path(args.sentfin_path))
    by_id = dict(zip(entry["item_ids"], entry["predicted_labels"], strict=True))
    if [r["id"] for r in rows] != entry["item_ids"]:
        print(f"Error: {args.sentfin_path} is not the set the benchmark scored", file=sys.stderr)
        return 1
    texts = [r["text"] for r in rows]
    print(f"Scoring {len(texts)} headlines with PyTorch, ONNX float32 and ONNX int8")
    pytorch = get_model(MODEL).predict(texts)
    float32 = load_onnx_model(float_file, hf_dir).predict(texts)
    int8 = load_onnx_model(int8_file, hf_dir).predict(texts)
    check = quality(
        [r["label"] for r in rows],
        pytorch,
        float32,
        int8,
        [by_id[r["id"]] for r in rows],
        args.drop_limit,
    )
    float_bytes = sum(f.stat().st_size for f in build_dir.iterdir() if f.name.startswith("model"))
    check = {
        "provenance": {
            "git_commit": get_git_commit(),
            "run_mode": "real",
            "model_id": MODEL,
            "model_revision": entry["model_version"],
            "created_at": datetime.now(UTC).isoformat(),
            "device": "cpu",
            "libraries": library_versions(),
            "weights_sha256": weights_sha,
            "dataset": SET_KEY,
            "dataset_sha256": file_sha256(Path(args.sentfin_path)),
        },
        "settings": {
            "opset": OPSET,
            "quantization": (
                "weight-only int8: symmetric, one scale per output column of each MatMul "
                "weight and per row of each embedding table; the two Gemm layers of the "
                "classification head and every activation stay float32"
            ),
            "onnxruntime_session_config": SESSION_CONFIG,
            "texts_per_run": 1,
        },
        "files": {
            "int8": {
                "path_in_repo": INT8_FILE,
                "bytes": int8_file.stat().st_size,
                "sha256": file_sha256(int8_file),
            },
            "float32_bytes": float_bytes,
        },
        **check,
    }
    write_json_atomic(Path(args.report), check)
    licence = (sentfin_dir() / "LICENSE").read_text(encoding="utf-8")
    (hf_dir / "README.md").write_text(model_card(check, licence), encoding="utf-8")
    torch_f1 = check["results"]["pytorch"]["macro_f1"]
    int8_f1 = check["results"]["onnx_int8"]["macro_f1"]
    print(
        f"Macro-F1 on {SET_KEY}: PyTorch {torch_f1:.4f}, int8 {int8_f1:.4f}, drop "
        f"{check['macro_f1_drop']:.4f} (limit {args.drop_limit}); int8 file "
        f"{check['files']['int8']['bytes']:,} bytes"
    )
    print(f"Wrote {args.report} and {hf_dir}")
    if not check["passed"]:
        print("Error: the int8 model drops by more than the limit.", file=sys.stderr)
        return 1
    return 0


def run_browser(
    frontend_dir: Path, model_dir: Path, headlines: list[dict[str, Any]]
) -> dict[str, Any]:
    """The live model's output for the headlines in headless Chrome, through the site's code."""
    node = shutil.which("node")
    if node is None:
        raise BrowserFailed("node is not on PATH; the check needs Node and the frontend's packages")
    with tempfile.TemporaryDirectory() as tmp:
        given, got = Path(tmp) / "input.json", Path(tmp) / "output.json"
        given.write_text(json.dumps({"headlines": headlines}), encoding="utf-8")
        command = [node, BROWSER_DRIVER, "--model-dir", str(model_dir.resolve())]
        command += ["--input", str(given), "--output", str(got)]
        done = subprocess.run(command, cwd=frontend_dir, capture_output=True, text=True)
        if not got.exists():
            raise BrowserFailed(
                f"{BROWSER_DRIVER} wrote nothing (exit {done.returncode}): {done.stderr.strip()}"
            )
        result: dict[str, Any] = json.loads(got.read_text(encoding="utf-8"))
        return result


def _max_gap(a: Sequence[float], b: Sequence[float]) -> float:
    return max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.0)


def compare_browser(
    model: SentimentModel, headlines: list[dict[str, Any]], browser: dict[str, Any]
) -> dict[str, Any]:
    """Python's ONNX path and occlusion against the browser's, headline by headline."""
    by_id = {r["id"]: r for r in browser["results"]}
    per_headline = []
    for headline in headlines:
        seen = by_id[headline["id"]]
        text = normalize_whitespace(headline["text"])
        prediction = model.predict([text])[0]
        explanation = OcclusionExplainer().explain(text, model, target=TARGET_PREDICTED)
        words = [a.token for a in explanation.attributions]
        same_words = words == seen["words"]
        per_headline.append(
            {
                "id": headline["id"],
                "label_python": prediction.label,
                "label_browser": seen["label"],
                "probability_gap": max(
                    abs(prediction.probabilities[k] - seen["probabilities"][k]) for k in LABEL_ORDER
                ),
                "words_equal": same_words,
                "weight_gap": (
                    _max_gap([a.weight for a in explanation.attributions], seen["weights"])
                    if same_words
                    else None
                ),
            }
        )
    return {
        "headlines": len(per_headline),
        "labels_equal": sum(h["label_python"] == h["label_browser"] for h in per_headline),
        "words_equal": sum(h["words_equal"] for h in per_headline),
        "largest_probability_gap": max(h["probability_gap"] for h in per_headline),
        "largest_weight_gap": max(
            (h["weight_gap"] for h in per_headline if h["weight_gap"] is not None), default=0.0
        ),
        "per_headline": per_headline,
    }


def browser_check(args: argparse.Namespace) -> int:
    hf_dir = Path(args.hf_dir)
    int8_file = hf_dir / INT8_FILE
    measured = json.loads(Path(args.onnx_check).read_text(encoding="utf-8"))
    sha = file_sha256(int8_file)
    if sha != measured["files"]["int8"]["sha256"]:
        print(
            f"Error: {int8_file} (SHA-256 {sha}) is not the file the quality check measured "
            f"({args.onnx_check}). Run export first.",
            file=sys.stderr,
        )
        return 1
    rows = read_jsonl(Path(args.sentfin_path))
    headlines = [
        {"id": r["id"], "text": r["text"]}
        for r in random.Random(args.seed).sample(rows, args.headlines)
    ]
    print(f"Scoring {len(headlines)} headlines in headless Chrome")
    try:
        browser = run_browser(Path(args.frontend_dir), hf_dir, headlines)
    except BrowserFailed as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if browser.get("error"):
        print(f"Error: the check page failed: {browser['error']}", file=sys.stderr)
        return 1
    if sorted(r["id"] for r in browser["results"]) != sorted(h["id"] for h in headlines):
        print("Error: the browser returned other headlines than it was given", file=sys.stderr)
        return 1

    print("Scoring them with Python's ONNX path")
    model = load_onnx_model(int8_file, hf_dir)
    results = compare_browser(model, headlines, browser)
    tolerance = args.tolerance
    passed = (
        results["labels_equal"] == results["headlines"]
        and results["words_equal"] == results["headlines"]
        and results["largest_probability_gap"] <= tolerance
        and results["largest_weight_gap"] <= tolerance
        and not browser["external_requests"]
        and not browser["console_errors"]
    )
    report = {
        "provenance": {
            "git_commit": get_git_commit(),
            "run_mode": "real",
            "model_id": MODEL,
            "model_revision": model.version,
            "created_at": datetime.now(UTC).isoformat(),
            "device": "cpu",
            "libraries": library_versions(),
            "onnx_sha256": sha,
            "dataset": SET_KEY,
            "dataset_sha256": file_sha256(Path(args.sentfin_path)),
        },
        "settings": {
            "headlines": args.headlines,
            "seed": args.seed,
            "tolerance": tolerance,
            "explanation": "leave-one-out occlusion of the predicted label's probability",
            "onnxruntime_session_config": SESSION_CONFIG,
            "browser_backend": "onnxruntime-web, WebAssembly, one thread",
        },
        "browser": {
            **browser["browser"],
            "versions": browser["versions"],
            "external_requests": browser["external_requests"],
            "console_errors": browser["console_errors"],
        },
        "results": results,
        "passed": passed,
    }
    write_json_atomic(Path(args.report), report)
    print(
        f"Labels equal on {results['labels_equal']} of {results['headlines']}; largest "
        f"probability gap {results['largest_probability_gap']:.2e}, largest occlusion weight "
        f"gap {results['largest_weight_gap']:.2e} (tolerance {tolerance}); "
        f"{len(browser['external_requests'])} requests to other hosts"
    )
    print(f"Wrote {args.report}")
    if not passed:
        print("Error: the browser does not give Python's numbers.", file=sys.stderr)
        return 1
    return 0


def git_blob_sha1(path: Path) -> str:
    """The id git, and so the Hub, gives a file that is not stored with LFS."""
    body = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest()


def hub_json(url: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": HUB_USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def hub_problems(
    public: bool, files: dict[str, dict[str, Any]], int8: dict[str, Any], hf_dir: Path
) -> list[str]:
    """What is wrong with the repository's files, against the checked model and folder."""
    problems = []
    if not public:
        problems.append(f"{HUB_REPO} is not public")
    extra, missing = sorted(set(files) - HUB_FILES), sorted(HUB_FILES - set(files))
    if extra:
        problems.append(f"the repository holds files it should not: {extra}")
    if missing:
        problems.append(f"the repository lacks {missing}")
    model = files.get(INT8_FILE)
    if model is not None and (
        model.get("sha256") != int8["sha256"] or model["bytes"] != int8["bytes"]
    ):
        problems.append(f"{INT8_FILE} is not the file the quality check measured")
    for name in (*FILES_TO_UPLOAD, HUB_CARD):
        if name in files and files[name]["git_sha1"] != git_blob_sha1(hf_dir / name):
            problems.append(f"{name} is not the file in {hf_dir} that the browser check ran")
    return problems


def hub_check(args: argparse.Namespace) -> int:
    hf_dir = Path(args.hf_dir)
    measured = json.loads(Path(args.onnx_check).read_text(encoding="utf-8"))
    int8 = measured["files"]["int8"]
    try:
        info = hub_json(f"{HUB_API}/{HUB_REPO}/revision/main")
        revision = info["sha"]
        tree = hub_json(f"{HUB_API}/{HUB_REPO}/tree/{revision}?recursive=true")
    except (OSError, ValueError, KeyError) as exc:
        print(f"Error: could not read {HUB_REPO} from the Hub: {exc}", file=sys.stderr)
        return 1
    files = {
        e["path"]: {
            "bytes": e["size"],
            "git_sha1": e["oid"],
            **({"sha256": e["lfs"]["oid"]} if e.get("lfs") else {}),
        }
        for e in sorted(tree, key=lambda e: e["path"])
        if e["type"] == "file"
    }
    problems = hub_problems(info.get("private") is False, files, int8, hf_dir)
    report = {
        "provenance": {
            "git_commit": get_git_commit(),
            "run_mode": "real",
            "model_id": MODEL,
            "model_revision": f"{MODEL}_onnx@sha256:{int8['sha256']}",
            "created_at": datetime.now(UTC).isoformat(),
            "onnx_sha256": int8["sha256"],
            # The set the measured file was checked on, from the quality check.
            "dataset": measured["provenance"]["dataset"],
            "dataset_sha256": measured["provenance"]["dataset_sha256"],
        },
        "settings": {"api": HUB_API, "files_allowed": sorted(HUB_FILES)},
        "repo": HUB_REPO,
        "revision": revision,
        "files": files,
        "problems": problems,
        "passed": not problems,
    }
    write_json_atomic(Path(args.report), report)
    print(f"{HUB_REPO} at {revision}: {len(files)} files")
    print(f"Wrote {args.report}")
    for problem in problems:
        print(f"Error: {problem}", file=sys.stderr)
    return 0 if not problems else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="Export, quantize and check the model.")
    exp.add_argument("--weights-dir", default=str(WEIGHTS_DIR))
    exp.add_argument("--hf-dir", default=str(HF_DIR))
    exp.add_argument("--build-dir", default=str(BUILD_DIR))
    exp.add_argument("--sentfin-path", default=str(SENTFIN_TEST))
    exp.add_argument("--benchmark", default=str(BENCHMARK))
    exp.add_argument("--report", default=str(REPORT))
    exp.add_argument("--drop-limit", type=float, default=DROP_LIMIT)
    chk = sub.add_parser("browser-check", help="Check the browser against Python's ONNX path.")
    chk.add_argument("--hf-dir", default=str(HF_DIR))
    chk.add_argument("--onnx-check", default=str(REPORT))
    chk.add_argument("--sentfin-path", default=str(SENTFIN_TEST))
    chk.add_argument("--report", default=str(BROWSER_REPORT))
    chk.add_argument("--headlines", type=int, default=BROWSER_HEADLINES)
    chk.add_argument("--seed", type=int, default=BROWSER_SEED)
    chk.add_argument("--tolerance", type=float, default=BROWSER_TOLERANCE)
    chk.add_argument("--frontend-dir", default=str(FRONTEND_DIR))
    hub = sub.add_parser("hub-check", help="Check the public repository the site loads.")
    hub.add_argument("--hf-dir", default=str(HF_DIR))
    hub.add_argument("--onnx-check", default=str(REPORT))
    hub.add_argument("--report", default=str(HUB_REPORT))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "export":
        return export(args)
    if args.command == "browser-check":
        return browser_check(args)
    if args.command == "hub-check":
        return hub_check(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    sys.exit(main())
