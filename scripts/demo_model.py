#!/usr/bin/env python3
"""The live demo's model: DistilRoBERTa fine-tuned on SEntFiN, as int8 ONNX (ADR-070, 071).

  export  Export the weights to ONNX, quantize the weights to int8 and check the int8
          model's macro-F1 on SEntFiN single test against the PyTorch model's. Writes the
          check to reports/demo/onnx_check.json, and the folder to upload to Hugging Face (the
          int8 model, its config, its tokenizer files and a model card) to a gitignored
          folder. Exits 1 if macro-F1 drops by more than --drop-limit.

The quantization is weight-only: the activations stay float32, so the site's onnxruntime-web
and Python's onnxruntime compute the same graph up to float rounding. Every text is scored
alone, in a batch of one, as the site scores it.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

from news_sentiment.evaluation.metrics import compute_classification_metrics
from news_sentiment.evaluation.sentfin import sentfin_dir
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
LABEL_ORDER: tuple[SentimentLabel, ...] = ("positive", "neutral", "negative")
LIBRARIES = ("torch", "transformers", "onnx", "onnxscript", "onnxruntime", "numpy")
PROJECT_URL = "https://github.com/Dhrupal-01/Sentiment-Analyzer"


class WeightsMismatch(Exception):
    """The weights are not the ones the evaluation scored."""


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
        return f"{MODEL}_onnx_int8"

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

    return OnnxModel(session, tokenize, id2label, f"{MODEL}@sha256:{file_sha256(model_file)}")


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
    drop = round(torch_metrics["macro_f1"] - results["onnx_int8"]["macro_f1"], 4)
    return {
        "results": results,
        "macro_f1_drop": drop,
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "export":
        return export(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    sys.exit(main())
