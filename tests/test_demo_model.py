"""scripts/demo_model.py export: the int8 model's check against the PyTorch model.

Most of these tests drive the script with fakes for the exporter and the two ONNX paths,
so what it checks and refuses runs without onnx. The tests of the quantization itself build
a small real ONNX model and need onnx and onnxruntime (the demo extra): they are skipped
where those are missing. The real output is reports/demo/onnx_check.json.
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest
import scripts.demo_model as demo_model

from news_sentiment.models.base import Prediction, SentimentLabel, SentimentModel

LABELS: tuple[SentimentLabel, ...] = ("negative", "neutral", "positive")
ID2LABEL: dict[int, SentimentLabel] = dict(enumerate(LABELS))


class FakeSession:
    """Returns the logits it is given for each text, and records every input it runs."""

    def __init__(self, logits: dict[int, list[float]]) -> None:
        self.logits = logits
        self.feeds: list[dict[str, Any]] = []

    def run(self, output_names: list[str], feeds: dict[str, Any]) -> list[Any]:
        assert output_names == ["logits"]
        self.feeds.append(feeds)
        return [[self.logits[int(feeds["input_ids"][0][1])]]]


def _tokenize(text: str) -> dict[str, Any]:
    """The first word's length stands in for the token the fake session reads."""
    return {"input_ids": [[0, len(text.split()[0]), 2]], "attention_mask": [[1, 1, 1]]}


def test_the_onnx_path_scores_each_text_alone_with_the_softmax_of_its_logits() -> None:
    session = FakeSession({2: [0.0, 1.0, 2.0], 3: [3.0, 1.0, 0.0]})
    model = demo_model.OnnxModel(session, _tokenize, ID2LABEL, "v")

    up, down = model.predict(["up today", "bad news"])

    total = math.exp(0.0) + math.exp(1.0) + math.exp(2.0)
    assert up.probabilities == pytest.approx(
        {"negative": 1 / total, "neutral": math.e / total, "positive": math.e**2 / total}
    )
    assert up.label == "positive"
    assert up.score == pytest.approx(up.probabilities["positive"] - up.probabilities["negative"])
    assert down.label == "negative"
    assert len(session.feeds) == 2
    assert all(len(f["input_ids"]) == 1 for f in session.feeds)


def _pred(label: SentimentLabel, p: float = 0.8) -> Prediction:
    rest = (1 - p) / 2
    probs: dict[SentimentLabel, float] = dict.fromkeys(LABELS, rest)
    probs[label] = p
    return Prediction(label=label, score=probs["positive"] - probs["negative"], probabilities=probs)


TRUE: list[SentimentLabel] = ["positive", "neutral", "negative", "positive", "neutral", "negative"]


TABLE = "embeddings.word_embeddings.weight"


def _small_float_model(path: Path) -> None:
    """A small model of the real one's shape: an embedding table, then two linear layers."""
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    weights = {
        TABLE: rng.standard_normal((50, 64)).astype(np.float32),
        "hidden.weight": (rng.standard_normal((64, 64)) / 8).astype(np.float32),
        "out.weight": rng.standard_normal((64, 3)).astype(np.float32),
        "axes": np.array([1], dtype=np.int64),
    }
    nodes = [
        helper.make_node("Gather", [TABLE, "input_ids"], ["embedded"], axis=0),
        helper.make_node("ReduceMean", ["embedded", "axes"], ["pooled"], keepdims=0),
        helper.make_node("MatMul", ["pooled", "hidden.weight"], ["hidden"]),
        helper.make_node("Tanh", ["hidden"], ["activated"]),
        helper.make_node("MatMul", ["activated", "out.weight"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "small",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, None]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, None]),
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])],
        initializer=[numpy_helper.from_array(v, k) for k, v in weights.items()],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", demo_model.OPSET)], ir_version=10
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


FEEDS = {"input_ids": [[3, 17, 42, 8]], "attention_mask": [[1, 1, 1, 1]]}


def _as_written(path: Path) -> Any:
    """The logits the graph defines, by onnx's reference evaluator, op by op as written.

    The evaluator implements DequantizeLinear from opset 19 only. For this graph's ops,
    opset 19 means what 18 does (Cast-19 adds only a float8 setting), so a copy is
    evaluated at 19.
    """
    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator

    model = onnx.load(str(path))
    for opset in model.opset_import:
        if opset.domain == "":
            opset.version = 19
    feeds = {k: np.array(v, dtype=np.int64) for k, v in FEEDS.items()}
    return ReferenceEvaluator(model).run(None, feeds)[0][0]


def test_the_int8_model_keeps_its_weights_in_int8_and_its_activations_in_float(
    tmp_path: Path,
) -> None:
    float_file, int8_file = tmp_path / "model.onnx", tmp_path / "onnx" / "model_int8.onnx"
    _small_float_model(float_file)
    import numpy as np
    import onnx
    from onnx import numpy_helper

    demo_model.quantize_int8(float_file, int8_file)

    model = onnx.load(str(int8_file))
    weights = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    big = {k: v for k, v in weights.items() if v.ndim == 2}
    assert big, "the int8 model has no weight matrices"
    assert all(v.dtype == np.int8 for v in big.values()), {k: v.dtype for k, v in big.items()}
    assert sorted(v.shape for v in big.values()) == [(50, 64), (64, 3), (64, 64)]
    ops = {n.op_type for n in model.graph.node}
    assert not ops & {"DynamicQuantizeLinear", "MatMulInteger", "QLinearMatMul"}, ops
    # One scale per output column of a linear layer, one per row of the table; every weight
    # within half a step of its float value, and each slice using the full -127..127 range.
    floats = {
        i.name: numpy_helper.to_array(i) for i in onnx.load(str(float_file)).graph.initializer
    }
    for name, over in (("hidden.weight", 0), ("out.weight", 0), (TABLE, 1)):
        steps, scale = weights[f"{name}_int8"], weights[f"{name}_scale"]
        assert scale.shape == (floats[name].shape[1 - over],)
        per_slice = np.expand_dims(scale, over)
        error = np.abs(steps.astype(np.float32) * per_slice - floats[name])
        assert (error <= per_slice / 2 * (1 + 1e-6)).all(), name
        assert (np.abs(steps).max(axis=over) == demo_model.INT8_MAX).all(), name
    # The graph runs, and gives the float model's logits up to that rounding.
    float_logits, int8_logits = _as_written(float_file), _as_written(int8_file)
    assert int8_logits.argmax() == float_logits.argmax()


class _Tokenizer:
    def __call__(self, texts: list[str], truncation: bool, return_tensors: str) -> Any:
        import numpy as np

        return {k: np.array(v, dtype=np.int64) for k, v in FEEDS.items()}


def test_pythons_onnx_path_computes_the_int8_graph_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native onnxruntime would fuse each DequantizeLinear and MatMul into a kernel that
    quantizes the activations to int8; the browser's onnxruntime-web does not (ADR-071)."""
    pytest.importorskip("onnxruntime")
    transformers = pytest.importorskip("transformers")
    float_file, int8_file = tmp_path / "model.onnx", tmp_path / "onnx" / "model_int8.onnx"
    _small_float_model(float_file)
    import numpy as np

    demo_model.quantize_int8(float_file, int8_file)
    config = {"id2label": {str(i): label for i, label in ID2LABEL.items()}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda f: _Tokenizer())

    probabilities = demo_model.load_onnx_model(int8_file, tmp_path).probabilities("a headline")

    logits = _as_written(int8_file).astype(np.float64)
    expected = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    gaps = [abs(probabilities[label] - expected[i]) for i, label in ID2LABEL.items()]
    assert max(gaps) < 1e-6, gaps


def test_the_drop_is_the_pytorch_macro_f1_minus_the_int8_one() -> None:
    pytorch = [_pred(t) for t in TRUE]
    worse = list(pytorch)
    worse[2] = _pred("neutral")  # one negative headline called neutral

    check = demo_model.quality(TRUE, pytorch, pytorch, worse, list(TRUE), 0.01)

    results = check["results"]
    assert results["pytorch"]["macro_f1"] == 1.0
    assert results["pytorch"]["labels_as_benchmark"] == len(TRUE)
    assert results["onnx_float32"]["macro_f1"] == 1.0
    assert results["onnx_int8"]["labels_as_pytorch"] == len(TRUE) - 1
    assert check["macro_f1_drop"] == round(1.0 - results["onnx_int8"]["macro_f1"], 4)
    assert check["macro_f1_drop"] > 0.01
    assert check["passed"] is False


def test_a_drop_within_the_limit_passes_and_a_gain_counts_as_none() -> None:
    pytorch = [_pred(t) for t in TRUE]
    pytorch[0] = _pred("neutral")
    int8 = [_pred(t, 0.79) for t in TRUE]

    check = demo_model.quality(TRUE, pytorch, pytorch, int8, list(TRUE), 0.01)

    assert check["macro_f1_drop"] < 0
    assert check["passed"] is True
    # Headline 1: PyTorch's neutral at 0.8 against int8's positive at 0.79
    assert check["results"]["onnx_int8"]["largest_probability_gap"] == pytest.approx(0.695)
    assert check["results"]["pytorch"]["labels_as_benchmark"] == len(TRUE) - 1


def test_weights_that_the_benchmark_did_not_score_are_refused(tmp_path: Path) -> None:
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()

    assert demo_model.check_weights(weights, {"model_version": f"fine_tuned_sentfin@sha256:{sha}"})
    with pytest.raises(demo_model.WeightsMismatch, match="but the benchmark scored"):
        demo_model.check_weights(weights, {"model_version": "fine_tuned_sentfin@sha256:other"})


ROWS = [
    {"id": 1, "text": "up today", "label": "positive"},
    {"id": 2, "text": "flat trade", "label": "neutral"},
    {"id": 3, "text": "bad news", "label": "negative"},
]


class Fixed(SentimentModel):
    def __init__(self, labels: dict[str, SentimentLabel]) -> None:
        self.labels = labels

    @property
    def name(self) -> str:
        return "fixed"

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        return [_pred(self.labels[t]) for t in texts]


RIGHT = {r["text"]: r["label"] for r in ROWS}


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"w")
    for name in demo_model.FILES_TO_UPLOAD:
        (weights / name).write_text("{}")
    sha = hashlib.sha256(b"w").hexdigest()
    entry = {
        "model_name": "fine_tuned_sentfin",
        "model_version": f"fine_tuned_sentfin@sha256:{sha}",
        "item_ids": [r["id"] for r in ROWS],
        "predicted_labels": [r["label"] for r in ROWS],
    }
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps({"sentfin_single_test": [entry]}))
    data = tmp_path / "test.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in ROWS))

    def fake_export(weights_dir: Path, out_file: Path) -> None:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"float32 model")

    def fake_quantize(float_file: Path, int8_file: Path) -> None:
        int8_file.parent.mkdir(parents=True, exist_ok=True)
        int8_file.write_bytes(b"int8")

    monkeypatch.setattr(demo_model, "export_float32", fake_export)
    monkeypatch.setattr(demo_model, "quantize_int8", fake_quantize)
    monkeypatch.setattr(demo_model, "get_model", lambda name: Fixed(RIGHT))
    return {
        "weights": weights,
        "benchmark": benchmark,
        "data": data,
        "hf": tmp_path / "hf",
        "build": tmp_path / "build",
        "report": tmp_path / "demo" / "onnx_check.json",
    }


def _export(paths: dict[str, Path]) -> int:
    return demo_model.main(
        [
            "export",
            "--weights-dir",
            str(paths["weights"]),
            "--hf-dir",
            str(paths["hf"]),
            "--build-dir",
            str(paths["build"]),
            "--sentfin-path",
            str(paths["data"]),
            "--benchmark",
            str(paths["benchmark"]),
            "--report",
            str(paths["report"]),
        ]
    )


def test_export_writes_the_check_and_a_folder_of_only_the_files_to_upload(
    setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(demo_model, "load_onnx_model", lambda f, d: Fixed(RIGHT))

    assert _export(setup) == 0

    check = json.loads(setup["report"].read_text())
    assert check["passed"] is True
    assert check["macro_f1_drop"] == 0.0
    assert check["results"]["headlines"] == len(ROWS)
    assert check["settings"]["quantization"].startswith("weight-only int8")
    assert check["settings"]["onnxruntime_session_config"] == demo_model.SESSION_CONFIG
    assert check["files"]["int8"] == {
        "path_in_repo": demo_model.INT8_FILE,
        "bytes": len(b"int8"),
        "sha256": hashlib.sha256(b"int8").hexdigest(),
    }
    uploaded = sorted(
        str(p.relative_to(setup["hf"])) for p in setup["hf"].rglob("*") if p.is_file()
    )
    assert uploaded == sorted([*demo_model.FILES_TO_UPLOAD, "README.md", demo_model.INT8_FILE])


def test_export_fails_when_the_int8_model_drops_too_far(
    setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def onnx_path(model_file: Path, folder: Path) -> SentimentModel:
        if model_file.name == "model.onnx":
            return Fixed(RIGHT)
        return Fixed({**RIGHT, "bad news": "neutral"})

    monkeypatch.setattr(demo_model, "load_onnx_model", onnx_path)

    assert _export(setup) == 1

    check = json.loads(setup["report"].read_text())
    assert check["passed"] is False
    assert check["macro_f1_drop"] > demo_model.DROP_LIMIT
    assert check["results"]["onnx_float32"]["labels_as_pytorch"] == len(ROWS)
    assert "drops by more than the limit" in capsys.readouterr().err


def test_export_refuses_weights_the_benchmark_did_not_score(
    setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (setup["weights"] / "model.safetensors").write_bytes(b"other weights")

    def never(*args: Any) -> None:
        raise AssertionError("exported weights it should have refused")

    monkeypatch.setattr(demo_model, "export_float32", never)

    assert _export(setup) == 1
    assert "but the benchmark scored" in capsys.readouterr().err
    assert not setup["report"].exists()


def test_the_card_gives_the_licences_the_text_owner_and_the_checks_numbers() -> None:
    licence = (Path("data/benchmarks/sentfin/LICENSE")).read_text()
    check = {
        "results": {
            "headlines": 1190,
            "pytorch": {"macro_f1": 0.9},
            "onnx_int8": {"macro_f1": 0.8954, "labels_as_pytorch": 1180},
        },
        "macro_f1_drop": 0.0046,
        "files": {"int8": {"bytes": 83206647, "sha256": "abc"}},
    }

    card = demo_model.model_card(check, licence)

    assert card.startswith("---\nlicense: apache-2.0\n")
    assert "The weights are licensed Apache-2.0" in card
    assert "The headlines are The Economic Times' text." in card
    assert "Sinha, A., Kedas, S., Kumar, R., & Malo, P. (2022)" in card
    assert licence.strip() in card
    assert "MIT License" in card
    for number in ("0.8954", "0.9000", "0.0046", "1180", "1190", "83,206,647", "abc"):
        assert number in card
    assert demo_model.INT8_FILE in card
    assert "weight-only" in card
    assert "dynamic" not in card
    # Whoever runs the file natively needs the setting to get the card's numbers.
    for key, value in demo_model.SESSION_CONFIG.items():
        assert f'"{key}": "{value}"' in card


def test_the_check_passes_the_provenance_check_of_every_report(
    setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.check_claims as check_claims

    monkeypatch.setattr(demo_model, "load_onnx_model", lambda f, d: Fixed(RIGHT))
    setup["report"] = tmp_path / "reports" / "demo" / "onnx_check.json"
    assert _export(setup) == 0
    monkeypatch.setattr(check_claims, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(check_claims, "REPORTS_DIR", tmp_path / "reports")

    assert check_claims.check_reports_provenance() == []
    provenance = json.loads(setup["report"].read_text())["provenance"]
    assert provenance["model_id"] == "fine_tuned_sentfin"
    sha = hashlib.sha256(b"w").hexdigest()
    assert provenance["model_revision"] == f"fine_tuned_sentfin@sha256:{sha}"
