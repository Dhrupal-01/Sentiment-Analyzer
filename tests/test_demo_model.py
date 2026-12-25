"""scripts/demo_model.py export: the int8 model's check against the PyTorch model.

The export itself needs onnx and onnxruntime (the demo extra), which CI does not install;
its real output is reports/demo/onnx_check.json. These tests drive the script with fakes
for the exporter and the two ONNX paths, so what it checks and refuses runs everywhere.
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
