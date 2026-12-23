"""End-to-end smoke test, offline: train -> load as fine_tuned -> explain -> faithfulness.

A tiny random RoBERTa (byte-level BPE trained on the PhraseBank train split, hidden size
64, 2 layers, 4 heads) is trained for one epoch through scripts/train.py, loaded with
get_model("fine_tuned"), and explained with occlusion, Integrated Gradients and SHAP, for both
targets (the score, and the probability of the predicted label).
The model's predictions mean nothing; the test checks that the pipeline runs and that
every explainer follows the word-alignment rule without falling back to an approximation.

Locally the test skips if the ML extras are missing; in CI a skip is a failure.
"""

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from news_sentiment.explain import compute_faithfulness_curves, get_explainer, tokenize_with_spans
from news_sentiment.explain.target import TARGETS
from news_sentiment.models.base import SentimentModel
from tests.explain_cases import TRICKY_SENTENCES
from tests.tiny_roberta import (
    build_tiny_roberta,
    load_phrasebank_train,
    require_ml_stack,
    tiny_train_config,
)

METHODS = ["occlusion", "integrated_gradients", "shap"]


def _write_jsonl(path: Path, records: list[dict[str, str]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def fine_tuned(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SentimentModel]:
    require_ml_stack()
    import scripts.train as train

    from news_sentiment.models import registry

    work = tmp_path_factory.mktemp("smoke")
    base_dir = build_tiny_roberta(work / "tiny_base", initializer_range=0.2)

    # Only the PhraseBank train split is used: 64 to train, the next 32 for validation and
    # the 32 after that as the "test" file train.py evaluates. The real test split is unused.
    records = load_phrasebank_train()
    config = tiny_train_config(base_dir, work)
    config["data"]["train_path"] = str(_write_jsonl(work / "train.jsonl", records[:64]))
    config["data"]["val_path"] = str(_write_jsonl(work / "val.jsonl", records[64:96]))
    config["data"]["test_path"] = str(_write_jsonl(work / "test.jsonl", records[96:128]))
    config_path = work / "train.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["train.py", "--config", str(config_path)])
        assert train.main() == 0

        best_dir = Path(config["training"]["output_dir"]) / "best"
        assert (best_dir / "model.safetensors").is_file()
        summary = json.loads(
            (Path(config["training"]["logging_dir"]) / "run_summary.json").read_text()
        )
        assert summary["in_domain_news_test_metrics"] is None

        mp.setenv("FINE_TUNED_MODEL_PATH", str(best_dir))
        registry._INSTANCES.pop("fine_tuned", None)
        try:
            model = registry.get_model("fine_tuned")
            # The hash train.py saved is the version the registry gives the loaded weights.
            assert model.version == f"fine_tuned@sha256:{summary['best_checkpoint_sha256']}"
            yield model
        finally:
            registry._INSTANCES.pop("fine_tuned", None)


def test_fine_tuned_loads_the_trained_checkpoint(fine_tuned: SentimentModel) -> None:
    assert fine_tuned.name == "fine_tuned"
    assert fine_tuned.version.startswith("fine_tuned@sha256:")
    assert "/" not in fine_tuned.version
    pred = fine_tuned.predict_one(TRICKY_SENTENCES[0])
    assert pred.label in {"positive", "neutral", "negative"}
    assert -1.0 <= pred.score <= 1.0


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("text", TRICKY_SENTENCES)
def test_explainers_follow_the_alignment_rule(
    fine_tuned: SentimentModel, method: str, text: str, target: str
) -> None:
    expl = get_explainer(method).explain(text, fine_tuned, target=target)

    assert expl.target == target
    assert [a.token for a in expl.attributions] == [s.token for s in tokenize_with_spans(text)]
    assert expl.is_approximation is False
    assert expl.approximation_of is None

    result = compute_faithfulness_curves(
        text, expl.attributions, fine_tuned, max_steps=3, random_samples=2
    )
    assert len(result.deletion_curve.step_scores) == 3
    assert len(result.insertion_curve.step_scores) == 3


def test_the_faithfulness_evaluation_runs_on_the_trained_model(fine_tuned: SentimentModel) -> None:
    """All three explainers, the deletion orders, the random orders, the beam and, on the
    short sentence, the exact search, on a real (tiny) transformer."""
    from news_sentiment.evaluation.faithfulness import EvalConfig, evaluate_headline

    config = EvalConfig(beam_size=2)
    for text in (TRICKY_SENTENCES[3], "Operating profit rose ."):
        record = evaluate_headline(text, "smoke:1", fine_tuned, config)

        assert set(record["methods"]) == {"occlusion", "integrated_gradients", "shap", "random"}
        for scores in record["methods"].values():
            for metric in ("comprehensiveness", "sufficiency"):
                assert scores[metric] is None or 0.0 <= scores[metric] <= 1.0
        bounds = record["bounds"]
        assert bounds["lower"] <= bounds["beam_lower"] <= bounds["beam_upper"] <= bounds["upper"]
    assert record["exact"] is not None
    assert record["exact"]["lower"] <= bounds["beam_lower"] + 1e-9
    assert bounds["beam_upper"] <= record["exact"]["upper"] + 1e-9
