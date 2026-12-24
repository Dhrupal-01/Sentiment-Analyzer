"""HFTransformerModel.batch_size: unset for the website, set by the faithfulness run on a GPU."""

from pathlib import Path
from typing import Any

import pytest

from news_sentiment.models.transformer import HFTransformerModel
from tests.explain_cases import TRICKY_SENTENCES
from tests.tiny_roberta import build_tiny_classifier, require_ml_stack


def _recording_factory(calls: list[dict[str, Any]]) -> Any:
    def factory(model_id: str, revision: str) -> Any:
        def pipe(texts: list[str], **kwargs: Any) -> list[list[dict[str, Any]]]:
            calls.append(kwargs)
            return [[{"label": "positive", "score": 1.0}] for _ in texts]

        return pipe

    return factory


def test_the_pipeline_gets_no_batch_size_by_default() -> None:
    calls: list[dict[str, Any]] = []
    model = HFTransformerModel("m", pipeline_factory=_recording_factory(calls))

    model.predict(["a", "b"])

    assert model.batch_size is None
    assert calls == [{}]


def test_a_batch_size_is_passed_to_the_pipeline() -> None:
    calls: list[dict[str, Any]] = []
    model = HFTransformerModel("m", pipeline_factory=_recording_factory(calls))
    model.batch_size = 64

    model.predict(["a", "b"])

    assert calls == [{"batch_size": 64}]


def test_batching_does_not_change_the_probabilities(tmp_path: Path) -> None:
    """Batched texts are padded to the longest; the attention mask keeps padding out."""
    require_ml_stack()
    from news_sentiment.models.registry import FINE_TUNED_LABEL_MAPPING

    model_dir = build_tiny_classifier(tmp_path, initializer_range=0.2)
    texts = [*TRICKY_SENTENCES, "Profit rose .", ""]
    one_by_one = HFTransformerModel(
        str(model_dir),
        label_mapping=FINE_TUNED_LABEL_MAPPING,  # type: ignore[arg-type]
    ).predict(texts)
    batched_model = HFTransformerModel(
        str(model_dir),
        label_mapping=FINE_TUNED_LABEL_MAPPING,  # type: ignore[arg-type]
    )
    batched_model.batch_size = 4
    batched = batched_model.predict(texts)

    for a, b in zip(one_by_one, batched, strict=True):
        assert a.label == b.label
        for label in ("positive", "neutral", "negative"):
            assert a.probabilities[label] == pytest.approx(b.probabilities[label], abs=1e-5)
