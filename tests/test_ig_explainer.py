"""Integrated Gradients on a tiny random RoBERTa: word alignment and RoBERTa-style input."""

from pathlib import Path

import pytest

from news_sentiment.explain import IntegratedGradientsExplainer, tokenize_with_spans
from news_sentiment.models.base import SentimentModel
from tests.explain_cases import COMPANYS, TRICKY_SENTENCES
from tests.tiny_roberta import build_tiny_classifier, require_ml_stack


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> SentimentModel:
    require_ml_stack()
    from news_sentiment.models.registry import FINE_TUNED_LABEL_MAPPING
    from news_sentiment.models.transformer import HFTransformerModel

    model_dir: Path = build_tiny_classifier(tmp_path_factory.mktemp("tiny_ig"))
    return HFTransformerModel(
        model_id=str(model_dir),
        name="tiny",
        label_mapping=FINE_TUNED_LABEL_MAPPING,  # type: ignore[arg-type]
    )


def test_ig_handles_first_token_without_space_marker(tiny_model: SentimentModel) -> None:
    """RoBERTa's first word has no "Ġ" marker; that used to raise IndexError."""
    expl = IntegratedGradientsExplainer(n_steps=8).explain(COMPANYS, tiny_model)
    assert expl.attributions


@pytest.mark.parametrize("text", TRICKY_SENTENCES)
def test_ig_follows_the_alignment_rule(tiny_model: SentimentModel, text: str) -> None:
    expl = IntegratedGradientsExplainer(n_steps=8).explain(text, tiny_model)

    assert [a.token for a in expl.attributions] == [s.token for s in tokenize_with_spans(text)]
    assert expl.is_approximation is False
