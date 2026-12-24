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

    # initializer_range=0.2: random weights large enough that the score depends on the input
    # (at the default 0.02 every text scores about 0.008 and the completeness test is moot)
    model_dir: Path = build_tiny_classifier(
        tmp_path_factory.mktemp("tiny_ig"), initializer_range=0.2
    )
    return HFTransformerModel(
        model_id=str(model_dir),
        name="tiny",
        label_mapping=FINE_TUNED_LABEL_MAPPING,  # type: ignore[arg-type]
    )


def test_ig_handles_first_token_without_space_marker(tiny_model: SentimentModel) -> None:
    """RoBERTa's first word has no "Ġ" marker; that used to raise IndexError."""
    expl = IntegratedGradientsExplainer(n_steps=8).explain(COMPANYS, tiny_model)
    assert expl.attributions
    # The occlusion fallback also returns attributions; it must not be what ran here
    assert expl.is_approximation is False


@pytest.mark.parametrize("text", TRICKY_SENTENCES)
def test_ig_follows_the_alignment_rule(tiny_model: SentimentModel, text: str) -> None:
    expl = IntegratedGradientsExplainer(n_steps=8).explain(text, tiny_model)

    assert [a.token for a in expl.attributions] == [s.token for s in tokenize_with_spans(text)]
    assert expl.is_approximation is False


def _baseline_score(model: SentimentModel, text: str) -> float:
    """score(baseline): special tokens as in the input, <pad> for every other piece.

    Computed independently of the explainer: the model is fed the baseline's word
    embeddings with the input's attention mask, as Layer IG on the input embeddings does.
    """
    import torch

    pipe = model._get_pipeline()  # type: ignore[attr-defined]
    hf_model, tokenizer = pipe.model, pipe.tokenizer
    enc = tokenizer(text, return_tensors="pt", return_special_tokens_mask=True)
    ids = enc["input_ids"]
    keep = enc["special_tokens_mask"].bool()
    baseline_ids = torch.where(keep, ids, torch.full_like(ids, tokenizer.pad_token_id))
    with torch.no_grad():
        embeds = hf_model.get_input_embeddings()(baseline_ids)
        logits = hf_model(inputs_embeds=embeds, attention_mask=enc["attention_mask"]).logits
    probs = torch.softmax(logits, dim=-1)[0]
    label2id = hf_model.config.label2id
    return float(probs[label2id["positive"]] - probs[label2id["negative"]])


@pytest.mark.parametrize("text", TRICKY_SENTENCES)
def test_ig_gives_special_tokens_zero(tiny_model: SentimentModel, text: str) -> None:
    """The baseline keeps <s> and </s>, so no attribution can leak onto them."""
    from news_sentiment.explain.integrated_gradients import _captum_piece_attributions

    ig = _captum_piece_attributions(text, tiny_model, n_steps=64)

    assert ig is not None
    special_weights = [w for w, m in zip(ig.weights, ig.special_mask, strict=True) if m]
    assert len(special_weights) == 2
    assert special_weights == [0.0, 0.0]


@pytest.mark.parametrize("text", TRICKY_SENTENCES)
def test_ig_word_weights_sum_to_score_minus_baseline(tiny_model: SentimentModel, text: str) -> None:
    """Completeness: sum of word weights == score(text) - score(baseline). The tolerance is
    fixed: Captum's convergence delta scored another baseline on RoBERTa (ADR-066), so as a
    tolerance it accepted almost anything. The explainer's own measure of the error is
    checked too."""
    from news_sentiment.explain.alignment import align_to_words
    from news_sentiment.explain.integrated_gradients import _captum_piece_attributions

    ig = _captum_piece_attributions(text, tiny_model, n_steps=64)
    assert ig is not None
    pieces = [
        (start, end, w)
        for (start, end), special, w in zip(ig.offsets, ig.special_mask, ig.weights, strict=True)
        if not special and end > start
    ]
    # Unrounded word weights, exactly as the explainer computes them before rounding
    word_weights = align_to_words(tokenize_with_spans(text), pieces)

    expected = tiny_model.predict_one(text).score - _baseline_score(tiny_model, text)
    assert sum(word_weights) == pytest.approx(expected, abs=1e-3)
    assert ig.endpoint_gap == pytest.approx(expected, abs=1e-5)
    assert ig.sum_error == pytest.approx(sum(ig.weights) - expected, abs=1e-5)


def test_the_tiny_model_depends_on_its_input(tiny_model: SentimentModel) -> None:
    """Completeness is meaningless if the model ignores its input, so the sentences must move
    its score away from the baseline. Checked over all of them, not per sentence: the random
    model's vocabulary comes from the PhraseBank train file, so any one sentence can land near
    its baseline by chance when that file changes."""
    gaps = [
        abs(tiny_model.predict_one(t).score - _baseline_score(tiny_model, t))
        for t in TRICKY_SENTENCES
    ]

    assert max(gaps) > 0.05
    assert all(gap > 0 for gap in gaps)
