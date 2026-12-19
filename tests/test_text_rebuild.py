"""Perturbed texts keep the original spacing, so explanations measure words, not spacing."""

import json
from pathlib import Path

import pytest

from news_sentiment.explain import OcclusionExplainer, TokenAttribution, compute_faithfulness_curves
from news_sentiment.explain.tokenizer import (
    normalize_whitespace,
    rebuild_text,
    remove_token_by_span,
    tokenize_with_spans,
)
from news_sentiment.models.base import Prediction, SentimentModel
from tests.explain_cases import DECIMAL, TRICKY_SENTENCES


class RecordingModel(SentimentModel):
    """Deterministic test double that records every text it is asked to score."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    @property
    def name(self) -> str:
        return "recording"

    @property
    def version(self) -> str:
        return "1.0"

    def predict(self, texts: list[str]) -> list[Prediction]:
        self.seen.extend(texts)
        out = []
        for t in texts:
            score = (len(t) % 7) / 7 - 0.4
            pos = max(score, 0.0)
            neg = max(-score, 0.0)
            out.append(
                Prediction(
                    label="positive" if score > 0 else "negative",
                    score=score,
                    probabilities={"positive": pos, "neutral": 1 - pos - neg, "negative": neg},
                )
            )
        return out


def test_keeping_all_words_returns_text_exactly() -> None:
    for text in TRICKY_SENTENCES:
        spans = tokenize_with_spans(text)
        assert rebuild_text(text, spans, set(range(len(spans)))) == text


def test_adjacent_words_keep_original_gap() -> None:
    spans = tokenize_with_spans(DECIMAL)
    idx = [s.token for s in spans].index("13")
    # "13", ".", "1" touch in the original, so no space is added between them
    assert rebuild_text(DECIMAL, spans, {idx, idx + 1, idx + 2}) == "13.1"
    # "EUR" and "13" were separated by one space in the original
    assert rebuild_text(DECIMAL, spans, {idx - 1, idx}) == "EUR 13"


def test_removed_words_are_joined_with_one_space() -> None:
    spans = tokenize_with_spans(DECIMAL)
    idx = [s.token for s in spans].index("13")
    assert rebuild_text(DECIMAL, spans, {idx, idx + 2}) == "13 1"
    assert rebuild_text(DECIMAL, spans, {0, len(spans) - 1}) == "Operating ."


def test_keeping_no_words_returns_empty_text() -> None:
    spans = tokenize_with_spans(DECIMAL)
    assert rebuild_text(DECIMAL, spans, set()) == ""


def test_dropping_one_word_matches_remove_token_by_span() -> None:
    """Checked on every Financial PhraseBank test sentence and every word in it."""
    path = Path("data/benchmarks/financial_phrasebank/test.jsonl")
    texts = [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]
    for text in [normalize_whitespace(t) for t in texts] + TRICKY_SENTENCES:
        spans = tokenize_with_spans(text)
        everything = set(range(len(spans)))
        for i, span in enumerate(spans):
            assert rebuild_text(text, spans, everything - {i}) == remove_token_by_span(text, span)


def test_normalize_whitespace_collapses_runs() -> None:
    assert normalize_whitespace("  Net income  rose \n\t to EUR 6.8 mn ") == (
        "Net income rose to EUR 6.8 mn"
    )


def test_explainer_scores_text_with_collapsed_whitespace() -> None:
    model = RecordingModel()
    OcclusionExplainer().explain(DECIMAL.replace(" mn", "   mn"), model)
    assert model.seen
    assert all("  " not in t for t in model.seen)


def test_faithfulness_curves_keep_original_spacing() -> None:
    spans = tokenize_with_spans(DECIMAL)
    idx = [s.token for s in spans].index("13")
    top3 = {idx, idx + 1, idx + 2}
    attrs = [
        TokenAttribution(token=s.token, weight=1.0 if i in top3 else 0.0)
        for i, s in enumerate(spans)
    ]
    model = RecordingModel()

    compute_faithfulness_curves(DECIMAL, attrs, model, max_steps=3, random_samples=2)

    assert "13.1" in model.seen  # insertion of the top three words
    assert not any("13 . 1" in t for t in model.seen)


def test_faithfulness_curves_collapse_whitespace_first() -> None:
    spans = tokenize_with_spans(DECIMAL)
    attrs = [TokenAttribution(token=s.token, weight=float(i)) for i, s in enumerate(spans)]
    model = RecordingModel()

    compute_faithfulness_curves(DECIMAL.replace(" mn", "   mn"), attrs, model, random_samples=1)

    assert model.seen[0] == DECIMAL
    assert all("  " not in t for t in model.seen)


def test_faithfulness_rejects_attributions_that_do_not_match_words() -> None:
    spans = tokenize_with_spans(DECIMAL)
    attrs = [TokenAttribution(token=s.token, weight=0.1) for s in spans]

    with pytest.raises(ValueError, match="attributions"):
        compute_faithfulness_curves(DECIMAL, attrs[:-1], RecordingModel())

    shifted = [TokenAttribution(token=a.token.upper(), weight=a.weight) for a in attrs]
    with pytest.raises(ValueError, match="attributions"):
        compute_faithfulness_curves(DECIMAL, shifted, RecordingModel())
