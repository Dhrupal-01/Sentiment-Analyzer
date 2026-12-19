"""SHAP over words: one player per word of tokenize_with_spans, exact additivity."""

import math
import re

import pytest

from news_sentiment.explain import ShapExplainer, tokenize_with_spans
from news_sentiment.explain.tokenizer import normalize_whitespace
from news_sentiment.models.base import Prediction, SentimentModel
from tests.explain_cases import TRICKY_SENTENCES
from tests.tiny_roberta import require_modules

LEXICON = {"rose": 0.6, "bullish": 0.8, "positive": 0.5, "income": 0.3, "loans": -0.2}


class LexiconModel(SentimentModel):
    """Non-additive test double; records every text it scores."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    @property
    def name(self) -> str:
        return "lexicon"

    @property
    def version(self) -> str:
        return "1.0"

    def predict(self, texts: list[str]) -> list[Prediction]:
        self.seen.extend(texts)
        out = []
        for t in texts:
            raw = sum(LEXICON.get(w.lower(), 0.0) for w in re.findall(r"\w+", t))
            # Rewards the original spacing of "13.1", so re-spaced text would score differently
            score = math.tanh(raw + (0.25 if "13.1" in t else 0.0))
            pos, neg = max(score, 0.0), max(-score, 0.0)
            out.append(
                Prediction(
                    label="positive" if score > 0 else "negative",
                    score=score,
                    probabilities={"positive": pos, "neutral": 1 - pos - neg, "negative": neg},
                )
            )
        return out


class PipelineLexiconModel(LexiconModel):
    """Same model, but exposing a _pipeline attribute like HF transformer models do."""

    _pipeline = object()


@pytest.fixture(autouse=True)
def _shap_installed() -> None:
    require_modules("shap", "numpy")


@pytest.mark.parametrize("model_cls", [LexiconModel, PipelineLexiconModel])
@pytest.mark.parametrize("text", TRICKY_SENTENCES)
def test_shap_follows_the_alignment_rule(model_cls: type[LexiconModel], text: str) -> None:
    expl = ShapExplainer().explain(text, model_cls())

    assert [a.token for a in expl.attributions] == [s.token for s in tokenize_with_spans(text)]
    assert expl.is_approximation is False
    assert expl.approximation_of is None


@pytest.mark.parametrize("text", TRICKY_SENTENCES)
def test_shap_values_sum_to_score_minus_empty_score(text: str) -> None:
    model = LexiconModel()
    expl = ShapExplainer().explain(text, model)

    expected = model.predict_one(normalize_whitespace(text)).score - 0.0
    total = sum(a.weight for a in expl.attributions)
    # weights are rounded to 4 decimals each
    assert total == pytest.approx(expected, abs=1e-4 * len(expl.attributions))


def test_shap_never_scores_the_empty_text() -> None:
    model = LexiconModel()
    ShapExplainer().explain(TRICKY_SENTENCES[0], model)

    assert "" not in model.seen
    assert not any("13 . 1" in t for t in model.seen)
