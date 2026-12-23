"""Unit and integration tests for explainability, saliency methods, and evaluation metrics."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from news_sentiment.explain import (
    IntegratedGradientsExplainer,
    OcclusionExplainer,
    ShapExplainer,
    TokenAttribution,
    compute_faithfulness_curves,
    compute_jaccard_similarity,
    compute_token_f1,
    explain,
    explain_detailed,
    get_explainer,
    tokenize_with_spans,
)
from news_sentiment.explain.base import Explanation
from news_sentiment.models.base import Prediction, SentimentModel
from news_sentiment.models.vader import VaderModel
from news_sentiment.storage.models import Article, Base
from news_sentiment.storage.repository import ExplanationRepository


@pytest.fixture
def db_session() -> Session:
    """In-memory SQLite session with full schema initialized."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine)
    session = session_factory()
    yield session
    session.close()


def test_tokenize_with_spans() -> None:
    """Tokenize text into words and punctuation while tracking character offsets."""
    text = "Profits jumped 15%!"
    spans = tokenize_with_spans(text)
    assert len(spans) == 5
    tokens = [s.token for s in spans]
    assert tokens == ["Profits", "jumped", "15", "%", "!"]
    assert text[spans[0].start : spans[0].end] == "Profits"
    assert text[spans[1].start : spans[1].end] == "jumped"


def test_tokenize_hyphenated_words() -> None:
    """Verify hyphenated words like 'low-earth' are treated as one token, not splitting '-'."""
    text = "Satellite launched into low-earth orbit."
    spans = tokenize_with_spans(text)
    tokens = [s.token for s in spans]
    assert "low-earth" in tokens
    assert "-" not in tokens


def test_vader_negation_not_good() -> None:
    """Verify leave-one-out occlusion attributes negative weight to 'not' for 'not good'.

    For 'not good', the negative score must be attributed to 'not', and 'good'
    must not be presented as positive.
    """
    model = VaderModel()
    explainer = OcclusionExplainer()
    explanation = explainer.explain("not good", model)

    attr_map = {a.token: a.weight for a in explanation.attributions}
    assert "not" in attr_map
    assert "good" in attr_map

    # 'not' must be strongly negative (inversion driver)
    assert attr_map["not"] < 0.0
    # 'good' must NOT be positive
    assert attr_map["good"] <= 0.0

    # Specifically, occlusion delta: score("not good") - score("good") = -0.3412 - 0.4404 = -0.7816
    assert attr_map["not"] == pytest.approx(-0.7816, abs=0.01)
    assert attr_map["good"] == pytest.approx(-0.3412, abs=0.01)


def test_vader_negation_not_bad() -> None:
    """Verify leave-one-out occlusion attributes positive inversion weight to 'not' in 'not bad'."""
    model = VaderModel()
    explainer = OcclusionExplainer()
    explanation = explainer.explain("not bad", model)

    attr_map = {a.token: a.weight for a in explanation.attributions}
    # score("not bad") is positive (+0.431), score without 'not' ("bad") is negative (-0.5423)
    # delta: +0.431 - (-0.5423) = +0.9733
    assert attr_map["not"] > 0.0
    # 'bad' must NOT be negative in this context
    assert attr_map["bad"] >= 0.0


def test_sign_sanity_checks() -> None:
    """Verify sign consistency: positive words get positive weights, negative words get negative."""
    model = VaderModel()

    # Positive headline
    pos_exp = explain("Profits surged with great results", model, method="occlusion")
    pos_map = {a.token: a.weight for a in pos_exp}
    assert pos_map.get("great", 0.0) > 0.0
    assert pos_map.get("surged", 0.0) >= 0.0

    # Negative headline
    neg_exp = explain("Severe financial crisis and terrible disaster", model, method="occlusion")
    neg_map = {a.token: a.weight for a in neg_exp}
    assert neg_map.get("crisis", 0.0) < 0.0
    assert neg_map.get("terrible", 0.0) < 0.0
    assert neg_map.get("disaster", 0.0) < 0.0


def test_deterministic_outputs_fixed_seed() -> None:
    """Verify explanation methods produce deterministic outputs with fixed inputs."""
    model = VaderModel()
    text = "Tech giants announce massive quarterly dividend boost"

    for method in ["occlusion", "integrated_gradients", "shap"]:
        run1 = explain(text, model, method=method)
        run2 = explain(text, model, method=method)
        assert len(run1) == len(run2)
        for a1, a2 in zip(run1, run2, strict=True):
            assert a1.token == a2.token
            assert a1.weight == pytest.approx(a2.weight, abs=1e-6)


def test_explain_interface() -> None:
    """Test unified explain and explain_detailed interfaces."""
    model = VaderModel()
    text = "Company reported excellent earnings"

    # explain returns list[TokenAttribution]
    attrs = explain(text, model, method="occlusion")
    assert isinstance(attrs, list)
    assert all(isinstance(a, TokenAttribution) for a in attrs)
    assert any(a.token == "excellent" and a.weight > 0.0 for a in attrs)

    # explain_detailed returns Explanation
    det = explain_detailed(text, model, method="integrated_gradients")
    assert det.model_name == "vader"
    assert det.method == "integrated_gradients"
    assert det.prediction_label == "positive"
    assert det.prediction_score > 0.0
    assert len(det.attributions) == len(attrs)


def test_unknown_method_raises() -> None:
    """Raise ValueError when an unsupported explanation method is requested."""
    with pytest.raises(ValueError, match="Unknown explanation method"):
        get_explainer("unknown_method")


def test_faithfulness_curves_and_aopc() -> None:
    """Test deletion and insertion curves calculation and AOPC gain."""
    model = VaderModel()
    text = "Operating profit rose to EUR 13 mn with excellent growth"
    attrs = explain(text, model, method="occlusion")

    res = compute_faithfulness_curves(
        text=text,
        attributions=attrs,
        model=model,
        max_steps=4,
        random_samples=5,
        seed=42,
    )

    assert len(res.deletion_curve.step_scores) == 4
    assert len(res.deletion_curve.score_deltas) == 4
    assert res.deletion_curve.aopc >= 0.0
    assert len(res.insertion_curve.step_scores) == 4
    assert res.insertion_curve.aopc >= 0.0

    # Faithfulness gain should be positive (top tokens degrade score more than random tokens)
    assert res.deletion_aopc_gain > 0.0
    assert res.is_faithful() is True


def test_token_level_f1_plausibility() -> None:
    """Test token-level precision, recall, and F1 plausibility computation."""
    predicted = ["higher", "cooler", "inflation"]
    ground_truth = ["higher", "cooler"]

    prec, rec, f1 = compute_token_f1(predicted, ground_truth)
    assert prec == pytest.approx(2 / 3, abs=0.01)
    assert rec == pytest.approx(1.0, abs=0.01)
    assert f1 == pytest.approx(0.8, abs=0.01)

    # Disjoint tokens
    p0, r0, f0 = compute_token_f1(["apple"], ["orange"])
    assert p0 == 0.0 and r0 == 0.0 and f0 == 0.0

    # Empty tokens
    pe, re, fe = compute_token_f1([], ["orange"])
    assert pe == 0.0 and re == 0.0 and fe == 0.0


def test_jaccard_similarity() -> None:
    """Test top-3 token Jaccard overlap computation."""
    tokens_a = ["profit", "rose", "growth"]
    tokens_b = ["profit", "surged", "growth"]

    jaccard = compute_jaccard_similarity(tokens_a, tokens_b)
    # Intersection = {'profit', 'growth'} (2), Union = {'profit', 'rose', 'growth', 'surged'} (4)
    assert jaccard == pytest.approx(2 / 4, abs=0.01)

    # Identical sets
    assert compute_jaccard_similarity(["a", "b"], ["a", "b"]) == 1.0
    # Disjoint sets
    assert compute_jaccard_similarity(["a"], ["b"]) == 0.0
    # Both empty
    assert compute_jaccard_similarity([], []) == 1.0


def test_database_explanation_caching(db_session: Session) -> None:
    """Test caching explanations in the database and retrieving them without recomputation."""
    article = Article(
        title="European stock indexes rally as inflation moderates",
        normalized_title="european stock indexes rally as inflation moderates",
        url="https://news.example.com/stocks-rally",
        provider="gdelt",
        topic="markets",
        outlet="Reuters",
    )
    db_session.add(article)
    db_session.commit()

    model = VaderModel()

    # 1. Compute and save explanation with article_id
    exp1 = explain_detailed(
        text=article.title,
        model=model,
        method="occlusion",
        article_id=article.id,
        session=db_session,
        use_cache=True,
    )
    assert exp1 is not None

    # Verify saved row in database
    cached_db = ExplanationRepository.get_explanation(
        session=db_session,
        article_id=article.id,
        model_name="vader",
        model_version=model.version,
        method="occlusion",
    )
    assert cached_db is not None
    assert cached_db.prediction_label == exp1.prediction_label
    assert cached_db.prediction_score == pytest.approx(exp1.prediction_score, abs=1e-4)
    assert len(cached_db.attributions) == len(exp1.attributions)

    # 2. Retrieve via explain_detailed with use_cache=True
    exp2 = explain_detailed(
        text=article.title,
        model=model,
        method="occlusion",
        article_id=article.id,
        session=db_session,
        use_cache=True,
    )
    assert exp2.prediction_score == exp1.prediction_score
    assert len(exp2.attributions) == len(exp1.attributions)
    assert [a.token for a in exp2.attributions] == [a.token for a in exp1.attributions]


def test_explanation_cache_keeps_the_approximation_label(db_session: Session) -> None:
    """A cached fallback must come back labelled as an approximation, as it was computed.

    VADER has no gradients, so integrated_gradients falls back to occlusion. The cache
    used to drop that label and return the occlusion weights as if they were real IG.
    """
    article = Article(
        title="Steel output falls as demand weakens",
        normalized_title="steel output falls as demand weakens",
        url="https://news.example.com/steel-output",
        provider="rss",
        topic="markets",
        outlet="Example",
    )
    db_session.add(article)
    db_session.commit()
    model = VaderModel()

    def run() -> Explanation:
        return explain_detailed(
            text=article.title,
            model=model,
            method="integrated_gradients",
            article_id=article.id,
            session=db_session,
            use_cache=True,
        )

    computed = run()
    assert computed.is_approximation is True
    assert computed.approximation_of == "occlusion"

    row = ExplanationRepository.get_explanation(
        session=db_session,
        article_id=article.id,
        model_name="vader",
        model_version=model.version,
        method="integrated_gradients",
    )
    assert row is not None
    assert row.is_approximation is True
    assert row.approximation_of == "occlusion"

    with patch.object(
        IntegratedGradientsExplainer,
        "explain",
        side_effect=AssertionError("must be served from the cache"),
    ):
        cached = run()
    assert cached.is_approximation is True
    assert cached.approximation_of == "occlusion"
    assert cached.attributions == computed.attributions


def test_custom_mock_model_explainers() -> None:
    """Test Integrated Gradients and SHAP explainers on a custom sentiment model."""

    class MockModel(SentimentModel):
        @property
        def name(self) -> str:
            return "mock_model"

        @property
        def version(self) -> str:
            return "1.0.0"

        def predict(self, texts: list[str]) -> list[Prediction]:
            preds = []
            for t in texts:
                t_lower = t.lower()
                if "surge" in t_lower:
                    preds.append(
                        Prediction(
                            label="positive",
                            score=0.8,
                            probabilities={"positive": 0.9, "neutral": 0.1, "negative": 0.0},
                        )
                    )
                elif "drop" in t_lower:
                    preds.append(
                        Prediction(
                            label="negative",
                            score=-0.8,
                            probabilities={"positive": 0.0, "neutral": 0.1, "negative": 0.9},
                        )
                    )
                else:
                    preds.append(
                        Prediction(
                            label="neutral",
                            score=0.0,
                            probabilities={"positive": 0.1, "neutral": 0.8, "negative": 0.1},
                        )
                    )
            return preds

    mock = MockModel()
    text = "Tech profits surge amid strong demand"

    ig_explainer = IntegratedGradientsExplainer()
    ig_exp = ig_explainer.explain(text, mock)
    ig_tokens = {a.token: a.weight for a in ig_exp.attributions}
    assert ig_tokens["surge"] > 0.0

    shap_explainer = ShapExplainer()
    shap_exp = shap_explainer.explain(text, mock)
    shap_tokens = {a.token: a.weight for a in shap_exp.attributions}
    assert shap_tokens["surge"] > 0.0


def test_explainer_empty_text_and_fallbacks() -> None:
    """Verify empty text handling and fallback behaviors in explainers."""

    class DummyModel(SentimentModel):
        @property
        def name(self) -> str:
            return "dummy"

        @property
        def version(self) -> str:
            return "0.1"

        def predict(self, texts: list[str]) -> list[Prediction]:
            return [
                Prediction(
                    label="neutral",
                    score=0.0,
                    probabilities={"positive": 0.0, "neutral": 1.0, "negative": 0.0},
                )
                for _ in texts
            ]

    dummy = DummyModel()
    ig_explainer = IntegratedGradientsExplainer()
    assert ig_explainer.explain("", dummy).attributions == []

    shap_explainer = ShapExplainer()
    assert shap_explainer.explain("", dummy).attributions == []


class _RecordingFixedModel(SentimentModel):
    """Scores every text 0.8 and records what it was asked to score."""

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
        return [
            Prediction(
                label="positive",
                score=0.8,
                probabilities={"positive": 0.8, "neutral": 0.2, "negative": 0.0},
            )
            for _ in texts
        ]


def _score_scorer(model: SentimentModel, full_score: float) -> Any:
    """A "score" target scorer whose full text scores full_score, built without a model call."""
    from news_sentiment.explain.target import TargetScorer

    full = Prediction(
        label="positive",
        score=full_score,
        probabilities={"positive": full_score, "neutral": 1 - full_score, "negative": 0.0},
    )
    return TargetScorer(model=model, target="score", prediction=full)


def _fake_shap(values: list[float], calls: dict[str, Any]) -> Any:
    """A stand-in shap module whose Permutation explainer returns fixed values."""
    import numpy as np  # type: ignore[import-not-found]

    class FakePermutation:
        def __init__(self, fn: Any, background: Any, seed: int | None = None) -> None:
            calls.update(fn=fn, background=background, seed=seed)

        def __call__(self, x: Any, max_evals: int, silent: bool) -> Any:
            calls.update(x=x, max_evals=max_evals)
            n = x.shape[1]
            calls["full"] = calls["fn"](np.ones((1, n)))
            calls["empty"] = calls["fn"](np.zeros((1, n)))
            calls["leave_one_out"] = calls["fn"](1 - np.eye(n))
            return SimpleNamespace(values=np.array([values]))

    return SimpleNamespace(explainers=SimpleNamespace(Permutation=FakePermutation))


def test_run_word_shap_mocked() -> None:
    """The SHAP glue: word-mask game, zero background, fixed seed, exact additivity."""
    import sys
    from unittest.mock import patch

    from news_sentiment.explain.shap_explainer import _run_word_shap
    from tests.tiny_roberta import require_modules

    require_modules("numpy")
    text = "EUR 13.1 mn"
    spans = tokenize_with_spans(text)  # EUR, 13, ., 1, mn
    model = _RecordingFixedModel()
    calls: dict[str, Any] = {}

    with patch.dict(sys.modules, {"shap": _fake_shap([0.1, 0.3, 0.0, 0.2, 0.2], calls)}):
        values = _run_word_shap(text, spans, _score_scorer(model, full_score=0.8))

    assert values == pytest.approx([0.1, 0.3, 0.0, 0.2, 0.2])
    assert calls["background"].tolist() == [[0.0] * 5]
    assert calls["x"].tolist() == [[1.0] * 5]
    assert calls["seed"] == 42
    # Endpoints are fixed: the full text scores full_score, the empty coalition 0.0
    assert calls["full"].tolist() == [0.8]
    assert calls["empty"].tolist() == [0.0]
    assert "" not in model.seen and text not in model.seen
    # Coalitions are rebuilt with the original spacing
    assert model.seen == sorted(["13.1 mn", "EUR .1 mn", "EUR 13 1 mn", "EUR 13. mn", "EUR 13.1"])


def test_run_word_shap_rejects_values_that_break_additivity() -> None:
    import sys
    from unittest.mock import patch

    from news_sentiment.explain.shap_explainer import _run_word_shap
    from tests.tiny_roberta import require_modules

    require_modules("numpy")
    spans = tokenize_with_spans("profit loss")
    fake = _fake_shap([0.65, -0.15], {})

    with patch.dict(sys.modules, {"shap": fake}), pytest.raises(RuntimeError, match="sum"):
        _run_word_shap("profit loss", spans, _score_scorer(_RecordingFixedModel(), 0.8))


def test_shap_explainer_uses_word_shap_and_falls_back_without_shap() -> None:
    import sys
    from unittest.mock import patch

    from tests.tiny_roberta import require_modules

    require_modules("numpy")
    model = _RecordingFixedModel()

    with patch.dict(sys.modules, {"shap": _fake_shap([0.65, 0.15], {})}):
        expl = ShapExplainer().explain("profit  loss", model)
    assert [(a.token, a.weight) for a in expl.attributions] == [("profit", 0.65), ("loss", 0.15)]
    assert expl.method == "shap"
    assert expl.is_approximation is False

    with patch.dict(sys.modules, {"shap": None}):
        fallback = ShapExplainer().explain("profit loss", model)
    assert [a.token for a in fallback.attributions] == ["profit", "loss"]
    assert fallback.is_approximation is True
    assert fallback.approximation_of == "occlusion"


class _PipeModel(SentimentModel):
    """Test double that exposes a (mock) HF pipeline, as HFTransformerModel does."""

    def __init__(self, name: str = "pipemodel") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return "1.0"

    def predict(self, texts: list[str]) -> list[Prediction]:
        return [
            Prediction(
                label="positive",
                score=0.8,
                probabilities={"positive": 0.8, "neutral": 0.2, "negative": 0.0},
            )
            for _ in texts
        ]


def _mock_captum_ig(
    token_weights: list[float],
    offsets: list[tuple[int, int]],
    special_mask: list[int],
    label2id: dict[str, int] | None = None,
    pad_token_id: int | None = None,
    is_fast: bool = True,
) -> tuple[dict[str, Any], Any, Any, Any]:
    """Mock torch / captum / tokenizer so _run_captum_ig returns the given piece weights."""
    from unittest.mock import MagicMock

    mock_torch = MagicMock()
    mock_probs = MagicMock()
    mock_probs.shape = [1, 3]
    mock_probs.__getitem__ = MagicMock(return_value=MagicMock(__sub__=lambda s, o: MagicMock()))
    mock_torch.softmax.return_value = mock_probs

    mock_lig = MagicMock()
    mock_attr_tensor = MagicMock()
    detached = mock_attr_tensor.sum.return_value.squeeze.return_value.detach.return_value
    detached.cpu.return_value.numpy.return_value = token_weights
    mock_lig.attribute.return_value = (mock_attr_tensor, MagicMock())  # (attributions, delta)
    mock_captum_attr = MagicMock()
    mock_captum_attr.LayerIntegratedGradients.return_value = mock_lig

    hf_model = MagicMock()
    if label2id is not None:
        hf_model.config.label2id = label2id

    input_ids = MagicMock()
    offset_mapping = MagicMock()
    offset_mapping.squeeze.return_value.tolist.return_value = [list(o) for o in offsets]
    special = MagicMock()
    special.squeeze.return_value.tolist.return_value = special_mask
    tokenizer = MagicMock()
    tokenizer.is_fast = is_fast
    tokenizer.pad_token_id = pad_token_id
    tokenizer.return_value = {
        "input_ids": input_ids,
        "attention_mask": MagicMock(),
        "offset_mapping": offset_mapping,
        "special_tokens_mask": special,
    }

    pipe = MagicMock()
    pipe.model = hf_model
    pipe.tokenizer = tokenizer
    modules = {
        "torch": mock_torch,
        "captum": MagicMock(),
        "captum.attr": mock_captum_attr,
        "transformers": MagicMock(),
    }
    return modules, pipe, mock_lig, mock_torch


def test_run_captum_ig_mocked() -> None:
    """Captum path: special tokens and zero-width pieces are skipped, pieces map to words."""
    import sys
    from unittest.mock import patch

    from news_sentiment.explain.integrated_gradients import _run_captum_ig

    model = _PipeModel()
    assert _run_captum_ig("test", model) is None  # no pipeline

    # <s> surge profit (zero-width) </s>: the special and zero-width weights must not leak
    modules, pipe, _, _ = _mock_captum_ig(
        token_weights=[9.0, 0.45, 0.25, 7.0, 9.0],
        offsets=[(0, 0), (0, 5), (6, 12), (12, 12), (0, 0)],
        special_mask=[1, 0, 0, 0, 1],
    )
    model._pipeline = pipe  # type: ignore[attr-defined]

    with patch.dict(sys.modules, modules):
        attrs = _run_captum_ig("surge profit", model)
        assert attrs == [
            TokenAttribution(token="surge", weight=0.45),
            TokenAttribution(token="profit", weight=0.25),
        ]
        _, kwargs = pipe.tokenizer.call_args
        assert kwargs["return_offsets_mapping"] is True
        assert kwargs["return_special_tokens_mask"] is True

        expl = IntegratedGradientsExplainer().explain("surge  profit", model)
        assert expl.attributions == attrs
        assert expl.method == "integrated_gradients"
        assert expl.is_approximation is False


def test_captum_ig_finbert_label2id_and_baseline() -> None:
    """FinBERT label order from config; WordPiece merges by offsets; baseline keeps specials."""
    import sys
    from unittest.mock import patch

    from news_sentiment.explain.integrated_gradients import _run_captum_ig

    # [CLS] un ##bel ##ievable [SEP]
    modules, pipe, mock_lig, mock_torch = _mock_captum_ig(
        token_weights=[5.0, 0.1, 0.4, 0.2, 5.0],
        offsets=[(0, 0), (0, 2), (2, 5), (5, 12), (0, 0)],
        special_mask=[1, 0, 0, 0, 1],
        label2id={"positive": 0, "negative": 1, "neutral": 2},
        pad_token_id=0,
    )
    model = _PipeModel(name="finbert")
    model._pipeline = pipe  # type: ignore[attr-defined]

    with patch.dict(sys.modules, modules):
        attrs = _run_captum_ig("unbelievable", model)
        assert attrs is not None
        assert [a.token for a in attrs] == ["unbelievable"]
        assert attrs[0].weight == pytest.approx(0.7, abs=1e-4)

    encoded = pipe.tokenizer.return_value
    input_ids = encoded["input_ids"]
    # Attribution goes to the word embeddings, not the whole embeddings module
    layer = modules["captum.attr"].LayerIntegratedGradients.call_args.args[1]
    assert layer is pipe.model.get_input_embeddings.return_value
    # Baseline: <pad> (id 0) for word pieces, special tokens kept from the input
    mock_torch.full_like.assert_called_with(input_ids, 0)
    mock_torch.where.assert_called_once_with(
        encoded["special_tokens_mask"].bool.return_value,
        input_ids,
        mock_torch.full_like.return_value,
    )
    _, kwargs = mock_lig.attribute.call_args
    assert kwargs["baselines"] is mock_torch.where.return_value


def test_captum_ig_skips_special_tokens_by_mask_not_by_offsets() -> None:
    """A special token is skipped because the mask says so, even if its span is not empty.

    Fast tokenizers usually give special tokens the span (0, 0), which the zero-width check
    would drop anyway; this case gives them real spans, so only the mask can skip them.
    """
    import sys
    from unittest.mock import patch

    from news_sentiment.explain.integrated_gradients import _run_captum_ig

    modules, pipe, _, _ = _mock_captum_ig(
        token_weights=[9.0, 0.45, 0.25, 9.0],
        offsets=[(0, 5), (0, 5), (6, 12), (6, 12)],
        special_mask=[1, 0, 0, 1],
    )
    model = _PipeModel()
    model._pipeline = pipe  # type: ignore[attr-defined]

    with patch.dict(sys.modules, modules):
        attrs = _run_captum_ig("surge profit", model)

    assert attrs == [
        TokenAttribution(token="surge", weight=0.45),
        TokenAttribution(token="profit", weight=0.25),
    ]


def test_captum_ig_maps_bpe_pieces_by_offsets() -> None:
    """RoBERTa BPE: the first word has no "Ġ" marker and must not raise IndexError."""
    import sys
    from unittest.mock import patch

    from news_sentiment.explain.integrated_gradients import _run_captum_ig

    # <s> low - earth Ġorbit </s>  ->  words "low-earth", "orbit"
    modules, pipe, _, _ = _mock_captum_ig(
        token_weights=[0.0, 0.2, 0.05, 0.15, 0.4, 0.0],
        offsets=[(0, 0), (0, 3), (3, 4), (4, 9), (10, 15), (0, 0)],
        special_mask=[1, 0, 0, 0, 0, 1],
    )
    model = _PipeModel()
    model._pipeline = pipe  # type: ignore[attr-defined]

    with patch.dict(sys.modules, modules):
        attrs = _run_captum_ig("low-earth orbit", model)

    assert attrs is not None
    assert [a.token for a in attrs] == ["low-earth", "orbit"]
    assert [a.weight for a in attrs] == pytest.approx([0.4, 0.4])


def test_captum_ig_needs_a_fast_tokenizer() -> None:
    import sys
    from unittest.mock import patch

    from news_sentiment.explain.integrated_gradients import _run_captum_ig

    modules, pipe, mock_lig, _ = _mock_captum_ig([0.1], [(0, 5)], [0], is_fast=False)
    model = _PipeModel()
    model._pipeline = pipe  # type: ignore[attr-defined]

    with patch.dict(sys.modules, modules):
        assert _run_captum_ig("surge", model) is None
    mock_lig.attribute.assert_not_called()


def test_captum_ig_logs_why_it_falls_back(caplog: pytest.LogCaptureFixture) -> None:
    """A transformer model that cannot get real IG must say why, not fall back silently."""
    import logging
    import sys
    from unittest.mock import patch

    from news_sentiment.explain.integrated_gradients import _run_captum_ig

    model = _PipeModel()
    modules, pipe, _, _ = _mock_captum_ig(
        token_weights=[0.4], offsets=[(0, 5)], special_mask=[0], is_fast=False
    )
    model._pipeline = pipe  # type: ignore[attr-defined]

    with caplog.at_level(logging.WARNING, logger="news_sentiment.explain.integrated_gradients"):
        with patch.dict(sys.modules, modules):
            assert _run_captum_ig("surge", model) is None
        assert "fast tokenizer" in caplog.text

        caplog.clear()
        with patch.dict(sys.modules, {**modules, "captum.attr": None}):
            assert _run_captum_ig("surge", model) is None
        assert "captum" in caplog.text.lower()


def test_captum_ig_raises_when_a_piece_lands_on_no_word() -> None:
    """An alignment error is a bug: it must surface, not turn into a silent fallback."""
    import sys
    from unittest.mock import patch

    from news_sentiment.explain.integrated_gradients import _run_captum_ig

    # The middle piece covers only the space between the two words
    modules, pipe, _, _ = _mock_captum_ig(
        token_weights=[0.1, 0.2, 0.3],
        offsets=[(0, 5), (5, 6), (6, 12)],
        special_mask=[0, 0, 0],
    )
    model = _PipeModel()
    model._pipeline = pipe  # type: ignore[attr-defined]

    with patch.dict(sys.modules, modules), pytest.raises(ValueError, match="overlaps no word"):
        _run_captum_ig("surge profit", model)


def test_explainer_fallback_sign_matches_occlusion() -> None:
    """Verify explainer fallback does not flip signs on AI safety headline."""
    text = "AI safety research institute established with $50 million non-profit endowment"
    model = VaderModel()
    occ = OcclusionExplainer().explain(text, model)
    ig = IntegratedGradientsExplainer().explain(text, model)
    shap = ShapExplainer().explain(text, model)

    occ_weights = [a.weight for a in occ.attributions]
    ig_weights = [a.weight for a in ig.attributions]
    shap_weights = [a.weight for a in shap.attributions]

    assert len(occ_weights) == len(ig_weights) == len(shap_weights)

    for o_w, ig_w in zip(occ_weights, ig_weights, strict=True):
        if o_w != 0:
            assert (o_w > 0) == (ig_w > 0), f"Sign mismatch: occlusion={o_w}, ig={ig_w}"
        assert -1.0 <= ig_w <= 1.0

    for o_w, sh_w in zip(occ_weights, shap_weights, strict=True):
        if o_w != 0:
            assert (o_w > 0) == (sh_w > 0), f"Sign mismatch: occlusion={o_w}, shap={sh_w}"
        assert -1.0 <= sh_w <= 1.0


def test_explainer_fallback_property_test_phrasebank() -> None:
    """Property test over 200 Financial PhraseBank sentences checking sign match with occlusion."""
    import json
    from pathlib import Path

    train_path = Path("data/benchmarks/financial_phrasebank/train.jsonl")
    sentences: list[str] = []
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                sentences.append(item["text"])
            if len(sentences) >= 200:
                break

    model = VaderModel()
    ig_explainer = IntegratedGradientsExplainer()
    shap_explainer = ShapExplainer()
    occ_explainer = OcclusionExplainer()

    for text in sentences:
        occ = occ_explainer.explain(text, model)
        ig = ig_explainer.explain(text, model)
        shap = shap_explainer.explain(text, model)

        for o_a, ig_a in zip(occ.attributions, ig.attributions, strict=True):
            if o_a.weight != 0 and ig_a.weight != 0:
                assert (o_a.weight > 0) == (ig_a.weight > 0), (
                    f"IG sign mismatch on '{text}': occ={o_a.weight}, ig={ig_a.weight}"
                )
            assert -1.0 <= ig_a.weight <= 1.0

        for o_a, sh_a in zip(occ.attributions, shap.attributions, strict=True):
            if o_a.weight != 0 and sh_a.weight != 0:
                assert (o_a.weight > 0) == (sh_a.weight > 0), (
                    f"SHAP sign mismatch on '{text}': occ={o_a.weight}, shap={sh_a.weight}"
                )
            assert -1.0 <= sh_a.weight <= 1.0
