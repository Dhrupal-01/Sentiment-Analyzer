"""Tests for sentiment models, registry, transformer wrappers, and statistical metrics."""

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from news_sentiment.models.base import Prediction, SentimentModel
from news_sentiment.models.metrics import (
    compare_model_predictions,
    compute_agreement_rate,
    compute_cohen_kappa,
)
from news_sentiment.models.pipeline import InferencePipeline
from news_sentiment.models.registry import (
    get_model,
    get_model_domain,
    list_models,
    register_model,
)
from news_sentiment.models.transformer import HFTransformerModel
from news_sentiment.models.vader import VaderModel
from news_sentiment.storage.database import init_db
from news_sentiment.storage.models import Article
from news_sentiment.storage.models import Prediction as DBPrediction


class MockSentimentModel(SentimentModel):
    """Mock model with deterministic responses for tests."""

    def __init__(self, name: str, fixed_label: str = "positive", score: float = 0.8) -> None:
        self._name = name
        self.fixed_label = fixed_label
        self.fixed_score = score

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return "1.0.0-mock"

    def predict(self, texts: list[str]) -> list[Prediction]:
        return [
            Prediction(
                label=self.fixed_label,  # type: ignore[arg-type]
                score=self.fixed_score,
                probabilities={"positive": 0.8, "neutral": 0.1, "negative": 0.1},
            )
            for _ in texts
        ]


# ---------------------------------------------------------------------------
# Prediction Dataclass & Validation
# ---------------------------------------------------------------------------


def test_prediction_dataclass_clamping() -> None:
    """Verify continuous score clamping to [-1.0, 1.0]."""
    pred_high = Prediction(
        label="positive",
        score=2.5,
        probabilities={"positive": 1.0, "neutral": 0.0, "negative": 0.0},
    )
    assert pred_high.score == 1.0

    pred_low = Prediction(
        label="negative",
        score=-1.8,
        probabilities={"positive": 0.0, "neutral": 0.0, "negative": 1.0},
    )
    assert pred_low.score == -1.0


# ---------------------------------------------------------------------------
# VADER Model Tests
# ---------------------------------------------------------------------------


def test_vader_model_metadata() -> None:
    """Verify VADER model properties."""
    vader = VaderModel()
    assert vader.name == "vader"
    assert vader.version == "3.3.2"


def test_vader_model_predictions() -> None:
    """Verify VADER classification and score boundaries."""
    vader = VaderModel()

    # Positive headline
    res_pos = vader.predict_one("Company achieves record high revenue and excellent stock profits!")
    assert res_pos.label == "positive"
    assert res_pos.score >= 0.05
    assert res_pos.probabilities["positive"] > 0
    assert "positive" in res_pos.probabilities

    # Negative headline
    res_neg = vader.predict_one("Catastrophic loss and terrible financial collapse reported.")
    assert res_neg.label == "negative"
    assert res_neg.score <= -0.05
    assert res_neg.probabilities["negative"] > 0

    # Neutral headline
    res_neu = vader.predict_one("The committee will convene on Tuesday afternoon.")
    assert res_neu.label == "neutral"
    assert -0.05 < res_neu.score < 0.05


def test_vader_threshold_boundaries() -> None:
    """Verify exact threshold boundaries of +/- 0.05."""
    vader = VaderModel(pos_threshold=0.05, neg_threshold=-0.05)

    # Empty string is neutral
    res_empty = vader.predict_one("")
    assert res_empty.label == "neutral"
    assert res_empty.score == 0.0


# ---------------------------------------------------------------------------
# Transformer Model Wrapper Tests
# ---------------------------------------------------------------------------


def test_transformer_wrapper_missing_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify clear error message when torch or transformers are missing."""
    model = HFTransformerModel(model_id="test/model")

    # Force import to fail
    import builtins

    real_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("torch", "transformers"):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)

    with pytest.raises(RuntimeError, match="Install the ML extra"):
        model.predict(["Sample headline text"])


def test_transformer_wrapper_mock_pipeline() -> None:
    """Verify transformer scoring logic: score = P(pos) - P(neg)."""

    # Mock pipeline returns probabilities
    def mock_pipeline_factory(model_id: str, revision: str) -> Any:
        def _pipeline(texts: list[str]) -> list[list[dict[str, Any]]]:
            # For each text, return simulated label distributions
            return [
                [
                    {"label": "LABEL_2", "score": 0.85},  # positive
                    {"label": "LABEL_1", "score": 0.10},  # neutral
                    {"label": "LABEL_0", "score": 0.05},  # negative
                ]
                for _ in texts
            ]

        return _pipeline

    model = HFTransformerModel(
        model_id="cardiffnlp/twitter-roberta-base-sentiment-latest",
        name="roberta",
        pipeline_factory=mock_pipeline_factory,
    )

    preds = model.predict(["Markets are booming today"])
    assert len(preds) == 1
    p = preds[0]

    assert p.label == "positive"
    # P(pos) - P(neg) = 0.85 - 0.05 = 0.80
    assert abs(p.score - 0.80) < 1e-4
    assert abs(p.probabilities["positive"] - 0.85) < 1e-4
    assert abs(p.probabilities["negative"] - 0.05) < 1e-4
    assert abs(p.probabilities["neutral"] - 0.10) < 1e-4


def test_transformer_wrapper_finbert_labels() -> None:
    """Verify FinBERT label mappings (LABEL_0=pos, LABEL_1=neg, LABEL_2=neu)."""

    def mock_pipeline_factory(model_id: str, revision: str) -> Any:
        def _pipeline(texts: list[str]) -> list[list[dict[str, Any]]]:
            return [
                [
                    {"label": "LABEL_0", "score": 0.10},  # positive
                    {"label": "LABEL_1", "score": 0.70},  # negative
                    {"label": "LABEL_2", "score": 0.20},  # neutral
                ]
            ]

        return _pipeline

    model = HFTransformerModel(
        model_id="ProsusAI/finbert",
        name="finbert",
        pipeline_factory=mock_pipeline_factory,
    )

    preds = model.predict(["Earnings dropped sharply by 40%"])
    assert len(preds) == 1
    p = preds[0]

    assert p.label == "negative"
    # P(pos) - P(neg) = 0.10 - 0.70 = -0.60
    assert abs(p.score - (-0.60)) < 1e-4


def test_transformer_empty_texts() -> None:
    """Verify predict([]) returns empty list."""
    model = HFTransformerModel(model_id="test/model")
    assert model.predict([]) == []


@pytest.mark.slow
@pytest.mark.enable_socket  # downloads from the Hugging Face Hub; addopts blocks sockets
def test_pinned_roberta_real_inference_slow() -> None:
    """Slow integration test loading real pinned RoBERTa model from HF Hub."""
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    from news_sentiment.models.registry import ROBERTA_REVISION

    model = HFTransformerModel(
        model_id="cardiffnlp/twitter-roberta-base-sentiment-latest",
        revision=ROBERTA_REVISION,
        name="roberta",
    )
    res = model.predict(["Exceptional technological innovation announced!"])
    assert len(res) == 1
    assert res[0].label in ("positive", "neutral", "negative")
    assert -1.0 <= res[0].score <= 1.0


@pytest.mark.slow
@pytest.mark.enable_socket  # downloads from the Hugging Face Hub; addopts blocks sockets
def test_pinned_finbert_real_inference_slow() -> None:
    """Slow integration test loading real pinned FinBERT model from HF Hub."""
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    from news_sentiment.models.registry import FINBERT_REVISION

    model = HFTransformerModel(
        model_id="ProsusAI/finbert",
        revision=FINBERT_REVISION,
        name="finbert",
        label_mapping={
            "LABEL_0": "positive",
            "LABEL_1": "negative",
            "LABEL_2": "neutral",
        },
    )
    res = model.predict(["Operating profit fell by 15% due to higher input costs."])
    assert len(res) == 1
    assert res[0].label in ("positive", "neutral", "negative")
    assert -1.0 <= res[0].score <= 1.0


# ---------------------------------------------------------------------------
# Registry Tests
# ---------------------------------------------------------------------------


def test_registry_discovery() -> None:
    """Verify model discovery, instantiation, and training domains."""
    models = list_models()
    assert "vader" in models
    assert "roberta" in models
    assert "finbert" in models

    vader = get_model("vader")
    assert isinstance(vader, VaderModel)
    assert get_model("vader") is vader  # cached singleton

    # Domain descriptions
    vader_domain = get_model_domain("vader")
    assert "VADER Lexicon" in vader_domain

    roberta_domain = get_model_domain("roberta")
    assert "Twitter" in roberta_domain

    finbert_domain = get_model_domain("finbert")
    assert "Financial" in finbert_domain

    with pytest.raises(KeyError, match="Unknown model 'nonexistent'"):
        get_model("nonexistent")


def test_registry_custom_registration() -> None:
    """Verify register_model enables registering custom model factories."""
    register_model("mock_custom", lambda: MockSentimentModel("mock_custom"))
    assert "mock_custom" in list_models()

    instance = get_model("mock_custom")
    assert instance.name == "mock_custom"
    assert instance.predict_one("Test").label == "positive"


# ---------------------------------------------------------------------------
# Statistical Metrics & Cohen's Kappa Tests
# ---------------------------------------------------------------------------


def test_agreement_rate_calculation() -> None:
    """Verify pairwise percentage agreement calculation."""
    # Empty
    assert compute_agreement_rate([], []) == 0.0
    assert compute_agreement_rate(["pos"], []) == 0.0

    # 100% agreement
    assert compute_agreement_rate(["pos", "neg", "neu"], ["pos", "neg", "neu"]) == 1.0

    # Partial agreement (2 / 4 = 50%)
    labels_a = ["pos", "pos", "neu", "neg"]
    labels_b = ["pos", "neg", "neu", "pos"]
    assert compute_agreement_rate(labels_a, labels_b) == 0.5


def test_cohen_kappa_calculation() -> None:
    """Verify Cohen's kappa coefficient (κ) edge cases and values."""
    # Empty
    assert compute_cohen_kappa([], []) == 0.0

    # Perfect agreement
    labels_a = ["pos", "neg", "neu", "pos", "neg"]
    assert compute_cohen_kappa(labels_a, labels_a) == 1.0

    # Near chance agreement (orthogonal classifications)
    l1 = ["pos", "pos", "neg", "neg"]
    l2 = ["pos", "neg", "pos", "neg"]
    kappa = compute_cohen_kappa(l1, l2)
    assert abs(kappa - 0.0) < 1e-4

    # All identical single category
    single_cat = ["pos", "pos", "pos"]
    assert compute_cohen_kappa(single_cat, single_cat) == 1.0


def test_compare_model_predictions_multi_model() -> None:
    """Verify pairwise calculation across 3 models."""
    data = {
        "m1": ["pos", "neg", "neu"],
        "m2": ["pos", "neg", "neg"],
        "m3": ["pos", "pos", "neu"],
    }
    metrics = compare_model_predictions(data)
    # 3 pairs: (m1, m2), (m1, m3), (m2, m3)
    assert len(metrics) == 3
    pair_names = {(m.model_a, m.model_b) for m in metrics}
    assert ("m1", "m2") in pair_names
    assert ("m1", "m3") in pair_names
    assert ("m2", "m3") in pair_names


# ---------------------------------------------------------------------------
# Inference Pipeline & Database Persistence Tests
# ---------------------------------------------------------------------------


def test_inference_pipeline_unprocessed_batch_scoring() -> None:
    """Verify batch inference scores unanalyzed articles idempotently without overwriting."""
    engine = create_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        # 1. Insert 3 articles
        for idx in range(1, 4):
            session.add(
                Article(
                    title=f"Sample Market Headline {idx}",
                    normalized_title=f"sample market headline {idx}",
                    url=f"https://example.org/article/{idx}",
                    topic="markets",
                    provider="rss",
                )
            )
        session.commit()

        pipeline = InferencePipeline()
        vader = VaderModel()

        # First run: scores 3 articles
        summary1 = pipeline.score_unprocessed(model=vader, topic="markets", session=session)
        assert summary1.articles_scored == 3

        # Verify Prediction records in database
        preds = list(session.scalars(select(DBPrediction)).all())
        assert len(preds) == 3
        for p in preds:
            assert p.model_name == "vader"
            assert p.model_version == "3.3.2"
            assert p.label in ("positive", "neutral", "negative")
            assert -1.0 <= p.score <= 1.0
            assert "positive" in p.probabilities

        # Second run with same model & version: scores 0 articles (no-op)
        summary2 = pipeline.score_unprocessed(model=vader, topic="markets", session=session)
        assert summary2.articles_scored == 0
        assert len(session.scalars(select(DBPrediction)).all()) == 3

        # Run with a second model: adds 3 new records without deleting or overwriting vader
        mock_model = MockSentimentModel("mock_transformer", fixed_label="positive", score=0.9)
        summary3 = pipeline.score_unprocessed(model=mock_model, topic="markets", session=session)
        assert summary3.articles_scored == 3

        all_preds = list(session.scalars(select(DBPrediction)).all())
        assert len(all_preds) == 6
        vader_preds = [p for p in all_preds if p.model_name == "vader"]
        mock_preds = [p for p in all_preds if p.model_name == "mock_transformer"]
        assert len(vader_preds) == 3
        assert len(mock_preds) == 3


def test_inference_pipeline_compare_models_report() -> None:
    """Verify multi-model comparison report and disagreement isolation."""
    engine = create_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        # Insert 2 articles
        session.add(
            Article(
                title="Stocks soaring to record highs",
                normalized_title="stocks soaring to record highs",
                url="https://example.org/pos",
                topic="stocks",
                provider="gdelt",
            )
        )
        session.add(
            Article(
                title="Markets hit by devastating crash and collapse",
                normalized_title="markets hit by devastating crash and collapse",
                url="https://example.org/neg",
                topic="stocks",
                provider="gdelt",
            )
        )
        session.commit()

        m_pos = MockSentimentModel("m_pos", fixed_label="positive", score=0.9)
        m_neg = MockSentimentModel("m_neg", fixed_label="negative", score=-0.9)

        pipeline = InferencePipeline()
        report = pipeline.compare_models(
            topic="stocks",
            models=[m_pos, m_neg],
            session=session,
        )

        assert report.sample_size == 2
        assert len(report.pairwise_metrics) == 1
        pair = report.pairwise_metrics[0]
        assert pair.agreement_rate == 0.0  # complete disagreement
        assert len(report.disagreements) == 2
        assert report.disagreements[0].title in (
            "Stocks soaring to record highs",
            "Markets hit by devastating crash and collapse",
        )


def test_fine_tuned_model_loader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify fine-tuned loader checks env first, resolves to package root, requires weights."""
    from news_sentiment.models.registry import _INSTANCES, _load_fine_tuned_model

    _INSTANCES.pop("fine_tuned", None)

    # 1. When FINE_TUNED_MODEL_PATH is set but weights file is missing, RuntimeError is raised
    model_dir = tmp_path / "custom_model"
    model_dir.mkdir()
    monkeypatch.setenv("FINE_TUNED_MODEL_PATH", str(model_dir))
    with pytest.raises(RuntimeError, match=r"model\.safetensors or pytorch_model\.bin"):
        _load_fine_tuned_model()

    # 2. When valid weights file exists in FINE_TUNED_MODEL_PATH, it loads successfully
    (model_dir / "model.safetensors").write_bytes(b"dummy-weights")
    model = _load_fine_tuned_model()
    assert model.name == "fine_tuned"
    assert model.model_id == str(model_dir)

    # 3. When FINE_TUNED_MODEL_PATH is unset, it never loads from working directory
    monkeypatch.delenv("FINE_TUNED_MODEL_PATH", raising=False)
    cwd_model_dir = tmp_path / "cwd_dir"
    fake_cwd_target = cwd_model_dir / "models" / "fine_tuned" / "best"
    fake_cwd_target.mkdir(parents=True)
    (fake_cwd_target / "model.safetensors").write_bytes(b"cwd-weights")

    monkeypatch.chdir(cwd_model_dir)
    # The loader must check relative to package root, not cwd. The real package root may
    # hold trained weights on a developer machine, so the loader is given an empty one.
    import news_sentiment.models.registry as registry

    empty_root = tmp_path / "empty_root"
    monkeypatch.setattr(
        registry, "__file__", str(empty_root / "src" / "news_sentiment" / "models" / "registry.py")
    )
    with pytest.raises(RuntimeError, match=r"model\.safetensors or pytorch_model\.bin"):
        _load_fine_tuned_model()


def test_fine_tuned_sentfin_loads_its_own_weights_never_the_phrasebank_ones(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import hashlib

    from news_sentiment.models.registry import _load_fine_tuned_sentfin_model

    phrasebank, sentfin = tmp_path / "phrasebank", tmp_path / "sentfin"
    phrasebank.mkdir()
    sentfin.mkdir()
    (phrasebank / "model.safetensors").write_bytes(b"phrasebank-weights")
    monkeypatch.setenv("FINE_TUNED_MODEL_PATH", str(phrasebank))
    monkeypatch.setenv("FINE_TUNED_SENTFIN_MODEL_PATH", str(sentfin))

    with pytest.raises(RuntimeError, match="FINE_TUNED_SENTFIN_MODEL_PATH"):
        _load_fine_tuned_sentfin_model()

    (sentfin / "model.safetensors").write_bytes(b"sentfin-weights")
    model = _load_fine_tuned_sentfin_model()
    digest = hashlib.sha256(b"sentfin-weights").hexdigest()
    assert model.name == "fine_tuned_sentfin"
    assert model.model_id == str(sentfin)
    assert model.version == f"fine_tuned_sentfin@sha256:{digest}"


def test_fine_tuned_sentfin_looks_in_its_own_folder_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import news_sentiment.models.registry as registry

    monkeypatch.delenv("FINE_TUNED_SENTFIN_MODEL_PATH", raising=False)
    root = tmp_path / "root"
    monkeypatch.setattr(
        registry, "__file__", str(root / "src" / "news_sentiment" / "models" / "registry.py")
    )
    # The loader also looks in ./models when run from the repo, which may hold trained
    # weights on a developer machine, so the test runs from an empty folder.
    monkeypatch.chdir(tmp_path)
    phrasebank = root / "models" / "fine_tuned" / "best"
    phrasebank.mkdir(parents=True)
    (phrasebank / "model.safetensors").write_bytes(b"phrasebank-weights")

    with pytest.raises(RuntimeError, match="fine_tuned_sentfin"):
        registry._load_fine_tuned_sentfin_model()

    sentfin = root / "models" / "fine_tuned_sentfin" / "best"
    sentfin.mkdir(parents=True)
    (sentfin / "model.safetensors").write_bytes(b"sentfin-weights")
    assert registry._load_fine_tuned_sentfin_model().model_id == str(sentfin)


def test_fine_tuned_sentfin_is_for_evaluation_only() -> None:
    import json

    from news_sentiment.models.registry import list_serving_models

    meta = Path("data/benchmarks/sentfin/metadata.json")
    train = json.loads(meta.read_text())["split_counts"]["train"]

    assert "fine_tuned_sentfin" in list_models()
    assert "fine_tuned_sentfin" not in list_serving_models()
    domain = get_model_domain("fine_tuned_sentfin")
    assert f"{train:,} SEntFiN" in domain
    assert "SEntFiN validation" in domain


def test_pinned_model_revisions() -> None:
    """Verify RoBERTa and FinBERT are pinned to full commit hashes on Hugging Face Hub."""
    from news_sentiment.models.registry import FINBERT_REVISION, ROBERTA_REVISION

    assert len(ROBERTA_REVISION) == 40
    assert ROBERTA_REVISION == "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
    assert len(FINBERT_REVISION) == 40
    assert FINBERT_REVISION == "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"


def test_fine_tuned_domain_gives_the_train_count_from_metadata() -> None:
    """The train split size is read from metadata.json, not typed into the code."""
    import json
    from pathlib import Path

    meta = Path("data/benchmarks/financial_phrasebank/metadata.json")
    train = json.loads(meta.read_text())["split_counts"]["train"]

    assert f"({train:,} sentences)" in get_model_domain("fine_tuned")


def test_majority_baseline_always_predicts_neutral() -> None:
    from news_sentiment.models.registry import get_model

    model = get_model("majority")
    preds = model.predict(["Profit soared", "Shares collapsed", "The meeting is on Monday"])

    assert model.name == "majority"
    assert [p.label for p in preds] == ["neutral"] * 3
    assert all(p.score == 0.0 for p in preds)
    assert preds[0].probabilities == {"negative": 0.0, "neutral": 1.0, "positive": 0.0}


def test_majority_is_registered_for_evaluation_only() -> None:
    """Scripts can evaluate it; the API, the website and the startup preload never show it."""
    from news_sentiment.models.registry import list_models, list_serving_models

    assert "majority" in list_models()
    assert "majority" not in list_serving_models()
    assert "vader" in list_serving_models()


def _write_train_file(path: Path) -> Path:
    rows = (
        [
            {"id": i, "text": f"profit rose strongly in quarter {i}", "label": "positive"}
            for i in range(8)
        ]
        + [
            {"id": 10 + i, "text": f"sales fell sharply in quarter {i}", "label": "negative"}
            for i in range(8)
        ]
        + [
            {"id": 20 + i, "text": f"the company is based in city {i}", "label": "neutral"}
            for i in range(8)
        ]
    )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_tfidf_logreg_needs_the_ml_extra(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without scikit-learn it fails with the same clear message as the transformer models."""
    import builtins

    from news_sentiment.models.baselines import TfidfLogRegModel

    real_import = builtins.__import__

    def no_sklearn(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sklearn)
    model = TfidfLogRegModel(train_path=_write_train_file(tmp_path / "train.jsonl"))

    with pytest.raises(RuntimeError, match="Install the ML extra"):
        model.predict(["Profit rose"])


def test_tfidf_logreg_trains_on_the_train_file_only(tmp_path: Path) -> None:
    """Fits on the given train file; score = P(pos) - P(neg); revision = sklearn + train hash."""
    sklearn = pytest.importorskip("sklearn")
    import hashlib

    from news_sentiment.models.baselines import TfidfLogRegModel

    train = _write_train_file(tmp_path / "train.jsonl")
    model = TfidfLogRegModel(train_path=train)
    preds = model.predict(["profit rose strongly", "sales fell sharply", "based in city"])

    assert model.name == "tfidf_logreg"
    assert [p.label for p in preds] == ["positive", "negative", "neutral"]
    for p in preds:
        assert set(p.probabilities) == {"negative", "neutral", "positive"}
        assert p.score == pytest.approx(p.probabilities["positive"] - p.probabilities["negative"])
    digest = hashlib.sha256(train.read_bytes()).hexdigest()
    assert model.version == f"scikit-learn {sklearn.__version__}; train sha256 {digest}"


def test_tfidf_logreg_uses_the_configured_estimator(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from news_sentiment.models.baselines import TfidfLogRegModel

    model = TfidfLogRegModel(train_path=_write_train_file(tmp_path / "train.jsonl"))
    model.predict(["warm up"])
    vectorizer, classifier = model.pipeline.named_steps.values()

    assert vectorizer.ngram_range == (1, 2)
    assert vectorizer.sublinear_tf is True
    assert classifier.max_iter == 2000
    assert classifier.class_weight == "balanced"


def test_tfidf_logreg_is_registered_and_served() -> None:
    from news_sentiment.models.registry import get_model_domain, list_serving_models

    assert "tfidf_logreg" in list_serving_models()
    assert "train" in get_model_domain("tfidf_logreg").lower()


def test_tfidf_logreg_can_be_named_for_another_train_file(tmp_path: Path) -> None:
    from news_sentiment.models.baselines import TfidfLogRegModel

    model = TfidfLogRegModel(
        train_path=_write_train_file(tmp_path / "train.jsonl"), name="tfidf_logreg_sentfin"
    )

    assert model.name == "tfidf_logreg_sentfin"


def test_tfidf_logreg_sentfin_is_fitted_on_sentfin_single_train() -> None:
    """The same pipeline as tfidf_logreg (ADR-041), fitted on SEntFiN "single" train (ADR-049)."""
    from news_sentiment.models.baselines import TfidfLogRegModel
    from news_sentiment.models.registry import get_model

    model = get_model("tfidf_logreg_sentfin")

    assert isinstance(model, TfidfLogRegModel)
    assert model.name == "tfidf_logreg_sentfin"
    assert model.train_path.resolve() == Path("data/benchmarks/sentfin/train.jsonl").resolve()


def test_tfidf_logreg_sentfin_is_for_evaluation_only() -> None:
    """Scripts evaluate it; the API, the website and the startup preload never offer it."""
    from news_sentiment.models.registry import get_model_domain, list_models, list_serving_models

    meta = json.loads(Path("data/benchmarks/sentfin/metadata.json").read_text(encoding="utf-8"))
    train = meta["split_counts"]["train"]

    assert "tfidf_logreg_sentfin" in list_models()
    assert "tfidf_logreg_sentfin" not in list_serving_models()
    assert f"{train:,} SEntFiN" in get_model_domain("tfidf_logreg_sentfin")


# --------------------------------------------------------------------------------------
# The fine-tuned model's version is the SHA-256 of its weights, never a path
# --------------------------------------------------------------------------------------

WEIGHTS = b"not real weights, but bytes to hash"


def _fine_tuned_from(folder: Path, monkeypatch: pytest.MonkeyPatch, data: bytes = WEIGHTS) -> Any:
    from news_sentiment.models.registry import _load_fine_tuned_model

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_bytes(data)
    monkeypatch.setenv("FINE_TUNED_MODEL_PATH", str(folder))
    return _load_fine_tuned_model()


def _neutral_pipeline(model_id: str, revision: str) -> Any:
    def run(texts: list[str], **kwargs: Any) -> list[list[dict[str, Any]]]:
        scores = [("LABEL_0", 0.1), ("LABEL_1", 0.8), ("LABEL_2", 0.1)]
        return [[{"label": lab, "score": s} for lab, s in scores] for _ in texts]

    return run


def test_fine_tuned_version_is_the_weights_hash_wherever_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    first = _fine_tuned_from(tmp_path / "a" / "best", monkeypatch)
    second = _fine_tuned_from(tmp_path / "somewhere" / "else", monkeypatch)
    other = _fine_tuned_from(tmp_path / "c", monkeypatch, data=WEIGHTS + b"!")

    expected = f"fine_tuned@sha256:{hashlib.sha256(WEIGHTS).hexdigest()}"
    assert first.version == second.version == expected
    assert other.version != expected
    for model in (first, second):
        assert "/" not in model.version and "\\" not in model.version
        assert str(tmp_path) not in model.version


def test_the_weights_hash_is_not_passed_to_transformers_as_a_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """transformers' `revision` names a Hub revision; the hash is only our version label."""
    model = _fine_tuned_from(tmp_path / "best", monkeypatch)
    seen: list[str] = []

    def factory(model_id: str, revision: str) -> Any:
        seen.append(revision)
        return _neutral_pipeline(model_id, revision)

    model.pipeline_factory = factory
    model.predict(["Profit rose"])

    assert seen and "sha256" not in seen[0]


def test_hf_transformer_version_can_be_overridden() -> None:
    default = HFTransformerModel(model_id="org/model", revision="abc")
    named = HFTransformerModel(model_id="/some/path", revision="abc", version="m@sha256:00")

    assert default.version == "org/model@abc"
    assert named.version == "m@sha256:00"


def test_evaluation_and_faithfulness_record_the_weights_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    import scripts.faithfulness as faithfulness

    from news_sentiment.evaluation.benchmarks import BenchmarkItem
    from news_sentiment.evaluation.runner import BenchmarkRunner

    model = _fine_tuned_from(tmp_path / "best", monkeypatch)
    model.pipeline_factory = _neutral_pipeline
    assert model.version.startswith("fine_tuned@sha256:")

    runner = BenchmarkRunner(output_dir=tmp_path / "eval")
    items = [BenchmarkItem(id=1, text="Profit rose", label="positive")]
    output = runner.evaluate_model_on_dataset(model, "financial_phrasebank", items)
    json_path, _ = runner.save_reports({"financial_phrasebank": [output]})
    bench = json.loads(json_path.read_text())
    assert bench["provenance"]["model_revision"] == model.version
    assert bench["financial_phrasebank"][0]["model_version"] == model.version

    monkeypatch.setattr(
        faithfulness, "ensure_models_available", lambda req: ({"fine_tuned": model}, {})
    )
    out = tmp_path / "explain"
    argv = ["faithfulness.py", "--models", "fine_tuned", "--methods", "occlusion"]
    argv += ["--sample-size", "200", "--limit-per-set", "1", "--beam-size", "1"]
    argv += ["--output-dir", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--checkpoint-dir", str(tmp_path / "ckpt")])
    assert faithfulness.main() == 0
    faith = json.loads((out / "faithfulness_results.json").read_text())
    assert faith["provenance"]["model_revision"] == model.version
    for info in faith["models"]["fine_tuned"]["sets"].values():
        saved = json.loads((out / info["file"]).read_text())
        assert saved["provenance"]["model_revision"] == model.version
        assert saved["fingerprint"]["model_version"] == model.version


# --------------------------------------------------------------------------------------
# A model that fails to load raises RuntimeError, whatever transformers raised
# --------------------------------------------------------------------------------------


def _transformers_that_fail_to_load(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """Install stand-in torch and transformers modules whose pipeline() raises `error`."""
    import sys
    import types

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    transformers = types.ModuleType("transformers")

    def pipeline(*args: Any, **kwargs: Any) -> Any:
        raise error

    transformers.pipeline = pipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)


@pytest.mark.parametrize(
    "error",
    [
        ValueError("Could not load model x with any of the following classes"),
        OSError("Can't load config"),
        KeyError("roberta"),
    ],
)
def test_a_model_that_fails_to_load_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    _transformers_that_fail_to_load(monkeypatch, error)
    model = HFTransformerModel(model_id="org/model", revision="abc")

    with pytest.raises(RuntimeError, match="Could not load model 'org/model'") as info:
        model.predict(["Profit rose"])
    assert info.value.__cause__ is error


def test_a_pipeline_factory_that_fails_raises_runtime_error() -> None:
    def factory(model_id: str, revision: str) -> Any:
        raise ValueError("bad checkpoint")

    model = HFTransformerModel(model_id="org/model", pipeline_factory=factory)

    with pytest.raises(RuntimeError, match="bad checkpoint"):
        model.predict(["Profit rose"])
