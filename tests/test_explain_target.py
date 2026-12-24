"""Explaining the predicted label: target="predicted" against the default target="score"."""

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from news_sentiment.explain import (
    IntegratedGradientsExplainer,
    OcclusionExplainer,
    ShapExplainer,
    explain_detailed,
    tokenize_with_spans,
)
from news_sentiment.explain.target import class_indices, target_scorer
from news_sentiment.models.base import Prediction, SentimentLabel, SentimentModel
from news_sentiment.storage.models import Base
from tests.explain_cases import TRICKY_SENTENCES
from tests.tiny_roberta import (
    build_tiny_bert_classifier,
    build_tiny_classifier,
    require_ml_stack,
    require_modules,
)


class _WordModel(SentimentModel):
    """Probabilities from the words present: "up" pushes positive, "down" negative.

    Raw weights (positive, neutral, negative) = (1 + 6*up, 2, 1 + 6*down), normalized. The
    empty text gets its own (3, 1, 1) so a test can tell the model scored it from a constant.
    """

    def __init__(self) -> None:
        self.seen: list[str] = []

    @property
    def name(self) -> str:
        return "words"

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        self.seen.extend(texts)
        return [self._one(t) for t in texts]

    @staticmethod
    def _one(text: str) -> Prediction:
        words = text.split()
        raw = (
            (3.0, 1.0, 1.0)
            if not words
            else (1.0 + 6 * ("up" in words), 2.0, 1.0 + 6 * ("down" in words))
        )
        total = sum(raw)
        probs = dict(
            zip(("positive", "neutral", "negative"), (r / total for r in raw), strict=True)
        )
        label: SentimentLabel = max(probs, key=lambda k: probs[k])  # type: ignore[assignment]
        return Prediction(
            label=label, score=probs["positive"] - probs["negative"], probabilities=probs
        )


def _weights(expl_attrs: list) -> dict[str, float]:
    return {a.token: a.weight for a in expl_attrs}


def test_occlusion_explains_the_probability_of_the_predicted_label() -> None:
    expl = OcclusionExplainer().explain("shares up today", _WordModel(), target="predicted")

    # Full text: P(positive) = 7/10, the predicted label. Without "up": P(positive) = 1/4.
    assert expl.target == "predicted"
    assert expl.prediction_label == "positive"
    assert _weights(expl.attributions)["up"] == pytest.approx(0.7 - 0.25)
    assert _weights(expl.attributions)["shares"] == pytest.approx(0.0)


def test_the_label_stays_the_one_predicted_for_the_whole_text() -> None:
    """Without "up" the model predicts neutral (1/2), but the weight still measures P(positive):
    0.7 - 0.25, not 0.7 - 0.5."""
    expl = OcclusionExplainer().explain("shares up", _WordModel(), target="predicted")

    assert _weights(expl.attributions)["up"] == pytest.approx(0.45)


def test_the_empty_text_is_scored_by_the_model() -> None:
    """Deleting the only word leaves "", which the model scores (P(positive) = 3/5)."""
    model = _WordModel()
    expl = OcclusionExplainer().explain("up", model, target="predicted")

    assert "" in model.seen
    assert _weights(expl.attributions)["up"] == pytest.approx(0.7 - 0.6)


def test_the_score_target_is_still_the_default_and_unchanged() -> None:
    """The website explains P(positive) - P(negative), with the empty text fixed at 0.0."""
    model = _WordModel()
    default = OcclusionExplainer().explain("up", model)
    explicit = OcclusionExplainer().explain("up", model, target="score")

    assert default.target == explicit.target == "score"
    assert default.attributions == explicit.attributions
    assert _weights(default.attributions)["up"] == pytest.approx(0.6)


@pytest.mark.parametrize(
    "explainer", [OcclusionExplainer(), IntegratedGradientsExplainer(), ShapExplainer()]
)
def test_an_unknown_target_is_refused(explainer: object) -> None:
    with pytest.raises(ValueError, match="target"):
        explainer.explain("shares up", _WordModel(), target="positive")  # type: ignore[attr-defined]


def test_the_scorer_gives_the_predicted_label_and_its_probability() -> None:
    scorer = target_scorer("shares down", _WordModel(), "predicted")

    assert scorer.label == "negative"
    assert scorer.full_value == pytest.approx(0.7)
    assert scorer.score(["shares", "", "down"]) == pytest.approx([0.25, 0.2, 0.7])


def test_shap_values_sum_to_the_text_minus_the_empty_text() -> None:
    require_modules("shap")
    expl = ShapExplainer().explain("shares up today", _WordModel(), target="predicted")

    assert expl.is_approximation is False
    assert sum(a.weight for a in expl.attributions) == pytest.approx(0.7 - 0.6, abs=1e-6)
    assert max(expl.attributions, key=lambda a: a.weight).token == "up"


def test_the_cache_is_refused_for_the_predicted_target() -> None:
    """The cache is keyed without the target, so a predicted-label explanation is never
    stored where the website would read it as a score explanation."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session: Session = sessionmaker(bind=engine)()

    with pytest.raises(ValueError, match="cache"):
        explain_detailed(
            "shares up",
            _WordModel(),
            method="occlusion",
            article_id=1,
            session=session,
            target="predicted",
        )
    expl = explain_detailed("shares up", _WordModel(), use_cache=False, target="predicted")
    assert expl.target == "predicted"


def test_class_indices_follow_the_model_label_mapping() -> None:
    """FinBERT lists positive, negative, neutral; a raw label it does not map counts as
    neutral, exactly as HFTransformerModel.predict maps it."""
    finbert = {0: "positive", 1: "negative", 2: "neutral"}
    mapping: dict[str, SentimentLabel] = {
        "positive": "positive",
        "negative": "negative",
        "neutral": "neutral",
    }

    assert class_indices(finbert, mapping, "negative") == [1]
    assert class_indices(finbert, mapping, "neutral") == [2]
    assert class_indices({0: "neg", 1: "other", 2: "pos"}, {"neg": "negative"}, "neutral") == [
        1,
        2,
    ]
    with pytest.raises(ValueError, match="no class"):
        class_indices(finbert, mapping, "mixed")  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> SentimentModel:
    require_ml_stack()
    from news_sentiment.models.registry import FINE_TUNED_LABEL_MAPPING
    from news_sentiment.models.transformer import HFTransformerModel

    model_dir: Path = build_tiny_classifier(
        tmp_path_factory.mktemp("tiny_target"), initializer_range=0.2
    )
    return HFTransformerModel(
        model_id=str(model_dir),
        name="tiny",
        label_mapping=FINE_TUNED_LABEL_MAPPING,  # type: ignore[arg-type]
    )


@pytest.fixture(scope="module")
def tiny_bert(tmp_path_factory: pytest.TempPathFactory) -> SentimentModel:
    """A BERT, as FinBERT is: its position ids do not depend on the token ids."""
    require_ml_stack()
    from news_sentiment.models.registry import FINE_TUNED_LABEL_MAPPING
    from news_sentiment.models.transformer import HFTransformerModel

    model_dir: Path = build_tiny_bert_classifier(
        tmp_path_factory.mktemp("tiny_bert"), initializer_range=0.2
    )
    return HFTransformerModel(
        model_id=str(model_dir),
        name="tiny_bert",
        label_mapping=FINE_TUNED_LABEL_MAPPING,  # type: ignore[arg-type]
    )


def _probability(model: SentimentModel, text: str, label: str, start: str = "text") -> float:
    """P(label) at one end of IG's path, computed here independently of the explainer.

    start "text": the text itself. "path": the baseline's word embeddings (special tokens
    kept, <pad> for every other piece) at the text's own positions, where IG's path starts.
    "pad_ids": the baseline scored from its token ids, as Captum's convergence delta does.
    """
    import torch

    pipe = model._get_pipeline()  # type: ignore[attr-defined]
    hf_model, tokenizer = pipe.model, pipe.tokenizer
    enc = tokenizer(text, return_tensors="pt", return_special_tokens_mask=True)
    keep = enc["special_tokens_mask"].bool()
    pad = torch.full_like(enc["input_ids"], tokenizer.pad_token_id)
    ids = enc["input_ids"] if start == "text" else torch.where(keep, enc["input_ids"], pad)
    with torch.no_grad():
        if start == "path":
            embeds = hf_model.get_input_embeddings()(ids)
            logits = hf_model(inputs_embeds=embeds, attention_mask=enc["attention_mask"]).logits
        else:
            logits = hf_model(input_ids=ids, attention_mask=enc["attention_mask"]).logits
    return float(torch.softmax(logits, dim=-1)[0][hf_model.config.label2id[label]])


def _baseline_probability(model: SentimentModel, text: str, label: str) -> float:
    """P(label) for IG's baseline: special tokens kept, <pad> for every other piece."""
    import torch

    pipe = model._get_pipeline()  # type: ignore[attr-defined]
    hf_model, tokenizer = pipe.model, pipe.tokenizer
    enc = tokenizer(text, return_tensors="pt", return_special_tokens_mask=True)
    keep = enc["special_tokens_mask"].bool()
    pad = torch.full_like(enc["input_ids"], tokenizer.pad_token_id)
    ids = torch.where(keep, enc["input_ids"], pad)
    with torch.no_grad():
        embeds = hf_model.get_input_embeddings()(ids)
        logits = hf_model(inputs_embeds=embeds, attention_mask=enc["attention_mask"]).logits
    return float(torch.softmax(logits, dim=-1)[0][hf_model.config.label2id[label]])


def _ig_word_weights(model: SentimentModel, text: str, label: SentimentLabel) -> list[float]:
    """Unrounded IG word weights for P(label)."""
    from news_sentiment.explain.alignment import align_to_words
    from news_sentiment.explain.integrated_gradients import _captum_piece_attributions

    ig = _captum_piece_attributions(text, model, n_steps=64, target_label=label)
    assert ig is not None
    pieces = [
        (start, end, w)
        for (start, end), special, w in zip(ig.offsets, ig.special_mask, ig.weights, strict=True)
        if not special and end > start
    ]
    return align_to_words(tokenize_with_spans(text), pieces)


@pytest.mark.parametrize("label", ["negative", "neutral", "positive"])
@pytest.mark.parametrize("text", TRICKY_SENTENCES[:2])
def test_ig_weights_sum_to_the_label_probability_minus_the_baseline(
    tiny_model: SentimentModel, text: str, label: SentimentLabel
) -> None:
    """Completeness for each label, not only the predicted one: an IG that ignored the label
    and integrated P(positive) - P(negative) fails it.

    The tolerance is fixed, not Captum's convergence delta: Captum scores the <pad> baseline
    from its token ids, and RoBERTa gives pad tokens other positions, so its delta is not the
    error of this sum and can be large enough to accept anything.
    """
    word_weights = _ig_word_weights(tiny_model, text, label)

    full = tiny_model.predict_one(text).probabilities[label]
    expected = full - _baseline_probability(tiny_model, text, label)
    assert sum(word_weights) == pytest.approx(expected, abs=1e-3)


def test_the_tiny_model_moves_each_label_probability(tiny_model: SentimentModel) -> None:
    """Completeness above is moot if the baseline scores like the text, so it must not."""
    for text in TRICKY_SENTENCES[:2]:
        probs = tiny_model.predict_one(text).probabilities
        gaps = [
            abs(probs[label] - _baseline_probability(tiny_model, text, label))
            for label in ("negative", "neutral", "positive")
        ]
        assert min(gaps) > 1e-3


def test_ig_explainer_returns_the_predicted_label_weights_unrounded(
    tiny_model: SentimentModel,
) -> None:
    text = TRICKY_SENTENCES[0]
    expl = IntegratedGradientsExplainer(n_steps=64).explain(text, tiny_model, target="predicted")
    expected = _ig_word_weights(tiny_model, text, expl.prediction_label)  # type: ignore[arg-type]

    assert expl.target == "predicted" and expl.is_approximation is False
    assert [a.token for a in expl.attributions] == [s.token for s in tokenize_with_spans(text)]
    assert [a.weight for a in expl.attributions] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("architecture", ["roberta", "bert"])
@pytest.mark.parametrize("text", TRICKY_SENTENCES[:2])
def test_ig_measures_the_error_of_its_sum_against_the_two_ends_of_its_path(
    request: pytest.FixtureRequest, architecture: str, text: str
) -> None:
    """The same measurement on every architecture (ADR-066): the error of IG's sum is
    S - (F(text) - F(start)), where the path starts from the baseline's word embeddings at
    the text's own positions. Captum's convergence delta is not that error on RoBERTa."""
    from news_sentiment.explain.integrated_gradients import _captum_piece_attributions

    model = request.getfixturevalue("tiny_model" if architecture == "roberta" else "tiny_bert")
    label = model.predict_one(text).label
    ig = _captum_piece_attributions(text, model, n_steps=50, target_label=label)
    assert ig is not None
    gap = _probability(model, text, label) - _probability(model, text, label, "path")

    assert ig.endpoint_gap == pytest.approx(gap, abs=1e-6)
    assert ig.sum_error == pytest.approx(sum(ig.weights) - gap, abs=1e-6)


def test_ig_weights_follow_their_path_and_only_captums_check_scored_another_baseline(
    tiny_model: SentimentModel, tiny_bert: SentimentModel
) -> None:
    """For ADR-066. On both architectures the weights sum to F(text) - F(start of the path):
    the path is the one intended, so the weights are not affected. RoBERTa scores the <pad>
    ids at other positions, so Captum's check, which scores them, measured another baseline
    there; BERT scores them alike, so its check was right."""
    from news_sentiment.explain.integrated_gradients import _captum_piece_attributions

    text = TRICKY_SENTENCES[0]
    shift = {}
    for name, model in (("roberta", tiny_model), ("bert", tiny_bert)):
        label = model.predict_one(text).label
        ig = _captum_piece_attributions(text, model, n_steps=50, target_label=label)
        assert ig is not None
        start = _probability(model, text, label, "path")
        assert sum(ig.weights) == pytest.approx(_probability(model, text, label) - start, abs=1e-3)
        shift[name] = abs(_probability(model, text, label, "pad_ids") - start)

    assert shift["roberta"] > 0.01
    assert shift["bert"] < 1e-6


def test_an_ig_explanation_carries_the_error_of_its_sum_but_the_api_does_not(
    tiny_model: SentimentModel,
) -> None:
    """The evaluation reads the error from the explanation; to_dict, which the API serves,
    is unchanged. An explainer other than IG leaves it empty."""
    from news_sentiment.explain.integrated_gradients import _captum_piece_attributions

    text = TRICKY_SENTENCES[0]
    expl = IntegratedGradientsExplainer(n_steps=50).explain(text, tiny_model, target="predicted")
    ig = _captum_piece_attributions(
        text,
        tiny_model,
        n_steps=50,
        target_label=expl.prediction_label,  # type: ignore[arg-type]
    )
    assert ig is not None

    assert expl.ig_endpoint_gap == pytest.approx(ig.endpoint_gap, abs=1e-9)
    assert expl.ig_sum_error == pytest.approx(ig.sum_error, abs=1e-9)
    assert not any(k.startswith("ig_") for k in expl.to_dict())
    occlusion = OcclusionExplainer().explain(text, tiny_model, target="predicted")
    assert occlusion.ig_endpoint_gap is None and occlusion.ig_sum_error is None


def test_a_transformer_scores_the_empty_text(tiny_model: SentimentModel) -> None:
    """The predicted target needs the model's own output for "", which the pipeline gives."""
    scorer = target_scorer("Profit rose .", tiny_model, "predicted")

    (empty,) = scorer.score([""])
    assert 0.0 < empty < 1.0
