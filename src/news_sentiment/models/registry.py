"""Model registry providing discovery and instantiation of sentiment models."""

import hashlib
import os
from collections.abc import Callable
from pathlib import Path

from news_sentiment.evaluation.benchmarks import phrasebank_split_counts
from news_sentiment.evaluation.sentfin import sentfin_dir, sentfin_split_counts
from news_sentiment.models.base import SentimentModel
from news_sentiment.models.baselines import MajorityModel, TfidfLogRegModel
from news_sentiment.models.transformer import MODEL_TRAINING_DOMAINS, HFTransformerModel
from news_sentiment.models.vader import VaderModel

FINE_TUNED_LABEL_MAPPING = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
}


def weights_sha256(path: Path) -> str:
    """SHA-256 of a weights file: what ties a result to the exact weights that produced it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_fine_tuned_model() -> SentimentModel:
    """Load the model fine-tuned on the PhraseBank (configs/train.yaml)."""
    return _load_local_model("fine_tuned", "FINE_TUNED_MODEL_PATH", "configs/train.yaml")


def _load_fine_tuned_sentfin_model() -> SentimentModel:
    """Load the model fine-tuned on SEntFiN single train (configs/train_sentfin.yaml)."""
    return _load_local_model(
        "fine_tuned_sentfin", "FINE_TUNED_SENTFIN_MODEL_PATH", "configs/train_sentfin.yaml"
    )


def _load_local_model(name: str, env_var: str, config: str) -> SentimentModel:
    """A model scripts/train.py wrote to models/<name>/best, or to the folder env_var names.

    Each model has its own variable and folder, so one is never loaded in place of another.
    """
    env_path = os.getenv(env_var)
    if env_path:
        target_path = Path(env_path)
    else:
        # Resolve path relative to package/repo root, never the current working directory
        pkg_root = Path(__file__).resolve().parents[3]
        target_path = pkg_root / "models" / name / "best"
        if not target_path.exists():
            inner_pkg_root = Path(__file__).resolve().parents[1]
            alt_path = inner_pkg_root / "models" / name / "best"
            if alt_path.exists():
                target_path = alt_path
            elif (Path.cwd() / "configs" / "train.yaml").exists():
                cwd_path = Path.cwd() / "models" / name / "best"
                if cwd_path.exists():
                    target_path = cwd_path

    if target_path.is_file() and target_path.name in ("model.safetensors", "pytorch_model.bin"):
        weights: Path | None = target_path
        model_id = str(target_path.parent)
    else:
        candidates = [target_path / "model.safetensors", target_path / "pytorch_model.bin"]
        weights = next((c for c in candidates if c.is_file()), None)
        model_id = str(target_path)

    if weights is None:
        raise RuntimeError(
            f"Fine-tuned model checkpoint not found or missing weights in '{target_path}'. "
            "Expected model.safetensors or pytorch_model.bin. "
            f"Train the model using 'python scripts/train.py --config {config}' or set {env_var}."
        )

    # The version is the weights' hash, never their path: the same weights give the same
    # version wherever they are stored. `revision` stays "local"; it means a Hub revision.
    return HFTransformerModel(
        model_id=model_id,
        name=name,
        revision="local",
        label_mapping=FINE_TUNED_LABEL_MAPPING,  # type: ignore[arg-type]
        version=f"{name}@sha256:{weights_sha256(weights)}",
    )


# Pinned commit hashes on Hugging Face Hub for reproducible research evaluations
ROBERTA_REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
FINBERT_REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"

# Registry storing factory callables for lazy instantiation
_REGISTRY: dict[str, Callable[[], SentimentModel]] = {
    "vader": lambda: VaderModel(),
    "roberta": lambda: HFTransformerModel(
        model_id="cardiffnlp/twitter-roberta-base-sentiment-latest",
        name="roberta",
        revision=ROBERTA_REVISION,
    ),
    "finbert": lambda: HFTransformerModel(
        model_id="ProsusAI/finbert",
        name="finbert",
        revision=FINBERT_REVISION,
    ),
    "fine_tuned": _load_fine_tuned_model,
    "majority": lambda: MajorityModel(),
    "tfidf_logreg": lambda: TfidfLogRegModel(),
    # ADR-041's pipeline fitted on SEntFiN "single" train: the baseline for models trained on
    # SEntFiN (ADR-049).
    "tfidf_logreg_sentfin": lambda: TfidfLogRegModel(
        train_path=sentfin_dir() / "train.jsonl", name="tfidf_logreg_sentfin"
    ),
    # DistilRoBERTa fine-tuned on SEntFiN "single" train by configs/train_sentfin.yaml, with the
    # PhraseBank model's base revision and hyperparameters (ADR-049).
    "fine_tuned_sentfin": _load_fine_tuned_sentfin_model,
}

# Models that evaluation scripts use but the API, the website and the startup preload never
# offer: always predicting "neutral" is no use to a reader, and the models trained on SEntFiN
# are kept to the evaluation for now.
EVALUATION_ONLY_MODELS = frozenset({"majority", "tfidf_logreg_sentfin", "fine_tuned_sentfin"})

# Cache instantiated model singletons
_INSTANCES: dict[str, SentimentModel] = {}


def register_model(name: str, factory: Callable[[], SentimentModel]) -> None:
    """Register a new sentiment model factory under a key name."""
    clean_name = name.lower().strip()
    _REGISTRY[clean_name] = factory
    _INSTANCES.pop(clean_name, None)


def list_models() -> list[str]:
    """List all registered sentiment model names, evaluation-only baselines included."""
    return sorted(_REGISTRY.keys())


def list_serving_models() -> list[str]:
    """List the models the API and the website may offer (no evaluation-only baselines)."""
    return [name for name in list_models() if name not in EVALUATION_ONLY_MODELS]


def get_model(name: str) -> SentimentModel:
    """Retrieve an initialized sentiment model by name.

    Args:
        name: Registered name (e.g. 'vader', 'roberta', 'finbert').

    Returns:
        SentimentModel instance.

    Raises:
        KeyError if model is not registered.
    """
    clean_name = name.lower().strip()
    if clean_name not in _REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available models: {list_models()}")

    if clean_name not in _INSTANCES:
        _INSTANCES[clean_name] = _REGISTRY[clean_name]()

    return _INSTANCES[clean_name]


def get_model_domain(name: str) -> str:
    """Retrieve documentation of a model's pre-training or fine-tuning domain."""
    clean_name = name.lower().strip()
    if clean_name == "vader":
        return (
            "VADER Lexicon: Rule-based lexicon curated from social media (tweets) and "
            "product reviews. Incorporates punctuation, capitalization, emoticons, "
            "and contrastive conjunctions."
        )
    if clean_name == "roberta":
        return MODEL_TRAINING_DOMAINS["cardiffnlp/twitter-roberta-base-sentiment-latest"]
    if clean_name == "finbert":
        return MODEL_TRAINING_DOMAINS["ProsusAI/finbert"]
    if clean_name in ("fine_tuned", "fine-tuned"):
        train = phrasebank_split_counts().get("train")
        size = f" ({train:,} sentences)" if train else ""
        return (
            "Fine-tuned DistilRoBERTa sequence classification model trained on the "
            f"Financial PhraseBank 100% agreement train split{size}. "
            "Checkpoint selected on the validation split."
        )
    if clean_name == "tfidf_logreg":
        n_train = phrasebank_split_counts().get("train")
        size = f"{n_train:,} " if n_train else ""
        return (
            "Reference baseline: TF-IDF words and bigrams with logistic regression, "
            f"trained on the {size}Financial PhraseBank train sentences."
        )
    if clean_name == "tfidf_logreg_sentfin":
        n_train = sentfin_split_counts().get("train")
        size = f"{n_train:,} " if n_train else ""
        return (
            "Reference baseline: TF-IDF words and bigrams with logistic regression, "
            f'trained on the {size}SEntFiN "single" train headlines.'
        )
    if clean_name == "fine_tuned_sentfin":
        n_train = sentfin_split_counts().get("train")
        size = f"{n_train:,} " if n_train else ""
        return (
            "Fine-tuned DistilRoBERTa sequence classification model trained on the "
            f'{size}SEntFiN "single" train headlines. Checkpoint and seed selected on the '
            "SEntFiN validation split."
        )
    if clean_name == "majority":
        return "Reference baseline: always predicts neutral, the most common PhraseBank class."
    return "Custom sentiment model domain."
