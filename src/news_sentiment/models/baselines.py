"""Reference baselines for the Financial PhraseBank evaluation.

They give the transformer and lexicon scores something to be compared with: a model that
always predicts the most common class, and a supervised bag-of-words classifier.
"""

import hashlib
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.benchmarks import load_benchmark_split, phrasebank_dir
from news_sentiment.models.base import Prediction, SentimentLabel, SentimentModel

LABELS: tuple[SentimentLabel, ...] = ("negative", "neutral", "positive")


class MajorityModel(SentimentModel):
    """Always predicts "neutral", the most common PhraseBank class.

    Any model worth using must beat it. Kept for evaluation scripts only: the API and the
    website never offer it (see EVALUATION_ONLY_MODELS in the registry).
    """

    @property
    def name(self) -> str:
        return "majority"

    @property
    def version(self) -> str:
        return "always-neutral"

    def predict(self, texts: list[str]) -> list[Prediction]:
        probabilities = {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
        return [
            Prediction(label="neutral", score=0.0, probabilities=dict(probabilities)) for _ in texts
        ]


class TfidfLogRegModel(SentimentModel):
    """Word and bigram TF-IDF with a class-balanced logistic regression.

    Trained on one train split only (the PhraseBank's by default), at the first prediction
    (about a second on a CPU), so validation and test sentences never reach it. The revision
    names the scikit-learn version and the SHA-256 of the train file: either one changing
    changes the model. Fitted on another train file, it takes another name, such as
    "tfidf_logreg_sentfin".
    """

    def __init__(self, train_path: Path | None = None, name: str = "tfidf_logreg") -> None:
        self.train_path = train_path or phrasebank_dir() / "train.jsonl"
        self._name = name
        self.pipeline: Any = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        digest = hashlib.sha256(self.train_path.read_bytes()).hexdigest()
        return f"scikit-learn {self._sklearn().__version__}; train sha256 {digest}"

    @staticmethod
    def _sklearn() -> Any:
        try:
            import sklearn
        except ImportError as exc:
            raise RuntimeError(
                "scikit-learn is not installed. "
                "Install the ML extra with: pip install 'news-sentiment[ml]'"
            ) from exc
        return sklearn

    def _fit(self) -> Any:
        self._sklearn()
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        items = load_benchmark_split(self.train_path)
        pipeline = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        )
        pipeline.fit([it.text for it in items], [it.label for it in items])
        return pipeline

    def predict(self, texts: list[str]) -> list[Prediction]:
        if self.pipeline is None:
            self.pipeline = self._fit()
        if not texts:
            return []
        classes = list(self.pipeline.classes_)
        predictions = []
        for row in self.pipeline.predict_proba(texts):
            probabilities: dict[str, float] = dict.fromkeys(LABELS, 0.0)
            probabilities.update({c: float(p) for c, p in zip(classes, row, strict=True)})
            label = max(LABELS, key=probabilities.__getitem__)
            score = probabilities["positive"] - probabilities["negative"]
            predictions.append(Prediction(label=label, score=score, probabilities=probabilities))
        return predictions
