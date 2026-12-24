"""Faithfulness of explanations by normalized AOPC: the sets, and one headline at a time.

Every explainer explains the probability of the predicted label (target "predicted",
ADR-053). For each headline and model, evaluate_headline scores each method's deletion
orders and 10 random orders, and normalizes them by the worst and best AOPC of any order
(ADR-063): on headlines of EXACT_BOUNDS_WORDS words or fewer the exact bounds, and above
that the bounds of a beam search, moved out to every order it scored. On headlines of
EXACT_MAX_WORDS words or fewer the beam runs as well, to be checked against the exact
bounds (ADR-055).

The sets (ADR-052): the Financial PhraseBank test split, its sentences no longer than the
longest SEntFiN single test headline (words counted by spaces), and SEntFiN single test.
A sample keeps every short PhraseBank sentence and draws the rest at random with seed 42,
so the long PhraseBank sentences are weighted by their share of the whole split.
"""

import json
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from news_sentiment.explain.base import Explanation
from news_sentiment.explain.naopc import (
    DeletionGame,
    aopc,
    comprehensiveness_order,
    deletion_curve,
    normalized_aopc,
    random_aopcs,
    random_orders,
    sufficiency_order,
)
from news_sentiment.explain.naopc_bounds import (
    MAX_EXACT_WORDS,
    BoundSearch,
    beam_bounds,
    exact_bounds,
)
from news_sentiment.explain.service import get_explainer
from news_sentiment.explain.target import TARGET_PREDICTED, target_scorer
from news_sentiment.explain.tokenizer import normalize_whitespace, tokenize_with_spans
from news_sentiment.models.base import Prediction, SentimentModel

REPO_ROOT = Path(__file__).resolve().parents[3]
PHRASEBANK_TEST = REPO_ROOT / "data" / "benchmarks" / "financial_phrasebank" / "test.jsonl"
SENTFIN_TEST = REPO_ROOT / "data" / "benchmarks" / "sentfin" / "test.jsonl"
PHRASEBANK_VAL = REPO_ROOT / "data" / "benchmarks" / "financial_phrasebank" / "val.jsonl"
SENTFIN_VAL = REPO_ROOT / "data" / "benchmarks" / "sentfin" / "val.jsonl"

PHRASEBANK_KEY = "financial_phrasebank_test"
SHORT_KEY = "financial_phrasebank_short"
SENTFIN_KEY = "sentfin_single_test"
SET_KEYS = (PHRASEBANK_KEY, SHORT_KEY, SENTFIN_KEY)
# The sets the models run on; the short set is part of the PhraseBank one.
RUN_SET_KEYS = (PHRASEBANK_KEY, SENTFIN_KEY)

METHODS = ("occlusion", "integrated_gradients", "shap")
RANDOM = "random"
SAMPLE_SEED = 42
# The exact bounds normalize every headline of this many words or fewer (ADR-063).
EXACT_BOUNDS_WORDS = MAX_EXACT_WORDS
# The check of the beam against the exact search runs on headlines of this many words or fewer.
EXACT_MAX_WORDS = 10
# The beam's width: the fallback of the rule fixed before the validation check (ADR-063).
BEAM_SIZE = 10

# Methods whose weights are an approximation even when the explainer does not fall back to
# occlusion (is_approximation, ADR-023, marks only that fallback). The results file and the
# captions of Table 3 label them (AGENT.md rule 3).
APPROXIMATIONS = {
    "integrated_gradients": "its integral along the path is a sum over a fixed number of steps",
    "shap": "its Shapley values are estimated from sampled permutations",
}
# A bound moved by less than this was only rounded, not widened.
WIDENED_TOLERANCE = 1e-12
# Below this F(headline) - F(start of IG's path) is zero, and the relative error of IG's sum
# is undefined (ADR-066).
IG_GAP_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Headline:
    """One headline as the evaluation sees it: whitespace normalized, with its word counts."""

    set_key: str
    id: int
    text: str
    n_words: int  # words of tokenize_with_spans, punctuation included: the metric's players
    n_space_words: int  # words separated by spaces: the length rule of ADR-052
    stratum: str = "all"

    @property
    def key(self) -> str:
        """Names the headline in random-order seeds: its set and id."""
        return f"{self.set_key}:{self.id}"


@dataclass(frozen=True)
class HeadlineSet:
    """A set's headlines and, for a stratified sample, each stratum's share of the full set."""

    key: str
    headlines: tuple[Headline, ...]
    shares: dict[str, float] = field(default_factory=lambda: {"all": 1.0})


@dataclass(frozen=True)
class EvalConfig:
    """What one run computes. Every field is part of a checkpoint's fingerprint."""

    methods: tuple[str, ...] = METHODS
    beam_size: int = BEAM_SIZE
    exact_max_words: int = EXACT_MAX_WORDS
    target: str = TARGET_PREDICTED
    exact_bounds_words: int = EXACT_BOUNDS_WORDS

    def __post_init__(self) -> None:
        if self.exact_bounds_words > MAX_EXACT_WORDS:
            raise ValueError(
                f"exact bounds on {self.exact_bounds_words} words: the exact search is limited "
                f"to {MAX_EXACT_WORDS}"
            )
        if self.exact_max_words > self.exact_bounds_words:
            raise ValueError(
                f"the beam is checked against the exact bounds, so exact_max_words "
                f"({self.exact_max_words}) cannot exceed exact_bounds_words "
                f"({self.exact_bounds_words})"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "methods": list(self.methods),
            "beam_size": self.beam_size,
            "exact_max_words": self.exact_max_words,
            "exact_bounds_words": self.exact_bounds_words,
            "target": self.target,
        }


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _headline(set_key: str, row: dict[str, Any], stratum: str = "all") -> Headline:
    text = normalize_whitespace(row["text"])
    return Headline(
        set_key=set_key,
        id=int(row["id"]),
        text=text,
        n_words=len(tokenize_with_spans(text)),
        n_space_words=len(text.split()),
        stratum=stratum,
    )


def short_limit(sentfin_path: Path = SENTFIN_TEST) -> int:
    """The longest SEntFiN headline in words separated by spaces (ADR-052)."""
    return max(len(row["text"].split()) for row in _read(sentfin_path))


def load_sets(
    sample_size: int,
    phrasebank_path: Path = PHRASEBANK_TEST,
    sentfin_path: Path = SENTFIN_TEST,
) -> dict[str, HeadlineSet]:
    """The three sets, whole (sample_size 0) or as the seeded sample of sample_size per set.

    The sample keeps every short PhraseBank sentence and draws the long ones with
    random.Random(SAMPLE_SEED).sample; their strata get their share of the full split, so a
    mean over the sample estimates the mean over the split. SEntFiN is drawn the same way.
    In the full run every set is one stratum.

    Raises:
        ValueError: if sample_size cannot hold every short PhraseBank sentence.
    """
    limit = short_limit(sentfin_path)
    fpb_rows = _read(phrasebank_path)
    sf_rows = _read(sentfin_path)
    short_rows = [r for r in fpb_rows if len(r["text"].split()) <= limit]
    long_rows = [r for r in fpb_rows if len(r["text"].split()) > limit]

    if sample_size <= 0:
        phrasebank = HeadlineSet(
            PHRASEBANK_KEY, tuple(_headline(PHRASEBANK_KEY, r) for r in fpb_rows)
        )
        sentfin = HeadlineSet(SENTFIN_KEY, tuple(_headline(SENTFIN_KEY, r) for r in sf_rows))
    else:
        if sample_size < len(short_rows):
            raise ValueError(
                f"A sample of {sample_size} cannot keep all {len(short_rows)} short PhraseBank "
                "sentences"
            )
        n_long = min(sample_size - len(short_rows), len(long_rows))
        picked = random.Random(SAMPLE_SEED).sample(long_rows, n_long)
        rows = [(r, "short") for r in short_rows] + [(r, "long") for r in picked]
        rows.sort(key=lambda item: int(item[0]["id"]))
        phrasebank = HeadlineSet(
            PHRASEBANK_KEY,
            tuple(_headline(PHRASEBANK_KEY, r, stratum) for r, stratum in rows),
            shares={
                "short": len(short_rows) / len(fpb_rows),
                "long": len(long_rows) / len(fpb_rows),
            },
        )
        drawn = random.Random(SAMPLE_SEED).sample(sf_rows, min(sample_size, len(sf_rows)))
        drawn.sort(key=lambda r: int(r["id"]))
        sentfin = HeadlineSet(SENTFIN_KEY, tuple(_headline(SENTFIN_KEY, r) for r in drawn))

    short_ids = {int(r["id"]) for r in short_rows}
    short = HeadlineSet(
        SHORT_KEY,
        tuple(
            Headline(SHORT_KEY, h.id, h.text, h.n_words, h.n_space_words)
            for h in phrasebank.headlines
            if h.id in short_ids
        ),
    )
    return {PHRASEBANK_KEY: phrasebank, SHORT_KEY: short, SENTFIN_KEY: sentfin}


class CachedModel(SentimentModel):
    """A model that scores each distinct text once, for one headline's evaluation.

    The explainers, the deletion orders, the random orders and the beam search all ask for
    the same shortened texts; this keeps one prediction per text. Every other attribute
    (the Hugging Face pipeline Integrated Gradients needs, the label mapping) comes from the
    wrapped model.
    """

    def __init__(self, model: SentimentModel) -> None:
        self._model = model
        self._cache: dict[str, Prediction] = {}

    @property
    def name(self) -> str:
        return self._model.name

    @property
    def version(self) -> str:
        return self._model.version

    def predict(self, texts: list[str]) -> list[Prediction]:
        unseen = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if unseen:
            for t, pred in zip(unseen, self._model.predict(unseen), strict=True):
                self._cache[t] = pred
        return [self._cache[t] for t in texts]

    def __getattr__(self, attr: str) -> Any:
        if attr == "_model":  # not set yet: never recurse
            raise AttributeError(attr)
        return getattr(self._model, attr)


class ApproximationError(RuntimeError):
    """An explainer fell back to an approximation, which is never scored as the method."""


def _weights(
    method: str, text: str, model: SentimentModel, target: str
) -> tuple[list[float], dict[str, Any] | None]:
    """The method's word weights and, for Integrated Gradients, the error of their sum."""
    expl = get_explainer(method).explain(text, model, target=target)
    if expl.is_approximation:
        raise ApproximationError(
            f"{method} is only available as an approximation for {model.name} "
            f"({expl.approximation_of})"
        )
    return [a.weight for a in expl.attributions], ig_sum_check(expl)


def ig_sum_check(expl: Explanation) -> dict[str, Any] | None:
    """The error of IG's sum against the two ends of its path, and its size relative to
    F(headline) - F(start of the path), None when the two ends score alike (ADR-066).
    None for an explanation that carries no such error."""
    gap, error = expl.ig_endpoint_gap, expl.ig_sum_error
    if gap is None or error is None:
        return None
    return {
        "endpoint_gap": gap,
        "sum_error": error,
        "relative_error": abs(error) / abs(gap) if abs(gap) > IG_GAP_TOLERANCE else None,
    }


def check_methods(
    text: str, model: SentimentModel, methods: Sequence[str], target: str
) -> str | None:
    """Why the model cannot be evaluated with these methods, or None if it can.

    Each method explains the text once; one that falls back to an approximation names the
    reason, which the run records as the model's reason for "not run" (ADR-023).
    """
    try:
        for method in methods:
            _weights(method, text, model, target)
    except ApproximationError as exc:
        return str(exc)
    return None


def _scores(full: float, order: Sequence[int], game: DeletionGame) -> float:
    return aopc(full, deletion_curve(order, game))


def evaluate_headline(
    text: str, key: str, model: SentimentModel, config: EvalConfig
) -> dict[str, Any]:
    """Normalized comprehensiveness and sufficiency of each method on one headline.

    Returns a JSON-ready record: the predicted label and its probability, per method (and
    "random", the mean of 10 random orders) the raw AOPCs and normalized scores (None when
    the bounds are equal), the bounds used with their source, the lowest and highest AOPC of
    the orders scored, the beam's own bounds where it ran, the exact bounds where they were
    found, and the error of Integrated Gradients' sum where it ran (ig_sum, ADR-066).

    Raises:
        ApproximationError: if an explainer falls back to an approximation (ADR-023): a
            fallback must never be scored under the method's name.
    """
    started = time.perf_counter()
    clean = normalize_whitespace(text)
    cached = CachedModel(model)
    scorer = target_scorer(clean, cached, config.target)
    game = DeletionGame(clean, scorer)
    full = game.full_value

    raw: dict[str, dict[str, float]] = {}
    ig_sum = None
    for method in config.methods:
        weights, check = _weights(method, clean, cached, config.target)
        if method == "integrated_gradients":
            ig_sum = check
        raw[method] = {
            "comprehensiveness_aopc": _scores(full, comprehensiveness_order(weights), game),
            "sufficiency_aopc": _scores(full, sufficiency_order(weights), game),
        }
    random_raw = random_aopcs(random_orders(game.n_words, key), full, game)

    source, search, beam = _bound_search(game, config)
    found = [v for r in raw.values() for v in r.values()] + [v for pair in random_raw for v in pair]
    bounds = search.bounds.including(found)

    methods: dict[str, dict[str, Any]] = {}
    for method, r in raw.items():
        methods[method] = {
            **r,
            "comprehensiveness": normalized_aopc(r["comprehensiveness_aopc"], bounds),
            "sufficiency": normalized_aopc(r["sufficiency_aopc"], bounds),
        }
    comp = [normalized_aopc(c, bounds) for c, _ in random_raw]
    suff = [normalized_aopc(s, bounds) for _, s in random_raw]
    methods[RANDOM] = {
        "comprehensiveness_aopc": sum(c for c, _ in random_raw) / len(random_raw),
        "sufficiency_aopc": sum(s for _, s in random_raw) / len(random_raw),
        "comprehensiveness": None if bounds.equal else sum(comp) / len(comp),  # type: ignore[arg-type]
        "sufficiency": None if bounds.equal else sum(suff) / len(suff),  # type: ignore[arg-type]
    }

    own = search.bounds
    return {
        "n_words": game.n_words,
        "label": scorer.label,
        "full_value": full,
        "methods": methods,
        "bounds": {
            "source": source,
            "lower": bounds.lower,
            "upper": bounds.upper,
            "seen_lower": min(found),
            "seen_upper": max(found),
            "beam_lower": None if beam is None else beam.bounds.lower,
            "beam_upper": None if beam is None else beam.bounds.upper,
            # How far an order scored here lay beyond the search's own bounds: above 1e-12 it
            # is more than float rounding (the same AOPC summed in another order).
            "widened_by": max(own.lower - bounds.lower, bounds.upper - own.upper),
            "widened": bounds.lower < own.lower - WIDENED_TOLERANCE
            or bounds.upper > own.upper + WIDENED_TOLERANCE,
            "equal": bounds.equal,
        },
        "exact": {"lower": own.lower, "upper": own.upper} if source == "exact" else None,
        "ig_sum": ig_sum,
        "texts_scored": game.texts_scored,
        "seconds": time.perf_counter() - started,
    }


def _bound_search(
    game: DeletionGame, config: EvalConfig
) -> tuple[str, BoundSearch, BoundSearch | None]:
    """The search whose bounds normalize a headline ("exact" or "beam"), and the beam's own
    search wherever it runs: above exact_bounds_words, and for the check on exact_max_words
    words or fewer. The exact search scores every set first, so a beam after it is cached."""
    n, full = game.n_words, game.full_value
    if n > config.exact_bounds_words:
        beam = beam_bounds(n, full, game, config.beam_size)
        return "beam", beam, beam
    exact = exact_bounds(n, full, game)
    checked = beam_bounds(n, full, game, config.beam_size) if n <= config.exact_max_words else None
    return "exact", exact, checked


def bound_gaps(
    text: str, model: SentimentModel, beam_sizes: Sequence[int], target: str = TARGET_PREDICTED
) -> dict[str, Any]:
    """The exact AOPC bounds of a short headline and how far each beam size falls from them.

    A gap is the larger distance of the two bounds from the exact ones, in the units of the
    explained probability; it is what ADR-052's 0.01 check measures.
    """
    clean = normalize_whitespace(text)
    game = DeletionGame(clean, target_scorer(clean, CachedModel(model), target))
    exact = exact_bounds(game.n_words, game.full_value, game).bounds
    beams: dict[str, dict[str, float]] = {}
    for size in beam_sizes:
        found = beam_bounds(game.n_words, game.full_value, game, size).bounds
        gap = max(abs(found.lower - exact.lower), abs(found.upper - exact.upper))
        beams[str(size)] = {"lower": found.lower, "upper": found.upper, "gap": gap}
    return {
        "n_words": game.n_words,
        "exact": {"lower": exact.lower, "upper": exact.upper},
        "beam": beams,
    }


def estimate_seconds(timed: Sequence[tuple[int, float]], word_counts: Sequence[int]) -> float:
    """An estimate of the seconds a set takes, from headlines timed on the same machine.

    Above the exact limit the beam search dominates and scores on the order of beam size x
    words squared texts per headline, so the time per squared word of the timed headlines is
    scaled to the set's squared word counts. It is an approximation: the exact search on short
    headlines, the explainers and the model's cost per text do not grow with words squared.
    """
    per_squared_word = sum(s for _, s in timed) / sum(n * n for n, _ in timed)
    return per_squared_word * sum(n * n for n in word_counts)


# The worked example of docs/EXPLAINABILITY.md: the model, set and method it explains.
EXAMPLE_MODEL = "fine_tuned"
EXAMPLE_METHOD = "occlusion"


def example_record(records: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The headline the worked example explains: the shortest whose bounds differ, ties by id.

    It is chosen by length alone, never by its scores, so a short headline can be followed
    step by step.
    """
    defined = [r for r in records if not r["bounds"]["equal"]]
    return min(defined, key=lambda r: (r["n_words"], r["id"]), default=None)


def worked_example(
    text: str, key: str, model: SentimentModel, config: EvalConfig, method: str
) -> dict[str, Any]:
    """One headline's comprehensiveness, step by step, for the plain-language explanation.

    The bounds are those of evaluate_headline for the same headline (exact, or the beam's
    moved out to every order scored there), so the normalized score here equals the one in
    its record.
    """
    clean = normalize_whitespace(text)
    cached = CachedModel(model)
    scorer = target_scorer(clean, cached, config.target)
    game = DeletionGame(clean, scorer)
    full = game.full_value
    words = [s.token for s in game.spans]
    weights, _ = _weights(method, clean, cached, config.target)
    order = comprehensiveness_order(weights)
    curve = deletion_curve(order, game)
    value = aopc(full, curve)

    record = evaluate_headline(clean, key, cached, config)
    bounds = record["bounds"]
    _, search, _ = _bound_search(game, config)
    return {
        "method": method,
        "label": scorer.label,
        "text": clean,
        "words": words,
        "weights": weights,
        "order": [words[i] for i in order],
        "full_value": full,
        "steps": [
            {
                "deleted": words[i],
                "text": game.text_without(frozenset(order[: k + 1])),
                "probability": p,
                "drop": full - p,
            }
            for k, (i, p) in enumerate(zip(order, curve, strict=True))
        ],
        "aopc": value,
        "bounds": {"lower": bounds["lower"], "upper": bounds["upper"]},
        "source": bounds["source"],
        "widened": bounds["widened"],
        "best_order": [words[i] for i in search.upper_order],
        "worst_order": [words[i] for i in search.lower_order],
        "normalized": record["methods"][method]["comprehensiveness"],
    }


def beam_stability(
    text: str, model: SentimentModel, beam_sizes: Sequence[int], target: str = TARGET_PREDICTED
) -> dict[str, Any]:
    """How far each beam's AOPC bounds fall from the widest beam's, on a headline too long
    for the exact search: the bounds stop changing once the beam is wide enough."""
    clean = normalize_whitespace(text)
    game = DeletionGame(clean, target_scorer(clean, CachedModel(model), target))
    found = {
        size: beam_bounds(game.n_words, game.full_value, game, size).bounds for size in beam_sizes
    }
    widest = found[max(beam_sizes)]
    return {
        "n_words": game.n_words,
        "widest": max(beam_sizes),
        "beam": {
            str(size): {
                "lower": b.lower,
                "upper": b.upper,
                "gap": max(abs(b.lower - widest.lower), abs(b.upper - widest.upper)),
            }
            for size, b in found.items()
        },
    }
