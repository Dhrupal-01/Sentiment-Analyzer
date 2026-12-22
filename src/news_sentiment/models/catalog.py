"""One list of the models the reports cover: their order, display names and training.

Every table (scripts/evaluate.py, scripts/report_figures.py, scripts/check_claims.py) reads
this, so a new model appears everywhere in the same place. Kept free of heavy imports so the
scripts can use it without the ML extra.
"""

from collections.abc import Iterable

# Baselines first, then zero-shot models, then models trained on PhraseBank train, then
# FinBERT: it was trained on PhraseBank, so on PhraseBank its result is shown apart and never
# compared. The models trained on SEntFiN come last; they are scored on SEntFiN only.
MODEL_ORDER: tuple[str, ...] = (
    "majority",
    "tfidf_logreg",
    "vader",
    "roberta",
    "fine_tuned",
    "finbert",
    "tfidf_logreg_sentfin",
    "fine_tuned_sentfin",
)

# Trained on SEntFiN "single" train, so scored on the SEntFiN sets only and never given a
# drop from the PhraseBank (ADR-049).
SENTFIN_TRAINED: frozenset[str] = frozenset({"tfidf_logreg_sentfin", "fine_tuned_sentfin"})

DISPLAY_NAMES: dict[str, str] = {
    "majority": "Majority baseline",
    "tfidf_logreg": "TF-IDF + logistic regression",
    "vader": "VADER",
    "roberta": "Twitter-RoBERTa",
    "fine_tuned": "Fine-tuned DistilRoBERTa",
    "finbert": "FinBERT",
    "tfidf_logreg_sentfin": "TF-IDF + logistic regression (SEntFiN)",
    "fine_tuned_sentfin": "DistilRoBERTa fine-tuned on SEntFiN",
}

# How each model relates to the PhraseBank test split, as the tables label it.
TRAINING: dict[str, str] = {
    "majority": "Constant baseline (always neutral)",
    "tfidf_logreg": "Trained on PhraseBank train",
    "vader": "Zero-shot (general-purpose lexicon)",
    "roberta": "Zero-shot (trained on tweets)",
    "fine_tuned": "Trained on PhraseBank train",
    # Printed only where FinBERT is not contaminated; on the PhraseBank tables say
    # "Contaminated" instead (ADR-015, ADR-049).
    "finbert": "Trained on PhraseBank",
    "tfidf_logreg_sentfin": "Trained on SEntFiN single train",
    "fine_tuned_sentfin": "Trained on SEntFiN single train",
}


def display_name(name: str) -> str:
    """The name tables print for a model; unknown models keep their registry name."""
    return DISPLAY_NAMES.get(name, name)


def training_label(name: str) -> str:
    """How the model was trained, relative to the PhraseBank test split."""
    return TRAINING.get(name, "Unknown training")


def ordered(names: Iterable[str]) -> list[str]:
    """The names in MODEL_ORDER; models not in it follow, alphabetically."""
    known = {name: i for i, name in enumerate(MODEL_ORDER)}
    return sorted(set(names), key=lambda n: (known.get(n, len(known)), n))


# The main comparisons on the PhraseBank test split, fixed in ADR-039 before any run, as
# (model A, model B): the paired bootstrap reports A's macro-F1 minus B's. Every other pair
# of uncontaminated models is exploratory.
MAIN_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("roberta", "tfidf_logreg"),
    ("fine_tuned", "tfidf_logreg"),
    ("vader", "majority"),
)

# The main comparisons on SEntFiN single test, fixed in ADR-049 before any SEntFiN run.
SENTFIN_MAIN_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("fine_tuned", "tfidf_logreg"),
    ("fine_tuned_sentfin", "fine_tuned"),
    ("fine_tuned_sentfin", "tfidf_logreg_sentfin"),
)

# The main drop from the PhraseBank test split to SEntFiN single test, fixed in ADR-049
# before any SEntFiN run. Every other model's drop is exploratory; FinBERT's is not reported.
MAIN_DROPS: tuple[str, ...] = ("fine_tuned",)
