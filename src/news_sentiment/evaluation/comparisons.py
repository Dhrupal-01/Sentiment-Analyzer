"""Model comparisons on the Financial PhraseBank test split (ADR-039) and on SEntFiN single
test (ADR-049), and the drop from one to the other.

Each comparison is a paired bootstrap of the macro-F1 difference on the same test
sentences. The main comparisons were fixed before any run; every other pair of
uncontaminated models is exploratory. A model contaminated on a test set (FinBERT on the
PhraseBank) is never compared on it.
"""

from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from news_sentiment.evaluation.metrics import (
    independent_bootstrap_macro_f1_difference,
    paired_bootstrap_macro_f1_difference,
)
from news_sentiment.models.catalog import MAIN_COMPARISONS, MAIN_DROPS, ordered

if TYPE_CHECKING:
    from news_sentiment.evaluation.runner import ModelEvaluationOutput

# Printed above the contaminated model's row, which every results table shows apart.
CONTAMINATED_HEADING = (
    "**Contaminated: trained on Financial PhraseBank, so shown apart and left out of every "
    "comparison.**"
)


def compare_models(
    outputs: Sequence["ModelEvaluationOutput"],
    n_resamples: int = 10_000,
    seed: int = 42,
    main: Sequence[tuple[str, str]] = MAIN_COMPARISONS,
) -> list[dict[str, Any]]:
    """The main comparisons, then the exploratory ones, for the evaluated models.

    main is the list fixed for this test set: MAIN_COMPARISONS for the PhraseBank (ADR-039),
    SENTFIN_MAIN_COMPARISONS for SEntFiN single test (ADR-049).

    A main comparison whose models were not both evaluated is kept, with the reason under
    "not_run", so a missing result is never mistaken for an omission.
    """
    usable = {
        o.model_name: o
        for o in outputs
        if not o.contamination.is_contaminated and o.metrics.sample_size > 0
    }
    reference: list[int] | None = None
    for o in usable.values():
        if reference is None:
            reference = o.item_ids
        elif o.item_ids != reference:
            raise ValueError(
                f"Comparisons need every model scored on the same test sentences; "
                f"'{o.model_name}' was scored on different ones."
            )

    def compare(a: str, b: str, kind: str) -> dict[str, Any]:
        entry: dict[str, Any] = {"model_a": a, "model_b": b, "kind": kind}
        missing = sorted({a, b} - set(usable))
        if missing:
            verb = "was" if len(missing) == 1 else "were"
            entry["not_run"] = f"{', '.join(missing)} {verb} not evaluated in this run"
            return entry
        result = paired_bootstrap_macro_f1_difference(
            usable[a].true_labels,
            usable[a].predicted_labels,
            usable[b].predicted_labels,
            n_resamples=n_resamples,
            seed=seed,
        )
        return entry | asdict(result)

    comparisons = [compare(a, b, "main") for a, b in main]
    names = ordered(usable)
    for i, a in enumerate(names):
        for b in names[:i]:
            if (a, b) not in main:
                comparisons.append(compare(a, b, "exploratory"))
    return comparisons


PHRASEBANK_COMPARISONS_FOOTER = (
    "The main comparisons were fixed in ADR-039 before any run; the others are exploratory. "
    "The contaminated model is left out of every comparison."
)


def render_comparisons_markdown(
    comparisons: Sequence[dict[str, Any]],
    name: Callable[[str], str] = lambda key: f"`{key}`",
    footer: str = PHRASEBANK_COMPARISONS_FOOTER,
    sentences: str = "sentences",
) -> list[str]:
    """A Markdown table of the comparisons and the sentences that explain it.

    footer says where the main comparisons were fixed; sentences names what the test set
    holds ("sentences" for the PhraseBank, "headlines" for SEntFiN).
    """
    if not comparisons:
        return ["*No comparisons: fewer than two uncontaminated models were evaluated.*"]
    lines = [
        "| Comparison (A vs B) | Kind | Macro-F1 A | Macro-F1 B | A − B [95% CI] |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for c in comparisons:
        pair = f"{name(c['model_a'])} vs {name(c['model_b'])}"
        kind = c["kind"].capitalize()
        if "not_run" in c:
            lines.append(f"| {pair} | {kind} | not run: {c['not_run']} | — | — |")
            continue
        lines.append(
            f"| {pair} | {kind} | {c['macro_f1_a']:.3f} | {c['macro_f1_b']:.3f} | "
            f"{c['difference']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] |"
        )
    run = next((c for c in comparisons if "n_resamples" in c), None)
    method = (
        f"Paired bootstrap: {run['n_resamples']:,} resamples of the same test {sentences} "
        f"for both models, seed {run['seed']}, {run['confidence_level']:.0%} percentile "
        "interval."
        if run
        else f"Paired bootstrap of the same test {sentences} for both models."
    )
    lines.extend(
        [
            "",
            f"*{method} An interval that excludes zero means A and B differ on this test "
            f"set. {footer}*",
        ]
    )
    return lines


DROP_NOT_REPORTED = (
    "trained on the Financial PhraseBank, so its PhraseBank score was measured on its own "
    "training data (ADR-049)"
)


def phrasebank_to_sentfin_drops(
    fpb_outputs: Sequence["ModelEvaluationOutput"],
    sentfin_outputs: Sequence["ModelEvaluationOutput"],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Each model's macro-F1 on the PhraseBank test split minus its macro-F1 on SEntFiN
    single test, with each set resampled on its own (ADR-049).

    A model contaminated on the PhraseBank gets no drop, only the reason. A main drop whose
    model was not scored on both sets is kept, with the reason under "not_run".
    """
    fpb = {o.model_name: o for o in fpb_outputs if o.metrics.sample_size > 0}
    sentfin = {o.model_name: o for o in sentfin_outputs if o.metrics.sample_size > 0}
    models: dict[str, dict[str, Any]] = {}
    for name in set(fpb) & set(sentfin):
        a, b = fpb[name], sentfin[name]
        if a.contamination.is_contaminated:
            models[name] = {"not_reported": DROP_NOT_REPORTED}
            continue
        result = independent_bootstrap_macro_f1_difference(
            a.true_labels,
            a.predicted_labels,
            b.true_labels,
            b.predicted_labels,
            n_resamples=n_resamples,
            seed=seed,
        )
        models[name] = {"kind": "main" if name in MAIN_DROPS else "exploratory"} | asdict(result)
    for name in MAIN_DROPS:
        if name not in models:
            models[name] = {
                "kind": "main",
                "not_run": f"{name} was not evaluated on both sets in this run",
            }
    return {
        "from": "financial_phrasebank",
        "to": "sentfin_single_test",
        "method": (
            "macro-F1 on the PhraseBank test split minus macro-F1 on SEntFiN single test; "
            "percentile bootstrap that resamples each set on its own"
        ),
        "models": {name: models[name] for name in ordered(models)},
    }
