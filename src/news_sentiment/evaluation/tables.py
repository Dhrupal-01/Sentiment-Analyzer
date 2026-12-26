"""Result tables built from reports/eval/benchmark_results.json.

Every document that shows a result table (README, docs/EVALUATION.md, docs/report/) builds it
here from the saved results, so each prints the same rows and no number is typed by hand.

Result table 1 (ADR-049) gives each model's macro-F1 on the Financial PhraseBank test split
and on SEntFiN single test, and the drop from one to the other. Result table 2 gives each
model's accuracy per company decision on SEntFiN, next to the best a one-label model can do.
"""

import json
import re
from collections.abc import Callable
from typing import Any

from news_sentiment.evaluation.comparisons import render_comparisons_markdown
from news_sentiment.evaluation.sentfin import sentfin_dir
from news_sentiment.models.catalog import (
    MAIN_DROPS,
    SENTFIN_TRAINED,
    display_name,
    ordered,
    training_label,
)

FPB_KEY = "financial_phrasebank"
SENTFIN_TEST_KEY = "sentfin_single_test"
DROP_KEY = "phrasebank_to_sentfin_drop"
NOT_RUN = "not run"
NOT_SCORED = "—"
# The model whose training run's seed statistics result table 1 can show (ADR-049).
SEEDED_SENTFIN_MODEL = "fine_tuned_sentfin"

# Seed statistics, as scripts/check_claims.py reads them from the training run's summary:
# best_seed, seeds, and the SEntFiN single test Macro-F1 mean and std over the seeds.
SeedStats = dict[str, Any]

SENTFIN_COMPARISONS_FOOTER = (
    "The main comparisons were fixed in ADR-049 before any SEntFiN run; the others are "
    "exploratory. FinBERT is contaminated on the Financial PhraseBank only, so on SEntFiN it "
    "is compared."
)


def has_sentfin(data: dict[str, Any]) -> bool:
    """Whether the results hold any model scored on SEntFiN single test."""
    return bool(_scored(data, SENTFIN_TEST_KEY))


def _scored(data: dict[str, Any], key: str) -> dict[str, dict[str, Any]]:
    entries = data.get(key) or []
    return {
        e["model_name"]: e
        for e in entries
        if isinstance(e, dict) and e.get("metrics", {}).get("sample_size", 0) > 0
    }


def _f1(entry: dict[str, Any]) -> str:
    m = entry["metrics"]
    lo, hi = m["bootstrap_ci_macro_f1"]
    return f"{m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]"


def _difference(entry: dict[str, Any]) -> str:
    return f"{entry['difference']:+.3f} [{entry['ci_low']:+.3f}, {entry['ci_high']:+.3f}]"


def _size(entries: dict[str, dict[str, Any]]) -> int:
    return max((e["metrics"]["sample_size"] for e in entries.values()), default=0)


# Entries of "not_run" that name a benchmark, not a model (scripts/evaluate.py).
NOT_RUN_BENCHMARKS = frozenset({"in_domain_benchmark", "sentfin"})


def _not_run_models(data: dict[str, Any]) -> dict[str, str]:
    """Models the run did not evaluate, with the reason, as the results record them."""
    not_run = data.get("not_run") or {}
    return {k: v for k, v in not_run.items() if k not in NOT_RUN_BENCHMARKS}


def domain_gap_cells(
    data: dict[str, Any], seeds: SeedStats | None = None
) -> list[tuple[str, list[str]]]:
    """Each row of result table 1: the model key, then its five cells.

    The cells are the model's name, its training, its PhraseBank and SEntFiN macro-F1 with
    95% intervals, and its drop. Empty when no model was scored on SEntFiN single test. With
    seeds, a sixth cell after the SEntFiN score holds the SEntFiN single test Macro-F1 mean
    ± std of the model fine-tuned on SEntFiN over its seeds, and "—" for every other model.
    """
    if not has_sentfin(data):
        return []
    fpb, sentfin = _scored(data, FPB_KEY), _scored(data, SENTFIN_TEST_KEY)
    drops = (data.get(DROP_KEY) or {}).get("models", {})
    not_run = _not_run_models(data)
    rows = []
    for key in ordered(set(fpb) | set(sentfin) | set(not_run)):
        if key in SENTFIN_TRAINED:
            fpb_cell = NOT_SCORED
        elif key in fpb:
            contaminated = fpb[key].get("contamination", {}).get("is_contaminated")
            fpb_cell = _f1(fpb[key]) + (" (contaminated)" if contaminated else "")
        else:
            fpb_cell = NOT_RUN
        sentfin_cell = _f1(sentfin[key]) if key in sentfin else NOT_RUN
        drop = drops.get(key)
        if key in SENTFIN_TRAINED:
            drop_cell = NOT_SCORED
        elif drop is None or "not_run" in drop:
            drop_cell = NOT_RUN
        elif "not_reported" in drop:
            drop_cell = "not reported"
        else:
            drop_cell = _difference(drop) + (" (main)" if key in MAIN_DROPS else "")
        seed_cells = []
        if seeds:
            seed_cells.append(
                f"{seeds['mean']:.3f} ± {seeds['std']:.3f}"
                if key == SEEDED_SENTFIN_MODEL
                else NOT_SCORED
            )
        rows.append(
            (
                key,
                [
                    display_name(key),
                    training_label(key),
                    fpb_cell,
                    sentfin_cell,
                    *seed_cells,
                    drop_cell,
                ],
            )
        )
    return rows


def domain_gap_header(data: dict[str, Any], seeds: SeedStats | None = None) -> list[str]:
    """The column titles of result table 1, with each test set's size."""
    n_fpb = _size(_scored(data, FPB_KEY))
    n_sentfin = _size(_scored(data, SENTFIN_TEST_KEY))
    seed_title = [f"SEntFiN single test, {len(seeds['seeds'])} seeds (μ ± σ)"] if seeds else []
    return [
        "Model",
        "Training",
        f"Financial PhraseBank test (N={n_fpb})",
        f"SEntFiN single test (N={n_sentfin})",
        *seed_title,
        "Drop, PhraseBank − SEntFiN [95% CI]",
    ]


def _sentfin_train_majority() -> str | None:
    """The most common label in SEntFiN single train, from metadata.json."""
    meta = sentfin_dir() / "metadata.json"
    if not meta.is_file():
        return None
    labels: dict[str, int] = json.loads(meta.read_text(encoding="utf-8"))["split_labels"]["train"]
    return max(labels, key=labels.__getitem__)


def _seed_choice(seeds: SeedStats) -> str:
    """Which seed the model fine-tuned on SEntFiN is, and how it was chosen."""
    listed = ", ".join(str(s) for s in seeds["seeds"])
    return (
        f"{display_name(SEEDED_SENTFIN_MODEL)} is seed {seeds['best_seed']} of seeds {listed}, "
        "chosen on SEntFiN validation Macro-F1"
    )


def domain_gap_notes(data: dict[str, Any], seeds: SeedStats | None = None) -> list[str]:
    """The sentences under result table 1, each a paragraph of its own (no Markdown marks)."""
    rows = {key for key, _ in domain_gap_cells(data)}
    notes = [
        "Macro-F1 with its 95% CI from 1,000 bootstrap resamples (seed 42). The drop is the "
        "PhraseBank score minus the SEntFiN score; its 95% CI comes from 10,000 resamples that "
        "draw each test set on its own (seed 42), because the two sets hold different "
        "sentences (ADR-049).",
        f"The drop of {', '.join(display_name(m) for m in MAIN_DROPS)} is the main result, "
        "fixed in ADR-049 before any SEntFiN run; the other drops are exploratory.",
    ]
    if "finbert" in rows:
        notes.append(
            f"{display_name('finbert')} was trained on the Financial PhraseBank, so its "
            "PhraseBank score is contaminated and its drop is not reported. Its model card "
            "names no SEntFiN data, so on SEntFiN it is compared like the other models "
            "(ADR-049)."
        )
    if rows & SENTFIN_TRAINED:
        notes.append(
            "Models trained on SEntFiN are scored on SEntFiN only, so they have no PhraseBank "
            "score and no drop."
        )
    if seeds and SEEDED_SENTFIN_MODEL in rows:
        notes.append(
            f"{_seed_choice(seeds)}; SEntFiN test played no part in the choice. Its seeds "
            "column is the mean ± standard deviation of the SEntFiN single test Macro-F1 of all "
            f"{len(seeds['seeds'])} seeds."
        )
    majority = _sentfin_train_majority()
    if "majority" in rows and majority and majority != "neutral":
        notes.append(
            f"The {display_name('majority').lower()} always predicts neutral; the most common "
            f"label in SEntFiN single train is {majority}."
        )
    not_run = {k: v for k, v in _not_run_models(data).items() if k in rows}
    if not_run:
        listed = "; ".join(f"`{k}` ({v})" for k, v in sorted(not_run.items()))
        notes.append(f"Models marked not run were not evaluated in this run: {listed}.")
    return notes


def domain_gap_table(
    data: dict[str, Any],
    name: Callable[[str], str] | None = None,
    seeds: SeedStats | None = None,
) -> list[str]:
    """Result table 1 in Markdown, with its notes. Empty without SEntFiN results.

    With seeds, a column next to the SEntFiN scores gives the seed mean ± std of the model
    fine-tuned on SEntFiN.
    """
    rows = domain_gap_cells(data, seeds)
    if not rows:
        return []
    header = domain_gap_header(data, seeds)
    lines = [
        "| " + " | ".join(header) + " |",
        "| :--- | :--- |" + " :---: |" * (len(header) - 2),
    ]
    for key, cells in rows:
        shown = [name(key) if name else cells[0], *cells[1:]]
        lines.append("| " + " | ".join(shown) + " |")
    for note in domain_gap_notes(data, seeds):
        lines.extend(["", f"*{note}*"])
    return lines


def sentfin_comparison_lines(
    data: dict[str, Any], name: Callable[[str], str] = display_name
) -> list[str]:
    """The paired comparisons on SEntFiN single test (ADR-049), in Markdown."""
    comparisons = data.get("sentfin_comparisons")
    if not comparisons or not has_sentfin(data):
        return []
    return render_comparisons_markdown(
        comparisons, name=name, footer=SENTFIN_COMPARISONS_FOOTER, sentences="headlines"
    )


# The hyphen of a negative number, not of a range or a compound ("2011-2015", "F1-3").
_NEGATIVE = re.compile(r"(?<![\w.\-])-(?=\d)")


def tex_escape(text: str) -> str:
    """Text for LaTeX: the special characters escaped, code marks dropped, dashes spelled, and
    the hyphen of a negative number set as a minus sign."""
    for old, new in (
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("`", ""),
        ("—", "---"),
        ("−", "$-$"),
    ):
        text = text.replace(old, new)
    return _NEGATIVE.sub("$-$", text)


def domain_gap_tex_sentences(data: dict[str, Any], seeds: SeedStats | None = None) -> list[str]:
    """main.tex: one sentence per line for each SEntFiN result, then the main comparisons.

    A line holds the numbers of the models it names only, so the number check can read it.
    With seeds, the model fine-tuned on SEntFiN also gets its seed mean and std.
    """
    sentfin = _scored(data, SENTFIN_TEST_KEY)
    if not sentfin:
        return []
    drops = (data.get(DROP_KEY) or {}).get("models", {})
    sentences = []
    for key in ordered(sentfin):
        m = sentfin[key]["metrics"]
        lo, hi = m["bootstrap_ci_macro_f1"]
        name = tex_escape(display_name(key))
        sentences.append(
            f"On SEntFiN single test ($N={m['sample_size']}$), {name} achieved "
            f"{m['accuracy'] * 100:.1f}\\% accuracy and a Macro-F1 of ${m['macro_f1']:.3f}$ "
            f"[95\\% CI: ${lo:.3f}, {hi:.3f}$]."
        )
        if seeds and key == SEEDED_SENTFIN_MODEL:
            sentences.append(
                f"{tex_escape(_seed_choice(seeds))}; over the {len(seeds['seeds'])} seeds, "
                "its SEntFiN single test Macro-F1 is "
                f"${seeds['mean']:.3f} \\pm {seeds['std']:.3f}$ (mean $\\pm$ standard deviation)."
            )
        drop = drops.get(key) or {}
        if "difference" in drop:
            kind = "main" if key in MAIN_DROPS else "exploratory"
            sentences.append(
                f"The drop of {name} from the PhraseBank test split to SEntFiN single test "
                f"({kind}) is ${drop['difference']:+.3f}$ "
                f"[95\\% CI: ${drop['ci_low']:+.3f}, {drop['ci_high']:+.3f}$]."
            )
        elif "not_reported" in drop:
            sentences.append(
                f"The drop of {name} is not reported: it was trained on the Financial PhraseBank."
            )
    run = next((d for d in drops.values() if "n_resamples" in d), None)
    if run:
        sentences.append(
            f"Each drop comes from {run['n_resamples']:,} resamples that draw each test set on "
            "its own."
        )
    for key, reason in sorted(_not_run_models(data).items()):
        reason = tex_escape(reason).rstrip(".")
        sentences.append(f"{tex_escape(display_name(key))} was not run: {reason}.")
    for c in data.get("sentfin_comparisons") or []:
        if c["kind"] != "main":
            continue
        a, b = (tex_escape(display_name(c[k])) for k in ("model_a", "model_b"))
        pair = f"{a} with {b}"
        if "difference" in c:
            sentences.append(
                f"In the main comparison on SEntFiN single test of {pair}, the Macro-F1 "
                f"difference is ${c['difference']:+.3f}$ "
                f"[95\\% CI: ${c['ci_low']:+.3f}, {c['ci_high']:+.3f}$]."
            )
        else:
            sentences.append(
                f"The main comparison on SEntFiN single test of {pair} was not run: "
                f"{tex_escape(c['not_run']).rstrip('.')}."
            )
    return sentences


DECISIONS_KEY = "sentfin_decision_accuracy"
DECISION_SET_TITLES = {
    "sentfin_single_test": "SEntFiN single test",
    "sentfin_agree": "Agree",
    "sentfin_mixed": "Mixed",
    "sentfin_mixed_positive_and_negative": "Mixed, positive and negative",
}
CEILING_LABEL = "Ceiling: best one-label model"


def decision_cells(data: dict[str, Any]) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Result table 2: the column titles, then the ceiling row and one row per model.

    Each row is a key ("" for the ceiling) and its cells. Empty without decision results.
    """
    report = data.get(DECISIONS_KEY) or {}
    sets = {k: report["sets"][k] for k in DECISION_SET_TITLES if k in report.get("sets", {})}
    if not sets:
        return [], []
    header = ["Model"] + [
        f"{DECISION_SET_TITLES[k]} ({s['headlines']} headlines, {s['decisions']} decisions)"
        for k, s in sets.items()
    ]
    rows: list[tuple[str, list[str]]] = [
        ("", [CEILING_LABEL] + [f"{s['ceiling']:.3f}" for s in sets.values()])
    ]
    models = {m for s in sets.values() for m in s["models"]}
    for key in ordered(models):
        cells = [display_name(key)]
        for s in sets.values():
            v = s["models"].get(key)
            cells.append(
                f"{v['accuracy']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]" if v else NOT_RUN
            )
        rows.append((key, cells))
    return header, rows


def decision_notes(data: dict[str, Any]) -> list[str]:
    """The sentences under result table 2, each a paragraph of its own (no Markdown marks)."""
    report = data.get(DECISIONS_KEY) or {}
    if not report.get("sets"):
        return []
    return [
        "Accuracy per company decision: each company label is one decision, and a headline's "
        "label is right for the companies that have it. The ceiling is the share of decisions "
        "that the best single label for each headline gets right; no model that gives one "
        "label per headline can score higher.",
        f"95% CI from {report['n_resamples']:,} bootstrap resamples of whole headlines "
        f"(seed {report['seed']}), because the decisions of one headline share its label.",
        "The last column holds the mixed headlines whose companies include both a positive and "
        "a negative label. It is part of the mixed column, so its interval rests on fewer "
        "headlines.",
        "All results in this table are exploratory (ADR-049).",
    ]


def decision_table(data: dict[str, Any], name: Callable[[str], str] | None = None) -> list[str]:
    """Result table 2 in Markdown, with its notes. Empty without decision results."""
    header, rows = decision_cells(data)
    if not rows:
        return []
    lines = [
        "| " + " | ".join(header) + " |",
        "| :--- |" + " :---: |" * (len(header) - 1),
    ]
    for key, cells in rows:
        shown = [name(key) if name and key else cells[0], *cells[1:]]
        lines.append("| " + " | ".join(shown) + " |")
    for note in decision_notes(data):
        lines.extend(["", f"*{note}*"])
    return lines
