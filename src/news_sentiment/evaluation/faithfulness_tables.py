"""Result table 3 and the other faithfulness sections, from faithfulness_results.json.

Every number printed here is a value of the results file that scripts/faithfulness.py
wrote. Until a file holds normalized AOPC results (the old VADER run of the deletion-gain
metric does not), every section says that the evaluation has not been run.
"""

from typing import Any

from news_sentiment.evaluation.faithfulness import (
    PHRASEBANK_KEY,
    RANDOM,
    SENTFIN_KEY,
    SET_KEYS,
    SHORT_KEY,
)
from news_sentiment.evaluation.faithfulness_stats import (
    MAIN_METHOD_PAIRS,
    MAIN_MODEL,
    MAIN_SET_METHODS,
    POOLED,
)
from news_sentiment.evaluation.tables import tex_escape
from news_sentiment.models.catalog import display_name, ordered

PENDING = (
    "*Pending: the faithfulness evaluation fixed in ADR-052 has not been run yet; "
    "`reports/explainability/faithfulness_results.json` holds no normalized AOPC results.*"
)
METHOD_TITLES = {
    "occlusion": "Occlusion",
    "integrated_gradients": "Integrated Gradients",
    "shap": "SHAP",
    RANDOM: "Random orders",
}
METRIC_TITLES = {
    "comprehensiveness": "Normalized comprehensiveness",
    "sufficiency": "Normalized sufficiency",
}
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
DASH = "—"
FAITH_FILE = "`reports/explainability/faithfulness_results.json`"


def has_results(faith: dict[str, Any]) -> bool:
    return bool(faith.get("results"))


def _set_titles(faith: dict[str, Any]) -> dict[str, str]:
    limit = faith["sets"][SHORT_KEY]["max_space_words"]
    return {
        PHRASEBANK_KEY: "PhraseBank test",
        SHORT_KEY: f"PhraseBank, {limit} words or fewer",
        SENTFIN_KEY: "SEntFiN single test",
    }


def _models(faith: dict[str, Any]) -> list[str]:
    return ordered(faith["results"]["models"])


def _label(faith: dict[str, Any], model: str | None) -> str:
    if model == POOLED:
        n = len(faith["results"]["pooled_models"])
        return f"Averaged over the {NUMBER_WORDS.get(n, str(n))} models"
    return display_name(model or "")


def _num(x: float, signed: bool = False) -> str:
    """Three decimals; a value that rounds to zero prints as zero, never as -0.000."""
    x = 0.0 if round(x, 3) == 0 else x
    return format(x, "+.3f" if signed else ".3f")


def _cell(r: dict[str, Any] | None, signed: bool = False) -> str:
    if r is None or r.get("mean") is None:
        return DASH
    if r.get("ci_low") is None:
        return _num(r["mean"], signed)
    return f"{_num(r['mean'], signed)} [{_num(r['ci_low'], signed)}, {_num(r['ci_high'], signed)}]"


def _methods(faith: dict[str, Any]) -> list[str]:
    return list(faith["results"]["methods"])


def _intervals(faith: dict[str, Any]) -> tuple[int, int]:
    i = faith["results"]["intervals"]
    return i["single"]["resamples"], i["comparisons"]["resamples"]


def _sample_note(faith: dict[str, Any]) -> str:
    sets = faith["sets"]
    sizes = "; ".join(f"{_set_titles(faith)[k]}: {sets[k]['n']}" for k in SET_KEYS)
    size = faith["config"]["sample_size"]
    how = (
        "every headline"
        if size == 0
        else f"a fixed sample of {size} headlines per set (seed {faith['config']['sample_seed']})"
    )
    note = f"Headlines: {sizes}, from {how}."
    if size and len(sets[PHRASEBANK_KEY].get("shares", {})) > 1:
        note += (
            " The PhraseBank test column weights the short and the long sentences by their "
            "share of the whole split (ADR-057)."
        )
    return note


def score_table(faith: dict[str, Any], metric: str) -> list[str]:
    """One row per model and method, one column per set: means with 95% CIs over headlines."""
    titles = _set_titles(faith)
    lines = [
        "| Model | Method | " + " | ".join(titles[k] for k in SET_KEYS) + " |",
        "| :--- | :--- |" + " :---: |" * len(SET_KEYS),
    ]
    scores = faith["results"]["scores"]
    for model in [*_models(faith), POOLED]:
        for method in _methods(faith):
            cells = [_cell(scores[model][k][method][metric]) for k in SET_KEYS]
            lines.append(
                f"| {_label(faith, model)} | {METHOD_TITLES.get(method, method)} | "
                + " | ".join(cells)
                + " |"
            )
    return lines


def _comparison(faith: dict[str, Any], **where: Any) -> dict[str, Any] | None:
    comparisons: list[dict[str, Any]] = faith["results"]["comparisons"]
    for c in comparisons:
        if all(c.get(k) == v for k, v in where.items()):
            return c
    return None


def method_difference_table(faith: dict[str, Any], metric: str) -> list[str]:
    """The paired differences between methods, per model and set; main comparisons in bold."""
    titles = _set_titles(faith)
    lines = [
        "| Model | Difference | " + " | ".join(titles[k] for k in SET_KEYS) + " |",
        "| :--- | :--- |" + " :---: |" * len(SET_KEYS),
    ]
    methods = _methods(faith)
    for model in [*_models(faith), POOLED]:
        for a, b in MAIN_METHOD_PAIRS:
            if a not in methods or b not in methods:
                continue
            cells = []
            for k in SET_KEYS:
                c = _comparison(faith, type="methods", model=model, set=k, metric=metric, a=a, b=b)
                text = _cell(c, signed=True)
                cells.append(f"**{text}**" if c and c["kind"] == "main" else text)
            label = f"{METHOD_TITLES[a]} − {METHOD_TITLES[b]}"
            lines.append(f"| {_label(faith, model)} | {label} | " + " | ".join(cells) + " |")
    return lines


def main_table(faith: dict[str, Any]) -> list[str]:
    """The six main comparisons of ADR-052, in order, with those that could not be run."""
    titles = _set_titles(faith)
    lines = [
        "| Main comparison (ADR-052) | Model | Difference [95% CI] | CI excludes zero |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for i, (a, b) in enumerate(MAIN_METHOD_PAIRS, start=1):
        c = _comparison(faith, id=f"main_{i}")
        what = f"{i}. {METHOD_TITLES[a]} − {METHOD_TITLES[b]}, {titles[SENTFIN_KEY]}"
        lines.append(_main_row(faith, what, POOLED, c))
    for i, method in enumerate(MAIN_SET_METHODS, start=4):
        c = _comparison(faith, id=f"main_{i}")
        what = f"{i}. {METHOD_TITLES[method]}: {titles[SHORT_KEY]} − {titles[SENTFIN_KEY]}"
        lines.append(_main_row(faith, what, MAIN_MODEL, c))
    return lines


def _main_row(faith: dict[str, Any], what: str, model: str, c: dict[str, Any] | None) -> str:
    if c is None or c.get("mean") is None:
        return f"| {what} | {_label(faith, model)} | not run | {DASH} |"
    excludes = {True: "yes", False: "no", None: DASH}[c["ci_excludes_zero"]]
    return f"| {what} | {_label(faith, c['model'])} | {_cell(c, signed=True)} | {excludes} |"


def exclusion_table(faith: dict[str, Any]) -> list[str]:
    """Headlines left out because every deletion order scores alike (equal bounds)."""
    titles = _set_titles(faith)
    excluded = faith["results"]["excluded"]
    lines = [
        "| Model | " + " | ".join(titles[k] for k in SET_KEYS) + " |",
        "| :--- |" + " :---: |" * len(SET_KEYS),
    ]
    for model in _models(faith):
        lines.append(
            f"| {display_name(model)} | "
            + " | ".join(str(excluded[model][k]) for k in SET_KEYS)
            + " |"
        )
    return lines


def check_lines(faith: dict[str, Any]) -> list[str]:
    """What the run checked about its own bounds."""
    beam = faith["results"]["beam_check"]
    size = faith["config"]["beam_size"]
    if beam["checked"] == 0:
        first = "No headline was short enough for the exact search, so the beam was not checked."
    elif beam["passed"]:
        first = (
            f"The beam search (width {size}) found the same bounds as the exact search, within "
            f"the tolerance of ADR-055, on all {beam['checked']} headlines of 10 words or fewer "
            "(the check passed)."
        )
    else:
        first = (
            f"The beam search (width {size}) missed the exact bounds by more than the tolerance "
            f"of ADR-055 on {beam['over_tolerance']} of the {beam['checked']} headlines of 10 "
            "words "
            "or fewer (the check failed)."
        )
    if beam["checked"]:
        first += (
            " Normalized with the exact bounds instead, no score of those headlines would change "
            f"by more than {_num(beam['max_score_difference'])} (ADR-055)."
        )
    widened = sum(v["count"] for m in faith["results"]["widened"].values() for v in m.values())
    second = (
        "No deletion order scored outside the beam's bounds."
        if widened == 0
        else f"On {widened} headline evaluations an order scored outside the beam's bounds, so "
        "the bounds were widened to it (ADR-055)."
    )
    return [first, second]


def not_run_lines(faith: dict[str, Any]) -> list[str]:
    not_run = faith.get("not_run") or {}
    if not not_run:
        return []
    return ["Not run:", "", *(f"- `{m}`: {r}" for m, r in sorted(not_run.items()))]


def _caption(faith: dict[str, Any], metric: str, number: str = "Table 3") -> str:
    single, _ = _intervals(faith)
    meaning = (
        "0 is the worst deletion order for that headline and model, 1 the best"
        if metric == "comprehensiveness"
        else "0 is the best order for keeping the prediction, 1 the worst; lower is better"
    )
    return (
        f"*{number}: {METRIC_TITLES[metric]} by deletion of words ({meaning}), the mean over "
        f"headlines with a 95% CI from {single:,} bootstrap resamples of headlines. Each "
        "explainer explains the probability of the label predicted for the whole headline. "
        f"{_sample_note(faith)}*"
    )


def report_section(faith: dict[str, Any]) -> str:
    """REPORT.md, Table 3: comprehensiveness, the method differences, the main comparisons."""
    if not has_results(faith):
        return PENDING
    _, comparisons = _intervals(faith)
    lines = [
        *score_table(faith, "comprehensiveness"),
        "",
        _caption(faith, "comprehensiveness"),
        "",
        *method_difference_table(faith, "comprehensiveness"),
        "",
        "*Paired differences between methods in normalized comprehensiveness, by headline, "
        f"with a 95% CI from {comparisons:,} resamples. Bold: a main comparison of ADR-052; "
        "every other result is exploratory.*",
        "",
        *main_table(faith),
        "",
        "*The six main comparisons fixed in ADR-052 before any run. Comparisons 4 to 6 resample "
        f"the two sets on their own ({comparisons:,} resamples).*",
        "",
        "Headlines left out because all their deletion orders score alike:",
        "",
        *exclusion_table(faith),
        "",
        *check_lines(faith),
    ]
    extra = not_run_lines(faith)
    return "\n".join([*lines, *([""] + extra if extra else [])])


def explainability_results(faith: dict[str, Any]) -> str:
    """docs/EXPLAINABILITY.md: Table 3, sufficiency, every method difference and the checks."""
    if not has_results(faith):
        return PENDING
    _, comparisons = _intervals(faith)
    lines = [
        f"### {METRIC_TITLES['comprehensiveness']} (Table 3)",
        "",
        *score_table(faith, "comprehensiveness"),
        "",
        _caption(faith, "comprehensiveness"),
        "",
        "### The main comparisons (ADR-052)",
        "",
        *main_table(faith),
        "",
        f"### {METRIC_TITLES['sufficiency']} (exploratory)",
        "",
        *score_table(faith, "sufficiency"),
        "",
        _caption(faith, "sufficiency", number="Sufficiency"),
        "",
        "### Differences between methods (exploratory unless bold)",
        "",
        *method_difference_table(faith, "comprehensiveness"),
        "",
        f"*Paired by headline, {comparisons:,} resamples. Bold: a main comparison of ADR-052.*",
        "",
        "### Checks",
        "",
        "Headlines left out because all their deletion orders score alike:",
        "",
        *exclusion_table(faith),
        "",
        *check_lines(faith),
    ]
    extra = not_run_lines(faith)
    return "\n".join([*lines, *([""] + extra if extra else [])])


def worked_example_section(faith: dict[str, Any]) -> str:
    """docs/EXPLAINABILITY.md: one headline's normalized comprehensiveness, step by step."""
    example = faith.get("worked_example")
    if not has_results(faith) or not example:
        return PENDING
    words = example["words"]
    weights = ", ".join(f"{w} {v:+.3f}" for w, v in zip(words, example["weights"], strict=True))
    bounds = example["bounds"]
    lines = [
        f"{display_name(example['model'])} predicts **{example['label']}** for the SEntFiN single "
        f'test headline (id {example["id"]}) "{example["text"]}", with probability '
        f"{example['full_value']:.3f}.",
        "",
        f"Occlusion gives each word a weight: {weights}. Comprehensiveness deletes the words "
        "from the highest weight down:",
        "",
        "| Step | Word deleted | Headline left | Probability | Drop |",
        "| :---: | :--- | :--- | :---: | :---: |",
    ]
    for k, step in enumerate(example["steps"], start=1):
        left = step["text"] or "(nothing)"
        lines.append(
            f"| {k} | {step['deleted']} | {left} | {step['probability']:.3f} | {step['drop']:.3f} |"
        )
    lines += [
        "",
        f"The AOPC is the mean drop: {_num(example['aopc'])}. {_bounds_sentence(example)} "
        f"So the normalized comprehensiveness is ({_num(example['aopc'])} − "
        f"{_num(bounds['lower'])}) / ({_num(bounds['upper'])} − {_num(bounds['lower'])}) = "
        f"{_num(example['normalized'])}.",
    ]
    return "\n".join(lines)


def _bounds_sentence(example: dict[str, Any]) -> str:
    bounds = example["bounds"]
    if example["widened"]:  # an order scored outside the beam set a bound (ADR-055)
        return (
            f"The lowest AOPC of any order scored for this headline is {_num(bounds['lower'])} "
            f"and the highest {_num(bounds['upper'])}."
        )
    return (
        f"The worst order the beam search found deletes {', '.join(example['worst_order'])} and "
        f"scores {_num(bounds['lower'])}; the best deletes {', '.join(example['best_order'])} and "
        f"scores {_num(bounds['upper'])}."
    )


def readme_section(faith: dict[str, Any]) -> list[str]:
    """README: the six main comparisons, with a pointer to the full table."""
    if not has_results(faith):
        return [PENDING]
    return [
        *main_table(faith),
        "",
        "Normalized comprehensiveness by deletion of words (Edin et al.); the full Result "
        "Table 3 is in "
        "[docs/report/REPORT.md](docs/report/REPORT.md#7-explainability-and-faithfulness).",
    ]


def tex_table(faith: dict[str, Any]) -> str:
    """docs/report/tables/table_faithfulness.tex: Table 3 across both columns."""
    if not has_results(faith):
        return f"% {PENDING.strip('*')}\n"
    titles = _set_titles(faith)
    scores = faith["results"]["scores"]
    rows = []
    for model in [*_models(faith), POOLED]:
        for method in _methods(faith):
            cells = [_cell(scores[model][k][method]["comprehensiveness"]) for k in SET_KEYS]
            rows.append(
                f"{tex_escape(_label(faith, model))} & {METHOD_TITLES.get(method, method)} & "
                + " & ".join(tex_escape(c) for c in cells)
                + " \\\\"
            )
    single, _ = _intervals(faith)
    return (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Normalized comprehensiveness by deletion of words (0 is the worst order for "
        f"the headline and model, 1 the best), mean over headlines with a 95\\% CI from "
        f"{single:,} bootstrap resamples. {tex_escape(_sample_note(faith))}}}\n"
        "\\label{tab:faithfulness}\n"
        "\\small\n"
        "\\begin{tabular}{llccc}\n"
        "\\toprule\n"
        "Model & Method & " + " & ".join(titles[k] for k in SET_KEYS) + " \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
    )


def tex_summary(faith: dict[str, Any]) -> str:
    """main.tex: the six main comparisons in a sentence each."""
    if not has_results(faith):
        return tex_escape(PENDING.strip("*"))
    sentences = [
        "Table~\\ref{tab:faithfulness} gives normalized comprehensiveness for every model and "
        "method. The six main comparisons fixed before the run (ADR-052) are as follows."
    ]
    for line in main_table(faith)[2:]:
        what, model, value, excludes = (c.strip() for c in line.strip("|").split("|"))
        model = model[0].lower() + model[1:] if model.startswith("Averaged") else model
        if value == "not run":
            sentences.append(f"{tex_escape(what)} ({tex_escape(model)}): not run.")
        else:
            verdict = "excludes zero" if excludes == "yes" else "includes zero"
            sentences.append(
                f"{tex_escape(what)} ({tex_escape(model)}): {tex_escape(value)}; the interval "
                f"{verdict}."
            )
    return " ".join(sentences)


def audit_rows(faith: dict[str, Any]) -> list[str]:
    """AUDIT.md: every faithfulness number the documents cite, with its source."""
    if not has_results(faith):
        return []
    src = f"{FAITH_FILE} | `scripts/faithfulness.py`"
    docs = "`README.md`, `docs/EXPLAINABILITY.md`, `docs/report/`"
    titles = _set_titles(faith)
    rows = []
    for line in main_table(faith)[2:]:
        what, model, value, _ = (c.strip() for c in line.strip("|").split("|"))
        if value != "not run":
            rows.append(f"| Main comparison {what} ({model}) | {docs} | {value} | {src} |")
    scores = faith["results"]["scores"]
    for model in [*_models(faith), POOLED]:
        for method in _methods(faith):
            for k in SET_KEYS:
                r = scores[model][k][method]["comprehensiveness"]
                if r["mean"] is not None:
                    rows.append(
                        f"| Normalized comprehensiveness ({_label(faith, model)}, "
                        f"{METHOD_TITLES.get(method, method)}, {titles[k]}) | {docs} | "
                        f"{_cell(r)} | "
                        f"{src} |"
                    )
    return rows
