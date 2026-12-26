"""Result table 3 and the other faithfulness sections, from faithfulness_results.json.

Every number printed here is a value of the results file that scripts/faithfulness.py
wrote. Until a file holds normalized AOPC results (the old VADER run of the deletion-gain
metric does not), every section says that the evaluation has not been run.
"""

from typing import Any

from news_sentiment.evaluation.faithfulness import (
    EXAMPLE_METHOD,
    EXAMPLE_MODEL,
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
    limit = faith["config"].get("limit_per_set", 0)
    if limit:
        note += (
            f" Only the first {limit} headlines of each set were run: a partial run, which "
            "tests the code and is not the evaluation of ADR-052."
        )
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
    if c is None or c.get("not_run"):
        return f"| {what} | {_label(faith, model)} | not run | {DASH} |"
    if c.get("mean") is None:
        return (
            f"| {what} | {_label(faith, c['model'])} | {DASH} (no headline had a score) | {DASH} |"
        )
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
    """What the run checked about its own bounds: the beam against the exact search, with
    its gaps, and how often an order already scored moved a bound."""
    results = faith["results"]
    beam = results["beam_check"]
    size = faith["config"]["beam_size"]
    exact_words = faith["config"]["exact_bounds_words"]
    checked_words = faith["config"]["exact_max_words"]
    tolerance = f"{beam['tolerance']:g}"
    lines: list[str] = []
    if beam["checked"] == 0:
        lines.append(
            "No headline was short enough for the exact search, so the beam was not checked."
        )
    else:
        first = (
            f"The beam search (width {size}) also ran on the headlines of {checked_words} words "
            "or fewer, "
            "to be checked against their exact bounds (ADR-055)."
        )
        if beam["passed"]:
            first += (
                f" It came within {tolerance} of them on all {beam['checked']} model-headline "
                f"pairs of {checked_words} words or fewer (the check passed)."
            )
        else:
            first += (
                f" It missed them by more than {tolerance} on {beam['over_tolerance']} of the "
                f"{beam['checked']} model-headline pairs of {checked_words} words or fewer: the "
                "check failed. "
                "Those headlines are scored with their exact bounds; beam bounds are used above "
                f"{exact_words} words only, where nothing checks them."
            )
        lines += [first, "", *_gap_table(faith), "", _gap_caption(faith)]
        shift = (
            "Normalized with the beam's bounds, moved out to the orders scored, instead of the "
            "exact ones, a score of those headlines would change by up to "
            f"{_num(beam['max_score_difference'])} (ADR-063)."
        )
        left_out = sum(c["left_out_by_beam"] for m in beam["by_model"].values() for c in m.values())
        if left_out:
            shift += (
                f" On {left_out} of them the beam's bounds were equal, so the beam alone would "
                "have left the headline out."
            )
        lines += ["", shift]
    lines += ["", _widened_sentence(faith)]
    return lines


def _gap_table(faith: dict[str, Any]) -> list[str]:
    titles = _set_titles(faith)
    by_model = faith["results"]["beam_check"]["by_model"]
    lines = [
        f"| Model | {titles[PHRASEBANK_KEY]} | {titles[SENTFIN_KEY]} |",
        "| :--- | :---: | :---: |",
    ]
    for model in _models(faith):
        cells = [
            f"{c['over_tolerance']} of {c['checked']}, largest {_num(c['max_gap'])}"
            for c in (by_model[model][PHRASEBANK_KEY], by_model[model][SENTFIN_KEY])
        ]
        lines.append(f"| {display_name(model)} | " + " | ".join(cells) + " |")
    return lines


def _gap_caption(faith: dict[str, Any]) -> str:
    tolerance = f"{faith['results']['beam_check']['tolerance']:g}"
    words = faith["config"]["exact_max_words"]
    return (
        f"*Headlines of {words} words or fewer on which the beam missed an exact bound by more "
        f"than {tolerance}, of those checked for the model, and the largest gap, in units of "
        "the explained probability.*"
    )


def _widened_sentence(faith: dict[str, Any]) -> str:
    cells = [v for m in faith["results"]["widened"].values() for v in m.values()]
    with_beam = sum(v["beam_headlines"] for v in cells)
    moved = sum(v["count"] for v in cells)
    exact_moved = sum(v["exact_widened"] for v in cells)
    if with_beam == 0:
        text = (
            "No headline had beam bounds: every one had "
            f"{faith['config']['exact_bounds_words']} words or fewer."
        )
    elif moved == 0:
        text = (
            f"On none of the {with_beam} model-headline pairs with beam bounds did an order "
            "already scored lie beyond the beam's bounds."
        )
    else:
        text = (
            f"On {moved} of the {with_beam} model-headline pairs with beam bounds, an order "
            "already scored (a method's or a random one) lay beyond the beam's bounds, so the "
            "bound was moved to it (ADR-063)."
        )
    if exact_moved:
        plural = "s" if exact_moved > 1 else ""
        text += (
            f" An order also scored beyond the exact bounds on {exact_moved} model-headline "
            f"pair{plural}, which no order can do: those records need checking."
        )
    return text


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
        f"{_sample_note(faith)} {_bounds_note(faith)}{_approximation_note(faith)}*"
    )


def _approximation_note(faith: dict[str, Any]) -> str:
    """The methods of the run whose weights are an approximation, each with the reason."""
    approximations = faith.get("approximations") or {}
    return "".join(
        f" {METHOD_TITLES.get(m, m)} is an approximation: {why}."
        for m, why in approximations.items()
    )


def _bounds_note(faith: dict[str, Any]) -> str:
    config = faith["config"]
    return (
        f"Bounds: exact on headlines of {config['exact_bounds_words']} words or fewer; above "
        f"that, those of a beam search of width {config['beam_size']}, moved out to every "
        "order scored for the headline, and unverified (ADR-063)."
    )


def exact_share_table(faith: dict[str, Any]) -> list[str]:
    """How many headlines of each set have exact bounds, shown next to Table 3 (ADR-063)."""
    titles = _set_titles(faith)
    share = faith["results"]["exact_bounds"]
    lines = [
        "| Set | Headlines with exact bounds | Share of the set |",
        "| :--- | :---: | :---: |",
    ]
    for k in SET_KEYS:
        v = share[k]
        pct = DASH if v["share"] is None else f"{v['share']:.1%}"
        lines.append(f"| {titles[k]} | {v['exact']} of {v['headlines']} | {pct} |")
    return lines


def _exact_share_caption(faith: dict[str, Any]) -> str:
    return (
        f"*The headlines whose bounds are exact ({faith['config']['exact_bounds_words']} words "
        "or fewer); the share weights the PhraseBank strata as Table 3 does (ADR-063).*"
    )


def exact_only_table(faith: dict[str, Any]) -> list[str]:
    """Comparisons 4 to 6 again, on the headlines with exact bounds only (exploratory)."""
    titles = _set_titles(faith)
    lines = [
        "| Exploratory: main comparison on exact bounds only | Model | Difference [95% CI] "
        "| CI excludes zero |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for i, method in enumerate(MAIN_SET_METHODS, start=4):
        c = _comparison(faith, type="sets_exact_bounds", method=method)
        what = f"{i}. {METHOD_TITLES[method]}: {titles[SHORT_KEY]} − {titles[SENTFIN_KEY]}"
        lines.append(_main_row(faith, what, MAIN_MODEL, c))
    return lines


def _exact_only_caption(faith: dict[str, Any]) -> str:
    _, comparisons = _intervals(faith)
    return (
        "*Comparisons 4 to 6 of ADR-052 again, on the headlines of both sets whose bounds are "
        f"exact ({faith['config']['exact_bounds_words']} words or fewer). Exploratory "
        f"(ADR-063); each set is resampled on its own ({comparisons:,} resamples).*"
    )


def _ig_parts(v: dict[str, Any] | None) -> tuple[str, str, str]:
    """A model and set's median relative error, share above the limit and undefined count."""
    if v is None:
        return DASH, DASH, ""
    median = DASH if v["median"] is None else f"{v['median']:.3%}"
    share = DASH if v["share_above"] is None else f"{v['share_above']:.1%}"
    undefined = f" ({v['undefined']} undefined)" if v["undefined"] else ""
    return median, share, undefined


def ig_sum_lines(faith: dict[str, Any]) -> list[str]:
    """The error of IG's sum per model and set, exploratory, after the main comparisons that
    involve IG (ADR-066); nothing when IG did not run."""
    check = faith["results"].get("ig_sum")
    if not check:
        return []
    titles = _set_titles(faith)
    lines = [
        "| Model | " + " | ".join(titles[k] for k in SET_KEYS) + " |",
        "| :--- |" + " :---: |" * len(SET_KEYS),
    ]
    for model in _models(faith):
        by_set = check["models"].get(model)
        if by_set is not None:
            cells = []
            for k in SET_KEYS:
                median, share, undefined = _ig_parts(by_set[k])
                cells.append(f"{median} · {share}{undefined}")
            lines.append(f"| {display_name(model)} | " + " | ".join(cells) + " |")
    caption = (
        "*The error of Integrated Gradients' sum (exploratory, ADR-066): for each model and set, "
        "the median over headlines of |S − (F(headline) − F(start))| / |F(headline) − F(start)|, "
        f"then the share of headlines above {check['limit']:.0%}. S is the sum of IG's weights; "
        "the path starts at the baseline's word embeddings at the headline's own positions. Both "
        "are weighted by stratum like Table 3. A large error points to too few steps rather than "
        "to a weak method; main comparisons 1 and 2 involve IG. A headline whose two ends score "
        "alike has no relative error and is counted as undefined.*"
    )
    return [*lines, "", caption]


def main_comparisons(faith: dict[str, Any]) -> tuple[list[str], str]:
    """The six main comparisons, then 4 to 6 again on exact bounds only: a table and its note."""
    _, comparisons = _intervals(faith)
    exact = []
    for line in exact_only_table(faith)[2:]:
        what, rest = line.split(" |", 1)
        exact.append(f"{what}, exact bounds only |{rest}")
    note = (
        "The six main comparisons in normalized comprehensiveness, fixed before any run "
        "(ADR-052), then, exploratory, comparisons 4 to 6 on the headlines with exact bounds "
        f"only ({faith['config']['exact_bounds_words']} words or fewer, ADR-063). Each interval "
        f"comes from {comparisons:,} resamples: comparisons 1 to 3 are paired by headline, and 4 "
        "to 6 resample each set on its own."
    )
    return [*main_table(faith), *exact], note


def method_differences(faith: dict[str, Any]) -> tuple[list[str], str]:
    """The differences between methods for each model and set: a table and its note."""
    _, comparisons = _intervals(faith)
    note = (
        "Differences between methods in normalized comprehensiveness, paired by headline "
        f"({comparisons:,} resamples). The averages over the models on "
        f"{_set_titles(faith)[SENTFIN_KEY]} are main comparisons 1 to 3 of ADR-052; every other "
        "difference is exploratory."
    )
    return method_difference_table(faith, "comprehensiveness"), note


def ig_sum_error(faith: dict[str, Any]) -> tuple[list[str], str]:
    """The error of Integrated Gradients' sum: a table and its note, empty when IG did not run."""
    lines = ig_sum_lines(faith)
    if not lines:
        return [], ""
    limit = faith["results"]["ig_sum"]["limit"]
    note = (
        "The error of Integrated Gradients' sum (exploratory, ADR-066): the median over headlines "
        "of the gap between the sum of the weights and the change of the explained probability "
        f"along the path, relative to that change, then the share of headlines above {limit:.0%}. "
        "A large error points to too few steps rather than to a weak method."
    )
    return [line for line in lines if line.startswith("|")], note


def report_table_three(faith: dict[str, Any]) -> str:
    """REPORT.md, Table 3: normalized comprehensiveness and the share of exact bounds."""
    if not has_results(faith):
        return PENDING
    return "\n".join(
        [
            *score_table(faith, "comprehensiveness"),
            "",
            _caption(faith, "comprehensiveness"),
            "",
            *exact_share_table(faith),
            "",
            _exact_share_caption(faith),
        ]
    )


def _values(faith: dict[str, Any], shown: list[tuple[int, str]], joined: str) -> str:
    """The value of each main comparison, by its number, joined to what it is of."""
    parts = []
    for number, what in shown:
        c = _comparison(faith, id=f"main_{number}")
        ran = c is not None and not c.get("not_run") and c.get("mean") is not None
        value = _cell(c, signed=True) if ran else "not available"
        parts.append(f"{value} {joined} {what}")
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def main_sentences(faith: dict[str, Any]) -> list[str]:
    """The six main comparisons of ADR-052, a sentence for each kind."""
    if not has_results(faith):
        return [PENDING.strip("*")]
    titles = _set_titles(faith)
    names = {k: v if v.isupper() else v[0].lower() + v[1:] for k, v in METHOD_TITLES.items()}
    names["integrated_gradients"] = METHOD_TITLES["integrated_gradients"]
    pairs = [(i, f"{names[a]} − {names[b]}") for i, (a, b) in enumerate(MAIN_METHOD_PAIRS, 1)]
    sets = [(i, names[method]) for i, method in enumerate(MAIN_SET_METHODS, 4)]
    pooled = _label(faith, POOLED)
    limit = faith["sets"][SHORT_KEY]["max_space_words"]
    return [
        f"{pooled} on {titles[SENTFIN_KEY]}, normalized comprehensiveness differs by "
        f"{_values(faith, pairs, 'for')} (ADR-052).",
        f"For {display_name(MAIN_MODEL)}, normalized comprehensiveness on PhraseBank sentences "
        f"of {limit} words or fewer minus that on {titles[SENTFIN_KEY]} is "
        f"{_values(faith, sets, 'with')}.",
    ]


def _then_blank(lines: list[str]) -> list[str]:
    return [*lines, ""] if lines else []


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
        *exact_share_table(faith),
        "",
        _exact_share_caption(faith),
        "",
        "### The main comparisons (ADR-052)",
        "",
        *main_table(faith),
        "",
        *exact_only_table(faith),
        "",
        _exact_only_caption(faith),
        "",
        *_then_blank(ig_sum_lines(faith)),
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


def _no_example(faith: dict[str, Any]) -> str:
    """Why a run with results has no worked example."""
    model = display_name(EXAMPLE_MODEL)
    reason = (faith.get("not_run") or {}).get(EXAMPLE_MODEL)
    if reason:
        why = f"it follows {model}, which was not run: {reason}"
    elif EXAMPLE_MODEL not in faith["models"]:
        why = f"it follows {model}, which this run did not include"
    elif EXAMPLE_METHOD not in faith["config"]["methods"]:
        method = METHOD_TITLES[EXAMPLE_METHOD].lower()
        why = f"it follows {model}'s ranking by {method}, which this run did not include"
    else:
        why = f"every {_set_titles(faith)[SENTFIN_KEY]} headline of {model} has equal bounds"
    return f"*No worked example: {why}.*"


def worked_example_section(faith: dict[str, Any]) -> str:
    """docs/EXPLAINABILITY.md: one headline's normalized comprehensiveness, step by step."""
    if not has_results(faith):
        return PENDING
    example = faith.get("worked_example")
    if not example:
        return _no_example(faith)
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
    if example.get("source") == "exact":
        return (
            "The exact search over every order finds the worst, which deletes "
            f"{', then '.join(example['worst_order'])} and scores {_num(bounds['lower'])}, and "
            f"the best, which deletes {', then '.join(example['best_order'])} and scores "
            f"{_num(bounds['upper'])}."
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
        "[docs/report/REPORT.md](docs/report/REPORT.md#6-results).",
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
        f"\\caption{{Normalized comprehensiveness by deletion of words (0 is the worst order, 1 "
        f"the best), mean over headlines with a 95\\% CI from {single:,} bootstrap resamples. "
        f"{tex_escape(_sample_note(faith))} "
        f"{tex_escape(_bounds_note(faith))} {tex_escape(_share_note(faith))}"
        f"{tex_escape(_approximation_note(faith))}}}\n"
        "\\label{tab:faithfulness}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{llccc}\n"
        "\\toprule\n"
        "Model & Method & " + " & ".join(titles[k] for k in SET_KEYS) + " \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
    )


def _share_note(faith: dict[str, Any]) -> str:
    titles = _set_titles(faith)
    share = faith["results"]["exact_bounds"]
    parts = [
        f"{titles[k]}, {share[k]['exact']} of {share[k]['headlines']}"
        + ("" if share[k]["share"] is None else f" ({share[k]['share']:.1%})")
        for k in SET_KEYS
    ]
    return f"Headlines with exact bounds: {'; '.join(parts)}."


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
    report = "`docs/EXPLAINABILITY.md`, `docs/report/`"
    for line in exact_only_table(faith)[2:]:
        what, model, value, _ = (c.strip() for c in line.strip("|").split("|"))
        if value != "not run":
            rows.append(
                f"| Exploratory, exact bounds only, {what} ({model}) | {report} | {value} | {src} |"
            )
    share = faith["results"]["exact_bounds"]
    for k in SET_KEYS:
        v = share[k]
        if v["share"] is not None:
            rows.append(
                f"| Headlines with exact bounds ({titles[k]}) | {report} | "
                f"{v['exact']} of {v['headlines']} ({v['share']:.1%}) | {src} |"
            )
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
