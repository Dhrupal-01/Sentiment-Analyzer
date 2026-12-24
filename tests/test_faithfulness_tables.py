"""Result table 3 and the faithfulness sections, generated from faithfulness_results.json."""

from pathlib import Path
from typing import Any

import pytest

from news_sentiment.evaluation import faithfulness_tables as tables
from tests.faithfulness_fakes import fake_run


@pytest.fixture
def faith(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return fake_run(tmp_path, monkeypatch)


def _cell(r: dict[str, Any], sign: str = "") -> str:
    def f(x: float) -> str:
        return format(0.0 if abs(x) < 0.0005 else x, f"{sign}.3f")

    return f"{f(r['mean'])} [{f(r['ci_low'])}, {f(r['ci_high'])}]"


@pytest.mark.parametrize(
    "old",
    [{}, {"models": {"vader": {"occlusion": {"deletion_aopc_gain": 0.1, "pct_faithful": 50.0}}}}],
)
def test_without_normalized_aopc_results_every_section_says_it_is_pending(
    old: dict[str, Any],
) -> None:
    """In PR A reports/ still hold the old VADER run: none of its numbers is shown."""
    for text in (
        tables.report_section(old),
        tables.explainability_results(old),
        tables.worked_example_section(old),
        tables.tex_summary(old),
        tables.tex_table(old),
        "\n".join(tables.readme_section(old)),
    ):
        assert "has not been run" in text
        assert "0.1" not in text and "50.0" not in text
    assert tables.audit_rows(old) == []


def test_table_three_has_a_row_per_model_and_method_and_a_column_per_set(
    faith: dict[str, Any],
) -> None:
    lines = tables.score_table(faith, "comprehensiveness")
    scores = faith["results"]["scores"]

    assert lines[0] == (
        "| Model | Method | PhraseBank test | PhraseBank, 3 words or fewer | SEntFiN single test |"
    )
    rows = [line for line in lines[2:] if line.startswith("|")]
    labels = [tuple(c.strip() for c in row.strip("|").split("|")[:2]) for row in rows]
    # MODEL_ORDER puts roberta before fine_tuned; the pooled rows come last
    assert labels == [
        (model, method)
        for model in ("Twitter-RoBERTa", "Fine-tuned DistilRoBERTa", "Averaged over the two models")
        for method in ("Occlusion", "SHAP", "Random orders")
    ]
    sets = ("financial_phrasebank_test", "financial_phrasebank_short", "sentfin_single_test")
    keys = [
        (model, method)
        for model in ("roberta", "fine_tuned", "pooled")
        for method in ("occlusion", "shap", "random")
    ]
    for row, (model, method) in zip(rows, keys, strict=True):
        cells = [c.strip() for c in row.strip("|").split("|")][2:]
        assert cells == [_cell(scores[model][s][method]["comprehensiveness"]) for s in sets]
    # The fake models differ, so a row that showed another model's scores would differ too
    random_rows = [rows[i] for i, (_, method) in enumerate(keys) if method == "random"]
    assert len({row.split("|", 3)[3] for row in random_rows}) == 3


def test_a_partial_run_says_so_in_every_caption(faith: dict[str, Any]) -> None:
    """A run of only the first headlines of each set (--limit-per-set) is a test of the
    code, and its captions must not describe it as the sample or the full sets."""
    faith["config"]["limit_per_set"] = 2

    note = tables._sample_note(faith)

    assert "partial run" in note and "first 2 headlines" in note
    assert "partial run" in tables.tex_table(faith)
    assert "partial run" in tables.report_section(faith)


def test_an_undefined_score_is_a_dash(faith: dict[str, Any]) -> None:
    faith["results"]["scores"]["roberta"]["sentfin_single_test"]["shap"]["comprehensiveness"][
        "mean"
    ] = None

    rows = tables.score_table(faith, "comprehensiveness")

    shap = next(r for r in rows if r.startswith("| Twitter-RoBERTa | SHAP |"))
    assert shap.rstrip(" |").endswith("—")


def test_the_main_comparisons_are_listed_in_order_with_those_not_run(faith: dict[str, Any]) -> None:
    """IG did not run on the fake models, so comparisons 1, 2 and 5 say so."""
    rows = [line for line in tables.main_table(faith)[2:] if line.startswith("|")]
    comparisons = {c["id"]: c for c in faith["results"]["comparisons"] if c["kind"] == "main"}

    assert [r.split("|")[1].strip().split(".")[0] for r in rows] == ["1", "2", "3", "4", "5", "6"]
    for i in (1, 2, 5):
        assert "not run" in rows[i - 1]
    assert _cell(comparisons["main_3"], "+") in rows[2]
    assert "Averaged over the two models" in rows[2]
    assert _cell(comparisons["main_4"], "+") in rows[3]
    assert "Fine-tuned DistilRoBERTa" in rows[3]


def test_a_main_comparison_that_ran_without_a_score_is_not_called_not_run(
    faith: dict[str, Any],
) -> None:
    """Comparison 4 ran, but suppose no headline had a score: that is not "not run"."""
    main_4 = next(c for c in faith["results"]["comparisons"] if c["id"] == "main_4")
    main_4.update(mean=None, ci_low=None, ci_high=None, ci_excludes_zero=None)

    row = tables.main_table(faith)[2 + 3]

    assert row.startswith("| 4.")
    assert "not run" not in row and "no headline had a score" in row


def test_main_tex_gives_no_interval_to_a_comparison_without_a_score(
    faith: dict[str, Any],
) -> None:
    """With no score there is no interval, so main.tex must not say it includes zero."""
    main_4 = next(c for c in faith["results"]["comparisons"] if c["id"] == "main_4")
    main_4.update(mean=None, ci_low=None, ci_high=None, ci_excludes_zero=None)

    text = tables.tex_summary(faith)

    assert "(no headline had a score)." in text
    assert "(no headline had a score); the interval" not in text


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("not_run", "its SHA-256 does not match run_summary.json"),
        ("not_requested", "which this run did not include"),
        ("no_occlusion", "occlusion, which this run did not include"),
        ("equal_bounds", "has equal bounds"),
    ],
)
def test_results_without_a_worked_example_say_why_not_that_nothing_ran(
    faith: dict[str, Any], change: str, reason: str
) -> None:
    """The run has results, but no worked example: the section says why, not "pending"."""
    del faith["worked_example"]
    if change == "not_run":
        del faith["models"]["fine_tuned"]
        faith["not_run"] = {"fine_tuned": "its SHA-256 does not match run_summary.json"}
    elif change == "not_requested":
        del faith["models"]["fine_tuned"]
    elif change == "no_occlusion":
        faith["config"]["methods"] = ["shap"]

    text = tables.worked_example_section(faith)

    assert "has not been run" not in text
    assert "Fine-tuned DistilRoBERTa" in text and reason in text


def test_the_results_and_every_caption_of_table_3_label_the_approximations(
    faith: dict[str, Any],
) -> None:
    """SHAP samples permutations, so its weights are an approximation, and the results file
    and each caption of Table 3 say so (AGENT.md rule 3). Occlusion is exact."""
    from news_sentiment.evaluation.faithfulness import APPROXIMATIONS
    from news_sentiment.evaluation.tables import tex_escape

    assert faith["approximations"] == {"shap": APPROXIMATIONS["shap"]}
    note = f"SHAP is an approximation: {APPROXIMATIONS['shap']}."
    assert note in tables.report_section(faith)
    assert tables.explainability_results(faith).count(note) == 2  # with sufficiency
    assert tex_escape(note) in tables.tex_table(faith)
    assert "Occlusion is an approximation" not in tables.report_section(faith)


IG_CELLS = {  # SteppedIG: 2% per word, and the one-word headline is undefined
    "financial_phrasebank_test": "6.000% · 100.0% (1 undefined)",
    "financial_phrasebank_short": "6.000% · 100.0% (1 undefined)",
    "sentfin_single_test": "4.000% · 33.3%",
}


def test_the_error_of_igs_sum_is_shown_per_model_and_set_after_the_main_comparisons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exploratory, next to main comparisons 1 and 2, which involve IG (ADR-066): per model
    and set, the median relative error and the share of headlines above the limit."""
    faith = fake_run(tmp_path, monkeypatch, ig=True)
    check = faith["results"]["ig_sum"]["models"]
    assert check["roberta"]["sentfin_single_test"]["median"] == pytest.approx(0.04)
    assert check["roberta"]["sentfin_single_test"]["share_above"] == pytest.approx(1 / 3)
    report = tables.report_section(faith)
    explain = tables.explainability_results(faith)
    tex = tables.tex_summary(faith)

    cells = " | ".join(IG_CELLS[k] for k in IG_CELLS)
    for name in ("Twitter-RoBERTa", "Fine-tuned DistilRoBERTa"):
        row = f"| {name} | {cells} |"
        assert row in report and row in explain
        assert report.index("| 6.") < report.index(row)
        assert f"{name}'s sum error: PhraseBank test median 6.000\\% and 100.0\\% above" in tex
    for text in (report, explain):
        assert "exploratory, ADR-066" in text and "above 5%" in text


def test_without_integrated_gradients_no_sum_error_is_shown(faith: dict[str, Any]) -> None:
    assert faith["results"]["ig_sum"] is None
    for text in (
        tables.report_section(faith),
        tables.explainability_results(faith),
        tables.tex_summary(faith),
    ):
        assert "sum error" not in text


def test_the_check_names_the_word_limit_of_the_run(faith: dict[str, Any]) -> None:
    """The limit of the beam check is a setting of the run, read from its config."""
    faith["config"]["exact_max_words"] = 9

    text = "\n".join(tables.check_lines(faith))

    assert "9 words or fewer" in text and "10 words" not in text


def test_every_number_in_the_sections_is_a_value_in_the_results(faith: dict[str, Any]) -> None:
    """No section may print a number that the results file does not hold."""
    import scripts.check_claims as check_claims

    values = (
        check_claims._numbers_in(faith["results"])
        + check_claims._numbers_in(faith["worked_example"])
        + check_claims._numbers_in(faith["sets"])
    )
    texts = [
        tables.report_section(faith),
        tables.explainability_results(faith),
        tables.worked_example_section(faith),
        tables.tex_summary(faith),
        tables.tex_table(faith),
        "\n".join(tables.readme_section(faith)),
        "\n".join(tables.audit_rows(faith)),
    ]
    for text in texts:
        for line in text.splitlines():
            for token in check_claims._numbers_on_line(line, check_claims._is_table_row(line)):
                assert check_claims._matches_a_value(token, values), (token, line)


def test_the_exclusions_and_the_beam_check_are_reported(faith: dict[str, Any]) -> None:
    """Headline 4 ("up") has one word, so its bounds are equal for both models; it is short
    enough to be in the short PhraseBank set as well."""
    text = tables.report_section(faith)
    check = faith["results"]["beam_check"]

    assert "| Twitter-RoBERTa | 1 | 1 | 0 |" in text
    assert f"on all {check['checked']} model-headline pairs of 10 words or fewer" in text
    assert "(the check passed)" in text
    assert f"would change by up to {check['max_score_difference']:.3f}" in text


def test_the_models_not_run_are_named_with_their_reason(faith: dict[str, Any]) -> None:
    text = tables.report_section(faith)

    assert "`vader`: not requested in this run" in text


def test_sufficiency_is_in_the_explainability_section(faith: dict[str, Any]) -> None:
    text = tables.explainability_results(faith)
    suff = faith["results"]["scores"]["fine_tuned"]["sentfin_single_test"]["shap"]["sufficiency"]

    assert "Normalized sufficiency" in text
    assert _cell(suff) in text


def test_the_worked_example_walks_through_each_deletion(faith: dict[str, Any]) -> None:
    example = faith["worked_example"]
    text = tables.worked_example_section(faith)

    assert f'"{example["text"]}"' in text
    for step in example["steps"]:
        assert f"| {step['deleted']} |" in text
        assert f"{step['probability']:.3f}" in text
    assert f"{example['aopc']:.3f}" in text
    assert f"{example['normalized']:.3f}" in text


def test_the_latex_table_escapes_names_and_has_its_label(faith: dict[str, Any]) -> None:
    tex = tables.tex_table(faith)

    assert "\\label{tab:faithfulness}" in tex
    scores = faith["results"]["scores"]
    sets = ("financial_phrasebank_test", "financial_phrasebank_short", "sentfin_single_test")
    for model, label in (
        ("roberta", "Twitter-RoBERTa"),
        ("fine_tuned", "Fine-tuned DistilRoBERTa"),
        ("pooled", "Averaged over the two models"),
    ):
        for method, title in (
            ("occlusion", "Occlusion"),
            ("shap", "SHAP"),
            ("random", "Random orders"),
        ):
            cells = [_cell(scores[model][s][method]["comprehensiveness"]) for s in sets]
            assert f"{label} & {title} & " + " & ".join(cells) + " \\\\" in tex


def test_a_value_that_rounds_to_zero_is_never_negative_zero() -> None:
    r = {"mean": -1e-17, "ci_low": -1e-17, "ci_high": 0.0004}

    assert tables._cell(r, signed=True) == "+0.000 [+0.000, +0.000]"
    assert tables._cell({"mean": -0.0012, "ci_low": -0.003, "ci_high": 0.002}, signed=True) == (
        "-0.001 [-0.003, +0.002]"
    )


def test_a_widened_example_does_not_credit_the_beam_with_its_bounds(faith: dict[str, Any]) -> None:
    """If an order scored outside the beam set a bound, no beam order is said to reach it."""
    faith["worked_example"]["widened"] = True

    text = tables.worked_example_section(faith)

    assert "lowest AOPC of any order scored" in text
    assert "beam search found" not in text


def test_no_figure_plots_the_old_deletion_curves() -> None:
    """The perturbation figure drew the old VADER run's top-5 deletion curve (ADR-062)."""
    from scripts.report_figures import generate_tikz_figures

    figures = generate_tikz_figures({}, {}, {})

    assert "fig_perturbation.tex" not in figures
    tex = Path("docs/report/main.tex").read_text(encoding="utf-8")
    assert "fig_perturbation" not in tex and "fig:perturbation" not in tex
    assert not Path("docs/report/figures/fig_perturbation.tex").exists()


PB, SF = "financial_phrasebank_test", "sentfin_single_test"


def test_the_share_of_exact_bounds_is_shown_next_to_table_three(faith: dict[str, Any]) -> None:
    """Every made-up headline has 4 words or fewer, so every bound is exact."""
    share = faith["results"]["exact_bounds"]
    lines = tables.exact_share_table(faith)
    text = tables.report_section(faith)

    assert lines[0] == "| Set | Headlines with exact bounds | Share of the set |"
    pb = share[PB]
    assert f"| PhraseBank test | {pb['exact']} of {pb['headlines']} | 100.0% |" in lines
    assert "\n".join(lines) in text
    assert "\n".join(lines) in tables.explainability_results(faith)
    caption = tables._caption(faith, "comprehensiveness")
    differences = tables.method_difference_table(faith, "comprehensiveness")[0]
    assert text.index(caption) < text.index(lines[0]) < text.index(differences)


def test_the_bounds_are_named_in_every_caption_of_table_three(faith: dict[str, Any]) -> None:
    for text in (tables._caption(faith, "comprehensiveness"), tables.tex_table(faith)):
        assert "exact on headlines of 12 words or fewer" in text
        assert "unverified" in text and "ADR-063" in text


def test_comparisons_4_to_6_on_exact_bounds_only_are_shown_as_exploratory(
    faith: dict[str, Any],
) -> None:
    """IG did not run on the fake models, so comparison 5 says so."""
    lines = tables.exact_only_table(faith)
    only = {
        c["method"]: c
        for c in faith["results"]["comparisons"]
        if c.get("type") == "sets_exact_bounds"
    }
    rows = [line for line in lines[2:] if line.startswith("|")]

    assert lines[0].startswith("| Exploratory: main comparison on exact bounds only |")
    assert [r.split("|")[1].strip().split(".")[0] for r in rows] == ["4", "5", "6"]
    assert _cell(only["occlusion"], "+") in rows[0]
    assert "not run" in rows[1]
    assert _cell(only["shap"], "+") in rows[2]
    for text in (tables.report_section(faith), tables.explainability_results(faith)):
        assert "\n".join(lines) in text
    assert "exact bounds only" in tables.tex_summary(faith)
    assert _cell(only["shap"], "+") in tables.tex_summary(faith)


def test_a_failed_beam_check_is_reported_as_failed_with_its_gaps(faith: dict[str, Any]) -> None:
    check = faith["results"]["beam_check"]
    cell = check["by_model"]["roberta"][SF]
    cell.update({"over_tolerance": 2, "max_gap": 0.0854})
    check.update({"over_tolerance": 2, "passed": False, "max_gap": 0.0854})

    text = "\n".join(tables.check_lines(faith))

    assert f"on 2 of the {check['checked']} model-headline pairs of 10 words or fewer" in text
    assert "the check failed" in text and "passed" not in text
    row = next(line for line in text.splitlines() if line.startswith("| Twitter-RoBERTa |"))
    assert f"2 of {cell['checked']}, largest 0.085" in row


def test_how_often_an_order_scored_moved_a_beam_bound_is_reported(faith: dict[str, Any]) -> None:
    widened = faith["results"]["widened"]
    assert "No headline had beam bounds" in "\n".join(tables.check_lines(faith))

    widened["roberta"][SF].update({"count": 3, "beam_headlines": 7})
    text = "\n".join(tables.check_lines(faith))

    assert "On 3 of the 7 model-headline pairs with beam bounds" in text


def test_an_exact_bound_that_moved_is_reported(faith: dict[str, Any]) -> None:
    faith["results"]["widened"]["fine_tuned"][PB]["exact_widened"] = 1

    text = "\n".join(tables.check_lines(faith))

    assert "beyond the exact bounds on 1 model-headline pair," in text


def test_the_worked_example_names_the_exact_search_for_exact_bounds(faith: dict[str, Any]) -> None:
    assert faith["worked_example"]["source"] == "exact"

    text = tables.worked_example_section(faith)

    assert "exact search" in text
    assert "beam search found" not in text


def test_the_audit_lists_the_exact_only_comparisons_and_the_shares(faith: dict[str, Any]) -> None:
    rows = "\n".join(tables.audit_rows(faith))
    shap = next(
        c
        for c in faith["results"]["comparisons"]
        if c.get("type") == "sets_exact_bounds" and c["method"] == "shap"
    )

    assert "Exploratory, exact bounds only, 6. SHAP" in rows and _cell(shap, "+") in rows
    assert "| Headlines with exact bounds (SEntFiN single test) |" in rows


def test_the_latex_table_is_set_small_enough_for_the_page(faith: dict[str, Any]) -> None:
    """Compiled with four models, \\small overflowed the page width; \\footnotesize with
    narrower columns fits, as a tectonic build of main.tex showed."""
    tex = tables.tex_table(faith)

    assert "\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n" in tex
    assert "\\small" not in tex
