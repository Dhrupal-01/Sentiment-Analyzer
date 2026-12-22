#!/usr/bin/env python3
"""scripts/check_claims.py - Verify research claims, provenance, and generated marker sections.

Ensures:
1. Every file under reports/ has provenance.run_mode == "real".
2. Every model the documents give numbers for has results in reports/, and the numbers in its
   table rows are values from those results.
3. All <!-- BEGIN:generated:NAME --> sections (% BEGIN:generated:NAME in LaTeX) match the
   authoritative generator output.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

from news_sentiment.evaluation.comparisons import (
    CONTAMINATED_HEADING,
    render_comparisons_markdown,
)
from news_sentiment.evaluation.tables import (
    DECISION_SET_TITLES,
    SEEDED_SENTFIN_MODEL,
    decision_table,
    domain_gap_table,
    domain_gap_tex_sentences,
    has_sentfin,
    sentfin_comparison_lines,
)
from news_sentiment.models.catalog import DISPLAY_NAMES, ordered, training_label

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
README_FILE = ROOT_DIR / "README.md"
DOCS_DIR = ROOT_DIR / "docs"


def load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_reports_provenance() -> list[str]:
    """Verify that every JSON and CSV file under reports/ has run_mode == 'real'."""
    errors: list[str] = []
    json_files = list(REPORTS_DIR.glob("**/*.json"))

    if not json_files:
        errors.append("No reports JSON files found under reports/")
        return errors

    for jf in json_files:
        try:
            data = load_json(jf)
        except Exception as e:
            errors.append(f"Failed to parse JSON file {jf}: {e}")
            continue

        prov = data.get("provenance")
        if not prov:
            errors.append(f"Missing provenance block in {jf.relative_to(ROOT_DIR)}")
            continue

        if not isinstance(prov, dict):
            errors.append(f"Provenance block in {jf.relative_to(ROOT_DIR)} is not a dict")
            continue

        run_mode = prov.get("run_mode")
        if run_mode != "real":
            errors.append(
                f"Invalid provenance.run_mode '{run_mode}' in "
                f"{jf.relative_to(ROOT_DIR)} (must be 'real')"
            )

        # Check required fields
        required_fields = [
            "git_commit",
            "run_mode",
            "model_id",
            "model_revision",
            "dataset",
            "dataset_sha256",
            "created_at",
        ]
        for rf in required_fields:
            if rf not in prov:
                errors.append(f"Missing provenance field '{rf}' in {jf.relative_to(ROOT_DIR)}")

    csv_files = list(REPORTS_DIR.glob("**/*.csv"))
    for cf in csv_files:
        try:
            with open(cf, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row_idx, row in enumerate(reader, start=1):
                    rm = row.get("run_mode")
                    if rm != "real":
                        errors.append(
                            f"Invalid run_mode '{rm}' in "
                            f"{cf.relative_to(ROOT_DIR)} row {row_idx} (must be 'real')"
                        )
        except Exception as e:
            errors.append(f"Failed to read CSV file {cf}: {e}")

    return errors


MODEL_ALIASES = {
    # The models trained on SEntFiN come first: their names contain the names of the models
    # trained on the PhraseBank, and _models_named takes out each name it finds.
    "tfidf_logreg_sentfin": re.compile(
        r"\btfidf_logreg_sentfin\b|TF-IDF \+ logistic regression \(SEntFiN\)", re.IGNORECASE
    ),
    "fine_tuned_sentfin": re.compile(
        r"\bfine_tuned_sentfin\b|DistilRoBERTa fine-tuned on SEntFiN", re.IGNORECASE
    ),
    "vader": re.compile(r"\bvader\b", re.IGNORECASE),
    # Not DistilRoBERTa, the fine-tuned model: no word boundary before its "RoBERTa".
    "roberta": re.compile(r"\broberta\b", re.IGNORECASE),
    "finbert": re.compile(r"\bfinbert\b", re.IGNORECASE),
    "fine_tuned": re.compile(r"\bfine[-_ ]tuned\b|\bdistilroberta\b", re.IGNORECASE),
    # The name or "majority baseline", not the word (as in "majority-class collapse").
    "majority": re.compile(r"`majority`|\bmajority baseline\b", re.IGNORECASE),
    "tfidf_logreg": re.compile(r"\btfidf[-_ ]logreg\b|\btf-?idf\b", re.IGNORECASE),
}
METHOD_ALIASES = {
    "occlusion": re.compile(r"\bocclusion\b", re.IGNORECASE),
    "integrated_gradients": re.compile(r"integrated[_ ]gradients", re.IGNORECASE),
    "shap": re.compile(r"\bshap\b", re.IGNORECASE),
}
# A result-like number: a decimal or a percentage, which may end a sentence ("of 0.612.").
# Not part of an identifier, version, arXiv id, DOI or code span (arXiv:1908.10063, 10.18653/v1,
# 4.57.6, `13.1`), not a size (125M, 1.6 GB), and not the level of an interval (95% CI).
RESULT_NUMBER = re.compile(
    r"(?<![\w:/.`])(?:"
    r"\d+(?:\.\d+)?(?=\s?\\?%)(?!\s?\\?%\s*(?:CI\b|confidence|empirical))"
    r"|[+-]?\d+\.\d+(?![\w/%`]|\.\w)(?!\s?[KMGT]i?B\b)"
    r")"
)


def _models_named(text: str) -> list[str]:
    """The models a text names, in MODEL_ALIASES order.

    Each name found is taken out before the next is looked for, so "TF-IDF + logistic
    regression (SEntFiN)" names tfidf_logreg_sentfin only, not tfidf_logreg as well.
    """
    found = []
    for name, alias in MODEL_ALIASES.items():
        if alias.search(text):
            found.append(name)
            text = alias.sub(" ", text)
    return found


_INTEGER_CELL = re.compile(r"[*`\s]*([+-]?\d+)[*`\s]*")
_HEADING_NUMBER = re.compile(r"^\s*#+\s*[\d.]+\s")


def _row_cells(line: str) -> list[str]:
    """The cells of a Markdown or LaTeX table row."""
    stripped = line.strip()
    if stripped.startswith("|"):
        return stripped.strip("|").split("|")
    return stripped.rstrip("\\").split("&")


def _numbers_on_line(line: str, row: bool) -> list[str]:
    """The result numbers on a line; a percentage keeps its % sign.

    In a table row, a cell holding only an integer (an error count) is a result too, except
    in the first cell, which labels the row.
    """
    line = _HEADING_NUMBER.sub("", line)
    found = [
        m.group() + ("%" if line[m.end() :].lstrip().startswith(("%", "\\%")) else "")
        for m in RESULT_NUMBER.finditer(line)
    ]
    if row:
        for cell in _row_cells(line)[1:]:
            match = _INTEGER_CELL.fullmatch(cell)
            if match:
                found.append(match.group(1))
    return found


def _document_files() -> list[Path]:
    """The documents that may cite results: README, CHANGELOG and docs/ (with docs/report/)."""
    files = [README_FILE, ROOT_DIR / "CHANGELOG.md"]
    if DOCS_DIR.exists():
        files.extend(sorted(DOCS_DIR.rglob("*.md")))
        files.extend(sorted(DOCS_DIR.rglob("*.tex")))
    return [f for f in files if f.is_file()]


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") or ("&" in stripped and stripped.endswith("\\\\"))


def _numbers_in(value: Any) -> list[float]:
    """Every number in a JSON value, at any depth (booleans excluded)."""
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float):
        return [float(value)]
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers_in(v)]
    if isinstance(value, list):
        return [n for v in value for n in _numbers_in(v)]
    return []


def _result_numbers(item: dict[str, Any]) -> list[float]:
    """A benchmark entry's results: its metrics and error counts.

    Not the score of each misclassified sentence, which could match an invented figure by chance.
    """
    errors = item.get("error_analysis") or {}
    counts = [
        errors.get("total_samples"),
        errors.get("total_errors"),
        errors.get("category_counts"),
    ]
    return _numbers_in(item.get("metrics", {})) + _numbers_in(counts)


# The numbers of a comparison that documents may cite, for either of its two models.
COMPARISON_VALUES = ("macro_f1_a", "macro_f1_b", "difference", "ci_low", "ci_high")


def _reported_results() -> tuple[dict[str, list[float]], set[tuple[str, str]], set[str]]:
    """What reports/ hold: numbers per model, (model, method) pairs, and not_run names."""
    numbers: dict[str, list[float]] = {}
    bench, faith = _benchmark(), _faithfulness()
    for key, items in bench.items():
        if key in ("provenance", "not_run") or not isinstance(items, list):
            continue
        for item in items:
            if item.get("metrics", {}).get("sample_size", 0) > 0:
                numbers.setdefault(item["model_name"], []).extend(_result_numbers(item))
    for comparison in [
        *(bench.get("comparisons") or []),
        *(bench.get("sentfin_comparisons") or []),
    ]:
        if "difference" in comparison:
            values = [comparison[k] for k in COMPARISON_VALUES]
            for model in (comparison["model_a"], comparison["model_b"]):
                numbers.setdefault(model, []).extend(_numbers_in(values))
    # A drop has the same five values as a comparison, for one model on two test sets.
    for model, drop in (bench.get("phrasebank_to_sentfin_drop") or {}).get("models", {}).items():
        if "difference" in drop:
            numbers.setdefault(model, []).extend(_numbers_in([drop[k] for k in COMPARISON_VALUES]))
    for decision_set in (bench.get("sentfin_decision_accuracy") or {}).get("sets", {}).values():
        for model, v in decision_set["models"].items():
            values = [v["accuracy"], v["ci_low"], v["ci_high"]]
            numbers.setdefault(model, []).extend(_numbers_in(values))
    methods: set[tuple[str, str]] = set()
    for model, by_method in faith.get("models", {}).items():
        for method, values in by_method.items():
            numbers.setdefault(model, []).extend(_numbers_in(values))
            methods.add((model, method))
    for study in faith.get("case_studies", []):
        for row in study.get("rows", []):
            case_numbers = [row.get("score"), [w for _, w in row.get("top_attrs", [])]]
            numbers.setdefault(row["model"], []).extend(_numbers_in(case_numbers))
    summary_file = REPORTS_DIR / "training" / "run_summary.json"
    if summary_file.exists():
        summary = load_json(summary_file)
        if summary.get("provenance", {}).get("run_mode") == "real":
            numbers.setdefault("fine_tuned", []).extend(_numbers_in(summary))
    sentfin_seeds = _sentfin_seed_stats()
    if sentfin_seeds:
        numbers.setdefault(SEEDED_SENTFIN_MODEL, []).extend(
            [sentfin_seeds["mean"], sentfin_seeds["std"]]
        )
    for model, scores in _near_duplicate_scores().items():
        values = [scores["accuracy"], scores["macro_f1"], scores["bootstrap_ci_macro_f1"]]
        numbers.setdefault(model, []).extend(_numbers_in(values))
    not_run = set(bench.get("not_run") or {}) | set(faith.get("not_run") or {})
    return numbers, methods, not_run


def _matches_a_value(token: str, values: list[float]) -> bool:
    """Whether a document number is one of the values, as printed at the document's precision."""
    is_pct = token.endswith("%")
    digits = token.rstrip("%").rstrip("\\").strip().lstrip("+-")
    places = len(digits.split(".")[1]) if "." in digits else 0
    for v in values:
        candidates = (abs(v), abs(v) * 100) if is_pct else (abs(v),)
        if places == 0 and not is_pct and not v.is_integer():
            continue
        if any(f"{c:.{places}f}" == digits for c in candidates):
            return True
    return False


# A sentence that states a result for a model names one of these metrics.
METRIC_WORDS = re.compile(r"accura|\bf1\b|\baopc\b|faithful", re.IGNORECASE)
# A line that starts a new block of prose rather than continuing the sentence above it.
_BLOCK_START = re.compile(r"^\s*(?:\||>|\\|[-*+]\s|\d+\.\s)")
# A heading or LaTeX comment stands alone: it neither continues nor is continued.
_STANDALONE = re.compile(r"^\s*(?:#|%)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _prose_sentences(lines: list[str]) -> list[tuple[int, str]]:
    """The sentences of every prose paragraph outside tables, with the line each starts on.

    Wrapped lines are joined first, so a sentence split across lines is still one sentence.
    A list item, quote, LaTeX command or table row starts a new paragraph; a heading or a
    LaTeX comment is a paragraph of its own.
    """
    paragraphs: list[list[tuple[int, str]]] = []
    for i, line in enumerate(lines, start=1):
        if not line.strip() or _is_table_row(line):
            paragraphs.append([])
        elif _STANDALONE.match(line):
            paragraphs.extend([[(i, line.strip())], []])
        elif _BLOCK_START.match(line) or not paragraphs or not paragraphs[-1]:
            paragraphs.append([(i, line.strip())])
        else:
            paragraphs[-1].append((i, line.strip()))

    sentences: list[tuple[int, str]] = []
    for paragraph in paragraphs:
        text, starts = "", []
        for line_no, part in paragraph:
            starts.append((len(text) + (1 if text else 0), line_no))
            text = f"{text} {part}" if text else part
        offset = 0
        for sentence in _SENTENCE_END.split(text):
            begin = text.index(sentence, offset)
            line_no = max(n for pos, n in starts if pos <= begin) if starts else 0
            if sentence:
                sentences.append((line_no, sentence))
            offset = begin + len(sentence)
    return sentences


# Two numbers in the documents are not model results, and each is checked only in a sentence
# that says what it is (ADR-050): a Result Table 2 ceiling, and the owner's prediction (ADR-048).
CEILING_WORD = re.compile(r"\bceiling\b", re.IGNORECASE)
ADR_048 = re.compile(r"\bADR-048\b")
PREDICTION_WORD = re.compile(r"predict", re.IGNORECASE)
_PREDICTION_QUOTE = re.compile(r'"about (\d+(?:\.\d+)?)"')


def _ceilings() -> list[float]:
    """The highest accuracy per company decision one label per headline can reach, per set."""
    sets = (_benchmark().get("sentfin_decision_accuracy") or {}).get("sets", {})
    return [entry["ceiling"] for entry in sets.values() if "ceiling" in entry]


def _adr_048_prediction() -> list[float]:
    """The value ADR-048 records as the owner's prediction, quoted as "about <value>"."""
    path = DOCS_DIR / "DECISIONS.md"
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if "## ADR-048" not in text:
        return []
    section = text.split("## ADR-048", 1)[1].split("\n## ", 1)[0]
    return [float(value) for value in _PREDICTION_QUOTE.findall(section)]


def _check_prose_results(rel: Path, lines: list[str], numbers: dict[str, list[float]]) -> list[str]:
    """A sentence naming a model with results and a metric may only use that model's numbers.

    A sentence that calls a number the ceiling may also use the Result Table 2 ceilings, and
    one that cites ADR-048 as the prediction may also use the value ADR-048 records. Either
    sentence is checked even when it names no model or metric.
    """
    errors: list[str] = []
    ceilings, prediction = _ceilings(), _adr_048_prediction()
    for line_no, sentence in _prose_sentences(lines):
        reported = [name for name in _models_named(sentence) if name in numbers]
        cites_ceiling = bool(CEILING_WORD.search(sentence))
        cites_prediction = bool(ADR_048.search(sentence) and PREDICTION_WORD.search(sentence))
        is_result = bool(METRIC_WORDS.search(sentence) and reported)
        if not (is_result or cites_ceiling or cites_prediction):
            continue
        values = [v for m in reported for v in numbers[m]]
        sources = list(reported)
        if cites_ceiling:
            values += ceilings
            sources.append("the Result Table 2 ceilings")
        if cites_prediction:
            values += prediction
            sources.append("the prediction in ADR-048")
        where = "reports/ or ADR-048" if cites_prediction else "reports/"
        for token in _numbers_on_line(sentence, row=False):
            if not _matches_a_value(token, values):
                errors.append(
                    f"{rel}:{line_no}: a number not in {where} for {', '.join(sources)} '{token}'"
                )
    return errors


def check_model_numbers() -> list[str]:
    """Compare the results the documents cite with reports/.

    - A line with result numbers may name a model only if reports/ hold results for it, so a
      model under not_run has no numbers anywhere.
    - A table row for a model with results may only hold numbers from that model's entries, and
      may name an attribution method only if the model has faithfulness results for it.
    - A prose sentence that names a model with results and a metric (accuracy, F1, AOPC,
      faithful) may only use numbers from that model's entries.
    - A prose sentence that calls a number the ceiling may only use the Result Table 2
      ceilings, and one that cites ADR-048 as the prediction only the value ADR-048 records,
      besides the numbers of any model with results it names.
    """
    numbers, methods, not_run = _reported_results()
    errors: list[str] = []
    for path in _document_files():
        rel = path.relative_to(ROOT_DIR)
        lines = path.read_text(encoding="utf-8").splitlines()
        errors.extend(_check_prose_results(rel, lines, numbers))
        for i, line in enumerate(lines, start=1):
            row = _is_table_row(line)
            found = _numbers_on_line(line, row)
            if not found:
                continue
            models = _models_named(line)
            for model in models:
                if model not in numbers:
                    where = " (listed under not_run)" if model in not_run else ""
                    errors.append(
                        f"{rel}:{i}: numbers for '{model}', which has no results in reports/{where}"
                    )
            reported = [m for m in models if m in numbers]
            if not row or not reported:
                continue
            for method, alias in METHOD_ALIASES.items():
                missing = [m for m in reported if (m, method) not in methods]
                if alias.search(line) and missing:
                    errors.append(
                        f"{rel}:{i}: no faithfulness results in reports/ for "
                        f"{', '.join(missing)} with '{method}'"
                    )
            values = [v for m in reported for v in numbers[m]]
            for token in found:
                if not _matches_a_value(token, values):
                    errors.append(
                        f"{rel}:{i}: a number not in reports/ for {', '.join(reported)} '{token}'"
                    )
    return errors


# One or two backslashes: JSON files store a Windows path as C:\\Users
LOCAL_PATH_PATTERN = re.compile(r"/Users/|/home/|C:\\{1,2}Users", re.IGNORECASE)


def check_no_local_paths() -> list[str]:
    """Fail if any text file in reports/ or docs/ contains a home-directory path.

    Such paths publish a local username (e.g. a model-loading error that names
    /Users/<name>/...). Scripts redact them before writing; this catches any that slip by.
    """
    errors: list[str] = []
    for base in (REPORTS_DIR, DOCS_DIR):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for i, line in enumerate(content.splitlines(), start=1):
                match = LOCAL_PATH_PATTERN.search(line)
                if match:
                    rel = path.relative_to(ROOT_DIR)
                    errors.append(f"Local home-directory path '{match.group()}' at {rel}:{i}")
    return errors


def generate_readme_results() -> str:
    """Generate the markdown content between <!-- BEGIN:generated:results --> markers."""
    bench_file = REPORTS_DIR / "eval" / "benchmark_results.json"
    faith_file = REPORTS_DIR / "explainability" / "faithfulness_results.json"

    bench_data = load_json(bench_file) if bench_file.exists() else {}
    faith_data = load_json(faith_file) if faith_file.exists() else {}

    lines: list[str] = []

    # 1. Benchmark Results
    lines.append("### Benchmark Results (Financial PhraseBank Test Split)")
    lines.append("")
    extra = _extra_columns()
    header = [
        "| Model | Training | Accuracy | Macro-F1 (95% CI) |"
        + "".join(f" {t} |" for t, _ in extra),
        "| :--- | :--- | :---: | :---: |" + " :---: |" * len(extra),
    ]

    def row(item: dict[str, Any]) -> str:
        m = item["metrics"]
        lo, hi = m["bootstrap_ci_macro_f1"]
        name = item["model_name"]
        training = "Contaminated" if _is_contaminated(item) else training_label(name)
        return (
            f"| **{_model_name(name)}** | {training} | {m['accuracy'] * 100:.1f}% | "
            f"{m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}] |"
            + "".join(f" {cell(name)} |" for _, cell in extra)
        )

    fpb_items = _fpb_results() if bench_data else []
    if fpb_items:
        lines.extend(_benchmark_tables(header, row))
        notes = _extra_column_notes()
        if notes:
            lines.extend(line for note in notes for line in ("", note))
    else:
        lines.extend([*header, "| *Pending real evaluation runs* | --- | --- | --- |"])
    if fpb_items and "comparisons" in bench_data:
        lines.extend(["", "### Comparisons (Financial PhraseBank Test Split)", ""])
        lines.extend(_comparison_lines())
    if has_sentfin(bench_data):
        lines.extend(["", "### Result Table 1: Financial PhraseBank and SEntFiN Single Test", ""])
        lines.extend(domain_gap_table(bench_data, seeds=_sentfin_seed_stats()))
        lines.extend(["", "### Comparisons (SEntFiN Single Test)", ""])
        lines.extend(sentfin_comparison_lines(bench_data))
    table_two = decision_table(bench_data)
    if table_two:
        lines.extend(
            ["", "### Result Table 2: Headlines Whose Companies Have Different Labels", ""]
        )
        lines.extend(table_two)

    lines.append("")

    # 2. Explainability Faithfulness
    lines.append("### Explainability Faithfulness (Financial PhraseBank Test Split)")
    lines.append("")
    lines.append(
        "| Model | Method | Deletion AOPC | Random Baseline | Faithfulness Gain | % Faithful |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")

    faith_models = faith_data.get("models", {})
    for m_key in ordered(faith_models):
        m_dict = faith_models[m_key]
        m_name = _model_name(m_key)
        for meth_key, res in m_dict.items():
            meth_name = "Leave-One-Out Occlusion" if meth_key == "occlusion" else meth_key.title()
            del_aopc = f"{res.get('deletion_aopc', 0.0):.4f}"
            rand_aopc = f"{res.get('random_deletion_aopc', 0.0):.4f}"
            gain = f"{res.get('deletion_aopc_gain', 0.0):+.4f}"
            pct = f"{res.get('pct_faithful', 0.0):.1f}%"
            lines.append(
                f"| **{m_name}** | {meth_name} | {del_aopc} | {rand_aopc} | {gain} | {pct} |"
            )

    if not faith_models:
        lines.append("| *Pending real faithfulness runs* | --- | --- | --- | --- | --- |")

    lines.append("")

    # 3. Not run, as the reports record it
    lines.append("### Not Run")
    for label, data, rel in (
        ("Evaluation", bench_data, "reports/eval/benchmark_results.json"),
        ("Faithfulness", faith_data, "reports/explainability/faithfulness_results.json"),
    ):
        not_run = data.get("not_run") or {}
        if not_run:
            lines.extend(["", f"{label} (`{rel}`):"])
            lines.extend(f"- `{name}`: {reason}" for name, reason in sorted(not_run.items()))

    return "\n".join(lines)


def generate_model_card_results() -> str:
    """Generate markdown content between <!-- BEGIN:generated:model_card_results --> markers."""
    summary_file = REPORTS_DIR / "training" / "run_summary.json"
    if not summary_file.exists():
        return (
            "*Real multi-seed fine-tuning runs and evaluation remain pending execution via "
            "`notebooks/02_finetune.ipynb`.*"
        )

    try:
        data = load_json(summary_file)
    except Exception:
        return (
            "*Real multi-seed fine-tuning runs and evaluation remain pending execution via "
            "`notebooks/02_finetune.ipynb`.*"
        )

    if data.get("provenance", {}).get("run_mode") != "real" and data.get("mode") != "real":
        return (
            "*Real multi-seed fine-tuning runs and evaluation remain pending execution via "
            "`notebooks/02_finetune.ipynb`.*"
        )

    lines: list[str] = [
        "### Multi-Seed Variance & Validation Checkpoint Selection",
        "",
        "| Seed | Val Macro-F1 | Val Acc | FPB Test Macro-F1 | FPB Test Acc |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in data.get("per_seed_results", []):
        seed = r.get("seed", "")
        v_f1 = f"{r.get('val_macro_f1', 0.0):.4f}"
        v_acc = f"{r.get('val_accuracy', 0.0) * 100:.1f}%"
        t_f1 = f"{r.get('test_macro_f1', 0.0):.4f}"
        t_acc = f"{r.get('test_accuracy', 0.0) * 100:.1f}%"
        lines.append(f"| {seed} | {v_f1} | {v_acc} | {t_f1} | {t_acc} |")

    v = data.get("validation_metrics") or {}
    t = data.get("financial_phrasebank_test_metrics") or {}
    v_mean = f"{v.get('macro_f1_mean', 0.0):.3f} ± {v.get('macro_f1_std', 0.0):.3f}"
    v_acc_m = f"{v.get('accuracy_mean', 0.0) * 100:.1f}% ± {v.get('accuracy_std', 0.0) * 100:.1f}%"
    t_mean = f"{t.get('macro_f1_mean', 0.0):.3f} ± {t.get('macro_f1_std', 0.0):.3f}"
    t_acc_m = f"{t.get('accuracy_mean', 0.0) * 100:.1f}% ± {t.get('accuracy_std', 0.0) * 100:.1f}%"
    lines.append(
        f"| **Summary ($\\mu \\pm \\sigma$)** | **{v_mean}** | **{v_acc_m}** | "
        f"**{t_mean}** | **{t_acc_m}** |"
    )

    lines.extend(["", "### Results", ""])
    stats = _seed_stats()
    fine_tuned = next((i for i in _fpb_results() if i["model_name"] == "fine_tuned"), None)
    if stats and fine_tuned:
        m = fine_tuned["metrics"]
        lo, hi = m["bootstrap_ci_macro_f1"]
        lines.append(
            f"- **Best Seed**: {stats['best_seed']}, chosen on validation Macro-F1 (the test "
            "split played no part in the choice)"
        )
        lines.append(
            f"- **FPB Test Macro-F1, best seed**: {m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]"
        )
        lines.append(
            f"- **FPB Test Macro-F1, mean ± std over {len(stats['seeds'])} seeds**: {t_mean}"
        )
        near = _near_duplicate_scores().get("fine_tuned")
        if near:
            n_lo, n_hi = near["bootstrap_ci_macro_f1"]
            lines.append(
                f"- **FPB Test Macro-F1 without the near-duplicates of train sentences "
                f"(N={near['sample_size']})**: {near['macro_f1']:.3f} [{n_lo:.3f}, {n_hi:.3f}]"
            )
    else:
        lines.append(f"- **Best Seed**: {data.get('best_seed', 'N/A')}")
        lines.append(f"- **FPB Test Macro-F1**: {t_mean}")

    # In-domain rows only when an in-domain set was actually evaluated (never 0.000).
    id_m = data.get("in_domain_news_test_metrics")
    gap = data.get("domain_gap")
    if id_m:
        id_mean = f"{id_m['macro_f1_mean']:.3f} ± {id_m['macro_f1_std']:.3f}"
        lines.append(f"- **In-domain Macro-F1**: {id_mean}")
    if id_m and gap:
        lines.append(
            f"- **Macro-F1 Drop ($\\Delta_{{\\text{{domain}}}}$)**: "
            f"{gap['macro_f1_drop']:+.3f} ({gap['relative_f1_degradation_pct']:.1f}% relative drop)"
        )

    return "\n".join(lines)


def generate_training_results() -> str:
    """Generate markdown content between <!-- BEGIN:generated:training_results --> markers."""
    summary_file = REPORTS_DIR / "training" / "run_summary.json"
    pending_msg = (
        "*Real multi-seed training metrics pending execution via `notebooks/02_finetune.ipynb`.*"
    )
    if not summary_file.exists():
        return pending_msg

    try:
        data = load_json(summary_file)
    except Exception:
        return pending_msg

    if data.get("provenance", {}).get("run_mode") != "real" and data.get("mode") != "real":
        return pending_msg

    lines: list[str] = [
        "### Multi-Seed Training Metrics (Financial PhraseBank)",
        "",
        "| Seed | Val Macro-F1 | Val Acc | Test Macro-F1 | Test Acc | Checkpoint |",
        "| :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for r in data.get("per_seed_results", []):
        seed = r.get("seed", "")
        v_f1 = f"{r.get('val_macro_f1', 0.0):.4f}"
        v_acc = f"{r.get('val_accuracy', 0.0) * 100:.1f}%"
        t_f1 = f"{r.get('test_macro_f1', 0.0):.4f}"
        t_acc = f"{r.get('test_accuracy', 0.0) * 100:.1f}%"
        ckpt = r.get("checkpoint_path", "")
        lines.append(f"| {seed} | {v_f1} | {v_acc} | {t_f1} | {t_acc} | `{ckpt}` |")

    v = data.get("validation_metrics", {})
    t = data.get("financial_phrasebank_test_metrics", {})
    v_mean = f"{v.get('macro_f1_mean', 0.0):.3f} ± {v.get('macro_f1_std', 0.0):.3f}"
    v_acc_m = f"{v.get('accuracy_mean', 0.0) * 100:.1f}% ± {v.get('accuracy_std', 0.0) * 100:.1f}%"
    t_mean = f"{t.get('macro_f1_mean', 0.0):.3f} ± {t.get('macro_f1_std', 0.0):.3f}"
    t_acc_m = f"{t.get('accuracy_mean', 0.0) * 100:.1f}% ± {t.get('accuracy_std', 0.0) * 100:.1f}%"
    lines.append(
        f"| **Summary ($\\mu \\pm \\sigma$)** | **{v_mean}** | **{v_acc_m}** | "
        f"**{t_mean}** | **{t_acc_m}** | `models/fine_tuned/best` |"
    )

    return "\n".join(lines)


MODEL_NAMES = DISPLAY_NAMES
METHOD_NAMES = {
    "occlusion": "Occlusion",
    "integrated_gradients": "Integrated Gradients",
    "shap": "SHAP",
}
ERRORS_PENDING = "*Pending real evaluation runs.*"


def _model_name(key: str) -> str:
    return MODEL_NAMES.get(key, key)


def _benchmark() -> dict[str, Any]:
    path = REPORTS_DIR / "eval" / "benchmark_results.json"
    return load_json(path) if path.exists() else {}


def _faithfulness() -> dict[str, Any]:
    path = REPORTS_DIR / "explainability" / "faithfulness_results.json"
    return load_json(path) if path.exists() else {}


def _fpb_results() -> list[dict[str, Any]]:
    """Financial PhraseBank results of models that were evaluated on at least one sentence."""
    items = _benchmark().get("financial_phrasebank", [])
    by_name = {i["model_name"]: i for i in items if i.get("metrics", {}).get("sample_size", 0) > 0}
    return [by_name[name] for name in ordered(by_name)]


def _is_contaminated(item: dict[str, Any]) -> bool:
    return bool(item.get("contamination", {}).get("is_contaminated"))


def _run_seed_stats(
    folder: str, test_key: str, model: str, items: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """A training run's seeds and test Macro-F1 mean and std, from
    reports/<folder>/run_summary.json, if its best weights are the model scored in items (same
    SHA-256); otherwise None, so statistics of one run are never shown next to the score of
    other weights."""
    path = REPORTS_DIR / folder / "run_summary.json"
    summary = load_json(path) if path.exists() else {}
    test = summary.get(test_key)
    sha = summary.get("best_checkpoint_sha256")
    if summary.get("provenance", {}).get("run_mode") != "real" or not test or not sha:
        return None
    item = next((i for i in items if i.get("model_name") == model), None)
    if not item or item.get("model_version") != f"{model}@sha256:{sha}":
        return None
    return {
        "best_seed": summary["best_seed"],
        "seeds": list(summary["seeds"]),
        "mean": test["macro_f1_mean"],
        "std": test["macro_f1_std"],
    }


def _seed_stats() -> dict[str, Any] | None:
    """The seed statistics of the model fine-tuned on the PhraseBank (reports/training/)."""
    return _run_seed_stats(
        "training", "financial_phrasebank_test_metrics", "fine_tuned", _fpb_results()
    )


def _sentfin_seed_stats() -> dict[str, Any] | None:
    """The seed statistics of the model fine-tuned on SEntFiN (reports/training_sentfin/),
    shown in result table 1 next to its best seed's SEntFiN single test score."""
    return _run_seed_stats(
        "training_sentfin",
        "sentfin_single_test_metrics",
        SEEDED_SENTFIN_MODEL,
        list(_benchmark().get("sentfin_single_test") or []),
    )


def _near_duplicate_scores() -> dict[str, dict[str, Any]]:
    """Each model's scores without the test near-duplicates of train sentences, if recorded."""
    return dict((_benchmark().get("without_near_duplicates") or {}).get("models", {}))


def _extra_columns() -> list[tuple[str, Any]]:
    """Benchmark-table columns for the seed statistics and the near-duplicate-free scores,
    each only when reports/ hold its data: (title, cell function of the model key)."""
    columns: list[tuple[str, Any]] = []
    stats = _seed_stats()
    if stats:

        def seed_cell(key: str) -> str:
            return f"{stats['mean']:.3f} ± {stats['std']:.3f}" if key == "fine_tuned" else "—"

        columns.append((f"Macro-F1, {len(stats['seeds'])} seeds (μ ± σ)", seed_cell))
    near = _near_duplicate_scores()
    if near:

        def near_cell(key: str) -> str:
            scores = near.get(key)
            if not scores:
                return "—"
            lo, hi = scores["bootstrap_ci_macro_f1"]
            return f"{scores['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]"

        n = next(iter(near.values()))["sample_size"]
        columns.append((f"Macro-F1 without near-duplicates (N={n})", near_cell))
    return columns


def _extra_column_notes() -> list[str]:
    """What the extra columns mean, in one italic line each."""
    notes: list[str] = []
    stats = _seed_stats()
    if stats:
        seeds = ", ".join(str(s) for s in stats["seeds"])
        notes.append(
            f"*{_model_name('fine_tuned')} is seed {stats['best_seed']} of seeds {seeds}, "
            "chosen on validation Macro-F1; the test split played no part in the choice. Its "
            f"seeds column is the mean ± standard deviation of the test Macro-F1 of all "
            f"{len(stats['seeds'])} seeds.*"
        )
    excluded = (_benchmark().get("without_near_duplicates") or {}).get("excluded_item_ids", [])
    if _near_duplicate_scores():
        notes.append(
            f"*The near-duplicates column leaves out the {len(excluded)} test sentences that "
            "`splits.json` lists as near-duplicates of train sentences (ADR-040).*"
        )
    return notes


def _benchmark_tables(header: list[str], row: Any) -> list[str]:
    """The results table, then the contaminated model's rows under their own heading."""
    items = _fpb_results()
    clean = [row(i) for i in items if not _is_contaminated(i)]
    contaminated = [row(i) for i in items if _is_contaminated(i)]
    lines = [*header, *clean]
    if contaminated:
        lines.extend(["", CONTAMINATED_HEADING, "", *header, *contaminated])
    return lines


def _comparisons() -> list[dict[str, Any]]:
    return list(_benchmark().get("comparisons") or [])


def _comparison_lines() -> list[str]:
    return render_comparisons_markdown(_comparisons(), name=_model_name)


def _faithfulness_rows() -> list[tuple[str, str, dict[str, Any]]]:
    rows = []
    for model_key, methods in _faithfulness().get("models", {}).items():
        for method_key, values in methods.items():
            rows.append((model_key, method_key, values))
    return rows


def _faithfulness_scope() -> str:
    """What the faithfulness run covered: N sentences, K deletion steps (same in LaTeX)."""
    meta = _faithfulness().get("metadata", {})
    n, k = meta.get("num_samples"), meta.get("max_steps")
    return f"first $N={n}$ sentences of the Financial PhraseBank test split, $K={k}$"


def _error_findings(item: dict[str, Any], latex: bool = False) -> list[str]:
    """The four factual error findings for one model, as list items without numbering."""
    ea = item["error_analysis"]
    total = ea["total_errors"]
    counts = ea["category_counts"]
    name = _model_name(item["model_name"])
    pct = 100 * counts.get("domain_terms", 0) / total if total else 0.0
    pct_str = f"{pct:.1f}\\%" if latex else f"{pct:.1f}%"

    def bold(text: str) -> str:
        return f"\\textbf{{{text}}}" if latex else f"**{text}**"

    def errors(n: int) -> str:
        return f"{n} error" if n == 1 else f"{n} errors"

    return [
        f"{bold('Domain Terminology')}: On Financial PhraseBank, domain terms accounted for "
        f"{counts.get('domain_terms', 0)} of {name}'s {total} misclassifications ({pct_str}).",
        f"{bold('Negation and Inversion')}: Syntactic negations accounted for "
        f"{errors(counts.get('negation', 0))}.",
        f"{bold('Neutral Reporting of Negative Events')}: Factual financial disclosures "
        f"accounted for {errors(counts.get('neutral_reporting_of_negative_events', 0))}.",
        f"{bold('Residual Category (Other)')}: {counts.get('other', 0)} of the {total} errors "
        "matched no category rule.",
    ]


def generate_report_benchmark() -> str:
    """REPORT.md Table 1: benchmark results on Financial PhraseBank."""
    items = _fpb_results()
    if not items:
        return ERRORS_PENDING
    extra = _extra_columns()
    header = [
        "| Model | Accuracy | Macro-F1 (95% CI) |"
        + "".join(f" {t} |" for t, _ in extra)
        + " Status |",
        "| :--- | :---: | :---: |" + " :---: |" * len(extra) + " :--- |",
    ]

    def row(item: dict[str, Any]) -> str:
        m = item["metrics"]
        lo, hi = m["bootstrap_ci_macro_f1"]
        status = "Contaminated" if _is_contaminated(item) else training_label(item["model_name"])
        cells = "".join(f" {cell(item['model_name'])} |" for _, cell in extra)
        return (
            f"| {_model_name(item['model_name'])} | {m['accuracy'] * 100:.1f}% | "
            f"{m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}] |{cells} {status} |"
        )

    lines = _benchmark_tables(header, row)
    n = items[0]["metrics"]["sample_size"]
    lines.extend(
        [
            "",
            f"*Table 1: Benchmark Performance on Financial PhraseBank (test, $N={n}$). Macro-F1 "
            "is reported with 95% empirical percentile bootstrap confidence intervals "
            "($B=1,000$). Models not listed were not run.*",
        ]
    )
    notes = _extra_column_notes()
    if notes:
        lines.extend(line for note in notes for line in ("", note))
    if "comparisons" in _benchmark():
        lines.extend(["", *_comparison_lines()])
    if has_sentfin(_benchmark()):
        lines.extend(["", "#### Result Table 1: Domain Gap", ""])
        lines.extend(domain_gap_table(_benchmark(), seeds=_sentfin_seed_stats()))
        lines.extend(["", "#### Comparisons on SEntFiN Single Test", ""])
        lines.extend(sentfin_comparison_lines(_benchmark()))
    table_two = decision_table(_benchmark())
    if table_two:
        lines.extend(["", "#### Result Table 2: Conflicting Headlines", "", *table_two])
    return "\n".join(lines)


def generate_report_faithfulness() -> str:
    """REPORT.md Table 3: explanation faithfulness."""
    rows = _faithfulness_rows()
    if not rows:
        return "*Pending real faithfulness runs.*"
    lines = [
        "| Model | Method | Deletion AOPC | Random Baseline | Gain (Δ_AOPC) | Insertion AOPC "
        "| Faithful (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for model_key, method_key, v in rows:
        lines.append(
            f"| {_model_name(model_key)} | {METHOD_NAMES.get(method_key, method_key)} | "
            f"{v['deletion_aopc']:.4f} | {v['random_deletion_aopc']:.4f} | "
            f"**{v['deletion_aopc_gain']:+.4f}** | {v['insertion_aopc']:.4f} | "
            f"{v['pct_faithful']:.1f}% |"
        )
    lines.extend(
        [
            "",
            f"*Table 3: Explanation Faithfulness on the {_faithfulness_scope()}. "
            "Models not listed were not run.*",
        ]
    )
    return "\n".join(lines)


def generate_report_errors() -> str:
    """REPORT.md Table 5 and the factual findings that follow it."""
    items = [i for i in _fpb_results() if i.get("error_analysis")]
    if not items:
        return ERRORS_PENDING
    lines = [
        "| Evaluation Set | Total Errors | Negation | Domain Terms | Sarcasm | Mixed "
        "| Neutral/Neg | Other |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for item in items:
        ea = item["error_analysis"]
        c = ea["category_counts"]
        lines.append(
            f"| {_model_name(item['model_name'])} (FPB) | {ea['total_errors']} | "
            f"{c.get('negation', 0)} | {c.get('domain_terms', 0)} | {c.get('sarcasm', 0)} | "
            f"{c.get('mixed_sentiment', 0)} | "
            f"{c.get('neutral_reporting_of_negative_events', 0)} | {c.get('other', 0)} |"
        )
    n = items[0]["metrics"]["sample_size"]
    lines.extend(
        [
            "",
            f"*Table 5: Classification Error Distribution on Financial PhraseBank ($N={n}$).*",
            "",
            "### 8.1 Factual Findings across Failure Modes",
        ]
    )
    for item in items:
        if len(items) > 1:
            lines.extend(["", f"**{_model_name(item['model_name'])}**", ""])
        lines.extend(f"{i}. {f}" for i, f in enumerate(_error_findings(item), start=1))
    return "\n".join(lines)


def generate_tex_benchmark_summary() -> str:
    """main.tex: the sentence giving each model's Financial PhraseBank result."""
    items = _fpb_results()
    if not items:
        return "Financial PhraseBank evaluations remain pending real runs."
    sentences = []
    for item in items:
        m = item["metrics"]
        lo, hi = m["bootstrap_ci_macro_f1"]
        result = (
            f"{m['accuracy'] * 100:.1f}\\% accuracy and a Macro-F1 of ${m['macro_f1']:.3f}$ "
            f"[95\\% CI: ${lo:.3f}, {hi:.3f}$]"
        )
        name = _model_name(item["model_name"])
        if _is_contaminated(item):
            sentences.append(
                f"{name} was trained on Financial PhraseBank, so its result is contaminated and "
                f"left out of every comparison: {result}."
            )
        else:
            sentences.append(
                f"On the Financial PhraseBank test split ($N={m['sample_size']}$), {name} "
                f"achieved {result}."
            )
        stats = _seed_stats()
        near = _near_duplicate_scores().get(item["model_name"])
        if item["model_name"] == "fine_tuned" and stats:
            seeds = ", ".join(str(s) for s in stats["seeds"])
            sentences.append(
                f"{name} is seed {stats['best_seed']} of seeds {seeds}, chosen on validation "
                f"Macro-F1; over the {len(stats['seeds'])} seeds, {name}'s test Macro-F1 is "
                f"${stats['mean']:.3f} \\pm {stats['std']:.3f}$ (mean $\\pm$ standard deviation)."
            )
        if item["model_name"] == "fine_tuned" and near:
            n_lo, n_hi = near["bootstrap_ci_macro_f1"]
            sentences.append(
                f"Without the test sentences that are near-duplicates of train sentences "
                f"($N={near['sample_size']}$), {name}'s Macro-F1 is ${near['macro_f1']:.3f}$ "
                f"[95\\% CI: ${n_lo:.3f}, {n_hi:.3f}$]."
            )
    main = [c for c in _comparisons() if c["kind"] == "main"]
    run = [c for c in main if "difference" in c]
    if run:
        sentences.append(
            f"Differences are A minus B, from a paired bootstrap of {run[0]['n_resamples']:,} "
            "resamples of the same test sentences."
        )
    for c in main:
        pair = f"{_model_name(c['model_a'])} with {_model_name(c['model_b'])}"
        if "difference" in c:
            sentences.append(
                f"In the main comparison of {pair}, the Macro-F1 difference is "
                f"${c['difference']:+.3f}$ [95\\% CI: ${c['ci_low']:+.3f}, {c['ci_high']:+.3f}$]."
            )
        else:
            reason = c["not_run"].replace("_", "\\_")
            sentences.append(f"The main comparison of {pair} was not run: {reason}.")
    sentences.extend(domain_gap_tex_sentences(_benchmark(), seeds=_sentfin_seed_stats()))
    # One sentence per line: LaTeX reads a newline as a space, and the number check works
    # per line, so a sentence about a model that was not run never shares a line with numbers.
    return "\n".join(sentences)


def generate_tex_faithfulness_summary() -> str:
    """main.tex: the sentence giving each faithfulness result."""
    rows = _faithfulness_rows()
    if not rows:
        return "Faithfulness evaluations remain pending real runs."
    sentences = [f"Faithfulness is measured on the {_faithfulness_scope()}."]
    for model_key, method_key, v in rows:
        sentences.append(
            f"{_model_name(model_key)} {METHOD_NAMES.get(method_key, method_key)} achieved a "
            f"Deletion AOPC of ${v['deletion_aopc']:.4f}$ compared to a random baseline of "
            f"${v['random_deletion_aopc']:.4f}$, yielding a Faithfulness Gain of "
            f"$\\Delta_{{\\text{{AOPC}}}} = {v['deletion_aopc_gain']:+.4f}$ with "
            f"{v['pct_faithful']:.1f}\\% of sentences showing a greater degradation than "
            "random deletion."
        )
    return " ".join(sentences)


def generate_tex_error_findings() -> str:
    """main.tex: the enumerated factual error findings."""
    items = [i for i in _fpb_results() if i.get("error_analysis")]
    if not items:
        return "Error analysis remains pending real evaluation runs."
    lines = ["\\begin{enumerate}"]
    for item in items:
        lines.extend(f"    \\item {f}" for f in _error_findings(item, latex=True))
    lines.append("\\end{enumerate}")
    return "\n".join(lines)


def generate_audit_numbers() -> str:
    """AUDIT.md: every result number the documents cite, with the file it comes from."""
    bench_src = "`reports/eval/benchmark_results.json` | `scripts/evaluate.py`"
    faith_src = "`reports/explainability/faithfulness_results.json` | `scripts/faithfulness.py`"
    docs = "`README.md`, `docs/EVALUATION.md`, `docs/report/`"
    lines = [
        "| Claimed Metric | Source Document | Value | Traceable Artifact Source "
        "| Generating Script |",
        "|---|---|:---:|---|---|",
    ]
    for item in _fpb_results():
        name = _model_name(item["model_name"])
        m = item["metrics"]
        lo, hi = m["bootstrap_ci_macro_f1"]
        lines.append(
            f"| FPB Test Accuracy ({name}) | {docs} | {m['accuracy'] * 100:.1f}% | {bench_src} |"
        )
        lines.append(
            f"| FPB Test Macro-F1 ({name}) | {docs} | {m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{bench_src} |"
        )
        if item.get("error_analysis"):
            lines.append(
                f"| FPB Test Errors ({name}) | `docs/EVALUATION.md`, `docs/report/` | "
                f"{item['error_analysis']['total_errors']} | {bench_src} |"
            )
    for c in _comparisons():
        if "difference" in c:
            pair = f"{_model_name(c['model_a'])} vs {_model_name(c['model_b'])}"
            lines.append(
                f"| Macro-F1 difference ({pair}) | `README.md`, `docs/report/` | "
                f"{c['difference']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {bench_src} |"
            )
    bench = _benchmark()
    sentfin = [e for e in bench.get("sentfin_single_test") or [] if e.get("metrics")]
    for item in sentfin:
        name = _model_name(item["model_name"])
        m = item["metrics"]
        lo, hi = m["bootstrap_ci_macro_f1"]
        lines.append(
            f"| SEntFiN Single Test Macro-F1 ({name}) | {docs} | "
            f"{m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}] | {bench_src} |"
        )
    drops = (bench.get("phrasebank_to_sentfin_drop") or {}).get("models", {})
    for key in ordered(drops):
        d = drops[key]
        if "difference" in d:
            lines.append(
                f"| Drop, PhraseBank to SEntFiN ({_model_name(key)}) | {docs} | "
                f"{d['difference']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | {bench_src} |"
            )
    if sentfin:
        for c in bench.get("sentfin_comparisons") or []:
            if "difference" in c:
                pair = f"{_model_name(c['model_a'])} vs {_model_name(c['model_b'])}"
                lines.append(
                    f"| SEntFiN Macro-F1 difference ({pair}) | `README.md`, `docs/report/` | "
                    f"{c['difference']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | "
                    f"{bench_src} |"
                )
    decision_sets = (bench.get("sentfin_decision_accuracy") or {}).get("sets", {})
    for set_key, title in DECISION_SET_TITLES.items():
        for model_key in ordered(decision_sets.get(set_key, {}).get("models", {})):
            v = decision_sets[set_key]["models"][model_key]
            lines.append(
                f"| SEntFiN Decision Accuracy, {title} ({_model_name(model_key)}) | {docs} | "
                f"{v['accuracy']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}] | {bench_src} |"
            )
    fdocs = "`README.md`, `docs/EXPLAINABILITY.md`, `docs/report/`"
    for model_key, method_key, v in _faithfulness_rows():
        label = f"{_model_name(model_key)} {METHOD_NAMES.get(method_key, method_key)}"
        lines.extend(
            [
                f"| Deletion AOPC ({label}) | {fdocs} | {v['deletion_aopc']:.4f} | {faith_src} |",
                f"| Random Deletion Baseline ({label}) | {fdocs} | "
                f"{v['random_deletion_aopc']:.4f} | {faith_src} |",
                f"| Faithfulness Gain ({label}) | {fdocs} | {v['deletion_aopc_gain']:+.4f} | "
                f"{faith_src} |",
                f"| Percent Faithful ({label}) | {fdocs} | {v['pct_faithful']:.1f}% | "
                f"{faith_src} |",
            ]
        )
    return "\n".join(lines)


def _phrasebank() -> tuple[dict[str, Any], dict[str, Any]]:
    """The PhraseBank split's metadata.json and splits.json."""
    directory = ROOT_DIR / "data" / "benchmarks" / "financial_phrasebank"
    return load_json(directory / "metadata.json"), load_json(directory / "splits.json")


def _split_rows() -> tuple[list[tuple[str, str, int, float]], int, int, int]:
    """(split key, label, sentences, share of the sentences used) per split, and totals."""
    metadata, splits = _phrasebank()
    counts = metadata["split_counts"]
    used = sum(counts.values())
    labels = (("train", "Train"), ("val", "Validation"), ("test", "Held-Out Test"))
    rows = [(key, label, counts[key], 100 * counts[key] / used) for key, label in labels]
    return rows, used, metadata["total_samples"], len(splits.get("removed_from_train", []))


def _removal_sentence() -> str:
    _, used, total, removed = _split_rows()
    return (
        f"{removed} train sentences that also appeared in validation or test were removed from "
        f"train (ADR-040), so the splits hold {used:,} of the subset's {total:,} sentences."
    )


def generate_split_md() -> str:
    """REPORT.md and MODEL_CARD.md: sentences per split, read from metadata.json."""
    rows, _, _, _ = _split_rows()
    lines = [f"- **{label} Split**: {n:,} sentences ({pct:.1f}%)" for _, label, n, pct in rows]
    return "\n".join([*lines, "", _removal_sentence()])


def generate_split_tex() -> str:
    """main.tex: sentences per split, read from metadata.json."""
    rows, _, _, _ = _split_rows()
    items = [
        f"    \\item \\textbf{{{label} Split}}: {n:,} sentences ({pct:.1f}\\%)"
        for _, label, n, pct in rows
    ]
    return "\n".join(["\\begin{itemize}", *items, "\\end{itemize}", _removal_sentence()])


def generate_training_splits() -> str:
    """TRAINING.md: the split files and what each is used for."""
    counts = {key: n for key, _, n, _ in _split_rows()[0]}
    base = "data/benchmarks/financial_phrasebank"
    return "\n".join(
        [
            f"   - `{base}/train.jsonl` ({counts['train']:,} sentences): Training only.",
            f"   - `{base}/val.jsonl` ({counts['val']:,} sentences): Checkpoint selection only.",
            f"   - `{base}/test.jsonl` ({counts['test']:,} sentences): Held-out benchmark test "
            "set. **Never touched during training or hyperparameter tuning**.",
        ]
    )


def _within_split_duplicates(split: str) -> list[list[int]]:
    """Groups of ids in one split file that share exactly the same text."""
    path = ROOT_DIR / "data" / "benchmarks" / "financial_phrasebank" / f"{split}.jsonl"
    by_text: dict[str, list[int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_text.setdefault(row["text"], []).append(row["id"])
    return [ids for ids in by_text.values() if len(ids) > 1]


def generate_data_card_splits() -> str:
    """DATA_CARD.md: split sizes, removed train copies and the near-duplicates that remain."""
    metadata, splits = _phrasebank()
    counts = metadata["split_counts"]
    names = {"train": "train", "val": "validation", "test": "test"}
    removed = "; ".join(
        f"id {r['id']} (copy of {names[r['duplicate_of']['split']]} id {r['duplicate_of']['id']})"
        for r in splits.get("removed_from_train", [])
    )
    near = splits.get("near_duplicates", {})

    def ids(key: str, split: str) -> str:
        return ", ".join(str(entry[split]) for entry in near.get(key, []))

    val_test = "; ".join(
        f"validation {entry['val']} and test {', '.join(map(str, entry['test']))}"
        for entry in near.get("val_test", [])
    )
    within = "; ".join(
        f"{names[split]} ids {' and '.join(map(str, group))}"
        for split in ("train", "val", "test")
        for group in _within_split_duplicates(split)
    )
    return "\n".join(
        [
            f"   - **Total Samples**: {metadata['total_samples']:,} sentences in the 100% "
            "agreement subset (`Sentences_AllAgree`) of Malo et al. (2014).",
            f"   - **Fixed Splits** (`seed=42`): Train ($N={counts['train']:,}$), Validation "
            f"($N={counts['val']:,}$), Test ($N={counts['test']:,}$). Split indices are archived "
            "in `splits.json`.",
            f"   - **Removed from train** (exact copies of evaluation sentences): {removed}.",
            f"   - **Near-duplicates, kept** (same text after this rule: "
            f"{splits.get('near_duplicate_rule', '')}; listed in `splits.json`): "
            f"{len(near.get('test_train', []))} test sentences match train sentences "
            f"(test ids {ids('test_train', 'test')}); "
            f"{len(near.get('val_train', []))} validation sentences match train sentences "
            f"(validation ids {ids('val_train', 'val')}); {val_test}.",
            f"   - **Exact duplicates within one split, kept**: {within or 'none'}.",
        ]
    )


def generate_data_card_sentfin() -> str:
    """DATA_CARD.md: the SEntFiN sets, what was left out or moved, and conflicting labels."""
    directory = ROOT_DIR / "data" / "benchmarks" / "sentfin"
    metadata = load_json(directory / "metadata.json")
    splits = load_json(directory / "splits.json")
    sets, counts = metadata["sets"], metadata["split_counts"]
    unparsed, moved = metadata["unparsed_ids"], splits["moved_to_test"]
    names = {"train": "train", "val": "validation", "test": "test"}

    def labels(name: str) -> str:
        by_label = sets[name]["labels"]
        listed = ", ".join(f"{by_label[k]:,} {k}" for k in ("positive", "neutral", "negative"))
        return f"{sets[name]['count']:,} headlines: {listed}"

    conflicts = "; ".join(
        " and ".join(f"{i} ({label})" for i, label in zip(c["ids"], c["labels"], strict=True))
        + f", both in {names[c['split']]}"
        for c in splits["conflicting_labels"]
    )
    return "\n".join(
        [
            f"   - **Rows**: {metadata['rows']:,} rows in `SEntFiN.csv`; {len(unparsed)} left out "
            f"because their labels do not parse (ids {', '.join(map(str, unparsed))}).",
            f"   - **`single`** (one company): {labels('single')}.",
            f"   - **Split of `single`** (`seed={metadata['seed']}`, within each label): Train "
            f"($N={counts['train']:,}$), Validation ($N={counts['val']:,}$), Test "
            f"($N={counts['test']:,}$).",
            f"   - **`agree`** (several companies, all with the same label; test only): "
            f"{labels('agree')}.",
            f"   - **`mixed`** (several companies whose labels differ; test only): "
            f"{sets['mixed']['count']:,} headlines, with no headline label. "
            f"{sets['mixed']['with_positive_and_negative']:,} have both a positive and a negative "
            "company.",
            f"   - **Near-duplicates** (same text after this rule: "
            f"{splits['near_duplicate_rule']}): {len(splits['near_duplicate_groups'])} groups in "
            "`single`, each kept on one side of the split; listed in `splits.json`.",
            f"   - **Moved to test**: {len(moved)} `single` headlines match one in `agree` or "
            f"`mixed` under the same rule (ids {', '.join(map(str, moved))}).",
            f"   - **Repeated titles**: {metadata['repeated_titles']} rows repeat the exact title "
            f"of an earlier row. {len(splits['conflicting_labels'])} titles appear in `single` "
            f"with two different labels, and both copies are kept: ids {conflicts}.",
            f"   - **Overlap with the Financial PhraseBank**: none under the same rule, checked "
            f"against the {metadata['phrasebank_sentences_checked']:,} sentences in its splits.",
        ]
    )


def _marker_pattern(marker_name: str, latex: bool) -> tuple[re.Pattern[str], str, str]:
    """The regex for a marker section, and its begin and end lines."""
    if latex:
        begin, end = f"% BEGIN:generated:{marker_name}", f"% END:generated:{marker_name}"
    else:
        begin, end = (
            f"<!-- BEGIN:generated:{marker_name} -->",
            f"<!-- END:generated:{marker_name} -->",
        )
    return re.compile(rf"{re.escape(begin)}\n(.*?)\n{re.escape(end)}", re.DOTALL), begin, end


def check_marker_sections(update: bool = False) -> list[str]:
    """Verify that all generated marker sections match their programmatic generator."""
    errors: list[str] = []

    report = DOCS_DIR / "report" / "REPORT.md"
    tex = DOCS_DIR / "report" / "main.tex"
    sections = [
        (README_FILE, "results", generate_readme_results),
        (DOCS_DIR / "MODEL_CARD.md", "model_card_results", generate_model_card_results),
        (DOCS_DIR / "TRAINING.md", "training_results", generate_training_results),
        (DOCS_DIR / "AUDIT.md", "audit_numbers", generate_audit_numbers),
        (report, "report_benchmark", generate_report_benchmark),
        (report, "report_faithfulness", generate_report_faithfulness),
        (report, "report_errors", generate_report_errors),
        (tex, "tex_benchmark_summary", generate_tex_benchmark_summary),
        (tex, "tex_faithfulness_summary", generate_tex_faithfulness_summary),
        (tex, "tex_error_findings", generate_tex_error_findings),
        (DOCS_DIR / "DATA_CARD.md", "data_card_splits", generate_data_card_splits),
        (DOCS_DIR / "DATA_CARD.md", "data_card_sentfin", generate_data_card_sentfin),
        (DOCS_DIR / "MODEL_CARD.md", "model_card_splits", generate_split_md),
        (DOCS_DIR / "TRAINING.md", "training_splits", generate_training_splits),
        (report, "report_splits", generate_split_md),
        (tex, "tex_splits", generate_split_tex),
    ]

    for target_file, marker_name, generator_fn in sections:
        if not target_file.exists():
            errors.append(f"{target_file.relative_to(ROOT_DIR)} not found")
            continue

        file_text = target_file.read_text(encoding="utf-8")
        marker_pattern, begin, end = _marker_pattern(marker_name, target_file.suffix == ".tex")
        match = marker_pattern.search(file_text)

        if not match:
            errors.append(
                f"{target_file.relative_to(ROOT_DIR)} does not contain {begin} marker section"
            )
            continue

        expected = generator_fn()
        actual = match.group(1).strip()

        if actual != expected.strip():
            if update:
                replacement = f"{begin}\n{expected}\n{end}"
                # A function replacement is inserted verbatim; a string would be parsed for
                # escapes and crash on LaTeX such as \mu ("bad escape \m").
                new_text = marker_pattern.sub(lambda _m, text=replacement: text, file_text)
                target_file.write_text(new_text, encoding="utf-8")
                rel_path = target_file.relative_to(ROOT_DIR)
                print(f"Updated {rel_path} generated {marker_name} marker section.")
            else:
                rel_path = target_file.relative_to(ROOT_DIR)
                errors.append(
                    f"{rel_path} '{marker_name}' section does not match generator. "
                    "Run 'python scripts/check_claims.py --update' to sync."
                )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Check claims and generated sections.")
    parser.add_argument("--update", action="store_true", help="Update generated marker sections.")
    args = parser.parse_args()

    all_errors: list[str] = []

    print("[1/4] Checking reports provenance...")
    prov_errors = check_reports_provenance()
    all_errors.extend(prov_errors)
    if not prov_errors:
        print("  ✓ All reports files have provenance.run_mode == 'real'")

    print("[2/4] Comparing the results the documents cite with reports/...")
    number_errors = check_model_numbers()
    all_errors.extend(number_errors)
    if not number_errors:
        print("  ✓ Every model with numbers in README, CHANGELOG and docs/ has them in reports/")

    print("[3/4] Checking for local home-directory paths...")
    path_errors = check_no_local_paths()
    all_errors.extend(path_errors)
    if not path_errors:
        print("  ✓ No /Users/, /home/ or C:\\Users paths in reports/ or docs/")

    print("[4/4] Checking generated marker sections...")
    marker_errors = check_marker_sections(update=args.update)
    all_errors.extend(marker_errors)
    if not marker_errors:
        print("  ✓ Generated marker sections are in sync with reports")

    if all_errors:
        print(f"\nFAILED with {len(all_errors)} error(s):")
        for err in all_errors:
            print(f"  - {err}")
        return 1

    print("\nAll claims and provenance checks PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
