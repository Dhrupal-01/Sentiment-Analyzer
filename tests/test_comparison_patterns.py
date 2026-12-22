"""Tests for the frozen rule that sorts figure comparisons by whether a word gives the direction.

The sentences below are fixtures written for these tests. They are not data and are never
reported as headlines.
"""

import json
import re
from pathlib import Path

import pytest
from scripts.comparison_patterns import main

from news_sentiment.evaluation import comparison_patterns as cp


@pytest.mark.parametrize(
    "text",
    [
        "Net profit was EUR 8 mn , compared with EUR 7 mn a year ago .",
        "The margin was $ 12.5 - bbl , compared to $ 11.0 - bbl in the prior year .",
        "Q2 PAT at Rs 450 crore vs Rs 400 crore",
        "Revenue Rs 3.2 lakh crore YoY against Rs 2.9 lakh crore",
        "Dividend of 1.20 eur for the year versus 1.10 eur for the previous year .",
    ],
)
def test_a_comparison_without_a_direction_word_is_number_only(text: str) -> None:
    assert cp.classify(text) == cp.NUMBER_ONLY


@pytest.mark.parametrize(
    "text",
    [
        "Net profit rose to EUR 8 mn from EUR 7 mn .",
        "Sales decreased to EUR 5.1 mn from EUR 5.4 mn in the corresponding period .",
        "Its net loss widened to EUR 2 mn from EUR 1 mn a year earlier .",
        "Net profit zooms 20% YoY to Rs 500 crore",
        "Q3 profit jumps to Rs 1,200 crore vs Rs 900 crore",
        "Revenue soars 35% QoQ to Rs 80 crore",
        "PAT slumps to Rs 40 crore from Rs 95 crore",
        "Margin tanks to 8% vs 14% last year",
    ],
)
def test_a_comparison_with_a_direction_word_is_direction_word(text: str) -> None:
    assert cp.classify(text) == cp.DIRECTION_WORD


def test_a_profit_against_a_loss_is_a_sign_contrast() -> None:
    text = "Operating loss was EUR 1 mn , compared with a profit of EUR 2 mn a year earlier ."
    assert cp.classify(text) == cp.SIGN_CONTRAST


@pytest.mark.parametrize(
    "text",
    [
        "The company signed a EUR 5 mn contract .",
        "Net sales were EUR 5 mn and operating profit EUR 1 mn .",
        "The service reads mail from up to 10 accounts .",
        "Profits fell sharply compared with last year .",
    ],
)
def test_a_sentence_without_two_figures_and_a_comparison_is_not_a_comparison(text: str) -> None:
    assert cp.classify(text) is None


def test_the_rule_names_no_sentence() -> None:
    """The word lists are words only: no number that could pick out one sentence by its id."""
    for words in cp.rule()["word_lists"].values():
        for word in words:
            assert not re.search(r"\d", word), word


def test_the_rule_carries_indian_headline_wording() -> None:
    lists = cp.rule()["word_lists"]
    for word in ("vs", "yoy", "qoq"):
        assert word in lists["comparison_markers"]
    for word in ("rs", "crore", "lakh"):
        assert word in lists["currencies"] + lists["units"]
    for word in ("jumps", "zooms", "soars", "slumps", "tanks"):
        assert word in lists["direction_words"]


NUMBER_ONLY_TEXT = "Net profit was EUR 8 mn , compared with EUR 7 mn a year ago ."
DIRECTION_TEXT = "Net profit rose to EUR 8 mn from EUR 7 mn ."
SIGN_TEXT = "Operating loss was EUR 1 mn , compared with a profit of EUR 2 mn a year earlier ."
OTHER_TEXT = "The company signed a EUR 5 mn contract ."


def _rows(groups: list[tuple[str, str, str]]) -> tuple[list[int], list[str], list[str], list[str]]:
    """Ids, texts, gold and predicted labels for (text, gold, predicted) rows."""
    ids = list(range(1, len(groups) + 1))
    return ids, [g[0] for g in groups], [g[1] for g in groups], [g[2] for g in groups]


def test_analyze_counts_groups_errors_and_swaps() -> None:
    ids, texts, gold, pred = _rows(
        [
            (NUMBER_ONLY_TEXT, "positive", "negative"),  # number-only error, a swap
            (NUMBER_ONLY_TEXT, "positive", "positive"),
            (DIRECTION_TEXT, "positive", "positive"),
            (DIRECTION_TEXT, "negative", "positive"),  # direction-word error, a swap
            (SIGN_TEXT, "negative", "negative"),
            (OTHER_TEXT, "neutral", "positive"),  # error outside any comparison
        ]
    )
    result = cp.analyze(ids, texts, gold, pred)

    assert result["sample_size"] == 6
    assert result["errors"]["total"] == 3
    assert result["errors"]["positive_negative_swaps"] == 2
    assert [e["item_id"] for e in result["errors"]["items"]] == [1, 4, 6]
    assert result["errors"]["outside_number_only"] == 2

    groups = result["groups"]
    assert groups[cp.NUMBER_ONLY]["count"] == 2
    assert groups[cp.NUMBER_ONLY]["errors"] == 1
    assert groups[cp.NUMBER_ONLY]["positive_negative_swaps"] == 1
    assert groups[cp.NUMBER_ONLY]["item_ids"] == [1, 2]
    assert groups[cp.NUMBER_ONLY]["error_ids"] == [1]
    assert groups[cp.DIRECTION_WORD]["count"] == 2
    assert groups[cp.DIRECTION_WORD]["error_ids"] == [4]
    assert groups[cp.SIGN_CONTRAST]["count"] == 1
    assert groups[cp.NOT_A_COMPARISON]["count"] == 1
    assert groups[cp.NOT_A_COMPARISON]["error_ids"] == [6]


def test_analyze_makes_no_claim_with_fewer_than_30_number_only_sentences() -> None:
    ids, texts, gold, pred = _rows(
        [(NUMBER_ONLY_TEXT, "positive", "negative")] * 29
        + [(DIRECTION_TEXT, "positive", "positive")] * 40
    )
    test = cp.analyze(ids, texts, gold, pred)["test"]

    assert test["claim_allowed"] is False
    assert test["difference"] is None
    assert test["ci_95"] is None
    assert "30" in test["reason"]


def test_analyze_gives_the_error_rate_difference_with_a_95_ci() -> None:
    # Number-only: 15 errors in 30. Direction word: 4 errors in 40.
    ids, texts, gold, pred = _rows(
        [(NUMBER_ONLY_TEXT, "positive", "negative")] * 15
        + [(NUMBER_ONLY_TEXT, "positive", "positive")] * 15
        + [(DIRECTION_TEXT, "positive", "negative")] * 4
        + [(DIRECTION_TEXT, "positive", "positive")] * 36
    )
    test = cp.analyze(ids, texts, gold, pred)["test"]

    assert test["claim_allowed"] is True
    assert test["difference"] == pytest.approx(0.5 - 0.1)
    low, high = test["ci_95"]
    assert low < test["difference"] < high
    assert low > 0 and high < 1
    assert test["resamples"] == 10_000 and test["seed"] == 42
    assert cp.analyze(ids, texts, gold, pred)["test"]["ci_95"] == [low, high]


def test_analyze_refuses_mismatched_inputs() -> None:
    with pytest.raises(ValueError):
        cp.analyze([1, 2], [NUMBER_ONLY_TEXT], ["positive"], ["positive"])


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    rows = [
        {"id": 7, "text": NUMBER_ONLY_TEXT, "label": "positive"},
        {"id": 8, "text": DIRECTION_TEXT, "label": "positive"},
        {"id": 9, "text": OTHER_TEXT, "label": "neutral"},
    ]
    dataset = tmp_path / "test.jsonl"
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    benchmark = tmp_path / "benchmark_results.json"
    entry = {
        "model_name": "fine_tuned",
        "model_version": "fine_tuned@sha256:abc",
        "item_ids": [7, 8, 9],
        "true_labels": ["positive", "positive", "neutral"],
        "predicted_labels": ["negative", "positive", "neutral"],
    }
    other = dict(entry, model_name="vader", predicted_labels=["positive"] * 3)
    benchmark.write_text(
        json.dumps({"provenance": {"run_mode": "real"}, "financial_phrasebank": [other, entry]}),
        encoding="utf-8",
    )
    return benchmark, dataset


def test_script_writes_the_counts_with_provenance(tmp_path: Path) -> None:
    benchmark, dataset = _write_inputs(tmp_path)
    output = tmp_path / "out" / "comparison_patterns.json"

    main(["--benchmark", str(benchmark), "--dataset", str(dataset), "--output", str(output)])

    report = json.loads(output.read_text(encoding="utf-8"))
    prov = report["provenance"]
    assert prov["run_mode"] == "real"
    assert prov["model_id"] == "fine_tuned"
    assert prov["model_revision"] == "fine_tuned@sha256:abc"
    for field in ("git_commit", "dataset", "dataset_sha256", "created_at"):
        assert prov[field]
    assert report["groups"][cp.NUMBER_ONLY]["error_ids"] == [7]
    assert report["errors"]["total"] == 1
    assert report["rule"] == cp.rule()
    assert str(tmp_path) not in output.read_text(encoding="utf-8")


def test_script_refuses_labels_that_differ_from_the_dataset(tmp_path: Path) -> None:
    benchmark, dataset = _write_inputs(tmp_path)
    data = json.loads(benchmark.read_text(encoding="utf-8"))
    data["financial_phrasebank"][1]["true_labels"][0] = "neutral"
    benchmark.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SystemExit):
        main(
            [
                "--benchmark",
                str(benchmark),
                "--dataset",
                str(dataset),
                "--output",
                str(tmp_path / "o.json"),
            ]
        )


def _write_sentfin(tmp_path: Path) -> Path:
    """The five SEntFiN files, holding ids and text only: no label to read."""
    texts = {
        "train": [(1, NUMBER_ONLY_TEXT), (2, DIRECTION_TEXT)],
        "val": [(3, OTHER_TEXT)],
        "test": [(4, NUMBER_ONLY_TEXT)],
        "agree": [(5, SIGN_TEXT)],
        "mixed": [(6, OTHER_TEXT), (7, NUMBER_ONLY_TEXT)],
    }
    for name, rows in texts.items():
        lines = [json.dumps({"id": i, "text": t}) + "\n" for i, t in rows]
        (tmp_path / f"{name}.jsonl").write_text("".join(lines), encoding="utf-8")
    return tmp_path


def test_counts_only_groups_every_sentfin_set_from_text_alone(tmp_path: Path) -> None:
    """The files hold no labels and there are no predictions, so it can only use the text."""
    data = _write_sentfin(tmp_path)
    output = tmp_path / "out" / "counts.json"

    main(["--counts-only", "--sentfin-dir", str(data), "--output", str(output)])

    report = json.loads(output.read_text(encoding="utf-8"))
    sets = report["sets"]
    assert list(sets) == ["train", "val", "test", "agree", "mixed"]
    assert sets["train"]["sample_size"] == 2
    assert sets["train"]["groups"][cp.NUMBER_ONLY] == {"count": 1, "item_ids": [1]}
    assert sets["train"]["groups"][cp.DIRECTION_WORD] == {"count": 1, "item_ids": [2]}
    assert sets["val"]["groups"][cp.NOT_A_COMPARISON] == {"count": 1, "item_ids": [3]}
    assert sets["agree"]["groups"][cp.SIGN_CONTRAST] == {"count": 1, "item_ids": [5]}
    assert sets["mixed"]["groups"][cp.NUMBER_ONLY] == {"count": 1, "item_ids": [7]}
    assert all(list(s["groups"]) == list(cp.GROUPS) for s in sets.values())


def test_counts_only_adds_up_the_single_headlines_the_test_will_use(tmp_path: Path) -> None:
    """ADR-045 uses all of "single": train, val and test, but not agree or mixed."""
    output = tmp_path / "counts.json"

    main(["--counts-only", "--sentfin-dir", str(_write_sentfin(tmp_path)), "--output", str(output)])

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["single_total"] == {
        "sample_size": 4,
        "counts": {
            cp.NUMBER_ONLY: 2,
            cp.DIRECTION_WORD: 1,
            cp.SIGN_CONTRAST: 0,
            cp.NOT_A_COMPARISON: 1,
        },
        "min_number_only": 30,
        "minimum_met": False,
    }


def test_counts_only_records_the_rule_and_that_no_model_was_used(tmp_path: Path) -> None:
    output = tmp_path / "counts.json"

    main(["--counts-only", "--sentfin-dir", str(_write_sentfin(tmp_path)), "--output", str(output)])

    text = output.read_text(encoding="utf-8")
    report = json.loads(text)
    prov = report["provenance"]
    assert prov["run_mode"] == "real"
    assert prov["model_id"] is None and prov["model_revision"] is None
    assert set(prov["dataset_sha256"]) == {"train", "val", "test", "agree", "mixed"}
    for field in ("git_commit", "dataset", "created_at"):
        assert prov[field]
    assert report["rule"] == cp.rule()
    assert str(tmp_path) not in text


def test_the_word_lists_are_the_ones_frozen_at_e52d413() -> None:
    """ADR-045 froze the rule. This report was written at that commit and holds its lists."""
    report = json.loads(Path("reports/error_analysis/comparison_patterns.json").read_text("utf-8"))

    assert report["provenance"]["git_commit"].startswith("e52d413")
    assert cp.rule() == report["rule"]
    assert cp.MIN_NUMBER_ONLY == report["test"]["min_number_only"] == 30


# --------------------------------------------------------------------------------------
# The ADR-045 test on all SEntFiN "single" headlines (Phase 2)
# --------------------------------------------------------------------------------------


def _write_single(tmp_path: Path) -> Path:
    """SEntFiN "single" split files with labels, as the test reads them."""
    splits = {
        "train": [(1, NUMBER_ONLY_TEXT, "positive"), (2, DIRECTION_TEXT, "positive")],
        "val": [(3, OTHER_TEXT, "neutral")],
        "test": [(4, NUMBER_ONLY_TEXT, "negative")],
    }
    directory = tmp_path / "sentfin"
    directory.mkdir()
    for name, rows in splits.items():
        lines = [json.dumps({"id": i, "text": t, "label": lab}) + "\n" for i, t, lab in rows]
        (directory / f"{name}.jsonl").write_text("".join(lines), encoding="utf-8")
    return directory


def _write_single_predictions(tmp_path: Path, model: str = "fine_tuned") -> Path:
    benchmark = tmp_path / "benchmark_results.json"
    entry = {
        "model_name": model,
        "model_version": "fine_tuned@sha256:abc",
        "item_ids": [1, 2, 3, 4],
        "true_labels": ["positive", "positive", "neutral", "negative"],
        "predicted_labels": ["negative", "positive", "neutral", "negative"],
    }
    data = {"provenance": {"run_mode": "real"}, "sentfin_single_all": entry}
    benchmark.write_text(json.dumps(data), encoding="utf-8")
    return benchmark


def test_sentfin_single_test_reads_every_single_split_and_records_the_frozen_rule(
    tmp_path: Path,
) -> None:
    directory = _write_single(tmp_path)
    benchmark = _write_single_predictions(tmp_path)
    output = tmp_path / "out" / "sentfin_comparison_patterns.json"

    main(
        ["--sentfin-single", "--benchmark", str(benchmark), "--sentfin-dir", str(directory)]
        + ["--output", str(output)]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["benchmark"] == "sentfin_single_all"
    assert report["rule_frozen_at"] == "e52d413"
    assert report["groups"][cp.NUMBER_ONLY]["count"] == 2
    assert report["groups"][cp.NUMBER_ONLY]["error_ids"] == [1]
    assert report["test"]["claim_allowed"] is False
    assert set(report["provenance"]["dataset_sha256"]) == {"train", "val", "test"}
    assert report["provenance"]["model_revision"] == "fine_tuned@sha256:abc"
    assert str(tmp_path) not in output.read_text(encoding="utf-8")


def test_sentfin_single_test_refuses_predictions_of_another_model(tmp_path: Path) -> None:
    """ADR-045 tests the model fine-tuned on the PhraseBank, which saw no SEntFiN headline."""
    directory = _write_single(tmp_path)
    benchmark = _write_single_predictions(tmp_path, model="fine_tuned_sentfin")

    with pytest.raises(SystemExit, match="fine_tuned_sentfin"):
        main(
            ["--sentfin-single", "--benchmark", str(benchmark), "--sentfin-dir", str(directory)]
            + ["--output", str(tmp_path / "o.json")]
        )
