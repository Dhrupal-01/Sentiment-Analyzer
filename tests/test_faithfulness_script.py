"""scripts/faithfulness.py: checkpoints per model and set, resume, and its three checks."""

import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import scripts.faithfulness as faithfulness

from news_sentiment.evaluation.faithfulness_stats import summarize
from news_sentiment.models.base import SentimentModel
from tests.faithfulness_fakes import AdditiveModel

PHRASEBANK = [(1, "up gain firm today"), (2, "gain up now"), (3, "firm and up")]
SENTFIN = [(10, "up gain"), (11, "firm today up")]
SF_KEY = "sentfin_single_test"


def _jsonl(path: Path, rows: list[tuple[int, str]]) -> Path:
    path.write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in rows))
    return path


@pytest.fixture
def data(tmp_path: Path) -> dict[str, Path]:
    return {
        "fpb": _jsonl(tmp_path / "fpb.jsonl", PHRASEBANK),
        "sf": _jsonl(tmp_path / "sf.jsonl", SENTFIN),
        "out": tmp_path / "reports",
        "ckpt": tmp_path / "ckpt",
    }


def _use(monkeypatch: pytest.MonkeyPatch, models: dict[str, SentimentModel]) -> None:
    def get_model(name: str) -> SentimentModel:
        if name not in models:
            raise RuntimeError("no weights")
        return models[name]

    monkeypatch.setattr(faithfulness, "get_model", get_model)
    monkeypatch.setattr(faithfulness, "list_models", lambda: [*models, "other"])
    # Fewer resamples than ADR-052's, to keep the tests fast; test_faithfulness_stats pins those
    monkeypatch.setattr(
        faithfulness, "summarize", partial(summarize, single_resamples=50, comparison_resamples=50)
    )


def _run(monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], *extra: str) -> int:
    argv = ["faithfulness.py", "--models", "additive", "--methods", "occlusion,shap"]
    argv += ["--sample-size", "0", "--beam-size", "2"]
    argv += ["--phrasebank-path", str(data["fpb"]), "--sentfin-path", str(data["sf"])]
    argv += ["--output-dir", str(data["out"]), "--checkpoint-dir", str(data["ckpt"])]
    monkeypatch.setattr(sys, "argv", [*argv, *extra])
    return faithfulness.main()


def _records(data: dict[str, Path], set_key: str) -> list[dict[str, Any]]:
    path = data["out"] / "headlines" / f"additive__{set_key}.json"
    records: list[dict[str, Any]] = json.loads(path.read_text())["records"]
    for r in records:
        r.pop("seconds")
    return records


def test_a_run_writes_one_file_per_model_and_set_and_a_summary(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path]
) -> None:
    _use(monkeypatch, {"additive": AdditiveModel()})

    assert _run(monkeypatch, data) == 0

    for set_key, rows in (
        ("financial_phrasebank_test", PHRASEBANK),
        ("sentfin_single_test", SENTFIN),
    ):
        saved = json.loads((data["out"] / "headlines" / f"additive__{set_key}.json").read_text())
        assert saved["provenance"]["run_mode"] == "real"
        assert saved["provenance"]["model_revision"] == "1"
        assert saved["complete"] is True
        assert [(r["id"], r["text"]) for r in saved["records"]] == rows
    summary = json.loads((data["out"] / "faithfulness_results.json").read_text())
    assert summary["provenance"]["run_mode"] == "real"
    assert summary["config"]["beam_size"] == 2
    assert summary["sets"]["financial_phrasebank_short"]["ids"] == [2, 3]
    assert summary["models"]["additive"]["sets"]["sentfin_single_test"]["n"] == 2
    assert summary["not_run"] == {"other": "not requested in this run"}


def test_a_lost_runtime_loses_only_the_headline_it_was_on(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path]
) -> None:
    """A Colab disconnect stops the run mid-set; the rerun starts where it stopped."""
    model = AdditiveModel(fail_on="gain up now")
    _use(monkeypatch, {"additive": model})

    with pytest.raises(RuntimeError, match="disconnected"):
        _run(monkeypatch, data)

    partial = json.loads((data["ckpt"] / "additive__financial_phrasebank_test.json").read_text())
    assert [r["id"] for r in partial["records"]] == [1]
    assert partial["complete"] is False
    assert not (data["out"] / "headlines").exists()  # nothing partial reaches reports/

    model.fail_on = None
    model.texts.clear()
    assert _run(monkeypatch, data) == 0
    assert "up gain firm today" not in model.texts  # headline 1 was not scored again
    resumed = _records(data, "financial_phrasebank_test")

    _use(monkeypatch, {"additive": AdditiveModel()})
    assert _run(monkeypatch, data, "--restart") == 0
    assert _records(data, "financial_phrasebank_test") == resumed


def test_a_finished_run_rerun_scores_nothing(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path]
) -> None:
    model = AdditiveModel()
    _use(monkeypatch, {"additive": model})
    assert _run(monkeypatch, data) == 0

    model.texts.clear()
    assert _run(monkeypatch, data) == 0

    assert model.texts == ["test"]  # only the load check


def test_a_checkpoint_from_another_setup_is_refused_unless_restarted(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Results computed with another beam are never mixed with new ones, unless restarted."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    assert _run(monkeypatch, data) == 0

    assert _run(monkeypatch, data, "--beam-size", "3") == 1
    assert "config.beam_size" in capsys.readouterr().err

    assert _run(monkeypatch, data, "--beam-size", "3", "--restart") == 0
    summary = json.loads((data["out"] / "faithfulness_results.json").read_text())
    assert summary["config"]["beam_size"] == 3


class _RetrainedModel(AdditiveModel):
    @property
    def version(self) -> str:
        return "retrained"


@pytest.mark.parametrize("change", ["git_commit", "libraries.torch", "dataset_sha256", "model"])
def test_a_checkpoint_from_another_commit_library_dataset_or_model_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    data: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    change: str,
) -> None:
    """The notebook resumes from Drive: a checkpoint made by other code, libraries, data or
    weights must be refused, each of them on its own."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    assert _run(monkeypatch, data) == 0
    capsys.readouterr()

    if change == "git_commit":
        monkeypatch.setattr(faithfulness, "get_git_commit", lambda: "0" * 40)
    elif change == "libraries.torch":
        versions = faithfulness.library_versions()
        monkeypatch.setattr(faithfulness, "library_versions", lambda: {**versions, "torch": "0"})
    elif change == "dataset_sha256":
        _jsonl(data["sf"], [*SENTFIN[:-1], (SENTFIN[-1][0], "firm today down")])
    else:
        _use(monkeypatch, {"additive": _RetrainedModel()})

    assert _run(monkeypatch, data) == 1
    err = capsys.readouterr().err
    assert "was made with another setup" in err
    assert ("model_version" if change == "model" else change) in err


def test_a_model_that_can_only_approximate_a_method_is_not_run(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Integrated Gradients needs a Hugging Face model; on the fake it would fall back to an
    approximation, so the model is not run. With no model left, nothing is written: an empty
    summary must never replace a real one."""
    _use(monkeypatch, {"additive": AdditiveModel()})

    assert _run(monkeypatch, data, "--methods", "occlusion,integrated_gradients") == 1

    assert "approximation" in capsys.readouterr().err
    assert not data["out"].exists()


def test_the_reason_a_model_was_not_run_is_recorded(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path]
) -> None:
    _use(monkeypatch, {"additive": AdditiveModel(), "b": AdditiveModel()})
    real_check = faithfulness.check_methods

    def check(text: str, model: SentimentModel, *args: Any) -> str | None:
        return (
            "shap is only an approximation here" if model is b else real_check(text, model, *args)
        )

    b = faithfulness.get_model("b")
    monkeypatch.setattr(faithfulness, "check_methods", check)

    assert _run(monkeypatch, data, "--models", "additive,b") == 0

    summary = json.loads((data["out"] / "faithfulness_results.json").read_text())
    assert list(summary["models"]) == ["additive"]
    assert summary["not_run"]["b"] == "shap is only an approximation here"


def test_a_model_that_fails_to_load_is_recorded_not_run(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path]
) -> None:
    _use(monkeypatch, {"additive": AdditiveModel()})

    assert _run(monkeypatch, data, "--models", "additive,missing") == 0

    summary = json.loads((data["out"] / "faithfulness_results.json").read_text())
    assert list(summary["models"]) == ["additive"]
    assert summary["not_run"]["missing"] == "Could not load: no weights"


def test_a_model_the_caller_rules_out_is_not_loaded_and_keeps_its_reason(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], tmp_path: Path
) -> None:
    """The notebook removes weights that are not the ones a model's results came from; the
    run records why, instead of the registry's "checkpoint not found"."""
    loaded: list[str] = []
    _use(monkeypatch, {"additive": AdditiveModel(), "b": AdditiveModel()})
    real_get = faithfulness.get_model

    def get_model(name: str) -> SentimentModel:
        loaded.append(name)
        return real_get(name)

    monkeypatch.setattr(faithfulness, "get_model", get_model)
    reasons = tmp_path / "not_run.json"
    reasons.write_text(json.dumps({"b": "its weights are not the ones its results came from"}))

    assert _run(monkeypatch, data, "--models", "additive,b", "--not-run", str(reasons)) == 0

    summary = json.loads((data["out"] / "faithfulness_results.json").read_text())
    assert list(summary["models"]) == ["additive"]
    assert summary["not_run"]["b"] == "its weights are not the ones its results came from"
    assert "b" not in loaded


def test_a_failed_write_keeps_the_old_file(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    faithfulness.write_json_atomic(path, {"a": 1})

    with pytest.raises(TypeError):
        faithfulness.write_json_atomic(path, {"a": {1, 2}})  # a set is not JSON

    assert json.loads(path.read_text()) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_compare_that_checks_nothing_fails(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """No model of the saved run loads, so nothing is compared: that is not a match."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    assert _run(monkeypatch, data) == 0
    _use(monkeypatch, {})

    assert _run(monkeypatch, data, "--compare-to", str(data["out"])) == 1
    assert "no headline was compared" in capsys.readouterr().err


def test_compare_reruns_the_first_headlines_and_finds_a_changed_value(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], tmp_path: Path
) -> None:
    _use(monkeypatch, {"additive": AdditiveModel()})
    assert _run(monkeypatch, data) == 0
    report = tmp_path / "compare.json"
    args = ["--compare-to", str(data["out"]), "--limit-per-set", "2", "--tolerance", "1e-9"]

    assert _run(monkeypatch, data, *args, "--compare-output", str(report)) == 0
    assert json.loads(report.read_text())["mismatches"] == []

    path = data["out"] / "headlines" / "additive__sentfin_single_test.json"
    saved = json.loads(path.read_text())
    saved["records"][1]["methods"]["shap"]["comprehensiveness_aopc"] += 0.5
    path.write_text(json.dumps(saved))

    assert _run(monkeypatch, data, *args, "--compare-output", str(report)) == 1
    mismatches = json.loads(report.read_text())["mismatches"]
    assert [(m["set"], m["id"], m["field"]) for m in mismatches] == [
        ("sentfin_single_test", 11, "methods.shap.comprehensiveness_aopc")
    ]


def test_the_runtime_estimate_times_validation_headlines_and_writes_nothing_to_reports(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], tmp_path: Path
) -> None:
    """The test headlines are never timed (ADR-061): the validation files have ids of their
    own, and only those may appear among the timed headlines."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    out = tmp_path / "estimate.json"
    fpb_val = _jsonl(tmp_path / "fpb_val.jsonl", [(101, "up gain"), (102, "firm up now")])
    sf_val = _jsonl(tmp_path / "sf_val.jsonl", [(110, "gain firm"), (111, "up today")])
    val = ["--val-phrasebank-path", str(fpb_val), "--val-sentfin-path", str(sf_val)]

    assert (
        _run(monkeypatch, data, "--estimate-runtime", str(out), "--limit-per-set", "2", *val) == 0
    )

    estimate = json.loads(out.read_text())
    timed = estimate["models"]["additive"]["timed"]
    assert len(timed) == 4  # 2 per set
    assert sorted(t["id"] for t in timed) == [101, 102, 110, 111]
    assert estimate["is_estimate"] is True
    assert set(estimate["models"]["additive"]["estimated_seconds"]) == {
        "full",
        "sample",
    }
    assert not data["out"].exists()
    assert not data["ckpt"].exists()


def test_the_beam_check_compares_each_beam_size_with_the_exact_search(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], tmp_path: Path
) -> None:
    _use(monkeypatch, {"additive": AdditiveModel()})
    out = tmp_path / "beam.json"
    val = ["--val-phrasebank-path", str(data["fpb"]), "--val-sentfin-path", str(data["sf"])]

    args = ["--beam-check", str(out), "--beam-sizes", "1,2", *val]
    assert _run(monkeypatch, data, *args) == 0

    check = json.loads(out.read_text())["models"]["additive"]
    assert set(check["by_beam_size"]) == {"1", "2"}
    assert check["headlines"] == 5
    # An additive game's bounds are found by any beam: greedy is optimal when words act alone
    assert check["by_beam_size"]["1"]["max_gap"] == pytest.approx(0.0, abs=1e-12)
    assert not data["out"].exists()


def test_the_beam_check_compares_long_headlines_with_the_widest_beam(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], tmp_path: Path
) -> None:
    """The exact search cannot run on long headlines, so there each beam is compared with
    the widest one, as Edin et al. widen the beam until the bounds stop changing."""
    long_text = " ".join(["up", "gain", "firm"] + [f"w{i}" for i in range(9)])  # 12 words
    fpb = _jsonl(tmp_path / "val_fpb.jsonl", [(1, long_text), (2, "up gain")])
    _use(monkeypatch, {"additive": AdditiveModel()})
    out = tmp_path / "beam.json"
    val = ["--val-phrasebank-path", str(fpb), "--val-sentfin-path", str(data["sf"])]

    assert _run(monkeypatch, data, "--beam-check", str(out), "--beam-sizes", "1,2", *val) == 0

    check = json.loads(out.read_text())["models"]["additive"]
    assert check["headlines"] == 3  # the short ones, checked against the exact search
    assert check["long_headlines"] == 1
    assert set(check["long_by_beam_size"]) == {"1"}  # each size below the widest
    assert check["long_by_beam_size"]["1"]["max_gap"] == pytest.approx(0.0, abs=1e-12)
    assert check["long_records"][0]["id"] == 1


def test_records_of_validation_headlines_name_their_validation_split(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], tmp_path: Path
) -> None:
    """The beam check and the runtime estimate run on validation headlines, so each record
    names the validation split it came from, as their provenance does, and never a test set."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    fpb_val = _jsonl(tmp_path / "fpb_val.jsonl", [(101, "up gain"), (102, "firm up now")])
    sf_val = _jsonl(tmp_path / "sf_val.jsonl", [(110, "gain firm"), (111, "up today")])
    val = ["--val-phrasebank-path", str(fpb_val), "--val-sentfin-path", str(sf_val)]
    beam, estimate = tmp_path / "beam.json", tmp_path / "estimate.json"

    assert _run(monkeypatch, data, "--beam-check", str(beam), "--beam-sizes", "1,2", *val) == 0
    assert _run(monkeypatch, data, "--estimate-runtime", str(estimate), *val) == 0

    splits = {
        101: "financial_phrasebank_val",
        102: "financial_phrasebank_val",
        110: "sentfin_single_val",
        111: "sentfin_single_val",
    }
    records = json.loads(beam.read_text())["models"]["additive"]["records"]
    timed = json.loads(estimate.read_text())["models"]["additive"]["timed"]
    assert {r["id"]: r["set"] for r in records} == splits
    assert {t["id"]: t["set"] for t in timed} == splits


def test_the_estimate_scales_by_the_square_of_the_word_count() -> None:
    from news_sentiment.evaluation.faithfulness import estimate_seconds

    # 4 s for a headline of 2 words is 1 s per squared word: 1 + 9 for words of 1 and 3
    assert estimate_seconds([(2, 4.0)], [1, 3]) == pytest.approx(10.0)


def test_a_new_run_leaves_no_file_of_an_earlier_run_in_reports(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path]
) -> None:
    """reports/ holds one run: a model that did not run this time keeps no old files there."""
    _use(monkeypatch, {"additive": AdditiveModel(), "b": AdditiveModel()})
    assert _run(monkeypatch, data, "--models", "additive,b") == 0
    assert len(list((data["out"] / "headlines").iterdir())) == 4

    assert _run(monkeypatch, data, "--models", "additive") == 0

    names = sorted(p.name for p in (data["out"] / "headlines").iterdir())
    assert names == [
        "additive__financial_phrasebank_test.json",
        "additive__sentfin_single_test.json",
    ]


def test_a_run_removes_the_report_of_the_old_deletion_gain_run(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path]
) -> None:
    """The old script's report, with its "Faithful (%)" column, is no longer written, so the
    run removes it rather than leave its numbers in reports/ (ADR-062). Other files stay."""
    data["out"].mkdir(parents=True)
    old_report = data["out"] / "explainability_report.md"
    old_report.write_text("| `vader` | `occlusion` | Faithful (%) |\n", encoding="utf-8")
    kept = data["out"] / "beam_check_val.json"
    kept.write_text("{}", encoding="utf-8")
    _use(monkeypatch, {"additive": AdditiveModel()})

    assert _run(monkeypatch, data) == 0

    assert not old_report.exists()
    assert kept.exists()


def test_the_summary_holds_the_results_and_they_can_be_recomputed_from_reports(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path]
) -> None:
    """The results come from the headline files alone, so anyone can recompute them."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    assert _run(monkeypatch, data) == 0
    path = data["out"] / "faithfulness_results.json"
    first = json.loads(path.read_text())
    assert {c["id"] for c in first["results"]["comparisons"] if c["kind"] == "main"} == {
        f"main_{i}" for i in range(1, 7)
    }

    _use(monkeypatch, {})  # no model can load: none is needed
    assert _run(monkeypatch, data, "--summarize-only") == 0

    again = json.loads(path.read_text())
    assert again["results"] == first["results"]
    assert again["provenance"]["results_git_commit"] == first["provenance"]["git_commit"]


def test_the_run_records_the_worked_example_for_the_docs(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path]
) -> None:
    """fine_tuned on the shortest SEntFiN headline: its numbers reach the docs from reports/."""
    _use(monkeypatch, {"fine_tuned": AdditiveModel()})

    assert _run(monkeypatch, data, "--models", "fine_tuned") == 0

    summary = json.loads((data["out"] / "faithfulness_results.json").read_text())
    example = summary["worked_example"]
    assert (example["model"], example["set"], example["id"]) == ("fine_tuned", SF_KEY, 10)
    assert example["text"] == "up gain" and example["method"] == "occlusion"
    saved = json.loads((data["out"] / "headlines" / f"fine_tuned__{SF_KEY}.json").read_text())
    record = next(r for r in saved["records"] if r["id"] == 10)
    assert example["normalized"] == record["methods"]["occlusion"]["comprehensiveness"]


def _estimate_file(
    tmp_path: Path,
    hours: float,
    device: str = "cuda (Tesla T4)",
    beam_size: int = 2,
    exact_bounds_words: int | None = 12,
) -> Path:
    """An estimate as --estimate-runtime writes it; the seconds are set by the test."""
    path = tmp_path / "estimate.json"
    seconds = hours * 3600
    config: dict[str, Any] = {
        "methods": ["occlusion", "shap"],
        "beam_size": beam_size,
        "exact_max_words": 10,
        "target": "predicted",
        "planned_sample_size": 200,
    }
    if exact_bounds_words is not None:
        config["exact_bounds_words"] = exact_bounds_words
    path.write_text(
        json.dumps(
            {
                "provenance": {"run_mode": "real", "git_commit": "x"},
                "is_estimate": True,
                "device": device,
                "config": config,
                "models": {
                    "additive": {
                        "estimated_seconds": {
                            "full": {"total": seconds},
                            "sample": {"total": seconds / 4},
                        }
                    }
                },
            }
        )
    )
    return path


@pytest.mark.parametrize(("hours", "sample_size"), [(2.9, 0), (3.0, 0), (3.1, 200)])
def test_auto_runs_every_headline_unless_a_t4_would_need_over_three_hours(
    monkeypatch: pytest.MonkeyPatch,
    data: dict[str, Path],
    tmp_path: Path,
    hours: float,
    sample_size: int,
) -> None:
    """The owner's rule: a fixed sample of 200 per set if the full run is over 3 h on a T4."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    estimate = _estimate_file(tmp_path, hours)

    assert _run(monkeypatch, data, "--sample-size", "auto", "--from-estimate", str(estimate)) == 0

    summary = json.loads((data["out"] / "faithfulness_results.json").read_text())
    assert summary["config"]["sample_size"] == sample_size
    rule = summary["config"]["sample_rule"]
    assert rule["estimated_hours_full"] == pytest.approx(hours)
    assert rule["limit_hours"] == 3
    assert rule["device"] == "cuda (Tesla T4)"
    copied = json.loads((data["out"] / "runtime_estimate.json").read_text())
    assert copied == json.loads(estimate.read_text())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"device": "cuda (NVIDIA L4)"}, "T4"),
        ({"beam_size": 5}, "beam_size"),
        # timed before ADR-063, without the exact search on headlines of 11 and 12 words
        ({"exact_bounds_words": None}, "exact_bounds_words"),
    ],
)
def test_auto_refuses_an_estimate_it_cannot_apply_the_rule_to(
    monkeypatch: pytest.MonkeyPatch,
    data: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any],
    message: str,
) -> None:
    """The rule is stated for a T4 and for this run's setup; nothing is guessed otherwise."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    estimate = _estimate_file(tmp_path, 1.0, **change)

    assert _run(monkeypatch, data, "--sample-size", "auto", "--from-estimate", str(estimate)) == 1

    assert message in capsys.readouterr().err
    assert not data["out"].exists()


def test_auto_refuses_an_estimate_without_a_model_of_the_run(
    monkeypatch: pytest.MonkeyPatch,
    data: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _use(monkeypatch, {"additive": AdditiveModel(), "b": AdditiveModel()})
    estimate = _estimate_file(tmp_path, 1.0)

    args = ["--models", "additive,b", "--sample-size", "auto", "--from-estimate", str(estimate)]
    assert _run(monkeypatch, data, *args) == 1

    assert "'b'" in capsys.readouterr().err


def test_the_runtime_estimate_carries_provenance(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], tmp_path: Path
) -> None:
    """It is copied into reports/ by an auto run, so it needs provenance like every report."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    out = tmp_path / "estimate.json"
    val = ["--val-phrasebank-path", str(data["fpb"]), "--val-sentfin-path", str(data["sf"])]
    args = ["--estimate-runtime", str(out), "--limit-per-set", "1", *val]

    assert _run(monkeypatch, data, *args) == 0

    provenance = json.loads(out.read_text())["provenance"]
    assert provenance["run_mode"] == "real"
    assert provenance["model_id"] == "additive" and provenance["model_revision"] == "1"
    assert provenance["dataset"] == "financial_phrasebank_val,sentfin_single_val"
    for field in ("git_commit", "dataset_sha256", "created_at"):
        assert provenance[field]


def test_a_run_uses_the_rule_of_adr_061_unless_told_otherwise(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Without --sample-size the run applies the rule, so with no estimate it refuses, rather
    than quietly run the sample of 200."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    argv = ["faithfulness.py", "--models", "additive", "--methods", "occlusion,shap"]
    argv += ["--phrasebank-path", str(data["fpb"]), "--sentfin-path", str(data["sf"])]
    argv += ["--output-dir", str(data["out"]), "--checkpoint-dir", str(data["ckpt"])]
    monkeypatch.setattr(sys, "argv", argv)

    assert faithfulness.parse_args().sample_size == "auto"
    assert faithfulness.main() == 1
    assert "--from-estimate" in capsys.readouterr().err
    assert not data["out"].exists()


def test_auto_refuses_a_missing_estimate_with_a_message(
    monkeypatch: pytest.MonkeyPatch,
    data: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _use(monkeypatch, {"additive": AdditiveModel()})
    missing = tmp_path / "no_estimate.json"

    assert _run(monkeypatch, data, "--sample-size", "auto", "--from-estimate", str(missing)) == 1

    assert "--estimate-runtime" in capsys.readouterr().err
    assert not data["out"].exists()


def test_the_default_beam_is_the_one_adr_063_chose(monkeypatch: pytest.MonkeyPatch) -> None:
    from news_sentiment.evaluation.faithfulness import BEAM_SIZE

    monkeypatch.setattr(sys, "argv", ["faithfulness.py"])

    assert faithfulness.parse_args().beam_size == BEAM_SIZE == 10


def test_compare_reruns_with_the_saved_limit_of_exact_bounds(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], tmp_path: Path
) -> None:
    """A run saved with exact bounds on 2 words or fewer is rerun so, not with the default:
    its headlines of 3 and 4 words then get beam bounds, unlike the records saved here."""
    _use(monkeypatch, {"additive": AdditiveModel()})
    assert _run(monkeypatch, data) == 0
    path = data["out"] / "faithfulness_results.json"
    summary = json.loads(path.read_text())
    summary["config"].update({"exact_bounds_words": 2, "exact_max_words": 2})
    path.write_text(json.dumps(summary))
    report = tmp_path / "compare.json"
    args = ["--compare-to", str(data["out"]), "--limit-per-set", "2", "--tolerance", "1e-9"]

    assert _run(monkeypatch, data, *args, "--compare-output", str(report)) == 1

    fields = {m["field"] for m in json.loads(report.read_text())["mismatches"]}
    assert "bounds.source" in fields


def test_the_beam_check_carries_provenance_so_reports_can_hold_it(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, Path], tmp_path: Path
) -> None:
    """The notebook writes it to reports/ for ADR-063, whose check needs provenance there."""
    import scripts.check_claims as check_claims

    _use(monkeypatch, {"additive": AdditiveModel()})
    reports = tmp_path / "reports_dir"
    out = reports / "explainability" / "beam_check_val.json"
    val = ["--val-phrasebank-path", str(data["fpb"]), "--val-sentfin-path", str(data["sf"])]

    assert _run(monkeypatch, data, "--beam-check", str(out), "--beam-sizes", "1,2", *val) == 0

    provenance = json.loads(out.read_text())["provenance"]
    assert provenance["model_id"] == "additive" and provenance["model_revision"] == "1"
    assert provenance["dataset"] == "financial_phrasebank_val,sentfin_single_val"
    assert provenance["dataset_sha256"] == ",".join(
        faithfulness.get_file_sha256(p) for p in (data["fpb"], data["sf"])
    )
    monkeypatch.setattr(check_claims, "REPORTS_DIR", reports)
    assert check_claims.check_reports_provenance() == []
