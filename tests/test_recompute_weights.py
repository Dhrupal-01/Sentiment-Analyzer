"""scripts/recompute_weights.py: the run's word weights, recomputed and checked against it."""

import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import scripts.faithfulness as faithfulness
import scripts.recompute_weights as recompute_weights

from news_sentiment.evaluation.faithfulness_stats import summarize
from news_sentiment.explain.service import get_explainer
from news_sentiment.explain.target import TARGET_PREDICTED
from news_sentiment.models.base import SentimentModel
from tests.faithfulness_fakes import OTHER_EFFECTS, AdditiveModel

PHRASEBANK = [(1, "up gain firm today"), (2, "gain up now")]
SENTFIN = [(10, "up gain"), (11, "firm today up"), (12, "gain, firm and up")]


def _jsonl(path: Path, rows: list[tuple[int, str]]) -> Path:
    path.write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in rows))
    return path


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """A finished faithfulness run of the additive model, as scripts/faithfulness.py saves it."""
    paths = {
        "fpb": _jsonl(tmp_path / "fpb.jsonl", PHRASEBANK),
        "sf": _jsonl(tmp_path / "sf.jsonl", SENTFIN),
        "out": tmp_path / "reports",
        "explanations": tmp_path / "demo" / "explanations.json",
    }
    monkeypatch.setattr(faithfulness, "get_model", lambda name: AdditiveModel())
    monkeypatch.setattr(faithfulness, "list_models", lambda: ["additive"])
    monkeypatch.setattr(
        faithfulness, "summarize", partial(summarize, single_resamples=20, comparison_resamples=20)
    )
    argv = ["faithfulness.py", "--models", "additive", "--methods", "occlusion,shap"]
    argv += ["--sample-size", "0", "--beam-size", "2"]
    argv += ["--phrasebank-path", str(paths["fpb"]), "--sentfin-path", str(paths["sf"])]
    argv += ["--output-dir", str(paths["out"]), "--checkpoint-dir", str(tmp_path / "ckpt")]
    monkeypatch.setattr(sys, "argv", argv)
    assert faithfulness.main() == 0
    # The run's commit is this checkout's; whether src/ changed since is checked apart.
    monkeypatch.setattr(recompute_weights, "same_code", lambda commit: True)
    return paths


def _recompute(
    monkeypatch: pytest.MonkeyPatch, paths: dict[str, Path], model: SentimentModel, *extra: str
) -> int:
    monkeypatch.setattr(recompute_weights, "get_model", lambda name: model)
    argv = ["recompute_weights.py", "--models", "additive"]
    argv += ["--headlines-dir", str(paths["out"] / "headlines")]
    argv += ["--sentfin-path", str(paths["sf"]), "--output", str(paths["explanations"])]
    monkeypatch.setattr(sys, "argv", [*argv, *extra])
    return recompute_weights.main()


def _saved(paths: dict[str, Path]) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(paths["explanations"].read_text())
    return result


def test_the_weights_are_the_explainers_and_give_back_the_runs_scores(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Path]
) -> None:
    assert _recompute(monkeypatch, run, AdditiveModel(), "--check-headlines", "2") == 0

    saved = _saved(run)
    assert saved["passed"] is True
    result = saved["models"]["additive"]
    assert [r["id"] for r in result["records"]] == [i for i, _ in SENTFIN]
    for record, (_, text) in zip(result["records"], SENTFIN, strict=True):
        for method in ("occlusion", "shap"):
            expl = get_explainer(method).explain(text, AdditiveModel(), target=TARGET_PREDICTED)
            assert record["words"] == [a.token for a in expl.attributions]
            assert record["weights"][method] == pytest.approx([a.weight for a in expl.attributions])
            assert record["replay_gap"][method] == pytest.approx(0.0, abs=1e-12)
        assert record["label_matches_run"] is True
    assert result["check"]["headlines"] == [10, 11]
    assert result["check"]["largest_gap"] == pytest.approx(0.0, abs=1e-12)
    assert result["check"]["passed"] is True
    assert result["replay"]["headlines"] == 3
    assert result["replay"]["largest_gap"] == pytest.approx(0.0, abs=1e-12)
    assert result["replay"]["over_tolerance"] == 0
    assert result["methods"] == ["occlusion", "shap"]
    assert result["target"] == TARGET_PREDICTED


def test_weights_that_do_not_give_the_runs_scores_fail_the_check(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Path]
) -> None:
    """A model that ranks the words otherwise, under the same version, cannot pass."""
    other = AdditiveModel(effects=OTHER_EFFECTS)

    assert _recompute(monkeypatch, run, other) == 1

    saved = _saved(run)
    assert saved["passed"] is False
    result = saved["models"]["additive"]
    assert result["check"]["passed"] is False
    assert result["check"]["largest_gap"] > recompute_weights.CHECK_TOLERANCE
    assert result["replay"]["over_tolerance"] > 0


def test_the_check_uses_the_tolerance_it_is_given(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Path]
) -> None:
    other = AdditiveModel(effects=OTHER_EFFECTS)
    assert _recompute(monkeypatch, run, other, "--tolerance", "1") == 0
    assert _saved(run)["models"]["additive"]["check"]["passed"] is True


class Renamed(AdditiveModel):
    @property
    def version(self) -> str:
        return "2"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("weights", "but the run explained"),
        ("data", "is not the file the run read"),
        ("code", "has changed since the run's commit"),
    ],
)
def test_other_weights_data_or_code_are_refused(
    monkeypatch: pytest.MonkeyPatch,
    run: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    change: str,
    message: str,
) -> None:
    model: SentimentModel = Renamed() if change == "weights" else AdditiveModel()
    if change == "data":
        _jsonl(run["sf"], [*SENTFIN, (13, "up")])
    if change == "code":
        monkeypatch.setattr(recompute_weights, "same_code", lambda commit: False)

    assert _recompute(monkeypatch, run, model) == 1

    assert message in capsys.readouterr().err
    assert not run["explanations"].exists()


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def test_same_code_compares_the_code_with_the_runs_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = tmp_path / recompute_weights.CODE_PATH
    code.mkdir(parents=True)
    (code / "explain.py").write_text("WEIGHTS = 1\n")
    (tmp_path / "notes.md").write_text("notes\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "run")
    commit = _git(tmp_path, "rev-parse", "HEAD")
    monkeypatch.chdir(tmp_path)

    (tmp_path / "notes.md").write_text("changed outside the code\n")
    assert recompute_weights.same_code(commit) is True

    (code / "explain.py").write_text("WEIGHTS = 2\n")
    assert recompute_weights.same_code(commit) is False

    with pytest.raises(recompute_weights.SetupMismatch, match="could not compare"):
        recompute_weights.same_code("0" * 40)


def test_the_file_passes_the_provenance_check_of_every_report(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Path]
) -> None:
    import scripts.check_claims as check_claims

    run["explanations"] = run["out"] / "demo" / "explanations.json"
    assert _recompute(monkeypatch, run, AdditiveModel()) == 0
    monkeypatch.setattr(check_claims, "ROOT_DIR", run["out"].parent)
    monkeypatch.setattr(check_claims, "REPORTS_DIR", run["out"])

    assert check_claims.check_reports_provenance() == []
    provenance = _saved(run)["provenance"]
    assert provenance["model_id"] == "additive"
    assert provenance["model_revision"] == "1"
