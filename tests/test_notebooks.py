"""The experiment notebooks must run the merged code on main and record which commit."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

NOTEBOOKS = sorted(Path("notebooks").glob("*.ipynb"))


def _code(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebooks_found() -> None:
    assert len(NOTEBOOKS) == 4


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_runs_main_branch(nb_path: Path) -> None:
    code = _code(nb_path)
    assert "feat/fix" not in code
    assert "git clone -b main " in code
    assert "git checkout main" in code


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_prints_commit_hash(nb_path: Path) -> None:
    assert "git rev-parse HEAD" in _code(nb_path)


FINETUNE = Path("notebooks/02_finetune.ipynb")


def _text(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"])


def test_finetune_notebook_installs_trains_and_evaluates_every_model() -> None:
    """Every model except those trained on SEntFiN, which notebook 04 evaluates."""
    from news_sentiment.models.catalog import MODEL_ORDER, SENTFIN_TRAINED

    code = _code(FINETUNE)
    evaluate = next(line for line in code.splitlines() if "scripts/evaluate.py" in line)

    assert 'pip install -q -e ".[ml,explain]"' in code
    assert "scripts/train.py --config configs/train.yaml" in code
    expected = set(MODEL_ORDER) - SENTFIN_TRAINED
    assert set(evaluate.split("--models ")[1].split()[0].split(",")) == expected
    assert code.index("scripts/train.py") < code.index("scripts/evaluate.py")
    assert code.index("scripts/evaluate.py") < code.index("scripts/report_figures.py")
    assert code.index("scripts/report_figures.py") < code.index("scripts/check_claims.py --update")
    assert "reports/training" in code


def test_finetune_notebook_uploads_only_with_a_token_and_a_repo_id() -> None:
    code = _code(FINETUNE)

    assert 'os.environ["HF_REPO_ID"]' in code
    assert 'os.environ["HF_TOKEN"]' in code
    flag = next(line for line in code.splitlines() if line.startswith("push_flag"))
    assert "HF_TOKEN" in flag and "HF_REPO_ID" in flag
    assert "distilroberta-financial-sentiment" not in _text(FINETUNE)
    assert "non-commercial" in _text(FINETUNE).lower()


def test_finetune_notebook_types_no_split_size_or_timing() -> None:
    text = _text(FINETUNE)

    for typed in ("1,584", "1584", "1,582", "338 sentences", "342 sentences", "minutes"):
        assert typed not in text


SENTFIN = Path("notebooks/04_finetune_sentfin.ipynb")


def test_sentfin_notebook_trains_with_its_own_config_and_evaluates_every_model() -> None:
    from news_sentiment.models.catalog import MODEL_ORDER

    code = _code(SENTFIN)
    evaluate = next(line for line in code.splitlines() if "scripts/evaluate.py" in line)

    assert 'pip install -q -e ".[ml,explain]"' in code
    assert "scripts/train.py --config configs/train_sentfin.yaml" in code
    assert "--config configs/train.yaml" not in code
    assert set(evaluate.split("--models ")[1].split()[0].split(",")) == set(MODEL_ORDER)
    assert 'os.environ["FINE_TUNED_SENTFIN_MODEL_PATH"] = "models/fine_tuned_sentfin/best"' in code
    assert code.index("scripts/train.py") < code.index("scripts/evaluate.py")
    assert code.index("scripts/evaluate.py") < code.index("scripts/report_figures.py")
    assert code.index("scripts/report_figures.py") < code.index("scripts/check_claims.py --update")
    assert "reports/training_sentfin" in code


def test_sentfin_notebook_uploads_only_to_its_own_repo() -> None:
    """Never to the PhraseBank model's repository, which it stops on before training."""
    code = _code(SENTFIN)
    flag = next(line for line in code.splitlines() if line.startswith("push_flag"))

    assert "HF_TOKEN" in flag and "HF_SENTFIN_REPO_ID" in flag
    assert "HF_REPO_ID" not in flag.replace("HF_SENTFIN_REPO_ID", "")
    assert "sentfin_repo == phrasebank_repo" in code
    assert code.index("sentfin_repo == phrasebank_repo") < code.index("scripts/train.py")


def test_sentfin_notebook_evaluates_the_phrasebank_model_only_with_its_own_weights() -> None:
    """Weights whose hash is not the one the PhraseBank results came from are removed."""
    code = _code(SENTFIN)

    assert 'os.environ["FINE_TUNED_MODEL_PATH"] = "models/fine_tuned/best"' in code
    assert '["best_checkpoint_sha256"]' in code
    assert code.index("best_checkpoint_sha256") < code.index("scripts/evaluate.py")


def test_sentfin_notebook_states_the_licence_and_downloads_its_own_zips() -> None:
    text, code = _text(SENTFIN), _code(SENTFIN)

    assert "Apache-2.0" in text
    assert "The Economic Times" in text
    assert "finetune_sentfin_results.zip" in code
    assert "zip -qr finetune_sentfin_weights.zip models/fine_tuned_sentfin/best" in code


def test_sentfin_notebook_types_no_split_size_timing_or_result() -> None:
    import json

    counts = json.loads(Path("data/benchmarks/sentfin/metadata.json").read_text())["split_counts"]
    text = _text(SENTFIN)

    for n in counts.values():
        assert f"{n:,}" not in text and str(n) not in text
    assert "minutes" not in text


FAITHFULNESS = Path("notebooks/03_faithfulness.ipynb")


def _cell(nb_path: Path, marker: str) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    (source,) = ["".join(c["source"]) for c in nb["cells"] if marker in "".join(c["source"])]
    return source


def test_faithfulness_notebook_runs_the_four_models_with_the_rules_of_adr_061_and_063() -> None:
    """The beam check and the runtime estimate (on validation headlines), then the run, with
    the sample size the rule of ADR-061 chooses, then the docs."""
    from scripts.faithfulness import DEFAULT_METHODS, DEFAULT_MODELS

    code = _code(FAITHFULNESS)
    run = next(line for line in code.splitlines() if "--sample-size" in line)

    assert 'pip install -q -e ".[ml,explain]"' in code
    assert set(run.split("--models ")[1].split()[0].split(",")) == set(DEFAULT_MODELS.split(","))
    assert set(run.split("--methods ")[1].split()[0].split(",")) == set(DEFAULT_METHODS.split(","))
    assert "--sample-size auto --from-estimate {estimate}" in run
    assert "--checkpoint-dir {checkpoints}" in run
    order = [
        "scripts/faithfulness.py --beam-check",
        'reports/explainability/beam_check_val.json"',
        "scripts/faithfulness.py --estimate-runtime",
        "--sample-size auto",
        "scripts/report_figures.py",
        "scripts/check_claims.py --update",
    ]
    assert [code.index(step) for step in order] == sorted(code.index(step) for step in order)
    assert code.rstrip().count("scripts/check_claims.py") >= 2
    assert '"T4" in gpu' in code  # the rule is stated for a T4


def test_faithfulness_notebook_keeps_its_progress_in_drive_and_skips_finished_steps() -> None:
    """A Colab disconnect loses nothing: the checkpoints, the estimate and the beam check are
    kept in Drive, and a rerun resumes from them."""
    code = _code(FAITHFULNESS)

    assert 'drive.mount("/content/drive")' in code
    assert 'checkpoints = work / "checkpoints"' in code
    assert 'estimate = work / "runtime_estimate.json"' in code
    assert 'beam_check = work / "beam_check_val.json"' in code
    assert "if beam_check.exists():" in code and "if estimate.exists():" in code
    assert "--restart" not in code


def test_faithfulness_notebook_stops_at_the_first_failed_command(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every script runs through run(), which raises on a failure, so a failed step never
    leaves an old or partial file to be read, checked and zipped as the result."""
    code = _code(FAITHFULNESS)
    namespace: dict[str, Any] = {}
    exec(_cell(FAITHFULNESS, "def run("), namespace)

    namespace["run"]("echo the output is shown")
    assert "the output is shown" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="exit code 3"):
        namespace["run"]("exit 3")
    assert "!python" not in code and "!zip" not in code and "!pip" not in code
    assert "!git" not in code and "%cd" not in code  # a failed clone or pull stops the run
    for git in ("git clone -b main ", "git checkout main", "git pull --ff-only origin main"):
        line = next(line for line in code.splitlines() if git in line)
        assert line.lstrip().startswith('run("git ')
    for step in ("--beam-check", "--estimate-runtime", "--sample-size auto"):
        line = next(line for line in code.splitlines() if step in line)
        assert line.lstrip().startswith('run(f"python scripts/faithfulness.py')
        assert "--not-run {ruled_out}" in line


def test_faithfulness_notebook_resumes_on_the_commit_and_libraries_it_started_with() -> None:
    """A new session after a disconnect clones main again and installs again; the run's
    checkpoints match only the commit and library versions they were made with."""
    code = _code(FAITHFULNESS)

    assert code.index("drive.mount") < code.index("git clone -b main ")
    assert 'pin = work / "commit.txt"' in code
    assert 'run(f"git checkout -q {commit}")' in code
    assert code.index("git checkout main") < code.index('run(f"git checkout -q {commit}")')
    assert 'libraries = work / "libraries.json"' in code
    assert "from scripts.faithfulness import library_versions" in code
    assert "if saved and found != saved:" in code
    assert 'provenance["git_commit"] == pin.read_text().strip()' in code


def test_faithfulness_notebook_uploads_nothing() -> None:
    code = _code(FAITHFULNESS)

    for upload in ("push", "upload", "create_repo", "HfApi", "commit_"):
        assert upload not in code
    assert "zip -qr faithfulness_results.zip reports/explainability docs README.md" in code


def _fetch_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, download: Any) -> dict[str, Any]:
    """Run the notebook's download cell in tmp_path, with `download` as snapshot_download."""
    import sys
    import types

    source = _cell(FAITHFULNESS, "def fetch_verified")
    for summary in (
        "reports/training/run_summary.json",
        "reports/training_sentfin/run_summary.json",
    ):
        path = tmp_path / summary
        path.parent.mkdir(parents=True)
        digest = hashlib.sha256(f"weights of {summary}".encode()).hexdigest()
        path.write_text(json.dumps({"best_checkpoint_sha256": digest}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for name in ("HF_TOKEN", "HF_REPO_ID", "HF_SENTFIN_REPO_ID"):
        monkeypatch.delenv(name, raising=False)
    for name in ("FINE_TUNED_MODEL_PATH", "FINE_TUNED_SENTFIN_MODEL_PATH"):
        monkeypatch.setenv(name, "stale/path")
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    namespace: dict[str, Any] = {}
    exec(source, namespace)
    return namespace


def _weights(name: str, content: str) -> Path:
    folder = Path("models") / name / "best"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_text(content)
    return folder


def test_faithfulness_notebook_keeps_a_model_only_with_the_weights_its_results_came_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    cell = _fetch_cell(tmp_path, monkeypatch, download=None)
    good = _weights("fine_tuned", "weights of reports/training/run_summary.json")
    bad = _weights("fine_tuned_sentfin", "other weights")

    assert cell["fetch_verified"]("fine_tuned") is None
    reason = cell["fetch_verified"]("fine_tuned_sentfin")

    assert good.exists() and os.environ["FINE_TUNED_MODEL_PATH"] == str(good)
    assert reason is not None and "reports/training_sentfin/run_summary.json" in reason
    assert not bad.exists()  # nothing unverified is left where the registry would load it
    assert "FINE_TUNED_SENTFIN_MODEL_PATH" not in os.environ


def test_faithfulness_notebook_passes_on_why_a_model_is_ruled_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reason reaches --not-run, so the results record it rather than "not found"."""
    loop = _cell(FAITHFULNESS, "reasons = {}")
    cell = _fetch_cell(tmp_path, monkeypatch, download=None)
    _weights("fine_tuned", "weights of reports/training/run_summary.json")
    _weights("fine_tuned_sentfin", "other weights")
    cell["work"] = tmp_path

    exec(loop, cell)

    reasons = json.loads((tmp_path / "not_run.json").read_text(encoding="utf-8"))
    assert list(reasons) == ["fine_tuned_sentfin"]
    assert "reports/training_sentfin/run_summary.json" in reasons["fine_tuned_sentfin"]


def test_faithfulness_notebook_downloads_each_model_from_its_own_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    calls: list[dict[str, Any]] = []

    def download(repo_id: str, token: str | None, local_dir: str) -> None:
        calls.append({"repo_id": repo_id, "token": token, "local_dir": local_dir})
        if repo_id == "owner/phrasebank":
            (Path(local_dir) / "model.safetensors").parent.mkdir(parents=True, exist_ok=True)
            content = "weights of reports/training/run_summary.json"
            (Path(local_dir) / "model.safetensors").write_text(content)
        else:  # a download that fails halfway
            _weights("fine_tuned_sentfin", "half")
            raise OSError("connection lost")

    cell = _fetch_cell(tmp_path, monkeypatch, download)
    monkeypatch.setenv("HF_TOKEN", "a-token")
    monkeypatch.setenv("HF_REPO_ID", "owner/phrasebank")
    monkeypatch.setenv("HF_SENTFIN_REPO_ID", "owner/sentfin")

    assert cell["fetch_verified"]("fine_tuned") is None
    reason = cell["fetch_verified"]("fine_tuned_sentfin")

    assert [c["repo_id"] for c in calls] == ["owner/phrasebank", "owner/sentfin"]
    assert all(c["token"] == "a-token" for c in calls)
    assert calls[0]["local_dir"] == str(Path("models/fine_tuned/best"))
    assert reason is not None and "connection lost" in reason
    assert not Path("models/fine_tuned_sentfin/best").exists()
    assert "FINE_TUNED_SENTFIN_MODEL_PATH" not in os.environ


def test_faithfulness_notebook_types_no_result_split_size_or_old_figure() -> None:
    import scripts.check_claims as check_claims

    nb = json.loads(FAITHFULNESS.read_text(encoding="utf-8"))
    markdown = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    text = _text(FAITHFULNESS)

    assert check_claims.RESULT_NUMBER.findall(markdown) == []
    for meta in (
        "data/benchmarks/financial_phrasebank/metadata.json",
        "data/benchmarks/sentfin/metadata.json",
    ):
        counts = json.loads(Path(meta).read_text())["split_counts"]
        for n in counts.values():
            assert f"{n:,}" not in text and f" {n} " not in text
    for old in ("vader", "pct_faithful", "% faithful", "faithful (%)", "aopc_gain", "minutes"):
        assert old.lower() not in text.lower()
