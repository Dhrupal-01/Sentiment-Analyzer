"""The experiment notebooks must run the merged code on main and record which commit."""

import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted(Path("notebooks").glob("*.ipynb"))


def _code(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebooks_found() -> None:
    assert len(NOTEBOOKS) == 3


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
