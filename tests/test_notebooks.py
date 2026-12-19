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
