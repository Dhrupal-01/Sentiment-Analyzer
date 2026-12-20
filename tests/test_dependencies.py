"""Every third-party package that src/ imports must be declared in pyproject.toml.

`pip install .` installs only [project] dependencies. A module-level import of anything
else breaks a clean install even though the dev environment (which also has the dev and
ML extras) works fine.
"""

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "news_sentiment"

# Import name -> distribution name, where they differ beyond case and "_" vs "-".
DISTRIBUTION_OF = {"yaml": "pyyaml", "sklearn": "scikit-learn"}

# Imported directly but installed by a declared dependency that guarantees it.
PROVIDED_BY = {
    "starlette": "fastapi",  # FastAPI is built on Starlette and pins it
    "numpy": "shap",  # only imported lazily, next to shap, which requires numpy
}


def _normalize(name: str) -> str:
    return name.lower().replace("_", "-")


def _requirement_names(requirements: list[str]) -> set[str]:
    return {_normalize(re.split(r"[<>=!~;\[ ]", req, maxsplit=1)[0]) for req in requirements}


def _third_party_imports() -> dict[str, set[str]]:
    """Map each third-party import root to where it is imported: 'module' or 'lazy'."""
    found: dict[str, set[str]] = {}
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_level = {id(node) for node in tree.body}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                root = name.split(".")[0]
                if root in sys.stdlib_module_names or root == "news_sentiment":
                    continue
                where = "module" if id(node) in module_level else "lazy"
                found.setdefault(root, set()).add(where)
    return found


def _declared() -> tuple[set[str], set[str]]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    core = _requirement_names(project["dependencies"])
    extras = set()
    for group in project.get("optional-dependencies", {}).values():
        extras |= _requirement_names(group)
    return core, extras


def _distribution(import_root: str) -> str:
    provider = PROVIDED_BY.get(import_root)
    if provider is not None:
        return provider
    return _normalize(DISTRIBUTION_OF.get(import_root, import_root))


def test_module_level_imports_are_core_dependencies() -> None:
    core, _ = _declared()
    missing = sorted(
        f"{root} (needs {_distribution(root)})"
        for root, where in _third_party_imports().items()
        if "module" in where and _distribution(root) not in core
    )
    assert missing == [], f"imported at module level but not in [project] dependencies: {missing}"


def test_lazy_imports_are_declared_somewhere() -> None:
    core, extras = _declared()
    missing = sorted(
        f"{root} (needs {_distribution(root)})"
        for root, where in _third_party_imports().items()
        if _distribution(root) not in core | extras
    )
    assert missing == [], f"imported but declared in no dependency group: {missing}"
