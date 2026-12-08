"""Load the code a test grades: your file, or the reference solution.

Every test file starts with:

    from mlgrade import load
    ex = load(__file__)                  # weeks/<id>/exercises.py
    dbg = load(__file__, "debug_mask")   # weeks/<id>/debug_mask.py

With ML_SOLUTIONS=1 in the environment, the same call loads the mirror file
under solutions/ instead (solutions/weeks/<id>/exercises.py). That is how the
tests themselves are checked: they must pass on the solutions and fail on the
blank stubs (see `python check.py --verify`).
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent


def solutions_mode() -> bool:
    return os.environ.get("ML_SOLUTIONS") == "1"


def source_path(test_file: str | os.PathLike, module: str = "exercises", root: Path = ROOT) -> Path:
    here = Path(test_file).resolve().parent
    root = Path(root).resolve()
    if solutions_mode():
        return root / "solutions" / here.relative_to(root) / f"{module}.py"
    return here / f"{module}.py"


def load(test_file: str | os.PathLike, module: str = "exercises", root: Path = ROOT) -> ModuleType:
    path = source_path(test_file, module, root)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    rel = path.relative_to(Path(root).resolve()).with_suffix("")
    name = "_mlgrade." + ".".join(rel.parts)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
