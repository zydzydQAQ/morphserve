"""Minimal RIFT-style pytest configuration mapping `crossfade` -> `runtime/` without editable install."""

from __future__ import annotations

import importlib.abc
import importlib.util
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RUNTIME_DIR = _REPO_ROOT / "runtime"


class _FunctionalLayoutFinder(importlib.abc.MetaPathFinder):
    """Map `crossfade` -> `<repo>/runtime/` directly for zero-install test execution."""

    def find_spec(self, fullname: str, path: object = None, target: object = None):  # type: ignore[override]
        del path, target
        if fullname == "crossfade":
            init_py = _RUNTIME_DIR / "__init__.py"
            if init_py.is_file():
                return importlib.util.spec_from_file_location(
                    fullname, init_py, submodule_search_locations=[str(_RUNTIME_DIR)]
                )
        elif fullname.startswith("crossfade."):
            rel = fullname.split(".")[1:]
            cand = _RUNTIME_DIR.joinpath(*rel)
            if cand.with_suffix(".py").is_file():
                return importlib.util.spec_from_file_location(fullname, cand.with_suffix(".py"))
        return None


if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if not any(isinstance(f, _FunctionalLayoutFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _FunctionalLayoutFinder())
