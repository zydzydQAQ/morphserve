"""Crossfade evaluation harness, workload suites, SLO metrics, and isolated baselines.

Installs a lightweight `sys.meta_path` finder mapping `crossfade` -> `<repo>/runtime/`
when not already installed in `site-packages`, so `python3 -m bench.cli` and
`python3 -m bench.baselines.runner` work directly from a clean source checkout.
Zero Crossfade engine modules are imported here (preserving baseline AST isolation).
"""

from __future__ import annotations

import importlib.abc
import importlib.util
from pathlib import Path
import sys


class _FunctionalLayoutFinder(importlib.abc.MetaPathFinder):
    """Map `crossfade` -> `<repo>/runtime/` when running directly from a source checkout."""

    def __init__(self, runtime_dir: Path) -> None:
        self._runtime_dir = runtime_dir

    def find_spec(self, fullname: str, path: object = None, target: object = None):  # type: ignore[override]
        del path, target
        if fullname == "crossfade":
            init_py = self._runtime_dir / "__init__.py"
            if init_py.is_file():
                return importlib.util.spec_from_file_location(
                    fullname, init_py, submodule_search_locations=[str(self._runtime_dir)]
                )
        elif fullname.startswith("crossfade."):
            rel = fullname.split(".")[1:]
            cand = self._runtime_dir.joinpath(*rel)
            if cand.with_suffix(".py").is_file():
                return importlib.util.spec_from_file_location(fullname, cand.with_suffix(".py"))
        return None


def _ensure_crossfade_layout() -> None:
    runtime_dir = Path(__file__).resolve().parent.parent / "runtime"
    if not (runtime_dir / "__init__.py").is_file():
        return
    if not any(isinstance(f, _FunctionalLayoutFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _FunctionalLayoutFinder(runtime_dir))


_ensure_crossfade_layout()
