"""Crossfade unified multi-modal serving runtime (`crossfade` package in `runtime/`).

Provides lazy loaders for the two strictly isolated C++17 pybind11 extensions:
- `control_ext()` -> `crossfade._control` (pure stdlib C++17: ClusterRouter, GpuWaitQueue, EdfScheduler)
- `vmm_ext()` -> `crossfade._vmm` (TriPoolVMM, NumaMirror, H2dLock, PeerTransport + `cf_alloc`/`cf_free`)
"""

from __future__ import annotations

import ctypes
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any

_EXT_CACHE: dict[str, Any] = {}
_NCCL_PRELOADED = False


def _preload_pip_nccl() -> None:
    global _NCCL_PRELOADED
    if _NCCL_PRELOADED:
        return
    _NCCL_PRELOADED = True
    try:
        import nvidia.nccl  # type: ignore

        for root in getattr(nvidia.nccl, "__path__", ()):
            cand = Path(root) / "lib" / "libnccl.so.2"
            if cand.is_file():
                os.environ.setdefault("CROSSFADE_NCCL_LIB", str(cand))
                ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                return
    except Exception:
        pass


def _find_extension_path(name: str) -> Path:
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    search_dirs: list[Path] = []
    env_dir = os.environ.get("CROSSFADE_BUILD_DIR", "").strip()
    if env_dir:
        base = Path(env_dir)
        search_dirs.extend([base / "lib", base])
    search_dirs.extend([here, repo_root / "build" / "lib", repo_root / "build"])

    suffixes = list(importlib.machinery.EXTENSION_SUFFIXES)
    for d in search_dirs:
        if not d.is_dir():
            continue
        for suf in suffixes:
            cand = d / f"{name}{suf}"
            if cand.is_file():
                return cand
    searched = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(
        f"Crossfade C++17 pybind11 extension '{name}' not found (searched: {searched}). "
        "Build first via `bash scripts/build.sh`."
    )


def _load_extension(name: str) -> Any:
    cached = _EXT_CACHE.get(name)
    if cached is not None:
        return cached
    if name == "_vmm":
        _preload_pip_nccl()
    path = _find_extension_path(name)
    fullname = f"crossfade.{name}"
    loader = importlib.machinery.ExtensionFileLoader(fullname, str(path))
    spec = importlib.util.spec_from_file_location(fullname, str(path), loader=loader)
    if spec is None:
        raise ImportError(f"failed to create module spec for {fullname} at {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = mod
    loader.exec_module(mod)
    _EXT_CACHE[name] = mod
    return mod


def control_ext() -> Any:
    """Return the C++17 Control Plane pybind11 module (`crossfade._control`)."""
    return _load_extension("_control")


def vmm_ext() -> Any:
    """Return the C++17 VMM & Transport pybind11 module (`crossfade._vmm`)."""
    return _load_extension("_vmm")


def vmm_ext_path() -> Path:
    """Return the filesystem path of `_vmm*.so` exporting `cf_alloc` and `cf_free`."""
    return Path(vmm_ext().__file__).resolve()


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ClusterConfig": (".config", "ClusterConfig"),
    "PreemptConfig": (".config", "PreemptConfig"),
    "TopologySpec": (".config", "TopologySpec"),
    "VmmConfig": (".config", "VmmConfig"),
    "SessionResult": (".protocol", "SessionResult"),
    "SessionSpec": (".protocol", "SessionSpec"),
    "TurnMetrics": (".protocol", "TurnMetrics"),
    "TurnSpec": (".protocol", "TurnSpec"),
    "CrossfadeOrchestrator": (".orchestrator", "CrossfadeOrchestrator"),
    "InMemoryFleet": (".fleet", "InMemoryFleet"),
    "LocalMpFleet": (".fleet", "LocalMpFleet"),
    "MultiNodeTcpFleet": (".fleet", "MultiNodeTcpFleet"),
    "MultinodeHub": (".fleet", "MultinodeHub"),
    "run_worker_daemon": (".fleet", "run_worker_daemon"),
}


def __getattr__(name: str) -> Any:
    if name == "_control":
        return control_ext()
    if name == "_vmm":
        return vmm_ext()
    if name == "VmmOutOfMemoryError":
        return vmm_ext().VmmOutOfMemoryError
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr = target
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ClusterConfig",
    "CrossfadeOrchestrator",
    "InMemoryFleet",
    "LocalMpFleet",
    "MultiNodeTcpFleet",
    "MultinodeHub",
    "PreemptConfig",
    "SessionResult",
    "SessionSpec",
    "TopologySpec",
    "TurnMetrics",
    "TurnSpec",
    "VmmConfig",
    "VmmOutOfMemoryError",
    "control_ext",
    "run_worker_daemon",
    "vmm_ext",
    "vmm_ext_path",
]
