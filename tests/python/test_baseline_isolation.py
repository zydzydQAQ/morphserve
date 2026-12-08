"""Hard AST isolation contract tests for strictly isolated `baselines/` (Decision 2).

Verifies that NO file under `baselines/` imports any Crossfade engine, runtime, VMM,
kernel, router, fleet, or config module — guaranteeing zero optimization leakage between
Crossfade and any comparison baseline.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from eval.baselines import build_policy

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINES_DIR = REPO_ROOT / "baselines"

FORBIDDEN_IMPORT_PREFIXES: tuple[str, ...] = (
    "crossfade.orchestrator",
    "crossfade.runtime",
    "crossfade.kernels",
    "crossfade.models",
    "crossfade.fleet",
    "crossfade._ffi",
    "crossfade.config",
    "crossfade.control",
    "morphserve",
)

ALLOWED_CROSSFADE_MODULES: frozenset[str] = frozenset({
    "crossfade.protocol",
    "crossfade.telemetry",
})


def _collect_imports(py_file: Path) -> list[tuple[int, str]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.append((node.lineno, node.module))
    return found


def test_baselines_ast_zero_crossfade_engine_imports() -> None:
    py_files = sorted(BASELINES_DIR.rglob("*.py"))
    assert len(py_files) >= 10, f"expected isolated baseline modules under {BASELINES_DIR}, found {len(py_files)}"

    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        for lineno, mod in _collect_imports(py_file):
            if mod in ALLOWED_CROSSFADE_MODULES:
                continue
            if mod == "crossfade" or any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_IMPORT_PREFIXES):
                violations.append(f"{rel}:{lineno}: forbidden import `{mod}`")
            elif mod.startswith("crossfade."):
                violations.append(f"{rel}:{lineno}: unapproved crossfade import `{mod}`")

    assert not violations, "BASELINE ISOLATION VIOLATION:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "banned_name",
    (
        "monolithic_dp",
        "monolithic_kv_swap",
        "static_nccl_fission",
        "twostage_shm",
        "prism_tetriserve_coloc",
        "naive_host_offload",
        "static_2und_6gen",
        "static_4und_4gen",
        "static_6und_2gen",
    ),
)
def test_crossfade_build_policy_rejects_removed_baselines(banned_name: str) -> None:
    with pytest.raises(ValueError, match="banned from CrossfadeOrchestrator"):
        build_policy(banned_name, num_gpus=8)


def test_vendored_upstream_repos_and_provenance_present() -> None:
    assert (REPO_ROOT / "third_party" / "PROVENANCE.md").is_file()
    assert (REPO_ROOT / "third_party" / "kvcached" / "kvcached" / "vmm_ops.py").is_file()
    assert (REPO_ROOT / "third_party" / "kvcached" / "setup.py").is_file()
    assert (REPO_ROOT / "third_party" / "tetriserve" / "tetriserve" / "scheduler" / "dyn_step_scheduler.py").is_file()
