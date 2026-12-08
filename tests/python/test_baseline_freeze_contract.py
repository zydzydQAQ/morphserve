"""Seam 0 contract tests: OSDI '27 baseline freeze lock, C++ policy golden, and baseline runner isolation."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

from morphserve.engine.config import (
    EnginePolicyConfig,
    WorkerBudgetPlanner,
    bagel_quota_cuda_reserve_mib,
    internvlu_quota_cuda_reserve_mib,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_FILE = REPO_ROOT / "results" / "BASELINE_LOCK.sha256.json"

FROZEN_CODE_FILES = (
    "src/morphserve/control/policy.cpp",
    "src/morphserve/control/budget_planner.cpp",
    "python/morphserve/bench/run_vllm_omni_baseline_8gpu.py",
    "python/morphserve/bench/interleaved_bench.py",
    "python/morphserve/engine/workload.py",
)

FROZEN_PRESETS = (
    "morphserve",
    "monolithic_dp",
    "monolithic_kv_swap",
    "twostage_shm",
    "static_nccl_fission",
    "static_nccl_fission_kvswap",
    "prism_tetriserve_coloc",
    "prism_tetriserve_whole_turn",
    "prism_tetriserve_wt_guard",
    "prism_tetriserve_wt_queue",
    "prism_tetriserve_cow",
    "graceful_admission_coloc",
    "naive_host_offload",
    "static_2und_6gen",
    "static_4und_4gen",
    "static_6und_2gen",
    "static_2u6g_kvswap",
    "static_4u4g_kvswap",
    "static_6u2g_kvswap",
)

# Captured independently from frozen baseline tag `baseline-osdi27-final` (commit 513e43d).
FROZEN_POLICY_AND_BUDGET_GOLDEN_SHA256 = "b0fc41fed838511fb3c11365c6721538d1344b63517dfdf692f26b16d37ee725"


def _sha256_lf_normalized(path: Path) -> str:
    """Hash file bytes with CRLF normalized to LF so Windows/Linux checkouts produce identical digests."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def test_baseline_lock_manifest_exists_and_all_frozen_artifacts_match() -> None:
    assert LOCK_FILE.is_file(), f"Missing baseline lock manifest: {LOCK_FILE}"
    manifest: dict[str, Any] = json.loads(LOCK_FILE.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == 1
    assert manifest["frozen_tags"] == {
        "baseline-route-a-0bf5c52": "78f0975",
        "baseline-osdi27-final": "513e43d",
    }

    locked_code: dict[str, str] = manifest["locked_code_files"]
    locked_results: dict[str, str] = manifest["locked_result_jsons"]

    for rel in FROZEN_CODE_FILES:
        assert rel in locked_code, f"Frozen code file missing from lock: {rel}"

    assert len(locked_results) >= 520, f"Expected >=520 locked baseline result JSONs, got {len(locked_results)}"

    mismatches: list[str] = []
    for section_name, mapping in (("code", locked_code), ("result", locked_results)):
        for rel, expected_digest in mapping.items():
            target = REPO_ROOT / rel
            if not target.is_file():
                mismatches.append(f"[{section_name}] MISSING: {rel}")
                continue
            actual = _sha256_lf_normalized(target)
            if actual != expected_digest:
                mismatches.append(f"[{section_name}] DRIFT: {rel} expected={expected_digest[:12]} actual={actual[:12]}")

    assert not mismatches, "Frozen OSDI '27 baseline drift detected:\n" + "\n".join(mismatches[:20])


def test_frozen_cpp_policy_presets_and_budget_planner_match_golden_513e43d() -> None:
    presets = {p: EnginePolicyConfig.from_preset(p, num_gpus=8).to_dict() for p in FROZEN_PRESETS}
    budgets = {
        "bagel_35g_8gpu_morphserve": list(WorkerBudgetPlanner.compute_bagel_quota_overrides("morphserve", 8, constrained_gib=35.0)),
        "bagel_35g_1gpu_morphserve": list(WorkerBudgetPlanner.compute_bagel_quota_overrides("morphserve", 1, constrained_gib=35.0)),
        "bagel_35g_8gpu_prism_wt": list(WorkerBudgetPlanner.compute_bagel_quota_overrides("prism_tetriserve_whole_turn", 8, constrained_gib=35.0)),
        "bagel_35g_8gpu_mono_kvswap": list(WorkerBudgetPlanner.compute_bagel_quota_overrides("monolithic_kv_swap", 8, constrained_gib=35.0)),
        "ivlu_12g_8gpu_morphserve": list(
            WorkerBudgetPlanner.compute_internvlu_quota_overrides(
                "morphserve", 8, "data/internvlu_pkg", constrained_gib=12.0, total_gpu_gib=40.0
            )
        ),
        "ivlu_12g_8gpu_prism_coloc": list(
            WorkerBudgetPlanner.compute_internvlu_quota_overrides(
                "prism_tetriserve_coloc", 8, "data/internvlu_pkg", constrained_gib=12.0, total_gpu_gib=40.0
            )
        ),
        "reserves_mib": {
            "bagel_8gpu_vmm": bagel_quota_cuda_reserve_mib(8, use_tripool_vmm=True),
            "bagel_1gpu_vmm": bagel_quota_cuda_reserve_mib(1, use_tripool_vmm=True),
            "bagel_8gpu_novmm": bagel_quota_cuda_reserve_mib(8, use_tripool_vmm=False),
            "ivlu_8gpu_vmm": internvlu_quota_cuda_reserve_mib(8, use_tripool_vmm=True),
            "ivlu_8gpu_novmm": internvlu_quota_cuda_reserve_mib(8, use_tripool_vmm=False),
        },
    }

    # Spot-check key published OSDI '27 numerical invariants independently.
    bagel_ov, bagel_plan = budgets["bagel_35g_8gpu_morphserve"]
    assert bagel_ov["fine_kv_pool_mib"] == 1920
    assert bagel_ov["super_pool_mib"] == 12544
    assert bagel_plan["vmm_physical_pool_mib"] == 14464.0
    assert bagel_plan["runtime_pytorch_budget_mib"] == 19968.0
    assert bagel_plan["cuda_nccl_reserve_mib"] == 1408.0
    assert presets["prism_tetriserve_whole_turn"]["gpu_queue_mode"] == "fcfs"
    assert presets["prism_tetriserve_wt_queue"]["gpu_queue_mode"] == "memory_slack"

    canonical = json.dumps({"presets": presets, "budgets": budgets}, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert digest == FROZEN_POLICY_AND_BUDGET_GOLDEN_SHA256, (
        "C++ PolicyConfig presets or WorkerBudgetPlanner budgets drifted from frozen baseline 513e43d!"
    )


def test_stock_vllm_omni_baseline_runner_stays_isolated_from_option_a_seams() -> None:
    runner_path = REPO_ROOT / "python" / "morphserve" / "bench" / "run_vllm_omni_baseline_8gpu.py"
    tree = ast.parse(runner_path.read_text(encoding="utf-8"), filename=str(runner_path))

    forbidden_fragments = (
        "serving_engine",
        "vllm_omni_backend",
        "benchmark_driver",
        "vllm_omni_quarantine",
        "models.runtime",
        "backend_seam",
        "device_probe",
        "CrossfadeServingEngine",
        "VllmOmniUnifiedBackend",
        "UnifiedModelRuntime",
    )

    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imported.append(mod)
            for alias in node.names:
                imported.append(f"{mod}.{alias.name}")

    violations = [imp for imp in imported if any(frag in imp for frag in forbidden_fragments)]
    assert not violations, f"Stock vLLM-Omni baseline runner must stay isolated from Option A seams: {violations}"
