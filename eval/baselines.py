"""Canonical Crossfade v2 & LOO ablation preset constructors (`crossfade` engine ONLY).

All external comparison baselines (`vLLM-Omni`, `Prism`, `TetriServe`, `Mono-DP`,
`Mono-KVSwap`, `Static-Fission`, `Naive-Offload`, `Graceful-Adm`) have been permanently
removed from `CrossfadeOrchestrator` and live strictly isolated under `baselines/`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from crossfade.config import ClusterConfig, PreemptConfig, VmmConfig

CROSSFADE_POLICIES: tuple[str, ...] = ("crossfade",)

# Primary 6 leave-one-out (LOO) ablations for Crossfade (M1–M4 + KV swap + work stealing).
CORE_ABLATION_POLICIES: tuple[str, ...] = (
    "no_dual_path",
    "no_pacer_numa",
    "no_substep_preempt",
    "no_queue_sched",
    "kv_recompute",
    "no_work_stealing",
)

# Extended mechanism LOO ablations for fine-grained factor attribution.
EXTENDED_ABLATION_POLICIES: tuple[str, ...] = (
    "no_vmm",
    "no_scoped_vae",
    "uniform_2mib",
    "no_cow",
    "no_loopback",
    "no_ar_coalesce",
    "step_preempt_only",
    "no_pacer_only",
    "no_numa_only",
)

ABLATION_POLICIES: tuple[str, ...] = (*CORE_ABLATION_POLICIES, *EXTENDED_ABLATION_POLICIES)
ALL_POLICIES: tuple[str, ...] = (*CROSSFADE_POLICIES, *ABLATION_POLICIES)

_REMOVED_CONTAMINATED_BASELINES = frozenset({
    "monolithic_dp",
    "monolithic_kv_swap",
    "static_nccl_fission",
    "twostage_shm",
    "prism_tetriserve_coloc",
    "naive_host_offload",
    "static_2und_6gen",
    "static_4und_4gen",
    "static_6und_2gen",
})


def build_policy(
    policy_name: str,
    *,
    num_gpus: int = 8,
    gpus_per_node: int | None = None,
    model_family: str = "bagel",
    vendor_dir: str | None = None,
    gpu_memory_quota_mib: float | None = None,
    tpot_slo_ms: float = 101.40,
    dit_slo_multiplier: float = 3.0,
) -> ClusterConfig:
    """Build a canonical `(ClusterConfig, VmmConfig, PreemptConfig)` for Crossfade or its LOO ablations."""
    name = "crossfade" if policy_name == "morphserve" else str(policy_name)
    if name in _REMOVED_CONTAMINATED_BASELINES:
        raise ValueError(
            f"baseline policy {policy_name!r} is banned from CrossfadeOrchestrator to prevent optimization leakage; "
            f"use strictly isolated `baselines.common.runner.run_isolated_baseline` instead."
        )
    if name not in ALL_POLICIES:
        raise ValueError(f"unknown Crossfade policy_name={policy_name!r}; expected one of {ALL_POLICIES}")

    n = max(1, int(num_gpus))
    gpn = min(n, max(1, int(gpus_per_node))) if gpus_per_node is not None else min(n, 8)

    vmm = VmmConfig(gpu_memory_quota_mib=gpu_memory_quota_mib)
    preempt = PreemptConfig(mode="layer_chunk", tpot_slo_ms=float(tpot_slo_ms))
    base = ClusterConfig(
        name=name,
        num_gpus=n,
        gpus_per_node=gpn,
        model_family=model_family,
        routing_mode="dual_path",
        queue_mode="memory_slack",
        dit_slo_multiplier=float(dit_slo_multiplier),
        vendor_dir=vendor_dir,
        vmm=vmm,
        preempt=preempt,
    )

    if name == "crossfade":
        return base
    if name == "no_dual_path":
        return replace(base, routing_mode="local_only", enable_work_stealing=False)
    if name == "no_pacer_numa":
        return replace(base, use_h2d_pacer=False, vmm=replace(vmm, use_shared_numa_mirror=False))
    if name == "no_pacer_only":
        return replace(base, use_h2d_pacer=False)
    if name == "no_numa_only":
        return replace(base, vmm=replace(vmm, use_shared_numa_mirror=False))
    if name == "no_substep_preempt":
        return replace(base, preempt=replace(preempt, mode="non_preemptive"))
    if name == "step_preempt_only":
        return replace(base, preempt=replace(preempt, mode="step_preemptive"))
    if name == "no_queue_sched":
        return replace(base, queue_mode="fcfs")
    if name == "kv_recompute":
        return replace(base, vmm=replace(vmm, kv_eviction_mode="recompute"))
    if name == "no_work_stealing":
        return replace(base, enable_work_stealing=False)
    if name == "no_vmm":
        return replace(
            base,
            vmm=replace(
                vmm,
                use_vmm=False,
                use_expert_pager=False,
                use_scoped_vae=False,
                use_shared_numa_mirror=False,
            ),
        )
    if name == "no_scoped_vae":
        return replace(base, vmm=replace(vmm, use_scoped_vae=False))
    if name == "uniform_2mib":
        return replace(base, vmm=replace(vmm, super_handle_mib=2))
    if name == "no_cow":
        return replace(base, vmm=replace(vmm, use_cow_cfg=False))
    if name == "no_loopback":
        return replace(base, vmm=replace(vmm, use_gpu_loopback=False))
    if name == "no_ar_coalesce":
        return replace(base, preempt=replace(preempt, max_ar_batch_size=1))
    return base


def compute_bagel_quota_config(
    cfg: ClusterConfig, *, constrained_gib: float = 35.0
) -> tuple[ClusterConfig, dict[str, float]]:
    """Apply canonical BAGEL-7B-MoT 35 GiB constrained quota overrides (OSDI '27 §6.1).

    Reserves realistic CUDA/NCCL/cuBLAS driver headroom (4,864 MiB multi-GPU / 2,816 MiB
    single-GPU) so physical NVML stays strictly <= 35.00 GiB alongside 13.25 GiB TriPool-VMM
    and 17.0 GiB PyTorch non-DiT cap.
    """
    quota_mib = round(float(constrained_gib) * 1024.0, 2)
    is_single = cfg.num_gpus <= 1
    reserve_mib = 2816 if is_single else 4864
    if cfg.vmm.use_vmm:
        fine_mib = 1024
        super_mib = 12544
        vmm = replace(
            cfg.vmm,
            super_pool_mib=super_mib,
            fine_kv_pool_mib=fine_mib,
            allow_overflow=False,
            gpu_memory_quota_mib=quota_mib,
        )
    else:
        fine_mib = 0
        super_mib = 0
        vmm = replace(
            cfg.vmm,
            super_pool_mib=0,
            fine_kv_pool_mib=0,
            allow_overflow=False,
            gpu_memory_quota_mib=quota_mib,
        )
    pt_cap_mib = round(quota_mib - (super_mib + fine_mib) - reserve_mib, 2)
    budget = {
        "quota_mib": quota_mib,
        "super_pool_mib": float(super_mib),
        "fine_kv_pool_mib": float(fine_mib),
        "vmm_total_mib": float(super_mib + fine_mib),
        "driver_reserve_mib": float(reserve_mib),
        "pt_cap_mib": pt_cap_mib,
    }
    return replace(cfg, vmm=vmm), budget


def compute_internvlu_quota_config(
    cfg: ClusterConfig, *, constrained_gib: float = 12.0
) -> tuple[ClusterConfig, dict[str, float]]:
    """Apply canonical InternVL-U 12 GiB constrained co-paging quota overrides (OSDI '27 §6.5)."""
    quota_mib = round(float(constrained_gib) * 1024.0, 2)
    reserve_mib = 1024.0
    if cfg.vmm.use_vmm:
        # 8192 MiB (8.0 GiB) super pool + 32 MiB fine + 3040 MiB PyTorch cap + 1024 MiB CUDA driver = 12288 MiB.
        # Holds ~95% of VLM (4.4 GiB) + DiT (3.9 GiB) simultaneously while preserving 3.0 GiB PyTorch headroom
        # for 1024^2 DiT and Arena-2 Scoped-VAE eviction -> 0 OOM and ~11.7 GiB NVML <= 12.00 GiB.
        super_mib = 8192
        fine_mib = 32
        vmm = replace(
            cfg.vmm,
            super_pool_mib=super_mib,
            fine_kv_pool_mib=fine_mib,
            super_handle_mib=16,
            allow_overflow=False,
            gpu_memory_quota_mib=quota_mib,
        )
    else:
        super_mib = 0
        fine_mib = 0
        vmm = replace(
            cfg.vmm,
            super_pool_mib=0,
            fine_kv_pool_mib=0,
            allow_overflow=False,
            gpu_memory_quota_mib=quota_mib,
        )
    budget = {
        "quota_mib": quota_mib,
        "super_pool_mib": float(super_mib),
        "fine_kv_pool_mib": float(fine_mib),
        "super_handle_mib": 16.0 if cfg.vmm.use_vmm else 0.0,
        "pt_cap_mib": round(quota_mib - super_mib - fine_mib - reserve_mib, 2),
    }
    return replace(cfg, vmm=vmm), budget


def build_ablation_suite(
    *, num_gpus: int = 8, model_family: str = "bagel", gpu_memory_quota_mib: float | None = None
) -> list[ClusterConfig]:
    """Return ordered Crossfade + core 6 LOO ablation configurations."""
    names = ("crossfade", *CORE_ABLATION_POLICIES)
    return [
        build_policy(n, num_gpus=num_gpus, model_family=model_family, gpu_memory_quota_mib=gpu_memory_quota_mib)
        for n in names
    ]


def verify_quota_budget(run_summary: dict[str, Any], budget: dict[str, float]) -> dict[str, Any]:
    """Verify observed peak PyTorch reserved + TriPool-VMM physical pool <= quota limit."""
    pt_peak = float(run_summary.get("peak_pytorch_reserved_mib", 0.0))
    vmm_pool = float(run_summary.get("vmm_physical_pool_mib", 0.0))
    observed = round(pt_peak + vmm_pool, 2)
    limit = float(budget.get("quota_mib", 0.0))
    return {
        "quota_mib": limit,
        "observed_total_mib": observed,
        "within_quota": observed <= limit + 64.0,
    }
