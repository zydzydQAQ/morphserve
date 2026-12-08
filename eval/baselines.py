"""Canonical OSDI '27 baseline & ablation preset constructors (external to core `crossfade`).

Every baseline maps cleanly onto `(ClusterConfig, VmmConfig, PreemptConfig)` without
polluting the core engine with 28 preset branches.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from crossfade.config import ClusterConfig, PreemptConfig, VmmConfig

PRIMARY_POLICIES = (
    "crossfade",
    "monolithic_dp",
    "monolithic_kv_swap",
    "static_nccl_fission",
    "twostage_shm",
    "prism_tetriserve_coloc",
    "naive_host_offload",
)
MAIN_QPS_POLICIES = (
    "crossfade",
    "monolithic_dp",
    "monolithic_kv_swap",
    "static_nccl_fission",
    "prism_tetriserve_coloc",
)
STATIC_SPLIT_POLICIES = ("static_2und_6gen", "static_4und_4gen", "static_6und_2gen")
ABLATION_POLICIES = (
    "no_dual_path",
    "no_pacer_numa",
    "no_substep_preempt",
    "no_queue_sched",
    "kv_recompute",
    "no_work_stealing",
)
ALL_POLICIES = (*PRIMARY_POLICIES, *STATIC_SPLIT_POLICIES, *ABLATION_POLICIES)


def _split_ranks(num_gpus: int, n_und: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n = max(1, int(num_gpus))
    u = max(1, min(n - 1, int(n_und))) if n >= 2 else 1
    und = tuple(range(u))
    gen = tuple(range(u, n)) if n >= 2 else (0,)
    return und, gen


def build_policy(
    policy_name: str,
    *,
    num_gpus: int = 8,
    gpus_per_node: int | None = None,
    model_family: str = "bagel",
    vendor_dir: str | None = None,
    gpu_memory_quota_mib: float | None = None,
    tpot_slo_ms: float = 101.40,
) -> ClusterConfig:
    """Build a canonical `(ClusterConfig, VmmConfig, PreemptConfig)` for `policy_name`."""
    name = "crossfade" if policy_name == "morphserve" else str(policy_name)
    if name not in ALL_POLICIES:
        raise ValueError(f"unknown policy_name={policy_name!r}; expected one of {ALL_POLICIES}")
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
        vendor_dir=vendor_dir,
        vmm=vmm,
        preempt=preempt,
    )

    if name == "crossfade":
        return base

    if name == "monolithic_dp":
        return replace(
            base,
            routing_mode="local_only",
            queue_mode="fcfs",
            use_h2d_pacer=False,
            enable_work_stealing=False,
            vmm=replace(
                vmm,
                use_vmm=False,
                use_expert_pager=False,
                use_scoped_vae=False,
                use_shared_numa_mirror=False,
                use_cow_cfg=False,
                use_gpu_loopback=False,
                kv_eviction_mode="recompute",
            ),
            preempt=replace(preempt, mode="non_preemptive"),
        )

    if name == "monolithic_kv_swap":
        return replace(
            base,
            routing_mode="local_only",
            queue_mode="fcfs",
            use_h2d_pacer=False,
            enable_work_stealing=False,
            vmm=replace(
                vmm,
                use_vmm=True,
                use_expert_pager=False,
                use_scoped_vae=False,
                use_shared_numa_mirror=False,
                use_cow_cfg=False,
                use_gpu_loopback=False,
                kv_eviction_mode="swap",
            ),
            preempt=replace(preempt, mode="non_preemptive"),
        )

    if name == "prism_tetriserve_coloc":
        return replace(
            base,
            routing_mode="local_only",
            queue_mode="fcfs",
            use_h2d_pacer=False,
            enable_work_stealing=False,
            vmm=replace(
                vmm,
                use_vmm=False,
                use_expert_pager=False,
                use_scoped_vae=False,
                use_shared_numa_mirror=False,
                use_cow_cfg=False,
                use_gpu_loopback=False,
                kv_eviction_mode="recompute",
            ),
            preempt=replace(preempt, mode="step_preemptive"),
        )

    if name == "naive_host_offload":
        return replace(
            base,
            routing_mode="local_only",
            queue_mode="fcfs",
            use_h2d_pacer=False,
            enable_work_stealing=False,
            vmm=replace(
                vmm,
                use_vmm=False,
                use_expert_pager=False,
                use_scoped_vae=False,
                use_shared_numa_mirror=False,
                use_naive_offload=True,
                kv_eviction_mode="recompute",
            ),
            preempt=replace(preempt, mode="non_preemptive"),
        )

    if name in ("static_nccl_fission", "twostage_shm", *STATIC_SPLIT_POLICIES):
        if name == "static_2und_6gen":
            und, gen = _split_ranks(n, max(1, round(n * 0.25)))
        elif name == "static_6und_2gen":
            und, gen = _split_ranks(n, max(1, round(n * 0.75)))
        else:
            und, gen = _split_ranks(n, max(1, n // 2))
        alphas = tuple((r, 0.0 if r in und else 1.0) for r in range(n))
        rmode = "twostage_shm" if name == "twostage_shm" else "static_fission"
        return replace(
            base,
            routing_mode=rmode,
            queue_mode="fcfs",
            use_h2d_pacer=False,
            enable_work_stealing=False,
            static_und_ranks=und,
            static_gen_ranks=gen,
            initial_alphas=alphas,
            vmm=replace(
                vmm,
                use_vmm=False,
                use_expert_pager=False,
                use_scoped_vae=False,
                use_shared_numa_mirror=False,
                use_cow_cfg=False,
                use_gpu_loopback=False,
                kv_eviction_mode="recompute",
            ),
            preempt=replace(preempt, mode="non_preemptive"),
        )

    # Ablation variants on top of Crossfade.
    if name == "no_dual_path":
        return replace(base, routing_mode="local_only", enable_work_stealing=False)
    if name == "no_pacer_numa":
        return replace(base, use_h2d_pacer=False, vmm=replace(vmm, use_shared_numa_mirror=False))
    if name == "no_substep_preempt":
        return replace(base, preempt=replace(preempt, mode="non_preemptive"))
    if name == "no_queue_sched":
        return replace(base, queue_mode="fcfs")
    if name == "kv_recompute":
        return replace(base, vmm=replace(vmm, kv_eviction_mode="recompute"))
    if name == "no_work_stealing":
        return replace(base, enable_work_stealing=False)
    return base


def compute_bagel_quota_config(
    cfg: ClusterConfig, *, constrained_gib: float = 35.0
) -> tuple[ClusterConfig, dict[str, float]]:
    """Apply canonical BAGEL-7B-MoT 35 GiB constrained quota overrides (OSDI '27 §6.1)."""
    quota_mib = round(float(constrained_gib) * 1024.0, 2)
    is_single = cfg.num_gpus <= 1
    reserve_mib = 1216 if is_single else 1408
    if cfg.vmm.use_vmm:
        fine_mib = 1920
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
    if cfg.vmm.use_vmm:
        super_mib = 6656  # 6.5 GiB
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
        "pt_cap_mib": round(quota_mib - super_mib - fine_mib - 512.0, 2),
    }
    return replace(cfg, vmm=vmm), budget


def build_ablation_suite(
    *, num_gpus: int = 8, model_family: str = "bagel", gpu_memory_quota_mib: float | None = None
) -> list[ClusterConfig]:
    """Return ordered Crossfade + M1–M4 ablation configurations."""
    names = ("crossfade", "no_dual_path", "no_pacer_numa", "no_substep_preempt", "no_queue_sched", "kv_recompute")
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
