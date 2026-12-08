"""Declarative Layer-4 HBM memory budget planning (`BudgetPlanSpec`, `HbmMemoryPlan`, `plan_runtime_memory_budget`).

Strict Layer-4 DAG: imports ONLY stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import os
from typing import Any, Callable

MIB = 1024**2
GIB = 1024**3


def _invoke_vmm_factory(factory: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    """Call `factory(**kwargs)`, filtering to accepted keyword names when `factory` has no `**kwargs`."""
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(**kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return factory(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return factory(**filtered)


def compute_vmm_available_kv_bytes(
    vmm: Any | None,
    *,
    has_pageable_experts: bool = False,
    for_dit: bool = False,
    extra_driver_free_bytes: int = 0,
) -> int:
    """Layer-4 free + drop-clean reclaimable KV capacity query for `TriPoolVMM`."""
    if vmm is None:
        return 0
    extra_b = max(0, int(extra_driver_free_bytes))
    kv_free_fn = getattr(vmm, "kv_free_bytes", None)
    if callable(kv_free_fn):
        if extra_b > 0:
            try:
                return max(0, int(kv_free_fn(for_dit=bool(for_dit), extra_driver_free_bytes=extra_b)))
            except TypeError:
                pass
        try:
            return max(0, int(kv_free_fn(for_dit=bool(for_dit))))
        except TypeError:
            if not for_dit:
                return max(0, int(kv_free_fn()))
    if not for_dit:
        direct_fn = getattr(vmm, "available_kv_bytes", None)
        if callable(direct_fn):
            return max(0, int(direct_fn()))
    st = vmm.stats_dict()
    if for_dit and "kv_dit_headroom_bytes" in st:
        return max(0, int(st["kv_dit_headroom_bytes"]))
    if not for_dit and "kv_free_bytes" in st:
        return max(0, int(st["kv_free_bytes"]))
    min_gran = int(st.get("min_granularity_bytes", 2 * MIB))
    super_bytes = int(st.get("super_handle_bytes", 64 * MIB))
    fine_free = int(st.get("fine_pool_free_pages", 0)) * min_gran
    super_free = int(st.get("super_pool_free_handles", 0)) * super_bytes
    reclaimable_exp = int(st.get("expert_mapped_handles_current", 0)) * super_bytes if has_pageable_experts else 0
    return max(0, (super_free if for_dit else (fine_free + super_free)) + reclaimable_exp)


_compute_vmm_available_kv_bytes = compute_vmm_available_kv_bytes


@dataclass(frozen=True, slots=True)
class BudgetPlanSpec:
    """Declarative, model-agnostic HBM budget configuration decoupled from Layer-1/2/3 policies."""

    cuda_reserve_mib: float | None = None
    cuda_reserve_fn: Callable[..., float] | None = None
    precomputed_plan_fn: Callable[..., dict[str, Any]] | None = None
    default_ar_demand_bytes: int = 0
    default_ar_pt_headroom_bytes: int = 0
    num_gpus: int = 1
    routing_mode: str = "dual_path"
    use_tripool_vmm: bool = True
    use_scoped_vae: bool = True
    kv_vmm_only: bool = False
    allow_vmm_overflow: bool = True
    super_pool_mib: int = 12_544
    fine_kv_pool_mib: int = 1_024
    super_handle_mib: int = 64
    transient_va_gib: int = 16
    kv_va_gib: int = 16
    gpu_memory_quota_mib: float | None = None
    gpu_memory_fraction: float | None = None
    use_idle_kv_swap: bool | None = None
    kv_eviction_mode: str = "swap"
    enable_40gb_arena2_vae: bool | None = None
    arena2_40gb_pt_reserve_mib: int | None = None

    @classmethod
    def from_policy(
        cls,
        policy: Any,
        *,
        cuda_reserve_mib: float | None = None,
        cuda_reserve_fn: Callable[..., float] | None = None,
        precomputed_plan_fn: Callable[..., dict[str, Any]] | None = None,
        default_ar_demand_bytes: int = 0,
        default_ar_pt_headroom_bytes: int = 0,
    ) -> "BudgetPlanSpec":
        raw_q = getattr(policy, "gpu_memory_quota_mib", None)
        raw_f = getattr(policy, "gpu_memory_fraction", None)
        raw_swap = getattr(policy, "use_idle_kv_swap", None)
        return cls(
            cuda_reserve_mib=None if cuda_reserve_mib is None else float(cuda_reserve_mib),
            cuda_reserve_fn=cuda_reserve_fn,
            precomputed_plan_fn=precomputed_plan_fn,
            default_ar_demand_bytes=max(0, int(default_ar_demand_bytes)),
            default_ar_pt_headroom_bytes=max(0, int(default_ar_pt_headroom_bytes)),
            num_gpus=int(getattr(policy, "num_gpus", 1)),
            routing_mode=str(getattr(policy, "routing_mode", "dual_path")),
            use_tripool_vmm=bool(getattr(policy, "use_tripool_vmm", False)),
            use_scoped_vae=bool(getattr(policy, "use_scoped_vae", False)),
            kv_vmm_only=bool(getattr(policy, "kv_vmm_only", False)),
            allow_vmm_overflow=bool(getattr(policy, "allow_vmm_overflow", True)),
            super_pool_mib=int(getattr(policy, "super_pool_mib", 0)),
            fine_kv_pool_mib=int(getattr(policy, "fine_kv_pool_mib", 0)),
            super_handle_mib=int(getattr(policy, "super_handle_mib", 64)),
            transient_va_gib=int(getattr(policy, "transient_va_gib", 16)),
            kv_va_gib=int(getattr(policy, "kv_va_gib", 16)),
            gpu_memory_quota_mib=None if raw_q is None else float(raw_q),
            gpu_memory_fraction=None if raw_f is None else float(raw_f),
            use_idle_kv_swap=None if raw_swap is None else bool(raw_swap),
            kv_eviction_mode=str(getattr(policy, "kv_eviction_mode", "swap")),
        )


@dataclass(slots=True)
class HbmMemoryPlan:
    """Structured HBM memory plan preserving 100% OSDI '27 dictionary schema via `to_dict()`."""

    quota_constrained: bool = False
    quota_mib: float | None = None
    super_pool_mib: int = 0
    fine_kv_pool_mib: int = 0
    vmm_physical_pool_mib: int = 0
    cuda_nccl_reserve_mib: float = 0.0
    pytorch_cap_mib: float | None = None
    pytorch_memory_fraction: float | None = None
    pt_reserve_mib: int | None = None
    nccl_reserve_mib: int | None = None
    elastic_floor_mib: int | None = None
    max_pool_mib: float | None = None
    max_pool_bytes: int = 0
    allow_overflow: bool = False
    kv_swap_high_watermark: float = 0.85
    kv_swap_low_watermark: float = 0.65
    kv_swap_min_idle_s: float = 1.0
    prefer_kv_swap_over_expert_evict: bool = False
    arena2_40gb_scoped_vae: bool = False
    lazy_host_mirror: bool = False
    raw_plan: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.raw_plan)


@dataclass(slots=True)
class RuntimeBudgetPlanResult:
    """Resolved runtime memory plan, VMM construction kwargs, and initial pager alpha assignments."""

    plan: HbmMemoryPlan
    vmm_kwargs: dict[str, Any] | None = None
    pt_fraction: float | None = None
    apply_pt_fraction_now: bool = False
    lazy_d2d: bool = False
    vmm_initial_pool_mib: float = 0.0
    arena2_40gb_scoped_vae: bool = False
    initial_bound_alpha: float = 1.0
    initial_secondary_alpha: float = 0.0
    bind_secondary_pager: bool = False
    reset_vae_shape_defaults: bool = False


def compute_quota_reserve_mib(spec: BudgetPlanSpec, *, use_tripool_vmm: bool) -> float:
    """Resolve non-PyTorch CUDA/cuBLAS/cuDNN/NCCL reserve in MiB from `BudgetPlanSpec`."""
    if spec.cuda_reserve_mib is not None:
        return float(spec.cuda_reserve_mib)
    if callable(spec.cuda_reserve_fn):
        num_gpus = int(spec.num_gpus)
        try:
            return float(spec.cuda_reserve_fn(num_gpus, use_tripool_vmm=bool(use_tripool_vmm)))
        except TypeError:
            return float(spec.cuda_reserve_fn(num_gpus, bool(use_tripool_vmm)))
    return 0.0


def aligned_pager_mirror_mib(pager: Any | None, handle_mib: int) -> int:
    """Align a pager's total mirror footprint upward to `handle_mib` super-handle boundaries."""
    if pager is None or int(getattr(pager, "total_mirror_bytes", 0)) <= 0:
        return 0
    mirror_mib = int((int(pager.total_mirror_bytes) + MIB - 1) // MIB)
    return ((mirror_mib + handle_mib - 1) // handle_mib) * handle_mib


def compute_load_quota_fraction(spec: BudgetPlanSpec, *, total_dev_mib: float) -> float | None:
    """Compute baseline PyTorch memory fraction enforced prior to model weight loading."""
    load_frac: float | None = float(spec.gpu_memory_fraction) if spec.gpu_memory_fraction is not None else None
    raw_quota = spec.gpu_memory_quota_mib
    if raw_quota is not None and float(raw_quota) > 0.0 and total_dev_mib > 0.0:
        res_mib = compute_quota_reserve_mib(spec, use_tripool_vmm=spec.use_tripool_vmm)
        q_frac = min(1.0, max(0.05, max(256.0, float(raw_quota) - res_mib) / float(total_dev_mib)))
        load_frac = q_frac if load_frac is None else min(load_frac, q_frac)
    return load_frac


def plan_precomputed_vmm_budget(
    spec: BudgetPlanSpec,
    *,
    device_index: int,
    is_cuda: bool,
    total_dev_mib: float,
    free_dev_mib: float,
    base_pt_mib: float,
    pager: Any | None,
    secondary_pager: Any | None,
    rank: int,
    initial_alphas: dict[int, float] | None,
) -> RuntimeBudgetPlanResult:
    """Compute a `RuntimeBudgetPlanResult` via `spec.precomputed_plan_fn`."""
    assert spec.precomputed_plan_fn is not None
    max_stage_mirror_b = max(
        int(getattr(pager, "total_mirror_bytes", 0)) if pager is not None else 0,
        int(getattr(secondary_pager, "total_mirror_bytes", 0)) if secondary_pager is not None else 0,
    )
    raw_plan = spec.precomputed_plan_fn(
        total_dev_mib=float(total_dev_mib),
        free_dev_mib=float(free_dev_mib),
        base_pytorch_alloc_mib=float(base_pt_mib),
        mirror_bytes=int(max_stage_mirror_b),
        policy_super_pool_mib=int(spec.super_pool_mib),
        policy_fine_kv_pool_mib=int(spec.fine_kv_pool_mib),
        super_handle_mib=int(spec.super_handle_mib),
        allow_vmm_overflow=bool(spec.allow_vmm_overflow),
        gpu_memory_fraction=None if spec.gpu_memory_fraction is None else float(spec.gpu_memory_fraction),
        gpu_memory_quota_mib=None if spec.gpu_memory_quota_mib is None else float(spec.gpu_memory_quota_mib),
    )
    plan_dict = dict(raw_plan)
    quota_constrained = bool(plan_dict["quota_constrained"])
    pt_frac = float(plan_dict["pytorch_memory_fraction"]) if plan_dict.get("pytorch_memory_fraction") is not None else None
    lazy_d2d = bool(
        pager is not None
        and secondary_pager is None
        and bool(plan_dict["allow_overflow"])
        and callable(getattr(pager, "needs_lazy_d2d_migration", None))
        and pager.needs_lazy_d2d_migration()
    )
    vmm_initial_pool_mib = float(plan_dict["vmm_physical_pool_mib"])
    vmm_kwargs: dict[str, Any] = {
        "device": int(device_index),
        "super_pool_mib": (0 if lazy_d2d else int(plan_dict["super_pool_mib"])),
        "fine_kv_pool_mib": int(plan_dict["fine_kv_pool_mib"]),
        "super_handle_mib": int(spec.super_handle_mib),
        "transient_va_gib": int(spec.transient_va_gib),
        "kv_va_gib": int(spec.kv_va_gib),
        "allow_overflow": bool(plan_dict["allow_overflow"]),
    }

    alphas = initial_alphas or {}
    init_alpha = 1.0
    if pager is not None:
        use_elastic_split = bool(
            quota_constrained
            and secondary_pager is not None
            and int(spec.num_gpus) >= 2
            and str(spec.routing_mode) == "dual_path"
        )
        if not quota_constrained:
            init_alpha = 1.0
        elif use_elastic_split:
            init_alpha = 1.0 if (int(rank) % 2 == 1) else 0.0
        else:
            init_alpha = 0.0 if secondary_pager is not None else float(alphas.get(int(rank), 1.0))
        if quota_constrained and not bool(plan_dict["allow_overflow"]):
            max_fit = int(plan_dict["super_pool_mib"]) // max(1, int(pager.layer_stride_mib))
            init_alpha = min(init_alpha, min(1.0, float(max_fit) / float(max(1, int(pager.num_layers)))))

    sec_init = 0.0
    if secondary_pager is not None:
        sec_fit = secondary_pager.layers_fitting_bytes(int(plan_dict["super_pool_mib"]) * MIB)
        sec_init = (
            0.0
            if float(init_alpha) > 0.0
            else min(1.0, float(sec_fit) / float(max(1, int(secondary_pager.num_layers))))
        )

    plan_obj = HbmMemoryPlan(
        quota_constrained=quota_constrained,
        quota_mib=float(plan_dict["quota_mib"]) if plan_dict.get("quota_mib") is not None else None,
        super_pool_mib=int(plan_dict["super_pool_mib"]),
        fine_kv_pool_mib=int(plan_dict["fine_kv_pool_mib"]),
        vmm_physical_pool_mib=int(plan_dict["vmm_physical_pool_mib"]),
        cuda_nccl_reserve_mib=float(plan_dict.get("cuda_nccl_reserve_mib", 0.0) or 0.0),
        pytorch_cap_mib=float(plan_dict["pytorch_cap_mib"]) if plan_dict.get("pytorch_cap_mib") is not None else None,
        pytorch_memory_fraction=pt_frac,
        allow_overflow=bool(plan_dict["allow_overflow"]),
        lazy_host_mirror=lazy_d2d,
        raw_plan=plan_dict,
    )
    return RuntimeBudgetPlanResult(
        plan=plan_obj,
        vmm_kwargs=vmm_kwargs,
        pt_fraction=pt_frac,
        apply_pt_fraction_now=bool(is_cuda and pt_frac is not None),
        lazy_d2d=lazy_d2d,
        vmm_initial_pool_mib=vmm_initial_pool_mib,
        arena2_40gb_scoped_vae=False,
        initial_bound_alpha=float(init_alpha),
        initial_secondary_alpha=float(sec_init),
        bind_secondary_pager=True,
        reset_vae_shape_defaults=False,
    )


def plan_elastic_vmm_budget(
    spec: BudgetPlanSpec,
    *,
    device_index: int,
    is_cuda: bool,
    free_drv: int,
    total_drv: int,
    total_dev_mib: float,
    base_pt_mib: float,
    unused_reserved_b: int,
    quota_mib: float | None,
    pager: Any | None,
    rank: int,
    initial_alphas: dict[int, float] | None,
) -> RuntimeBudgetPlanResult:
    """Compute a `RuntimeBudgetPlanResult` for strict-quota or elastic-overflow TriPool-VMM regimes."""
    eff_super_mib = int(spec.super_pool_mib)
    eff_fine_mib = int(spec.fine_kv_pool_mib)
    eff_allow_overflow = bool(spec.allow_vmm_overflow)
    max_pool_b = 0
    eff_pt_frac: float | None = None
    eff_kv_high_wm, eff_kv_low_wm, eff_kv_min_idle_s, eff_prefer_kv_swap = 0.85, 0.65, 1.0, False
    enable_40gb_arena2_vae = False
    handle_mib = max(2, int(spec.super_handle_mib))
    cuda_reserve_mib = 0.0
    pt_cap_mib: float | None = None
    pt_reserve_mib: int | None = None
    nccl_res: int | None = None
    elastic_floor_mib: int | None = None

    lazy_d2d = bool(
        pager is not None
        and callable(getattr(pager, "needs_lazy_d2d_migration", None))
        and pager.needs_lazy_d2d_migration()
    )
    unfreed_exp_b = (
        int(pager.unfreed_param_bytes())
        if (lazy_d2d and callable(getattr(pager, "unfreed_param_bytes", None)))
        else 0
    )

    if quota_mib is not None:
        eff_allow_overflow = False
        cuda_reserve_mib = compute_quota_reserve_mib(spec, use_tripool_vmm=True)
        if pager is not None:
            aligned_m = aligned_pager_mirror_mib(pager, handle_mib)
            if aligned_m > 0:
                eff_super_mib = aligned_m
            min_pt_act = 2048.0 if int(spec.num_gpus) < 2 else 2560.0
            rem_fine = max(256.0, quota_mib - base_pt_mib - min_pt_act - float(eff_super_mib) - cuda_reserve_mib)
            eff_fine_mib = min(
                max(256, min(2048, eff_fine_mib)) if eff_fine_mib > 0 else 512,
                max(256, (int(rem_fine) // 64) * 64),
            )
            init_pool_mib = eff_super_mib + eff_fine_mib
        else:
            eff_super_mib = 0
            rem_fine = max(64.0, quota_mib - base_pt_mib - 1536.0 - cuda_reserve_mib)
            eff_fine_mib = min(
                max(256, min(2048, eff_fine_mib)) if eff_fine_mib > 0 else 1024,
                max(64, (int(rem_fine) // 64) * 64),
            )
            init_pool_mib = eff_fine_mib
        pt_cap_mib = max(256.0, quota_mib - float(init_pool_mib) - cuda_reserve_mib)
        max_pool_b = int(init_pool_mib) * MIB
        if is_cuda and total_dev_mib > 0.0:
            eff_pt_frac = min(1.0, max(0.05, pt_cap_mib / total_dev_mib))
        plan_dict: dict[str, Any] = {
            "quota_constrained": True,
            "quota_mib": round(quota_mib, 2),
            "super_pool_mib": int(eff_super_mib),
            "fine_kv_pool_mib": int(eff_fine_mib),
            "vmm_physical_pool_mib": int(init_pool_mib),
            "cuda_nccl_reserve_mib": round(cuda_reserve_mib, 2),
            "pytorch_cap_mib": round(pt_cap_mib, 2),
            "allow_overflow": False,
            "prefer_kv_swap_over_expert_evict": False,
        }
    elif (pager is not None or spec.kv_vmm_only) and eff_allow_overflow and is_cuda and int(total_drv) > 0:
        nccl_res = (
            (768 + 64 * max(0, int(spec.num_gpus) - 8))
            if (int(spec.num_gpus) >= 2 and str(spec.routing_mode) in ("dual_path", "static_nccl_fission"))
            else 0
        )
        aligned_m = aligned_pager_mirror_mib(pager, handle_mib)
        if aligned_m > 0:
            eff_super_mib = min(eff_super_mib, aligned_m)
        env_a2 = (
            bool(spec.enable_40gb_arena2_vae)
            if spec.enable_40gb_arena2_vae is not None
            else (((os.environ.get("MORPHSERVE_40GB_ARENA2_VAE") or "").strip() or "0").lower() in ("1", "true", "yes"))
        )
        enable_40gb_arena2_vae = bool(env_a2 and pager is not None and spec.use_scoped_vae)
        if enable_40gb_arena2_vae:
            raw_pt_res = (
                int(spec.arena2_40gb_pt_reserve_mib)
                if spec.arena2_40gb_pt_reserve_mib is not None
                else int(((os.environ.get("MORPHSERVE_40GB_PT_RESERVE_MIB") or "").strip() or "4608"))
            )
            pt_reserve_mib = max(2048, raw_pt_res)
        else:
            pt_reserve_mib = (6912 if nccl_res > 0 else 7168) if pager is not None else 6656
        headroom_b = (nccl_res + pt_reserve_mib) * MIB
        avail_drv_b = int(free_drv) + max(0, int(unused_reserved_b)) + unfreed_exp_b
        rem_safe = max(256, max(eff_super_mib + 256, int(max(0, avail_drv_b - headroom_b) // MIB)) - eff_super_mib)
        if pager is not None:
            eff_fine_mib = min(
                rem_safe,
                min(8192, max(eff_fine_mib, max(256, (rem_safe // handle_mib) * handle_mib))),
            )
            init_pool_mib = eff_super_mib + eff_fine_mib
            if enable_40gb_arena2_vae:
                elastic_floor_mib = int(nccl_res + pt_reserve_mib)
                max_pool_b = (init_pool_mib * MIB) if rem_safe <= 8192 else max(init_pool_mib * MIB, avail_drv_b - headroom_b)
            else:
                elastic_floor_mib = int(nccl_res + 2816)
                max_pool_b = max(init_pool_mib * MIB, avail_drv_b - elastic_floor_mib * MIB)
        else:
            eff_fine_mib = min(max(eff_fine_mib, 1024), rem_safe)
            init_pool_mib = eff_super_mib + eff_fine_mib
            elastic_floor_mib = int(nccl_res + 2816)
            max_pool_b = max(init_pool_mib * MIB, avail_drv_b - elastic_floor_mib * MIB)
        eff_kv_high_wm, eff_kv_low_wm, eff_kv_min_idle_s, eff_prefer_kv_swap = (
            1.0,
            0.99,
            2.0,
            bool(pager is not None),
        )
        plan_dict = {
            "quota_constrained": False,
            "super_pool_mib": int(eff_super_mib),
            "fine_kv_pool_mib": int(eff_fine_mib),
            "vmm_physical_pool_mib": int(init_pool_mib),
            "pt_reserve_mib": int(pt_reserve_mib),
            "nccl_reserve_mib": int(nccl_res),
            "elastic_floor_mib": int(elastic_floor_mib),
            "max_pool_mib": round(float(max_pool_b) / MIB, 2),
            "allow_overflow": True,
            "kv_swap_high_watermark": eff_kv_high_wm,
            "kv_swap_low_watermark": eff_kv_low_wm,
            "kv_swap_min_idle_s": eff_kv_min_idle_s,
            "prefer_kv_swap_over_expert_evict": eff_prefer_kv_swap,
            "arena2_40gb_scoped_vae": enable_40gb_arena2_vae,
            "lazy_host_mirror": bool(lazy_d2d),
        }
    else:
        init_pool_mib = eff_super_mib + eff_fine_mib
        plan_dict = {
            "quota_constrained": False,
            "super_pool_mib": int(eff_super_mib),
            "fine_kv_pool_mib": int(eff_fine_mib),
            "vmm_physical_pool_mib": int(init_pool_mib),
            "allow_overflow": bool(eff_allow_overflow),
        }

    init_super_for_vmm = 0 if (lazy_d2d and eff_allow_overflow) else eff_super_mib
    vmm_kwargs: dict[str, Any] = {
        "device": int(device_index),
        "super_pool_mib": init_super_for_vmm,
        "fine_kv_pool_mib": eff_fine_mib,
        "super_handle_mib": int(spec.super_handle_mib),
        "transient_va_gib": int(spec.transient_va_gib),
        "kv_va_gib": int(spec.kv_va_gib),
        "allow_overflow": eff_allow_overflow,
        "kv_swap_high_watermark": eff_kv_high_wm,
        "kv_swap_low_watermark": eff_kv_low_wm,
        "kv_swap_min_idle_s": eff_kv_min_idle_s,
        "max_pool_bytes": max_pool_b,
        "prefer_kv_swap_over_expert_evict": eff_prefer_kv_swap,
        "kv_vmm_only": bool(spec.kv_vmm_only),
    }

    alphas = initial_alphas or {}
    init_alpha = float(alphas.get(int(rank), 1.0)) if pager is not None else 1.0
    plan_obj = HbmMemoryPlan(
        quota_constrained=bool(plan_dict["quota_constrained"]),
        quota_mib=quota_mib,
        super_pool_mib=int(eff_super_mib),
        fine_kv_pool_mib=int(eff_fine_mib),
        vmm_physical_pool_mib=int(init_pool_mib),
        cuda_nccl_reserve_mib=float(cuda_reserve_mib),
        pytorch_cap_mib=pt_cap_mib,
        pytorch_memory_fraction=eff_pt_frac,
        pt_reserve_mib=pt_reserve_mib,
        nccl_reserve_mib=nccl_res,
        elastic_floor_mib=elastic_floor_mib,
        max_pool_mib=round(float(max_pool_b) / MIB, 2) if max_pool_b > 0 else None,
        max_pool_bytes=int(max_pool_b),
        allow_overflow=bool(eff_allow_overflow),
        kv_swap_high_watermark=eff_kv_high_wm,
        kv_swap_low_watermark=eff_kv_low_wm,
        kv_swap_min_idle_s=eff_kv_min_idle_s,
        prefer_kv_swap_over_expert_evict=eff_prefer_kv_swap,
        arena2_40gb_scoped_vae=enable_40gb_arena2_vae,
        lazy_host_mirror=bool(lazy_d2d),
        raw_plan=plan_dict,
    )
    return RuntimeBudgetPlanResult(
        plan=plan_obj,
        vmm_kwargs=vmm_kwargs,
        pt_fraction=eff_pt_frac,
        apply_pt_fraction_now=bool(eff_pt_frac is not None),
        lazy_d2d=bool(lazy_d2d),
        vmm_initial_pool_mib=float(init_pool_mib),
        arena2_40gb_scoped_vae=bool(enable_40gb_arena2_vae),
        initial_bound_alpha=float(init_alpha),
        initial_secondary_alpha=0.0,
        bind_secondary_pager=False,
        reset_vae_shape_defaults=True,
    )


def plan_runtime_memory_budget(
    spec: BudgetPlanSpec,
    *,
    device_index: int,
    is_cuda: bool,
    free_drv: int,
    total_drv: int,
    total_dev_mib: float,
    free_dev_mib: float,
    base_pt_mib: float,
    unused_reserved_b: int,
    pager: Any | None = None,
    secondary_pager: Any | None = None,
    rank: int = 0,
    initial_alphas: dict[int, float] | None = None,
) -> RuntimeBudgetPlanResult:
    """Unified Layer-4 runtime memory budget planner across all OSDI '27 VMM & non-VMM regimes."""
    raw_quota_mib = spec.gpu_memory_quota_mib
    raw_frac = spec.gpu_memory_fraction
    quota_mib = float(raw_quota_mib) if (raw_quota_mib is not None and float(raw_quota_mib) > 0.0) else None
    if quota_mib is None and raw_frac is not None and float(raw_frac) < 0.999:
        quota_mib = total_dev_mib * float(raw_frac)
    quota_constrained = quota_mib is not None

    if spec.precomputed_plan_fn is not None:
        if spec.use_tripool_vmm and not spec.kv_vmm_only:
            return plan_precomputed_vmm_budget(
                spec,
                device_index=device_index,
                is_cuda=is_cuda,
                total_dev_mib=total_dev_mib,
                free_dev_mib=free_dev_mib,
                base_pt_mib=base_pt_mib,
                pager=pager,
                secondary_pager=secondary_pager,
                rank=rank,
                initial_alphas=initial_alphas,
            )
        return RuntimeBudgetPlanResult(
            plan=HbmMemoryPlan(quota_constrained=quota_constrained, quota_mib=quota_mib, raw_plan={}),
        )

    if spec.use_tripool_vmm:
        return plan_elastic_vmm_budget(
            spec,
            device_index=device_index,
            is_cuda=is_cuda,
            free_drv=free_drv,
            total_drv=total_drv,
            total_dev_mib=total_dev_mib,
            base_pt_mib=base_pt_mib,
            unused_reserved_b=unused_reserved_b,
            quota_mib=quota_mib,
            pager=pager,
            rank=rank,
            initial_alphas=initial_alphas,
        )

    if quota_mib is not None and is_cuda and total_dev_mib > 0.0:
        cuda_reserve_mib = compute_quota_reserve_mib(spec, use_tripool_vmm=False)
        pt_cap_mib = max(256.0, quota_mib - cuda_reserve_mib)
        pt_frac = min(1.0, max(0.05, pt_cap_mib / total_dev_mib))
        plan_dict = {
            "quota_constrained": True,
            "quota_mib": round(quota_mib, 2),
            "super_pool_mib": 0,
            "fine_kv_pool_mib": 0,
            "vmm_physical_pool_mib": 0,
            "cuda_nccl_reserve_mib": round(cuda_reserve_mib, 2),
            "pytorch_cap_mib": round(pt_cap_mib, 2),
            "allow_overflow": False,
        }
        return RuntimeBudgetPlanResult(
            plan=HbmMemoryPlan(
                quota_constrained=True,
                quota_mib=quota_mib,
                cuda_nccl_reserve_mib=cuda_reserve_mib,
                pytorch_cap_mib=pt_cap_mib,
                pytorch_memory_fraction=pt_frac,
                allow_overflow=False,
                raw_plan=plan_dict,
            ),
            pt_fraction=pt_frac,
            apply_pt_fraction_now=True,
        )

    return RuntimeBudgetPlanResult(
        plan=HbmMemoryPlan(quota_constrained=quota_constrained, quota_mib=quota_mib, raw_plan={}),
    )


__all__ = [
    "BudgetPlanSpec",
    "GIB",
    "HbmMemoryPlan",
    "MIB",
    "RuntimeBudgetPlanResult",
    "_compute_vmm_available_kv_bytes",
    "_invoke_vmm_factory",
    "aligned_pager_mirror_mib",
    "compute_load_quota_fraction",
    "compute_quota_reserve_mib",
    "compute_vmm_available_kv_bytes",
    "plan_elastic_vmm_budget",
    "plan_precomputed_vmm_budget",
    "plan_runtime_memory_budget",
]
