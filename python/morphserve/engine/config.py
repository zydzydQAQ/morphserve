"""Policy configurations, preset/ablation builders, `RunWindowOptions`, and `WorkerBudgetPlanner`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
import json
import os
from pathlib import Path
from typing import Any

from morphserve.router.topology import default_operator_profile

VALID_POLICIES = (
    "morphserve",
    "monolithic_dp",
    "monolithic_kv_swap",
    "twostage_shm",
    "static_nccl_fission",
    "prism_tetriserve_coloc",
    "naive_host_offload",
)
MAIN_QPS_POLICIES = (
    "morphserve",
    "monolithic_dp",
    "monolithic_kv_swap",
    "static_nccl_fission",
    "prism_tetriserve_coloc",
)
STATIC_SPLIT_POLICIES = ("static_2und_6gen", "static_4und_4gen", "static_6und_2gen")
VARIANT_POLICIES = (
    "morphserve_kv_recompute",
    "static_nccl_fission_kvswap",
    "static_2u6g_kvswap",
    "static_4u4g_kvswap",
    "static_6u2g_kvswap",
    "graceful_admission_coloc",
    "prism_tetriserve_whole_turn",
    "prism_tetriserve_wt_guard",
    "prism_tetriserve_wt_queue",
    "prism_tetriserve_cow",
    "no_dit_slo_guard",
    "no_m2_dual_path",
    "no_m2_dualpath",
    "no_m2_pacer_numa",
    "no_pacer_only",
    "no_numa_only",
    "no_substep_preempt",
    "no_queue_sched",
)
SELECTABLE_POLICIES = (*VALID_POLICIES, *STATIC_SPLIT_POLICIES, *VARIANT_POLICIES)


def is_valid_policy_name(policy_name: str) -> bool:
    """Return True if `policy_name` is a supported primary, static-split, or variant preset."""
    return str(policy_name) in SELECTABLE_POLICIES


_COERCE_FIELDS: tuple[tuple[type, tuple[str, ...]], ...] = (
    (
        bool,
        (
            "allow_cascade_cfg_split",
            "use_idle_kv_swap",
            "batch_invariant_decode",
            "enable_work_stealing",
            "enable_speculative_loopback",
            "enable_soft_role_affinity",
            "enable_graceful_admission_control",
            "enable_dit_slo_preempt_guard",
        ),
    ),
    (str, ("think_time_dist", "ar_tpot_slo_mode", "steady_window_mode", "cost_model_mode", "gpu_queue_mode", "kv_eviction_mode")),
    (float, ("dit_slo_scale_k", "think_time_median_s", "think_time_sigma", "warmup_window_s", "steady_window_s", "cooldown_s", "gpu_queue_max_aging_ms")),
    (int, ("gpu_queue_max_bypasses",)),
)


def _serialize_overrides(overrides: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in overrides.items():
        if k == "initial_alphas" and isinstance(v, Mapping):
            out[k] = {str(rk): float(rv) for rk, rv in v.items()}
        elif isinstance(v, tuple):
            out[k] = list(v)
        elif isinstance(v, Path):
            out[k] = str(v)
        else:
            out[k] = v
    return out


def _parse_named_policy_list(raw: Any) -> list[tuple[str, "EnginePolicyConfig"]]:
    if isinstance(raw, Mapping):
        return [(str(k), EnginePolicyConfig.from_dict(v)) for k, v in raw.items()]
    out: list[tuple[str, EnginePolicyConfig]] = []
    for item in raw:
        if isinstance(item, Mapping):
            name = str(item.get("name") or item.get("label") or item["policy_name"])
            out.append((name, EnginePolicyConfig.from_dict(item.get("config") or item.get("policy") or item)))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out.append((str(item[0]), EnginePolicyConfig.from_dict(item[1])))
    return out


@dataclass
class EnginePolicyConfig:
    """Feature-toggle matrix implementing MorphServe and all 5 comparison baselines on one unified engine."""

    policy_name: str
    num_gpus: int = 8
    model_family: str = "bagel"  # "bagel" | "internvl_u" | "synthetic"
    cptg_arch_override: str | None = None
    vendor_dir: str | None = None
    routing_mode: str = "dual_path"  # "dual_path" | "sticky_least_loaded" | "twostage_shm" | "static_nccl_fission"
    use_tripool_vmm: bool = True
    use_expert_pager: bool = True
    use_scoped_vae: bool = True
    use_shared_numa_mirror: bool = True
    use_h2d_pacer: bool = True
    use_module3_cow_loopback: bool = True
    use_cow_cfg: bool | None = None
    use_gpu_loopback: bool | None = None
    lazy_host_mirror: bool | None = None
    allow_cascade_cfg_split: bool = False
    use_naive_offload: bool = False
    use_idle_kv_swap: bool = False
    kv_vmm_only: bool = False
    batch_invariant_decode: bool = False
    enable_work_stealing: bool = True
    enable_speculative_loopback: bool = False
    enable_soft_role_affinity: bool = False
    enable_graceful_admission_control: bool = False
    enable_dit_slo_preempt_guard: bool = False
    preemption_mode: str = "layer_chunk"  # "non_preemptive" | "step_preemptive" | "step_preemptive_whole_turn" | "layer_chunk"
    cost_model_mode: str = "atlas_3d"  # "atlas_3d" | "pipeline_analytical" | "legacy_analytical"
    gpu_queue_mode: str = "memory_slack"  # "memory_slack" | "fcfs"
    gpu_queue_max_aging_ms: float = 45000.0
    gpu_queue_max_bypasses: int = 5
    kv_eviction_mode: str = "swap"  # "swap" | "recompute"
    max_ar_batch_size: int = 8
    static_und_ranks: tuple[int, ...] = ()
    static_gen_ranks: tuple[int, ...] = ()
    initial_alphas: dict[int, float] = field(default_factory=dict)

    slo_scale_k: float = 2.0
    dit_slo_scale_k: float = 3.0
    ar_tpot_slo_ms: float = 101.40
    ar_ttft_slo_ms: float = 1500.0
    dit_512_slo_ms: float = 14916.30
    dit_1024_slo_ms: float = 57219.60
    dit_turn_slo_override_ms: float | None = None
    max_oom_retries: int = 1
    inter_turn_think_s_range: tuple[float, float] = (2.0, 25.0)
    think_time_dist: str = "lognormal"
    think_time_median_s: float = 6.0
    think_time_sigma: float = 0.75
    ar_tpot_slo_mode: str = "turn_p95"
    steady_window_mode: str = "time"
    warmup_window_s: float = 60.0
    steady_window_s: float = 150.0
    cooldown_s: float = 30.0
    steady_state_trim_frac: float = 0.15
    gpu_memory_fraction: float | None = None
    gpu_memory_quota_mib: float | None = None

    super_pool_mib: int = 14336
    fine_kv_pool_mib: int = 256
    super_handle_mib: int = 64
    transient_va_gib: int = 16
    kv_va_gib: int = 16
    allow_vmm_overflow: bool = True

    @property
    def cptg_architecture(self) -> str:
        if self.cptg_arch_override is not None:
            return self.cptg_arch_override
        return "bridge_mllm_dit" if self.model_family == "internvl_u" else "tight_mot"

    @property
    def eff_use_cow_cfg(self) -> bool:
        return bool(self.use_module3_cow_loopback if self.use_cow_cfg is None else self.use_cow_cfg)

    @property
    def eff_use_gpu_loopback(self) -> bool:
        return bool(self.use_module3_cow_loopback if self.use_gpu_loopback is None else self.use_gpu_loopback)

    def dit_turn_slo_for(self, height: int, steps: int = 20, k: float | None = None) -> float:
        if self.dit_turn_slo_override_ms is not None and k is None:
            return float(self.dit_turn_slo_override_ms)
        return default_operator_profile().dit_turn_slo_ms(
            height=height, k=self.dit_slo_scale_k if k is None else float(k),
            model_family="internvl_u" if self.model_family == "internvl_u" else "bagel", steps=steps,
        )

    def ar_ttft_slo_for(self, has_image: bool, num_images: int = 0, image_res: int = 512, k: float | None = None) -> float:
        return default_operator_profile().ar_ttft_slo_for(
            has_image=has_image, num_images=num_images, image_res=image_res,
            k=self.slo_scale_k if k is None else float(k),
            model_family="internvl_u" if self.model_family == "internvl_u" else "bagel",
        )

    def role_of(self, rank: int) -> str:
        if self.static_und_ranks and rank in self.static_und_ranks:
            return "und"
        if self.static_gen_ranks and rank in self.static_gen_ranks:
            return "gen"
        alpha = self.initial_alphas.get(rank, 1.0)
        if alpha >= 0.99:
            return "gen" if not self.use_expert_pager else "hybrid"
        return "und" if alpha <= 0.01 else "hybrid"

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["initial_alphas"] = {str(k): float(v) for k, v in self.initial_alphas.items()}
        raw["static_und_ranks"] = [int(x) for x in self.static_und_ranks]
        raw["static_gen_ranks"] = [int(x) for x in self.static_gen_ranks]
        raw["inter_turn_think_s_range"] = [float(self.inter_turn_think_s_range[0]), float(self.inter_turn_think_s_range[1])]
        return raw

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "EnginePolicyConfig":
        return cls.from_dict(json.loads(raw))

    def with_overrides(self, **overrides: Any) -> "EnginePolicyConfig":
        return replace(self, **overrides) if overrides else self

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnginePolicyConfig":
        d = dict(data)
        d["initial_alphas"] = {int(k): float(v) for k, v in (d.get("initial_alphas") or {}).items()}
        d["static_und_ranks"] = tuple(int(x) for x in (d.get("static_und_ranks") or ()))
        d["static_gen_ranks"] = tuple(int(x) for x in (d.get("static_gen_ranks") or ()))
        tr = d.get("inter_turn_think_s_range")
        d["inter_turn_think_s_range"] = (2.0, 25.0) if tr is None else (float(tr[0]), float(tr[1]))
        for cast, keys in _COERCE_FIELDS:
            for k in keys:
                if k in d:
                    if d[k] is None:
                        d.pop(k)
                    else:
                        d[k] = cast(d[k])
        if "max_ar_batch_size" in d:
            if d["max_ar_batch_size"] is None:
                d.pop("max_ar_batch_size")
            else:
                d["max_ar_batch_size"] = max(1, int(d["max_ar_batch_size"]))
        return cls(**d)

    @classmethod
    def from_preset(cls, policy_name: str, num_gpus: int = 8, **overrides: Any) -> "EnginePolicyConfig":
        from morphserve._core import control_rpc

        policy = cls.from_dict(
            control_rpc("policy.from_preset", {"policy_name": str(policy_name), "num_gpus": int(num_gpus), "overrides": _serialize_overrides(overrides)})
        )
        return _apply_env_op_profile_slos(policy, overrides)


def _apply_env_op_profile_slos(policy: EnginePolicyConfig, explicit_overrides: Mapping[str, Any]) -> EnginePolicyConfig:
    """Apply `MORPHSERVE_OP_PROFILE_JSON` solo-calibrated SLO anchors symmetrically unless explicitly overridden."""
    if not os.environ.get("MORPHSERVE_OP_PROFILE_JSON", "").strip():
        return policy
    fam = "internvl_u" if policy.model_family == "internvl_u" else "bagel"
    prof = default_operator_profile()
    ar_slos = prof.slo_thresholds_ms(k=float(policy.slo_scale_k), model_family=fam)
    dit_slos = prof.slo_thresholds_ms(k=float(policy.dit_slo_scale_k), model_family=fam)
    updates: dict[str, Any] = {}
    if "ar_tpot_slo_ms" not in explicit_overrides:
        updates["ar_tpot_slo_ms"] = float(ar_slos["ar_tpot_slo_ms"])
    if "ar_ttft_slo_ms" not in explicit_overrides:
        updates["ar_ttft_slo_ms"] = float(ar_slos["ar_ttft_slo_ms"])
    if "dit_512_slo_ms" not in explicit_overrides:
        updates["dit_512_slo_ms"] = float(dit_slos["dit_512_slo_ms"])
    if "dit_1024_slo_ms" not in explicit_overrides:
        updates["dit_1024_slo_ms"] = float(dit_slos["dit_1024_slo_ms"])
    return replace(policy, **updates) if updates else policy


@dataclass(frozen=True)
class RunWindowOptions:
    """Per-run think-time, steady-state window, and SLO overrides for `MorphServeClusterEngine.run_suite`."""

    inter_turn_think_s_range: tuple[float, float] | None = None
    think_time_dist: str | None = None
    think_time_median_s: float | None = None
    think_time_sigma: float | None = None
    steady_window_mode: str | None = None
    warmup_window_s: float | None = None
    steady_window_s: float | None = None
    cooldown_s: float | None = None
    steady_state_trim_frac: float | None = None
    slo_scale_k: float | None = None
    dit_slo_scale_k: float | None = None
    ar_tpot_slo_mode: str | None = None

    def apply_to_policy(self, policy: EnginePolicyConfig) -> EnginePolicyConfig:
        updates: dict[str, Any] = {}
        if self.inter_turn_think_s_range is not None:
            updates["inter_turn_think_s_range"] = (float(self.inter_turn_think_s_range[0]), float(self.inter_turn_think_s_range[1]))
        for k, cast in (
            ("think_time_dist", str), ("think_time_median_s", float), ("think_time_sigma", float),
            ("steady_window_mode", str), ("warmup_window_s", float), ("steady_window_s", float),
            ("cooldown_s", float), ("steady_state_trim_frac", float), ("ar_tpot_slo_mode", str),
        ):
            v = getattr(self, k)
            if v is not None:
                updates[k] = cast(v)
        fam = "internvl_u" if policy.model_family == "internvl_u" else "bagel"
        if self.slo_scale_k is not None:
            k_ar = float(self.slo_scale_k)
            slos = default_operator_profile().slo_thresholds_ms(k=k_ar, model_family=fam)
            updates.update(slo_scale_k=k_ar, ar_ttft_slo_ms=slos["ar_ttft_slo_ms"], ar_tpot_slo_ms=slos["ar_tpot_slo_ms"])
        if self.dit_slo_scale_k is not None:
            k_dit = float(self.dit_slo_scale_k)
            slos = default_operator_profile().slo_thresholds_ms(k=k_dit, model_family=fam)
            updates.update(dit_slo_scale_k=k_dit, dit_512_slo_ms=slos["dit_512_slo_ms"], dit_1024_slo_ms=slos["dit_1024_slo_ms"])
        return replace(policy, **updates) if updates else policy


def build_ablation_configs(num_gpus: int = 8, **overrides: Any) -> list[tuple[str, EnginePolicyConfig]]:
    from morphserve._core import control_rpc

    raw = _parse_named_policy_list(control_rpc("policy.ablations", {"num_gpus": int(num_gpus), "overrides": _serialize_overrides(overrides)}))
    return [(name, _apply_env_op_profile_slos(cfg, overrides)) for name, cfg in raw]


def build_static_split_configs(num_gpus: int = 8, **overrides: Any) -> list[tuple[str, EnginePolicyConfig]]:
    from morphserve._core import control_rpc

    raw = _parse_named_policy_list(control_rpc("policy.static_splits", {"num_gpus": int(num_gpus), "overrides": _serialize_overrides(overrides)}))
    return [(name, _apply_env_op_profile_slos(cfg, overrides)) for name, cfg in raw]


def bagel_quota_cuda_reserve_mib(num_gpus: int, *, use_tripool_vmm: bool = False) -> float:
    """Empirically grounded non-PyTorch CUDA/cuBLAS/cuDNN/NCCL + pinned-DMA/VMM reserve for BAGEL quotas."""
    from morphserve._core import bagel_quota_cuda_reserve_mib as _core_bagel_quota_cuda_reserve_mib

    return _core_bagel_quota_cuda_reserve_mib(int(num_gpus), use_tripool_vmm=bool(use_tripool_vmm))


def internvlu_quota_cuda_reserve_mib(num_gpus: int, *, use_tripool_vmm: bool = False) -> float:
    """Empirically grounded non-PyTorch CUDA/cuBLAS/cuDNN/NCCL + pinned-DMA/VMM reserve for InternVL-U quotas."""
    from morphserve._core import internvlu_quota_cuda_reserve_mib as _core_internvlu_quota_cuda_reserve_mib

    return _core_internvlu_quota_cuda_reserve_mib(int(num_gpus), use_tripool_vmm=bool(use_tripool_vmm))


class WorkerBudgetPlanner:
    """Public Python adapter over C++17 `morphserve::control::WorkerBudgetPlanner` (`budget.*` RPCs)."""

    @staticmethod
    def compute_internvlu_memory_plan(
        *,
        total_dev_mib: float,
        free_dev_mib: float,
        base_pytorch_alloc_mib: float,
        mirror_bytes: int,
        policy_super_pool_mib: int,
        policy_fine_kv_pool_mib: int,
        super_handle_mib: int = 64,
        allow_vmm_overflow: bool = True,
        gpu_memory_fraction: float | None = None,
        gpu_memory_quota_mib: float | None = None,
    ) -> dict[str, Any]:
        from morphserve._core import control_rpc

        return control_rpc(
            "budget.internvlu_plan",
            {
                "total_dev_mib": float(total_dev_mib),
                "free_dev_mib": float(free_dev_mib),
                "base_pytorch_alloc_mib": float(base_pytorch_alloc_mib),
                "mirror_bytes": int(mirror_bytes),
                "policy_super_pool_mib": int(policy_super_pool_mib),
                "policy_fine_kv_pool_mib": int(policy_fine_kv_pool_mib),
                "super_handle_mib": int(super_handle_mib),
                "allow_vmm_overflow": bool(allow_vmm_overflow),
                "gpu_memory_fraction": None if gpu_memory_fraction is None else float(gpu_memory_fraction),
                "gpu_memory_quota_mib": None if gpu_memory_quota_mib is None else float(gpu_memory_quota_mib),
            },
        )

    @staticmethod
    def compute_internvlu_quota_overrides(
        policy_name: str,
        num_gpus: int,
        vendor_dir: str | Path,
        *,
        constrained_gib: float = 12.0,
        total_gpu_gib: float = 40.0,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        from morphserve._core import control_rpc

        out = control_rpc(
            "budget.internvlu_quota_overrides",
            {"policy_name": str(policy_name), "num_gpus": int(num_gpus), "vendor_dir": str(vendor_dir), "constrained_gib": float(constrained_gib), "total_gpu_gib": float(total_gpu_gib)},
        )
        ov = dict(out["overrides"])
        tr = ov.get("inter_turn_think_s_range")
        if isinstance(tr, list) and len(tr) == 2:
            ov["inter_turn_think_s_range"] = (float(tr[0]), float(tr[1]))
        if isinstance(ov.get("initial_alphas"), Mapping):
            ov["initial_alphas"] = {int(k): float(v) for k, v in ov["initial_alphas"].items()}
        return ov, dict(out.get("budget") or out["budget_plan"])

    @staticmethod
    def verify_internvlu_memory_quota(run_result: Mapping[str, Any], policy: EnginePolicyConfig, *, constrained_gib: float = 12.0) -> dict[str, Any]:
        from morphserve._core import control_rpc

        return control_rpc("budget.verify_internvlu_quota", {"run_result": dict(run_result), "policy": policy.to_dict(), "constrained_gib": float(constrained_gib)})

    @staticmethod
    def compute_bagel_quota_overrides(policy_name: str, num_gpus: int, *, constrained_gib: float = 32.0) -> tuple[dict[str, Any], dict[str, float]]:
        """Compute honest per-GPU quota overrides for constrained-memory BAGEL experiments."""
        from morphserve._core import control_rpc

        out = control_rpc(
            "budget.bagel_quota_overrides",
            {"policy_name": str(policy_name), "num_gpus": int(num_gpus), "constrained_gib": float(constrained_gib)},
        )
        return dict(out["overrides"]), {str(k): float(v) for k, v in out["budget"].items()}

    @staticmethod
    def verify_bagel_memory_quota(run_result: Mapping[str, Any], policy: EnginePolicyConfig, *, constrained_gib: float = 32.0) -> dict[str, Any]:
        from morphserve._core import control_rpc

        return control_rpc(
            "budget.verify_bagel_quota",
            {"run_result": dict(run_result), "policy": policy.to_dict(), "constrained_gib": float(constrained_gib)},
        )


__all__ = [
    "EnginePolicyConfig",
    "MAIN_QPS_POLICIES",
    "RunWindowOptions",
    "SELECTABLE_POLICIES",
    "STATIC_SPLIT_POLICIES",
    "VALID_POLICIES",
    "VARIANT_POLICIES",
    "WorkerBudgetPlanner",
    "bagel_quota_cuda_reserve_mib",
    "build_ablation_configs",
    "build_static_split_configs",
    "internvlu_quota_cuda_reserve_mib",
    "is_valid_policy_name",
]
