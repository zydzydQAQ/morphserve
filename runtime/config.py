"""Minimal orthogonal configuration dataclasses for Crossfade.

Three frozen dataclasses:
- `VmmConfig`: TriPool-VMM memory pool, paging, and lossless kernel toggles.
- `PreemptConfig`: Sub-step EDF preemption parameters.
- `ClusterConfig`: Cluster topology, routing mode, queue scheduling, and fleet role layout.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any

from . import control_ext, vmm_ext

MIB = 1024**2
GIB = 1024**3
DEFAULT_KV_FREE_FALLBACK_BYTES = 16 * GIB
DEFAULT_STREAM_CHUNK_BYTES = 32 * MIB


def to_cpp_arch(arch: str) -> Any:
    c = control_ext()
    return c.CptgArch.BRIDGE_MLLM_DIT if str(arch) == "bridge_mllm_dit" else c.CptgArch.TIGHT_MOT


def to_cpp_model_family(family: str) -> Any:
    c = control_ext()
    mapping = {
        "bagel": c.ModelFamily.BAGEL,
        "internvl_u": c.ModelFamily.INTERNVL_U,
        "synthetic": c.ModelFamily.SYNTHETIC,
    }
    return mapping.get(str(family), c.ModelFamily.BAGEL)


def to_cpp_modality(modality: str) -> Any:
    c = control_ext()
    mapping = {
        "ar_only": c.ModalityPlan.AR_ONLY,
        "ar": c.ModalityPlan.AR_ONLY,
        "cot_then_dit": c.ModalityPlan.COT_THEN_DIT,
        "dit_t2i": c.ModalityPlan.DIT_T2I,
        "dit": c.ModalityPlan.DIT_T2I,
        "dit_edit": c.ModalityPlan.DIT_EDIT,
    }
    return mapping.get(str(modality), c.ModalityPlan.AR_ONLY)


def to_cpp_queue_mode(mode: str) -> Any:
    c = control_ext()
    return c.QueueMode.FCFS if str(mode) == "fcfs" else c.QueueMode.MEMORY_SLACK


@dataclass(frozen=True)
class TopologySpec:
    """Hardware interconnect and host-to-device bandwidth profile."""

    num_gpus: int = 8
    gpus_per_node: int = 8
    intra_half_bw_gbps: float = 10.6
    inter_socket_bw_gbps: float = 9.55
    inter_node_bw_gbps: float = 1.12
    solo_h2d_gbps: float = 11.04
    agg_h2d_gbps: float = 11.04
    intra_node_handoff_ms: float = 3.0
    inter_node_handoff_ms: float = 8.0
    intra_half_cap_gbps: float = 0.0
    inter_socket_cap_gbps: float = 0.0
    inter_node_cap_gbps: float = 0.0

    def node_of(self, gpu_id: int) -> int:
        return int(gpu_id) // max(1, int(self.gpus_per_node))

    def same_node(self, a: int, b: int) -> bool:
        return self.node_of(a) == self.node_of(b)

    def half_group_id(self, gpu_id: int) -> int:
        gpn = max(1, int(self.gpus_per_node))
        half_sz = max(1, gpn // 2) if gpn >= 2 else 1
        local = int(gpu_id) % gpn
        return self.node_of(gpu_id) * 2 + (0 if local < half_sz else 1)

    def numa_node_of(self, gpu_id: int) -> int:
        return self.half_group_id(gpu_id) % 2

    def half_group_gpus(self, gpu_id: int) -> tuple[int, ...]:
        gid = self.half_group_id(gpu_id)
        return tuple(g for g in range(self.num_gpus) if self.half_group_id(g) == gid)

    def to_cpp(self) -> Any:
        return control_ext().ClusterTopology.from_measurements(
            world_size=int(self.num_gpus),
            gpus_per_node=int(self.gpus_per_node),
            intra_bw_gbps=float(self.intra_half_bw_gbps),
            socket_bw_gbps=float(self.inter_socket_bw_gbps),
            inter_bw_gbps=float(self.inter_node_bw_gbps),
            solo_h2d_gbps=float(self.solo_h2d_gbps),
            agg_h2d_gbps=float(self.agg_h2d_gbps),
            intra_handoff_ms=float(self.intra_node_handoff_ms),
            inter_handoff_ms=float(self.inter_node_handoff_ms),
            intra_cap_gbps=float(self.intra_half_cap_gbps),
            socket_cap_gbps=float(self.inter_socket_cap_gbps),
            inter_cap_gbps=float(self.inter_node_cap_gbps),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TopologySpec":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def a100_default(cls, num_gpus: int = 8, gpus_per_node: int = 8) -> "TopologySpec":
        return cls(
            num_gpus=int(num_gpus),
            gpus_per_node=min(int(num_gpus), max(1, int(gpus_per_node))),
            intra_half_cap_gbps=19.67,
            inter_socket_cap_gbps=9.98,
            inter_node_cap_gbps=1.12,
        )

    @classmethod
    def from_json(cls, path: Path) -> "TopologySpec":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


@dataclass(frozen=True)
class VmmConfig:
    """TriPool-VMM memory budget, demand-driven paging policy, and lossless enabler flags."""

    use_vmm: bool = True
    use_expert_pager: bool = True
    use_scoped_vae: bool = True
    use_shared_numa_mirror: bool = True
    use_cow_cfg: bool = True
    use_gpu_loopback: bool = True
    batch_invariant_decode: bool = True
    super_pool_mib: int = 0
    fine_kv_pool_mib: int = 0
    super_handle_mib: int = 0
    transient_va_gib: int = 16
    allow_overflow: bool = True
    kv_eviction_mode: str = "cost_aware"  # "cost_aware" | "swap" | "recompute"
    gpu_memory_quota_mib: float | None = None
    lazy_host_mirror: bool | None = None

    def to_cpp(self, *, device: int = 0, simulated: bool = False, max_pool_bytes: int = 0) -> Any:
        eff_super_handle = int(self.super_handle_mib) if int(self.super_handle_mib) > 0 else 64
        return vmm_ext().VmmConfig(
            device=int(device),
            super_pool_mib=int(self.super_pool_mib),
            fine_kv_pool_mib=int(self.fine_kv_pool_mib),
            super_handle_mib=eff_super_handle,
            transient_va_gib=int(self.transient_va_gib),
            allow_overflow=bool(self.allow_overflow),
            simulated=bool(simulated),
            materialize_sim_va=bool(simulated),
            max_pool_bytes=int(max_pool_bytes),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VmmConfig":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass(frozen=True)
class PreemptConfig:
    """Sub-step EDF preemption settings (zero tuned knobs; RFC 6298 online estimators)."""

    mode: str = "layer_chunk"  # "layer_chunk" | "step_preemptive" | "non_preemptive"
    tpot_slo_ms: float = 101.40
    ttft_slo_ms: float = 250.0
    max_ar_batch_size: int | None = None

    @property
    def enabled(self) -> bool:
        return self.mode != "non_preemptive"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PreemptConfig":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass(frozen=True)
class ClusterConfig:
    """Cluster-wide routing, scheduling, and symmetric unified-GPU configuration."""

    name: str = "crossfade"
    num_gpus: int = 8
    gpus_per_node: int = 8
    model_family: str = "bagel"  # "bagel" | "internvl_u" | "synthetic"
    cptg_arch: str | None = None
    routing_mode: str = "dual_path"  # "dual_path" | "local_only"
    queue_mode: str = "memory_slack"  # "memory_slack" | "fcfs"
    dit_slo_multiplier: float = 3.0
    use_h2d_pacer: bool = True
    use_live_contention: bool = True
    enable_work_stealing: bool = True
    allow_cross_half_ship: bool = True
    allow_inter_node_ship: bool = True
    initial_alphas: tuple[tuple[int, float], ...] = ()
    max_oom_retries: int = 1
    vendor_dir: str | None = None
    vmm: VmmConfig = field(default_factory=VmmConfig)
    preempt: PreemptConfig = field(default_factory=PreemptConfig)

    @property
    def resolved_arch(self) -> str:
        if self.cptg_arch is not None:
            return self.cptg_arch
        return "bridge_mllm_dit" if self.model_family == "internvl_u" else "tight_mot"

    @property
    def initial_alphas_map(self) -> dict[int, float]:
        return {int(k): float(v) for k, v in self.initial_alphas}

    def to_cpp_router_config(self) -> Any:
        c = control_ext()
        rm = c.RoutingMode.LOCAL_ONLY if self.routing_mode == "local_only" else c.RoutingMode.DUAL_PATH
        return c.RouterConfig(
            routing_mode=rm,
            use_h2d_pacer=bool(self.use_h2d_pacer),
            max_concurrent_h2d_per_half=1,
            allow_cross_half_ship=bool(self.allow_cross_half_ship),
            allow_inter_node_ship=bool(self.allow_inter_node_ship),
            use_live_contention=bool(self.use_live_contention),
        )

    def with_updates(self, **kwargs: Any) -> "ClusterConfig":
        return replace(self, **kwargs) if kwargs else self

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["initial_alphas"] = [[int(k), float(v)] for k, v in self.initial_alphas]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ClusterConfig":
        d = dict(data)
        vmm = VmmConfig.from_dict(d.pop("vmm")) if isinstance(d.get("vmm"), Mapping) else VmmConfig()
        preempt = PreemptConfig.from_dict(d.pop("preempt")) if isinstance(d.get("preempt"), Mapping) else PreemptConfig()
        raw_alphas = d.get("initial_alphas") or ()
        if isinstance(raw_alphas, Mapping):
            d["initial_alphas"] = tuple((int(k), float(v)) for k, v in raw_alphas.items())
        else:
            d["initial_alphas"] = tuple((int(pair[0]), float(pair[1])) for pair in raw_alphas)
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in d.items() if k in valid}
        return cls(**filtered, vmm=vmm, preempt=preempt)
