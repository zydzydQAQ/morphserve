"""Three-tier PCIe/Socket/RDMA hardware topology profile and operator latency profile backed by C++17."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache
import json
import os
from pathlib import Path
import statistics
from typing import Any


@dataclass(frozen=True)
class OperatorLatencyProfile:
    """Calibrated solo unloaded operator latencies (`T_unloaded`) and `k×` SLO thresholds fetched from C++."""

    ar_prefill_ms: float
    ar_tpot_ms: float
    prep_overhead_ms: float
    bagel_dit_512_step_ms: float
    bagel_dit_1024_step_ms: float
    bagel_vae_512_ms: float
    bagel_vae_1024_ms: float
    bagel_expert_bytes: int
    internvlu_dit_512_step_ms: float
    internvlu_dit_1024_step_ms: float
    internvlu_vae_512_ms: float
    internvlu_vae_1024_ms: float
    internvlu_expert_bytes: int
    internvlu_ar_tpot_ms: float = 44.0
    ar_text_unloaded_ttft_ms: float = 125.0
    ar_img_512_unloaded_ttft_ms: float = 1400.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "OperatorLatencyProfile":
        return cls(
            ar_prefill_ms=float(d["ar_prefill_ms"]),
            ar_tpot_ms=float(d["ar_tpot_ms"]),
            internvlu_ar_tpot_ms=float(d.get("internvlu_ar_tpot_ms", 44.0)),
            ar_text_unloaded_ttft_ms=float(d.get("ar_text_unloaded_ttft_ms", 125.0)),
            ar_img_512_unloaded_ttft_ms=float(d.get("ar_img_512_unloaded_ttft_ms", 1400.0)),
            prep_overhead_ms=float(d["prep_overhead_ms"]),
            bagel_dit_512_step_ms=float(d["bagel_dit_512_step_ms"]),
            bagel_dit_1024_step_ms=float(d["bagel_dit_1024_step_ms"]),
            bagel_vae_512_ms=float(d["bagel_vae_512_ms"]),
            bagel_vae_1024_ms=float(d["bagel_vae_1024_ms"]),
            bagel_expert_bytes=int(d["bagel_expert_bytes"]),
            internvlu_dit_512_step_ms=float(d["internvlu_dit_512_step_ms"]),
            internvlu_dit_1024_step_ms=float(d["internvlu_dit_1024_step_ms"]),
            internvlu_vae_512_ms=float(d["internvlu_vae_512_ms"]),
            internvlu_vae_1024_ms=float(d["internvlu_vae_1024_ms"]),
            internvlu_expert_bytes=int(d["internvlu_expert_bytes"]),
        )

    @classmethod
    def default(cls, **overrides: Any) -> "OperatorLatencyProfile":
        base = default_operator_profile()
        return replace(base, **overrides) if overrides else base

    def ar_tpot_ms_for(self, model_family: str = "bagel") -> float:
        return self.internvlu_ar_tpot_ms if model_family == "internvl_u" else self.ar_tpot_ms

    def unloaded_ar_ttft_ms(self, has_image: bool, num_images: int = 0, image_res: int = 512, model_family: str = "bagel") -> float:
        if (not has_image) and int(num_images) <= 0:
            return float(self.ar_text_unloaded_ttft_ms)
        res_scale = 2.0 if int(image_res) >= 1024 else 1.0
        fam_scale = 0.70 if model_family == "internvl_u" else 1.0
        per_img = max(0.0, float(self.ar_img_512_unloaded_ttft_ms) - float(self.ar_text_unloaded_ttft_ms))
        return float(self.ar_text_unloaded_ttft_ms) + float(max(1, int(num_images))) * per_img * res_scale * fam_scale

    def ar_ttft_slo_for(self, has_image: bool, num_images: int = 0, image_res: int = 512, k: float = 2.0, model_family: str = "bagel") -> float:
        return round(float(k) * self.unloaded_ar_ttft_ms(has_image, num_images, image_res, model_family), 2)

    def step_ms(self, model_family: str, height: int) -> float:
        hi = int(height) >= 1024
        return (self.internvlu_dit_1024_step_ms if hi else self.internvlu_dit_512_step_ms) if model_family == "internvl_u" else (self.bagel_dit_1024_step_ms if hi else self.bagel_dit_512_step_ms)

    def vae_ms(self, model_family: str, height: int) -> float:
        hi = int(height) >= 1024
        return (self.internvlu_vae_1024_ms if hi else self.internvlu_vae_512_ms) if model_family == "internvl_u" else (self.bagel_vae_1024_ms if hi else self.bagel_vae_512_ms)

    def expert_bytes(self, model_family: str) -> int:
        return self.internvlu_expert_bytes if model_family == "internvl_u" else self.bagel_expert_bytes

    def unloaded_dit_turn_ms(self, model_family: str, height: int, steps: int = 20) -> float:
        return max(1, int(steps)) * self.step_ms(model_family, height) + self.vae_ms(model_family, height) + self.prep_overhead_ms

    def dit_turn_slo_ms(self, height: int, k: float = 2.0, model_family: str = "bagel", steps: int = 20) -> float:
        return round(float(k) * self.unloaded_dit_turn_ms(model_family, height, steps=steps), 2)

    def slo_thresholds_ms(self, k: float = 2.0, model_family: str = "bagel") -> dict[str, float]:
        fk, eff_steps = float(k), (16 if model_family == "internvl_u" else 20)
        return {
            "slo_scale_k": fk,
            "ar_tpot_slo_ms": round(fk * self.ar_tpot_ms_for(model_family), 2),
            "ar_ttft_slo_ms": round(750.0 * fk, 2),
            "ar_ttft_slo_text_ms": self.ar_ttft_slo_for(False, 0, 512, k=fk, model_family=model_family),
            "ar_ttft_slo_img512_ms": self.ar_ttft_slo_for(True, 1, 512, k=fk, model_family=model_family),
            "ar_ttft_slo_img1024_ms": self.ar_ttft_slo_for(True, 1, 1024, k=fk, model_family=model_family),
            "dit_512_slo_ms": self.dit_turn_slo_ms(512, k=fk, model_family=model_family, steps=eff_steps),
            "dit_1024_slo_ms": self.dit_turn_slo_ms(1024, k=fk, model_family=model_family, steps=eff_steps),
        }


@lru_cache(maxsize=1)
def _base_cpp_operator_profile() -> OperatorLatencyProfile:
    from morphserve._core import control_rpc

    return OperatorLatencyProfile.from_dict(control_rpc("topology.default_op_profile"))


@lru_cache(maxsize=8)
def _load_operator_profile_cached(
    path_str: str,
    st_dev: int,
    st_ino: int,
    mtime_ns: int,
    st_size: int,
) -> OperatorLatencyProfile:
    del st_dev, st_ino, mtime_ns, st_size
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    payload = raw.get("operator_profile") if isinstance(raw, Mapping) and isinstance(raw.get("operator_profile"), Mapping) else raw
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected JSON object in MORPHSERVE_OP_PROFILE_JSON={path_str}")
    base = _base_cpp_operator_profile()
    int_fields = {"bagel_expert_bytes", "internvlu_expert_bytes"}
    valid_names = {f.name for f in fields(OperatorLatencyProfile)}
    overrides: dict[str, Any] = {}
    for k, v in payload.items():
        if k in valid_names and v is not None:
            overrides[k] = int(v) if k in int_fields else float(v)
    return replace(base, **overrides) if overrides else base


def default_operator_profile() -> OperatorLatencyProfile:
    """Return the active `OperatorLatencyProfile` (respecting optional `MORPHSERVE_OP_PROFILE_JSON`)."""
    env_path = os.environ.get("MORPHSERVE_OP_PROFILE_JSON", "").strip()
    if not env_path:
        return _base_cpp_operator_profile()
    try:
        st = os.stat(env_path)
    except OSError:
        return _base_cpp_operator_profile()
    return _load_operator_profile_cached(
        env_path,
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_mtime_ns),
        int(st.st_size),
    )


@dataclass(frozen=True)
class PcieHalfGroup:
    """Represents one PCIe root-complex / NUMA socket group of GPUs sharing H2D uplink."""

    group_id: int
    numa_node: int
    gpu_ids: tuple[int, ...]
    aggregate_h2d_gbps: float = 10.35
    solo_h2d_gbps: float = 8.75


@dataclass
class ClusterTopologyProfile:
    """Three-tier interconnect profile (`intra_half`, `inter_socket`, `inter_node`) across 1..N GPU nodes."""

    num_gpus: int
    gpu_names: list[str]
    half_groups: list[PcieHalfGroup]
    p2p_bw_gbps: list[list[float]]
    intra_half_p2p_cap_gbps: float = 19.67
    cross_half_p2p_cap_gbps: float = 9.98
    inter_node_p2p_cap_gbps: float = 11.5
    gpus_per_node: int = 8
    intra_node_handoff_ms: float = 3.0
    inter_node_handoff_ms: float = 8.0

    def node_of(self, gpu_id: int) -> int:
        return int(gpu_id) // max(1, int(self.gpus_per_node))

    def same_node(self, gpu_a: int, gpu_b: int) -> bool:
        return self.node_of(gpu_a) == self.node_of(gpu_b)

    def half_group_of(self, gpu_id: int) -> PcieHalfGroup:
        for grp in self.half_groups:
            if gpu_id in grp.gpu_ids:
                return grp
        raise KeyError(f"gpu_id={gpu_id} not mapped to any PcieHalfGroup")

    def numa_node_of(self, gpu_id: int) -> int:
        return self.half_group_of(gpu_id).numa_node

    def same_half(self, gpu_a: int, gpu_b: int) -> bool:
        return self.same_node(gpu_a, gpu_b) and (self.half_group_of(gpu_a).group_id == self.half_group_of(gpu_b).group_id)

    def fabric_tier(self, src_gpu: int, dst_gpu: int) -> str:
        if src_gpu == dst_gpu:
            return "self"
        if not self.same_node(src_gpu, dst_gpu):
            return "inter_node"
        return "intra_half" if self.same_half(src_gpu, dst_gpu) else "inter_socket"

    def handoff_ms(self, src_gpu: int, dst_gpu: int) -> float:
        return 0.0 if src_gpu == dst_gpu else (self.intra_node_handoff_ms if self.same_node(src_gpu, dst_gpu) else self.inter_node_handoff_ms)

    def solo_h2d_gbps(self, gpu_id: int) -> float:
        return self.half_group_of(gpu_id).solo_h2d_gbps

    def effective_h2d_gbps(self, gpu_id: int, active_h2d_same_half: int = 1) -> float:
        grp = self.half_group_of(gpu_id)
        return min(grp.solo_h2d_gbps, grp.aggregate_h2d_gbps / float(max(1, int(active_h2d_same_half))))

    def effective_p2p_gbps(
        self, src_gpu: int, dst_gpu: int, concurrent_intra_half: int = 1, concurrent_cross_half: int = 1, concurrent_inter_node: int = 1
    ) -> float:
        tier = self.fabric_tier(src_gpu, dst_gpu)
        if tier == "self":
            return 900.0
        cap_map = {
            "intra_half": self.intra_half_p2p_cap_gbps / float(max(1, concurrent_intra_half)),
            "inter_socket": self.cross_half_p2p_cap_gbps / float(max(1, concurrent_cross_half)),
            "inter_node": self.inter_node_p2p_cap_gbps / float(max(1, concurrent_inter_node)),
        }
        return max(0.5, min(float(self.p2p_bw_gbps[src_gpu][dst_gpu]), cap_map[tier]))

    def peer_candidates(self, src_gpu: int, prefer_same_half: bool = True) -> list[int]:
        peers = [g for g in range(self.num_gpus) if g != src_gpu]
        if prefer_same_half:
            rank = {"intra_half": 0, "inter_socket": 1, "inter_node": 2}
            peers.sort(key=lambda g: (rank.get(self.fabric_tier(src_gpu, g), 3), -self.p2p_bw_gbps[src_gpu][g], g))
        return peers

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_gpus": self.num_gpus,
            "gpus_per_node": self.gpus_per_node,
            "gpu_names": list(self.gpu_names),
            "half_groups": [{"group_id": g.group_id, "numa_node": g.numa_node, "gpu_ids": list(g.gpu_ids), "aggregate_h2d_gbps": g.aggregate_h2d_gbps, "solo_h2d_gbps": g.solo_h2d_gbps} for g in self.half_groups],
            "intra_half_p2p_cap_gbps": self.intra_half_p2p_cap_gbps,
            "cross_half_p2p_cap_gbps": self.cross_half_p2p_cap_gbps,
            "inter_node_p2p_cap_gbps": self.inter_node_p2p_cap_gbps,
            "intra_node_handoff_ms": self.intra_node_handoff_ms,
            "inter_node_handoff_ms": self.inter_node_handoff_ms,
            "p2p_bw_gbps": self.p2p_bw_gbps,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ClusterTopologyProfile":
        return cls(
            num_gpus=int(d["num_gpus"]),
            gpu_names=[str(x) for x in d.get("gpu_names", [])],
            half_groups=[
                PcieHalfGroup(int(g["group_id"]), int(g["numa_node"]), tuple(int(x) for x in g["gpu_ids"]), float(g["aggregate_h2d_gbps"]), float(g["solo_h2d_gbps"]))
                for g in d.get("half_groups", [])
            ],
            p2p_bw_gbps=[[float(v) for v in row] for row in d.get("p2p_bw_gbps", [])],
            intra_half_p2p_cap_gbps=float(d["intra_half_p2p_cap_gbps"]),
            cross_half_p2p_cap_gbps=float(d["cross_half_p2p_cap_gbps"]),
            inter_node_p2p_cap_gbps=float(d["inter_node_p2p_cap_gbps"]),
            gpus_per_node=int(d.get("gpus_per_node", 8)),
            intra_node_handoff_ms=float(d["intra_node_handoff_ms"]),
            inter_node_handoff_ms=float(d["inter_node_handoff_ms"]),
        )

    @classmethod
    def a100_pcie_8gpu_default(cls) -> "ClusterTopologyProfile":
        from morphserve._core import control_rpc

        return cls.from_dict(control_rpc("topology.a100_default"))

    @classmethod
    def from_multinode_measurements(
        cls,
        world_size: int,
        gpus_per_node: int,
        intra_bw: float,
        socket_bw: float,
        inter_bw: float,
        solo_h2d_bw: float | None = None,
        agg_h2d_bw: float | None = None,
        gpu_name: str = "NVIDIA A100-PCIE-40GB",
        intra_handoff_ms: float | None = None,
        inter_handoff_ms: float | None = None,
    ) -> "ClusterTopologyProfile":
        from morphserve._core import control_rpc

        if None in (solo_h2d_bw, agg_h2d_bw, intra_handoff_ms, inter_handoff_ms):
            base = cls.a100_pcie_8gpu_default()
            grp0 = base.half_groups[0]
            solo_h2d_bw = grp0.solo_h2d_gbps if solo_h2d_bw is None else solo_h2d_bw
            agg_h2d_bw = grp0.aggregate_h2d_gbps if agg_h2d_bw is None else agg_h2d_bw
            intra_handoff_ms = base.intra_node_handoff_ms if intra_handoff_ms is None else intra_handoff_ms
            inter_handoff_ms = base.inter_node_handoff_ms if inter_handoff_ms is None else inter_handoff_ms
        return cls.from_dict(
            control_rpc(
                "topology.multinode",
                {
                    "world_size": int(world_size),
                    "gpus_per_node": int(gpus_per_node),
                    "intra_bw": float(intra_bw),
                    "socket_bw": float(socket_bw),
                    "inter_bw": float(inter_bw),
                    "solo_h2d_bw": float(solo_h2d_bw),
                    "agg_h2d_bw": float(agg_h2d_bw),
                    "gpu_name": str(gpu_name),
                    "intra_handoff_ms": float(intra_handoff_ms),
                    "inter_handoff_ms": float(inter_handoff_ms),
                },
            )
        )

    @classmethod
    def from_job0c_report(cls, path: Path) -> "ClusterTopologyProfile":
        from morphserve._core import control_rpc

        return cls.from_dict(control_rpc("topology.from_job0c", {"path": str(Path(path))}))


def default_topology_for(num_gpus: int, gpus_per_node: int = 8) -> ClusterTopologyProfile:
    n, gpn = max(1, int(num_gpus)), min(max(1, int(num_gpus)), max(1, int(gpus_per_node)))
    base = ClusterTopologyProfile.a100_pcie_8gpu_default()
    if n == 8 and gpn == 8:
        return base
    grp0 = base.half_groups[0]
    return ClusterTopologyProfile.from_multinode_measurements(
        world_size=n,
        gpus_per_node=gpn,
        intra_bw=float(base.p2p_bw_gbps[0][1]),
        socket_bw=float(base.p2p_bw_gbps[0][4]),
        inter_bw=float(base.inter_node_p2p_cap_gbps),
        solo_h2d_bw=float(grp0.solo_h2d_gbps),
        agg_h2d_bw=float(grp0.aggregate_h2d_gbps),
        gpu_name=base.gpu_names[0] if base.gpu_names else "NVIDIA A100-PCIE-40GB",
        intra_handoff_ms=float(base.intra_node_handoff_ms),
        inter_handoff_ms=float(base.inter_node_handoff_ms),
    )


def _read_gpu_numa_node_sysfs(bus_id: str) -> int:
    parts = bus_id.lower().split(":")
    norm = f"{parts[0][-4:]}:{parts[1]}:{parts[2]}" if (len(parts) == 3 and len(parts[0]) > 4) else bus_id.lower()
    try:
        val = int(Path(f"/sys/bus/pci/devices/{norm}/numa_node").read_text(encoding="utf-8").strip())
        return val if val >= 0 else -1
    except Exception:
        return -1


def _fallback_topology(job0c_fallback: Path | None) -> ClusterTopologyProfile:
    return ClusterTopologyProfile.from_job0c_report(job0c_fallback) if (job0c_fallback and job0c_fallback.exists()) else ClusterTopologyProfile.a100_pcie_8gpu_default()


def _derive_p2p_caps(
    p2p_bw: list[list[float]],
    half_groups: list[PcieHalfGroup],
    base_intra_cap: float,
    base_cross_cap: float,
) -> tuple[float, float]:
    """Derive half-node / cross-half P2P caps from measured pair bandwidths (NVLink-aware, PCIe-compatible)."""
    gpu_to_half = {gid: grp.group_id for grp in half_groups for gid in grp.gpu_ids}
    intra_vals: list[float] = []
    cross_vals: list[float] = []
    n = len(p2p_bw)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            bw = float(p2p_bw[i][j])
            if bw <= 0.0:
                continue
            if gpu_to_half.get(i, 0) == gpu_to_half.get(j, 0):
                intra_vals.append(bw)
            else:
                cross_vals.append(bw)

    intra_med = float(statistics.median(intra_vals)) if intra_vals else 0.0
    cross_med = float(statistics.median(cross_vals)) if cross_vals else intra_med
    is_nvlink = max(intra_med, cross_med) >= 40.0
    if not is_nvlink:
        return (
            round(max(float(base_intra_cap), intra_med), 2),
            round(max(float(base_cross_cap), cross_med), 2),
        )
    half_sizes = [max(1, len(g.gpu_ids)) for g in half_groups] or [max(1, n)]
    max_half = min(4, max(half_sizes))
    min_half = min(4, min(half_sizes))
    intra_cap = round(max(float(base_intra_cap), intra_med * float(max_half)), 2)
    cross_cap = round(max(float(base_cross_cap), cross_med * float(min_half)), 2)
    return intra_cap, cross_cap


def load_topology_json(path: Path) -> ClusterTopologyProfile:
    """Load a `ClusterTopologyProfile` from a direct topology JSON or `module2-report.json` (`live_topology`)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and isinstance(raw.get("live_topology"), Mapping):
        raw = raw["live_topology"]
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected topology JSON mapping in {path}")
    return ClusterTopologyProfile.from_dict(raw)


def slice_topology(topo: ClusterTopologyProfile, num_gpus: int, gpus_per_node: int = 8) -> ClusterTopologyProfile:
    """Slice or adapt a probed `ClusterTopologyProfile` to `num_gpus` while preserving measured link caps."""
    n = max(1, int(num_gpus))
    if topo.num_gpus == n:
        return topo
    if n < topo.num_gpus:
        p2p_sub = [[float(topo.p2p_bw_gbps[i][j]) for j in range(n)] for i in range(n)]
        sub_groups: list[PcieHalfGroup] = []
        for grp in topo.half_groups:
            kept = tuple(g for g in grp.gpu_ids if g < n)
            if kept:
                sub_groups.append(
                    PcieHalfGroup(
                        group_id=len(sub_groups),
                        numa_node=grp.numa_node,
                        gpu_ids=kept,
                        aggregate_h2d_gbps=grp.aggregate_h2d_gbps,
                        solo_h2d_gbps=grp.solo_h2d_gbps,
                    )
                )
        if not sub_groups:
            sub_groups = [PcieHalfGroup(0, 0, tuple(range(n)), topo.half_groups[0].aggregate_h2d_gbps, topo.half_groups[0].solo_h2d_gbps)]
        return ClusterTopologyProfile(
            num_gpus=n,
            gpu_names=list(topo.gpu_names[:n]) if len(topo.gpu_names) >= n else [topo.gpu_names[0] if topo.gpu_names else "GPU"] * n,
            half_groups=sub_groups,
            p2p_bw_gbps=p2p_sub,
            intra_half_p2p_cap_gbps=topo.intra_half_p2p_cap_gbps,
            cross_half_p2p_cap_gbps=topo.cross_half_p2p_cap_gbps,
            inter_node_p2p_cap_gbps=topo.inter_node_p2p_cap_gbps,
            gpus_per_node=min(n, max(1, int(gpus_per_node))),
            intra_node_handoff_ms=topo.intra_node_handoff_ms,
            inter_node_handoff_ms=topo.inter_node_handoff_ms,
        )
    intra_vals = [
        float(topo.p2p_bw_gbps[i][j])
        for i in range(topo.num_gpus)
        for j in range(topo.num_gpus)
        if i != j and topo.same_half(i, j) and float(topo.p2p_bw_gbps[i][j]) > 0.0
    ]
    cross_vals = [
        float(topo.p2p_bw_gbps[i][j])
        for i in range(topo.num_gpus)
        for j in range(topo.num_gpus)
        if i != j and topo.same_node(i, j) and (not topo.same_half(i, j)) and float(topo.p2p_bw_gbps[i][j]) > 0.0
    ]
    intra_bw = float(statistics.median(intra_vals)) if intra_vals else float(topo.intra_half_p2p_cap_gbps)
    socket_bw = float(statistics.median(cross_vals)) if cross_vals else intra_bw
    grp0 = topo.half_groups[0]
    derived = ClusterTopologyProfile.from_multinode_measurements(
        world_size=n,
        gpus_per_node=min(n, max(1, int(gpus_per_node))),
        intra_bw=intra_bw,
        socket_bw=socket_bw,
        inter_bw=float(topo.inter_node_p2p_cap_gbps),
        solo_h2d_bw=float(grp0.solo_h2d_gbps),
        agg_h2d_bw=float(grp0.aggregate_h2d_gbps),
        gpu_name=topo.gpu_names[0] if topo.gpu_names else "GPU",
        intra_handoff_ms=float(topo.intra_node_handoff_ms),
        inter_handoff_ms=float(topo.inter_node_handoff_ms),
    )
    derived.intra_half_p2p_cap_gbps = max(derived.intra_half_p2p_cap_gbps, topo.intra_half_p2p_cap_gbps)
    derived.cross_half_p2p_cap_gbps = max(derived.cross_half_p2p_cap_gbps, topo.cross_half_p2p_cap_gbps)
    return derived


def resolve_runtime_topology(num_gpus: int, gpus_per_node: int = 8) -> ClusterTopologyProfile:
    """Resolve runtime topology via `MORPHSERVE_TOPOLOGY_JSON`, optional live probe, or calibrated default."""
    env_path = os.environ.get("MORPHSERVE_TOPOLOGY_JSON", "").strip()
    if env_path:
        p = Path(env_path)
        if p.exists():
            return slice_topology(load_topology_json(p), num_gpus=num_gpus, gpus_per_node=gpus_per_node)
    live_flag = os.environ.get("MORPHSERVE_LIVE_TOPO_PROBE", "").strip().lower()
    if live_flag in ("1", "true", "yes"):
        p2p_mib = int(os.environ.get("MORPHSERVE_LIVE_TOPO_P2P_MIB", "64") or "64")
        return slice_topology(probe_live_topology(quick_p2p_mib=max(0, p2p_mib)), num_gpus=num_gpus, gpus_per_node=gpus_per_node)
    return default_topology_for(num_gpus, gpus_per_node=gpus_per_node)


def probe_live_topology(job0c_fallback: Path | None = None, quick_p2p_mib: int = 0) -> ClusterTopologyProfile:
    """Inspect live CUDA GPUs, NUMA grouping, and optional P2P/NVLink bandwidth; falls back to calibrated defaults."""
    try:
        import torch
    except ImportError:
        return _fallback_topology(job0c_fallback)
    if not torch.cuda.is_available():
        return _fallback_topology(job0c_fallback)
    n = int(torch.cuda.device_count())
    if n <= 0:
        return _fallback_topology(job0c_fallback)
    names = [str(torch.cuda.get_device_name(i)) for i in range(n)]
    base = _fallback_topology(job0c_fallback) if n == 8 else default_topology_for(n, gpus_per_node=max(1, n))

    numa_map: dict[int, list[int]] = {}
    half_split = max(1, (n + 1) // 2)
    for i in range(n):
        props, node = torch.cuda.get_device_properties(i), -1
        bus_id = getattr(props, "pci_bus_id", None)
        if bus_id is not None and hasattr(props, "pci_device_id"):
            node = _read_gpu_numa_node_sysfs(f"{getattr(props, 'pci_domain_id', 0):04x}:{int(bus_id):02x}:{int(props.pci_device_id):02x}.0")
        fallback_node = 0 if (n <= 1 or i < half_split) else 1
        numa_map.setdefault(node if node >= 0 else fallback_node, []).append(i)

    half_groups = list(base.half_groups) if (n == 8 and len(numa_map) < 2) else [
        PcieHalfGroup(
            gid,
            node,
            tuple(sorted(numa_map[node])),
            base.half_groups[gid % len(base.half_groups)].aggregate_h2d_gbps,
            base.half_groups[gid % len(base.half_groups)].solo_h2d_gbps,
        )
        for gid, node in enumerate(sorted(numa_map))
    ]
    p2p_bw = [list(row) for row in base.p2p_bw_gbps]
    intra_cap, cross_cap = float(base.intra_half_p2p_cap_gbps), float(base.cross_half_p2p_cap_gbps)
    if quick_p2p_mib > 0 and n >= 2:
        nbytes = quick_p2p_mib * (1024**2)
        bufs = [torch.empty((nbytes // 2,), dtype=torch.bfloat16, device=f"cuda:{i}") for i in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    p2p_bw[i][j] = 0.0
                elif not torch.cuda.can_device_access_peer(i, j):
                    p2p_bw[i][j] = 5.0
                else:
                    with torch.cuda.device(j):
                        bufs[j].copy_(bufs[i], non_blocking=True)
                        torch.cuda.synchronize(j)
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        for _ in range(4):
                            bufs[j].copy_(bufs[i], non_blocking=True)
                        e1.record()
                        torch.cuda.synchronize(j)
                    p2p_bw[i][j] = round((4.0 * nbytes / 1e9) / max(e0.elapsed_time(e1) / 1000.0, 1e-6), 2)
        del bufs
        torch.cuda.empty_cache()
        intra_cap, cross_cap = _derive_p2p_caps(p2p_bw, half_groups, base.intra_half_p2p_cap_gbps, base.cross_half_p2p_cap_gbps)

    return ClusterTopologyProfile(
        num_gpus=n,
        gpu_names=names,
        half_groups=half_groups,
        p2p_bw_gbps=p2p_bw,
        intra_half_p2p_cap_gbps=intra_cap,
        cross_half_p2p_cap_gbps=cross_cap,
        inter_node_p2p_cap_gbps=base.inter_node_p2p_cap_gbps,
        gpus_per_node=n,
        intra_node_handoff_ms=base.intra_node_handoff_ms,
        inter_node_handoff_ms=base.inter_node_handoff_ms,
    )


def __getattr__(name: str) -> Any:
    if name == "DEFAULT_OPERATOR_PROFILE":
        return default_operator_profile()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ClusterTopologyProfile",
    "DEFAULT_OPERATOR_PROFILE",
    "OperatorLatencyProfile",
    "PcieHalfGroup",
    "default_operator_profile",
    "default_topology_for",
    "load_topology_json",
    "probe_live_topology",
    "resolve_runtime_topology",
    "slice_topology",
]
