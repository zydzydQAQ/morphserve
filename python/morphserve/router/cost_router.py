"""Python interface to C++17 `DualPathMorphRouter` (`ms_router_*`) and `HalfNodeH2DPacer` (`ms_pacer_*`)."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
from typing import Any, Callable, Iterator, Mapping, Sequence

from morphserve._core import encode_json, get_core_lib, last_error, router_op

from .topology import ClusterTopologyProfile, OperatorLatencyProfile, default_operator_profile

MIB, GIB = 1024**2, 1024**3


@dataclass
class CPTGRequestSpec:
    """Unified Cross-Paradigm Transition Graph (CPTG) request specification."""

    req_id: str
    src_gpu: int
    architecture: str = "tight_mot"  # "tight_mot" | "bridge_mllm_dit"
    kv_bytes: int = 0
    bridge_bytes: int = 0
    gen_expert_bytes: int | None = None
    dit_step1_ms: float | None = None
    dit_total_steps: int = 20
    resolution: int = 512
    interleaved_roundtrip_gamma: float = 1.0
    model_family: str = ""

    def __post_init__(self) -> None:
        if self.gen_expert_bytes is None or self.dit_step1_ms is None:
            prof = default_operator_profile()
            fam = self.model_family or ("internvl_u" if self.architecture == "bridge_mllm_dit" else "bagel")
            if self.gen_expert_bytes is None:
                self.gen_expert_bytes = prof.expert_bytes(fam)
            if self.dit_step1_ms is None:
                self.dit_step1_ms = prof.step_ms(fam, self.resolution)

    def effective_state_bytes(self) -> int:
        if self.architecture == "bridge_mllm_dit":
            return int(self.bridge_bytes if self.bridge_bytes > 0 else self.kv_bytes)
        if self.architecture == "tight_mot":
            return int(self.kv_bytes)
        raise ValueError(f"unsupported CPTG architecture: {self.architecture}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gen_expert_bytes"] = int(self.gen_expert_bytes or 0)
        d["dit_step1_ms"] = float(self.dit_step1_ms or 0.0)
        return d


@dataclass
class WorkerState:
    """Instantaneous HBM residency, queue backlog, and H2D state snapshot of one GPU worker."""

    gpu_id: int
    role: str = "hybrid"  # "und" | "gen" | "hybrid"
    expert_alpha: float = 1.0
    queue_wait_ms: float = 0.0
    active_h2d_transfers: int = 0
    kv_free_bytes: int = 12 * GIB
    p2p_concurrent_links: int = 1
    post_evict: bool = False
    colocated_ar_b: int = 0
    active_dit_resolution: int = 0
    active_dit_remaining_ms: float = 0.0
    soft_role: str = ""  # Innovation 5B: "" (unset) | "vlm" | "dec"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "WorkerState":
        return cls(
            gpu_id=int(d["gpu_id"]),
            role=str(d.get("role", "hybrid")),
            expert_alpha=float(d["expert_alpha"]),
            queue_wait_ms=float(d["queue_wait_ms"]),
            active_h2d_transfers=int(d["active_h2d_transfers"]),
            kv_free_bytes=int(d["kv_free_bytes"]),
            p2p_concurrent_links=int(d["p2p_concurrent_links"]),
            post_evict=bool(d.get("post_evict", False)),
            colocated_ar_b=int(d.get("colocated_ar_b", 0)),
            active_dit_resolution=int(d.get("active_dit_resolution", 0)),
            active_dit_remaining_ms=float(d.get("active_dit_remaining_ms", 0.0)),
            soft_role=str(d.get("soft_role", "")),
        )


@dataclass(frozen=True)
class RouteDecision:
    """Selected AR->DiT execution path and analytical latency breakdown."""

    req_id: str
    path: str  # "state_ship" | "in_place_morph"
    src_gpu: int
    dst_gpu: int
    t_ship_ms: float
    t_morph_ms: float
    chosen_cost_ms: float
    selected_bw_gbps: float
    effective_state_mib: float
    reason: str
    hop_tier: str = "in_place"

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RouteDecision":
        tm = d["t_morph_ms"]
        return cls(
            req_id=str(d["req_id"]),
            path=str(d["path"]),
            src_gpu=int(d["src_gpu"]),
            dst_gpu=int(d["dst_gpu"]),
            t_ship_ms=float(d["t_ship_ms"]),
            t_morph_ms=float("inf") if (tm is None or float(tm) < 0.0 or float(tm) > 1e14) else float(tm),
            chosen_cost_ms=float(d["chosen_cost_ms"]),
            selected_bw_gbps=float(d["selected_bw_gbps"]),
            effective_state_mib=float(d["effective_state_mib"]),
            reason=str(d["reason"]),
            hop_tier=str(d.get("hop_tier", "in_place")),
        )


class HalfNodeH2DPacer:
    """C++-backed PCIe half-node H2D DMA pacer (`ms_pacer_*`: analytical timeline + thread + POSIX `flock`)."""

    def __init__(self, topology: ClusterTopologyProfile, max_concurrent_per_half: int = 1, lock_dir: str | Path = "/tmp/morphserve_h2d_locks") -> None:
        self.topology = topology
        self.max_concurrent_per_half = max(1, int(max_concurrent_per_half))
        self.lock_dir = Path(lock_dir)
        self._lib = get_core_lib()
        pairs = [(int(gid), int(grp.group_id)) for grp in topology.half_groups for gid in grp.gpu_ids]
        n = len(pairs)
        g_arr = (ctypes.c_int * n)(*(p[0] for p in pairs)) if n else None
        grp_arr = (ctypes.c_int * n)(*(p[1] for p in pairs)) if n else None
        h = int(self._lib.ms_pacer_create(g_arr, grp_arr, ctypes.c_size_t(n), ctypes.c_int(self.max_concurrent_per_half), str(self.lock_dir).encode("utf-8")) or 0)
        if h == 0:
            raise RuntimeError(f"ms_pacer_create failed: {last_error(self._lib)}")
        self._handle = h

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                self._lib.ms_pacer_destroy(ctypes.c_void_p(h))
            except Exception:
                pass

    def predicted_wait_ms(self, gpu_id: int, now_ms: float = 0.0) -> float:
        _ = self.topology.half_group_of(gpu_id)
        return float(self._lib.ms_pacer_predicted_wait_ms(ctypes.c_void_p(self._handle), ctypes.c_int(int(gpu_id)), ctypes.c_double(float(now_ms))))

    def reserve_slot(self, gpu_id: int, duration_ms: float, now_ms: float = 0.0) -> float:
        _ = self.topology.half_group_of(gpu_id)
        return float(self._lib.ms_pacer_reserve_slot(ctypes.c_void_p(self._handle), ctypes.c_int(int(gpu_id)), ctypes.c_double(float(duration_ms)), ctypes.c_double(float(now_ms))))

    def reset_analytical_slots(self) -> None:
        self._lib.ms_pacer_reset_slots(ctypes.c_void_p(self._handle))

    @contextmanager
    def acquire_thread_slot(self, gpu_id: int) -> Iterator[int]:
        h = getattr(self, "_handle", 0)
        if h == 0:
            raise RuntimeError("HalfNodeH2DPacer is closed")
        gid = self.topology.half_group_of(gpu_id).group_id
        self._lib.ms_pacer_acquire_thread(ctypes.c_void_p(h), ctypes.c_int(int(gpu_id)))
        try:
            yield gid
        finally:
            if getattr(self, "_handle", 0):
                self._lib.ms_pacer_release_thread(ctypes.c_void_p(h), ctypes.c_int(int(gpu_id)))

    @contextmanager
    def acquire_process_slot(self, gpu_id: int) -> Iterator[int]:
        h = getattr(self, "_handle", 0)
        if h == 0:
            raise RuntimeError("HalfNodeH2DPacer is closed")
        _ = self.topology.half_group_of(gpu_id)
        out_gid = ctypes.c_int(-1)
        fd = int(self._lib.ms_pacer_acquire_process_flock(ctypes.c_void_p(h), ctypes.c_int(int(gpu_id)), ctypes.byref(out_gid)))
        if fd < 0:
            raise OSError(f"ms_pacer_acquire_process_flock({gpu_id}) failed: {last_error(self._lib)}")
        try:
            yield int(out_gid.value)
        finally:
            self._lib.ms_pacer_release_process_flock(ctypes.c_int(fd))


class DualPathMorphRouter:
    """Stateful placement, reservation ledger, and Dual-Path AR->DiT router owned directly by C++17."""

    def __init__(
        self,
        topology: ClusterTopologyProfile,
        pacer: HalfNodeH2DPacer | None = None,
        operator_profile: OperatorLatencyProfile | None = None,
        state_handoff_ms: float | None = None,
        map_overhead_ms_full: float = 12.0,
        overlap_efficiency: float = 0.90,
        allow_cross_half_state_ship: bool = True,
        allow_inter_node_state_ship: bool = True,
        max_inter_node_state_bytes: int = 128 * MIB,
        cost_model_mode: str = "pipeline_analytical",
        performance_atlas: Mapping[str, Any] | None = None,
        *,
        use_pacer: bool = True,
    ) -> None:
        self.topology = topology
        self.use_pacer = bool(use_pacer)
        self._owned_pacer: HalfNodeH2DPacer | None = None
        if pacer is not None:
            self.pacer = pacer
        elif self.use_pacer:
            self._owned_pacer = HalfNodeH2DPacer(topology, max_concurrent_per_half=1)
            self.pacer = self._owned_pacer
        else:
            # C++ `DualPathMorphRouter` replaces nullptr pacer with max_concurrent_per_half=1;
            # pass a contention-mode pacer (`max_concurrent_per_half >= max half-group size, >= 2`)
            # so C++ models unpaced concurrent H2D contention without serializing slots.
            unpaced_conc = max(2, max((len(g.gpu_ids) for g in topology.half_groups), default=4))
            self._owned_pacer = HalfNodeH2DPacer(topology, max_concurrent_per_half=unpaced_conc)
            self.pacer = self._owned_pacer
        self.operator_profile = operator_profile if operator_profile is not None else default_operator_profile()
        self.state_handoff_ms = state_handoff_ms
        self.map_overhead_ms_full, self.overlap_efficiency = float(map_overhead_ms_full), float(overlap_efficiency)
        self.allow_cross_half_state_ship, self.allow_inter_node_state_ship = bool(allow_cross_half_state_ship), bool(allow_inter_node_state_ship)
        self.max_inter_node_state_bytes, self.cost_model_mode = int(max_inter_node_state_bytes), str(cost_model_mode)
        self._mu, self._lib = threading.RLock(), get_core_lib()

        opts: dict[str, Any] = {
            "operator_profile": self.operator_profile.to_dict(),
            "state_handoff_ms": None if state_handoff_ms is None else float(state_handoff_ms),
            "map_overhead_ms_full": self.map_overhead_ms_full,
            "overlap_efficiency": self.overlap_efficiency,
            "allow_cross_half_state_ship": self.allow_cross_half_state_ship,
            "allow_inter_node_state_ship": self.allow_inter_node_state_ship,
            "max_inter_node_state_bytes": self.max_inter_node_state_bytes,
            "cost_model_mode": self.cost_model_mode,
        }
        if performance_atlas is not None:
            opts["performance_atlas"] = dict(performance_atlas)
        pacer_ptr = ctypes.c_void_p(self.pacer._handle) if self.pacer is not None else ctypes.c_void_p(0)
        h = int(self._lib.ms_router_create(encode_json(topology.to_dict()), pacer_ptr, encode_json(opts)) or 0)
        if h == 0:
            if self._owned_pacer is not None:
                self._owned_pacer.close()
                self._owned_pacer = None
            raise RuntimeError(f"ms_router_create failed: {last_error(self._lib)}")
        self._handle = h

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                self._lib.ms_router_destroy(ctypes.c_void_p(h))
            except Exception:
                pass
        owned = getattr(self, "_owned_pacer", None)
        if owned is not None:
            self._owned_pacer = None
            try:
                owned.close()
            except Exception:
                pass

    @staticmethod
    def _parse_workers_obj(obj: Any) -> dict[int, WorkerState]:
        items = obj.values() if isinstance(obj, Mapping) else obj
        return {int(item["gpu_id"]): WorkerState.from_dict(item) for item in items}

    def _op(self, op: str, req: Mapping[str, Any] | None = None) -> Any:
        with self._mu:
            return router_op(self._handle, op, req, lib=self._lib)

    def _op_with_workers(
        self, op: str, payload: dict[str, Any], workers: Mapping[int, WorkerState] | None = None, gpu_busy: Mapping[int, bool] | None = None
    ) -> Any:
        if gpu_busy is not None:
            payload["gpu_busy"] = {str(k): bool(v) for k, v in gpu_busy.items()}
        if workers is not None:
            payload["workers"] = {str(g): w.to_dict() for g, w in workers.items()}
        return self._op(op, payload)

    def worker_states_snapshot(self) -> dict[int, WorkerState]:
        return self._parse_workers_obj(self._op("get_workers"))

    @property
    def worker_states(self) -> dict[int, WorkerState]:
        return self.worker_states_snapshot()

    def get_worker_state(self, gpu_id: int) -> WorkerState:
        gid = int(gpu_id)
        try:
            return WorkerState.from_dict(self._op("get_worker", {"gpu_id": gid}))
        except (ValueError, RuntimeError) as exc:
            if "not found" in str(exc).lower():
                raise KeyError(f"gpu_id={gid} not initialized in DualPathMorphRouter") from exc
            raise

    def set_worker_state_fields(
        self,
        gpu_id: int,
        *,
        expert_alpha: float | None = None,
        queue_wait_ms: float | None = None,
        active_h2d_transfers: int | None = None,
        kv_free_bytes: int | None = None,
        p2p_concurrent_links: int | None = None,
    ) -> None:
        req: dict[str, Any] = {"gpu_id": int(gpu_id)}
        for k, v, cast in (
            ("expert_alpha", expert_alpha, float),
            ("queue_wait_ms", queue_wait_ms, float),
            ("active_h2d_transfers", active_h2d_transfers, int),
            ("kv_free_bytes", kv_free_bytes, int),
            ("p2p_concurrent_links", p2p_concurrent_links, int),
        ):
            if v is not None:
                req[k] = cast(v)
        self._op("set_worker_fields", req)

    def init_workers(self, num_gpus: int, role_of: Callable[[int], str], initial_alphas: Mapping[int, float], kv_free_bytes: int | Mapping[int, int] = 16 * GIB) -> dict[int, WorkerState]:
        n = int(num_gpus)
        payload = {
            "num_gpus": n,
            "roles": {str(g): str(role_of(g)) for g in range(n)},
            "initial_alphas": {str(g): float(initial_alphas.get(g, 1.0)) for g in range(n)},
            "kv_free_bytes": {str(g): int(kv_free_bytes.get(g, 16 * GIB)) if isinstance(kv_free_bytes, Mapping) else int(kv_free_bytes) for g in range(n)},
        }
        return self._parse_workers_obj(self._op("init_workers", payload))

    def update_worker_telemetry(self, gpu_id: int, *, expert_alpha: float | None = None, kv_free_bytes: int | None = None, telemetry_seq: int | None = None) -> None:
        req: dict[str, Any] = {"gpu_id": int(gpu_id)}
        for k, v, cast in (("expert_alpha", expert_alpha, float), ("kv_free_bytes", kv_free_bytes, int), ("telemetry_seq", telemetry_seq, int)):
            if v is not None:
                req[k] = cast(v)
        self._op("update_telemetry", req)

    def reserve_ar_queue(self, gpu_id: int, est_ar_ms: float) -> None:
        self._op("reserve_ar_queue", {"gpu_id": int(gpu_id), "est_ar_ms": float(est_ar_ms)})

    def release_ar_queue(self, gpu_id: int, est_ar_ms: float) -> None:
        self._op("release_ar_queue", {"gpu_id": int(gpu_id), "est_ar_ms": float(est_ar_ms)})

    def set_colocated_ar_count(self, gpu_id: int, count: int) -> None:
        self._op("set_colocated_ar", {"gpu_id": int(gpu_id), "count": max(0, int(count))})

    def set_active_dit(self, gpu_id: int, resolution: int, remaining_ms: float) -> None:
        """Record active DiT turn resolution & remaining execution time on `gpu_id` (`ADOPT-10b`)."""
        self._op(
            "set_active_dit",
            {"gpu_id": int(gpu_id), "resolution": max(0, int(resolution)), "remaining_ms": max(0.0, float(remaining_ms))},
        )

    def set_soft_roles(self, roles: Mapping[int, str]) -> None:
        """Update per-GPU soft affinity roles (`""` | `"vlm"` | `"dec"`) for Innovation 5B."""
        self._op("set_soft_roles", {"roles": {str(int(g)): str(r) for g, r in roles.items()}})

    def select_initial_gpu(
        self,
        *,
        num_gpus: int,
        routing_mode: str,
        preemption_mode: str,
        static_und_ranks: Sequence[int],
        modality_plan: str,
        workers: Mapping[int, WorkerState] | None = None,
        gpu_busy: Mapping[int, bool] | None = None,
        active_dit_ranks: Mapping[int, int] | None = None,
        active_preemptions: Mapping[int, int] | None = None,
        max_preemptions_per_gpu: int = 4,
        architecture: str = "tight_mot",
        feasible_queue_wait_ms: Mapping[int, float] | None = None,
        active_dit_slo_critical: Mapping[int, int] | None = None,
        active_dit_height: Mapping[int, int] | None = None,
    ) -> int:
        req: dict[str, Any] = {
            "num_gpus": int(num_gpus),
            "routing_mode": str(routing_mode),
            "preemption_mode": str(preemption_mode),
            "static_und_ranks": [int(x) for x in static_und_ranks],
            "modality_plan": str(modality_plan),
            "active_dit_ranks": {str(k): int(v) for k, v in (active_dit_ranks or {}).items()},
            "active_preemptions": {str(k): int(v) for k, v in (active_preemptions or {}).items()},
            "max_preemptions_per_gpu": int(max_preemptions_per_gpu),
            "architecture": str(architecture),
        }
        if feasible_queue_wait_ms:
            req["feasible_queue_wait_ms"] = {str(k): float(v) for k, v in feasible_queue_wait_ms.items()}
        if active_dit_slo_critical:
            req["active_dit_slo_critical"] = {str(k): int(v) for k, v in active_dit_slo_critical.items()}
        if active_dit_height:
            req["active_dit_height"] = {str(k): int(v) for k, v in active_dit_height.items()}
        chosen = int(self._op_with_workers("select_initial_gpu", req, workers, gpu_busy or {})["gpu_id"])
        if chosen < 0:
            raise RuntimeError("select_initial_gpu returned negative gpu_id")
        return chosen

    def select_static_gen_gpu(
        self,
        *,
        routing_mode: str,
        static_und_ranks: Sequence[int],
        static_gen_ranks: Sequence[int],
        src_und_gpu: int,
        workers: Mapping[int, WorkerState] | None = None,
        gpu_busy: Mapping[int, bool] | None = None,
        required_kv_bytes: int = 64 * MIB,
    ) -> int:
        req = {
            "routing_mode": str(routing_mode),
            "static_und_ranks": [int(x) for x in static_und_ranks],
            "static_gen_ranks": [int(x) for x in static_gen_ranks],
            "src_und_gpu": int(src_und_gpu),
            "required_kv_bytes": int(required_kv_bytes),
        }
        chosen = int(self._op_with_workers("select_static_gen_gpu", req, workers, gpu_busy or {})["gpu_id"])
        if chosen < 0:
            raise RuntimeError("select_static_gen_gpu returned negative gpu_id")
        return chosen

    def select_oom_retry_gpu(
        self,
        *,
        num_gpus: int,
        routing_mode: str,
        static_und_ranks: Sequence[int],
        failed_gpu: int,
        workers: Mapping[int, WorkerState] | None = None,
        gpu_busy: Mapping[int, bool] | None = None,
    ) -> int:
        req = {"num_gpus": int(num_gpus), "routing_mode": str(routing_mode), "static_und_ranks": [int(x) for x in static_und_ranks], "failed_gpu": int(failed_gpu)}
        chosen = int(self._op_with_workers("select_oom_retry_gpu", req, workers, gpu_busy or {})["gpu_id"])
        return int(failed_gpu) if chosen < 0 else chosen

    def plan_and_reserve_transition(
        self,
        *,
        routing_mode: str,
        static_und_ranks: Sequence[int],
        static_gen_ranks: Sequence[int],
        req: CPTGRequestSpec,
        est_dit_ms: float,
        workers: dict[int, WorkerState] | None = None,
        gpu_busy: Mapping[int, bool] | None = None,
        use_pacer: bool = True,
        now_ms: float = 0.0,
        feasible_queue_wait_ms: Mapping[int, float] | None = None,
    ) -> tuple[RouteDecision, str]:
        _ = req.effective_state_bytes()
        payload: dict[str, Any] = {
            "routing_mode": str(routing_mode),
            "static_und_ranks": [int(x) for x in static_und_ranks],
            "static_gen_ranks": [int(x) for x in static_gen_ranks],
            "req": req.to_dict(),
            "est_dit_ms": float(est_dit_ms),
            "use_pacer": bool(use_pacer),
            "now_ms": float(now_ms),
        }
        if feasible_queue_wait_ms:
            payload["feasible_queue_wait_ms"] = {str(k): float(v) for k, v in feasible_queue_wait_ms.items()}
        out = self._op_with_workers("plan_and_reserve", payload, workers, gpu_busy or {})
        if workers is not None and "workers" in out:
            w_out = out["workers"]
            for item in (w_out.values() if isinstance(w_out, Mapping) else w_out):
                gid = int(item["gpu_id"])
                if gid in workers:
                    workers[gid].kv_free_bytes = int(item["kv_free_bytes"])
                    workers[gid].queue_wait_ms = float(item["queue_wait_ms"])
                    workers[gid].expert_alpha = float(item["expert_alpha"])
        return RouteDecision.from_dict(out["decision"]), str(out["ship_mode"])

    def reserve_kv_bytes(self, gpu_id: int, reserved_kv_bytes: int) -> None:
        res_kv = max(0, int(reserved_kv_bytes))
        if res_kv > 0:
            self._op("reserve_kv_bytes", {"gpu_id": int(gpu_id), "reserved_kv_bytes": res_kv})

    def release_kv_reservation(self, gpu_id: int, reserved_kv_bytes: int, *, latest_kv_free_bytes: int | None = None, telemetry_seq: int | None = None) -> None:
        req: dict[str, Any] = {"gpu_id": int(gpu_id), "reserved_kv_bytes": max(0, int(reserved_kv_bytes))}
        if latest_kv_free_bytes is not None:
            req["latest_kv_free_bytes"] = int(latest_kv_free_bytes)
        if telemetry_seq is not None:
            req["telemetry_seq"] = int(telemetry_seq)
        self._op("release_kv_reservation", req)

    def reserve_dit_queue(self, gpu_id: int, est_dit_ms: float) -> None:
        self._op("reserve_dit_queue", {"gpu_id": int(gpu_id), "est_dit_ms": float(est_dit_ms)})

    def release_dit_reservation(self, gpu_id: int, est_dit_ms: float) -> None:
        self._op("release_dit_reservation", {"gpu_id": int(gpu_id), "est_dit_ms": float(est_dit_ms)})

    def reassign_dit_reservation(
        self,
        old_gpu: int,
        new_gpu: int,
        est_dit_ms: float,
        *,
        kv_bytes_to_move: int = 0,
        release_kv_on_new: bool = False,
    ) -> None:
        self._op(
            "reassign_dit_reservation",
            {
                "old_gpu": int(old_gpu),
                "new_gpu": int(new_gpu),
                "est_dit_ms": float(est_dit_ms),
                "kv_bytes_to_move": max(0, int(kv_bytes_to_move)),
                "release_kv_on_new": bool(release_kv_on_new),
            },
        )

    def analytical_crossover_kv_mib(self, alpha: float = 0.50, gen_expert_bytes: int = 0, dit_step1_ms: float = 0.0, src_gpu: int = 0, dst_gpu: int = 1) -> float:
        return float(
            self._op(
                "crossover_kv_mib",
                {"alpha": float(alpha), "gen_expert_bytes": int(gen_expert_bytes), "dit_step1_ms": float(dit_step1_ms), "src_gpu": int(src_gpu), "dst_gpu": int(dst_gpu)},
            )["crossover_kv_mib"]
        )

    def decide(self, req: CPTGRequestSpec, workers: Mapping[int, WorkerState] | None = None, now_ms: float = 0.0) -> RouteDecision:
        _ = req.effective_state_bytes()
        return RouteDecision.from_dict(self._op_with_workers("decide", {"req": req.to_dict(), "now_ms": float(now_ms)}, workers))

    def route_batch(self, requests: list[CPTGRequestSpec], workers: Mapping[int, WorkerState] | None = None, now_ms: float = 0.0) -> list[RouteDecision]:
        for r in requests:
            _ = r.effective_state_bytes()
        eff_workers = self.worker_states_snapshot() if workers is None else workers
        payload = {"requests": [r.to_dict() for r in requests], "workers": {str(g): w.to_dict() for g, w in eff_workers.items()}, "now_ms": float(now_ms)}
        return [RouteDecision.from_dict(d) for d in self._op("route_batch", payload)]


class SoftRoleAffinityController:
    """Innovation 5B: Elastic constrained-memory soft-role affinity clustering for `bridge_mllm_dit` (InternVL-U 12 GiB).

    Partitions `N` GPUs into `k` VLM-hot (`soft_role="vlm"`) and `N - k` Decoder-hot (`soft_role="dec"`)
    ranks balanced across PCIe half-nodes, and elastically morphs `k -> k +/- 1` on sustained phase shifts
    under strict cooldown + hysteresis guards.
    """

    def __init__(
        self,
        num_gpus: int,
        topology: ClusterTopologyProfile,
        *,
        initial_k_vlm: int | None = None,
        window_s: float = 10.0,
        eval_interval_s: float = 2.0,
        cooldown_s: float = 15.0,
        hysteresis_windows: int = 3,
        min_samples: int = 4,
    ) -> None:
        self.num_gpus = max(1, int(num_gpus))
        self.topology = topology
        self.window_s = max(1.0, float(window_s))
        self.eval_interval_s = max(0.1, float(eval_interval_s))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.hysteresis_windows = max(1, int(hysteresis_windows))
        self.min_samples = max(1, int(min_samples))

        if self.num_gpus <= 1:
            self.k_vlm = 0
        else:
            default_k = max(1, min(self.num_gpus - 1, self.num_gpus // 2))
            self.k_vlm = default_k if initial_k_vlm is None else max(1, min(self.num_gpus - 1, int(initial_k_vlm)))

        self._ar_samples: list[tuple[float, float]] = []
        self._dit_samples: list[tuple[float, float]] = []
        self._last_eval_s: float | None = None
        self._last_morph_s: float | None = None
        self._sustained_dir = self._sustained_windows = self.role_morphs_total = 0
        self.current_roles: dict[int, str] = self.assign_balanced_roles(self.num_gpus, self.k_vlm, self.topology)

    @staticmethod
    def assign_balanced_roles(num_gpus: int, k_vlm: int, topology: ClusterTopologyProfile) -> dict[int, str]:
        """Distribute `k_vlm` VLM-hot ranks evenly across PCIe half-nodes, picking even slots first."""
        n = max(0, int(num_gpus))
        if n <= 1:
            return {g: "" for g in range(n)}
        k = max(1, min(n - 1, int(k_vlm)))
        groups = [sorted(int(g) for g in grp.gpu_ids if 0 <= int(g) < n) for grp in topology.half_groups]
        groups = [g for g in groups if g] or [list(range(n))]

        total_slots = sum(len(g) for g in groups)
        exact = [k * (len(g) / float(max(1, total_slots))) for g in groups]
        counts = [min(len(groups[i]), int(exact[i])) for i in range(len(groups))]
        rem = k - sum(counts)
        if rem > 0:
            for i in sorted(range(len(groups)), key=lambda i: (-(exact[i] - counts[i]), i)):
                if rem <= 0:
                    break
                if counts[i] < len(groups[i]):
                    counts[i] += 1
                    rem -= 1

        roles: dict[int, str] = {g: "dec" for g in range(n)}
        for grp_gpus, kv in zip(groups, counts):
            ordered = [g for g in grp_gpus if g % 2 == 0] + [g for g in grp_gpus if g % 2 == 1]
            for g in ordered[:kv]:
                roles[g] = "vlm"
        return roles

    def _prune(self, now_s: float) -> None:
        cutoff = float(now_s) - self.window_s
        if self._ar_samples:
            self._ar_samples = [(t, d) for (t, d) in self._ar_samples if t >= cutoff]
        if self._dit_samples:
            self._dit_samples = [(t, d) for (t, d) in self._dit_samples if t >= cutoff]

    def record_demand(self, kind: str, duration_ms: float, now_s: float) -> None:
        """Record causal AR (`"ar"`) or DiT (`"dit"`) work duration in the sliding demand window."""
        dur, ts = max(1.0, float(duration_ms)), float(now_s)
        (self._ar_samples if kind == "ar" else self._dit_samples).append((ts, dur))
        self._prune(ts)

    def maybe_rebalance(self, now_s: float) -> dict[int, str] | None:
        """Evaluate sliding-window AR/DiT demand ratio; returns updated role map iff a 1-rank morph triggers."""
        if self.num_gpus <= 1:
            return None
        ts = float(now_s)
        if self._last_eval_s is not None and (ts - self._last_eval_s) < self.eval_interval_s:
            return None
        self._last_eval_s = ts
        self._prune(ts)
        if (len(self._ar_samples) + len(self._dit_samples)) < self.min_samples:
            return None
        ar_ms = sum(d for _, d in self._ar_samples)
        tot_ms = ar_ms + sum(d for _, d in self._dit_samples)
        if tot_ms <= 0.0:
            return None

        k_target = max(1, min(self.num_gpus - 1, int(round((ar_ms / tot_ms) * float(self.num_gpus)))))
        direction = 1 if k_target > self.k_vlm else (-1 if k_target < self.k_vlm else 0)
        if direction == 0:
            self._sustained_dir = self._sustained_windows = 0
            return None
        self._sustained_windows = (self._sustained_windows + 1) if direction == self._sustained_dir else 1
        self._sustained_dir = direction
        if self._sustained_windows < self.hysteresis_windows:
            return None
        if self._last_morph_s is not None and (ts - self._last_morph_s) < self.cooldown_s:
            return None

        self.k_vlm = max(1, min(self.num_gpus - 1, self.k_vlm + direction))
        self._last_morph_s = ts
        self._sustained_dir = self._sustained_windows = 0
        self.role_morphs_total += 1
        self.current_roles = self.assign_balanced_roles(self.num_gpus, self.k_vlm, self.topology)
        return dict(self.current_roles)
