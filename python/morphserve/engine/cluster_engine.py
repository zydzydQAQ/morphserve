"""Model-agnostic async coordinator unifying `WorkerFleet`, C++ `MorphControlEngine`, `DualPathMorphRouter` & Joint SLOs."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import asynccontextmanager, contextmanager
import ctypes
from dataclasses import asdict, dataclass, field, fields
import math
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable, Iterator

from morphserve._core import control_rpc, ctrl_op, encode_json, get_core_lib, gpu_queue_op, last_error
from morphserve.router import (
    ClusterTopologyProfile,
    DualPathMorphRouter,
    HalfNodeH2DPacer,
    SoftRoleAffinityController,
    WorkerState,
    default_operator_profile,
    default_topology_for,
)

from .config import EnginePolicyConfig, RunWindowOptions
from .worker_proc import MpSpawnGpuWorkerFleet
from .worker_runtime import WorkerFleet
from .workload import InterleavedSession, InterleavedTurn, WorkloadSuite, assign_dual_trace_arrivals

MIB = 1024**2
GIB = 1024**3


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    idx = float(len(s) - 1) * (float(p) / 100.0)
    lo, hi = int(math.floor(idx)), min(len(s) - 1, int(math.ceil(idx)))
    return s[lo] if lo == hi else (s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo))


def _deterministic_think_s(
    session_id: str,
    turn_idx: int,
    bounds_or_policy: tuple[float, float] | EnginePolicyConfig,
    *,
    dist: str | None = None,
    median_s: float | None = None,
    sigma: float | None = None,
) -> float:
    if isinstance(bounds_or_policy, EnginePolicyConfig):
        lo_s, hi_s = float(bounds_or_policy.inter_turn_think_s_range[0]), float(bounds_or_policy.inter_turn_think_s_range[1])
        eff_dist = str(dist if dist is not None else bounds_or_policy.think_time_dist)
        eff_median = float(median_s if median_s is not None else bounds_or_policy.think_time_median_s)
        eff_sigma = float(sigma if sigma is not None else bounds_or_policy.think_time_sigma)
    else:
        lo_s, hi_s = float(bounds_or_policy[0]), float(bounds_or_policy[1])
        eff_dist, eff_median, eff_sigma = str(dist if dist is not None else "lognormal"), float(median_s if median_s is not None else 6.0), float(sigma if sigma is not None else 0.75)
    if hi_s <= lo_s:
        return max(0.0, lo_s)
    return float(
        control_rpc(
            "ctrl.deterministic_think_dist_s",
            {"session_id": str(session_id), "turn_idx": int(turn_idx), "lo_s": lo_s, "hi_s": hi_s, "dist": eff_dist, "median_s": eff_median, "sigma": eff_sigma},
        )["think_s"]
    )


def _build_turn_record(
    *,
    turn_idx: int,
    modality_plan: str,
    status: str,
    ar_ttft_ms: float | None = None,
    ar_tpots_ms: list[float] | None = None,
    dit_ms: float | None = None,
    height: int = 0,
    dit_steps: int | None = 0,
    kv_bytes: int = 0,
    shipped: bool = False,
    morphed: bool = False,
    has_image: bool = False,
    num_images: int = 0,
    image_res: int = 0,
    queue_ms: float = 0.0,
    h2d_weight_ms: float = 0.0,
    kv_transfer_ms: float = 0.0,
    vae_ms: float = 0.0,
    preempt_yield_ms: float = 0.0,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    tpots = ar_tpots_ms or []
    rec: dict[str, Any] = {
        "turn_idx": int(turn_idx),
        "modality_plan": str(modality_plan),
        "status": str(status),
        "ar_ttft_ms": round(ar_ttft_ms, 2) if ar_ttft_ms is not None else None,
        "ar_tpot_p95_ms": round(_percentile(tpots, 95.0), 2) if tpots else None,
        "ar_tpot_mean_ms": round(sum(tpots) / float(len(tpots)), 2) if tpots else None,
        "ar_tpot_strict_max_ms": round(max(tpots), 2) if tpots else None,
        "dit_ms": round(dit_ms, 2) if dit_ms is not None else None,
        "height": int(height),
        **({"dit_steps": int(dit_steps)} if dit_steps is not None else {}),
        "kv_bytes": int(kv_bytes),
        "shipped": bool(shipped),
        "morphed": bool(morphed),
        "has_image": bool(has_image),
        "num_images": int(num_images),
        "image_res": int(image_res),
        "queue_ms": round(float(queue_ms), 2),
        "h2d_weight_ms": round(float(h2d_weight_ms), 2),
        "kv_transfer_ms": round(float(kv_transfer_ms), 2),
        "vae_ms": round(float(vae_ms), 2),
        "preempt_yield_ms": round(float(preempt_yield_ms), 2),
    }
    if extra:
        rec.update(extra)
    return rec


def _compute_dit_slo_flags(dit_dl_ms: float, est_dit_ms: float, height: int, session_slo_intact: bool) -> tuple[float, bool, bool]:
    slack = dit_dl_ms - (time.perf_counter() * 1000.0) - est_dit_ms
    intact_now = bool(session_slo_intact and slack >= 0.0)
    crit = bool(intact_now and (height < 1024 or slack < 6000.0))
    return slack, intact_now, crit


@dataclass
class SessionOutcome:
    """Execution outcome and per-class normalized SLO compliance of one Interleaved-Bench session."""

    session_id: str
    quadrant: str
    status: str
    e2e_ms: float
    ar_ttfts_ms: list[float] = field(default_factory=list)
    ar_tpots_ms: list[float] = field(default_factory=list)
    dit_turns_ms: list[float] = field(default_factory=list)
    dit_turn_heights: list[int] = field(default_factory=list)
    dit_turn_steps: list[int] = field(default_factory=list)
    ar_slo_met: bool = True
    dit_slo_met: bool = True
    joint_slo_met: bool = True
    path_a_ships: int = 0
    path_b_morphs: int = 0
    path_b_weight_morphs: int = 0
    path_b_local_hot: int = 0
    cross_node_ships: int = 0
    cross_node_ship_bytes_list: list[int] = field(default_factory=list)
    ship_bytes_list: list[int] = field(default_factory=list)
    ship_ms_list: list[float] = field(default_factory=list)
    preempted_ar_turns: int = 0
    total_yields: int = 0
    oom_retries: int = 0
    ar_texts: list[str] = field(default_factory=list)
    ar_batch_widths: list[int] = field(default_factory=list)
    image_paths_out: list[str] = field(default_factory=list)
    error: str = ""
    arrival_offset_s: float = 0.0
    phase_label: str = ""
    think_time_ms: float = 0.0
    active_jct_ms: float = 0.0
    ar_turn_tpots_ms: list[list[float]] = field(default_factory=list)
    ar_slo_p95_tpot_met: bool = True
    ar_slo_mean_tpot_met: bool = True
    ar_slo_strict_max_tpot_met: bool = True
    turn_records: list[dict[str, Any]] = field(default_factory=list)
    planned_turns: int = 0
    planned_ar_turns: int = 0
    planned_dit_turns: int = 0
    completed_offset_s: float = 0.0
    resident_alpha_sample: float = 1.0
    ar_turn_has_image: list[bool] = field(default_factory=list)
    ar_turn_num_images: list[int] = field(default_factory=list)
    ar_turn_image_res: list[int] = field(default_factory=list)
    queue_ms: float = 0.0
    h2d_weight_ms: float = 0.0
    kv_transfer_ms: float = 0.0
    vae_ms: float = 0.0
    preempt_yield_ms: float = 0.0


@dataclass
class ClusterRunReport:
    """Aggregated canonical benchmark telemetry emitted by C++ `MorphControlEngine::aggregate_cluster_run_report`."""

    policy_name: str
    suite_name: str
    num_gpus: int
    offered_qps: float
    wall_seconds: float
    total_sessions: int
    completed_sessions: int
    oom_sessions: int
    error_sessions: int
    joint_slo_goodput_rps: float
    raw_wall_goodput_rps: float
    steady_state_goodput_rps: float
    steady_state_attainment_pct: float
    joint_slo_attainment_pct: float
    ar_slo_attainment_pct: float
    dit_slo_attainment_pct: float
    ar_ttft_p50_ms: float
    ar_ttft_p95_ms: float
    ar_ttft_p99_ms: float
    ar_tpot_p50_ms: float
    ar_tpot_p95_ms: float
    ar_tpot_p99_ms: float
    dit_turn_p50_ms: float
    dit_turn_p95_ms: float
    dit_turn_p99_ms: float
    peak_gpu_reserved_mib: float
    host_shmem_delta_gib: float
    vmm_overflow_creates: int
    vmm_super_to_fine_carves: int
    vmm_expert_evictions_for_kv: int
    vmm_expert_evictions_for_transient: int
    path_a_ships: int
    path_b_morphs: int
    preempted_ar_count: int
    total_yields: int
    worker_oom_count: int
    oom_retry_count: int
    path_b_weight_morphs: int = 0
    path_b_local_hot: int = 0
    steady_joint_slo_goodput_rps: float = 0.0
    steady_joint_slo_attainment_pct: float = 0.0
    full_trace_goodput_rps: float = 0.0
    full_trace_joint_slo_attainment_pct: float = 0.0
    full_trace_attainment_pct: float = 0.0
    peak_nvml_used_mib: float = 0.0
    peak_pytorch_reserved_mib: float = 0.0
    vmm_physical_pool_mib: float = 0.0
    survival_rate_pct: float = 100.0
    steady_state_survival_pct: float = 100.0
    dit_turn_survival_pct: float = 100.0
    session_e2e_p50_ms: float = 0.0
    session_e2e_p95_ms: float = 0.0
    session_e2e_p99_ms: float = 0.0
    all_session_e2e_p50_ms: float | None = None
    all_session_e2e_p90_ms: float | None = None
    all_session_e2e_p95_ms: float | None = None
    all_session_dit_p50_ms: float | None = None
    all_session_dit_p90_ms: float | None = None
    all_session_dit_p95_ms: float | None = None
    e2e_cdf_points: list[dict[str, Any]] = field(default_factory=list)
    dit_cdf_points: list[dict[str, Any]] = field(default_factory=list)
    cross_node_ships: int = 0
    max_cross_node_ship_bytes: int = 0
    slo_config: dict[str, Any] = field(default_factory=dict)
    slo_curve_by_k: dict[str, dict[str, float]] = field(default_factory=dict)
    slo_curve_by_dit_k: dict[str, dict[str, float]] = field(default_factory=dict)
    status: str = "ok"
    sessions: list[dict[str, Any]] = field(default_factory=list)
    steady_state_window_mode: str = "time"
    steady_window_start_s: float = 0.0
    steady_window_end_s: float = 0.0
    steady_state_sessions: int = 0
    steady_oom_sessions: int = 0
    total_planned_turns: int = 0
    completed_turns: int = 0
    turn_slo_attainment_pct: float = 0.0
    turn_slo_goodput_rps: float = 0.0
    steady_planned_turns: int = 0
    steady_completed_turns: int = 0
    steady_turn_survival_pct: float = 100.0
    steady_turn_slo_attainment_pct: float = 0.0
    steady_turn_ar_slo_attainment_pct: float = 100.0
    steady_turn_dit_slo_attainment_pct: float = 100.0
    steady_turn_slo_goodput_rps: float = 0.0
    steady_turn_goodput_tps: float = 0.0
    effective_slo_throughput_rps: float = 0.0
    steady_ar_slo_attainment_pct: float = 0.0
    steady_ar_slo_mean_pct: float = 0.0
    steady_ar_slo_strict_max_pct: float = 0.0
    steady_dit_slo_attainment_pct: float = 0.0
    active_jct_p50_ms: float = 0.0
    active_jct_p95_ms: float = 0.0
    active_jct_p99_ms: float = 0.0
    all_session_active_jct_p50_ms: float | None = None
    all_session_active_jct_p90_ms: float | None = None
    all_session_active_jct_p95_ms: float | None = None
    active_jct_cdf_points: list[dict[str, Any]] = field(default_factory=list)
    kv_host_swap_outs: int = 0
    kv_host_swap_ins: int = 0
    kv_host_swap_sessions: int = 0
    kv_host_swap_regions: int = 0
    per_turn_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    time_series_10s: list[dict[str, Any]] = field(default_factory=list)
    actual_arrival_qps: float = 0.0
    actual_steady_arrival_qps: float = 0.0
    steady_sessions_with_ar: int = 0
    steady_sessions_with_dit: int = 0
    nvml_sm_util_mean_pct: float | None = None
    nvml_mem_util_mean_pct: float | None = None
    effective_hbm_util_mean_pct: float | None = None
    ar_ttft_mean_ms: float = 0.0
    ar_tpot_mean_ms: float = 0.0
    dit_turn_mean_ms: float = 0.0
    session_e2e_mean_ms: float = 0.0
    active_jct_mean_ms: float = 0.0
    all_session_active_jct_p99_ms: float | None = None
    all_session_e2e_p99_ms: float | None = None
    all_session_dit_p99_ms: float | None = None
    cost_model_mode: str = "pipeline_analytical"
    gpu_queue_mode: str = "memory_slack"
    kv_eviction_mode: str = "swap"
    queue_reorders_total: int = 0
    queue_memory_bypasses_total: int = 0
    queue_starvation_promotions_total: int = 0
    kv_recompute_events: int = 0
    kv_recompute_evictions: int = 0
    kv_swap_hit_rate_pct: float = 100.0
    kv_swap_in_mean_ms: float = 0.0
    kv_swap_in_p95_ms: float = 0.0
    kv_recompute_total_ms: float = 0.0
    kv_saved_recompute_ms: float = 0.0
    alpha_timeline: list[dict[str, float]] = field(default_factory=list)
    latency_breakdown_ms: dict[str, Any] = field(default_factory=dict)
    nvml_compute_apps_by_rank: dict[str, Any] = field(default_factory=dict)
    nvml_max_stray_pid_count: int = 0
    nvml_max_stray_used_mib: float = 0.0
    peak_nvml_by_rank_mib: dict[str, float] = field(default_factory=dict)
    work_steals_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ClusterRunReport":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def _select_waiter_python_fallback(
    waiters: list[dict[str, Any]],
    *,
    mode: str,
    now_ms: float,
    live_free_mem_bytes: int,
    max_wait_aging_ms: float,
    max_bypasses: int,
) -> int:
    """Offline pure-Python mirror of C++ `GpuWaitQueueScheduler` used ONLY when `use_cpp=False` in unit tests."""
    if len(waiters) <= 1 or mode == "fcfs":
        return int(min(waiters, key=lambda w: (float(w["enqueue_ms"]), int(w["waiter_id"])))["waiter_id"])

    def _slack(w: dict[str, Any]) -> float:
        dl = float(w.get("slo_deadline_ms", 0.0))
        return float("inf") if dl <= 0.0 else (dl - now_ms - max(0.0, float(w.get("est_exec_ms", 0.0))))

    def _fits(w: dict[str, Any]) -> bool:
        m = int(w.get("est_mem_bytes", 0))
        return m <= 0 or m <= live_free_mem_bytes

    def _bucket(w: dict[str, Any]) -> int:
        feasible = float(w.get("slo_deadline_ms", 0.0)) <= 0.0 or _slack(w) >= 0.0
        if not feasible:
            return 2
        return 0 if bool(w.get("session_slo_intact", True)) else 1

    fitting = [w for w in waiters if _fits(w)]
    if not fitting:
        return int(min(waiters, key=lambda w: (int(w["est_mem_bytes"]), float(w["enqueue_ms"]), int(w["waiter_id"])))["waiter_id"])

    best_key = min((int(w.get("op_priority", 1)), _bucket(w)) for w in fitting)
    top = [w for w in fitting if (int(w.get("op_priority", 1)), _bucket(w)) == best_key]
    if best_key[1] == 0:
        edf = sorted(
            top,
            key=lambda w: (
                float(w["slo_deadline_ms"]) if float(w.get("slo_deadline_ms", 0.0)) > 0.0 else float("inf"),
                _slack(w),
                max(0.0, float(w.get("est_exec_ms", 0.0))),
                float(w["enqueue_ms"]),
                int(w["waiter_id"]),
            ),
        )
        t_cur, all_ok = now_ms, True
        for w in edf:
            t_cur += max(0.0, float(w.get("est_exec_ms", 0.0)))
            dl = float(w.get("slo_deadline_ms", 0.0))
            if dl > 0.0 and t_cur > dl:
                all_ok = False
                break
        if all_ok:
            return int(edf[0]["waiter_id"])
        if mode == "session_utility":
            def _ukey(w: dict[str, Any]) -> tuple[float, float, float, int]:
                ex = max(1.0, float(w.get("est_exec_ms", 1.0)))
                sunk_b = min(3.0, max(0.0, float(w.get("sunk_compute_ms", 0.0))) / 15000.0)
                util = 1.0 + 1.5 * float(max(0, int(w.get("completed_turns", 0)))) + sunk_b
                return (-(util / ex), _slack(w), float(w["enqueue_ms"]), int(w["waiter_id"]))

            return int(min(top, key=_ukey)["waiter_id"])
        return int(
            min(
                top,
                key=lambda w: (max(1.0, float(w.get("est_exec_ms", 1.0))), _slack(w), float(w["enqueue_ms"]), int(w["waiter_id"])),
            )["waiter_id"]
        )
    return int(
        min(
            top,
            key=lambda w: (
                _slack(w) if best_key[1] == 1 else max(0.0, float(w.get("est_exec_ms", 0.0))),
                float(w["enqueue_ms"]),
                int(w["waiter_id"]),
            ),
        )["waiter_id"]
    )


class MemorySlackGpuLock:
    """Async per-GPU exclusive lock delegating waiter selection to C++ `GpuWaitQueueScheduler`."""

    def __init__(
        self,
        gpu_id: int,
        *,
        mode: str = "memory_slack",
        max_wait_aging_ms: float = 45000.0,
        max_bypasses: int = 5,
        free_mem_provider: Callable[[int], int] | None = None,
        on_idle_cb: Callable[[int], None] | None = None,
        peer_locks_provider: Callable[[], list["MemorySlackGpuLock"]] | None = None,
        use_cpp: bool = True,
    ) -> None:
        self.gpu_id, self.mode = int(gpu_id), str(mode)
        self._max_wait_aging_ms, self._max_bypasses = float(max_wait_aging_ms), int(max_bypasses)
        self._free_mem_provider, self._on_idle_cb, self._peer_locks_provider = free_mem_provider, on_idle_cb, peer_locks_provider
        self._lib: Any = None
        self._handle = 0
        if use_cpp:
            self._lib = get_core_lib()
            h = int(self._lib.ms_gpu_queue_create(encode_json({"mode": self.mode, "max_wait_aging_ms": self._max_wait_aging_ms, "max_bypasses": self._max_bypasses})) or 0)
            if h == 0:
                raise RuntimeError(f"ms_gpu_queue_create failed: {last_error(self._lib)}")
            self._handle = h
        self._locked, self._holder_start_ms, self._holder_est_exec_ms, self._seq = False, 0.0, 0.0, 0
        self._waiters: list[tuple[dict[str, Any], asyncio.Future[int]]] = []

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        h = getattr(self, "_handle", 0)
        if h and self._lib is not None:
            self._handle = 0
            try:
                self._lib.ms_gpu_queue_destroy(ctypes.c_void_p(h))
            except Exception:
                pass

    def set_on_idle_cb(self, cb: Callable[[int], None] | None) -> None:
        self._on_idle_cb = cb

    def locked(self) -> bool:
        return self._locked

    def has_waiters(self) -> bool:
        return any(not f.done() for _, f in self._waiters)

    def try_claim_for_steal(self, est_exec_ms: float = 0.0) -> bool:
        """Atomically claim this idle GPU lock on behalf of a stolen waiter from a busy peer."""
        if self._locked or self.has_waiters():
            return False
        self._locked = True
        self._holder_start_ms = float(time.perf_counter() * 1000.0)
        self._holder_est_exec_ms = float(max(0.0, est_exec_ms))
        return True

    def stealable_waiters(self) -> list[dict[str, Any]]:
        """Snapshot of currently queued waiters eligible for late-binding peer work-stealing."""
        return [s for (s, f) in self._waiters if (not f.done()) and bool(s.get("stealable", False))]

    def try_steal_waiter(self, waiter_id: int, dst_gpu: int) -> bool:
        """Atomically remove `waiter_id` from this GPU's wait queue and resolve it to `dst_gpu`."""
        target_wid = int(waiter_id)
        for idx, (s, f) in enumerate(self._waiters):
            if int(s["waiter_id"]) == target_wid:
                if f.done():
                    return False
                self._waiters.pop(idx)
                f.set_result(int(dst_gpu))
                return True
        return False

    def update_holder_exec_ms(self, est_exec_ms: float) -> None:
        if self._locked:
            self._holder_start_ms = time.perf_counter() * 1000.0
            self._holder_est_exec_ms = max(0.0, float(est_exec_ms))

    def feasible_wait_ms(self, now_ms: float | None = None) -> float:
        t_now = (time.perf_counter() * 1000.0) if now_ms is None else float(now_ms)
        rem_active = (max(250.0, self._holder_est_exec_ms - max(0.0, t_now - self._holder_start_ms)) if self._holder_est_exec_ms > 0.0 else 250.0) if self._locked else 0.0
        queued_feasible = 0.0
        hard_age_ms = 1.85 * self._max_wait_aging_ms if self._max_wait_aging_ms > 0.0 else 0.0
        for spec, fut in self._waiters:
            if fut.done():
                continue
            ex = max(0.0, float(spec.get("est_exec_ms", 0.0)))
            if hard_age_ms > 0.0 and (t_now - float(spec.get("enqueue_ms", t_now)) + rem_active) >= hard_age_ms:
                queued_feasible += ex
            elif bool(spec.get("session_slo_intact", True)):
                dl = float(spec.get("slo_deadline_ms", 0.0))
                if dl <= 0.0 or (dl - t_now - ex) >= 0.0:
                    queued_feasible += ex
        return rem_active + queued_feasible

    def wait_ahead_of_ms(self, waiter_id: int, now_ms: float | None = None) -> float:
        """Estimated wait time strictly AHEAD of `waiter_id` (excludes `waiter_id`'s own `est_exec_ms`)."""
        t_now = (time.perf_counter() * 1000.0) if now_ms is None else float(now_ms)
        rem_active = (max(250.0, self._holder_est_exec_ms - max(0.0, t_now - self._holder_start_ms)) if self._holder_est_exec_ms > 0.0 else 250.0) if self._locked else 0.0
        target_wid = int(waiter_id)
        target_spec = next((s for s, f in self._waiters if (not f.done()) and int(s["waiter_id"]) == target_wid), None)
        if target_spec is None:
            return rem_active
        target_prio, target_enq = int(target_spec.get("op_priority", 1)), float(target_spec.get("enqueue_ms", t_now))
        ahead_ms = 0.0
        for s, f in self._waiters:
            if f.done() or int(s["waiter_id"]) == target_wid:
                continue
            sp, se = int(s.get("op_priority", 1)), float(s.get("enqueue_ms", t_now))
            if sp < target_prio or (sp == target_prio and (se, int(s["waiter_id"])) < (target_enq, target_wid)):
                if not bool(s.get("session_slo_intact", True)):
                    continue
                ex = max(0.0, float(s.get("est_exec_ms", 0.0)))
                dl = float(s.get("slo_deadline_ms", 0.0))
                if dl <= 0.0 or (dl - t_now - ex) >= 0.0:
                    ahead_ms += ex
        return rem_active + ahead_ms

    def stats(self) -> dict[str, int]:
        if not self._handle or self._lib is None:
            return {"dispatches_total": 0, "reorders_total": 0, "memory_bypasses_total": 0, "starvation_promotions_total": 0}
        return {k: int(v) for k, v in gpu_queue_op(self._handle, "stats", lib=self._lib).items()}

    async def acquire_with_steal(
        self,
        *,
        est_mem_bytes: int = 0,
        est_exec_ms: float = 0.0,
        slo_deadline_ms: float = 0.0,
        op_priority: int = 1,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        sunk_compute_ms: float = 0.0,
        state_bytes: int = 0,
        src_gpu: int = -1,
        stealable: bool = False,
        op_kind: str = "dit",
    ) -> int:
        """Acquire this GPU lock or be atomically stolen onto an idle peer GPU; returns the granted GPU ID."""
        if not self._locked and not self._waiters:
            self._locked, self._holder_start_ms, self._holder_est_exec_ms = True, time.perf_counter() * 1000.0, max(0.0, float(est_exec_ms))
            return self.gpu_id
        fut: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        self._seq += 1
        entry = (
            {
                "waiter_id": self._seq, "enqueue_ms": time.perf_counter() * 1000.0, "est_mem_bytes": max(0, int(est_mem_bytes)),
                "est_exec_ms": max(0.0, float(est_exec_ms)), "slo_deadline_ms": max(0.0, float(slo_deadline_ms)),
                "op_priority": int(op_priority), "bypass_count": 0, "session_slo_intact": bool(session_slo_intact),
                "completed_turns": int(max(0, completed_turns)), "sunk_compute_ms": float(max(0.0, sunk_compute_ms)),
                "state_bytes": int(max(0, state_bytes)), "src_gpu": int(src_gpu if src_gpu >= 0 else self.gpu_id),
                "stealable": bool(stealable), "op_kind": str(op_kind),
            },
            fut,
        )
        self._waiters.append(entry)
        try:
            granted_gpu = await fut
        except BaseException:
            if not fut.done():
                try:
                    self._waiters.remove(entry)
                except ValueError:
                    pass
            elif not fut.cancelled():
                granted = int(fut.result())
                if granted == self.gpu_id:
                    self.release()
                elif self._peer_locks_provider is not None:
                    peers = self._peer_locks_provider()
                    if 0 <= granted < len(peers):
                        peers[granted].release()
            raise
        return int(granted_gpu)

    async def acquire(
        self,
        *,
        est_mem_bytes: int = 0,
        est_exec_ms: float = 0.0,
        slo_deadline_ms: float = 0.0,
        op_priority: int = 1,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        sunk_compute_ms: float = 0.0,
        state_bytes: int = 0,
        src_gpu: int = -1,
    ) -> bool:
        await self.acquire_with_steal(
            est_mem_bytes=est_mem_bytes, est_exec_ms=est_exec_ms, slo_deadline_ms=slo_deadline_ms,
            op_priority=op_priority, session_slo_intact=session_slo_intact, completed_turns=completed_turns,
            sunk_compute_ms=sunk_compute_ms, state_bytes=state_bytes, src_gpu=src_gpu, stealable=False,
        )
        return True

    def release(self) -> None:
        if not self._locked:
            raise RuntimeError("MemorySlackGpuLock.release() called on unlocked lock")
        self._waiters = [(s, f) for s, f in self._waiters if not f.done()]
        if not self._waiters:
            self._locked, self._holder_start_ms, self._holder_est_exec_ms = False, 0.0, 0.0
            if self._on_idle_cb is not None:
                self._on_idle_cb(self.gpu_id)
            return
        live_free = 0
        if self._free_mem_provider is not None:
            try:
                live_free = max(0, int(self._free_mem_provider(self.gpu_id)))
            except Exception:
                live_free = 0
        now_ms = float(time.perf_counter() * 1000.0)
        rem_by_id: dict[int, dict[str, Any]] = {}
        if self._handle and self._lib is not None:
            resp = gpu_queue_op(self._handle, "select", {"waiters": [s for s, _ in self._waiters], "now_ms": now_ms, "live_free_mem_bytes": live_free}, lib=self._lib)
            sel = resp.get("selected")
            rem_by_id = {int(w["waiter_id"]): w for w in resp.get("remaining_waiters", [])}
            chosen_wid = int(sel["waiter_id"]) if isinstance(sel, Mapping) else int(self._waiters[0][0]["waiter_id"])
        else:
            chosen_wid = _select_waiter_python_fallback(
                [s for s, _ in self._waiters],
                mode=self.mode, now_ms=now_ms, live_free_mem_bytes=live_free,
                max_wait_aging_ms=self._max_wait_aging_ms, max_bypasses=self._max_bypasses,
            )
        chosen_fut: asyncio.Future[int] | None = None
        chosen_est = 0.0
        next_waiters: list[tuple[dict[str, Any], asyncio.Future[int]]] = []
        for s, f in self._waiters:
            wid = int(s["waiter_id"])
            if wid == chosen_wid and chosen_fut is None:
                chosen_fut, chosen_est = f, max(0.0, float(s.get("est_exec_ms", 0.0)))
            else:
                if wid in rem_by_id:
                    s["bypass_count"] = int(rem_by_id[wid].get("bypass_count", s.get("bypass_count", 0)))
                next_waiters.append((s, f))
        self._waiters = next_waiters
        if chosen_fut is not None and not chosen_fut.done():
            self._holder_start_ms, self._holder_est_exec_ms = time.perf_counter() * 1000.0, chosen_est
            chosen_fut.set_result(self.gpu_id)
        else:
            self._locked, self._holder_start_ms, self._holder_est_exec_ms = False, 0.0, 0.0
            if self._on_idle_cb is not None:
                self._on_idle_cb(self.gpu_id)

    async def __aenter__(self) -> None:
        await self.acquire()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class ClusterWorkStealPool:
    """Innovation 4: Strictly causal, state-cost-aware late-binding work-stealing across peer GPUs."""

    def __init__(
        self,
        locks: list[MemorySlackGpuLock],
        topo: ClusterTopologyProfile,
        *,
        free_mem_provider: Callable[[int], int],
        morph_cost_provider: Callable[[int, Mapping[str, Any]], float] | None = None,
        can_steal_to_gpu: Callable[[int, Mapping[str, Any]], bool] | None = None,
        max_inter_node_state_bytes: int = 128 * MIB,
        hysteresis_ms: float = 300.0,
        enabled: bool = True,
    ) -> None:
        self.locks, self.topo, self.free_mem_provider = locks, topo, free_mem_provider
        self.morph_cost_provider = morph_cost_provider or (lambda _g, _s: 0.0)
        self.can_steal_to_gpu = can_steal_to_gpu or (lambda _g, _s: True)
        self.max_inter_node_state_bytes = int(max(0, max_inter_node_state_bytes))
        self.hysteresis_ms = float(max(0.0, hysteresis_ms))
        self.enabled = bool(enabled)
        self.work_steals_total: int = 0
        self._in_steal: bool = False

    def estimate_ship_ms(self, src_gpu: int, dst_gpu: int, state_bytes: int) -> float:
        if src_gpu < 0 or src_gpu == dst_gpu or state_bytes <= 0:
            return 0.0
        bw_gbps = max(0.5, float(self.topo.effective_p2p_gbps(src_gpu, dst_gpu)))
        handoff_ms = float(self.topo.intra_node_handoff_ms if self.topo.same_node(src_gpu, dst_gpu) else self.topo.inter_node_handoff_ms)
        return (float(state_bytes) / (bw_gbps * 1e9)) * 1000.0 + handoff_ms

    def on_gpu_idle(self, idle_gpu: int, *, now_ms: float | None = None) -> int | None:
        """Attempt to atomically steal one qualifying waiter onto `idle_gpu`. Returns stolen `waiter_id` or `None`."""
        if (not self.enabled) or self._in_steal or idle_gpu < 0 or idle_gpu >= len(self.locks):
            return None
        idle_lock = self.locks[idle_gpu]
        if idle_lock.locked() or idle_lock.has_waiters():
            return None
        self._in_steal = True
        try:
            t_now = float(time.perf_counter() * 1000.0) if now_ms is None else float(now_ms)
            idle_free_b = max(0, int(self.free_mem_provider(idle_gpu)))
            best_score: tuple[int, float, float] | None = None
            best_src_lock: MemorySlackGpuLock | None = None
            best_spec: dict[str, Any] | None = None
            for src_gpu, src_lock in enumerate(self.locks):
                if src_gpu == idle_gpu:
                    continue
                for spec in src_lock.stealable_waiters():
                    t_wait_src = float(src_lock.wait_ahead_of_ms(int(spec["waiter_id"]), t_now))
                    if t_wait_src <= self.hysteresis_ms or not self.can_steal_to_gpu(idle_gpu, spec):
                        continue
                    est_mem = int(spec.get("est_mem_bytes", 0))
                    if est_mem > 0 and est_mem > idle_free_b:
                        continue
                    state_b = max(0, int(spec.get("state_bytes", 0)))
                    origin_gpu = int(spec.get("src_gpu", src_gpu))
                    if origin_gpu >= 0 and origin_gpu != idle_gpu and (not self.topo.same_node(origin_gpu, idle_gpu)) and state_b > self.max_inter_node_state_bytes:
                        continue
                    t_ship = self.estimate_ship_ms(origin_gpu, idle_gpu, state_b)
                    t_morph = max(0.0, float(self.morph_cost_provider(idle_gpu, spec)))
                    net_gain_ms = t_wait_src - (t_ship + t_morph + self.hysteresis_ms)
                    if net_gain_ms <= 0.0:
                        continue
                    intact_flag = 1 if bool(spec.get("session_slo_intact", True)) else 0
                    sunk_b = min(3.0, max(0.0, float(spec.get("sunk_compute_ms", 0.0))) / 15000.0)
                    util = 1.0 + 1.5 * float(max(0, int(spec.get("completed_turns", 0)))) + sunk_b
                    score = (intact_flag, util, net_gain_ms)
                    if best_score is None or score > best_score:
                        best_score, best_src_lock, best_spec = score, src_lock, spec
            if best_src_lock is None or best_spec is None:
                return None
            if not idle_lock.try_claim_for_steal(est_exec_ms=float(best_spec.get("est_exec_ms", 0.0))):
                return None
            wid = int(best_spec["waiter_id"])
            if best_src_lock.try_steal_waiter(wid, idle_gpu):
                self.work_steals_total += 1
                return wid
            idle_lock.release()
            return None
        finally:
            self._in_steal = False


class MorphServeClusterEngine:
    """Central async coordinator driving `WorkerFleet` + C++17 `MorphControlEngine` + `DualPathMorphRouter`."""

    def __init__(
        self,
        policy: EnginePolicyConfig,
        model_dir: Path = Path("."),
        bench_root: Path = Path("."),
        tmp_root: Path = Path("/tmp/morphserve_engine_tmp"),
        *,
        fleet: WorkerFleet | None = None,
        topology: ClusterTopologyProfile | None = None,
    ) -> None:
        self.policy, self.model_dir, self.bench_root, self.tmp_root = policy, Path(model_dir), Path(bench_root), Path(tmp_root)
        self.topo = topology or default_topology_for(int(policy.num_gpus), gpus_per_node=min(8, max(1, int(policy.num_gpus))))
        self.pacer = HalfNodeH2DPacer(self.topo, max_concurrent_per_half=1) if policy.use_h2d_pacer else None
        self.router = DualPathMorphRouter(self.topo, pacer=self.pacer, cost_model_mode=self.policy.cost_model_mode)
        self.fleet: WorkerFleet = fleet or MpSpawnGpuWorkerFleet(policy, self.model_dir, self.bench_root, topology=self.topo)
        self._lib = get_core_lib()
        self._ctrl_handle = self._create_ctrl_handle(self.policy)

        self._pending_futures: dict[str, tuple[int, asyncio.AbstractEventLoop, asyncio.Future]] = {}
        self._faulted_ranks: dict[int, str] = {}
        self._fut_lock = threading.Lock()
        self._cmd_seq = 0
        self._gpu_locks: list[MemorySlackGpuLock] = []
        self._work_steal_pool: ClusterWorkStealPool | None = None
        self._soft_role_ctrl: SoftRoleAffinityController | None = None
        self._xfer_locks: list[asyncio.Lock] = []
        self._dst_staging_sems: list[asyncio.Semaphore] = []
        self._compact_staging_sems: list[asyncio.Semaphore] = []
        self._inflight_ar_on_gpu: dict[int, int] = {}
        self._ar_drained_events: list[asyncio.Event] = []
        self._active_dit_ranks: dict[int, int] = {}
        self._active_dit_slo_critical: dict[int, int] = {}
        self._active_dit_slack_budget_ms: dict[int, float | None] = {}
        self._active_dit_gen: dict[int, int] = {}
        self._active_preemptions: dict[int, int] = {}
        self._suites_completed, self._started, self.host_shmem_delta_gib = 0, False, 0.0
        self._image_res_cache: dict[str, int] = {}
        self._pending_bg_releases: dict[tuple[int, str], asyncio.Task[Any]] = {}
        self._nccl_stream_threshold_bytes = 64 * MIB
        self._nccl_stream_chunk_bytes = 64 * MIB

    def _probe_image_max_edge(self, rel_path: str, fallback: int = 512) -> int:
        key = str(rel_path)
        if key in self._image_res_cache:
            return self._image_res_cache[key]
        p = Path(key) if os.path.isabs(key) else (self.bench_root / key)
        res = int(fallback)
        if p.is_file():
            try:
                from PIL import Image

                with Image.open(p) as im:
                    res = max(int(im.size[0]), int(im.size[1]))
            except Exception:
                pass
        if len(self._image_res_cache) < 1024:
            self._image_res_cache[key] = res
        return res

    def __del__(self) -> None:
        h = getattr(self, "_ctrl_handle", 0)
        if h:
            self._ctrl_handle = 0
            try:
                self._lib.ms_ctrl_destroy(ctypes.c_void_p(h))
            except Exception:
                pass

    def _create_ctrl_handle(self, policy: EnginePolicyConfig) -> int:
        h = int(self._lib.ms_ctrl_create(encode_json(policy.to_dict()), encode_json(self.topo.to_dict()), ctypes.c_void_p(self.router._handle)) or 0)
        if h == 0:
            raise RuntimeError(f"ms_ctrl_create failed: {last_error(self._lib)}")
        return h

    @contextmanager
    def _scoped_ctrl_handle(self, eff_policy: EnginePolicyConfig) -> Iterator[int]:
        if eff_policy == self.policy:
            yield self._ctrl_handle
            return
        h = self._create_ctrl_handle(eff_policy)
        try:
            yield h
        finally:
            self._lib.ms_ctrl_destroy(ctypes.c_void_p(h))

    @property
    def worker_states(self) -> dict[int, WorkerState]:
        return self.router.worker_states_snapshot()

    def _next_cmd_id(self) -> str:
        self._cmd_seq += 1
        return f"cmd_{self._cmd_seq}"

    def _handle_worker_fault(self, ranks: list[int], reason: str) -> None:
        dead = {int(r) for r in ranks}
        if not dead:
            return
        err_payload, victims = {"status": "error", "error": str(reason)}, []
        with self._fut_lock:
            for r in dead:
                self._faulted_ranks[r] = str(reason)
            for k, (rk, lp, ft) in list(self._pending_futures.items()):
                if rk in dead:
                    self._pending_futures.pop(k, None)
                    victims.append((lp, ft))
        for lp, ft in victims:
            if not lp.is_closed():
                lp.call_soon_threadsafe(lambda f=ft, m=err_payload: None if f.done() else f.set_result(m))

    def _handle_worker_ack(self, msg: dict[str, Any]) -> None:
        cid = msg.get("cmd_id")
        if cid is None:
            return
        with self._fut_lock:
            entry = self._pending_futures.pop(str(cid), None)
        if entry is not None and not entry[1].is_closed():
            entry[1].call_soon_threadsafe(lambda f=entry[2], m=msg: None if f.done() else f.set_result(m))

    def _sync_worker_telemetry(self, rank: int, msg: Mapping[str, Any]) -> None:
        alpha = float(msg["resident_alpha"]) if "resident_alpha" in msg else None
        kv_free = int(msg["kv_free_bytes"]) if "kv_free_bytes" in msg else None
        t_seq = int(msg["telemetry_seq"]) if "telemetry_seq" in msg else None
        if alpha is not None or kv_free is not None:
            self.router.update_worker_telemetry(int(rank), expert_alpha=alpha, kv_free_bytes=kv_free, telemetry_seq=t_seq)

    def _init_router_workers_from_acks(self, workers_info: Mapping[Any, Mapping[str, Any]]) -> None:
        n, free_est = int(self.policy.num_gpus), 22 * GIB if self.policy.use_tripool_vmm else 10 * GIB
        alphas, kv_frees = {}, {}
        for rank in range(n):
            info = workers_info.get(rank) or workers_info.get(str(rank)) or {}
            alphas[rank] = float(info.get("resident_alpha", self.policy.initial_alphas.get(rank, 1.0)))
            kv_frees[rank] = int(info.get("kv_free_bytes", free_est))
        self.router.init_workers(num_gpus=n, role_of=self.policy.role_of, initial_alphas=alphas, kv_free_bytes=kv_frees)

    def _free_mem_bytes_for_gpu(self, gpu: int) -> int:
        try:
            return max(0, int(self.router.get_worker_state(gpu).kv_free_bytes))
        except Exception:
            return 0

    @staticmethod
    def _is_quota_constrained(eff_policy: EnginePolicyConfig) -> bool:
        return bool(
            (getattr(eff_policy, "gpu_memory_quota_mib", None) or 0.0) > 0.0
            or (
                getattr(eff_policy, "gpu_memory_fraction", None) is not None
                and float(getattr(eff_policy, "gpu_memory_fraction")) < 0.999
            )
        )

    @staticmethod
    def _speculative_loopback_enabled(eff_policy: EnginePolicyConfig) -> bool:
        """Gate Innovation 3 strictly to MorphServe `tight_mot` + `dual_path` + `use_module3_cow_loopback`."""
        if eff_policy.cptg_architecture != "tight_mot" or eff_policy.routing_mode != "dual_path" or not bool(eff_policy.use_module3_cow_loopback):
            return False
        explicit = getattr(eff_policy, "enable_speculative_loopback", None)
        if explicit is not None:
            return bool(explicit)
        return os.environ.get("MORPHSERVE_SPECULATIVE_LOOPBACK", "1").strip().lower() not in ("0", "false", "no")

    def _schedule_speculative_loopback(self, rank: int, ctx_id: str) -> None:
        """Fire-and-forget lowest-priority think-time speculative feature prewarm (zero latency cost)."""
        with self._fut_lock:
            if int(rank) in self._faulted_ranks:
                return
        try:
            self.fleet.send(int(rank), {"op": "SPEC_LOOPBACK", "ctx_id": str(ctx_id), "expect_ack": False})
        except Exception:
            pass

    @staticmethod
    def _soft_role_affinity_enabled(eff_policy: EnginePolicyConfig) -> bool:
        """Gate Innovation 5B soft-role clustering strictly to constrained `bridge_mllm_dit` + `dual_path`."""
        if eff_policy.cptg_architecture != "bridge_mllm_dit" or eff_policy.routing_mode != "dual_path" or int(eff_policy.num_gpus) < 2:
            return False
        if not MorphServeClusterEngine._is_quota_constrained(eff_policy):
            return False
        explicit = getattr(eff_policy, "enable_soft_role_affinity", None)
        if explicit is not None:
            return bool(explicit)
        return os.environ.get("MORPHSERVE_ENABLE_SOFT_ROLE_AFFINITY", "1").strip().lower() not in ("0", "false", "no")

    def _record_soft_role_demand(self, kind: str, duration_ms: float) -> None:
        ctrl = self._soft_role_ctrl
        if ctrl is None:
            return
        now_s = time.perf_counter()
        ctrl.record_demand(kind, duration_ms, now_s)
        updated = ctrl.maybe_rebalance(now_s)
        if updated is not None:
            self.router.set_soft_roles(updated)

    @staticmethod
    def _work_stealing_enabled(eff_policy: EnginePolicyConfig) -> bool:
        """Gate Innovation 4 work-stealing strictly to MorphServe `dual_path` (C3 frozen-baseline fairness)."""
        if eff_policy.routing_mode != "dual_path" or int(eff_policy.num_gpus) <= 1:
            return False
        explicit = getattr(eff_policy, "enable_work_stealing", None)
        if explicit is not None:
            return bool(explicit)
        return os.environ.get("MORPHSERVE_ENABLE_WORK_STEALING", "1").strip().lower() not in ("0", "false", "no")

    def _estimate_steal_morph_ms(self, eff_policy: EnginePolicyConfig, idle_gpu: int, spec: Mapping[str, Any]) -> float:
        """Causal morph cost estimate on `idle_gpu` for a stolen DiT/PREP waiter."""
        if str(spec.get("op_kind", "dit")) != "dit":
            return 0.0
        try:
            alpha = max(0.0, min(1.0, float(self.router.get_worker_state(idle_gpu).expert_alpha)))
        except Exception:
            alpha = 1.0
        if alpha >= 0.99:
            return 0.0
        expert_b = float(default_operator_profile().expert_bytes(eff_policy.model_family))
        h2d_gbps = max(1.0, float(self.topo.effective_h2d_gbps(idle_gpu, 1)))
        raw_h2d_ms = ((1.0 - alpha) * expert_b / (h2d_gbps * 1e9)) * 1000.0
        return raw_h2d_ms * (0.30 if eff_policy.use_expert_pager else 1.0)

    def _build_gpu_locks(self, eff_policy: EnginePolicyConfig) -> list[MemorySlackGpuLock]:
        for lk in self._gpu_locks:
            if hasattr(lk, "close"):
                lk.close()
        locks: list[MemorySlackGpuLock] = []
        for g in range(eff_policy.num_gpus):
            locks.append(
                MemorySlackGpuLock(
                    g, mode=eff_policy.gpu_queue_mode, max_wait_aging_ms=eff_policy.gpu_queue_max_aging_ms,
                    max_bypasses=eff_policy.gpu_queue_max_bypasses, free_mem_provider=self._free_mem_bytes_for_gpu,
                    peer_locks_provider=lambda _locks=locks: _locks,
                )
            )
        is_copaged_bridge = (eff_policy.cptg_architecture == "bridge_mllm_dit") and self._is_quota_constrained(eff_policy)

        def _can_steal_to(idle_gpu: int, spec: Mapping[str, Any]) -> bool:
            with self._fut_lock:
                if idle_gpu in self._faulted_ranks:
                    return False
            if self._inflight_ar_on_gpu.get(idle_gpu, 0) > 0:
                return False
            if is_copaged_bridge and str(spec.get("op_kind", "dit")) == "dit":
                try:
                    if float(self.router.get_worker_state(idle_gpu).expert_alpha) <= 0.01:
                        return False
                except Exception:
                    return False
            return True

        steal_enabled = self._work_stealing_enabled(eff_policy)
        pool = ClusterWorkStealPool(
            locks, self.topo, free_mem_provider=self._free_mem_bytes_for_gpu,
            morph_cost_provider=lambda g, s: self._estimate_steal_morph_ms(eff_policy, g, s),
            can_steal_to_gpu=_can_steal_to, enabled=steal_enabled,
        )
        self._work_steal_pool = pool
        if steal_enabled:
            for lk in locks:
                lk.set_on_idle_cb(pool.on_gpu_idle)

        if self._soft_role_affinity_enabled(eff_policy):
            self._soft_role_ctrl = SoftRoleAffinityController(int(eff_policy.num_gpus), self.topo)
            self.router.set_soft_roles(self._soft_role_ctrl.current_roles)
        else:
            self._soft_role_ctrl = None
            self.router.set_soft_roles({g: "" for g in range(int(eff_policy.num_gpus))})
        return locks

    def _reset_rank_runtime_state(self, n_gpus: int, *, rebuild_locks_policy: EnginePolicyConfig | None = None) -> None:
        if rebuild_locks_policy is not None:
            self._gpu_locks = self._build_gpu_locks(rebuild_locks_policy)
            self._xfer_locks = [asyncio.Lock() for _ in range(n_gpus)]
            self._dst_staging_sems = [asyncio.Semaphore(1) for _ in range(n_gpus)]
            self._compact_staging_sems = [asyncio.Semaphore(16) for _ in range(n_gpus)]
            self._ar_drained_events = [asyncio.Event() for _ in range(n_gpus)]
            for ev in self._ar_drained_events:
                ev.set()
        self._inflight_ar_on_gpu = {g: 0 for g in range(n_gpus)}
        self._active_dit_ranks = {g: 0 for g in range(n_gpus)}
        self._active_dit_slo_critical = {g: 0 for g in range(n_gpus)}
        self._active_dit_slack_budget_ms = {g: None for g in range(n_gpus)}
        self._active_dit_gen = {g: 0 for g in range(n_gpus)}
        self._active_preemptions = {g: 0 for g in range(n_gpus)}

    def _ensure_async_primitives(self) -> None:
        n = self.policy.num_gpus
        if len(self._gpu_locks) != n:
            self._gpu_locks = self._build_gpu_locks(self.policy)
        if len(self._xfer_locks) != n:
            self._xfer_locks = [asyncio.Lock() for _ in range(n)]
        if len(self._dst_staging_sems) != n:
            self._dst_staging_sems = [asyncio.Semaphore(1) for _ in range(n)]
        if len(self._compact_staging_sems) != n:
            self._compact_staging_sems = [asyncio.Semaphore(16) for _ in range(n)]
        if len(self._ar_drained_events) != n:
            self._ar_drained_events = [asyncio.Event() for _ in range(n)]
            for ev in self._ar_drained_events:
                ev.set()

    def _schedule_bg_op(self, rank: int, ctx_id: str, payload: dict[str, Any]) -> None:
        key = (int(rank), str(ctx_id))
        prev = self._pending_bg_releases.get(key)

        async def _run() -> None:
            if prev is not None and not prev.done():
                try:
                    await prev
                except Exception:
                    pass
            try:
                await self._rpc(int(rank), payload)
            except Exception:
                pass
            finally:
                if self._pending_bg_releases.get(key) is task:
                    self._pending_bg_releases.pop(key, None)

        task = asyncio.create_task(_run())
        self._pending_bg_releases[key] = task

    def _schedule_bg_release_ctx(self, rank: int, ctx_id: str) -> None:
        self._schedule_bg_op(rank, ctx_id, {"op": "RELEASE_CTX", "ctx_id": str(ctx_id)})

    def _schedule_bg_unpin_stream_ctx(self, rank: int, ctx_id: str, *, stream_id: str | None = None, release_ctx: bool = False) -> None:
        payload: dict[str, Any] = {"op": "UNPIN_STREAM_CTX", "ctx_id": str(ctx_id), "release_ctx": bool(release_ctx)}
        if stream_id is not None:
            payload["stream_id"] = str(stream_id)
        self._schedule_bg_op(rank, ctx_id, payload)

    async def _await_bg_release_ctx(self, rank: int, ctx_id: str) -> None:
        task = self._pending_bg_releases.get((int(rank), str(ctx_id)))
        if task is not None and not task.done():
            try:
                await task
            except Exception:
                pass

    async def _drain_bg_releases(self) -> None:
        while self._pending_bg_releases:
            await asyncio.gather(*list(self._pending_bg_releases.values()), return_exceptions=True)

    def start(self) -> dict[str, Any]:
        if self._started:
            return {}
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        with self._fut_lock:
            self._faulted_ranks.clear()
        init_summary = self.fleet.start(on_ack=self._handle_worker_ack, on_worker_fault=self._handle_worker_fault)
        self.host_shmem_delta_gib = float(init_summary.get("host_shmem_delta_gib", 0.0))
        self._init_router_workers_from_acks(init_summary.get("workers") or {})
        self._reset_rank_runtime_state(self.policy.num_gpus)
        self._started = True
        return init_summary

    async def _rpc(self, rank: int, payload: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
        r = int(rank)
        loop = asyncio.get_running_loop()
        cid = payload.get("cmd_id") or self._next_cmd_id()
        payload = dict(payload, cmd_id=cid)
        fut: asyncio.Future = loop.create_future()
        with self._fut_lock:
            fault = self._faulted_ranks.get(r)
            if fault is not None:
                raise RuntimeError(f"worker rank {r} faulted prior to {payload.get('op')}: {fault}")
            self._pending_futures[cid] = (r, loop, fut)
        self.fleet.send(r, payload)
        try:
            res = await asyncio.wait_for(fut, timeout=timeout_s)
        except Exception:
            with self._fut_lock:
                self._pending_futures.pop(cid, None)
            raise
        self._sync_worker_telemetry(r, res)
        if res.get("status") == "error":
            err_txt = str(res.get("error", ""))
            if "cuda" in err_txt.lower():
                self.router.update_worker_telemetry(r, expert_alpha=0.0, kv_free_bytes=0)
            raise RuntimeError(f"worker rank {r} error on {payload.get('op')}: {err_txt}\n{res.get('traceback', '')}")
        return res

    def _gpu_busy_map(self) -> dict[int, bool]:
        return {g: ((g < len(self._gpu_locks) and self._gpu_locks[g].locked()) or self._inflight_ar_on_gpu.get(g, 0) > 0) for g in range(self.policy.num_gpus)}

    @staticmethod
    def _supports_mid_dit_preemption(eff_policy: EnginePolicyConfig) -> bool:
        return str(eff_policy.preemption_mode) != "non_preemptive"

    def _feasible_wait_map(self, eff_policy: EnginePolicyConfig, *, session_slo_intact: bool = True) -> dict[int, float]:
        if eff_policy.gpu_queue_mode == "fcfs" or (not session_slo_intact) or len(self._gpu_locks) != eff_policy.num_gpus:
            return {}
        now_ms, out = time.perf_counter() * 1000.0, {}
        for g in range(eff_policy.num_gpus):
            wait_ms = self._gpu_locks[g].feasible_wait_ms(now_ms)
            inflight_ar = self._inflight_ar_on_gpu.get(g, 0)
            if inflight_ar > 0 and not self._gpu_locks[g].locked():
                wait_ms += max(250.0, min(max(0.0, float(self.router.get_worker_state(g).queue_wait_ms)), float(inflight_ar) * 1800.0))
            out[g] = wait_ms
        return out

    def _pick_initial_gpu(self, eff_policy: EnginePolicyConfig, modality_plan: str, *, session_slo_intact: bool = True) -> int:
        return self.router.select_initial_gpu(
            num_gpus=eff_policy.num_gpus, routing_mode=eff_policy.routing_mode,
            preemption_mode=eff_policy.preemption_mode if self._supports_mid_dit_preemption(eff_policy) else "non_preemptive",
            static_und_ranks=eff_policy.static_und_ranks, modality_plan=modality_plan,
            gpu_busy=self._gpu_busy_map(), active_dit_ranks=self._active_dit_ranks,
            active_preemptions=self._active_preemptions, max_preemptions_per_gpu=4,
            architecture=eff_policy.cptg_architecture,
            feasible_queue_wait_ms=self._feasible_wait_map(eff_policy, session_slo_intact=session_slo_intact),
            active_dit_slo_critical=self._active_dit_slo_critical,
        )

    def _pick_oom_retry_gpu(self, eff_policy: EnginePolicyConfig, failed_gpu: int) -> int:
        return self.router.select_oom_retry_gpu(
            num_gpus=eff_policy.num_gpus, routing_mode=eff_policy.routing_mode,
            static_und_ranks=eff_policy.static_und_ranks, failed_gpu=failed_gpu, gpu_busy=self._gpu_busy_map(),
        )

    def _plan_turn_transition(
        self,
        ctrl_handle: int,
        *,
        session_id: str,
        base_ctx_id: str,
        turn_idx: int,
        attempt: int,
        src_gpu: int,
        state_bytes: int,
        modality_plan: str,
        height: int,
        dit_steps: int,
        now_ms: float,
        src_lock_held: bool = False,
        feasible_queue_wait_ms: Mapping[int, float] | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "session_id": str(session_id), "base_ctx_id": str(base_ctx_id), "turn_idx": int(turn_idx), "attempt": int(attempt),
            "src_gpu": int(src_gpu), "state_bytes": int(state_bytes), "modality_plan": str(modality_plan),
            "height": int(height), "dit_steps": int(dit_steps), "now_ms": float(now_ms),
            "gpu_busy": {str(k): bool(v) for k, v in self._gpu_busy_map().items()}, "src_lock_held": bool(src_lock_held),
        }
        if feasible_queue_wait_ms:
            req["feasible_queue_wait_ms"] = {str(k): float(v) for k, v in feasible_queue_wait_ms.items()}
        return ctrl_op(ctrl_handle, "plan_turn_transition", req, lib=self._lib)

    def _evaluate_session_slos(
        self,
        eff_policy: EnginePolicyConfig,
        *,
        ar_ttfts_ms: list[float],
        ar_tpots_ms: list[float],
        ar_turn_tpots_ms: list[list[float]],
        dit_turns_ms: list[float],
        dit_turn_heights: list[int],
        dit_turn_steps: list[int],
        ar_turn_has_image: list[bool] | None = None,
        ar_turn_num_images: list[int] | None = None,
        ar_turn_image_res: list[int] | None = None,
        turn_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "ar_ttfts_ms": [float(x) for x in ar_ttfts_ms], "ar_tpots_ms": [float(x) for x in ar_tpots_ms],
            "ar_turn_tpots_ms": [[float(v) for v in row] for row in ar_turn_tpots_ms],
            "dit_turns_ms": [float(x) for x in dit_turns_ms],
            "dit_heights": [int(h) for h in dit_turn_heights], "dit_turn_heights": [int(h) for h in dit_turn_heights],
            "dit_steps": [int(st) for st in dit_turn_steps], "dit_turn_steps": [int(st) for st in dit_turn_steps],
            "slo_time_scale": 1.0,
        }
        if ar_turn_has_image is not None:
            req["ar_turn_has_image"] = [bool(x) for x in ar_turn_has_image]
        if ar_turn_num_images is not None:
            req["ar_turn_num_images"] = [int(x) for x in ar_turn_num_images]
        if ar_turn_image_res is not None:
            req["ar_turn_image_res"] = [int(x) for x in ar_turn_image_res]
        if turn_records is not None:
            req["turn_records"] = turn_records
        return control_rpc("ctrl.evaluate_session_slos", {"policy": eff_policy.to_dict(), "req": req}, lib=self._lib)

    async def _execute_ar_phase(
        self,
        eff_policy: EnginePolicyConfig,
        resident_gpu: int,
        ctx_id: str,
        turn: InterleavedTurn,
        prepare_for_dit: bool,
        use_prev_image: bool = False,
        prev_image_path: str | None = None,
        *,
        vlm_history: list[list[str]] | None = None,
        session_slo_intact: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        op_prof = default_operator_profile()
        if eff_policy.model_family == "internvl_u":
            est_ar_ms = op_prof.ar_prefill_ms + op_prof.ar_tpot_ms * max(1, min(turn.max_ar_tokens, 48))
        else:
            est_ar_ms = op_prof.ar_tpot_ms * max(1, min(turn.max_ar_tokens, 32)) + (400.0 if (turn.image_paths or use_prev_image) else 0.0)

        ar_has_img = bool(turn.image_paths or use_prev_image)
        ar_num_img = len(turn.image_paths) + (1 if use_prev_image else 0)
        ar_budget_ms_cached: float | None = None

        def _ar_budget_ms() -> float:
            nonlocal ar_budget_ms_cached
            if ar_budget_ms_cached is None:
                ar_budget_ms_cached = float(
                    eff_policy.ar_ttft_slo_for(has_image=ar_has_img, num_images=ar_num_img, image_res=max(turn.height, turn.width))
                )
            return ar_budget_ms_cached

        base_cmd: dict[str, Any] = {
            "ctx_id": ctx_id, "prompt": turn.prompt, "image_paths": turn.image_paths,
            "use_prev_image": bool(use_prev_image), "prev_image_path": prev_image_path,
            "max_ar_tokens": turn.max_ar_tokens, "prepare_for_dit": prepare_for_dit,
            **({"vlm_history": vlm_history} if vlm_history else {}),
        }

        active_dit_slack = self._active_dit_slack_budget_ms.get(resident_gpu)
        use_dyn_slack = bool(eff_policy.routing_mode == "dual_path" or eff_policy.preemption_mode == "layer_chunk")
        is_quota_bridge = bool(eff_policy.cptg_architecture == "bridge_mllm_dit" and self._is_quota_constrained(eff_policy))
        vmm_handoff_ms = 2400.0 if is_quota_bridge else 0.0
        dit_slack_ok = True
        if active_dit_slack is not None:
            active_pre = self._active_preemptions.get(resident_gpu, 0)
            if use_dyn_slack:
                dit_slack_ok = active_dit_slack >= (est_ar_ms + vmm_handoff_ms + 1500.0 + active_pre * 1200.0)
                if not dit_slack_ok:
                    self._active_dit_slo_critical[resident_gpu] = 2
            elif eff_policy.cptg_architecture == "tight_mot":
                dit_slack_ok = active_dit_slack >= (est_ar_ms + 1500.0 + active_pre * 1200.0)
        can_preempt = (
            self._supports_mid_dit_preemption(eff_policy)
            and (self._gpu_locks[resident_gpu].locked() or self._active_dit_ranks.get(resident_gpu, 0) > 0)
            and self._active_preemptions.get(resident_gpu, 0) < 4
            and dit_slack_ok
        )
        if can_preempt:
            self._active_preemptions[resident_gpu] += 1
            self.router.set_colocated_ar_count(resident_gpu, self._active_preemptions[resident_gpu])
            gen_tok = self._active_dit_gen.get(resident_gpu, 0)
            reserved_slack = 0.0
            if use_dyn_slack and self._active_dit_slack_budget_ms.get(resident_gpu) is not None:
                reserved_slack = est_ar_ms + vmm_handoff_ms
                rem_slack = float(self._active_dit_slack_budget_ms[resident_gpu]) - reserved_slack
                self._active_dit_slack_budget_ms[resident_gpu] = rem_slack
                self._active_dit_slo_critical[resident_gpu] = (
                    2 if rem_slack < (1500.0 + vmm_handoff_ms) else (1 if rem_slack < 6000.0 else 0)
                )
            t_pre0 = time.perf_counter()
            ar_res: dict[str, Any] = {}
            try:
                cmd = dict(base_cmd, op="EXEC_AR_PREEMPT", tpot_slo_ms=eff_policy.ar_tpot_slo_ms)
                if eff_policy.gpu_queue_mode != "fcfs":
                    cmd.update(_slo_intact=bool(session_slo_intact), _slo_budget_ms=_ar_budget_ms())
                ar_res = await self._rpc(resident_gpu, cmd)
            finally:
                dt_pre_ms = max(0.0, (time.perf_counter() - t_pre0) * 1000.0)
                was_mid_dit_fin = bool(ar_res.get("preempted_mid_dit", True)) and ar_res.get("status") == "ok"
                if (
                    use_dyn_slack
                    and reserved_slack > 0.0
                    and self._active_dit_gen.get(resident_gpu, 0) == gen_tok
                    and self._active_dit_slack_budget_ms.get(resident_gpu) is not None
                ):
                    if was_mid_dit_fin:
                        batched_w = max(1, int(ar_res.get("batched_width", 1) or 1))
                        actual_charge = (dt_pre_ms / float(batched_w)) + vmm_handoff_ms
                        rem_slack = float(self._active_dit_slack_budget_ms[resident_gpu]) + reserved_slack - actual_charge
                    else:
                        rem_slack = float(self._active_dit_slack_budget_ms[resident_gpu]) + reserved_slack
                    self._active_dit_slack_budget_ms[resident_gpu] = rem_slack
                    self._active_dit_slo_critical[resident_gpu] = (
                        2 if rem_slack < (1500.0 + vmm_handoff_ms) else (1 if rem_slack < 6000.0 else 0)
                    )
                self._active_preemptions[resident_gpu] = max(0, self._active_preemptions[resident_gpu] - 1)
                self.router.set_colocated_ar_count(resident_gpu, self._active_preemptions[resident_gpu])
            was_mid_dit = bool(ar_res.get("preempted_mid_dit", True)) and ar_res.get("status") == "ok"
            if ar_res.get("status") == "ok":
                ar_res = dict(ar_res, queue_ms=round(float(ar_res.get("queue_ms", 0.0)), 2))
            return ar_res, was_mid_dit

        t_enq = time.perf_counter()
        self.router.reserve_ar_queue(resident_gpu, est_ar_ms)
        try:
            if self._gpu_locks[resident_gpu].locked():
                await self._gpu_locks[resident_gpu].acquire(est_mem_bytes=0, est_exec_ms=est_ar_ms, slo_deadline_ms=t_enq * 1000.0 + _ar_budget_ms(), op_priority=0, session_slo_intact=session_slo_intact)
                try:
                    coord_q_ms = max(0.0, (time.perf_counter() - t_enq) * 1000.0)
                    self._inflight_ar_on_gpu[resident_gpu] = self._inflight_ar_on_gpu.get(resident_gpu, 0) + 1
                    self._ar_drained_events[resident_gpu].clear()
                finally:
                    self._gpu_locks[resident_gpu].release()
            else:
                coord_q_ms = max(0.0, (time.perf_counter() - t_enq) * 1000.0)
                self._inflight_ar_on_gpu[resident_gpu] = self._inflight_ar_on_gpu.get(resident_gpu, 0) + 1
                self._ar_drained_events[resident_gpu].clear()
            try:
                cmd = dict(base_cmd, op="EXEC_AR")
                if eff_policy.gpu_queue_mode != "fcfs":
                    cmd.update(_slo_intact=bool(session_slo_intact), _slo_budget_ms=max(0.0, _ar_budget_ms() - coord_q_ms))
                ar_res = await self._rpc(resident_gpu, cmd)
            finally:
                rem = max(0, self._inflight_ar_on_gpu.get(resident_gpu, 1) - 1)
                self._inflight_ar_on_gpu[resident_gpu] = rem
                if rem == 0:
                    self._ar_drained_events[resident_gpu].set()
            if ar_res.get("status") == "ok":
                ar_res = dict(ar_res, ttft_ms=round(float(ar_res.get("ttft_ms", 0.0)) + coord_q_ms, 2), queue_ms=round(coord_q_ms + float(ar_res.get("queue_ms", 0.0)), 2))
            return ar_res, False
        finally:
            self.router.release_ar_queue(resident_gpu, est_ar_ms)

    async def _acquire_exclusive_gpu(
        self,
        gpu: int,
        *,
        est_mem_bytes: int = 0,
        est_exec_ms: float = 0.0,
        slo_deadline_ms: float = 0.0,
        op_priority: int = 1,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        sunk_compute_ms: float = 0.0,
        state_bytes: int = 0,
        src_gpu: int = -1,
    ) -> None:
        await self._gpu_locks[gpu].acquire(
            est_mem_bytes=est_mem_bytes, est_exec_ms=est_exec_ms, slo_deadline_ms=slo_deadline_ms,
            op_priority=op_priority, session_slo_intact=session_slo_intact, completed_turns=completed_turns,
            sunk_compute_ms=sunk_compute_ms, state_bytes=state_bytes, src_gpu=src_gpu,
        )
        try:
            await self._ar_drained_events[gpu].wait()
        except BaseException:
            self._gpu_locks[gpu].release()
            raise

    async def _acquire_exclusive_gpu_stealable(
        self,
        gpu: int,
        *,
        est_mem_bytes: int = 0,
        est_exec_ms: float = 0.0,
        slo_deadline_ms: float = 0.0,
        op_priority: int = 1,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        sunk_compute_ms: float = 0.0,
        state_bytes: int = 0,
        src_gpu: int = -1,
        stealable: bool = False,
        op_kind: str = "dit",
    ) -> int:
        granted_gpu = await self._gpu_locks[gpu].acquire_with_steal(
            est_mem_bytes=est_mem_bytes, est_exec_ms=est_exec_ms, slo_deadline_ms=slo_deadline_ms,
            op_priority=op_priority, session_slo_intact=session_slo_intact, completed_turns=completed_turns,
            sunk_compute_ms=sunk_compute_ms, state_bytes=state_bytes, src_gpu=src_gpu,
            stealable=stealable, op_kind=op_kind,
        )
        try:
            await self._ar_drained_events[granted_gpu].wait()
        except BaseException:
            self._gpu_locks[granted_gpu].release()
            raise
        return int(granted_gpu)

    @asynccontextmanager
    async def _nccl_transfer_guard(
        self,
        src_gpu: int,
        dst_gpu: int,
        ctx_id: str,
        new_ctx_id: str,
        include_cfg_dup: bool,
        *,
        release_src_ctx: bool = True,
        defer_src_release: bool = False,
        src_lock_held: bool = False,
        dst_lock_held: bool = False,
        est_state_bytes: int = 0,
        dst_est_mem_bytes: int = 0,
        dst_est_exec_ms: float = 0.0,
        dst_slo_deadline_ms: float = 0.0,
        dst_op_priority: int = 1,
        dst_session_slo_intact: bool = True,
        dst_completed_turns: int = 0,
        dst_sunk_compute_ms: float = 0.0,
    ):
        """Async context manager executing decoupled NCCL transfer (chunked streaming for large tight_mot KV, pipelined single-shot for compact bridges)."""
        self._ensure_async_primitives()
        dst_lock_kw = dict(
            est_mem_bytes=dst_est_mem_bytes, est_exec_ms=dst_est_exec_ms, slo_deadline_ms=dst_slo_deadline_ms,
            op_priority=dst_op_priority, session_slo_intact=dst_session_slo_intact,
            completed_turns=dst_completed_turns, sunk_compute_ms=dst_sunk_compute_ms,
            state_bytes=est_state_bytes, src_gpu=src_gpu,
        )
        lo, hi = (src_gpu, dst_gpu) if src_gpu < dst_gpu else (dst_gpu, src_gpu)
        src_queue_ms = 0.0

        use_chunked = bool(
            int(est_state_bytes) > int(self._nccl_stream_threshold_bytes)
            and self.policy.cptg_architecture == "tight_mot"
            and (self.policy.model_family == "bagel" or bool(getattr(self, "_force_chunked_stream_for_test", False)))
        )
        if use_chunked:
            chunk_b = (
                min(int(self._nccl_stream_chunk_bytes), 32 * MIB)
                if self.policy.routing_mode == "dual_path"
                else int(self._nccl_stream_chunk_bytes)
            )
            if src_lock_held:
                src_lock_held = False
                self._gpu_locks[src_gpu].release()
            holding_dst_lock = bool(dst_lock_held)
            stream_consumed = stream_unpinned = fallback_to_pack = False
            stream_id: str | None = None
            recv_id: str | None = None
            try:
                t_dst_q_acc = 0.0
                if not holding_dst_lock:
                    t_dq0 = time.perf_counter()
                    await self._acquire_exclusive_gpu(dst_gpu, **dst_lock_kw)
                    t_dst_q_acc = max(0.0, (time.perf_counter() - t_dq0) * 1000.0)
                    holding_dst_lock = True
                await self._await_bg_release_ctx(dst_gpu, new_ctx_id)

                pin_res: dict[str, Any] = {}
                pack_ms = 0.0
                for _ in range(3):
                    t_p0 = time.perf_counter()
                    pin_res = await self._rpc(src_gpu, {"op": "PIN_STREAM_CTX", "ctx_id": ctx_id, "include_cfg_dup": include_cfg_dup, "chunk_bytes": chunk_b})
                    pack_ms += max(0.0, (time.perf_counter() - t_p0) * 1000.0)
                    if pin_res.get("status") != "needs_recompute":
                        break
                    if holding_dst_lock:
                        holding_dst_lock = False
                        dst_lock_held = False
                        self._gpu_locks[dst_gpu].release()
                    t_sq = time.perf_counter()
                    await self._acquire_exclusive_gpu(src_gpu, est_mem_bytes=0, est_exec_ms=default_operator_profile().prep_overhead_ms, slo_deadline_ms=dst_slo_deadline_ms, op_priority=0, session_slo_intact=dst_session_slo_intact)
                    src_queue_ms += max(0.0, (time.perf_counter() - t_sq) * 1000.0)
                    try:
                        ens_res = await self._rpc(src_gpu, {"op": "ENSURE_CTX_RESIDENT", "ctx_id": ctx_id})
                    finally:
                        self._gpu_locks[src_gpu].release()
                    if ens_res.get("status") != "ok":
                        pin_res = ens_res
                        break
                    t_dq = time.perf_counter()
                    await self._acquire_exclusive_gpu(dst_gpu, **dst_lock_kw)
                    t_dst_q_acc += max(0.0, (time.perf_counter() - t_dq) * 1000.0)
                    holding_dst_lock = True

                if pin_res.get("status") in ("unsupported", "needs_recompute") or pin_res.get("error") == "stream_send_unsupported":
                    fallback_to_pack = True
                elif pin_res.get("status") != "ok":
                    yield dict(pin_res, packed_ok=False, src_ctx_preserved=True, src_ctx_released=False)
                    return
                else:
                    stream_id, meta = str(pin_res["stream_id"]), pin_res["meta"]
                    logical_bytes = int(meta.get("logical_bytes", int(meta["total_bytes"])))
                    t_prep0 = time.perf_counter()
                    prep_cmd = {"op": "PREP_STREAM_RECV", "new_ctx_id": new_ctx_id, "meta": meta, "chunk_bytes": chunk_b}
                    prep_res = await self._rpc(dst_gpu, prep_cmd)
                    if prep_res.get("status") == "oom":
                        await self._rpc(dst_gpu, {"op": "RECLAIM_HEADROOM", "needed_bytes": logical_bytes + 512 * MIB})
                        prep_res = await self._rpc(dst_gpu, prep_cmd)
                    if prep_res.get("status") != "ok":
                        yield {"status": "oom", "packed_ok": False, "src_ctx_preserved": True, "src_ctx_released": False, "error": prep_res.get("error", "prep_stream_recv_oom"), "kv_free_bytes": prep_res.get("kv_free_bytes"), "telemetry_seq": prep_res.get("telemetry_seq")}
                        return
                    recv_id = str(prep_res["recv_id"])
                    t_xf0 = time.perf_counter()
                    async with self._xfer_locks[lo], self._xfer_locks[hi]:
                        s_res, r_res = await asyncio.gather(
                            self._rpc(src_gpu, {"op": "STREAM_SEND_NCCL", "stream_id": stream_id, "dst_rank": dst_gpu, "chunk_bytes": chunk_b}),
                            self._rpc(dst_gpu, {"op": "STREAM_RECV_NCCL", "src_rank": src_gpu, "recv_id": recv_id, "chunk_bytes": chunk_b}),
                        )
                        stream_consumed = True
                    xfer_wall_ms = max(0.0, (time.perf_counter() - t_xf0) * 1000.0)
                    if s_res.get("status") != "ok" or r_res.get("status") != "ok":
                        yield {"status": "oom", "packed_ok": True, "src_ctx_preserved": True, "src_ctx_released": False, "error": "nccl_stream_xfer_oom"}
                        return
                    ship_ms = max(float(s_res.get("ship_ms", 0.0)), float(r_res.get("ship_ms", 0.0)))
                    t_com0 = time.perf_counter()
                    c_res = await self._rpc(dst_gpu, {"op": "COMMIT_STREAM_RECV", "recv_id": recv_id})
                    commit_ms = max(0.0, (time.perf_counter() - t_com0) * 1000.0) + max(0.0, (t_xf0 - t_prep0) * 1000.0)
                    recv_id = None
                    if c_res.get("status") != "ok":
                        yield {"status": "oom", "packed_ok": True, "src_ctx_preserved": True, "src_ctx_released": False, "error": c_res.get("error", "commit_stream_recv_oom"), "kv_free_bytes": c_res.get("kv_free_bytes"), "telemetry_seq": c_res.get("telemetry_seq")}
                        return
                    self._schedule_bg_unpin_stream_ctx(src_gpu, ctx_id, stream_id=None, release_ctx=bool(release_src_ctx))
                    stream_unpinned = True
                    yield {
                        "status": "ok", "packed_ok": True, "src_ctx_preserved": False, "src_ctx_released": bool(release_src_ctx),
                        "ship_ms": ship_ms, "kv_transfer_ms": round(pack_ms + max(ship_ms, xfer_wall_ms) + commit_ms, 2),
                        "queue_ms": round(src_queue_ms + t_dst_q_acc, 2), "bytes": logical_bytes,
                        "kv_free_bytes": c_res.get("kv_free_bytes"), "telemetry_seq": c_res.get("telemetry_seq"),
                    }
                    return
            finally:
                if recv_id is not None:
                    try:
                        await self._rpc(dst_gpu, {"op": "DROP_STREAM_RECV", "recv_id": recv_id})
                    except Exception:
                        pass
                if stream_id is not None and not stream_unpinned:
                    try:
                        await self._rpc(src_gpu, {"op": "UNPIN_STREAM_CTX", "ctx_id": ctx_id, "stream_id": (None if stream_consumed else stream_id), "release_ctx": False})
                    except Exception:
                        pass
                if holding_dst_lock:
                    holding_dst_lock = False
                    self._gpu_locks[dst_gpu].release()
                dst_lock_held = False
            if not fallback_to_pack:
                return

        holding_dst_lock = bool(dst_lock_held)
        pack_release_flag = bool(release_src_ctx and not defer_src_release)
        try:
            if not src_lock_held:
                # Release any pre-held `dst_gpu` lock BEFORE blocking on `src_gpu` so concurrent
                # work-stolen transfers can never form an AB-BA lock-order deadlock or stall `dst_gpu`.
                if holding_dst_lock and (
                    self._gpu_locks[src_gpu].locked() or self._inflight_ar_on_gpu.get(src_gpu, 0) > 0
                ):
                    holding_dst_lock = False
                    self._gpu_locks[dst_gpu].release()
                t_sq0 = time.perf_counter()
                await self._acquire_exclusive_gpu(src_gpu, est_mem_bytes=0, est_exec_ms=default_operator_profile().prep_overhead_ms, slo_deadline_ms=dst_slo_deadline_ms, op_priority=0, session_slo_intact=dst_session_slo_intact)
                src_queue_ms = max(0.0, (time.perf_counter() - t_sq0) * 1000.0)
            try:
                t_p0 = time.perf_counter()
                pack_res = await self._rpc(src_gpu, {"op": "PACK_CTX", "ctx_id": ctx_id, "include_cfg_dup": include_cfg_dup, "release_after_pack": pack_release_flag})
                pack_ms = max(0.0, (time.perf_counter() - t_p0) * 1000.0)
            finally:
                self._gpu_locks[src_gpu].release()
        except BaseException:
            if holding_dst_lock:
                holding_dst_lock = False
                self._gpu_locks[dst_gpu].release()
            raise

        if pack_res.get("status") != "ok":
            try:
                yield dict(pack_res, packed_ok=False, src_ctx_preserved=True, src_ctx_released=False)
            finally:
                if holding_dst_lock:
                    holding_dst_lock = False
                    self._gpu_locks[dst_gpu].release()
            return

        packed_id, meta = str(pack_res["packed_id"]), pack_res["meta"]
        wire_bytes = int(meta["total_bytes"])
        logical_bytes = int(meta.get("logical_bytes", wire_bytes))
        is_compact = wire_bytes <= (32 * MIB)
        staging_sem = self._compact_staging_sems[dst_gpu] if is_compact else self._dst_staging_sems[dst_gpu]
        t_dst_q_acc = 0.0
        holding_sem = packed_consumed = False
        recv_id = None
        try:
            if (not holding_dst_lock) and self._gpu_locks[dst_gpu].mode != "fcfs" and not is_compact:
                t_dq = time.perf_counter()
                await self._acquire_exclusive_gpu(dst_gpu, **dst_lock_kw)
                t_dst_q_acc += max(0.0, (time.perf_counter() - t_dq) * 1000.0)
                holding_dst_lock = True
            # Avoid `_gpu_locks[dst]` <-> `staging_sem[dst]` AB-BA deadlock when another transfer
            # holds `staging_sem[dst]` and awaits `_gpu_locks[dst]` for `UNPACK_CTX`.
            if holding_dst_lock and staging_sem.locked():
                holding_dst_lock = False
                self._gpu_locks[dst_gpu].release()
            t_sem0 = time.perf_counter()
            await staging_sem.acquire()
            t_dst_q_acc += max(0.0, (time.perf_counter() - t_sem0) * 1000.0)
            holding_sem = True
            alloc_res = await self._rpc(dst_gpu, {"op": "ALLOC_RECV_BUF", "nbytes": wire_bytes, "probe_only": True})
            if alloc_res.get("status") != "ok":
                if not holding_dst_lock:
                    t_dq = time.perf_counter()
                    await self._acquire_exclusive_gpu(dst_gpu, **dst_lock_kw)
                    t_dst_q_acc += max(0.0, (time.perf_counter() - t_dq) * 1000.0)
                    holding_dst_lock = True
                await self._rpc(dst_gpu, {"op": "RECLAIM_HEADROOM", "needed_bytes": wire_bytes + 512 * MIB})
                alloc_res = await self._rpc(dst_gpu, {"op": "ALLOC_RECV_BUF", "nbytes": wire_bytes, "probe_only": False})
                if alloc_res.get("status") != "ok":
                    yield {"status": "oom", "packed_ok": True, "src_ctx_preserved": (not pack_release_flag), "src_ctx_released": pack_release_flag, "error": alloc_res.get("error", "alloc_recv_oom")}
                    return
            recv_id = str(alloc_res["recv_id"])
            t_xf0 = time.perf_counter()
            async with self._xfer_locks[lo], self._xfer_locks[hi]:
                s_res, r_res = await asyncio.gather(
                    self._rpc(src_gpu, {"op": "SEND_NCCL", "packed_id": packed_id, "dst_rank": dst_gpu}),
                    self._rpc(dst_gpu, {"op": "RECV_NCCL", "src_rank": src_gpu, "recv_id": recv_id, "meta": meta}),
                )
                packed_consumed = True
            xfer_wall_ms = max(0.0, (time.perf_counter() - t_xf0) * 1000.0)
            if s_res.get("status") != "ok" or r_res.get("status") != "ok":
                yield {"status": "oom", "packed_ok": True, "src_ctx_preserved": (not pack_release_flag), "src_ctx_released": pack_release_flag, "error": "nccl_xfer_oom"}
                return
            ship_ms = max(float(s_res.get("ship_ms", 0.0)), float(r_res.get("ship_ms", 0.0)))
            if not holding_dst_lock:
                t_dq = time.perf_counter()
                await self._acquire_exclusive_gpu(dst_gpu, **dst_lock_kw)
                t_dst_q_acc += max(0.0, (time.perf_counter() - t_dq) * 1000.0)
                holding_dst_lock = True
            await self._await_bg_release_ctx(dst_gpu, new_ctx_id)
            t_unp0 = time.perf_counter()
            u_res = await self._rpc(dst_gpu, {"op": "UNPACK_CTX", "recv_id": recv_id, "new_ctx_id": new_ctx_id, "meta": meta})
            unpack_ms = max(0.0, (time.perf_counter() - t_unp0) * 1000.0)
            recv_id = None
            staging_sem.release()
            holding_sem = False
            if u_res.get("status") != "ok":
                yield {"status": "oom", "packed_ok": True, "src_ctx_preserved": (not pack_release_flag), "src_ctx_released": pack_release_flag, "error": u_res.get("error", "unpack_oom"), "kv_free_bytes": u_res.get("kv_free_bytes"), "telemetry_seq": u_res.get("telemetry_seq")}
                return
            if release_src_ctx and defer_src_release:
                self._schedule_bg_release_ctx(src_gpu, ctx_id)
            yield {
                "status": "ok", "packed_ok": True, "src_ctx_preserved": False, "src_ctx_released": bool(release_src_ctx),
                "ship_ms": ship_ms, "kv_transfer_ms": round(pack_ms + max(ship_ms, xfer_wall_ms) + unpack_ms, 2),
                "queue_ms": round(src_queue_ms + t_dst_q_acc, 2), "bytes": logical_bytes,
                "kv_free_bytes": u_res.get("kv_free_bytes"), "telemetry_seq": u_res.get("telemetry_seq"),
            }
        finally:
            if not packed_consumed:
                try:
                    await self._rpc(src_gpu, {"op": "DROP_PACKED_CTX", "packed_id": packed_id})
                except Exception:
                    pass
            if recv_id is not None:
                try:
                    await self._rpc(dst_gpu, {"op": "DROP_RECV_BUF", "recv_id": recv_id})
                except Exception:
                    pass
            if holding_dst_lock:
                self._gpu_locks[dst_gpu].release()
            if holding_sem:
                staging_sem.release()

    async def _ship_shm(
        self,
        src_gpu: int,
        dst_gpu: int,
        ctx_id: str,
        new_ctx_id: str,
        *,
        include_cfg_dup: bool = True,
        release_src_ctx: bool = True,
        src_lock_held: bool = False,
        dst_est_mem_bytes: int = 0,
        dst_est_exec_ms: float = 0.0,
        dst_slo_deadline_ms: float = 0.0,
        dst_op_priority: int = 1,
    ) -> dict[str, Any]:
        src_q_ms = 0.0
        if not self.topo.same_node(src_gpu, dst_gpu):
            if src_lock_held:
                self._gpu_locks[src_gpu].release()
            raise ValueError(f"SHM state shipping requires same-node GPUs, got cross-node transfer {src_gpu}->{dst_gpu} (node {self.topo.node_of(src_gpu)} -> node {self.topo.node_of(dst_gpu)})")
        self._ensure_async_primitives()
        shm_name = f"ms_shm_{os.getpid()}_{src_gpu}_{dst_gpu}_{self._next_cmd_id()}"
        if not src_lock_held:
            t_sq0 = time.perf_counter()
            await self._acquire_exclusive_gpu(src_gpu, est_mem_bytes=0, est_exec_ms=default_operator_profile().prep_overhead_ms, slo_deadline_ms=dst_slo_deadline_ms, op_priority=0)
            src_q_ms = max(0.0, (time.perf_counter() - t_sq0) * 1000.0)
        try:
            t_s0 = time.perf_counter()
            s_res = await self._rpc(src_gpu, {"op": "SEND_SHM", "ctx_id": ctx_id, "shm_name": shm_name, "include_cfg_dup": include_cfg_dup, "release_after_send": release_src_ctx})
            send_ms = max(0.0, (time.perf_counter() - t_s0) * 1000.0)
            if s_res.get("status") != "ok":
                return dict(s_res, sent_ok=False)
        finally:
            self._gpu_locks[src_gpu].release()

        t_dq0 = time.perf_counter()
        await self._acquire_exclusive_gpu(dst_gpu, est_mem_bytes=dst_est_mem_bytes, est_exec_ms=dst_est_exec_ms, slo_deadline_ms=dst_slo_deadline_ms, op_priority=dst_op_priority)
        dst_q_ms = max(0.0, (time.perf_counter() - t_dq0) * 1000.0)
        try:
            t_r0 = time.perf_counter()
            r_res = await self._rpc(dst_gpu, {"op": "RECV_SHM", "shm_name": shm_name, "new_ctx_id": new_ctx_id, "meta": s_res["meta"]})
            r_res.update(bytes=int(s_res.get("bytes", 0)), sent_ok=True, kv_transfer_ms=round(send_ms + max(0.0, (time.perf_counter() - t_r0) * 1000.0), 2), queue_ms=round(src_q_ms + dst_q_ms, 2))
            return r_res
        finally:
            self._gpu_locks[dst_gpu].release()

    async def _exec_dit_on_locked_gpu(
        self,
        dst_gpu: int,
        dit_ctx_id: str,
        turn: InterleavedTurn,
        turn_idx: int,
        *,
        save_tmp: str | None,
        ephemeral_gen_ctx: bool,
        needs_return_ship: bool,
        slo_critical: bool = False,
        dit_slo_intact: bool = False,
        dit_slo_slack_ms: float = 0.0,
        est_dit_ms: float = 0.0,
    ) -> dict[str, Any]:
        self._active_dit_ranks[dst_gpu] += 1
        self._active_dit_gen[dst_gpu] = self._active_dit_gen.get(dst_gpu, 0) + 1
        prev_crit = self._active_dit_slo_critical.get(dst_gpu, 0)
        if dit_slo_intact:
            if float(dit_slo_slack_ms) < 1500.0:
                self._active_dit_slo_critical[dst_gpu] = 2
            elif slo_critical:
                self._active_dit_slo_critical[dst_gpu] = max(1, prev_crit)
            else:
                self._active_dit_slo_critical[dst_gpu] = prev_crit
        elif slo_critical:
            self._active_dit_slo_critical[dst_gpu] = max(1, prev_crit)
        prev_slack = self._active_dit_slack_budget_ms.get(dst_gpu)
        self._active_dit_slack_budget_ms[dst_gpu] = float(dit_slo_slack_ms) if dit_slo_intact else None
        if hasattr(self.router, "set_active_dit"):
            self.router.set_active_dit(dst_gpu, int(turn.height), float(est_dit_ms))
        try:
            dit_cmd: dict[str, Any] = {
                "op": "EXEC_DIT", "ctx_id": dit_ctx_id, "prompt": turn.prompt, "height": turn.height, "width": turn.width,
                "dit_steps": turn.dit_steps, "seed": 52 + turn_idx, "save_tmp_image_path": save_tmp,
                "release_after_dit": ephemeral_gen_ctx and (not needs_return_ship),
            }
            if dit_slo_intact:
                dit_cmd.update(dit_slo_intact=True, dit_slo_slack_ms=round(max(0.0, float(dit_slo_slack_ms)), 2))
            dit_res = await self._rpc(dst_gpu, dit_cmd)
            if ephemeral_gen_ctx and dit_res.get("status") != "ok":
                try:
                    await self._rpc(dst_gpu, {"op": "RELEASE_CTX", "ctx_id": dit_ctx_id})
                except Exception:
                    pass
            return dit_res
        finally:
            self._active_dit_ranks[dst_gpu] -= 1
            self._active_dit_gen[dst_gpu] = self._active_dit_gen.get(dst_gpu, 0) + 1
            self._active_dit_slo_critical[dst_gpu] = prev_crit
            self._active_dit_slack_budget_ms[dst_gpu] = prev_slack
            if hasattr(self.router, "set_active_dit"):
                self.router.set_active_dit(dst_gpu, 0, 0.0)

    async def _retry_or_fail_oom(
        self,
        *,
        eff_policy: EnginePolicyConfig,
        sess_id: str,
        turn_idx: int,
        turn: InterleavedTurn,
        attempt: int,
        oom_retries: int,
        failed_gpu: int,
        cleanup_targets: set[tuple[int | None, str]],
        kv_bytes: int,
        turn_records: list[dict[str, Any]],
        ar_ttft_ms: float | None = None,
        ar_tpots_ms: list[float] | None = None,
        shipped: bool = False,
        morphed: bool = False,
        has_image: bool = False,
        num_images: int = 0,
        image_res: int = 0,
        queue_ms: float = 0.0,
        h2d_weight_ms: float = 0.0,
        kv_transfer_ms: float = 0.0,
        vae_ms: float = 0.0,
        preempt_yield_ms: float = 0.0,
    ) -> tuple[bool, int, int, int, str]:
        for g_clean, c_clean in cleanup_targets:
            if g_clean is not None:
                try:
                    await self._rpc(g_clean, {"op": "RELEASE_CTX", "ctx_id": c_clean})
                except Exception:
                    pass
        if attempt < eff_policy.max_oom_retries and turn_idx == 0:
            next_retries = oom_retries + 1
            return True, attempt + 1, next_retries, self._pick_oom_retry_gpu(eff_policy, failed_gpu), f"ctx_{sess_id}_r{next_retries}"
        is_ar_only = str(turn.modality_plan) == "ar_only"
        turn_records.append(
            _build_turn_record(
                turn_idx=turn_idx, modality_plan=turn.modality_plan, status="oom",
                ar_ttft_ms=ar_ttft_ms, ar_tpots_ms=ar_tpots_ms, dit_ms=None,
                height=(0 if is_ar_only else turn.height), dit_steps=(0 if is_ar_only else turn.dit_steps),
                kv_bytes=kv_bytes, shipped=shipped, morphed=morphed, has_image=has_image, num_images=num_images, image_res=image_res,
                queue_ms=queue_ms, h2d_weight_ms=h2d_weight_ms, kv_transfer_ms=kv_transfer_ms, vae_ms=vae_ms, preempt_yield_ms=preempt_yield_ms,
            )
        )
        return False, attempt, oom_retries, failed_gpu, ""

    async def _run_session_coro(
        self,
        sess: InterleavedSession,
        suite_t0: float,
        eff_policy: EnginePolicyConfig,
        ctrl_handle: int,
        save_outputs_dir: Path | None = None,
        on_turn_complete: Callable[[], float] | None = None,
    ) -> SessionOutcome:
        delay = (suite_t0 + sess.arrival_offset_s) - time.perf_counter()
        if delay > 0.0:
            await asyncio.sleep(delay)

        t_sess0 = time.perf_counter()
        resident_gpu: int | None = None
        ctx_id, src_ctx_alive, kv_bytes = f"ctx_{sess.session_id}", False, 0
        prev_tmp_img: str | None = None
        owned_tmp_imgs: list[str] = []
        last_generated_res = 0

        ar_ttfts: list[float] = []
        ar_tpots: list[float] = []
        ar_turn_tpots: list[list[float]] = []
        ar_turn_has_image: list[bool] = []
        ar_turn_num_images: list[int] = []
        ar_turn_image_res: list[int] = []
        dit_turns: list[float] = []
        dit_heights: list[int] = []
        dit_steps_list: list[int] = []
        ar_texts: list[str] = []
        ar_batch_widths: list[int] = []
        image_paths_out: list[str] = []
        turn_records: list[dict[str, Any]] = []
        cross_node_ship_bytes_list: list[int] = []
        ship_bytes_list: list[int] = []
        ship_ms_list: list[float] = []
        path_a_ships = path_b_morphs = path_b_weight_morphs = path_b_local_hot = cross_node_ships = preempted_ar_turns = total_yields = oom_retries = 0
        think_time_ms = sess_queue_ms = sess_h2d_weight_ms = sess_kv_transfer_ms = sess_vae_ms = sess_preempt_yield_ms = sess_sunk_compute_ms = 0.0
        is_tight_mot = eff_policy.cptg_architecture == "tight_mot"
        is_quota_constrained = self._is_quota_constrained(eff_policy)
        session_slo_intact = True
        bridge_history: list[list[str]] = []
        cur_meta = [0, "", 0, False, 0, 0]  # ti, plan, height, has_img, num_img, img_res
        planned_turns = len(sess.turns)
        planned_ar_turns = sum(1 for t in sess.turns if t.modality_plan in ("ar_only", "cot_then_dit"))
        planned_dit_turns = sum(1 for t in sess.turns if t.modality_plan != "ar_only")

        def _make_outcome(status: str, *, slo: Mapping[str, Any] | None = None, error: str = "") -> SessionOutcome:
            now_pc = time.perf_counter()
            e2e_ms = round((now_pc - t_sess0) * 1000.0, 2)
            ws = self.router.worker_states_snapshot()
            alpha_sample = round(sum(float(w.expert_alpha) for w in ws.values()) / float(len(ws)), 4) if ws else 1.0
            s = slo or {}
            return SessionOutcome(
                session_id=sess.session_id, quadrant=sess.quadrant, status=status, e2e_ms=e2e_ms,
                ar_ttfts_ms=ar_ttfts, ar_tpots_ms=ar_tpots, dit_turns_ms=[round(x, 2) for x in dit_turns],
                dit_turn_heights=dit_heights, dit_turn_steps=dit_steps_list,
                ar_slo_met=bool(s.get("ar_slo_met", False)), dit_slo_met=bool(s.get("dit_slo_met", False)),
                joint_slo_met=(bool(s.get("joint_slo_met", False)) if status == "ok" else False),
                path_a_ships=path_a_ships, path_b_morphs=path_b_morphs, path_b_weight_morphs=path_b_weight_morphs, path_b_local_hot=path_b_local_hot,
                cross_node_ships=cross_node_ships, cross_node_ship_bytes_list=cross_node_ship_bytes_list,
                ship_bytes_list=ship_bytes_list, ship_ms_list=[round(x, 3) for x in ship_ms_list],
                preempted_ar_turns=preempted_ar_turns, total_yields=total_yields, oom_retries=oom_retries,
                ar_texts=ar_texts, ar_batch_widths=ar_batch_widths, image_paths_out=image_paths_out, error=error,
                arrival_offset_s=float(sess.arrival_offset_s), phase_label=str(sess.phase_label),
                think_time_ms=round(think_time_ms, 2), active_jct_ms=round(max(0.0, e2e_ms - think_time_ms), 2),
                ar_turn_tpots_ms=ar_turn_tpots, ar_slo_p95_tpot_met=bool(s.get("ar_slo_p95_tpot_met", False)),
                ar_slo_mean_tpot_met=bool(s.get("ar_slo_mean_tpot_met", False)), ar_slo_strict_max_tpot_met=bool(s.get("ar_slo_strict_max_tpot_met", False)),
                turn_records=turn_records, planned_turns=planned_turns, planned_ar_turns=planned_ar_turns, planned_dit_turns=planned_dit_turns,
                completed_offset_s=round(max(0.0, now_pc - suite_t0), 3), resident_alpha_sample=alpha_sample,
                ar_turn_has_image=ar_turn_has_image, ar_turn_num_images=ar_turn_num_images, ar_turn_image_res=ar_turn_image_res,
                queue_ms=round(sess_queue_ms, 2), h2d_weight_ms=round(sess_h2d_weight_ms, 2),
                kv_transfer_ms=round(sess_kv_transfer_ms, 2), vae_ms=round(sess_vae_ms, 2), preempt_yield_ms=round(sess_preempt_yield_ms, 2),
            )

        try:
            for ti, turn in enumerate(sess.turns):
                plan = str(turn.modality_plan)
                if ti > 0:
                    think_s = _deterministic_think_s(sess.session_id, ti, eff_policy)
                    if think_s > 0.0:
                        t_th0 = time.perf_counter()
                        await asyncio.sleep(think_s)
                        think_time_ms += (time.perf_counter() - t_th0) * 1000.0

                has_prior_dit = any(t.modality_plan != "ar_only" for t in sess.turns[:ti])
                turn_use_prev_image = (ti > 0) and (bool(turn.use_prev_image) or (plan == "dit_edit" and has_prior_dit))
                eff_prep_img_paths = [] if (plan == "dit_edit" and ti > 0 and turn_use_prev_image) else list(turn.image_paths)
                eff_turn_img_paths = list(turn.image_paths) if plan in ("ar_only", "cot_then_dit") else eff_prep_img_paths
                turn_num_images = len(eff_turn_img_paths) + (1 if turn_use_prev_image else 0)
                turn_has_image = turn_num_images > 0
                turn_image_res = 0
                if turn_has_image:
                    fb = max(int(turn.height), int(turn.width), 512)
                    cands = ([last_generated_res if last_generated_res > 0 else fb] if turn_use_prev_image else []) + [self._probe_image_max_edge(rp, fallback=fb) for rp in eff_turn_img_paths]
                    turn_image_res = max(cands) if cands else fb
                cur_meta = [ti, plan, 0 if plan == "ar_only" else int(turn.height), turn_has_image, turn_num_images, turn_image_res]

                attempt = 0
                while True:
                    if (not is_tight_mot) and eff_policy.routing_mode == "dual_path" and resident_gpu is not None:
                        if is_quota_constrained and self.router.get_worker_state(resident_gpu).expert_alpha > 0.01:
                            if src_ctx_alive:
                                self._schedule_bg_release_ctx(resident_gpu, ctx_id)
                                src_ctx_alive = False
                            resident_gpu = self._pick_initial_gpu(eff_policy, plan, session_slo_intact=session_slo_intact)
                        elif ((not turn_use_prev_image) or (prev_tmp_img is not None)) and (self._gpu_locks[resident_gpu].locked() or self._inflight_ar_on_gpu.get(resident_gpu, 0) > 0 or self.router.get_worker_state(resident_gpu).queue_wait_ms > 1.0):
                            cand_gpu = self._pick_initial_gpu(eff_policy, plan, session_slo_intact=session_slo_intact)
                            if cand_gpu != resident_gpu and ((not turn_use_prev_image) or self.topo.same_node(resident_gpu, cand_gpu)):
                                if src_ctx_alive:
                                    self._schedule_bg_release_ctx(resident_gpu, ctx_id)
                                    src_ctx_alive = False
                                resident_gpu = cand_gpu
                    if resident_gpu is None:
                        resident_gpu = self._pick_initial_gpu(eff_policy, plan, session_slo_intact=session_slo_intact)
                    await self._await_bg_release_ctx(resident_gpu, ctx_id)
                    eff_prev_img = (None if (is_tight_mot and src_ctx_alive) else prev_tmp_img) if turn_use_prev_image else None
                    eff_vlm_hist = list(bridge_history) if ((not is_tight_mot) and bridge_history) else None

                    if plan == "ar_only":
                        ar_res, did_preempt = await self._execute_ar_phase(eff_policy, resident_gpu, ctx_id, turn, prepare_for_dit=False, use_prev_image=turn_use_prev_image, prev_image_path=eff_prev_img, vlm_history=eff_vlm_hist, session_slo_intact=session_slo_intact)
                        if ar_res["status"] == "oom":
                            src_ctx_alive = False
                            ok_retry, attempt, oom_retries, resident_gpu, next_cid = await self._retry_or_fail_oom(
                                eff_policy=eff_policy, sess_id=sess.session_id, turn_idx=ti, turn=turn, attempt=attempt, oom_retries=oom_retries,
                                failed_gpu=resident_gpu, cleanup_targets={(resident_gpu, ctx_id)}, kv_bytes=kv_bytes, turn_records=turn_records,
                                has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            )
                            if ok_retry:
                                ctx_id = next_cid
                                continue
                            return _make_outcome("oom", error=ar_res.get("error", "oom"))

                        src_ctx_alive = True
                        preempted_ar_turns += int(did_preempt)
                        kv_bytes = int(ar_res.get("kv_bytes", kv_bytes))
                        turn_ttft, turn_tpots = float(ar_res.get("ttft_ms", 0.0)), [float(x) for x in ar_res.get("tpots_ms", [])]
                        tq, th2d, tkvx, tvae = float(ar_res.get("queue_ms", 0.0)), float(ar_res.get("h2d_weight_ms", 0.0)), float(ar_res.get("kv_transfer_ms", 0.0)), float(ar_res.get("vae_ms", 0.0))
                        sess_queue_ms += tq
                        sess_h2d_weight_ms += th2d
                        sess_kv_transfer_ms += tkvx
                        sess_vae_ms += tvae
                        ar_ttfts.append(turn_ttft)
                        ar_tpots.extend(turn_tpots)
                        ar_turn_tpots.append(turn_tpots)
                        ar_turn_has_image.append(turn_has_image)
                        ar_turn_num_images.append(turn_num_images)
                        ar_turn_image_res.append(turn_image_res)
                        ar_text_out = str(ar_res.get("text", ""))
                        ar_texts.append(ar_text_out)
                        ar_batch_widths.append(max(1, int(ar_res.get("batched_width", 1))))
                        if not is_tight_mot:
                            bridge_history.append([str(turn.prompt), ar_text_out])
                        if session_slo_intact and (turn_ttft > eff_policy.ar_ttft_slo_for(has_image=turn_has_image, num_images=turn_num_images, image_res=(turn_image_res or 512)) or (_percentile(turn_tpots, 95.0) if turn_tpots else 0.0) > float(eff_policy.ar_tpot_slo_ms)):
                            session_slo_intact = False
                        turn_records.append(_build_turn_record(
                            turn_idx=ti, modality_plan=plan, status="ok", ar_ttft_ms=turn_ttft, ar_tpots_ms=turn_tpots,
                            kv_bytes=kv_bytes, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            queue_ms=tq, h2d_weight_ms=th2d, kv_transfer_ms=tkvx, vae_ms=tvae, extra={"use_prev_image": bool(turn_use_prev_image)},
                        ))
                        if on_turn_complete is not None:
                            on_turn_complete()
                        ar_comp_ms = max(0.0, turn_ttft - tq) + sum(turn_tpots)
                        sess_sunk_compute_ms += ar_comp_ms
                        self._record_soft_role_demand("ar", ar_comp_ms)
                        break

                    t_dit0 = time.perf_counter()
                    cot_text_pending: str | None = None
                    turn_ar_ttft: float | None = None
                    turn_ar_tpots: list[float] = []
                    turn_shipped = turn_morphed = turn_local_hot = turn_is_dual_local = False
                    turn_loaded_layers = turn_h2d_bytes = 0
                    turn_q_ms = turn_h2d_ms = turn_kv_xfer_ms = turn_vae_ms = turn_yield_ms = 0.0
                    holding_src_lock, held_src_gpu = False, resident_gpu

                    if plan == "cot_then_dit":
                        cot_res, did_preempt = await self._execute_ar_phase(eff_policy, resident_gpu, ctx_id, turn, prepare_for_dit=True, use_prev_image=turn_use_prev_image, prev_image_path=eff_prev_img, vlm_history=eff_vlm_hist, session_slo_intact=session_slo_intact)
                        if cot_res["status"] == "oom":
                            src_ctx_alive = False
                            ok_retry, attempt, oom_retries, resident_gpu, next_cid = await self._retry_or_fail_oom(
                                eff_policy=eff_policy, sess_id=sess.session_id, turn_idx=ti, turn=turn, attempt=attempt, oom_retries=oom_retries,
                                failed_gpu=resident_gpu, cleanup_targets={(resident_gpu, ctx_id)}, kv_bytes=kv_bytes, turn_records=turn_records,
                                has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            )
                            if ok_retry:
                                ctx_id = next_cid
                                continue
                            return _make_outcome("oom", error=cot_res.get("error", "oom"))
                        src_ctx_alive = True
                        preempted_ar_turns += int(did_preempt)
                        kv_bytes = int(cot_res.get("kv_bytes", kv_bytes))
                        turn_ar_ttft, turn_ar_tpots = float(cot_res.get("ttft_ms", 0.0)), [float(x) for x in cot_res.get("tpots_ms", [])]
                        turn_q_ms += float(cot_res.get("queue_ms", 0.0))
                        turn_h2d_ms += float(cot_res.get("h2d_weight_ms", 0.0))
                        turn_kv_xfer_ms += float(cot_res.get("kv_transfer_ms", 0.0))
                        turn_vae_ms += float(cot_res.get("vae_ms", 0.0))
                        ar_ttfts.append(turn_ar_ttft)
                        ar_tpots.extend(turn_ar_tpots)
                        ar_turn_tpots.append(turn_ar_tpots)
                        ar_turn_has_image.append(turn_has_image)
                        ar_turn_num_images.append(turn_num_images)
                        ar_turn_image_res.append(turn_image_res)
                        ar_batch_widths.append(max(1, int(cot_res.get("batched_width", 1))))
                        cot_text_pending = str(cot_res.get("text", ""))
                        if session_slo_intact and (turn_ar_ttft > eff_policy.ar_ttft_slo_for(has_image=turn_has_image, num_images=turn_num_images, image_res=(turn_image_res or 512)) or (_percentile(turn_ar_tpots, 95.0) if turn_ar_tpots else 0.0) > float(eff_policy.ar_tpot_slo_ms)):
                            session_slo_intact = False
                        t_dit0 = time.perf_counter()
                    else:
                        est_prep_ms = default_operator_profile().prep_overhead_ms
                        self.router.reserve_ar_queue(resident_gpu, est_prep_ms)
                        try:
                            t_pq0 = time.perf_counter()
                            await self._acquire_exclusive_gpu(
                                resident_gpu,
                                est_mem_bytes=(512 if turn.height >= 1024 else 256) * MIB if is_tight_mot else 0,
                                est_exec_ms=est_prep_ms, slo_deadline_ms=t_dit0 * 1000.0 + eff_policy.dit_turn_slo_for(turn.height, turn.dit_steps),
                                op_priority=0 if ((not is_tight_mot) and is_quota_constrained and self.router.get_worker_state(resident_gpu).expert_alpha <= 0.01) else 1,
                                session_slo_intact=session_slo_intact,
                            )
                            holding_src_lock, held_src_gpu = True, resident_gpu
                            turn_q_ms += max(0.0, (time.perf_counter() - t_pq0) * 1000.0)
                            try:
                                prep_cmd: dict[str, Any] = {
                                    "op": "PREP_DIT", "ctx_id": ctx_id, "prompt": turn.prompt, "height": turn.height, "width": turn.width,
                                    "image_paths": eff_prep_img_paths, "use_prev_image": turn_use_prev_image, "prev_image_path": eff_prev_img,
                                    "prepare_for_dit": True, **({"vlm_history": eff_vlm_hist} if eff_vlm_hist else {}),
                                }
                                prep_res = await self._rpc(resident_gpu, prep_cmd)
                            except BaseException:
                                holding_src_lock = False
                                self._gpu_locks[held_src_gpu].release()
                                raise
                        finally:
                            self.router.release_ar_queue(resident_gpu, est_prep_ms)
                        if prep_res["status"] == "oom":
                            if holding_src_lock:
                                holding_src_lock = False
                                self._gpu_locks[held_src_gpu].release()
                            src_ctx_alive = False
                            ok_retry, attempt, oom_retries, resident_gpu, next_cid = await self._retry_or_fail_oom(
                                eff_policy=eff_policy, sess_id=sess.session_id, turn_idx=ti, turn=turn, attempt=attempt, oom_retries=oom_retries,
                                failed_gpu=resident_gpu, cleanup_targets={(resident_gpu, ctx_id)}, kv_bytes=kv_bytes, turn_records=turn_records,
                                has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res, queue_ms=turn_q_ms,
                            )
                            if ok_retry:
                                ctx_id = next_cid
                                continue
                            return _make_outcome("oom", error=prep_res.get("error", "oom"))
                        src_ctx_alive = True
                        kv_bytes = int(prep_res.get("kv_bytes", kv_bytes))
                        turn_h2d_ms += float(prep_res.get("h2d_weight_ms", 0.0))
                        turn_vae_ms += float(prep_res.get("vae_ms", 0.0))

                    dit_dl_ms = t_dit0 * 1000.0 + eff_policy.dit_turn_slo_for(turn.height, turn.dit_steps)
                    if is_tight_mot:
                        est_dit_mem_b = int(kv_bytes) + ((4096 if turn.height >= 1024 else 1024) * MIB)
                    elif eff_policy.routing_mode == "dual_path":
                        ivlu_act_mib = (1024 if turn.height >= 1024 else 256) if is_quota_constrained else (2048 if turn.height >= 1024 else 512)
                        est_dit_mem_b = int(kv_bytes) + ivlu_act_mib * MIB
                    else:
                        est_dit_mem_b = int(kv_bytes)
                    try:
                        now_abs_ms = time.perf_counter() * 1000.0
                        will_yield = eff_policy.gpu_queue_mode in ("memory_slack", "session_utility") and self._gpu_locks[resident_gpu].has_waiters() and (
                            turn.height >= 1024 or (dit_dl_ms - now_abs_ms) < 0.0 or (not session_slo_intact) or est_dit_mem_b > self._free_mem_bytes_for_gpu(resident_gpu)
                        )
                        is_copaged_vlm_hot = bool((not is_tight_mot) and is_quota_constrained and self.router.get_worker_state(resident_gpu).expert_alpha <= 0.01)
                        eff_src_lock = bool(holding_src_lock and held_src_gpu == resident_gpu and (not will_yield) and (not is_copaged_vlm_hot))
                        feas_map = self._feasible_wait_map(eff_policy, session_slo_intact=session_slo_intact)
                        if eff_src_lock and feas_map and not self._gpu_locks[resident_gpu].has_waiters():
                            feas_map = {**feas_map, resident_gpu: 0.0}
                        trans = self._plan_turn_transition(
                            ctrl_handle, session_id=sess.session_id, base_ctx_id=ctx_id, turn_idx=ti, attempt=attempt,
                            src_gpu=resident_gpu, state_bytes=kv_bytes, modality_plan=plan, height=turn.height, dit_steps=turn.dit_steps,
                            now_ms=(time.perf_counter() - suite_t0) * 1000.0, src_lock_held=eff_src_lock, feasible_queue_wait_ms=feas_map,
                        )
                    except BaseException:
                        if holding_src_lock:
                            holding_src_lock = False
                            self._gpu_locks[held_src_gpu].release()
                        raise

                    ship_mode, dst_gpu, est_dit_ms = str(trans["ship_mode"]), int(trans["dst_gpu"]), float(trans["est_dit_ms"])
                    reserved_kv_b, ephemeral_gen_ctx, needs_return_ship = int(trans["reserved_kv_bytes"]), bool(trans["ephemeral_gen_ctx"]), bool(trans["needs_return_ship"])
                    release_src_on_fwd, include_cfg_dup, dit_ctx_id = bool(trans["release_src_on_fwd"]), bool(trans["include_cfg_dup_on_wire"]), str(trans["dit_ctx_id"])
                    src_gpu_before_ship, kv_res_released = resident_gpu, reserved_kv_b == 0
                    save_tmp: str | None = None
                    if save_outputs_dir is not None:
                        save_tmp = str(save_outputs_dir / f"{sess.session_id}_t{ti}.png")
                    elif (not is_tight_mot) and eff_policy.routing_mode in ("twostage_shm", "static_nccl_fission", "dual_path"):
                        save_tmp = str(self.tmp_root / f"{sess.session_id}_t{ti}.png")
                        owned_tmp_imgs.append(save_tmp)

                    dit_res: dict[str, Any] = {"status": "error", "error": "not_run"}
                    reserved_dit_gpu, fallback_in_place = dst_gpu, False
                    try:
                        if ship_mode in ("nccl_dual", "nccl_static"):
                            pass_src_lock = holding_src_lock and (held_src_gpu == resident_gpu)
                            if pass_src_lock:
                                holding_src_lock = False
                            pre_held_dst_lock = False
                            if (
                                ship_mode == "nccl_dual"
                                and (not is_tight_mot)
                                and self._work_stealing_enabled(eff_policy)
                                and self._gpu_locks[dst_gpu].locked()
                            ):
                                if pass_src_lock:
                                    pass_src_lock = False
                                    self._gpu_locks[resident_gpu].release()
                                t_lb0 = time.perf_counter()
                                granted_gpu = await self._acquire_exclusive_gpu_stealable(
                                    dst_gpu, est_mem_bytes=est_dit_mem_b, est_exec_ms=est_dit_ms,
                                    slo_deadline_ms=dit_dl_ms, op_priority=1, session_slo_intact=session_slo_intact,
                                    completed_turns=ti, sunk_compute_ms=sess_sunk_compute_ms,
                                    state_bytes=kv_bytes, src_gpu=resident_gpu, stealable=True, op_kind="dit",
                                )
                                turn_q_ms += max(0.0, (time.perf_counter() - t_lb0) * 1000.0)
                                pre_held_dst_lock = True
                                if granted_gpu != dst_gpu:
                                    self.router.release_dit_reservation(reserved_dit_gpu, est_dit_ms)
                                    if not kv_res_released and reserved_kv_b > 0:
                                        self.router.release_kv_reservation(dst_gpu, reserved_kv_b)
                                        if granted_gpu != resident_gpu:
                                            self.router.reserve_kv_bytes(granted_gpu, reserved_kv_b)
                                        else:
                                            kv_res_released = True
                                    dst_gpu = reserved_dit_gpu = granted_gpu
                                    self.router.reserve_ar_queue(reserved_dit_gpu, est_dit_ms)
                            if pre_held_dst_lock and dst_gpu == resident_gpu:
                                turn_is_dual_local = True
                                try:
                                    sl, in_now, crit = _compute_dit_slo_flags(dit_dl_ms, est_dit_ms, turn.height, session_slo_intact)
                                    dit_res = await self._exec_dit_on_locked_gpu(
                                        dst_gpu, ctx_id, turn, ti, save_tmp=save_tmp, ephemeral_gen_ctx=False,
                                        needs_return_ship=False, slo_critical=crit, dit_slo_intact=in_now,
                                        dit_slo_slack_ms=sl, est_dit_ms=est_dit_ms,
                                    )
                                finally:
                                    self._gpu_locks[dst_gpu].release()
                            else:
                                async with self._nccl_transfer_guard(
                                    resident_gpu, dst_gpu, ctx_id, dit_ctx_id, include_cfg_dup=include_cfg_dup,
                                    release_src_ctx=release_src_on_fwd, defer_src_release=(ship_mode == "nccl_dual"),
                                    src_lock_held=pass_src_lock, dst_lock_held=pre_held_dst_lock, est_state_bytes=kv_bytes,
                                    dst_est_mem_bytes=est_dit_mem_b, dst_est_exec_ms=est_dit_ms, dst_slo_deadline_ms=dit_dl_ms,
                                    dst_op_priority=1, dst_session_slo_intact=session_slo_intact,
                                    dst_completed_turns=ti, dst_sunk_compute_ms=sess_sunk_compute_ms,
                                ) as ship:
                                    if release_src_on_fwd and ship.get("src_ctx_released", ship.get("packed_ok")):
                                        src_ctx_alive = False
                                    self.router.release_kv_reservation(dst_gpu, reserved_kv_b, latest_kv_free_bytes=ship.get("kv_free_bytes"), telemetry_seq=ship.get("telemetry_seq"))
                                    kv_res_released = True
                                    if ship.get("status") != "ok":
                                        if ship_mode == "nccl_dual" and ship.get("src_ctx_preserved") and attempt < eff_policy.max_oom_retries and ti == 0:
                                            attempt += 1
                                            oom_retries += 1
                                            fallback_in_place = True
                                        else:
                                            dit_res = {"status": "oom", "error": ship.get("error", f"{ship_mode}_oom")}
                                    else:
                                        if ship_mode == "nccl_dual":
                                            resident_gpu, src_ctx_alive = dst_gpu, True
                                        path_a_ships += 1
                                        turn_shipped = True
                                        fwd_b = int(ship.get("bytes", kv_bytes))
                                        if not self.topo.same_node(src_gpu_before_ship, dst_gpu):
                                            cross_node_ships += 1
                                            cross_node_ship_bytes_list.append(fwd_b)
                                        ship_bytes_list.append(fwd_b)
                                        ship_ms_list.append(float(ship.get("ship_ms", 0.0)))
                                        turn_kv_xfer_ms += float(ship.get("kv_transfer_ms", ship.get("ship_ms", 0.0)))
                                        turn_q_ms += float(ship.get("queue_ms", 0.0))
                                        sl, in_now, crit = _compute_dit_slo_flags(dit_dl_ms, est_dit_ms, turn.height, session_slo_intact)
                                        dit_res = await self._exec_dit_on_locked_gpu(
                                            dst_gpu, dit_ctx_id, turn, ti, save_tmp=save_tmp, ephemeral_gen_ctx=ephemeral_gen_ctx,
                                            needs_return_ship=needs_return_ship, slo_critical=crit, dit_slo_intact=in_now,
                                            dit_slo_slack_ms=sl, est_dit_ms=est_dit_ms,
                                        )
                            if fallback_in_place:
                                self.router.release_dit_reservation(reserved_dit_gpu, est_dit_ms)
                                dst_gpu = reserved_dit_gpu = resident_gpu
                                self.router.reserve_ar_queue(reserved_dit_gpu, est_dit_ms)
                                dit_ctx_id, ephemeral_gen_ctx, needs_return_ship, turn_is_dual_local = ctx_id, False, False, True
                                t_dq_fb = time.perf_counter()
                                await self._acquire_exclusive_gpu(
                                    dst_gpu, est_mem_bytes=est_dit_mem_b, est_exec_ms=est_dit_ms, slo_deadline_ms=dit_dl_ms,
                                    op_priority=1, session_slo_intact=session_slo_intact, completed_turns=ti, sunk_compute_ms=sess_sunk_compute_ms,
                                )
                                turn_q_ms += max(0.0, (time.perf_counter() - t_dq_fb) * 1000.0)
                                try:
                                    sl, in_now, crit = _compute_dit_slo_flags(dit_dl_ms, est_dit_ms, turn.height, session_slo_intact)
                                    dit_res = await self._exec_dit_on_locked_gpu(
                                        dst_gpu, dit_ctx_id, turn, ti, save_tmp=save_tmp, ephemeral_gen_ctx=False,
                                        needs_return_ship=False, slo_critical=crit, dit_slo_intact=in_now,
                                        dit_slo_slack_ms=sl, est_dit_ms=est_dit_ms,
                                    )
                                finally:
                                    self._gpu_locks[dst_gpu].release()
                        else:
                            if ship_mode == "shm_static":
                                pass_src_lock = holding_src_lock and (held_src_gpu == resident_gpu)
                                if pass_src_lock:
                                    holding_src_lock = False
                                ship = await self._ship_shm(resident_gpu, dst_gpu, ctx_id, dit_ctx_id, include_cfg_dup=include_cfg_dup, release_src_ctx=release_src_on_fwd, src_lock_held=pass_src_lock, dst_est_mem_bytes=est_dit_mem_b, dst_est_exec_ms=est_dit_ms, dst_slo_deadline_ms=dit_dl_ms, dst_op_priority=1)
                                if release_src_on_fwd and ship.get("sent_ok"):
                                    src_ctx_alive = False
                                self.router.release_kv_reservation(dst_gpu, reserved_kv_b, latest_kv_free_bytes=ship.get("kv_free_bytes"), telemetry_seq=ship.get("telemetry_seq"))
                                kv_res_released = True
                                if ship.get("status") != "ok":
                                    dit_res = {"status": "oom", "error": ship.get("error", "shm_ship_oom")}
                                else:
                                    path_a_ships += 1
                                    turn_shipped = True
                                    fwd_b = int(ship.get("bytes", kv_bytes))
                                    if not self.topo.same_node(src_gpu_before_ship, dst_gpu):
                                        cross_node_ships += 1
                                        cross_node_ship_bytes_list.append(fwd_b)
                                    ship_bytes_list.append(fwd_b)
                                    turn_kv_xfer_ms += float(ship.get("kv_transfer_ms", 0.0))
                                    turn_q_ms += float(ship.get("queue_ms", 0.0))
                            elif eff_policy.routing_mode == "dual_path":
                                turn_is_dual_local = True

                            if dit_res.get("status") != "oom":
                                reuse_held = holding_src_lock and (held_src_gpu == dst_gpu)
                                if reuse_held and eff_policy.gpu_queue_mode in ("memory_slack", "session_utility") and self._gpu_locks[dst_gpu].has_waiters() and (
                                    turn.height >= 1024 or (dit_dl_ms - time.perf_counter() * 1000.0 - est_dit_ms) < 0.0 or (not session_slo_intact) or est_dit_mem_b > self._free_mem_bytes_for_gpu(dst_gpu)
                                ):
                                    holding_src_lock = reuse_held = False
                                    self._gpu_locks[held_src_gpu].release()
                                if holding_src_lock and not reuse_held:
                                    holding_src_lock = False
                                    self._gpu_locks[held_src_gpu].release()
                                granted_dit_gpu = dst_gpu
                                if reuse_held:
                                    holding_src_lock = False
                                    self._gpu_locks[dst_gpu].update_holder_exec_ms(est_dit_ms)
                                else:
                                    allow_local_steal = bool(
                                        eff_policy.routing_mode == "dual_path"
                                        and self._work_stealing_enabled(eff_policy)
                                        and ship_mode != "shm_static"
                                        and src_ctx_alive
                                    )
                                    t_dq_dit = time.perf_counter()
                                    granted_dit_gpu = await self._acquire_exclusive_gpu_stealable(
                                        dst_gpu, est_mem_bytes=est_dit_mem_b, est_exec_ms=est_dit_ms,
                                        slo_deadline_ms=dit_dl_ms, op_priority=1, session_slo_intact=session_slo_intact,
                                        completed_turns=ti, sunk_compute_ms=sess_sunk_compute_ms,
                                        state_bytes=kv_bytes, src_gpu=resident_gpu, stealable=allow_local_steal, op_kind="dit",
                                    )
                                    turn_q_ms += max(0.0, (time.perf_counter() - t_dq_dit) * 1000.0)
                                if granted_dit_gpu != dst_gpu:
                                    self.router.release_dit_reservation(reserved_dit_gpu, est_dit_ms)
                                    dst_gpu = reserved_dit_gpu = granted_dit_gpu
                                    self.router.reserve_ar_queue(reserved_dit_gpu, est_dit_ms)
                                    turn_is_dual_local = False
                                    stolen_ctx_id = f"{ctx_id}_stl_t{ti}_a{attempt}_g{granted_dit_gpu}"
                                    dit_ctx_id = stolen_ctx_id
                                    async with self._nccl_transfer_guard(
                                        resident_gpu, granted_dit_gpu, ctx_id, stolen_ctx_id, include_cfg_dup=False,
                                        release_src_ctx=True, defer_src_release=True, src_lock_held=False, dst_lock_held=True,
                                        est_state_bytes=kv_bytes, dst_est_mem_bytes=est_dit_mem_b, dst_est_exec_ms=est_dit_ms,
                                        dst_slo_deadline_ms=dit_dl_ms, dst_op_priority=1, dst_session_slo_intact=session_slo_intact,
                                        dst_completed_turns=ti, dst_sunk_compute_ms=sess_sunk_compute_ms,
                                    ) as steal_ship:
                                        if steal_ship.get("src_ctx_released", steal_ship.get("packed_ok")):
                                            src_ctx_alive = False
                                        if steal_ship.get("status") != "ok":
                                            dit_res = {"status": "oom", "error": steal_ship.get("error", "steal_ship_oom")}
                                        else:
                                            if is_tight_mot:
                                                ctx_id, resident_gpu, src_ctx_alive = stolen_ctx_id, granted_dit_gpu, True
                                            path_a_ships += 1
                                            turn_shipped = True
                                            fwd_b = int(steal_ship.get("bytes", kv_bytes))
                                            if not self.topo.same_node(src_gpu_before_ship, granted_dit_gpu):
                                                cross_node_ships += 1
                                                cross_node_ship_bytes_list.append(fwd_b)
                                            ship_bytes_list.append(fwd_b)
                                            ship_ms_list.append(float(steal_ship.get("ship_ms", 0.0)))
                                            turn_kv_xfer_ms += float(steal_ship.get("kv_transfer_ms", steal_ship.get("ship_ms", 0.0)))
                                            turn_q_ms += float(steal_ship.get("queue_ms", 0.0))
                                            sl, in_now, crit = _compute_dit_slo_flags(dit_dl_ms, est_dit_ms, turn.height, session_slo_intact)
                                            dit_res = await self._exec_dit_on_locked_gpu(
                                                granted_dit_gpu, stolen_ctx_id, turn, ti, save_tmp=save_tmp,
                                                ephemeral_gen_ctx=(not is_tight_mot), needs_return_ship=False,
                                                slo_critical=crit, dit_slo_intact=in_now, dit_slo_slack_ms=sl, est_dit_ms=est_dit_ms,
                                            )
                                else:
                                    try:
                                        sl, in_now, crit = _compute_dit_slo_flags(dit_dl_ms, est_dit_ms, turn.height, session_slo_intact)
                                        dit_res = await self._exec_dit_on_locked_gpu(
                                            dst_gpu, dit_ctx_id, turn, ti, save_tmp=save_tmp, ephemeral_gen_ctx=ephemeral_gen_ctx,
                                            needs_return_ship=needs_return_ship, slo_critical=crit, dit_slo_intact=in_now,
                                            dit_slo_slack_ms=sl, est_dit_ms=est_dit_ms,
                                        )
                                    finally:
                                        self._gpu_locks[dst_gpu].release()
                    finally:
                        if holding_src_lock:
                            self._gpu_locks[held_src_gpu].release()
                        if not kv_res_released:
                            self.router.release_kv_reservation(dst_gpu, reserved_kv_b)
                        self.router.release_dit_reservation(reserved_dit_gpu, est_dit_ms)

                    if dit_res.get("status") == "ok" and needs_return_ship:
                        ret_kv_b = max(0, int(dit_res.get("kv_bytes", kv_bytes)))
                        self.router.reserve_kv_bytes(resident_gpu, ret_kv_b)
                        ret_ship: dict[str, Any] = {}
                        try:
                            if ship_mode == "nccl_static":
                                async with self._nccl_transfer_guard(dst_gpu, resident_gpu, dit_ctx_id, ctx_id, include_cfg_dup=False, release_src_ctx=True, est_state_bytes=ret_kv_b) as rs:
                                    ret_ship = dict(rs)
                            else:
                                ret_ship = await self._ship_shm(dst_gpu, resident_gpu, dit_ctx_id, ctx_id, include_cfg_dup=False, release_src_ctx=True)
                        finally:
                            self.router.release_kv_reservation(resident_gpu, ret_kv_b, latest_kv_free_bytes=ret_ship.get("kv_free_bytes"), telemetry_seq=ret_ship.get("telemetry_seq"))
                        if ret_ship.get("status") != "ok":
                            if not ret_ship.get("packed_ok") and not ret_ship.get("sent_ok"):
                                try:
                                    await self._rpc(dst_gpu, {"op": "RELEASE_CTX", "ctx_id": dit_ctx_id})
                                except Exception:
                                    pass
                            dit_res = {"status": "oom", "error": ret_ship.get("error", "return_ship_oom")}
                        else:
                            src_ctx_alive = True
                            kv_bytes = int(ret_ship.get("bytes", ret_kv_b))
                            turn_kv_xfer_ms += float(ret_ship.get("kv_transfer_ms", ret_ship.get("ship_ms", 0.0)))
                            turn_q_ms += float(ret_ship.get("queue_ms", 0.0))
                            if not self.topo.same_node(dst_gpu, resident_gpu):
                                cross_node_ships += 1
                                cross_node_ship_bytes_list.append(kv_bytes)
                            if ship_ms_list and ship_mode == "nccl_static":
                                ship_ms_list[-1] = round(ship_ms_list[-1] + float(ret_ship.get("ship_ms", 0.0)), 3)

                    if dit_res["status"] == "oom":
                        src_ctx_alive = False
                        ok_retry, attempt, oom_retries, resident_gpu, next_cid = await self._retry_or_fail_oom(
                            eff_policy=eff_policy, sess_id=sess.session_id, turn_idx=ti, turn=turn, attempt=attempt, oom_retries=oom_retries,
                            failed_gpu=dst_gpu, cleanup_targets={(resident_gpu, ctx_id), (dst_gpu, dit_ctx_id)}, kv_bytes=kv_bytes, turn_records=turn_records,
                            ar_ttft_ms=turn_ar_ttft, ar_tpots_ms=turn_ar_tpots, shipped=turn_shipped, morphed=turn_morphed,
                            has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            queue_ms=turn_q_ms, h2d_weight_ms=turn_h2d_ms, kv_transfer_ms=turn_kv_xfer_ms, vae_ms=turn_vae_ms, preempt_yield_ms=turn_yield_ms,
                        )
                        if ok_retry:
                            ctx_id = next_cid
                            continue
                        return _make_outcome("oom", error=dit_res.get("error", "oom"))

                    if cot_text_pending is not None:
                        ar_texts.append(cot_text_pending)
                        if not is_tight_mot:
                            bridge_history.append([str(turn.prompt), cot_text_pending])
                    self._sync_worker_telemetry(dst_gpu, dit_res)
                    total_yields += int(dit_res.get("yield_count", 0))
                    if not needs_return_ship:
                        kv_bytes = int(dit_res.get("kv_bytes", kv_bytes))
                    if save_tmp is not None:
                        if prev_tmp_img is not None and prev_tmp_img != save_tmp and prev_tmp_img in owned_tmp_imgs:
                            Path(prev_tmp_img).unlink(missing_ok=True)
                            owned_tmp_imgs.remove(prev_tmp_img)
                        prev_tmp_img = save_tmp
                        if save_outputs_dir is not None:
                            image_paths_out.append(save_tmp)

                    turn_q_ms += float(dit_res.get("queue_ms", 0.0))
                    turn_h2d_ms += float(dit_res.get("h2d_weight_ms", 0.0))
                    turn_loaded_layers, turn_h2d_bytes = max(0, int(dit_res.get("loaded_layers", 0))), max(0, int(dit_res.get("h2d_weight_bytes", 0)))
                    if turn_is_dual_local:
                        if turn_loaded_layers > 0 or turn_h2d_bytes > 0:
                            path_b_weight_morphs += 1
                            path_b_morphs += 1
                            turn_morphed = True
                        else:
                            path_b_local_hot += 1
                            turn_local_hot = True
                    turn_kv_xfer_ms += float(dit_res.get("kv_transfer_ms", 0.0))
                    turn_vae_ms += float(dit_res.get("vae_ms", 0.0))
                    turn_yield_ms += float(dit_res.get("preempt_yield_ms", 0.0))
                    sess_queue_ms += turn_q_ms
                    sess_h2d_weight_ms += turn_h2d_ms
                    sess_kv_transfer_ms += turn_kv_xfer_ms
                    sess_vae_ms += turn_vae_ms
                    sess_preempt_yield_ms += turn_yield_ms

                    last_generated_res = max(int(turn.height), int(turn.width))
                    dit_ms = (time.perf_counter() - t_dit0) * 1000.0
                    dit_comp_ms = max(0.0, dit_ms - turn_q_ms)
                    sess_sunk_compute_ms += dit_comp_ms
                    self._record_soft_role_demand("dit", dit_comp_ms)
                    if session_slo_intact and dit_ms > eff_policy.dit_turn_slo_for(turn.height, turn.dit_steps):
                        session_slo_intact = False
                    dit_turns.append(dit_ms)
                    dit_heights.append(int(turn.height))
                    dit_steps_list.append(int(turn.dit_steps))
                    turn_records.append(_build_turn_record(
                        turn_idx=ti, modality_plan=plan, status="ok", ar_ttft_ms=turn_ar_ttft, ar_tpots_ms=turn_ar_tpots,
                        dit_ms=dit_ms, height=turn.height, dit_steps=turn.dit_steps, kv_bytes=kv_bytes,
                        shipped=turn_shipped, morphed=turn_morphed, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                        queue_ms=turn_q_ms, h2d_weight_ms=turn_h2d_ms, kv_transfer_ms=turn_kv_xfer_ms, vae_ms=turn_vae_ms, preempt_yield_ms=turn_yield_ms,
                        extra={"local_hot": turn_local_hot, "loaded_layers": turn_loaded_layers, "h2d_weight_bytes": turn_h2d_bytes, "use_prev_image": bool(turn_use_prev_image)},
                    ))
                    if is_tight_mot and src_ctx_alive and resident_gpu is not None and self._speculative_loopback_enabled(eff_policy):
                        self._schedule_speculative_loopback(resident_gpu, ctx_id)
                    if on_turn_complete is not None:
                        on_turn_complete()
                    break

            slo_eval = self._evaluate_session_slos(
                eff_policy, ar_ttfts_ms=ar_ttfts, ar_tpots_ms=ar_tpots, ar_turn_tpots_ms=ar_turn_tpots,
                dit_turns_ms=dit_turns, dit_turn_heights=dit_heights, dit_turn_steps=dit_steps_list,
                ar_turn_has_image=ar_turn_has_image, ar_turn_num_images=ar_turn_num_images, ar_turn_image_res=ar_turn_image_res, turn_records=turn_records,
            )
            return _make_outcome("ok", slo=slo_eval)
        except Exception as exc:
            turn_records.append(_build_turn_record(
                turn_idx=cur_meta[0], modality_plan=cur_meta[1], status="error", height=cur_meta[2], dit_steps=None,
                kv_bytes=kv_bytes, has_image=cur_meta[3], num_images=cur_meta[4], image_res=cur_meta[5],
            ))
            return _make_outcome("error", error=f"{type(exc).__name__}: {exc}")
        finally:
            try:
                ctrl_op(ctrl_handle, "observe_session_end", {"session_id": sess.session_id}, lib=self._lib)
            except Exception:
                pass
            if resident_gpu is not None and src_ctx_alive:
                try:
                    await self._rpc(resident_gpu, {"op": "RELEASE_CTX", "ctx_id": ctx_id})
                except Exception:
                    pass
            for p_img in owned_tmp_imgs:
                Path(p_img).unlink(missing_ok=True)

    async def _collect_and_aggregate_report(
        self,
        eff_policy: EnginePolicyConfig,
        suite_name: str,
        eff_qps: float,
        wall_s: float,
        outcomes: list[SessionOutcome],
        alpha_timeline: list[dict[str, float]],
    ) -> ClusterRunReport:
        raw_stats = await asyncio.gather(*(self._rpc(g, {"op": "GET_STATS"}) for g in range(eff_policy.num_gpus)), return_exceptions=True)
        util_keys = (
            ("nvml_sm_util_mean_pct", "nvml_sm_util_samples"),
            ("nvml_mem_util_mean_pct", "nvml_mem_util_samples"),
            ("effective_hbm_util_mean_pct", "effective_hbm_util_samples"),
        )
        util_samples: dict[str, list[float]] = {k: [] for k, _ in util_keys}
        stat_res: list[dict[str, Any]] = []
        nvml_apps_by_rank: dict[str, Any] = {}
        peak_nvml_by_rank: dict[str, float] = {}
        max_stray_pids, max_stray_mib = 0, 0.0

        for g_idx, item in enumerate(raw_stats):
            if not isinstance(item, Mapping):
                stat_res.append({"oom_count": 0})
                continue
            st_d = dict(item)
            rk = str(st_d.get("rank", g_idx))
            if isinstance(st_d.get("peak_nvml_used_mib"), (int, float)):
                peak_nvml_by_rank[rk] = round(float(st_d["peak_nvml_used_mib"]), 2)
            if "nvml_compute_apps" in st_d:
                sc, sm = int(st_d.get("nvml_stray_pid_count", 0) or 0), round(float(st_d.get("nvml_stray_used_mib", 0.0) or 0.0), 2)
                max_stray_pids, max_stray_mib = max(max_stray_pids, sc), max(max_stray_mib, sm)
                nvml_apps_by_rank[rk] = {
                    "worker_pid": int(st_d.get("worker_pid", 0) or 0), "device": str(st_d.get("nvml_device_selector", "")),
                    "pid_match_mode": str(st_d.get("nvml_pid_match_mode", "")), "apps": list(st_d.get("nvml_compute_apps") or ()),
                    "stray_pid_count": sc, "stray_used_mib": sm,
                }
            for mean_k, cnt_k in util_keys:
                val = st_d.get(mean_k)
                if isinstance(val, (int, float)) and int(st_d.get(cnt_k, 1 if float(val) > 0.0 else 0)) > 0:
                    fval = round(float(val), 2)
                    st_d[mean_k] = fval
                    util_samples[mean_k].append(fval)
                else:
                    st_d.pop(mean_k, None)
            stat_res.append(st_d)

        cluster_utils = {k: (round(sum(vs) / float(len(vs)), 2) if vs else None) for k, vs in util_samples.items()}
        if stat_res:
            stat_res[0]["alpha_timeline"] = alpha_timeline
        else:
            stat_res.append({"oom_count": 0, "alpha_timeline": alpha_timeline, **{k: v for k, v in cluster_utils.items() if v is not None}})

        agg = control_rpc(
            "ctrl.aggregate_report",
            {
                "policy": eff_policy.to_dict(), "suite_name": str(suite_name), "offered_qps": float(eff_qps),
                "wall_seconds": float(wall_s), "host_shmem_delta_gib": float(self.host_shmem_delta_gib),
                "outcomes": [asdict(o) for o in outcomes], "worker_stats": stat_res,
            },
            lib=self._lib,
        )
        for k, v in cluster_utils.items():
            if k not in agg or (agg.get(k) is None and v is not None):
                agg[k] = v
        agg["queue_reorders_total"] = int(sum(lk.stats().get("reorders_total", 0) for lk in self._gpu_locks))
        agg["queue_memory_bypasses_total"] = int(sum(lk.stats().get("memory_bypasses_total", 0) for lk in self._gpu_locks))
        agg["queue_starvation_promotions_total"] = int(sum(lk.stats().get("starvation_promotions_total", 0) for lk in self._gpu_locks))
        agg["work_steals_total"] = int(self._work_steal_pool.work_steals_total) if self._work_steal_pool is not None else 0
        agg.setdefault("alpha_timeline", alpha_timeline)
        if nvml_apps_by_rank:
            agg.update(nvml_compute_apps_by_rank=nvml_apps_by_rank, nvml_max_stray_pid_count=max_stray_pids, nvml_max_stray_used_mib=round(max_stray_mib, 2))
        if peak_nvml_by_rank:
            agg["peak_nvml_by_rank_mib"] = peak_nvml_by_rank
        return ClusterRunReport.from_dict(agg)

    async def _run_suite_async(
        self,
        suite: WorkloadSuite,
        target_qps: float | None,
        burstgpt_deltas: list[float] | None,
        gentd26_deltas: list[float] | None,
        save_outputs_dir: Path | None = None,
        run_options: RunWindowOptions | None = None,
    ) -> ClusterRunReport:
        eff_policy = run_options.apply_to_policy(self.policy) if run_options is not None else self.policy
        n_gpus = eff_policy.num_gpus
        self._reset_rank_runtime_state(n_gpus, rebuild_locks_policy=eff_policy)
        self.router.pacer.reset_analytical_slots()
        if self.pacer is not None and self.pacer is not self.router.pacer:
            self.pacer.reset_analytical_slots()

        should_reset_alpha = self._suites_completed > 0
        reset_acks = await asyncio.gather(*(self._rpc(g, {"op": "RESET_SUITE", "reset_alpha": should_reset_alpha}) for g in range(n_gpus)))
        if should_reset_alpha:
            self._init_router_workers_from_acks({g: reset_acks[g] for g in range(n_gpus)})
        self._suites_completed += 1

        if save_outputs_dir is not None:
            save_outputs_dir.mkdir(parents=True, exist_ok=True)
        sessions = [
            InterleavedSession(session_id=s.session_id, quadrant=s.quadrant, source_dataset=s.source_dataset, arrival_offset_s=s.arrival_offset_s, turns=list(s.turns), phase_label=s.phase_label)
            for s in suite.sessions
        ]
        eff_qps = float(target_qps if target_qps is not None else suite.base_qps)
        if not bool(getattr(suite, "phase_schedule", None)):
            if target_qps is not None and burstgpt_deltas and gentd26_deltas:
                assign_dual_trace_arrivals(sessions, burstgpt_deltas, gentd26_deltas, target_qps=eff_qps)
            elif target_qps is not None and eff_qps > 0.0 and len(sessions) > 1 and all(float(s.arrival_offset_s) == 0.0 for s in sessions):
                for idx_s, s_item in enumerate(sessions):
                    s_item.arrival_offset_s = round(idx_s / eff_qps, 4)

        alpha_timeline: list[dict[str, float]] = []
        with self._scoped_ctrl_handle(eff_policy) as ctrl_handle:
            t0, t_run0 = time.perf_counter(), time.monotonic()

            def _record_alpha() -> float:
                ws = self.router.worker_states_snapshot()
                m = round(sum(float(w.expert_alpha) for w in ws.values()) / float(len(ws)), 4) if ws else 1.0
                alpha_timeline.append({"t_s": round(max(0.0, time.monotonic() - t_run0), 3), "alpha": m, "resident_alpha": m})
                return m

            async def _alpha_ticker() -> None:
                while True:
                    await asyncio.sleep(2.0)
                    _record_alpha()

            _record_alpha()
            ticker = asyncio.create_task(_alpha_ticker())
            try:
                outcomes = await asyncio.gather(*(self._run_session_coro(s, t0, eff_policy=eff_policy, ctrl_handle=ctrl_handle, save_outputs_dir=save_outputs_dir, on_turn_complete=_record_alpha) for s in sessions))
            finally:
                ticker.cancel()
                try:
                    await ticker
                except asyncio.CancelledError:
                    pass
                await self._drain_bg_releases()
            _record_alpha()
            wall_s = max(time.perf_counter() - t0, 1e-6)
        return await self._collect_and_aggregate_report(eff_policy, suite.name, eff_qps, wall_s, outcomes, alpha_timeline)

    def run_suite(
        self,
        suite: WorkloadSuite,
        target_qps: float | None = None,
        burstgpt_deltas: list[float] | None = None,
        gentd26_deltas: list[float] | None = None,
        save_outputs_dir: Path | None = None,
        *,
        run_options: RunWindowOptions | None = None,
    ) -> ClusterRunReport:
        if not self._started:
            self.start()
        return asyncio.run(self._run_suite_async(suite, target_qps, burstgpt_deltas, gentd26_deltas, save_outputs_dir, run_options))

    def shutdown(self) -> None:
        for lk in self._gpu_locks:
            if hasattr(lk, "close"):
                lk.close()
        self._gpu_locks = []
        if not self._started:
            return
        self.fleet.shutdown()
        shutil.rmtree(self.tmp_root, ignore_errors=True)
        self._started = False


__all__ = ["ClusterRunReport", "ClusterWorkStealPool", "MemorySlackGpuLock", "MorphServeClusterEngine", "SessionOutcome"]
