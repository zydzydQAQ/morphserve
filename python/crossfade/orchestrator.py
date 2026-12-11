"""Thin async orchestrator driving C++17 `libcrossfade_control.so` (`ClusterRouter` & `GpuWaitQueue`).

Zero scheduling or routing formulas live in Python:
- `ControlRouter`: RAII ctypes wrapper over `cf_router_*`.
- `GpuLock`: async per-GPU exclusive lock backed 100% by `cf_queue_*`.
- `StateShipper`: AB-BA deadlock-free rank ordering (`min < max`), chunked streaming NCCL + SHM fallback.
- `CrossfadeOrchestrator`: session/turn execution loop, AR-during-DiT preemption routing, late-binding
  work-stealing, think-time swap hints, and single OOM retry.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
import ctypes
from dataclasses import dataclass
import hashlib
from multiprocessing import shared_memory
import os
import threading
import time
from typing import Any

from ._ffi import (
    CfQueueSelectionC,
    CfQueueStatsC,
    CfQueueWaiterC,
    CfRouteDecisionC,
    CfRouteRequestC,
    CfWorkStealCandC,
    CfWorkerStateC,
    control_lib,
)
from .config import (
    CPTG_ARCH_IDS,
    GIB,
    MIB,
    MODEL_FAMILY_IDS,
    QUEUE_MODE_IDS,
    ROLE_IDS,
    ClusterConfig,
    TopologySpec,
)
from .fleet import WorkerFleet
from .protocol import (
    CHANNEL_MAIN,
    CHANNEL_PREEMPT,
    CHANNEL_XFER,
    ArCmd,
    DitCmd,
    ReleaseCmd,
    SessionResult,
    SessionSpec,
    TransferCmd,
    TurnMetrics,
    TurnSpec,
)

_MODALITY_PLAN_IDS: dict[str, int] = {
    "ar_only": 0,
    "cot_then_dit": 1,
    "dit_t2i": 2,
    "dit_edit": 3,
    "ar": 0,
    "dit": 2,
}


def _session_key_u64(session_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(session_id.encode("utf-8"), digest_size=8).digest(), "little")


@dataclass(frozen=True)
class RouteDecision:
    """Typed Python view of `CfRouteDecisionC`."""

    path: str  # "in_place_morph" | "state_ship"
    ship_mode: str  # "none" | "nccl_dual" | "nccl_static" | "shm_static"
    src_gpu: int
    dst_gpu: int
    t_ship_ms: float
    t_morph_ms: float
    chosen_cost_ms: float
    selected_bw_gbps: float
    hop_tier: int
    reserved_kv_bytes: int


# ==================== Plane 1 C++ Control Wrappers ====================


class ControlRouter:
    """RAII ctypes wrapper over `libcrossfade_control.so`'s `ClusterRouter`."""

    _PATH_NAMES = {0: "in_place_morph", 1: "state_ship"}
    _SHIP_NAMES = {0: "none", 1: "nccl_dual", 2: "nccl_static", 3: "shm_static"}

    def __init__(
        self,
        topology: TopologySpec,
        config: ClusterConfig,
    ) -> None:
        self._handle = None
        self._lib = control_lib()
        self.num_gpus = int(topology.num_gpus)
        c_topo = topology.to_c()
        c_cfg = config.to_router_c()
        handle = self._lib.cf_router_create(
            ctypes.byref(c_topo),
            ctypes.byref(c_cfg),
        )
        if not handle:
            raise RuntimeError("cf_router_create returned null")
        self._handle = handle

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        self._handle = None
        if h:
            self._lib.cf_router_destroy(h)

    def __del__(self) -> None:
        self.close()

    def init_workers(
        self,
        roles: Sequence[str],
        initial_alphas: Sequence[float],
        kv_free_bytes: Sequence[int],
    ) -> None:
        n = self.num_gpus
        c_roles = (ctypes.c_int * n)(*(ROLE_IDS.get(roles[i], 0) for i in range(n)))
        c_alphas = (ctypes.c_double * n)(*(float(initial_alphas[i]) for i in range(n)))
        c_kv = (ctypes.c_int64 * n)(*(int(kv_free_bytes[i]) for i in range(n)))
        rc = int(self._lib.cf_router_init_workers(self._handle, n, c_roles, c_alphas, c_kv))
        if rc != 0:
            raise RuntimeError(f"cf_router_init_workers failed rc={rc}")

    def get_worker(self, gpu_id: int) -> CfWorkerStateC:
        out = CfWorkerStateC()
        rc = int(self._lib.cf_router_get_worker(self._handle, int(gpu_id), ctypes.byref(out)))
        if rc != 0:
            raise IndexError(f"invalid gpu_id={gpu_id}")
        return out

    def update_worker(
        self,
        gpu_id: int,
        *,
        expert_alpha: float | None = None,
        kv_free_bytes: int | None = None,
        telemetry_seq: int | None = None,
    ) -> None:
        self._lib.cf_router_update_worker(
            self._handle,
            int(gpu_id),
            1 if expert_alpha is not None else 0,
            float(expert_alpha or 0.0),
            1 if kv_free_bytes is not None else 0,
            int(kv_free_bytes or 0),
            1 if telemetry_seq is not None else 0,
            int(telemetry_seq or 0),
        )

    def set_colocated_ar(self, gpu_id: int, count: int) -> None:
        self._lib.cf_router_set_colocated_ar(self._handle, int(gpu_id), int(count))

    def set_active_dit(self, gpu_id: int, resolution: int, remaining_ms: float) -> None:
        self._lib.cf_router_set_active_dit(self._handle, int(gpu_id), int(resolution), float(remaining_ms))

    def begin_p2p(self, src_gpu: int, dst_gpu: int) -> None:
        self._lib.cf_router_begin_p2p(self._handle, int(src_gpu), int(dst_gpu))

    def end_p2p(self, src_gpu: int, dst_gpu: int) -> None:
        self._lib.cf_router_end_p2p(self._handle, int(src_gpu), int(dst_gpu))

    def begin_h2d(self, gpu_id: int) -> None:
        self._lib.cf_router_begin_h2d(self._handle, int(gpu_id))

    def end_h2d(self, gpu_id: int) -> None:
        self._lib.cf_router_end_h2d(self._handle, int(gpu_id))

    def record_map(self, map_ms: float, missing_frac: float) -> None:
        self._lib.cf_router_record_map(self._handle, float(map_ms), float(missing_frac))

    def estimated_full_map_ms(self) -> float:
        return float(self._lib.cf_router_estimated_full_map_ms(self._handle))

    def set_ar_tdm(self, ar_a_ms: float, ar_b_ms: float, tpot_slo_ms: float) -> None:
        self._lib.cf_router_set_ar_tdm(self._handle, float(ar_a_ms), float(ar_b_ms), float(tpot_slo_ms))

    def select_initial_gpu(
        self,
        *,
        modality: str,
        arch: str,
        preemptive: bool,
        max_preemptions_per_gpu: int,
        gpu_busy: Sequence[int],
        active_dit_ranks: Sequence[int],
        active_preemptions: Sequence[int],
        active_dit_height: Sequence[int],
        feasible_queue_wait_ms: Sequence[float] | None = None,
        min_kv_bytes: int = 0,
    ) -> int:
        n = self.num_gpus
        mod_id = _MODALITY_PLAN_IDS.get(str(modality), 0)
        c_busy = (ctypes.c_int * n)(*(int(x) for x in gpu_busy))
        c_dit = (ctypes.c_int * n)(*(int(x) for x in active_dit_ranks))
        c_pre = (ctypes.c_int * n)(*(int(x) for x in active_preemptions))
        c_ht = (ctypes.c_int * n)(*(int(x) for x in active_dit_height))
        c_q = (
            (ctypes.c_double * n)(*(float(x) for x in feasible_queue_wait_ms))
            if feasible_queue_wait_ms is not None
            else None
        )
        return int(
            self._lib.cf_router_select_initial_gpu(
                self._handle,
                mod_id,
                CPTG_ARCH_IDS.get(arch, 0),
                1 if preemptive else 0,
                int(max_preemptions_per_gpu),
                max(0, int(min_kv_bytes)),
                n,
                c_busy,
                c_dit,
                c_pre,
                c_ht,
                c_q,
            )
        )

    def select_oom_retry(self, failed_gpu: int, gpu_busy: Sequence[int], *, min_kv_bytes: int = 0) -> int:
        n = self.num_gpus
        c_busy = (ctypes.c_int * n)(*(int(x) for x in gpu_busy))
        return int(
            self._lib.cf_router_select_oom_retry(self._handle, int(failed_gpu), max(0, int(min_kv_bytes)), n, c_busy)
        )

    def plan_transition(
        self,
        req: CfRouteRequestC,
        *,
        gpu_busy: Sequence[int],
        feasible_queue_wait_ms: Sequence[float] | None = None,
    ) -> RouteDecision:
        n = self.num_gpus
        c_busy = (ctypes.c_int * n)(*(int(x) for x in gpu_busy))
        c_q = (
            (ctypes.c_double * n)(*(float(x) for x in feasible_queue_wait_ms))
            if feasible_queue_wait_ms is not None
            else None
        )
        out = CfRouteDecisionC()
        rc = int(self._lib.cf_router_plan_transition(self._handle, ctypes.byref(req), n, c_busy, c_q, ctypes.byref(out)))
        if rc != 0:
            raise RuntimeError(f"cf_router_plan_transition failed rc={rc}")
        return RouteDecision(
            path=self._PATH_NAMES.get(int(out.path), "in_place_morph"),
            ship_mode=self._SHIP_NAMES.get(int(out.ship_mode), "none"),
            src_gpu=int(out.src_gpu),
            dst_gpu=int(out.dst_gpu),
            t_ship_ms=float(out.t_ship_ms),
            t_morph_ms=float(out.t_morph_ms),
            chosen_cost_ms=float(out.chosen_cost_ms),
            selected_bw_gbps=float(out.selected_bw_gbps),
            hop_tier=int(out.hop_tier),
            reserved_kv_bytes=int(out.reserved_kv_bytes),
        )

    def select_work_steal(self, idle_gpu: int, now_ms: float, cands: Sequence[CfWorkStealCandC]) -> int:
        if not cands:
            return -1
        arr = (CfWorkStealCandC * len(cands))(*cands)
        return int(self._lib.cf_router_select_work_steal(self._handle, int(idle_gpu), float(now_ms), arr, len(cands)))

    def reserve_queue(self, gpu_id: int, delta_ms: float) -> None:
        self._lib.cf_router_reserve_queue(self._handle, int(gpu_id), float(delta_ms))

    def release_queue(self, gpu_id: int, delta_ms: float) -> None:
        self._lib.cf_router_release_queue(self._handle, int(gpu_id), float(delta_ms))

    def reserve_kv(self, gpu_id: int, nbytes: int) -> None:
        self._lib.cf_router_reserve_kv(self._handle, int(gpu_id), int(nbytes))

    def release_kv(
        self,
        gpu_id: int,
        nbytes: int,
        *,
        latest_kv_free_bytes: int | None = None,
        telemetry_seq: int | None = None,
    ) -> None:
        self._lib.cf_router_release_kv(
            self._handle,
            int(gpu_id),
            int(nbytes),
            1 if latest_kv_free_bytes is not None else 0,
            int(latest_kv_free_bytes or 0),
            1 if telemetry_seq is not None else 0,
            int(telemetry_seq or 0),
        )

    def reassign_dit(
        self,
        old_gpu: int,
        new_gpu: int,
        est_dit_ms: float,
        kv_bytes_to_move: int = 0,
        *,
        release_kv_on_new: bool = False,
    ) -> None:
        self._lib.cf_router_reassign_dit(
            self._handle,
            int(old_gpu),
            int(new_gpu),
            float(est_dit_ms),
            int(kv_bytes_to_move),
            1 if release_kv_on_new else 0,
        )


@dataclass
class _WaiterEntry:
    waiter_id: int
    enqueue_ms: float
    est_mem_bytes: int
    est_exec_ms: float
    slo_deadline_ms: float
    op_priority: int
    session_slo_intact: bool
    completed_turns: int
    steal_meta: dict[str, Any]
    fut: asyncio.Future[int]


class GpuLock:
    """Async per-GPU exclusive lock delegating 100% of waiter selection to C++ `GpuWaitQueue`."""

    def __init__(
        self,
        gpu_id: int,
        *,
        mode: str = "memory_slack",
        free_mem_fn: Callable[[int], int] | None = None,
        on_idle_cb: Callable[[int], None] | None = None,
    ) -> None:
        self.gpu_id = int(gpu_id)
        self.mode = str(mode)
        self._free_mem_fn = free_mem_fn
        self._on_idle_cb = on_idle_cb
        self._lib = control_lib()
        self._handle = self._lib.cf_queue_create(QUEUE_MODE_IDS.get(self.mode, 0))
        if not self._handle:
            raise RuntimeError("cf_queue_create returned null")
        self._locked = False
        self._holder_start_ms = 0.0
        self._holder_est_exec_ms = 0.0
        self._seq = 0
        self._waiters: list[_WaiterEntry] = []

    def close(self) -> None:
        h, self._handle = self._handle, None
        if h:
            self._lib.cf_queue_destroy(h)

    def __del__(self) -> None:
        self.close()

    def set_on_idle_cb(self, cb: Callable[[int], None] | None) -> None:
        self._on_idle_cb = cb

    def locked(self) -> bool:
        return self._locked

    def pending_count(self) -> int:
        return sum(1 for w in self._waiters if not w.fut.done())

    def estimated_wait_ms(self, now_ms: float | None = None) -> float:
        now = time.perf_counter() * 1000.0 if now_ms is None else float(now_ms)
        rem = 0.0
        if self._locked:
            elapsed = max(0.0, now - self._holder_start_ms)
            rem = max(0.0, self._holder_est_exec_ms - elapsed)
        return rem + sum(max(0.0, w.est_exec_ms) for w in self._waiters if not w.fut.done())

    def stats(self) -> dict[str, int]:
        st = CfQueueStatsC()
        self._lib.cf_queue_get_stats(self._handle, ctypes.byref(st))
        return {
            "dispatches_total": int(st.dispatches_total),
            "reorders_total": int(st.reorders_total),
            "memory_bypasses_total": int(st.memory_bypasses_total),
            "starvation_promotions_total": int(st.starvation_promotions_total),
        }

    def export_steal_candidates(self, now_ms: float) -> list[tuple[CfWorkStealCandC, _WaiterEntry]]:
        """Build C++ work-steal candidates for steerable queued DiT waiters."""
        if not self._locked or not self._waiters:
            return []
        wait_ahead = max(0.0, self._holder_est_exec_ms - max(0.0, now_ms - self._holder_start_ms))
        out: list[tuple[CfWorkStealCandC, _WaiterEntry]] = []
        for entry in self._waiters:
            if entry.fut.done():
                continue
            meta = entry.steal_meta
            if meta.get("stealable"):
                cand = CfWorkStealCandC(
                    waiter_id=int(entry.waiter_id),
                    src_gpu=self.gpu_id,
                    origin_gpu=int(meta.get("origin_gpu", self.gpu_id)),
                    wait_ahead_ms=wait_ahead,
                    est_mem_bytes=int(entry.est_mem_bytes),
                    state_bytes=int(meta.get("state_bytes", 0)),
                    gen_expert_bytes=int(meta.get("gen_expert_bytes", 0)),
                    dit_step1_ms=float(meta.get("dit_step1_ms", 0.0)),
                    num_layers=max(1, int(meta.get("num_layers", 1))),
                    resolution=int(meta.get("resolution", 512)),
                    arch=CPTG_ARCH_IDS.get(str(meta.get("arch", "tight_mot")), 0),
                    model_family=MODEL_FAMILY_IDS.get(str(meta.get("model_family", "bagel")), 0),
                )
                out.append((cand, entry))
            wait_ahead += max(0.0, entry.est_exec_ms)
        return out

    def pop_waiter_for_steal(self, waiter_id: int, dst_gpu: int) -> bool:
        """Remove `waiter_id` from this queue and wake its future with `dst_gpu`."""
        for idx, entry in enumerate(self._waiters):
            if entry.waiter_id == waiter_id and not entry.fut.done():
                self._waiters.pop(idx)
                entry.fut.set_result(int(dst_gpu))
                return True
        return False

    def claim_immediately(self, est_exec_ms: float) -> bool:
        """Atomically lock this idle GPU for a stolen waiter."""
        if self._locked:
            return False
        self._locked = True
        self._holder_start_ms = time.perf_counter() * 1000.0
        self._holder_est_exec_ms = max(0.0, float(est_exec_ms))
        return True

    async def acquire(
        self,
        *,
        est_mem_bytes: int = 0,
        est_exec_ms: float = 0.0,
        slo_deadline_ms: float = 0.0,
        op_priority: int = 1,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        steal_meta: dict[str, Any] | None = None,
    ) -> int:
        """Acquire this GPU (or return a peer GPU id if late-binding work-stealing redirected us)."""
        now_ms = time.perf_counter() * 1000.0
        if not self._locked and not self._waiters:
            self._locked = True
            self._holder_start_ms = now_ms
            self._holder_est_exec_ms = max(0.0, float(est_exec_ms))
            return self.gpu_id

        self._seq += 1
        fut: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        entry = _WaiterEntry(
            waiter_id=self._seq,
            enqueue_ms=now_ms,
            est_mem_bytes=max(0, int(est_mem_bytes)),
            est_exec_ms=max(0.0, float(est_exec_ms)),
            slo_deadline_ms=max(0.0, float(slo_deadline_ms)),
            op_priority=int(op_priority),
            session_slo_intact=bool(session_slo_intact),
            completed_turns=max(0, int(completed_turns)),
            steal_meta=dict(steal_meta or {}),
            fut=fut,
        )
        self._waiters.append(entry)
        try:
            return await fut
        except BaseException:
            if entry in self._waiters:
                self._waiters.remove(entry)
            raise

    def release(self) -> None:
        if not self._locked:
            return
        self._waiters = [w for w in self._waiters if not w.fut.done()]
        if not self._waiters:
            self._locked = False
            self._holder_est_exec_ms = 0.0
            if self._on_idle_cb is not None:
                self._on_idle_cb(self.gpu_id)
            return

        now_ms = time.perf_counter() * 1000.0
        free_mem = int(self._free_mem_fn(self.gpu_id)) if self._free_mem_fn is not None else (16 * GIB)
        n = len(self._waiters)
        c_arr = (CfQueueWaiterC * n)(
            *(
                CfQueueWaiterC(
                    waiter_id=w.waiter_id,
                    enqueue_ms=w.enqueue_ms,
                    est_mem_bytes=w.est_mem_bytes,
                    est_exec_ms=w.est_exec_ms,
                    slo_deadline_ms=w.slo_deadline_ms,
                    op_priority=w.op_priority,
                    session_slo_intact=1 if w.session_slo_intact else 0,
                    completed_turns=w.completed_turns,
                )
                for w in self._waiters
            )
        )
        sel = CfQueueSelectionC()
        rc = int(self._lib.cf_queue_select_and_pop(self._handle, c_arr, n, now_ms, free_mem, ctypes.byref(sel)))
        chosen_idx = int(sel.chosen_index) if rc == 0 and int(sel.chosen_index) < n else 0
        winner = self._waiters.pop(chosen_idx)
        self._holder_start_ms = now_ms
        self._holder_est_exec_ms = winner.est_exec_ms
        winner.fut.set_result(self.gpu_id)


# ==================== StateShipper ====================


class StateShipper:
    """Deadlock-free cross-GPU state transfer (`min < max` rank lock ordering + chunked NCCL + SHM)."""

    def __init__(
        self,
        *,
        rpc: Callable[[int, dict[str, Any]], Any],
        gpu_locks: Sequence[GpuLock],
        xfer_locks: Sequence[asyncio.Lock],
        staging_sems: Sequence[asyncio.Semaphore],
        topology: TopologySpec,
        supports_stream_fn: Callable[[int, int], bool],
        next_cmd_id: Callable[[], str],
        cptg_arch: str,
        stream_threshold_bytes: int = 64 * MIB,
        stream_chunk_bytes: int = 32 * MIB,
        on_fault: Callable[[list[int], str], None] | None = None,
        peer_settle_timeout_s: float = 10.0,
        on_p2p_begin: Callable[[int, int], None] | None = None,
        on_p2p_end: Callable[[int, int], None] | None = None,
    ) -> None:
        self._rpc = rpc
        self._gpu_locks = gpu_locks
        self._xfer_locks = xfer_locks
        self._staging_sems = staging_sems
        self._topo = topology
        self._supports_stream = supports_stream_fn
        self._next_cmd_id = next_cmd_id
        self.cptg_arch = str(cptg_arch)
        self.stream_threshold_bytes = int(stream_threshold_bytes)
        self.stream_chunk_bytes = int(stream_chunk_bytes)
        self._on_fault = on_fault
        self._peer_settle_timeout_s = max(0.05, float(peer_settle_timeout_s))
        self._on_p2p_begin = on_p2p_begin
        self._on_p2p_end = on_p2p_end

    @staticmethod
    def _unlink_shm(name: str) -> None:
        try:
            shm = shared_memory.SharedMemory(name=name, create=False)
            shm.close()
            shm.unlink()
        except OSError:
            pass

    async def _paired_nccl(
        self,
        src_gpu: int,
        dst_gpu: int,
        send_op: str,
        send_kw: dict[str, Any],
        recv_op: str,
        recv_kw: dict[str, Any],
        settled: dict[str, bool],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run paired send/recv RPCs with bounded peer settle to avoid freeing active NCCL buffers."""
        settled["send"] = settled["recv"] = False
        if self._on_p2p_begin is not None:
            self._on_p2p_begin(src_gpu, dst_gpu)
        try:
            s_task = asyncio.create_task(self._rpc(src_gpu, TransferCmd(self._next_cmd_id(), send_op, send_kw).to_wire()))
            r_task = asyncio.create_task(self._rpc(dst_gpu, TransferCmd(self._next_cmd_id(), recv_op, recv_kw).to_wire()))
            try:
                done, pending = await asyncio.wait({s_task, r_task}, return_when=asyncio.FIRST_COMPLETED)
                first_failed = False
                for t in done:
                    if t.cancelled() or t.exception() is not None:
                        first_failed = True
                    else:
                        val = t.result()
                        if isinstance(val, dict) and val.get("status") != "ok":
                            first_failed = True
                if pending:
                    wait_s = self._peer_settle_timeout_s if first_failed else max(60.0, self._peer_settle_timeout_s * 4.0)
                    _done2, still = await asyncio.wait(pending, timeout=wait_s)
                    if still:
                        hung = [src_gpu if t is s_task else dst_gpu for t in still]
                        for t in still:
                            t.cancel()
                        await asyncio.gather(*still, return_exceptions=True)
                        if self._on_fault is not None:
                            self._on_fault(hung, f"paired NCCL {src_gpu}->{dst_gpu} peer settle timeout")
            except BaseException:
                for t, key in ((s_task, "send"), (r_task, "recv")):
                    if t.done() and not t.cancelled():
                        settled[key] = True
                    else:
                        t.cancel()
                await asyncio.gather(s_task, r_task, return_exceptions=True)
                raise

            s_res, r_res = await asyncio.gather(s_task, r_task, return_exceptions=True)
            settled["send"] = not s_task.cancelled()
            settled["recv"] = not r_task.cancelled()
            if isinstance(s_res, asyncio.CancelledError):
                s_res = {"status": "error", "error": "peer_settle_timeout"}
            if isinstance(r_res, asyncio.CancelledError):
                r_res = {"status": "error", "error": "peer_settle_timeout"}
            if isinstance(s_res, BaseException):
                raise s_res
            if isinstance(r_res, BaseException):
                raise r_res
            return s_res, r_res
        finally:
            if self._on_p2p_end is not None:
                self._on_p2p_end(src_gpu, dst_gpu)

    @asynccontextmanager
    async def ship_nccl(
        self,
        src_gpu: int,
        dst_gpu: int,
        ctx_id: str,
        new_ctx_id: str,
        *,
        include_cfg_dup: bool = True,
        release_src: bool = True,
        est_state_bytes: int = 0,
        dst_lock_held: bool = False,
        dst_lock_kw: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Execute NCCL transfer (chunked streaming for large tight_mot KV; compact packed otherwise)."""
        lo, hi = (src_gpu, dst_gpu) if src_gpu < dst_gpu else (dst_gpu, src_gpu)
        use_stream = (
            est_state_bytes > self.stream_threshold_bytes
            and self.cptg_arch == "tight_mot"
            and self._supports_stream(src_gpu, dst_gpu)
        )
        holding_dst = bool(dst_lock_held)
        lock_kw = dict(dst_lock_kw or {})

        if use_stream:
            stream_id: str | None = None
            recv_id: str | None = None
            consumed = False
            settled = {"send": True, "recv": True}
            try:
                if not holding_dst:
                    await self._gpu_locks[dst_gpu].acquire(**lock_kw)
                    holding_dst = True
                t0 = time.perf_counter()
                pin_res = await self._rpc(
                    src_gpu,
                    TransferCmd(
                        self._next_cmd_id(),
                        "PIN_STREAM_CTX",
                        {"ctx_id": ctx_id, "include_cfg_dup": include_cfg_dup, "chunk_bytes": self.stream_chunk_bytes},
                    ).to_wire(),
                )
                if pin_res.get("status") != "ok":
                    yield {"status": pin_res.get("status", "error"), "error": pin_res.get("error", "pin_failed")}
                    return
                stream_id, meta = str(pin_res["stream_id"]), pin_res["meta"]
                prep = await self._rpc(
                    dst_gpu,
                    TransferCmd(
                        self._next_cmd_id(),
                        "PREP_STREAM_RECV",
                        {"new_ctx_id": new_ctx_id, "meta": meta, "chunk_bytes": self.stream_chunk_bytes},
                    ).to_wire(),
                )
                if prep.get("status") != "ok":
                    yield {"status": "oom", "error": prep.get("error", "prep_stream_recv_oom")}
                    return
                recv_id = str(prep["recv_id"])
                async with self._xfer_locks[lo], self._xfer_locks[hi]:
                    s_res, r_res = await self._paired_nccl(
                        src_gpu,
                        dst_gpu,
                        "STREAM_SEND_NCCL",
                        {"stream_id": stream_id, "dst_rank": dst_gpu, "chunk_bytes": self.stream_chunk_bytes},
                        "STREAM_RECV_NCCL",
                        {"src_rank": src_gpu, "recv_id": recv_id, "chunk_bytes": self.stream_chunk_bytes},
                        settled,
                    )
                    consumed = True
                if s_res.get("status") != "ok" or r_res.get("status") != "ok":
                    yield {"status": "oom", "error": "stream_nccl_failed"}
                    return
                commit = await self._rpc(
                    dst_gpu,
                    TransferCmd(self._next_cmd_id(), "COMMIT_STREAM_RECV", {"recv_id": recv_id}).to_wire(),
                )
                recv_id = None
                if commit.get("status") != "ok":
                    yield {"status": "oom", "error": commit.get("error", "commit_stream_recv_oom")}
                    return
                await self._rpc(
                    src_gpu,
                    TransferCmd(
                        self._next_cmd_id(),
                        "UNPIN_STREAM_CTX",
                        {"ctx_id": ctx_id, "stream_id": None, "release_ctx": bool(release_src)},
                    ).to_wire(),
                )
                stream_id = None
                elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
                yield {
                    "status": "ok",
                    "ship_ms": max(float(s_res.get("ship_ms", 0.0)), float(r_res.get("ship_ms", 0.0))),
                    "kv_transfer_ms": round(elapsed_ms, 2),
                    "bytes": int(meta.get("logical_bytes", meta.get("total_bytes", 0))),
                    "kv_free_bytes": commit.get("kv_free_bytes"),
                    "telemetry_seq": commit.get("telemetry_seq"),
                }
                return
            finally:
                if recv_id is not None and settled["recv"]:
                    try:
                        await self._rpc(dst_gpu, TransferCmd(self._next_cmd_id(), "DROP_STREAM_RECV", {"recv_id": recv_id}).to_wire())
                    except Exception:
                        pass
                if stream_id is not None and settled["send"]:
                    try:
                        await self._rpc(
                            src_gpu,
                            TransferCmd(
                                self._next_cmd_id(),
                                "UNPIN_STREAM_CTX",
                                {"ctx_id": ctx_id, "stream_id": None if consumed else stream_id, "release_ctx": False},
                            ).to_wire(),
                        )
                    except Exception:
                        pass
                if holding_dst:
                    self._gpu_locks[dst_gpu].release()

        # Compact / packed single-shot NCCL path.
        t0 = time.perf_counter()
        packed_id: str | None = None
        recv_id = None
        consumed = False
        holding_sem = False
        settled = {"send": True, "recv": True}
        sem = self._staging_sems[dst_gpu]
        try:
            if holding_dst and self._gpu_locks[src_gpu].locked():
                self._gpu_locks[dst_gpu].release()
                holding_dst = False
            await self._gpu_locks[src_gpu].acquire(op_priority=0)
            try:
                pack_res = await self._rpc(
                    src_gpu,
                    TransferCmd(
                        self._next_cmd_id(),
                        "PACK_CTX",
                        {"ctx_id": ctx_id, "include_cfg_dup": include_cfg_dup, "release_after_pack": bool(release_src)},
                    ).to_wire(),
                )
            finally:
                self._gpu_locks[src_gpu].release()

            if pack_res.get("status") != "ok":
                yield {"status": pack_res.get("status", "error"), "error": pack_res.get("error", "pack_failed")}
                return

            packed_id, meta = str(pack_res["packed_id"]), pack_res["meta"]
            wire_bytes = int(meta.get("total_bytes", 0))
            if holding_dst and sem.locked():
                self._gpu_locks[dst_gpu].release()
                holding_dst = False
            await sem.acquire()
            holding_sem = True
            alloc = await self._rpc(
                dst_gpu, TransferCmd(self._next_cmd_id(), "ALLOC_RECV_BUF", {"nbytes": wire_bytes}).to_wire()
            )
            if alloc.get("status") != "ok":
                yield {"status": "oom", "error": alloc.get("error", "alloc_recv_oom")}
                return
            recv_id = str(alloc["recv_id"])
            async with self._xfer_locks[lo], self._xfer_locks[hi]:
                s_res, r_res = await self._paired_nccl(
                    src_gpu,
                    dst_gpu,
                    "SEND_NCCL",
                    {"packed_id": packed_id, "dst_rank": dst_gpu},
                    "RECV_NCCL",
                    {"src_rank": src_gpu, "recv_id": recv_id, "meta": meta},
                    settled,
                )
                consumed = True
            if s_res.get("status") != "ok" or r_res.get("status") != "ok":
                yield {"status": "oom", "error": "nccl_xfer_failed"}
                return
            if not holding_dst:
                await self._gpu_locks[dst_gpu].acquire(**lock_kw)
                holding_dst = True
            unpack = await self._rpc(
                dst_gpu,
                TransferCmd(
                    self._next_cmd_id(), "UNPACK_CTX", {"recv_id": recv_id, "new_ctx_id": new_ctx_id, "meta": meta}
                ).to_wire(),
            )
            recv_id = None
            sem.release()
            holding_sem = False
            if unpack.get("status") != "ok":
                yield {"status": "oom", "error": unpack.get("error", "unpack_oom")}
                return
            elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            yield {
                "status": "ok",
                "ship_ms": max(float(s_res.get("ship_ms", 0.0)), float(r_res.get("ship_ms", 0.0))),
                "kv_transfer_ms": round(elapsed_ms, 2),
                "bytes": int(meta.get("logical_bytes", wire_bytes)),
                "kv_free_bytes": unpack.get("kv_free_bytes"),
                "telemetry_seq": unpack.get("telemetry_seq"),
            }
        finally:
            if packed_id is not None and not consumed and settled["send"]:
                try:
                    await self._rpc(src_gpu, TransferCmd(self._next_cmd_id(), "DROP_PACKED_CTX", {"packed_id": packed_id}).to_wire())
                except Exception:
                    pass
            if recv_id is not None and settled["recv"]:
                try:
                    await self._rpc(dst_gpu, TransferCmd(self._next_cmd_id(), "DROP_RECV_BUF", {"recv_id": recv_id}).to_wire())
                except Exception:
                    pass
            if holding_dst:
                self._gpu_locks[dst_gpu].release()
            if holding_sem:
                sem.release()

    async def ship_shm(
        self,
        src_gpu: int,
        dst_gpu: int,
        ctx_id: str,
        new_ctx_id: str,
        *,
        include_cfg_dup: bool = True,
        release_src: bool = True,
        dst_lock_kw: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Same-node POSIX/in-memory SHM fallback state transfer."""
        if not self._topo.same_node(src_gpu, dst_gpu):
            raise ValueError(f"SHM transfer requires same-node GPUs, got {src_gpu}->{dst_gpu}")
        shm_name = f"cf_shm_{os.getpid()}_{src_gpu}_{dst_gpu}_{self._next_cmd_id()}"
        t0 = time.perf_counter()
        await self._gpu_locks[src_gpu].acquire(op_priority=0)
        created = False
        try:
            s_res = await self._rpc(
                src_gpu,
                TransferCmd(
                    self._next_cmd_id(),
                    "SEND_SHM",
                    {
                        "ctx_id": ctx_id,
                        "shm_name": shm_name,
                        "include_cfg_dup": include_cfg_dup,
                        "release_after_send": bool(release_src),
                    },
                ).to_wire(),
            )
            if s_res.get("status") != "ok":
                return s_res
            created = True
        finally:
            self._gpu_locks[src_gpu].release()

        await self._gpu_locks[dst_gpu].acquire(**dict(dst_lock_kw or {}))
        try:
            r_res = await self._rpc(
                dst_gpu,
                TransferCmd(
                    self._next_cmd_id(),
                    "RECV_SHM",
                    {"shm_name": shm_name, "new_ctx_id": new_ctx_id, "meta": s_res.get("meta", {})},
                ).to_wire(),
            )
            created = False
            if r_res.get("status") != "ok":
                self._unlink_shm(shm_name)
            return {
                **r_res,
                "bytes": int(s_res.get("bytes", 0)),
                "kv_transfer_ms": round(max(0.0, (time.perf_counter() - t0) * 1000.0), 2),
            }
        except BaseException:
            if created:
                self._unlink_shm(shm_name)
            raise
        finally:
            self._gpu_locks[dst_gpu].release()


# ==================== CrossfadeOrchestrator ====================


class CrossfadeOrchestrator:
    """Async cluster orchestrator bridging `WorkerFleet` and C++17 `ControlRouter` / `GpuWaitQueue`."""

    def __init__(
        self,
        config: ClusterConfig,
        fleet: WorkerFleet,
        *,
        topology: TopologySpec | None = None,
        think_time_fn: Callable[[str, int], float] | None = None,
    ) -> None:
        self.config = config
        self.fleet = fleet
        self.topology = topology or TopologySpec.a100_default(config.num_gpus, config.gpus_per_node)
        self.think_time_fn = think_time_fn

        self.router = ControlRouter(self.topology, config)
        self._gpu_locks: list[GpuLock] = []
        self._xfer_locks: list[asyncio.Lock] = []
        self._staging_sems: list[asyncio.Semaphore] = []
        self._shipper: StateShipper | None = None

        self._fut_lock = threading.Lock()
        self._pending: dict[str, tuple[int, asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]] = {}
        self._faulted_ranks: dict[int, str] = {}
        self._cmd_seq = 0
        self._started = False
        self._host_shmem_delta_gib = 0.0
        self._supports_stream: dict[int, bool] = {}

        n = config.num_gpus
        self._active_dit_ranks = [0] * n
        self._active_dit_height = [0] * n
        self._active_preemptions = [0] * n
        self._work_steals_total = 0
        # Structural model metadata populated from worker handshake snapshots (zero hardcoded model tables).
        self._gen_expert_bytes: int = 0
        self._num_dit_layers: int = 1
        self._min_ar_kv_bytes: int = 0
        # RFC 6298 (alpha=1/8) online estimators for non-preemptive AR sizing, AR TDM stretch & DiT step time.
        self._ar_ms_per_tok: float = 0.0
        self._ar_est_init: bool = False
        self._ar_step_a_ms: float = 0.0
        self._ar_step_a_init: bool = False
        self._ar_step_b_ms: float = 0.0
        self._ar_step_b_init: bool = False
        self._dit_ms_per_step_tok: float = 0.0
        self._dit_est_init: bool = False

    def _next_cmd_id(self) -> str:
        self._cmd_seq += 1
        return f"cf_{self._cmd_seq}"

    def _free_mem_for(self, gpu: int) -> int:
        try:
            return max(0, int(self.router.get_worker(gpu).kv_free_bytes))
        except Exception:
            return 0

    def _on_gpu_idle(self, idle_gpu: int) -> None:
        """Late-binding work-stealing trigger invoked when `idle_gpu` drains its queue."""
        if not self.config.enable_work_stealing or self.config.routing_mode != "dual_path":
            return
        if idle_gpu in self._faulted_ranks or self._active_preemptions[idle_gpu] > 0:
            return
        now_ms = time.perf_counter() * 1000.0
        cands: list[CfWorkStealCandC] = []
        owners: list[tuple[int, int, float]] = []  # (src_gpu, waiter_id, est_exec_ms)
        for g, lock in enumerate(self._gpu_locks):
            if g == idle_gpu:
                continue
            for cand, entry in lock.export_steal_candidates(now_ms):
                cands.append(cand)
                owners.append((g, entry.waiter_id, entry.est_exec_ms))
        if not cands:
            return
        chosen = self.router.select_work_steal(idle_gpu, now_ms, cands)
        if chosen < 0 or chosen >= len(owners):
            return
        src_gpu, wid, est_ms = owners[chosen]
        if self._gpu_locks[idle_gpu].claim_immediately(est_ms):
            if self._gpu_locks[src_gpu].pop_waiter_for_steal(wid, idle_gpu):
                self._work_steals_total += 1
                self.router.reassign_dit(src_gpu, idle_gpu, est_ms)
            else:
                self._gpu_locks[idle_gpu].release()

    def _init_async_primitives(self) -> None:
        for lk in self._gpu_locks:
            lk.close()
        n = self.config.num_gpus
        self._gpu_locks = [
            GpuLock(
                g,
                mode=self.config.queue_mode,
                free_mem_fn=self._free_mem_for,
                on_idle_cb=self._on_gpu_idle if self.config.enable_work_stealing else None,
            )
            for g in range(n)
        ]
        self._xfer_locks = [asyncio.Lock() for _ in range(n)]
        self._staging_sems = [asyncio.Semaphore(2) for _ in range(n)]
        self._shipper = StateShipper(
            rpc=self._rpc,
            gpu_locks=self._gpu_locks,
            xfer_locks=self._xfer_locks,
            staging_sems=self._staging_sems,
            topology=self.topology,
            supports_stream_fn=lambda s, d: bool(self._supports_stream.get(s) and self._supports_stream.get(d)),
            next_cmd_id=self._next_cmd_id,
            cptg_arch=self.config.resolved_arch,
            on_fault=self._on_fault,
            on_p2p_begin=self.router.begin_p2p,
            on_p2p_end=self.router.end_p2p,
        )

    def _on_ack(self, msg: dict[str, Any]) -> None:
        cid = msg.get("cmd_id")
        if cid is None:
            return
        with self._fut_lock:
            entry = self._pending.pop(str(cid), None)
        if entry is not None and not entry[1].is_closed():
            entry[1].call_soon_threadsafe(lambda f=entry[2], m=msg: None if f.done() else f.set_result(m))

    def _on_fault(self, ranks: list[int], reason: str) -> None:
        dead = {int(r) for r in ranks}
        victims: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]] = []
        with self._fut_lock:
            for r in dead:
                self._faulted_ranks[r] = str(reason)
            for k, (rk, lp, fut) in list(self._pending.items()):
                if rk in dead:
                    self._pending.pop(k, None)
                    victims.append((lp, fut))
        err = {"status": "error", "error": str(reason)}
        for lp, fut in victims:
            if not lp.is_closed():
                lp.call_soon_threadsafe(lambda f=fut, m=err: None if f.done() else f.set_result(m))

    def _sync_telemetry(self, rank: int, msg: Mapping[str, Any]) -> None:
        alpha = float(msg["resident_alpha"]) if "resident_alpha" in msg else None
        kv_free = int(msg["kv_free_bytes"]) if "kv_free_bytes" in msg else None
        t_seq = int(msg["telemetry_seq"]) if "telemetry_seq" in msg else None
        if alpha is not None or kv_free is not None:
            self.router.update_worker(rank, expert_alpha=alpha, kv_free_bytes=kv_free, telemetry_seq=t_seq)

    async def _rpc(self, rank: int, payload: dict[str, Any], *, timeout_s: float = 600.0) -> dict[str, Any]:
        with self._fut_lock:
            if rank in self._faulted_ranks:
                return {"status": "error", "error": self._faulted_ranks[rank]}
        cid = str(payload.get("cmd_id") or self._next_cmd_id())
        payload["cmd_id"] = cid
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        with self._fut_lock:
            self._pending[cid] = (int(rank), loop, fut)
        try:
            self.fleet.send(int(rank), payload)
            res = await asyncio.wait_for(fut, timeout=timeout_s)
            self._sync_telemetry(int(rank), res)
            return res
        except asyncio.TimeoutError:
            with self._fut_lock:
                self._pending.pop(cid, None)
            return {"status": "error", "error": f"RPC timeout on rank {rank} op={payload.get('op')}"}
        except BaseException:
            with self._fut_lock:
                self._pending.pop(cid, None)
            raise

    def start(self) -> dict[str, Any]:
        """Start the underlying `WorkerFleet` and seed `ControlRouter` worker states."""
        ready = self.fleet.start(self._on_ack, self._on_fault)
        self._host_shmem_delta_gib = float(ready.get("host_shmem_delta_gib", 0.0))
        workers = ready.get("workers") or {}
        n = self.config.num_gpus
        default_free = 22 * GIB if self.config.vmm.use_vmm else 10 * GIB
        roles = [self.config.role_of(r) for r in range(n)]
        alphas = [float((workers.get(r) or {}).get("resident_alpha", self.config.initial_alphas_map.get(r, 1.0))) for r in range(n)]
        kv_frees = [int((workers.get(r) or {}).get("kv_free_bytes", default_free)) for r in range(n)]
        self._supports_stream = {r: bool((workers.get(r) or {}).get("supports_stream_transfer", False)) for r in range(n)}
        self._gen_expert_bytes = 0
        self._num_dit_layers = 1
        self._min_ar_kv_bytes = 0
        for r in range(n):
            info = workers.get(r) or {}
            if self._gen_expert_bytes <= 0 and int(info.get("gen_expert_bytes", 0)) > 0:
                self._gen_expert_bytes = int(info["gen_expert_bytes"])
            if self._num_dit_layers <= 1 and int(info.get("num_dit_layers", 0)) > 0:
                self._num_dit_layers = int(info["num_dit_layers"])
            if self._min_ar_kv_bytes <= 0 and int(info.get("min_ar_kv_bytes", 0)) > 0:
                self._min_ar_kv_bytes = int(info["min_ar_kv_bytes"])
        self.router.init_workers(roles, alphas, kv_frees)
        self._init_async_primitives()
        self._started = True
        return ready

    def shutdown(self) -> None:
        for lk in self._gpu_locks:
            lk.close()
        self._gpu_locks.clear()
        self.router.close()
        if self._started:
            self.fleet.shutdown()
            self._started = False

    def _gpu_busy_vec(self) -> list[int]:
        return [1 if (lk.locked() or g in self._faulted_ranks) else 0 for g, lk in enumerate(self._gpu_locks)]

    def _queue_wait_vec(self) -> list[float]:
        now_ms = time.perf_counter() * 1000.0
        return [lk.estimated_wait_ms(now_ms) for lk in self._gpu_locks]

    @staticmethod
    def _dit_query_tokens(turn: TurnSpec) -> int:
        return max(1, max(1, int(turn.height) // 16) * max(1, int(turn.width) // 16))

    def _est_dit_ms(self, turn: TurnSpec) -> tuple[float, float]:
        if not self._dit_est_init:
            return 0.0, 0.0
        n_q = self._dit_query_tokens(turn)
        step_ms = self._dit_ms_per_step_tok * float(n_q)
        return step_ms, step_ms * float(max(1, int(turn.dit_steps)))

    def _record_dit_turn_sample(self, turn: TurnSpec, dit_res: Mapping[str, Any]) -> None:
        total_ms = float(dit_res.get("dit_ms", 0.0))
        h2d_ms = float(dit_res.get("h2d_weight_ms", 0.0))
        vae_ms = float(dit_res.get("vae_ms", 0.0))
        pre_ms = float(dit_res.get("preempt_yield_ms", 0.0))
        pure_ms = max(0.0, total_ms - h2d_ms - vae_ms - pre_ms)
        if pure_ms <= 0.0:
            return
        steps = max(1, int(turn.dit_steps))
        n_q = self._dit_query_tokens(turn)
        rate = pure_ms / float(steps * n_q)
        if not self._dit_est_init:
            self._dit_ms_per_step_tok = rate
            self._dit_est_init = True
        else:
            self._dit_ms_per_step_tok = max(0.0, 0.875 * self._dit_ms_per_step_tok + 0.125 * rate)

    def _est_ar_exec_ms(self, turn: TurnSpec) -> float:
        return self._ar_ms_per_tok * max(1, int(turn.max_ar_tokens)) if self._ar_est_init else 0.0

    def _record_ar_turn_sample(self, ar_res: dict[str, Any]) -> None:
        tpots = [float(x) for x in (ar_res.get("tpots_ms") or ())]
        obs_ms = max(0.0, float(ar_res.get("ttft_ms", 0.0)) + sum(tpots))
        if obs_ms > 0.0:
            rate = obs_ms / float(max(1, len(tpots) + 1))
            if not self._ar_est_init:
                self._ar_ms_per_tok = rate
                self._ar_est_init = True
            else:
                self._ar_ms_per_tok = max(0.0, 0.875 * self._ar_ms_per_tok + 0.125 * rate)

        # Feed AR roofline parameters (a, b, D_ar) to ClusterRouter for physical TDM colocation stretch.
        if "ar_a_ms" in ar_res and float(ar_res["ar_a_ms"]) > 0.0:
            obs_a = float(ar_res["ar_a_ms"])
            if not self._ar_step_a_init:
                self._ar_step_a_ms = obs_a
                self._ar_step_a_init = True
            else:
                self._ar_step_a_ms = max(0.0, 0.875 * self._ar_step_a_ms + 0.125 * obs_a)
            obs_b = max(0.0, float(ar_res.get("ar_b_ms", 0.0)))
            if obs_b > 0.0:
                if not self._ar_step_b_init:
                    self._ar_step_b_ms = obs_b
                    self._ar_step_b_init = True
                else:
                    self._ar_step_b_ms = max(0.0, 0.875 * self._ar_step_b_ms + 0.125 * obs_b)
        elif tpots:
            mean_tpot = sum(tpots) / float(len(tpots))
            if mean_tpot > 0.0:
                bw = max(1, int(ar_res.get("batch_width", 1)))
                if bw == 1:
                    if not self._ar_step_a_init:
                        self._ar_step_a_ms = mean_tpot
                        self._ar_step_a_init = True
                    else:
                        self._ar_step_a_ms = max(0.0, 0.875 * self._ar_step_a_ms + 0.125 * mean_tpot)
                elif self._ar_step_a_init:
                    obs_b = max(0.0, (mean_tpot - self._ar_step_a_ms) / float(bw - 1))
                    if not self._ar_step_b_init:
                        self._ar_step_b_ms = obs_b
                        self._ar_step_b_init = True
                    else:
                        self._ar_step_b_ms = max(0.0, 0.875 * self._ar_step_b_ms + 0.125 * obs_b)

        if self._ar_step_a_init:
            self.router.set_ar_tdm(self._ar_step_a_ms, self._ar_step_b_ms, float(self.config.preempt.tpot_slo_ms))

    def _ar_turn_slos_ms(self, turn: TurnSpec) -> tuple[float, float, float]:
        ttft_slo = float(turn.ar_ttft_slo_ms) if turn.ar_ttft_slo_ms > 0.0 else float(self.config.preempt.ttft_slo_ms)
        tpot_slo = float(self.config.preempt.tpot_slo_ms)
        total_slo = ttft_slo + float(max(0, int(turn.max_ar_tokens) - 1)) * tpot_slo
        return ttft_slo, tpot_slo, total_slo

    def _dit_turn_slo_ms(self, turn: TurnSpec, est_dit_ms: float) -> float:
        if turn.dit_slo_ms > 0.0:
            return float(turn.dit_slo_ms)
        if est_dit_ms > 0.0:
            return max(1.0, float(self.config.dit_slo_multiplier)) * float(est_dit_ms)
        return 0.0

    async def _run_ar_turn(
        self,
        gpu: int,
        ctx_id: str,
        turn: TurnSpec,
        *,
        prepare_for_dit: bool,
        use_preempt: bool,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        est_mem_bytes: int = 0,
    ) -> tuple[dict[str, Any], float, bool]:
        """Execute one AR turn, using `preempt_q` when colocated with an active DiT."""
        t_q0 = time.perf_counter()
        ttft_slo, tpot_slo, ar_turn_slo = self._ar_turn_slos_ms(turn)
        if use_preempt:
            self._active_preemptions[gpu] += 1
            self.router.set_colocated_ar(gpu, self._active_preemptions[gpu])
            try:
                res = await self._rpc(
                    gpu,
                    ArCmd(
                        cmd_id=self._next_cmd_id(),
                        ctx_id=ctx_id,
                        prompt=turn.prompt,
                        image_paths=turn.image_paths,
                        use_prev_image=turn.use_prev_image,
                        max_ar_tokens=turn.max_ar_tokens,
                        prepare_for_dit=prepare_for_dit,
                        tpot_slo_ms=tpot_slo,
                        ttft_slo_ms=ttft_slo,
                        preemptive=True,
                    ).to_wire(),
                )
            finally:
                self._active_preemptions[gpu] = max(0, self._active_preemptions[gpu] - 1)
                self.router.set_colocated_ar(gpu, self._active_preemptions[gpu])
            if res.get("status") == "ok":
                self._record_ar_turn_sample(res)
            return res, 0.0, True

        now_ms = t_q0 * 1000.0
        await self._gpu_locks[gpu].acquire(
            est_mem_bytes=est_mem_bytes,
            est_exec_ms=self._est_ar_exec_ms(turn),
            slo_deadline_ms=now_ms + ar_turn_slo,
            op_priority=0,
            session_slo_intact=session_slo_intact,
            completed_turns=completed_turns,
        )
        q_ms = max(0.0, (time.perf_counter() - t_q0) * 1000.0)
        try:
            res = await self._rpc(
                gpu,
                ArCmd(
                    cmd_id=self._next_cmd_id(),
                    ctx_id=ctx_id,
                    prompt=turn.prompt,
                    image_paths=turn.image_paths,
                    use_prev_image=turn.use_prev_image,
                    max_ar_tokens=turn.max_ar_tokens,
                    prepare_for_dit=prepare_for_dit,
                    tpot_slo_ms=tpot_slo,
                    ttft_slo_ms=ttft_slo,
                    preemptive=False,
                ).to_wire(),
            )
            if res.get("status") == "ok":
                self._record_ar_turn_sample(res)
            return res, q_ms, False
        finally:
            self._gpu_locks[gpu].release()

    async def execute_session(self, session: SessionSpec, *, save_dir: str = "") -> SessionResult:
        """Execute all turns of `session`, returning a complete `SessionResult`."""
        t_sess0 = time.perf_counter()
        result = SessionResult(
            session_id=session.session_id,
            quadrant=session.quadrant,
            status="ok",
            e2e_ms=0.0,
            arrival_offset_s=float(session.arrival_offset_s),
            phase_label=session.phase_label,
        )
        if not session.turns:
            return result

        first_plan = session.turns[0].modality_plan
        is_first_ar = first_plan in ("ar_only", "cot_then_dit")
        cur_gpu = self.router.select_initial_gpu(
            modality=first_plan,
            arch=self.config.resolved_arch,
            preemptive=self.config.preempt.enabled and is_first_ar,
            max_preemptions_per_gpu=int(self.config.preempt.max_ar_batch_size or 16),
            gpu_busy=self._gpu_busy_vec(),
            active_dit_ranks=self._active_dit_ranks,
            active_preemptions=self._active_preemptions,
            active_dit_height=self._active_dit_height,
            feasible_queue_wait_ms=self._queue_wait_vec(),
            min_kv_bytes=self._min_ar_kv_bytes,
        )
        ctx_id = f"{session.session_id}_g{cur_gpu}"
        kv_bytes = 0
        bridge_bytes = 0
        has_src_ctx = False
        session_slo_intact = True

        try:
            for idx, turn in enumerate(session.turns):
                if idx > 0 and self.think_time_fn is not None:
                    think_s = max(0.0, float(self.think_time_fn(session.session_id, idx)))
                    if think_s > 0.0:
                        if has_src_ctx:
                            self.fleet.send(
                                cur_gpu,
                                ReleaseCmd(self._next_cmd_id(), "MARK_THINKING", ctx_id=ctx_id, expect_ack=False).to_wire(),
                            )
                        t_th0 = time.perf_counter()
                        await asyncio.sleep(think_s)
                        result.think_time_ms += (time.perf_counter() - t_th0) * 1000.0

                plan = turn.modality_plan
                tm = TurnMetrics(
                    turn_idx=turn.turn_idx,
                    modality_plan=plan,
                    height=turn.height,
                    dit_steps=turn.dit_steps,
                    has_image=bool(turn.image_paths or turn.use_prev_image),
                    num_images=len(turn.image_paths) + (1 if turn.use_prev_image else 0),
                )

                # Step 1: AR / CoT phase if required.
                if plan in ("ar_only", "cot_then_dit"):
                    can_preempt = self.config.preempt.enabled and self._active_dit_ranks[cur_gpu] > 0
                    ar_res, q_ms, was_preempt = await self._run_ar_turn(
                        cur_gpu,
                        ctx_id,
                        turn,
                        prepare_for_dit=(plan == "cot_then_dit"),
                        use_preempt=can_preempt,
                        session_slo_intact=session_slo_intact,
                        completed_turns=idx,
                        est_mem_bytes=kv_bytes if has_src_ctx else 0,
                    )
                    if ar_res.get("status") == "oom" and result.oom_retries < self.config.max_oom_retries:
                        result.oom_retries += 1
                        cur_gpu = self.router.select_oom_retry(
                            cur_gpu, self._gpu_busy_vec(), min_kv_bytes=self._min_ar_kv_bytes
                        )
                        ctx_id = f"{session.session_id}_g{cur_gpu}_r{result.oom_retries}"
                        ar_res, q_ms2, was_preempt = await self._run_ar_turn(
                            cur_gpu,
                            ctx_id,
                            turn,
                            prepare_for_dit=(plan == "cot_then_dit"),
                            use_preempt=False,
                            session_slo_intact=session_slo_intact,
                            completed_turns=idx,
                            est_mem_bytes=0,
                        )
                        q_ms += q_ms2
                    if ar_res.get("status") != "ok":
                        result.status = "oom" if ar_res.get("status") == "oom" else "error"
                        result.error = str(ar_res.get("error", "ar_failed"))
                        tm.status = result.status
                        result.turns.append(tm)
                        break

                    tm.queue_ms += q_ms
                    tm.ar_ttft_ms = round(q_ms + float(ar_res.get("ttft_ms", 0.0)), 2)
                    tm.ar_tpots_ms = [float(x) for x in (ar_res.get("tpots_ms") or ())]
                    ar_ttft_slo, ar_tpot_slo, _ = self._ar_turn_slos_ms(turn)
                    if tm.ar_ttft_ms > ar_ttft_slo or (tm.ar_tpots_ms and max(tm.ar_tpots_ms) > ar_tpot_slo):
                        session_slo_intact = False
                    kv_bytes = int(ar_res.get("kv_bytes", kv_bytes))
                    bridge_bytes = int(ar_res.get("bridge_bytes", bridge_bytes))
                    tm.kv_bytes = kv_bytes
                    has_src_ctx = True
                    if ar_res.get("text"):
                        result.ar_texts.append(str(ar_res["text"]))
                    if was_preempt:
                        result.preempted_ar_turns += 1
                    result.ar_batch_widths.append(int(ar_res.get("batch_width", 1)))
                    result.total_yields += int(ar_res.get("yields", 0))

                # Step 2: DiT phase if required.
                if plan in ("cot_then_dit", "dit_edit", "dit_t2i"):
                    tm.image_res = max(turn.height, turn.width)
                    step_ms, est_dit_ms = self._est_dit_ms(turn)
                    req_c = CfRouteRequestC(
                        src_gpu=cur_gpu,
                        arch=CPTG_ARCH_IDS.get(self.config.resolved_arch, 0),
                        model_family=MODEL_FAMILY_IDS.get(self.config.model_family, 0),
                        kv_bytes=kv_bytes if has_src_ctx else 0,
                        bridge_bytes=bridge_bytes if has_src_ctx else 0,
                        gen_expert_bytes=self._gen_expert_bytes,
                        dit_step1_ms=step_ms,
                        dit_total_steps=max(1, int(turn.dit_steps)),
                        num_layers=self._num_dit_layers,
                        resolution=max(turn.height, turn.width),
                        est_dit_ms=est_dit_ms,
                        now_ms=time.perf_counter() * 1000.0,
                        src_hold_credit_ms=0.0,
                        src_lock_held=0,
                    )
                    dec = self.router.plan_transition(
                        req_c, gpu_busy=self._gpu_busy_vec(), feasible_queue_wait_ms=self._queue_wait_vec()
                    )
                    dst_gpu = dec.dst_gpu
                    queue_reserved_gpu = dst_gpu
                    kv_reserved_gpu = dst_gpu
                    locked_gpu: int | None = None
                    dit_q_ms = 0.0
                    dit_ship_ms = 0.0
                    try:
                        if dec.path == "state_ship" and dst_gpu != cur_gpu:
                            new_ctx_id = f"{session.session_id}_t{idx}_g{dst_gpu}"
                            if not has_src_ctx:
                                # Stateless Turn-0 T2I relocation: no context exists on `cur_gpu` yet.
                                cur_gpu, ctx_id = dst_gpu, new_ctx_id
                            else:
                                assert self._shipper is not None
                                t_sh0 = time.perf_counter()
                                if dec.ship_mode == "shm_static":
                                    ship_res = await self._shipper.ship_shm(
                                        cur_gpu, dst_gpu, ctx_id, new_ctx_id, release_src=True
                                    )
                                else:
                                    async with self._shipper.ship_nccl(
                                        cur_gpu,
                                        dst_gpu,
                                        ctx_id,
                                        new_ctx_id,
                                        est_state_bytes=max(kv_bytes, bridge_bytes),
                                        release_src=True,
                                    ) as ship_res:
                                        pass
                                if ship_res.get("status") != "ok":
                                    result.status = "oom" if ship_res.get("status") == "oom" else "error"
                                    result.error = str(ship_res.get("error", "state_ship_failed"))
                                    tm.status = result.status
                                    result.turns.append(tm)
                                    break
                                sh_wall_ms = max(
                                    float(ship_res.get("kv_transfer_ms", 0.0)),
                                    (time.perf_counter() - t_sh0) * 1000.0,
                                )
                                tm.shipped = True
                                tm.kv_transfer_ms += sh_wall_ms
                                dit_ship_ms += sh_wall_ms
                                result.path_a_ships += 1
                                if dec.hop_tier == 3:
                                    result.cross_node_ships += 1
                                result.ship_bytes_list.append(int(ship_res.get("bytes", 0)))
                                result.ship_ms_list.append(float(ship_res.get("ship_ms", 0.0)))
                                cur_gpu, ctx_id = dst_gpu, new_ctx_id
                        else:
                            tm.morphed = True
                            result.path_b_morphs += 1
                            if self.router.get_worker(cur_gpu).expert_alpha >= 0.99:
                                result.path_b_local_hot += 1
                            else:
                                result.path_b_weight_morphs += 1

                        # Acquire GPU lock (may be stolen onto an idle peer via late-binding work-stealing).
                        t_dq0 = time.perf_counter()
                        dit_slo_ms = self._dit_turn_slo_ms(turn, est_dit_ms)
                        dit_deadline_ms = (t_dq0 * 1000.0 + dit_slo_ms) if dit_slo_ms > 0.0 else 0.0
                        steal_meta = {
                            "stealable": self.config.enable_work_stealing and self.config.routing_mode == "dual_path",
                            "origin_gpu": cur_gpu,
                            "state_bytes": max(kv_bytes, bridge_bytes) if has_src_ctx else 0,
                            "gen_expert_bytes": self._gen_expert_bytes,
                            "dit_step1_ms": step_ms,
                            "num_layers": self._num_dit_layers,
                            "resolution": max(turn.height, turn.width),
                            "arch": self.config.resolved_arch,
                            "model_family": self.config.model_family,
                        }
                        exec_gpu = await self._gpu_locks[cur_gpu].acquire(
                            est_mem_bytes=max(kv_bytes, bridge_bytes) if has_src_ctx else 0,
                            est_exec_ms=est_dit_ms,
                            slo_deadline_ms=dit_deadline_ms,
                            op_priority=1,
                            session_slo_intact=session_slo_intact,
                            completed_turns=idx,
                            steal_meta=steal_meta,
                        )
                        locked_gpu = exec_gpu
                        dq_ms = max(0.0, (time.perf_counter() - t_dq0) * 1000.0)
                        tm.queue_ms += dq_ms
                        dit_q_ms += dq_ms

                        # If late-binding work-stealing redirected us to `exec_gpu`, update reservation & ship state.
                        if exec_gpu != cur_gpu:
                            queue_reserved_gpu = exec_gpu
                            new_ctx_id = f"{session.session_id}_ws{idx}_g{exec_gpu}"
                            if not has_src_ctx:
                                cur_gpu, ctx_id = exec_gpu, new_ctx_id
                            else:
                                assert self._shipper is not None
                                # Transfer ownership of `exec_gpu` lock to `ship_nccl` BEFORE entry so
                                # any exception before `yield` releases `exec_gpu` (never `cur_gpu`).
                                locked_gpu = None
                                t_ws0 = time.perf_counter()
                                async with self._shipper.ship_nccl(
                                    cur_gpu,
                                    exec_gpu,
                                    ctx_id,
                                    new_ctx_id,
                                    est_state_bytes=max(kv_bytes, bridge_bytes),
                                    release_src=True,
                                    dst_lock_held=True,
                                ) as ship_res:
                                    if ship_res.get("status") != "ok":
                                        result.status = "oom" if ship_res.get("status") == "oom" else "error"
                                        result.error = str(ship_res.get("error", "work_steal_ship_failed"))
                                        tm.status = result.status
                                        result.turns.append(tm)
                                        break
                                    ws_wall_ms = max(
                                        float(ship_res.get("kv_transfer_ms", 0.0)),
                                        (time.perf_counter() - t_ws0) * 1000.0,
                                    )
                                    tm.shipped = True
                                    tm.kv_transfer_ms += ws_wall_ms
                                    dit_ship_ms += ws_wall_ms
                                    result.path_a_ships += 1
                                    cur_gpu, ctx_id = exec_gpu, new_ctx_id
                                t_dq1 = time.perf_counter()
                                await self._gpu_locks[cur_gpu].acquire(
                                    est_mem_bytes=max(kv_bytes, bridge_bytes) if has_src_ctx else 0,
                                    est_exec_ms=est_dit_ms,
                                    slo_deadline_ms=dit_deadline_ms,
                                    op_priority=1,
                                    session_slo_intact=session_slo_intact,
                                    completed_turns=idx,
                                )
                                locked_gpu = cur_gpu
                                dq_ms2 = max(0.0, (time.perf_counter() - t_dq1) * 1000.0)
                                tm.queue_ms += dq_ms2
                                dit_q_ms += dq_ms2

                        save_path = f"{save_dir}/{session.session_id}_t{idx}.png" if save_dir else ""
                        is_last_turn = idx == len(session.turns) - 1
                        self._active_dit_ranks[cur_gpu] += 1
                        self._active_dit_height[cur_gpu] = max(turn.height, turn.width)
                        self.router.set_active_dit(cur_gpu, max(turn.height, turn.width), est_dit_ms)
                        morph_h2d_active = float(self.router.get_worker(cur_gpu).expert_alpha) < 0.999
                        if morph_h2d_active:
                            self.router.begin_h2d(cur_gpu)
                        try:
                            dit_res = await self._rpc(
                                cur_gpu,
                                DitCmd(
                                    cmd_id=self._next_cmd_id(),
                                    ctx_id=ctx_id,
                                    prompt=turn.prompt,
                                    height=turn.height,
                                    width=turn.width,
                                    dit_steps=turn.dit_steps,
                                    image_paths=turn.image_paths,
                                    use_prev_image=turn.use_prev_image,
                                    release_after_dit=is_last_turn,
                                    save_image_path=save_path,
                                    est_dit_ms=est_dit_ms,
                                ).to_wire(),
                            )
                        finally:
                            if morph_h2d_active:
                                self.router.end_h2d(cur_gpu)
                            self._active_dit_ranks[cur_gpu] = max(0, self._active_dit_ranks[cur_gpu] - 1)
                            if self._active_dit_ranks[cur_gpu] == 0:
                                self._active_dit_height[cur_gpu] = 0
                                self.router.set_active_dit(cur_gpu, 0, 0.0)

                        if dit_res.get("status") != "ok":
                            result.status = "oom" if dit_res.get("status") == "oom" else "error"
                            result.error = str(dit_res.get("error", "dit_failed"))
                            tm.status = result.status
                            result.turns.append(tm)
                            break

                        has_src_ctx = not is_last_turn
                        self._record_dit_turn_sample(turn, dit_res)
                        missing_frac = float(dit_res.get("missing_frac", 0.0))
                        if missing_frac > 1e-4 and "map_ms" in dit_res:
                            self.router.record_map(float(dit_res["map_ms"]), missing_frac)
                        tm.dit_ms = round(dit_q_ms + dit_ship_ms + float(dit_res.get("dit_ms", 0.0)), 2)
                        if dit_slo_ms > 0.0 and tm.dit_ms > dit_slo_ms:
                            session_slo_intact = False
                        tm.h2d_weight_ms = float(dit_res.get("h2d_weight_ms", 0.0))
                        tm.vae_ms = float(dit_res.get("vae_ms", 0.0))
                        tm.preempt_yield_ms = float(dit_res.get("preempt_yield_ms", 0.0))
                        kv_bytes = int(dit_res.get("kv_bytes", kv_bytes))
                        tm.kv_bytes = kv_bytes
                        result.total_yields += int(dit_res.get("yields", 0))
                        if dit_res.get("image_path"):
                            result.image_paths_out.append(str(dit_res["image_path"]))
                    finally:
                        if locked_gpu is not None:
                            self._gpu_locks[locked_gpu].release()
                        self.router.release_queue(queue_reserved_gpu, est_dit_ms)
                        if dec.reserved_kv_bytes > 0:
                            self.router.release_kv(kv_reserved_gpu, dec.reserved_kv_bytes)

                result.turns.append(tm)
        finally:
            try:
                self.fleet.send(
                    cur_gpu,
                    ReleaseCmd(self._next_cmd_id(), "RELEASE_CTX", ctx_id=ctx_id, expect_ack=False).to_wire(),
                )
            except Exception:
                pass

        result.e2e_ms = round((time.perf_counter() - t_sess0) * 1000.0, 2)
        result.active_jct_ms = round(max(0.0, result.e2e_ms - result.think_time_ms), 2)
        result.resident_alpha_sample = float(self.router.get_worker(cur_gpu).expert_alpha)
        return result

    async def run_sessions(
        self,
        sessions: Sequence[SessionSpec],
        *,
        save_dir: str = "",
        respect_arrivals: bool = True,
    ) -> tuple[list[SessionResult], dict[str, Any]]:
        """Dispatch `sessions` at their arrival offsets and gather outcomes + cluster stats."""
        t0 = time.perf_counter()

        async def _launch(sess: SessionSpec) -> SessionResult:
            if respect_arrivals and sess.arrival_offset_s > 0.0:
                delay = float(sess.arrival_offset_s) - (time.perf_counter() - t0)
                if delay > 0.0:
                    await asyncio.sleep(delay)
            res = await self.execute_session(sess, save_dir=save_dir)
            res.completed_offset_s = round(time.perf_counter() - t0, 4)
            return res

        outcomes = list(await asyncio.gather(*(_launch(s) for s in sessions)))
        wall_s = max(1e-6, time.perf_counter() - t0)
        worker_stats = await asyncio.gather(
            *(self._rpc(g, {"channel": CHANNEL_MAIN, "op": "GET_STATS"}) for g in range(self.config.num_gpus)),
            return_exceptions=True,
        )
        queue_stats = {
            "dispatches_total": sum(lk.stats()["dispatches_total"] for lk in self._gpu_locks),
            "reorders_total": sum(lk.stats()["reorders_total"] for lk in self._gpu_locks),
            "memory_bypasses_total": sum(lk.stats()["memory_bypasses_total"] for lk in self._gpu_locks),
            "starvation_promotions_total": sum(lk.stats()["starvation_promotions_total"] for lk in self._gpu_locks),
        }
        meta = {
            "wall_seconds": round(wall_s, 3),
            "host_shmem_delta_gib": self._host_shmem_delta_gib,
            "work_steals_total": self._work_steals_total,
            "queue_stats": queue_stats,
            "worker_stats": [dict(ws) if isinstance(ws, Mapping) else {"error": str(ws)} for ws in worker_stats],
            "sample_errors": [f"{o.session_id}:{o.status}:{o.error}" for o in outcomes if o.status != "ok"][:10],
        }
        return outcomes, meta
