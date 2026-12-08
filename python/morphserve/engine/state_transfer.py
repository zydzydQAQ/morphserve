"""Model-agnostic cross-GPU KV/bridge state shipping (`ClusterStateShipper`: chunked streaming NCCL, compact packed NCCL, SHM)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from multiprocessing import shared_memory
import os
import time
from typing import Any

from morphserve.router import ClusterTopologyProfile, default_operator_profile

from .gpu_scheduler import MemorySlackGpuLock

MIB = 1024**2


class ClusterStateShipper:
    """Orchestrates decoupled cross-GPU state transfers with AB-BA deadlock-free lock ordering and OOM cleanup."""

    def __init__(
        self,
        *,
        rpc: Callable[[int, dict[str, Any]], Awaitable[dict[str, Any]]],
        acquire_exclusive_gpu: Callable[..., Awaitable[None]],
        gpu_locks: Sequence[MemorySlackGpuLock] | Callable[[], Sequence[MemorySlackGpuLock]],
        xfer_locks: Sequence[asyncio.Lock] | Callable[[], Sequence[asyncio.Lock]],
        staging_sems: Sequence[asyncio.Semaphore] | Callable[[], Sequence[asyncio.Semaphore]],
        compact_staging_sems: Sequence[asyncio.Semaphore] | Callable[[], Sequence[asyncio.Semaphore]] | None = None,
        await_bg_release_ctx: Callable[[int, str], Awaitable[None]],
        schedule_bg_release_ctx: Callable[[int, str], None],
        schedule_bg_unpin_stream_ctx: Callable[..., None] | None = None,
        supports_stream_transfer_fn: Callable[[int, int], bool] | None = None,
        inflight_ar_on_gpu: Mapping[int, int] | Callable[[], Mapping[int, int]] | None = None,
        topo: ClusterTopologyProfile | Callable[[], ClusterTopologyProfile | None] | None = None,
        next_cmd_id: Callable[[], str] | None = None,
        cptg_architecture: str = "tight_mot",
        routing_mode: str = "dual_path",
        stream_threshold_bytes: int = 64 * MIB,
        stream_chunk_bytes: int = 64 * MIB,
        on_rank_fault: Callable[[list[int], str], None] | None = None,
        peer_settle_timeout_s: float = 10.0,
    ) -> None:
        self._rpc = rpc
        self._acquire_exclusive_gpu = acquire_exclusive_gpu
        self._gpu_locks = gpu_locks
        self._xfer_locks = xfer_locks
        self._staging_sems = staging_sems
        self._compact_staging_sems = compact_staging_sems if compact_staging_sems is not None else staging_sems
        self._await_bg_release_ctx = await_bg_release_ctx
        self._schedule_bg_release_ctx = schedule_bg_release_ctx
        self._schedule_bg_unpin_stream_ctx = schedule_bg_unpin_stream_ctx
        self._supports_stream_transfer_fn = supports_stream_transfer_fn or (lambda _s, _d: False)
        self._inflight_ar_on_gpu = inflight_ar_on_gpu
        self._topo = topo
        self._local_shm_seq = 0
        self._next_cmd_id = next_cmd_id or self._default_next_cmd_id
        self.cptg_architecture = str(cptg_architecture)
        self.routing_mode = str(routing_mode)
        self.stream_threshold_bytes = int(stream_threshold_bytes)
        self.stream_chunk_bytes = int(stream_chunk_bytes)
        self._on_rank_fault = on_rank_fault
        self._peer_settle_timeout_s = max(0.05, float(peer_settle_timeout_s))

    def _default_next_cmd_id(self) -> str:
        self._local_shm_seq += 1
        return f"ship_{self._local_shm_seq}"

    def _get_gpu_locks(self) -> Sequence[MemorySlackGpuLock]:
        return self._gpu_locks() if callable(self._gpu_locks) else self._gpu_locks

    def _get_xfer_locks(self) -> Sequence[asyncio.Lock]:
        return self._xfer_locks() if callable(self._xfer_locks) else self._xfer_locks

    def _get_staging_sems(self) -> Sequence[asyncio.Semaphore]:
        return self._staging_sems() if callable(self._staging_sems) else self._staging_sems

    def _get_compact_staging_sems(self) -> Sequence[asyncio.Semaphore]:
        return self._compact_staging_sems() if callable(self._compact_staging_sems) else self._compact_staging_sems

    def _inflight_ar_count(self, gpu: int) -> int:
        if self._inflight_ar_on_gpu is None:
            return 0
        mapping = self._inflight_ar_on_gpu() if callable(self._inflight_ar_on_gpu) else self._inflight_ar_on_gpu
        return int(mapping.get(gpu, 0))

    def _get_topo(self) -> ClusterTopologyProfile | None:
        return self._topo() if callable(self._topo) else self._topo

    @staticmethod
    def _unlink_shm_best_effort(shm_name: str) -> None:
        try:
            shm = shared_memory.SharedMemory(name=shm_name, create=False)
        except (FileNotFoundError, OSError):
            return
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except (FileNotFoundError, OSError):
            pass

    async def _run_paired_nccl_rpcs(
        self,
        *,
        src_gpu: int,
        dst_gpu: int,
        send_payload: dict[str, Any],
        recv_payload: dict[str, Any],
        settle_state: dict[str, bool],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run paired send/recv NCCL RPCs with bounded peer settle so cleanup never frees in-use buffers."""
        settle_state["send_settled"] = False
        settle_state["recv_settled"] = False
        send_task = asyncio.create_task(self._rpc(src_gpu, send_payload))
        recv_task = asyncio.create_task(self._rpc(dst_gpu, recv_payload))
        try:
            _done, pending = await asyncio.wait(
                {send_task, recv_task},
                return_when=asyncio.FIRST_EXCEPTION,
            )
            if pending:
                _done2, still_pending = await asyncio.wait(pending, timeout=self._peer_settle_timeout_s)
                if still_pending:
                    hung_ranks: list[int] = []
                    for task in still_pending:
                        if task is send_task:
                            hung_ranks.append(int(src_gpu))
                        elif task is recv_task:
                            hung_ranks.append(int(dst_gpu))
                        task.cancel()
                    await asyncio.gather(*still_pending, return_exceptions=True)
                    if hung_ranks and self._on_rank_fault is not None:
                        self._on_rank_fault(
                            hung_ranks,
                            f"paired NCCL transfer {src_gpu}->{dst_gpu} peer did not settle within {self._peer_settle_timeout_s:.2f}s",
                        )
        except BaseException:
            # Outer cancellation: cancel unsettled tasks without claiming remote worker settled.
            if send_task.done() and not send_task.cancelled():
                settle_state["send_settled"] = True
            else:
                send_task.cancel()
            if recv_task.done() and not recv_task.cancelled():
                settle_state["recv_settled"] = True
            else:
                recv_task.cancel()
            await asyncio.gather(send_task, recv_task, return_exceptions=True)
            raise

        results = await asyncio.gather(send_task, recv_task, return_exceptions=True)
        send_out, recv_out = results[0], results[1]
        settle_state["send_settled"] = not send_task.cancelled()
        settle_state["recv_settled"] = not recv_task.cancelled()
        if isinstance(send_out, BaseException):
            raise send_out
        if isinstance(recv_out, BaseException):
            raise recv_out
        return send_out, recv_out

    @asynccontextmanager
    async def nccl_transfer_guard(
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
        force_stream_transfer: bool = False,
        abort_on_src_lock_needed: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Async context manager executing decoupled NCCL transfer (chunked streaming for large tight_mot KV, pipelined single-shot for compact bridges)."""
        gpu_locks = self._get_gpu_locks()
        xfer_locks = self._get_xfer_locks()
        staging_sems = self._get_staging_sems()
        compact_staging_sems = self._get_compact_staging_sems()

        dst_lock_kw = dict(
            est_mem_bytes=dst_est_mem_bytes, est_exec_ms=dst_est_exec_ms, slo_deadline_ms=dst_slo_deadline_ms,
            op_priority=dst_op_priority, session_slo_intact=dst_session_slo_intact,
            completed_turns=dst_completed_turns, sunk_compute_ms=dst_sunk_compute_ms,
            state_bytes=est_state_bytes, src_gpu=src_gpu,
        )
        lo, hi = (src_gpu, dst_gpu) if src_gpu < dst_gpu else (dst_gpu, src_gpu)
        src_queue_ms = 0.0

        use_chunked = bool(
            (bool(force_stream_transfer) or int(est_state_bytes) > int(self.stream_threshold_bytes))
            and int(est_state_bytes) > 0
            and self.cptg_architecture == "tight_mot"
            and bool(self._supports_stream_transfer_fn(src_gpu, dst_gpu))
        )
        if use_chunked:
            chunk_b = (
                min(int(self.stream_chunk_bytes), 32 * MIB)
                if self.routing_mode in ("dual_path", "static_nccl_fission")
                else int(self.stream_chunk_bytes)
            )
            if src_lock_held:
                src_lock_held = False
                gpu_locks[src_gpu].release()
            holding_dst_lock = bool(dst_lock_held)
            stream_consumed = stream_unpinned = fallback_to_pack = False
            xfer_settle: dict[str, bool] = {"send_settled": True, "recv_settled": True}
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
                    if abort_on_src_lock_needed:
                        break
                    if holding_dst_lock:
                        holding_dst_lock = False
                        dst_lock_held = False
                        gpu_locks[dst_gpu].release()
                    t_sq = time.perf_counter()
                    await self._acquire_exclusive_gpu(src_gpu, est_mem_bytes=0, est_exec_ms=default_operator_profile().prep_overhead_ms, slo_deadline_ms=dst_slo_deadline_ms, op_priority=0, session_slo_intact=dst_session_slo_intact)
                    src_queue_ms += max(0.0, (time.perf_counter() - t_sq) * 1000.0)
                    try:
                        ens_res = await self._rpc(src_gpu, {"op": "ENSURE_CTX_RESIDENT", "ctx_id": ctx_id})
                    finally:
                        gpu_locks[src_gpu].release()
                    if ens_res.get("status") != "ok":
                        pin_res = ens_res
                        break
                    t_dq = time.perf_counter()
                    await self._acquire_exclusive_gpu(dst_gpu, **dst_lock_kw)
                    t_dst_q_acc += max(0.0, (time.perf_counter() - t_dq) * 1000.0)
                    holding_dst_lock = True

                if pin_res.get("status") in ("unsupported", "needs_recompute") or pin_res.get("error") == "stream_send_unsupported":
                    if abort_on_src_lock_needed:
                        yield {"status": "aborted_needs_src_lock", "packed_ok": False, "src_ctx_preserved": True, "src_ctx_released": False}
                        return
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
                    async with xfer_locks[lo], xfer_locks[hi]:
                        s_res, r_res = await self._run_paired_nccl_rpcs(
                            src_gpu=src_gpu,
                            dst_gpu=dst_gpu,
                            send_payload={"op": "STREAM_SEND_NCCL", "stream_id": stream_id, "dst_rank": dst_gpu, "chunk_bytes": chunk_b},
                            recv_payload={"op": "STREAM_RECV_NCCL", "src_rank": src_gpu, "recv_id": recv_id, "chunk_bytes": chunk_b},
                            settle_state=xfer_settle,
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
                    if self._schedule_bg_unpin_stream_ctx is not None:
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
                if recv_id is not None and xfer_settle.get("recv_settled", True):
                    try:
                        await self._rpc(dst_gpu, {"op": "DROP_STREAM_RECV", "recv_id": recv_id})
                    except Exception:
                        pass
                if stream_id is not None and not stream_unpinned and xfer_settle.get("send_settled", True):
                    try:
                        await self._rpc(src_gpu, {"op": "UNPIN_STREAM_CTX", "ctx_id": ctx_id, "stream_id": (None if stream_consumed else stream_id), "release_ctx": False})
                    except Exception:
                        pass
                if holding_dst_lock:
                    holding_dst_lock = False
                    gpu_locks[dst_gpu].release()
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
                    gpu_locks[src_gpu].locked() or self._inflight_ar_count(src_gpu) > 0
                ):
                    holding_dst_lock = False
                    gpu_locks[dst_gpu].release()
                t_sq0 = time.perf_counter()
                await self._acquire_exclusive_gpu(src_gpu, est_mem_bytes=0, est_exec_ms=default_operator_profile().prep_overhead_ms, slo_deadline_ms=dst_slo_deadline_ms, op_priority=0, session_slo_intact=dst_session_slo_intact)
                src_queue_ms = max(0.0, (time.perf_counter() - t_sq0) * 1000.0)
            try:
                t_p0 = time.perf_counter()
                pack_res = await self._rpc(src_gpu, {"op": "PACK_CTX", "ctx_id": ctx_id, "include_cfg_dup": include_cfg_dup, "release_after_pack": pack_release_flag})
                pack_ms = max(0.0, (time.perf_counter() - t_p0) * 1000.0)
            finally:
                gpu_locks[src_gpu].release()
        except BaseException:
            if holding_dst_lock:
                holding_dst_lock = False
                gpu_locks[dst_gpu].release()
            raise

        if pack_res.get("status") != "ok":
            try:
                yield dict(pack_res, packed_ok=False, src_ctx_preserved=True, src_ctx_released=False)
            finally:
                if holding_dst_lock:
                    holding_dst_lock = False
                    gpu_locks[dst_gpu].release()
            return

        packed_id, meta = str(pack_res["packed_id"]), pack_res["meta"]
        wire_bytes = int(meta["total_bytes"])
        logical_bytes = int(meta.get("logical_bytes", wire_bytes))
        is_compact = wire_bytes <= (32 * MIB)
        staging_sem = compact_staging_sems[dst_gpu] if is_compact else staging_sems[dst_gpu]
        t_dst_q_acc = 0.0
        holding_sem = packed_consumed = False
        packed_xfer_settle: dict[str, bool] = {"send_settled": True, "recv_settled": True}
        recv_id = None
        try:
            if (not holding_dst_lock) and gpu_locks[dst_gpu].mode != "fcfs" and not is_compact:
                t_dq = time.perf_counter()
                await self._acquire_exclusive_gpu(dst_gpu, **dst_lock_kw)
                t_dst_q_acc += max(0.0, (time.perf_counter() - t_dq) * 1000.0)
                holding_dst_lock = True
            # Avoid `_gpu_locks[dst]` <-> `staging_sem[dst]` AB-BA deadlock when another transfer
            # holds `staging_sem[dst]` and awaits `_gpu_locks[dst]` for `UNPACK_CTX`.
            if holding_dst_lock and staging_sem.locked():
                holding_dst_lock = False
                gpu_locks[dst_gpu].release()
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
            async with xfer_locks[lo], xfer_locks[hi]:
                s_res, r_res = await self._run_paired_nccl_rpcs(
                    src_gpu=src_gpu,
                    dst_gpu=dst_gpu,
                    send_payload={"op": "SEND_NCCL", "packed_id": packed_id, "dst_rank": dst_gpu},
                    recv_payload={"op": "RECV_NCCL", "src_rank": src_gpu, "recv_id": recv_id, "meta": meta},
                    settle_state=packed_xfer_settle,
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
            if not packed_consumed and packed_xfer_settle.get("send_settled", True):
                try:
                    await self._rpc(src_gpu, {"op": "DROP_PACKED_CTX", "packed_id": packed_id})
                except Exception:
                    pass
            if recv_id is not None and packed_xfer_settle.get("recv_settled", True):
                try:
                    await self._rpc(dst_gpu, {"op": "DROP_RECV_BUF", "recv_id": recv_id})
                except Exception:
                    pass
            if holding_dst_lock:
                gpu_locks[dst_gpu].release()
            if holding_sem:
                staging_sem.release()

    async def ship_shm(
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
        """Same-node POSIX/in-memory SHM fallback state transfer."""
        src_q_ms = 0.0
        gpu_locks = self._get_gpu_locks()
        topo = self._get_topo()
        if topo is None:
            if src_lock_held:
                gpu_locks[src_gpu].release()
            raise RuntimeError("ClusterStateShipper.ship_shm requires a ClusterTopologyProfile")
        if not topo.same_node(src_gpu, dst_gpu):
            if src_lock_held:
                gpu_locks[src_gpu].release()
            raise ValueError(f"SHM state shipping requires same-node GPUs, got cross-node transfer {src_gpu}->{dst_gpu} (node {topo.node_of(src_gpu)} -> node {topo.node_of(dst_gpu)})")
        shm_name = f"ms_shm_{os.getpid()}_{src_gpu}_{dst_gpu}_{self._next_cmd_id()}"
        if not src_lock_held:
            t_sq0 = time.perf_counter()
            await self._acquire_exclusive_gpu(src_gpu, est_mem_bytes=0, est_exec_ms=default_operator_profile().prep_overhead_ms, slo_deadline_ms=dst_slo_deadline_ms, op_priority=0)
            src_q_ms = max(0.0, (time.perf_counter() - t_sq0) * 1000.0)
        shm_created = False
        try:
            t_s0 = time.perf_counter()
            s_res = await self._rpc(src_gpu, {"op": "SEND_SHM", "ctx_id": ctx_id, "shm_name": shm_name, "include_cfg_dup": include_cfg_dup, "release_after_send": release_src_ctx})
            send_ms = max(0.0, (time.perf_counter() - t_s0) * 1000.0)
            if s_res.get("status") != "ok":
                return dict(s_res, sent_ok=False)
            shm_created = True
        finally:
            gpu_locks[src_gpu].release()

        dst_lock_acquired = False
        try:
            t_dq0 = time.perf_counter()
            await self._acquire_exclusive_gpu(dst_gpu, est_mem_bytes=dst_est_mem_bytes, est_exec_ms=dst_est_exec_ms, slo_deadline_ms=dst_slo_deadline_ms, op_priority=dst_op_priority)
            dst_lock_acquired = True
            dst_q_ms = max(0.0, (time.perf_counter() - t_dq0) * 1000.0)
            t_r0 = time.perf_counter()
            r_res = await self._rpc(dst_gpu, {"op": "RECV_SHM", "shm_name": shm_name, "new_ctx_id": new_ctx_id, "meta": s_res["meta"]})
            shm_created = False
            if r_res.get("status") != "ok":
                self._unlink_shm_best_effort(shm_name)
            r_res.update(bytes=int(s_res.get("bytes", 0)), sent_ok=True, kv_transfer_ms=round(send_ms + max(0.0, (time.perf_counter() - t_r0) * 1000.0), 2), queue_ms=round(src_q_ms + dst_q_ms, 2))
            return r_res
        except BaseException:
            if shm_created:
                self._unlink_shm_best_effort(shm_name)
            raise
        finally:
            if dst_lock_acquired:
                gpu_locks[dst_gpu].release()


__all__ = ["ClusterStateShipper"]
