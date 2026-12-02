"""Torch-free `WorkerRuntime` command state machine (batched AR + preemption), `WorkerFleet` ABC, and `InProcessWorkerFleet`."""

from __future__ import annotations

from abc import ABC, abstractmethod
import gc
from multiprocessing import shared_memory
import queue
import threading
import time
import traceback
from typing import Any, Callable

from morphserve.models.base import CPTGModelAdapter, is_oom_exception
from morphserve.router.topology import ClusterTopologyProfile, default_topology_for
from morphserve.runtime.peer_transport import InMemoryByteBus, InMemoryPeerMesh

_XFER_OPS = frozenset({
    "ALLOC_RECV_BUF", "SEND_NCCL", "RECV_NCCL", "DROP_PACKED_CTX", "DROP_RECV_BUF",
    "PIN_STREAM_CTX", "UNPIN_STREAM_CTX", "STREAM_SEND_NCCL", "STREAM_RECV_NCCL",
})


def _clear_cuda_cache_if_present() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _cuda_stream_event(payload: Any, *, default_stream: bool = False) -> Any:
    if not getattr(payload, "is_cuda", False):
        return None
    import torch

    stream = torch.cuda.default_stream(payload.device) if default_stream else torch.cuda.current_stream(payload.device)
    return stream.record_event()


def _record_current_stream_if_cuda_tensor(payload: Any) -> None:
    if getattr(payload, "is_cuda", False) and hasattr(payload, "record_stream"):
        import torch

        payload.record_stream(torch.cuda.current_stream(payload.device))


def _payload_nbytes(payload: Any) -> int:
    return int(payload.numel()) if hasattr(payload, "numel") else len(payload)


class WorkerRuntime:
    """Model- and transport-agnostic worker command loop shared by GPU processes and CPU test fleets."""

    def __init__(
        self,
        rank: int,
        policy: Any,
        adapter: CPTGModelAdapter,
        peer_mesh: Any | None,
        ack_sink: Callable[[dict[str, Any]], None],
        shm_bus: InMemoryByteBus | None = None,
        max_ar_batch_size: int = 8,
    ) -> None:
        self.rank, self.policy, self.adapter = int(rank), policy, adapter
        self.peer_mesh, self.ack_sink, self.shm_bus = peer_mesh, ack_sink, shm_bus
        self.max_ar_batch_size = max(1, int(max_ar_batch_size))

        self.main_cmd_q: queue.Queue = queue.Queue()
        self.ar_preempt_q: queue.Queue = queue.Queue()
        self.xfer_cmd_q: queue.Queue = queue.Queue()
        self._deferred_main_cmds: list[dict[str, Any]] = []
        self._xfer_store_lock = threading.Lock()
        self._telemetry_lock = threading.Lock()
        self._telemetry_seq = 0
        self._packed_store: dict[str, tuple[Any, Any]] = {}
        self._recv_store: dict[str, Any] = {}
        self._compact_recv_pool: list[tuple[Any, Any]] = []
        self._recv_pool_meta: dict[str, Any] = {}
        self._compact_pool_max_slots = 4
        self._compact_pool_max_bytes = 32 * 1024 * 1024
        self._compact_pool_max_total_bytes = 32 * 1024 * 1024
        self._pool_cpu_for_test = False
        self._stream_send_store: dict[str, tuple[str, list[Any], Any, int]] = {}
        self._stream_recv_store: dict[str, tuple[str, dict[str, Any], list[Any], dict[str, Any], Any]] = {}
        self._xfer_send_buf: Any = None
        self._xfer_recv_buf: Any = None
        self._xfer_send_stream: Any = None
        self._xfer_recv_stream: Any = None
        self._shutdown_requested = self._xfer_thread_running = False
        self.oom_count = 0

    def _current_kv_free_bytes(self) -> int:
        return max(0, int(getattr(self.adapter, "reported_kv_free_bytes", self.adapter.available_kv_bytes)()))

    def _telemetry_snapshot(self, *, resident_alpha: float | None = None) -> dict[str, Any]:
        with self._telemetry_lock:
            self._telemetry_seq += 1
            return {
                "resident_alpha": float(resident_alpha) if resident_alpha is not None else float(self.adapter.resident_alpha()),
                "kv_free_bytes": self._current_kv_free_bytes(),
                "telemetry_seq": self._telemetry_seq,
            }

    def enqueue_command(self, msg: dict[str, Any]) -> None:
        op = msg.get("op")
        if op in ("EXEC_AR", "EXEC_AR_PREEMPT"):
            msg = dict(msg, _worker_recv_s=time.perf_counter())
        if op == "EXEC_AR_PREEMPT":
            self.ar_preempt_q.put(msg)
        elif op in _XFER_OPS:
            self.xfer_cmd_q.put(msg)
        else:
            self.main_cmd_q.put(msg)

    def _emit_ack(self, ack: dict[str, Any]) -> dict[str, Any]:
        self.ack_sink(ack)
        return ack

    def _ok_ack(self, cmd_id: Any, *, include_telemetry: bool = True, resident_alpha: float | None = None, **extra: Any) -> dict[str, Any]:
        ack = {"cmd_id": cmd_id, "rank": self.rank, "status": "ok", **extra}
        if include_telemetry:
            ack.update(self._telemetry_snapshot(resident_alpha=resident_alpha))
        return self._emit_ack(ack)

    def _error_or_oom_ack(
        self,
        cmd_id: Any,
        exc: BaseException,
        *,
        probe_only: bool = False,
        include_telemetry: bool = True,
        clear_pool_on_oom: bool = False,
        err_limit: int = 300,
        tb_limit: int = 1200,
    ) -> dict[str, Any]:
        if is_oom_exception(exc):
            if not probe_only:
                self.oom_count += 1
                if clear_pool_on_oom:
                    with self._xfer_store_lock:
                        self._compact_recv_pool.clear()
                gc.collect()
                _clear_cuda_cache_if_present()
            ack: dict[str, Any] = {"cmd_id": cmd_id, "rank": self.rank, "status": "oom", "error": str(exc)[:err_limit]}
            if include_telemetry:
                ack.update(self._telemetry_snapshot())
            else:
                ack["probe_only"] = probe_only
            return self._emit_ack(ack)
        return self._emit_ack({
            "cmd_id": cmd_id, "rank": self.rank, "status": "error",
            "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-tb_limit:],
        })

    def _poll_preempt_cmds(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        while True:
            try:
                items.append(self.ar_preempt_q.get_nowait())
            except queue.Empty:
                return items

    def _pop_next_main_cmd(self, timeout: float = 0.02) -> dict[str, Any] | None:
        if self._deferred_main_cmds:
            return self._deferred_main_cmds.pop(0)
        try:
            return self.main_cmd_q.get(timeout=timeout)
        except queue.Empty:
            return None

    @staticmethod
    def _is_serial_ar_cmd(cmd: dict[str, Any]) -> bool:
        return bool(cmd.get("prepare_for_dit") or cmd.get("image_paths") or cmd.get("use_prev_image"))

    def _collect_ar_batch(self, first_cmd: dict[str, Any]) -> list[dict[str, Any]]:
        """Coalesce queued `EXEC_AR` commands with causal SRPT/EDF ordering & text/multimodal separation."""
        ready_ars: list[dict[str, Any]] = [first_cmd]
        while self._deferred_main_cmds and self._deferred_main_cmds[0].get("op") == "EXEC_AR":
            ready_ars.append(self._deferred_main_cmds.pop(0))
        if not self._deferred_main_cmds:
            while True:
                try:
                    nxt = self.main_cmd_q.get_nowait()
                except queue.Empty:
                    break
                if nxt.get("op") == "EXEC_AR":
                    ready_ars.append(nxt)
                else:
                    self._deferred_main_cmds.append(nxt)
                    break
        if len(ready_ars) <= 1:
            return ready_ars

        has_slo = any("_slo_intact" in c for c in ready_ars)
        buckets: dict[int, int] = {}
        if has_slo:
            now_s = time.perf_counter()

            def _prio(c: dict[str, Any]) -> tuple[int, int, float, float]:
                recv_s = float(c.get("_worker_recv_s", now_s))
                slack_ms = float(c.get("_slo_budget_ms", 1e9)) - max(0.0, (now_s - recv_s) * 1000.0)
                feas = slack_ms >= 0.0
                bkt = 0 if (feas and bool(c.get("_slo_intact", True))) else (1 if feas else 2)
                buckets[id(c)] = bkt
                return (bkt, 1 if self._is_serial_ar_cmd(c) else 0, slack_ms if feas else -slack_ms, recv_s)

            ready_ars.sort(key=_prio)

        if self._is_serial_ar_cmd(ready_ars[0]):
            batch, leftover = [ready_ars[0]], ready_ars[1:]
        else:
            first_bkt = buckets.get(id(ready_ars[0]), 0)
            batch, leftover = [ready_ars[0]], []
            for c in ready_ars[1:]:
                same_tier = (not has_slo) or (first_bkt > 0) or (buckets.get(id(c), 0) == 0)
                if len(batch) < self.max_ar_batch_size and (not self._is_serial_ar_cmd(c)) and same_tier:
                    batch.append(c)
                else:
                    leftover.append(c)
        if leftover:
            self._deferred_main_cmds = leftover + self._deferred_main_cmds
        return batch

    def _execute_ar_cmds_and_ack(self, ar_cmds: list[dict[str, Any]], *, preempted_flag: bool | None = None) -> list[dict[str, Any]]:
        emitted: list[dict[str, Any]] = []
        try:
            batch_outs = self.adapter.decode_ar_batch(ar_cmds)
            snap = self._telemetry_snapshot()
            for cmd, ar_res in zip(ar_cmds, batch_outs):
                ack = {"cmd_id": cmd.get("cmd_id"), "rank": self.rank, "status": "ok", "ctx_id": str(cmd["ctx_id"]), **ar_res, **snap}
                if preempted_flag is not None:
                    ack["preempted_mid_dit"] = preempted_flag
                emitted.append(self._emit_ack(ack))
            return emitted
        except BaseException as exc:
            if len(ar_cmds) > 1:
                for single in ar_cmds:
                    emitted.extend(self._execute_ar_cmds_and_ack([single], preempted_flag=preempted_flag))
                return emitted
            cmd = ar_cmds[0]
            if is_oom_exception(exc):
                cmd["_oom_failed_outside_dit"] = True
            emitted.append(self._error_or_oom_ack(cmd.get("cmd_id"), exc, err_limit=200, tb_limit=1000))
            return emitted

    def _drain_late_preempt_cmds(self) -> bool:
        late = self._poll_preempt_cmds()
        if not late:
            return False
        text_batch: list[dict[str, Any]] = []
        for cmd in late:
            if self._is_serial_ar_cmd(cmd):
                if text_batch:
                    self._execute_ar_cmds_and_ack(text_batch, preempted_flag=False)
                    text_batch.clear()
                self._execute_ar_cmds_and_ack([cmd], preempted_flag=False)
            else:
                text_batch.append(cmd)
        if text_batch:
            self._execute_ar_cmds_and_ack(text_batch, preempted_flag=False)
        return True

    def _send_shm(self, ctx_id: str, shm_name: str, *, include_cfg_dup: bool = True, release_after_send: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        packed = self.adapter.pack_state(ctx_id, include_cfg_dup=include_cfg_dup)
        payload = packed.payload
        cpu_bytes = payload.cpu().numpy().tobytes() if hasattr(payload, "cpu") else bytes(payload)
        del payload
        if release_after_send:
            self.adapter.release_context(ctx_id)
        if self.shm_bus is not None:
            self.shm_bus.put_shm(shm_name, cpu_bytes)
        else:
            shm = shared_memory.SharedMemory(name=shm_name, create=True, size=max(1, len(cpu_bytes)))
            if cpu_bytes:
                shm.buf[: len(cpu_bytes)] = cpu_bytes
            shm.close()
        return {
            "status": "ok", "shm_name": shm_name, "meta": packed.meta,
            "serialize_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "bytes": int(packed.meta.get("logical_bytes", len(cpu_bytes))), "wire_bytes": len(cpu_bytes),
            **self._telemetry_snapshot(),
        }

    def _recv_shm(self, shm_name: str, new_ctx_id: str, meta: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        n_wire = int(meta["total_bytes"])
        if self.shm_bus is not None:
            self.adapter.unpack_state(new_ctx_id, meta, self.shm_bus.pop_shm(shm_name)[:n_wire])
        else:
            import torch

            shm = shared_memory.SharedMemory(name=shm_name, create=False)
            try:
                raw = bytes(shm.buf[:n_wire])
            finally:
                shm.close()
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
            flat = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(getattr(self.adapter, "device", f"cuda:{self.rank}"))
            self.adapter.unpack_state(new_ctx_id, meta, flat)
            del flat
        return {"status": "ok", "recv_ms": round((time.perf_counter() - t0) * 1000.0, 2), **self._telemetry_snapshot()}

    def _alloc_recv_buf(self, cmd_id: Any, nbytes: int) -> dict[str, Any]:
        assert self.peer_mesh is not None
        recv_id = f"rbuf_{self.rank}_{cmd_id}"
        is_compact = 0 < nbytes <= self._compact_pool_max_bytes
        pooled_hit: tuple[Any, Any] | None = None
        if is_compact:
            with self._xfer_store_lock:
                cands = [( _payload_nbytes(pb), i) for i, (pb, _) in enumerate(self._compact_recv_pool) if _payload_nbytes(pb) >= nbytes]
                if cands:
                    pooled_hit = self._compact_recv_pool.pop(min(cands)[1])
        if pooled_hit is not None:
            full_buf, alloc_ev = pooled_hit
            with self._xfer_store_lock:
                self._recv_pool_meta[recv_id] = full_buf
                self._recv_store[recv_id] = (full_buf[:nbytes], alloc_ev)
        elif is_compact and hasattr(self.peer_mesh, "alloc_recv_u8"):
            alloc_sz = min(self._compact_pool_max_bytes, max(nbytes, 16 * 1024 * 1024)) if nbytes <= 16 * 1024 * 1024 else min(self._compact_pool_max_bytes, nbytes)
            mesh_dev = getattr(self.peer_mesh, "device", None)
            if mesh_dev is not None and getattr(mesh_dev, "type", "") == "cuda":
                import torch

                torch.cuda.set_device(mesh_dev)
                if self._xfer_recv_stream is None:
                    self._xfer_recv_stream = torch.cuda.Stream(device=mesh_dev)
                with torch.cuda.stream(self._xfer_recv_stream):
                    full_buf = self.peer_mesh.alloc_recv_u8(alloc_sz)
                alloc_ev = self._xfer_recv_stream.record_event()
            else:
                full_buf = self.peer_mesh.alloc_recv_u8(alloc_sz)
                alloc_ev = _cuda_stream_event(full_buf, default_stream=True)
            with self._xfer_store_lock:
                if getattr(full_buf, "is_cuda", False) or self._pool_cpu_for_test:
                    self._recv_pool_meta[recv_id] = full_buf
                self._recv_store[recv_id] = (full_buf[:nbytes], alloc_ev)
        else:
            buf = self.peer_mesh.alloc_recv_u8(nbytes) if hasattr(self.peer_mesh, "alloc_recv_u8") else bytearray(nbytes)
            with self._xfer_store_lock:
                self._recv_store[recv_id] = (buf, _cuda_stream_event(buf, default_stream=True))
        return self._ok_ack(cmd_id, include_telemetry=False, recv_id=recv_id, nbytes=nbytes)

    def _stream_send_nccl(self, cmd: dict[str, Any]) -> dict[str, Any]:
        assert self.peer_mesh is not None
        from morphserve.models.bagel_adapter import copy_views_to_chunk

        dst_rank, chunk_bytes = int(cmd["dst_rank"]), max(1024, int(cmd.get("chunk_bytes", 64 * 1024 * 1024)))
        with self._xfer_store_lock:
            _cid, views, ready_ev, total_bytes = self._stream_send_store.pop(str(cmd["stream_id"]))
        ship_ms = 0.0
        if total_bytes > 0:
            import torch

            is_cuda = bool(views and getattr(views[0], "is_cuda", False))
            use_tensor_wire = hasattr(self.peer_mesh, "alloc_recv_u8")
            need_cap = min(chunk_bytes, total_bytes)
            dev = views[0].device if is_cuda else "cpu"
            if is_cuda:
                torch.cuda.set_device(dev)
                if self._xfer_send_stream is None:
                    self._xfer_send_stream = torch.cuda.Stream(device=dev)
                if ready_ev is not None:
                    self._xfer_send_stream.wait_event(ready_ev)
            if self._xfer_send_buf is None or int(self._xfer_send_buf.numel()) < need_cap:
                self._xfer_send_buf = torch.empty((need_cap,), dtype=torch.uint8, device=dev)
            off = 0
            while off < total_bytes:
                n = min(chunk_bytes, total_bytes - off)
                buf_slice = self._xfer_send_buf[:n]
                if is_cuda:
                    with torch.cuda.stream(self._xfer_send_stream):
                        copy_views_to_chunk(views, off, buf_slice)
                    ev = self._xfer_send_stream.record_event()
                    if use_tensor_wire:
                        ship_ms += float(self.peer_mesh.send_u8(buf_slice, dst_rank=dst_rank, ready_event=ev))
                    else:
                        ev.synchronize()
                        ship_ms += float(self.peer_mesh.send_u8(buf_slice.detach().cpu().numpy().tobytes(), dst_rank=dst_rank))
                else:
                    copy_views_to_chunk(views, off, buf_slice)
                    ship_ms += float(self.peer_mesh.send_u8(buf_slice if use_tensor_wire else buf_slice.numpy().tobytes(), dst_rank=dst_rank))
                off += n
            if is_cuda:
                self._xfer_send_stream.synchronize()
        del views
        return self._ok_ack(cmd.get("cmd_id"), include_telemetry=False, ship_ms=ship_ms, bytes=total_bytes)

    def _stream_recv_nccl(self, cmd: dict[str, Any]) -> dict[str, Any]:
        assert self.peer_mesh is not None
        from morphserve.models.bagel_adapter import copy_chunk_to_views

        recv_id, src_rank = str(cmd["recv_id"]), int(cmd["src_rank"])
        chunk_bytes = max(1024, int(cmd.get("chunk_bytes", 64 * 1024 * 1024)))
        with self._xfer_store_lock:
            _new_cid, _partial, views, meta, alloc_ev = self._stream_recv_store[recv_id]
        total_bytes, ship_ms = int(meta["total_bytes"]), 0.0
        if total_bytes > 0:
            import torch

            is_cuda = bool(views and getattr(views[0], "is_cuda", False))
            use_tensor_wire = hasattr(self.peer_mesh, "alloc_recv_u8")
            if is_cuda:
                dev, need_cap = views[0].device, min(chunk_bytes, total_bytes)
                torch.cuda.set_device(dev)
                if self._xfer_recv_stream is None:
                    self._xfer_recv_stream = torch.cuda.Stream(device=dev)
                if self._xfer_recv_buf is None or int(self._xfer_recv_buf.numel()) < need_cap:
                    self._xfer_recv_buf = self.peer_mesh.alloc_recv_u8(need_cap) if use_tensor_wire else torch.empty((need_cap,), dtype=torch.uint8, device=dev)
                    alloc_ev = _cuda_stream_event(self._xfer_recv_buf, default_stream=True)
                prev_ev, off = alloc_ev, 0
                while off < total_bytes:
                    n = min(chunk_bytes, total_bytes - off)
                    if use_tensor_wire:
                        got, cms = self.peer_mesh.recv_u8(n, src_rank=src_rank, out_tensor=self._xfer_recv_buf[:n], ready_event=prev_ev)
                        src_t = got[:n]
                    else:
                        raw_b, cms = self.peer_mesh.recv_u8(n, src_rank=src_rank)
                        src_t = torch.frombuffer(bytearray(raw_b), dtype=torch.uint8).to(dev)
                    ship_ms += float(cms)
                    with torch.cuda.stream(self._xfer_recv_stream):
                        copy_chunk_to_views(views, off, src_t)
                    prev_ev = self._xfer_recv_stream.record_event()
                    off += n
                self._xfer_recv_stream.synchronize()
            else:
                off = 0
                while off < total_bytes:
                    n = min(chunk_bytes, total_bytes - off)
                    raw_b, cms = self.peer_mesh.recv_u8(n, src_rank=src_rank)
                    ship_ms += float(cms)
                    src_t = raw_b[:n] if torch.is_tensor(raw_b) else torch.frombuffer(bytearray(raw_b), dtype=torch.uint8)
                    copy_chunk_to_views(views, off, src_t)
                    off += n
        return self._ok_ack(cmd.get("cmd_id"), include_telemetry=False, recv_id=recv_id, ship_ms=ship_ms, bytes=int(meta.get("logical_bytes", total_bytes)))

    def _dispatch_xfer_cmd(self, cmd: dict[str, Any]) -> dict[str, Any] | None:
        op, cmd_id = cmd.get("op"), cmd.get("cmd_id")
        try:
            if op == "ALLOC_RECV_BUF":
                return self._alloc_recv_buf(cmd_id, max(0, int(cmd["nbytes"])))
            if op == "DROP_PACKED_CTX":
                with self._xfer_store_lock:
                    self._packed_store.pop(str(cmd["packed_id"]), None)
                return self._ok_ack(cmd_id, include_telemetry=False)
            if op == "DROP_RECV_BUF":
                rid = str(cmd["recv_id"])
                with self._xfer_store_lock:
                    self._recv_store.pop(rid, None)
                    self._recv_pool_meta.pop(rid, None)
                return self._ok_ack(cmd_id, include_telemetry=False)
            if op == "SEND_NCCL":
                assert self.peer_mesh is not None
                with self._xfer_store_lock:
                    payload, ready_ev = self._packed_store.pop(str(cmd["packed_id"]))
                try:
                    nbytes = _payload_nbytes(payload)
                    ship_ms = self.peer_mesh.send_u8(payload, dst_rank=int(cmd["dst_rank"]), ready_event=ready_ev)
                finally:
                    del payload
                return self._ok_ack(cmd_id, include_telemetry=False, ship_ms=ship_ms, bytes=nbytes)
            if op == "RECV_NCCL":
                assert self.peer_mesh is not None
                if cmd.get("recv_id") is None:
                    raise ValueError("RECV_NCCL requires a pre-allocated recv_id from ALLOC_RECV_BUF")
                meta, rid_s = cmd["meta"], str(cmd["recv_id"])
                wire_bytes = int(meta["total_bytes"])
                with self._xfer_store_lock:
                    entry = self._recv_store.pop(rid_s, None)
                pre_buf, alloc_ev = entry if (isinstance(entry, tuple) and len(entry) == 2) else (entry, None)
                raw, ship_ms = self.peer_mesh.recv_u8(wire_bytes, src_rank=int(cmd["src_rank"]), out_tensor=pre_buf, ready_event=alloc_ev)
                with self._xfer_store_lock:
                    self._recv_store[rid_s] = raw
                return self._ok_ack(cmd_id, include_telemetry=False, recv_id=rid_s, ship_ms=ship_ms, bytes=int(meta.get("logical_bytes", wire_bytes)))
            if op == "PIN_STREAM_CTX":
                cid, chunk_bytes = str(cmd["ctx_id"]), max(1024, int(cmd.get("chunk_bytes", 64 * 1024 * 1024)))
                prep_fn = getattr(self.adapter, "prepare_stream_send", None)
                if not callable(prep_fn):
                    return self._emit_ack({"cmd_id": cmd_id, "rank": self.rank, "status": "unsupported", "error": "stream_send_unsupported"})
                try:
                    meta, views = prep_fn(cid, include_cfg_dup=bool(cmd.get("include_cfg_dup", False)))
                except RuntimeError as exc:
                    if type(exc).__name__ == "_NeedsMainThreadRecomputeError":
                        return self._emit_ack({"cmd_id": cmd_id, "rank": self.rank, "status": "needs_recompute", "ctx_id": cid, **self._telemetry_snapshot()})
                    raise
                total_bytes = int(meta["total_bytes"])
                if total_bytes > 0 and views and getattr(views[0], "is_cuda", False):
                    import torch

                    torch.cuda.set_device(views[0].device)
                    need_cap = min(chunk_bytes, total_bytes)
                    if self._xfer_send_buf is None or int(self._xfer_send_buf.numel()) < need_cap:
                        try:
                            self._xfer_send_buf = torch.empty((need_cap,), dtype=torch.uint8, device=views[0].device)
                        except BaseException:
                            if callable(getattr(self.adapter, "finish_stream_send", None)):
                                self.adapter.finish_stream_send(cid, release_ctx=False)
                            raise
                stream_id = f"st_{cid}__{cmd_id}"
                with self._xfer_store_lock:
                    self._stream_send_store[stream_id] = (cid, views, _cuda_stream_event(views[0], default_stream=True) if views else None, total_bytes)
                return self._ok_ack(cmd_id, stream_id=stream_id, meta=meta)
            if op == "UNPIN_STREAM_CTX":
                cid, stream_id, rel_ctx = str(cmd["ctx_id"]), cmd.get("stream_id"), bool(cmd.get("release_ctx", False))
                was_unsent = False
                if stream_id is not None:
                    with self._xfer_store_lock:
                        was_unsent = self._stream_send_store.pop(str(stream_id), None) is not None
                raw_sptr = int(getattr(self._xfer_send_stream, "cuda_stream", 0) or 0) if (rel_ctx and (not was_unsent) and self._xfer_send_stream is not None) else 0
                rel_stream_ptr = raw_sptr if raw_sptr != 0 else None
                fin_fn = getattr(self.adapter, "finish_stream_send", None)
                if callable(fin_fn):
                    if rel_stream_ptr is not None:
                        try:
                            fin_fn(cid, release_ctx=rel_ctx, stream_ptr=rel_stream_ptr)
                        except TypeError:
                            fin_fn(cid, release_ctx=rel_ctx)
                    else:
                        fin_fn(cid, release_ctx=rel_ctx)
                elif rel_ctx:
                    self.adapter.release_context(cid)
                return self._ok_ack(cmd_id)
            if op == "STREAM_SEND_NCCL":
                return self._stream_send_nccl(cmd)
            if op == "STREAM_RECV_NCCL":
                return self._stream_recv_nccl(cmd)
            return self._emit_ack({"cmd_id": cmd_id, "rank": self.rank, "status": "error", "error": f"unknown xfer op: {op}"})
        except BaseException as exc:
            probe_only = bool((op == "ALLOC_RECV_BUF" and cmd.get("probe_only", False)) or op == "PIN_STREAM_CTX")
            return self._error_or_oom_ack(cmd_id, exc, probe_only=probe_only, include_telemetry=False, clear_pool_on_oom=True)

    def _serve_xfer_forever(self) -> None:
        self._xfer_thread_running = True
        try:
            while True:
                cmd = self.xfer_cmd_q.get()
                if cmd is None:
                    continue
                if cmd.get("op") == "SHUTDOWN":
                    break
                self._dispatch_xfer_cmd(cmd)
        finally:
            self._xfer_thread_running = False

    def _dispatch_main_cmd(self, cmd: dict[str, Any]) -> dict[str, Any] | None:
        op, cmd_id = cmd.get("op"), cmd.get("cmd_id")
        try:
            if op == "PREP_DIT":
                cid = str(cmd["ctx_id"])
                return self._ok_ack(cmd_id, ctx_id=cid, kv_bytes=self.adapter.prepare_turn(cid, cmd))
            if op == "EXEC_DIT":
                cid, pending_inflight = str(cmd["ctx_id"]), []

                def _tracked_poll() -> list[dict[str, Any]]:
                    polled = self._poll_preempt_cmds()
                    pending_inflight.extend(polled)
                    return polled

                def _tracked_ack(ack_msg: dict[str, Any]) -> None:
                    pending_inflight[:] = [m for m in pending_inflight if m.get("cmd_id") != ack_msg.get("cmd_id")]
                    if ack_msg.get("status") == "oom":
                        self.oom_count += 1
                    self._emit_ack(dict(ack_msg, **self._telemetry_snapshot(resident_alpha=ack_msg.get("resident_alpha"))))

                try:
                    dit_res = self.adapter.generate_dit(cid, cmd, poll_preempt_cmds=_tracked_poll, emit_preempt_ack=_tracked_ack)
                except BaseException as dit_exc:
                    err_status = "oom" if is_oom_exception(dit_exc) else "error"
                    for orphan in pending_inflight:
                        self._emit_ack({"cmd_id": orphan["cmd_id"], "rank": self.rank, "status": err_status, **self._telemetry_snapshot(), "error": f"aborted mid-dit: {dit_exc}"[:200]})
                    pending_inflight.clear()
                    raise
                for leftover in pending_inflight:
                    self.ar_preempt_q.put(leftover)
                if cmd.get("release_after_dit", False):
                    self.adapter.release_context(cid)
                return self._emit_ack({"cmd_id": cmd_id, "rank": self.rank, **dit_res, **self._telemetry_snapshot(resident_alpha=dit_res.get("resident_alpha"))})
            if op == "ENSURE_CTX_RESIDENT":
                cid = str(cmd["ctx_id"])
                fn = getattr(self.adapter, "ensure_ctx_resident", None)
                return self._ok_ack(cmd_id, ctx_id=cid, kv_bytes=int(fn(cid)) if callable(fn) else 0)
            if op == "RECLAIM_HEADROOM":
                with self._xfer_store_lock:
                    self._compact_recv_pool.clear()
                fn = getattr(self.adapter, "reclaim_driver_headroom", None)
                return self._ok_ack(cmd_id, reclaimed_bytes=int(fn(max(0, int(cmd.get("needed_bytes", 0))))) if callable(fn) else 0)
            if op == "PREP_STREAM_RECV":
                new_cid, meta, chunk_bytes = str(cmd["new_ctx_id"]), cmd["meta"], max(1024, int(cmd.get("chunk_bytes", 64 * 1024 * 1024)))
                prep_recv_fn = getattr(self.adapter, "prepare_stream_recv", None)
                if not callable(prep_recv_fn):
                    return self._emit_ack({"cmd_id": cmd_id, "rank": self.rank, "status": "unsupported", "error": "stream_recv_unsupported"})
                partial, views = prep_recv_fn(new_cid, meta)
                alloc_ev, total_bytes = None, int(meta["total_bytes"])
                if total_bytes > 0 and views and getattr(views[0], "is_cuda", False):
                    need_cap = min(chunk_bytes, total_bytes)
                    if self._xfer_recv_buf is None or int(self._xfer_recv_buf.numel()) < need_cap:
                        try:
                            if self.peer_mesh is not None and hasattr(self.peer_mesh, "alloc_recv_u8"):
                                self._xfer_recv_buf = self.peer_mesh.alloc_recv_u8(need_cap)
                            else:
                                import torch

                                self._xfer_recv_buf = torch.empty((need_cap,), dtype=torch.uint8, device=views[0].device)
                        except BaseException:
                            if callable(getattr(self.adapter, "abort_stream_recv", None)):
                                self.adapter.abort_stream_recv(new_cid, partial)
                            raise
                    alloc_ev = _cuda_stream_event(self._xfer_recv_buf, default_stream=True)
                recv_id = f"srecv_{self.rank}_{cmd_id}"
                with self._xfer_store_lock:
                    self._stream_recv_store[recv_id] = (new_cid, partial, views, meta, alloc_ev)
                return self._ok_ack(cmd_id, recv_id=recv_id)
            if op == "DROP_STREAM_RECV":
                with self._xfer_store_lock:
                    entry = self._stream_recv_store.pop(str(cmd["recv_id"]), None)
                if entry is not None and callable(getattr(self.adapter, "abort_stream_recv", None)):
                    self.adapter.abort_stream_recv(entry[0], entry[1])
                return self._ok_ack(cmd_id)
            if op == "COMMIT_STREAM_RECV":
                with self._xfer_store_lock:
                    new_cid, partial, views, meta, _ev = self._stream_recv_store.pop(str(cmd["recv_id"]))
                del views
                logical_b = self.adapter.commit_stream_recv(new_cid, partial, meta)
                return self._ok_ack(cmd_id, bytes=int(meta.get("logical_bytes", logical_b)))
            if op == "PACK_CTX":
                cid = str(cmd["ctx_id"])
                packed = self.adapter.pack_state(cid, include_cfg_dup=bool(cmd.get("include_cfg_dup", False)))
                ready_ev = _cuda_stream_event(packed.payload, default_stream=False)
                packed_id = f"{cid}__{cmd_id}"
                with self._xfer_store_lock:
                    self._packed_store[packed_id] = (packed.payload, ready_ev)
                if cmd.get("release_after_pack", False):
                    if ready_ev is not None and hasattr(ready_ev, "synchronize"):
                        ready_ev.synchronize()
                    self.adapter.release_context(cid)
                return self._ok_ack(cmd_id, packed_id=packed_id, meta=packed.meta)
            if op == "UNPACK_CTX":
                recv_id, meta = str(cmd["recv_id"]), cmd["meta"]
                with self._xfer_store_lock:
                    raw, full_pooled = self._recv_store.pop(recv_id), self._recv_pool_meta.pop(recv_id, None)
                unpacked_ok = False
                try:
                    _record_current_stream_if_cuda_tensor(raw)
                    logical_b = self.adapter.unpack_state(str(cmd["new_ctx_id"]), meta, raw)
                    if getattr(raw, "is_cuda", False):
                        import torch

                        torch.cuda.current_stream(raw.device).synchronize()
                    unpacked_ok = True
                finally:
                    del raw
                    if unpacked_ok and full_pooled is not None:
                        done_ev = _cuda_stream_event(full_pooled, default_stream=False)
                        if done_ev is not None:
                            done_ev.synchronize()
                        with self._xfer_store_lock:
                            buf_b = _payload_nbytes(full_pooled)
                            if buf_b <= self._compact_pool_max_total_bytes:
                                cur_tot = sum(_payload_nbytes(pb) for pb, _ in self._compact_recv_pool)
                                while self._compact_recv_pool and (len(self._compact_recv_pool) >= self._compact_pool_max_slots or (cur_tot + buf_b) > self._compact_pool_max_total_bytes):
                                    cur_tot -= _payload_nbytes(self._compact_recv_pool.pop(0)[0])
                                self._compact_recv_pool.append((full_pooled, done_ev))
                    del full_pooled
                return self._ok_ack(cmd_id, bytes=int(meta.get("logical_bytes", logical_b)))
            if op == "SEND_SHM":
                return self._emit_ack({"cmd_id": cmd_id, "rank": self.rank, **self._send_shm(str(cmd["ctx_id"]), str(cmd["shm_name"]), include_cfg_dup=bool(cmd.get("include_cfg_dup", True)), release_after_send=bool(cmd.get("release_after_send", False)))})
            if op == "RECV_SHM":
                return self._emit_ack({"cmd_id": cmd_id, "rank": self.rank, **self._recv_shm(str(cmd["shm_name"]), str(cmd["new_ctx_id"]), cmd["meta"])})
            if op == "SET_ALPHA":
                new_alpha = self.adapter.set_residency_alpha(float(cmd["alpha"]))
                return self._ok_ack(cmd_id, resident_alpha=new_alpha, resident_layers=int(round(new_alpha * self.adapter.num_expert_layers)))
            if op == "RELEASE_CTX":
                self.adapter.release_context(str(cmd["ctx_id"]))
                return self._ok_ack(cmd_id)
            if op == "GET_STATS":
                return self._ok_ack(cmd_id, oom_count=self.oom_count, **self.adapter.memory_and_vmm_stats())
            if op == "RESET_SUITE":
                self.oom_count = 0
                with self._xfer_store_lock:
                    for st_map in (self._stream_send_store, self._stream_recv_store, self._compact_recv_pool, self._recv_pool_meta):
                        st_map.clear()
                self._xfer_send_buf = self._xfer_recv_buf = None
                gc.collect()
                _clear_cuda_cache_if_present()
                if bool(cmd.get("reset_alpha", True)):
                    new_alpha = self.adapter.reset_for_new_suite()
                else:
                    new_alpha = float(self.adapter.resident_alpha())
                    self.adapter.reset_peak_memory_stats()
                return self._ok_ack(cmd_id, resident_alpha=new_alpha, oom_count=0, **self.adapter.memory_and_vmm_stats())
            return self._emit_ack({"cmd_id": cmd_id, "rank": self.rank, "status": "error", "error": f"unknown op: {op}"})
        except BaseException as exc:
            return self._error_or_oom_ack(cmd_id, exc)

    def _handle_shutdown(self, cmd: dict[str, Any]) -> dict[str, Any]:
        while self._drain_late_preempt_cmds():
            pass
        self._shutdown_requested = True
        with self._xfer_store_lock:
            for st_map in (self._packed_store, self._recv_store, self._compact_recv_pool, self._recv_pool_meta):
                st_map.clear()
        return self._ok_ack(cmd.get("cmd_id"), include_telemetry=False)

    def handle_command(self, cmd: dict[str, Any]) -> dict[str, Any] | None:
        op = cmd.get("op")
        if op == "SHUTDOWN":
            return self._handle_shutdown(cmd)
        if op in ("EXEC_AR", "EXEC_AR_PREEMPT"):
            stamped = dict(cmd)
            stamped.setdefault("_worker_recv_s", time.perf_counter())
            acks = self._execute_ar_cmds_and_ack([stamped], preempted_flag=(False if op == "EXEC_AR_PREEMPT" else None))
            return acks[-1] if acks else None
        return self._dispatch_xfer_cmd(cmd) if op in _XFER_OPS else self._dispatch_main_cmd(cmd)

    def step_once(self, timeout_s: float = 0.05) -> bool:
        if self._drain_late_preempt_cmds():
            return True
        if not self._xfer_thread_running:
            try:
                xcmd = self.xfer_cmd_q.get_nowait()
            except queue.Empty:
                xcmd = None
            if xcmd is not None:
                if xcmd.get("op") != "SHUTDOWN":
                    self._dispatch_xfer_cmd(xcmd)
                return True
        cmd = self._pop_next_main_cmd(timeout=timeout_s)
        if cmd is None:
            return False
        op = cmd.get("op")
        if op == "SHUTDOWN":
            self._handle_shutdown(cmd)
        elif op == "EXEC_AR":
            self._execute_ar_cmds_and_ack(self._collect_ar_batch(cmd))
        else:
            self._dispatch_main_cmd(cmd)
        return True

    def serve_forever(self) -> None:
        self._shutdown_requested = False
        xfer_thread = threading.Thread(target=self._serve_xfer_forever, name=f"ms_xfer_r{self.rank}", daemon=True)
        xfer_thread.start()
        try:
            while not self._shutdown_requested:
                self.step_once(timeout_s=0.02)
        finally:
            if xfer_thread.is_alive():
                self.xfer_cmd_q.put({"op": "SHUTDOWN"})
                xfer_thread.join(timeout=5.0)


class WorkerFleet(ABC):
    """Seam between `MorphServeClusterEngine` and worker instances (`mp.spawn` GPU, multi-node TCP, or in-process CPU)."""

    @abstractmethod
    def start(self, on_ack: Callable[[dict[str, Any]], None], on_worker_fault: Callable[[list[int], str], None] | None = None) -> dict[str, Any]: ...

    @abstractmethod
    def send(self, rank: int, payload: dict[str, Any]) -> None: ...

    @abstractmethod
    def shutdown(self) -> None: ...


class InProcessWorkerFleet(WorkerFleet):
    """Thin 1-node in-process `WorkerFleet` built atop `LocalNodeWorkerHost(backend='inproc_mem')`."""

    def __init__(self, policy: Any, adapter_factory: Callable[[int, Any], CPTGModelAdapter] | None = None, topology: ClusterTopologyProfile | None = None) -> None:
        self.policy = policy
        self.topology = topology or default_topology_for(int(policy.num_gpus), gpus_per_node=min(8, max(1, int(policy.num_gpus))))
        self.adapter_factory = adapter_factory
        self._host: Any = None

    def start(self, on_ack: Callable[[dict[str, Any]], None], on_worker_fault: Callable[[list[int], str], None] | None = None) -> dict[str, Any]:
        from pathlib import Path
        from .worker_proc import LocalNodeWorkerHost

        n = int(self.policy.num_gpus)
        self._host = LocalNodeWorkerHost(
            node_rank=0, gpus_per_node=n, policy=self.policy, model_dir=Path("."), bench_root=Path("."),
            backend="inproc_mem", on_ack=on_ack, on_worker_fault=on_worker_fault,
            topology=self.topology, adapter_factory=self.adapter_factory,
        )
        self._host.prepare_until_mesh()
        ready = self._host.finalize_mesh_and_start()
        return {
            "num_gpus": n, "policy": self.policy.policy_name,
            "host_shmem_delta_gib": float(ready.get("host_shmem_delta_gib", 0.0)),
            "workers": {int(r): info for r, info in (ready.get("workers") or {}).items()},
        }

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        assert self._host is not None, "InProcessWorkerFleet has not been started"
        self._host.send(rank, payload)

    def shutdown(self) -> None:
        if self._host is not None:
            self._host.shutdown()
            self._host = None


__all__ = ["InMemoryByteBus", "InMemoryPeerMesh", "InProcessWorkerFleet", "WorkerFleet", "WorkerRuntime"]
