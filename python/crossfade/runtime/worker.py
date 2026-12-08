"""Deep `ModelWorker`: 3-channel command loop (`main_q`, `preempt_q`, `xfer_q`) over narrow `ModelBackend`."""

from __future__ import annotations

from collections.abc import Callable
from multiprocessing import shared_memory
import queue
import threading
import time
from typing import Any

from ..config import MIB, ClusterConfig
from ..protocol import CHANNEL_MAIN, CHANNEL_PREEMPT, CHANNEL_XFER
from ..telemetry import GpuNvmlPoller, is_oom_exception
from .memory import HbmBudgetManager
from .preempt import ArDecodeTask, PreemptionController
from .vmm import H2dLock, NumaMirror, PeerTransport, TriPoolVmm


class ModelWorker:
    """Model-agnostic GPU worker owning OOM retry, pinning, paging, preemption, and state transfer."""

    def __init__(
        self,
        *,
        rank: int,
        config: ClusterConfig,
        backend: Any,
        transport: PeerTransport | None = None,
        ack_sink: Callable[[dict[str, Any]], None],
        pacer: H2dLock | None = None,
    ) -> None:
        self.rank = int(rank)
        self.config = config
        self.backend = backend
        self.transport = transport
        self.ack_sink = ack_sink
        self.pacer = pacer

        self.vmm: TriPoolVmm | None = None
        if config.vmm.use_vmm:
            simulated = config.model_family == "synthetic"
            self.vmm = TriPoolVmm(config.vmm, device=getattr(backend, "device_index", 0), simulated=simulated)
        self.budget = HbmBudgetManager(
            config.vmm,
            backend.memory_profile(),
            vmm=self.vmm,
            device_index=getattr(backend, "device_index", 0),
        )
        self.preempt = PreemptionController(
            config.preempt,
            num_layers=backend.num_dit_layers(),
            headroom_ok_fn=lambda: self.budget.available_kv_bytes(for_dit=False) >= backend.memory_profile().default_ar_demand_bytes,
        )
        self.backend.bind_runtime(vmm=self.vmm, budget=self.budget, preempt=self.preempt, pacer=self.pacer)

        self._poller = GpuNvmlPoller(device=getattr(backend, "device_index", 0), rank=rank)
        self._main_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._preempt_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._xfer_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stop = threading.Event()
        self._seq = 0
        self._packed: dict[str, tuple[bytes, dict[str, Any]]] = {}
        self._recv_bufs: dict[str, bytearray] = {}
        self._stream_leases: dict[str, Any] = {}
        self._stream_recvs: dict[str, dict[str, Any]] = {}
        self._threads: list[threading.Thread] = []

    @property
    def total_mirror_bytes(self) -> int:
        return int(self.backend.total_mirror_bytes())

    def attach_expert_mirror(self, mirror: NumaMirror | None, *, populate: bool) -> None:
        self.backend.attach_expert_mirror(mirror, populate=populate)

    def set_transport(self, transport: PeerTransport) -> None:
        self.transport = transport

    def warmup_and_snapshot(self) -> dict[str, Any]:
        self._poller.start()
        self.backend.warmup()
        self._seq += 1
        return {
            "rank": self.rank,
            "resident_alpha": round(float(self.backend.resident_alpha()), 4),
            "kv_free_bytes": int(self.budget.available_kv_bytes()),
            "pt_free_bytes": int(self.budget.available_kv_bytes()),
            "supports_stream_transfer": bool(self.backend.supports_stream_transfer()),
            "telemetry_seq": self._seq,
        }

    def enqueue(self, msg: dict[str, Any]) -> None:
        ch = str(msg.get("channel", CHANNEL_MAIN))
        if ch == CHANNEL_PREEMPT:
            self._preempt_q.put(msg)
        elif ch == CHANNEL_XFER:
            self._xfer_q.put(msg)
        else:
            self._main_q.put(msg)

    def _emit_ack(self, cmd_id: str, payload: dict[str, Any]) -> None:
        self._seq += 1
        out = {
            "cmd_id": cmd_id,
            "rank": self.rank,
            "resident_alpha": round(float(self.backend.resident_alpha()), 4),
            "kv_free_bytes": int(self.budget.available_kv_bytes()),
            "telemetry_seq": self._seq,
            **payload,
        }
        self.ack_sink(out)

    def _run_with_oom_retry(self, ctx_id: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Single unified OOM retry & headroom reclaim loop replacing per-adapter copy-paste."""
        for attempt in range(2):
            try:
                with self.budget.pin_context(ctx_id):
                    return fn()
            except Exception as exc:
                if not is_oom_exception(exc) or attempt == 1:
                    return {"status": "oom" if is_oom_exception(exc) else "error", "error": f"{type(exc).__name__}: {exc}"}
                self.budget.reclaim_headroom(512 * MIB, exclude_ctx_ids=(ctx_id,))
        return {"status": "oom", "error": "oom_exhausted"}

    def _handle_ar(self, msg: dict[str, Any]) -> None:
        cid, ctx_id = str(msg.get("cmd_id", "")), str(msg.get("ctx_id", ""))
        if msg.get("preemptive") and self.config.preempt.enabled:
            res_box: dict[str, Any] = {}
            step_iter = self.backend.begin_ar_decode(
                ctx_id=ctx_id,
                prompt=str(msg.get("prompt", "")),
                image_paths=tuple(msg.get("image_paths") or ()),
                use_prev_image=bool(msg.get("use_prev_image", False)),
                max_tokens=int(msg.get("max_ar_tokens", 48)),
                prepare_for_dit=bool(msg.get("prepare_for_dit", False)),
            )
            task = ArDecodeTask(
                req_id=cid,
                ctx_id=ctx_id,
                max_tokens=int(msg.get("max_ar_tokens", 48)),
                tpot_slo_ms=float(msg.get("tpot_slo_ms", self.config.preempt.tpot_slo_ms)),
                step_fn=step_iter["step_fn"],
                rollback_fn=step_iter.get("rollback_fn"),
            )
            self.preempt.submit_ar(task)
            task.done_event.wait(timeout=300.0)
            if task.error:
                res_box = {"status": "oom" if "oom" in task.error.lower() else "error", "error": task.error}
            else:
                final = step_iter["finalize_fn"](task.generated_tokens)
                res_box = {
                    "status": "ok",
                    "ttft_ms": task.ttft_ms(),
                    "tpots_ms": task.tpots_ms(),
                    "yields": self.preempt.yields_total,
                    **final,
                }
            self._emit_ack(cid, res_box)
            return

        res = self._run_with_oom_retry(
            ctx_id,
            lambda: self.backend.run_ar(
                ctx_id=ctx_id,
                prompt=str(msg.get("prompt", "")),
                image_paths=tuple(msg.get("image_paths") or ()),
                use_prev_image=bool(msg.get("use_prev_image", False)),
                max_tokens=int(msg.get("max_ar_tokens", 48)),
                prepare_for_dit=bool(msg.get("prepare_for_dit", False)),
            ),
        )
        self._emit_ack(cid, res)

    def _handle_dit(self, msg: dict[str, Any]) -> None:
        cid, ctx_id = str(msg.get("cmd_id", "")), str(msg.get("ctx_id", ""))
        y_before = self.preempt.yields_total
        yt_before = self.preempt.yield_time_ms_total
        res = self._run_with_oom_retry(
            ctx_id,
            lambda: self.backend.run_dit(
                ctx_id=ctx_id,
                prompt=str(msg.get("prompt", "")),
                height=int(msg.get("height", 512)),
                width=int(msg.get("width", 512)),
                dit_steps=int(msg.get("dit_steps", 20)),
                seed=int(msg.get("seed", 42)),
                image_paths=tuple(msg.get("image_paths") or ()),
                use_prev_image=bool(msg.get("use_prev_image", False)),
                save_image_path=str(msg.get("save_image_path", "")),
            ),
        )
        if res.get("status") == "ok":
            res["yields"] = self.preempt.yields_total - y_before
            res["preempt_yield_ms"] = round(self.preempt.yield_time_ms_total - yt_before, 2)
            if msg.get("release_after_dit"):
                self.backend.release_context(ctx_id)
                self.budget.unregister_cache(ctx_id)
        self._emit_ack(cid, res)

    def _handle_preempt_loop(self) -> None:
        while not self._stop.is_set():
            try:
                msg = self._preempt_q.get(timeout=0.05)
            except queue.Empty:
                continue
            op = msg.get("op", "")
            cid = str(msg.get("cmd_id", ""))
            if op == "RUN_AR":
                threading.Thread(target=self._handle_ar, args=(msg,), daemon=True).start()
            elif op == "RELEASE_CTX":
                ctx_id = str(msg.get("ctx_id", ""))
                self.backend.release_context(ctx_id)
                self.budget.unregister_cache(ctx_id)
                if msg.get("expect_ack", True):
                    self._emit_ack(cid, {"status": "ok"})
            elif op == "MARK_THINKING":
                ctx_id = str(msg.get("ctx_id", ""))
                self.backend.mark_thinking(ctx_id)
                if msg.get("expect_ack", False):
                    self._emit_ack(cid, {"status": "ok"})
            elif op == "RECLAIM_HEADROOM":
                freed = self.budget.reclaim_headroom(int(msg.get("needed_bytes", 512 * MIB)))
                self._emit_ack(cid, {"status": "ok", "reclaimed_bytes": freed})

    def _handle_xfer_loop(self) -> None:
        while not self._stop.is_set():
            try:
                msg = self._xfer_q.get(timeout=0.05)
            except queue.Empty:
                continue
            op, cid = str(msg.get("op", "")), str(msg.get("cmd_id", ""))
            try:
                if op == "PACK_CTX":
                    raw, meta = self.backend.pack_context(
                        str(msg["ctx_id"]), release_after_pack=bool(msg.get("release_after_pack", False))
                    )
                    pid = f"pk_{self.rank}_{cid}"
                    self._packed[pid] = (raw, meta)
                    self._emit_ack(cid, {"status": "ok", "packed_id": pid, "meta": meta})
                elif op == "ALLOC_RECV_BUF":
                    rid = f"rv_{self.rank}_{cid}"
                    self._recv_bufs[rid] = bytearray(int(msg.get("nbytes", 0)))
                    self._emit_ack(cid, {"status": "ok", "recv_id": rid})
                elif op == "SEND_NCCL":
                    raw, _meta = self._packed.pop(str(msg["packed_id"]))
                    ms = self.transport.send_bytes(raw, int(msg["dst_rank"])) if self.transport is not None else 0.0
                    self._emit_ack(cid, {"status": "ok", "ship_ms": round(ms, 2)})
                elif op == "RECV_NCCL":
                    rid = str(msg["recv_id"])
                    nbytes = len(self._recv_bufs[rid])
                    if self.transport is not None:
                        data, ms = self.transport.recv_bytes(nbytes, int(msg["src_rank"]))
                        self._recv_bufs[rid] = bytearray(data)
                    else:
                        ms = 0.0
                    self._emit_ack(cid, {"status": "ok", "ship_ms": round(ms, 2)})
                elif op == "UNPACK_CTX":
                    buf = bytes(self._recv_bufs.pop(str(msg["recv_id"])))
                    self.backend.unpack_context(str(msg["new_ctx_id"]), buf, msg.get("meta") or {})
                    self._emit_ack(cid, {"status": "ok"})
                elif op == "DROP_PACKED_CTX":
                    self._packed.pop(str(msg.get("packed_id", "")), None)
                    self._emit_ack(cid, {"status": "ok"})
                elif op == "DROP_RECV_BUF":
                    self._recv_bufs.pop(str(msg.get("recv_id", "")), None)
                    self._emit_ack(cid, {"status": "ok"})
                elif op == "SEND_SHM":
                    raw, meta = self.backend.pack_context(
                        str(msg["ctx_id"]), release_after_pack=bool(msg.get("release_after_send", False))
                    )
                    shm = shared_memory.SharedMemory(name=str(msg["shm_name"]), create=True, size=max(1, len(raw)))
                    shm.buf[: len(raw)] = raw
                    shm.close()
                    self._emit_ack(cid, {"status": "ok", "bytes": len(raw), "meta": meta})
                elif op == "RECV_SHM":
                    shm = shared_memory.SharedMemory(name=str(msg["shm_name"]), create=False)
                    try:
                        total_b = int((msg.get("meta") or {}).get("total_bytes", shm.size))
                        raw = bytes(shm.buf[:total_b])
                    finally:
                        shm.close()
                        shm.unlink()
                    self.backend.unpack_context(str(msg["new_ctx_id"]), raw, msg.get("meta") or {})
                    self._emit_ack(cid, {"status": "ok"})
                else:
                    self._emit_ack(cid, {"status": "error", "error": f"unsupported xfer op={op}"})
            except Exception as exc:
                self._emit_ack(cid, {"status": "oom" if is_oom_exception(exc) else "error", "error": f"{type(exc).__name__}: {exc}"})

    def serve_forever(self) -> None:
        """Start preempt + xfer helper threads and run the main GPU compute loop until `SHUTDOWN`."""
        t_pre = threading.Thread(target=self._handle_preempt_loop, name=f"cf-pre-r{self.rank}", daemon=True)
        t_xf = threading.Thread(target=self._handle_xfer_loop, name=f"cf-xf-r{self.rank}", daemon=True)
        self._threads = [t_pre, t_xf]
        t_pre.start()
        t_xf.start()

        while not self._stop.is_set():
            try:
                msg = self._main_q.get(timeout=0.05)
            except queue.Empty:
                if self.preempt.pending_ar_count() > 0:
                    self.preempt.drain_all_ar()
                continue
            op = msg.get("op", "")
            if op == "SHUTDOWN":
                self._stop.set()
                break
            if op == "RUN_AR":
                self._handle_ar(msg)
            elif op == "RUN_DIT":
                self._handle_dit(msg)
            elif op == "GET_STATS":
                nv = self._poller.snapshot()
                vmm_mib = round(self.vmm.stats().pool_total_bytes / MIB, 2) if self.vmm is not None else 0.0
                self._emit_ack(
                    str(msg.get("cmd_id", "")),
                    {
                        "status": "ok",
                        "peak_reserved_mib": float(self.backend.peak_reserved_mib()),
                        "peak_nvml_mib": float(nv["peak_used_mib"]),
                        "vmm_pool_mib": vmm_mib,
                        "vae_scope_calls": self.budget.vae_scope_calls,
                        "kv_reclaims": self.budget.kv_reclaims,
                    },
                )
            else:
                self._emit_ack(str(msg.get("cmd_id", "")), {"status": "error", "error": f"unknown op={op}"})

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._poller.stop()
        self.preempt.close()
        try:
            self.backend.close()
        finally:
            if self.vmm is not None:
                self.vmm.close()
