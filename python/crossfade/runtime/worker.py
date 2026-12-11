"""Deep `ModelWorker`: 3-channel command loop (`main_q`, `preempt_q`, `xfer_q`) over narrow `ModelBackend`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import inspect
from multiprocessing import shared_memory
import queue
import threading
import time
from typing import Any

from ..config import MIB, ClusterConfig
from ..protocol import CHANNEL_MAIN, CHANNEL_PREEMPT, CHANNEL_XFER
from ..telemetry import GpuNvmlPoller, is_oom_exception
from .memory import HbmBudgetManager, compute_vmm_max_pool_bytes, resolve_vmm_pool_sizes
from .preempt import ArDecodeTask, PreemptionController
from .vmm import H2dLock, NumaMirror, PeerTransport, TriPoolVmm


def copy_views_to_chunk(views: Sequence[Any], byte_offset: int, dst_buf: Any) -> int:
    """Copy `dst_buf.numel()` bytes starting at `byte_offset` across flat `uint8` tensor views into `dst_buf`."""
    need = int(dst_buf.numel())
    if need <= 0:
        return 0
    written = 0
    cursor = 0
    for v in views:
        v_len = int(v.numel())
        if cursor + v_len <= byte_offset:
            cursor += v_len
            continue
        v_start = max(0, byte_offset - cursor)
        take = min(v_len - v_start, need - written)
        if take > 0:
            src_slice = v[v_start : v_start + take]
            dst_buf[written : written + take].copy_(src_slice, non_blocking=bool(getattr(dst_buf, "is_cuda", False)))
            written += take
        cursor += v_len
        if written >= need:
            break
    return written


def copy_chunk_to_views(views: Sequence[Any], byte_offset: int, src_buf: Any) -> int:
    """Scatter `src_buf.numel()` bytes starting at `byte_offset` from `src_buf` into flat `uint8` destination views."""
    need = int(src_buf.numel())
    if need <= 0:
        return 0
    copied = 0
    cursor = 0
    for v in views:
        v_len = int(v.numel())
        if cursor + v_len <= byte_offset:
            cursor += v_len
            continue
        v_start = max(0, byte_offset - cursor)
        take = min(v_len - v_start, need - copied)
        if take > 0:
            v[v_start : v_start + take].copy_(
                src_buf[copied : copied + take],
                non_blocking=bool(getattr(v, "is_cuda", False)),
            )
            copied += take
        cursor += v_len
        if copied >= need:
            break
    return copied


class ModelWorker:
    """Model-agnostic GPU worker owning OOM retry, pinning, paging, preemption, and NCCL/streaming state transfer."""

    def __init__(
        self,
        *,
        rank: int,
        config: ClusterConfig,
        backend: Any,
        transport: PeerTransport | None = None,
        ack_sink: Callable[[dict[str, Any]], None],
        pacer: H2dLock | None = None,
        defer_expert_bind: bool = False,
    ) -> None:
        self.rank = int(rank)
        self.config = config
        self.backend = backend
        self.transport = transport
        self.ack_sink = ack_sink
        self.pacer = pacer
        self.device_index = int(getattr(backend, "device_index", 0))

        mem_profile = backend.memory_profile()
        resolved_vmm = resolve_vmm_pool_sizes(
            config.vmm,
            total_mirror_bytes=int(backend.total_mirror_bytes()),
            default_ar_demand_bytes=int(mem_profile.default_ar_demand_bytes),
        )
        self.vmm: TriPoolVmm | None = None
        if resolved_vmm.use_vmm:
            prep_vmm = getattr(backend, "prepare_for_vmm_init", None)
            if callable(prep_vmm):
                prep_sig = inspect.signature(prep_vmm)
                if "resolved_vmm" in prep_sig.parameters:
                    prep_vmm(resolved_vmm=resolved_vmm)
                else:
                    prep_vmm()
            simulated = config.model_family == "synthetic"
            max_pool_bytes = compute_vmm_max_pool_bytes(
                resolved_vmm, mem_profile, device_index=self.device_index, simulated=simulated
            )
            self.vmm = TriPoolVmm(
                resolved_vmm,
                device=self.device_index,
                simulated=simulated,
                max_pool_bytes=max_pool_bytes,
            )
        self.budget = HbmBudgetManager(
            resolved_vmm,
            mem_profile,
            vmm=self.vmm,
            device_index=self.device_index,
        )
        sublayer_mods = (
            backend.sublayer_boundary_modules() if hasattr(backend, "sublayer_boundary_modules") else []
        )
        self.preempt = PreemptionController(
            config.preempt,
            num_layers=backend.num_dit_layers(),
            headroom_ok_fn=lambda: self.budget.available_kv_bytes(for_dit=False) >= mem_profile.default_ar_demand_bytes,
            hbm_batch_cap_fn=lambda: max(
                1, int(self.budget.available_kv_bytes(for_dit=False) // max(1, mem_profile.default_ar_demand_bytes))
            ),
            has_sublayer_boundaries=bool(sublayer_mods),
        )

        bind_sig = inspect.signature(self.backend.bind_runtime)
        if "defer_expert_bind" in bind_sig.parameters:
            self.backend.bind_runtime(
                vmm=self.vmm,
                budget=self.budget,
                preempt=self.preempt,
                pacer=self.pacer,
                defer_expert_bind=bool(defer_expert_bind),
            )
        else:
            self.backend.bind_runtime(vmm=self.vmm, budget=self.budget, preempt=self.preempt, pacer=self.pacer)

        self._poller = GpuNvmlPoller(device=self.device_index, rank=rank)
        self._main_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._preempt_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._xfer_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stop = threading.Event()
        self._seq_lock = threading.Lock()
        self._seq = 0
        self._xfer_store_lock = threading.Lock()
        self._xfer_buf_lock = threading.RLock()
        self._packed: dict[str, tuple[Any, dict[str, Any], Any]] = {}
        self._recv_bufs: dict[str, Any] = {}
        self._stream_leases: dict[str, tuple[str, list[Any], int, Any]] = {}
        self._stream_recvs: dict[str, tuple[str, Any, list[Any], dict[str, Any]]] = {}
        self._xfer_send_buf: Any = None
        self._xfer_recv_buf: Any = None
        self._threads: list[threading.Thread] = []

    @property
    def total_mirror_bytes(self) -> int:
        return int(self.backend.total_mirror_bytes())

    def attach_expert_mirror(self, mirror: NumaMirror | None, *, populate: bool) -> None:
        sig = inspect.signature(self.backend.attach_expert_mirror)
        if "pacer" in sig.parameters:
            self.backend.attach_expert_mirror(mirror, populate=populate, pacer=self.pacer)
        else:
            self.backend.attach_expert_mirror(mirror, populate=populate)

    def set_transport(self, transport: PeerTransport) -> None:
        self.transport = transport

    def _cuda_device(self) -> Any:
        import torch

        if torch.cuda.is_available() and self.config.model_family != "synthetic":
            return torch.device(f"cuda:{self.device_index}")
        return torch.device("cpu")

    def _ensure_thread_cuda_device(self) -> None:
        if self.config.model_family == "synthetic":
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.set_device(self.device_index)
        except Exception:
            pass

    def _ensure_xfer_buf(self, kind: str, need_cap: int) -> None:
        """Pre-allocate reusable streaming transfer buffer BEFORE paired NCCL begins."""
        if need_cap <= 0 or self.transport is None:
            return
        use_gpu_wire = self._use_gpu_tensor_wire()
        if kind == "recv" and not use_gpu_wire:
            return
        import torch

        dev = self._cuda_device() if use_gpu_wire else torch.device("cpu")
        attr = "_xfer_send_buf" if kind == "send" else "_xfer_recv_buf"
        with self._xfer_buf_lock:
            cur = getattr(self, attr)
            if cur is not None and int(cur.numel()) >= need_cap and cur.device == dev:
                return
            for attempt in range(2):
                try:
                    setattr(self, attr, torch.empty((need_cap,), dtype=torch.uint8, device=dev))
                    return
                except Exception as exc:
                    if not is_oom_exception(exc) or attempt == 1:
                        raise
                    self.budget.reclaim_headroom(need_cap)

    def _use_gpu_tensor_wire(self) -> bool:
        return bool(self.transport is not None and getattr(self.transport, "is_nccl", False))

    def warmup_and_snapshot(self) -> dict[str, Any]:
        self._poller.start()
        self.backend.warmup()
        self.budget.calibrate_driver_reserve()
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        gen_exp_fn = getattr(self.backend, "gen_expert_bytes", None)
        gen_exp_bytes = int(gen_exp_fn()) if callable(gen_exp_fn) else int(self.backend.total_mirror_bytes())
        mem_prof = self.backend.memory_profile()
        return {
            "rank": self.rank,
            "resident_alpha": round(float(self.backend.resident_alpha()), 4),
            "kv_free_bytes": int(self.budget.available_kv_bytes()),
            "pt_free_bytes": int(self.budget.available_pt_bytes()),
            "supports_stream_transfer": bool(self.backend.supports_stream_transfer()),
            "telemetry_seq": seq,
            "gen_expert_bytes": gen_exp_bytes,
            "num_dit_layers": int(self.backend.num_dit_layers()),
            "min_ar_kv_bytes": int(mem_prof.default_ar_demand_bytes),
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
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        out = {
            "cmd_id": cmd_id,
            "rank": self.rank,
            "resident_alpha": round(float(self.backend.resident_alpha()), 4),
            "kv_free_bytes": int(self.budget.available_kv_bytes()),
            "pt_free_bytes": int(self.budget.available_pt_bytes()),
            "telemetry_seq": seq,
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
                self.budget.reclaim_headroom(None, exclude_ctx_ids=(ctx_id,))
        return {"status": "oom", "error": "oom_exhausted"}

    def _handle_ar(self, msg: dict[str, Any]) -> None:
        self._ensure_thread_cuda_device()
        cid, ctx_id = str(msg.get("cmd_id", "")), str(msg.get("ctx_id", ""))
        if msg.get("preemptive") and self.config.preempt.enabled:
            # Pin `ctx_id` for the full preemptive AR lifecycle and run prepare/step/finalize strictly on the
            # main GPU thread inside `PreemptionController` so CUDA contexts never race across threads.
            prompt_str = str(msg.get("prompt", ""))
            img_paths = tuple(msg.get("image_paths") or ())
            use_prev = bool(msg.get("use_prev_image", False))
            raw_ttft = float(msg.get("ttft_slo_ms") or 0.0)
            ttft_slo = raw_ttft if raw_ttft > 0.0 else float(self.config.preempt.ttft_slo_ms)
            raw_n_in = int(msg.get("n_in_tokens") or 0)
            if raw_n_in > 0:
                n_in_tokens = raw_n_in
            else:
                n_imgs = len(img_paths) + (1 if use_prev else 0)
                n_in_tokens = max(1, len(prompt_str) // 4) + n_imgs * 256
            with self.budget.pin_context(ctx_id):
                task = ArDecodeTask(
                    req_id=cid,
                    ctx_id=ctx_id,
                    max_tokens=int(msg.get("max_ar_tokens", 48)),
                    tpot_slo_ms=float(msg.get("tpot_slo_ms", self.config.preempt.tpot_slo_ms)),
                    ttft_slo_ms=ttft_slo,
                    n_in_tokens=n_in_tokens,
                    prepare_fn=lambda: self.backend.begin_ar_decode(
                        ctx_id=ctx_id,
                        prompt=prompt_str,
                        image_paths=img_paths,
                        use_prev_image=use_prev,
                        max_tokens=int(msg.get("max_ar_tokens", 48)),
                        prepare_for_dit=bool(msg.get("prepare_for_dit", False)),
                    ),
                )
                self.preempt.submit_ar(task)
                done = task.done_event.wait(timeout=300.0)
                if not done:
                    res_box: dict[str, Any] = {"status": "error", "error": "preemptive AR wait timeout"}
                elif task.error:
                    low_err = task.error.lower()
                    is_oom = ("oom" in low_err) or ("out of memory" in low_err) or ("outofmemory" in low_err)
                    res_box = {"status": "oom" if is_oom else "error", "error": task.error}
                else:
                    fr = dict(task.final_result)
                    if "ttft_ms" in fr:
                        # Atomic streamer backend (e.g., InternVL-U HF .generate()): add pre-step wait to true token-0 TTFT.
                        step_s = float(fr.pop("step_start_s", task.arrival_s))
                        pre_wait_ms = max(0.0, (step_s - task.arrival_s) * 1000.0)
                        fr["ttft_ms"] = round(pre_wait_ms + float(fr["ttft_ms"]), 2)
                    diag = self.preempt.diagnostics()
                    res_box = {
                        "status": "ok",
                        "ttft_ms": task.ttft_ms(),
                        "tpots_ms": task.tpots_ms(),
                        "yields": self.preempt.yields_total,
                        **(
                            {"ar_a_ms": float(diag["ar_a_ms"]), "ar_b_ms": float(diag["ar_b_ms"])}
                            if diag.get("ar_a_init")
                            else {}
                        ),
                        **fr,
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
        self._ensure_thread_cuda_device()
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
                raw_need = msg.get("needed_bytes")
                need_arg = int(raw_need) if raw_need is not None and int(raw_need) > 0 else None
                freed = self.budget.reclaim_headroom(need_arg)
                self._emit_ack(cid, {"status": "ok", "reclaimed_bytes": freed})

    def _ensure_gpu_u8_tensor(self, raw: Any) -> Any:
        import torch

        dev = self._cuda_device()
        if torch.is_tensor(raw):
            t = raw.detach().contiguous().view(torch.uint8).reshape(-1)
            return t if t.device == dev else t.to(dev)
        b = bytes(raw)
        if not b:
            return torch.empty((0,), dtype=torch.uint8, device=dev)
        return torch.frombuffer(bytearray(b), dtype=torch.uint8).to(dev)

    def _handle_stream_send(self, msg: dict[str, Any]) -> dict[str, Any]:
        stream_id = str(msg["stream_id"])
        dst_rank = int(msg["dst_rank"])
        chunk_bytes = max(1024, int(msg.get("chunk_bytes", 64 * MIB)))
        with self._xfer_store_lock:
            _ctx_id, views, total_bytes, ready_ev = self._stream_leases.pop(stream_id)
        ship_ms = 0.0
        if total_bytes > 0 and self.transport is not None:
            import torch

            use_gpu_wire = self._use_gpu_tensor_wire()
            dev = self._cuda_device() if use_gpu_wire else torch.device("cpu")
            need_cap = min(chunk_bytes, total_bytes)
            if ready_ev is not None and hasattr(ready_ev, "synchronize"):
                ready_ev.synchronize()
            with self._xfer_buf_lock:
                if (
                    self._xfer_send_buf is None
                    or int(self._xfer_send_buf.numel()) < need_cap
                    or self._xfer_send_buf.device != dev
                ):
                    self._xfer_send_buf = torch.empty((need_cap,), dtype=torch.uint8, device=dev)
                off = 0
                while off < total_bytes:
                    n = min(chunk_bytes, total_bytes - off)
                    chunk = self._xfer_send_buf[:n]
                    copy_views_to_chunk(views, off, chunk)
                    if use_gpu_wire:
                        if chunk.is_cuda:
                            torch.cuda.current_stream(dev).synchronize()
                        ship_ms += float(self.transport.send_tensor(chunk, dst_rank))
                    else:
                        ship_ms += float(self.transport.send_bytes(chunk.detach().cpu().numpy().tobytes(), dst_rank))
                    off += n
        return {"status": "ok", "ship_ms": round(ship_ms, 2), "bytes": int(total_bytes)}

    def _handle_stream_recv(self, msg: dict[str, Any]) -> dict[str, Any]:
        recv_id = str(msg["recv_id"])
        src_rank = int(msg["src_rank"])
        chunk_bytes = max(1024, int(msg.get("chunk_bytes", 64 * MIB)))
        with self._xfer_store_lock:
            _new_cid, _partial, views, meta = self._stream_recvs[recv_id]
        total_bytes = int(meta.get("total_bytes", 0))
        ship_ms = 0.0
        if total_bytes > 0 and self.transport is not None:
            import torch

            use_gpu_wire = self._use_gpu_tensor_wire()
            dev = self._cuda_device() if use_gpu_wire else torch.device("cpu")
            need_cap = min(chunk_bytes, total_bytes)
            with self._xfer_buf_lock:
                if use_gpu_wire and (
                    self._xfer_recv_buf is None
                    or int(self._xfer_recv_buf.numel()) < need_cap
                    or self._xfer_recv_buf.device != dev
                ):
                    self._xfer_recv_buf = torch.empty((need_cap,), dtype=torch.uint8, device=dev)
                off = 0
                while off < total_bytes:
                    n = min(chunk_bytes, total_bytes - off)
                    if use_gpu_wire:
                        chunk = self._xfer_recv_buf[:n]
                        ship_ms += float(self.transport.recv_tensor(chunk, src_rank))
                        copy_chunk_to_views(views, off, chunk)
                        if chunk.is_cuda:
                            torch.cuda.current_stream(dev).synchronize()
                    else:
                        raw_b, cms = self.transport.recv_bytes(n, src_rank)
                        ship_ms += float(cms)
                        src_t = torch.frombuffer(bytearray(raw_b), dtype=torch.uint8)
                        copy_chunk_to_views(views, off, src_t)
                    off += n
        return {
            "status": "ok",
            "recv_id": recv_id,
            "ship_ms": round(ship_ms, 2),
            "bytes": int(meta.get("logical_bytes", total_bytes)),
        }

    def _handle_xfer_cmd(self, msg: dict[str, Any]) -> None:
        op, cid = str(msg.get("op", "")), str(msg.get("cmd_id", ""))
        try:
            if op == "PACK_CTX":
                raw, meta = self.backend.pack_context(
                    str(msg["ctx_id"]), release_after_pack=bool(msg.get("release_after_pack", False))
                )
                ready_ev = None
                payload: Any = raw
                if self._use_gpu_tensor_wire():
                    import torch

                    payload = self._ensure_gpu_u8_tensor(raw)
                    if payload.is_cuda:
                        ready_ev = torch.cuda.current_stream(payload.device).record_event()
                pid = f"pk_{self.rank}_{cid}"
                with self._xfer_store_lock:
                    self._packed[pid] = (payload, meta, ready_ev)
                self._emit_ack(cid, {"status": "ok", "packed_id": pid, "meta": meta})
            elif op == "ALLOC_RECV_BUF":
                rid = f"rv_{self.rank}_{cid}"
                nbytes = max(0, int(msg.get("nbytes", 0)))
                if self._use_gpu_tensor_wire():
                    import torch

                    buf: Any = torch.empty((nbytes,), dtype=torch.uint8, device=self._cuda_device())
                else:
                    buf = bytearray(nbytes)
                with self._xfer_store_lock:
                    self._recv_bufs[rid] = buf
                self._emit_ack(cid, {"status": "ok", "recv_id": rid})
            elif op == "SEND_NCCL":
                with self._xfer_store_lock:
                    payload, _meta, ready_ev = self._packed.pop(str(msg["packed_id"]))
                if ready_ev is not None and hasattr(ready_ev, "synchronize"):
                    ready_ev.synchronize()
                if self.transport is None:
                    ms = 0.0
                elif self._use_gpu_tensor_wire():
                    ms = float(self.transport.send_tensor(payload, int(msg["dst_rank"])))
                else:
                    raw_b = payload.detach().cpu().numpy().tobytes() if hasattr(payload, "detach") else bytes(payload)
                    ms = float(self.transport.send_bytes(raw_b, int(msg["dst_rank"])))
                self._emit_ack(cid, {"status": "ok", "ship_ms": round(ms, 2)})
            elif op == "RECV_NCCL":
                rid = str(msg["recv_id"])
                with self._xfer_store_lock:
                    buf = self._recv_bufs[rid]
                if self.transport is None:
                    ms = 0.0
                elif self._use_gpu_tensor_wire():
                    ms = float(self.transport.recv_tensor(buf, int(msg["src_rank"])))
                else:
                    data, ms = self.transport.recv_bytes(len(buf), int(msg["src_rank"]))
                    with self._xfer_store_lock:
                        self._recv_bufs[rid] = bytearray(data)
                self._emit_ack(cid, {"status": "ok", "ship_ms": round(ms, 2)})
            elif op == "UNPACK_CTX":
                with self._xfer_store_lock:
                    buf = self._recv_bufs.pop(str(msg["recv_id"]))
                raw_b = buf.detach().cpu().numpy().tobytes() if hasattr(buf, "detach") else bytes(buf)
                self.backend.unpack_context(str(msg["new_ctx_id"]), raw_b, msg.get("meta") or {})
                self._emit_ack(cid, {"status": "ok"})
            elif op == "DROP_PACKED_CTX":
                with self._xfer_store_lock:
                    self._packed.pop(str(msg.get("packed_id", "")), None)
                self._emit_ack(cid, {"status": "ok"})
            elif op == "DROP_RECV_BUF":
                with self._xfer_store_lock:
                    self._recv_bufs.pop(str(msg.get("recv_id", "")), None)
                self._emit_ack(cid, {"status": "ok"})
            elif op == "PIN_STREAM_CTX":
                ctx_id = str(msg["ctx_id"])
                chunk_bytes = max(1024, int(msg.get("chunk_bytes", 64 * MIB)))
                prep_fn = getattr(self.backend, "prepare_stream_send", None)
                if not callable(prep_fn):
                    self._emit_ack(cid, {"status": "error", "error": "stream_send_unsupported"})
                    return
                meta, views = prep_fn(ctx_id, include_cfg_dup=bool(msg.get("include_cfg_dup", False)))
                total_b = int(meta.get("total_bytes", 0))
                try:
                    if total_b > 0:
                        self._ensure_xfer_buf("send", min(chunk_bytes, total_b))
                except BaseException:
                    fin_fn = getattr(self.backend, "finish_stream_send", None)
                    if callable(fin_fn):
                        fin_fn(ctx_id, release_ctx=False)
                    raise
                ready_ev = None
                first_cuda = next((v for v in views if getattr(v, "is_cuda", False)), None)
                if first_cuda is not None:
                    import torch

                    ready_ev = torch.cuda.current_stream(first_cuda.device).record_event()
                stream_id = f"st_{self.rank}_{cid}"
                with self._xfer_store_lock:
                    self._stream_leases[stream_id] = (ctx_id, list(views), total_b, ready_ev)
                self._emit_ack(cid, {"status": "ok", "stream_id": stream_id, "meta": meta})
            elif op == "PREP_STREAM_RECV":
                new_ctx_id = str(msg["new_ctx_id"])
                chunk_bytes = max(1024, int(msg.get("chunk_bytes", 64 * MIB)))
                meta = msg.get("meta") or {}
                prep_recv_fn = getattr(self.backend, "prepare_stream_recv", None)
                if not callable(prep_recv_fn):
                    self._emit_ack(cid, {"status": "error", "error": "stream_recv_unsupported"})
                    return
                partial, views = prep_recv_fn(new_ctx_id, meta)
                total_b = int(meta.get("total_bytes", 0))
                try:
                    if total_b > 0:
                        self._ensure_xfer_buf("recv", min(chunk_bytes, total_b))
                except BaseException:
                    abort_fn = getattr(self.backend, "abort_stream_recv", None)
                    if callable(abort_fn):
                        abort_fn(new_ctx_id, partial)
                    raise
                recv_id = f"srv_{self.rank}_{cid}"
                with self._xfer_store_lock:
                    self._stream_recvs[recv_id] = (new_ctx_id, partial, list(views), meta)
                self._emit_ack(cid, {"status": "ok", "recv_id": recv_id})
            elif op == "STREAM_SEND_NCCL":
                self._emit_ack(cid, self._handle_stream_send(msg))
            elif op == "STREAM_RECV_NCCL":
                self._emit_ack(cid, self._handle_stream_recv(msg))
            elif op == "COMMIT_STREAM_RECV":
                recv_id = str(msg["recv_id"])
                with self._xfer_store_lock:
                    new_ctx_id, partial, views, meta = self._stream_recvs.pop(recv_id)
                del views
                commit_fn = getattr(self.backend, "commit_stream_recv", None)
                logical_b = int(commit_fn(new_ctx_id, partial, meta)) if callable(commit_fn) else int(meta.get("logical_bytes", 0))
                self._emit_ack(cid, {"status": "ok", "bytes": logical_b})
            elif op == "DROP_STREAM_RECV":
                recv_id = str(msg.get("recv_id", ""))
                with self._xfer_store_lock:
                    entry = self._stream_recvs.pop(recv_id, None)
                if entry is not None:
                    abort_fn = getattr(self.backend, "abort_stream_recv", None)
                    if callable(abort_fn):
                        abort_fn(entry[0], entry[1])
                self._emit_ack(cid, {"status": "ok"})
            elif op == "UNPIN_STREAM_CTX":
                ctx_id = str(msg["ctx_id"])
                stream_id = msg.get("stream_id")
                release_ctx = bool(msg.get("release_ctx", False))
                if stream_id is not None:
                    with self._xfer_store_lock:
                        self._stream_leases.pop(str(stream_id), None)
                fin_fn = getattr(self.backend, "finish_stream_send", None)
                if callable(fin_fn):
                    fin_fn(ctx_id, release_ctx=release_ctx)
                elif release_ctx:
                    self.backend.release_context(ctx_id)
                self._emit_ack(cid, {"status": "ok"})
            elif op == "ENSURE_CTX_RESIDENT":
                ctx_id = str(msg["ctx_id"])
                fn = getattr(self.backend, "ensure_ctx_resident", None)
                kv_b = int(fn(ctx_id)) if callable(fn) else 0
                self._emit_ack(cid, {"status": "ok", "ctx_id": ctx_id, "kv_bytes": kv_b})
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

    def _handle_xfer_loop(self) -> None:
        self._ensure_thread_cuda_device()
        while not self._stop.is_set():
            try:
                msg = self._xfer_q.get(timeout=0.05)
            except queue.Empty:
                continue
            self._handle_xfer_cmd(msg)

    def serve_forever(self) -> None:
        """Start preempt + xfer helper threads and run the main GPU compute loop until `SHUTDOWN`."""
        t_pre = threading.Thread(target=self._handle_preempt_loop, name=f"cf-pre-r{self.rank}", daemon=True)
        t_xf = threading.Thread(target=self._handle_xfer_loop, name=f"cf-xf-r{self.rank}", daemon=True)
        self._threads = [t_pre, t_xf]
        t_pre.start()
        t_xf.start()

        while not self._stop.is_set():
            try:
                msg = self._main_q.get(timeout=0.02)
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
        with self._xfer_store_lock:
            self._packed.clear()
            self._recv_bufs.clear()
            self._stream_leases.clear()
            self._stream_recvs.clear()
        with self._xfer_buf_lock:
            self._xfer_send_buf = None
            self._xfer_recv_buf = None
        self._poller.stop()
        self.preempt.close()
        try:
            self.backend.close()
        finally:
            if self.vmm is not None:
                self.vmm.close()
