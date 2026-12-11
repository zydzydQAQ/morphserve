"""Deep `ModelWorker`, narrow `ModelBackend` protocol, `SyntheticBackend`, and backend builder."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Protocol

from .config import DEFAULT_STREAM_CHUNK_BYTES, MIB, ClusterConfig
from .memory import HbmBudgetManager, ModelMemoryProfile, compute_vmm_max_pool_bytes, resolve_vmm_pool_sizes
from .preempt import ArDecodeTask, PreemptionController
from .protocol import CHANNEL_MAIN, CHANNEL_PREEMPT, CHANNEL_XFER
from .telemetry import GpuNvmlPoller, is_oom_exception
from .vmm import (
    ExpertPager,
    ExpertPartitionSpec,
    H2dLock,
    LayerPackPlan,
    NumaMirror,
    PeerTransport,
    TriPoolVmm,
    VmmKvCache,
)


class ModelBackend(Protocol):
    """Contract implemented directly by `BagelBackend`, `InternVLUBackend`, and `SyntheticBackend`."""

    device_index: int

    def memory_profile(self) -> ModelMemoryProfile: ...
    def num_dit_layers(self) -> int: ...
    def sublayer_boundary_modules(self) -> list[Any]: ...
    def total_mirror_bytes(self) -> int: ...
    def resident_alpha(self) -> float: ...
    def supports_stream_transfer(self) -> bool: ...
    def attach_expert_mirror(
        self, mirror: NumaMirror | None, *, populate: bool, pacer: H2dLock | None = None
    ) -> None: ...

    def bind_runtime(
        self,
        *,
        vmm: TriPoolVmm | None,
        budget: HbmBudgetManager,
        preempt: PreemptionController,
        pacer: H2dLock | None,
        defer_expert_bind: bool = False,
    ) -> None: ...

    def warmup(self) -> None: ...

    def run_ar(
        self,
        *,
        ctx_id: str,
        prompt: str,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        max_tokens: int = 48,
        prepare_for_dit: bool = False,
    ) -> dict[str, Any]: ...

    def begin_ar_decode(
        self,
        *,
        ctx_id: str,
        prompt: str,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        max_tokens: int = 48,
        prepare_for_dit: bool = False,
    ) -> dict[str, Any]: ...

    def run_dit(
        self,
        *,
        ctx_id: str,
        prompt: str,
        height: int = 512,
        width: int = 512,
        dit_steps: int = 20,
        seed: int = 42,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        save_image_path: str = "",
    ) -> dict[str, Any]: ...

    def pack_context(self, ctx_id: str, *, release_after_pack: bool = False) -> tuple[bytes, dict[str, Any]]: ...
    def unpack_context(self, new_ctx_id: str, raw: bytes, meta: dict[str, Any]) -> None: ...
    def mark_thinking(self, ctx_id: str) -> None: ...
    def release_context(self, ctx_id: str) -> None: ...
    def peak_reserved_mib(self) -> float: ...
    def close(self) -> None: ...


class SyntheticBackend:
    """Zero-weight deterministic backend implementing `ModelBackend` for fast end-to-end tests & 2x8 runs."""

    def __init__(
        self,
        *,
        rank: int,
        config: ClusterConfig,
        device_index: int = 0,
        numa_node: int = 0,
        num_layers: int = 8,
        layer_sleep_s: float = 0.001,
    ) -> None:
        self.rank = int(rank)
        self.config = config
        self.device_index = int(device_index)
        self.numa_node = int(numa_node)
        self._num_layers = max(1, int(num_layers))
        self._layer_sleep_s = max(0.0, float(layer_sleep_s))

        self.vmm: TriPoolVmm | None = None
        self.budget: HbmBudgetManager | None = None
        self.preempt: PreemptionController | None = None
        self.pager: ExpertPager | None = None
        self._lock = threading.RLock()
        self._contexts: dict[str, dict[str, Any]] = {}
        self._alpha = config.initial_alphas_map.get(rank, 1.0)

    def memory_profile(self) -> ModelMemoryProfile:
        return ModelMemoryProfile(
            model_family="synthetic",
            cuda_nccl_reserve_mib=0.0,
            default_ar_demand_bytes=2 * MIB,
            preferred_super_handle_mib=2,
            force_scope_vae=False,
        )

    def num_dit_layers(self) -> int:
        return self._num_layers

    def sublayer_boundary_modules(self) -> list[Any]:
        return []

    def total_mirror_bytes(self) -> int:
        return self._num_layers * 2 * MIB

    def gen_expert_bytes(self) -> int:
        return int(self.pager.total_mirror_bytes) if self.pager is not None else self.total_mirror_bytes()

    def resident_alpha(self) -> float:
        if self.pager is not None and self.pager.vmm is not None:
            return self.pager.resident_alpha()
        return self._alpha

    def supports_stream_transfer(self) -> bool:
        return False

    def attach_expert_mirror(
        self, mirror: NumaMirror | None, *, populate: bool, pacer: H2dLock | None = None
    ) -> None:
        if self.pager is not None and self.vmm is not None and self.pager.expert_id < 0:
            if self.vmm.stats().pool_total_bytes >= self.pager.total_mirror_bytes:
                self.pager.bind(self.vmm, mirror=mirror, populate_mirror=populate, initial_alpha=self._alpha, pacer=pacer)

    def bind_runtime(
        self,
        *,
        vmm: TriPoolVmm | None,
        budget: HbmBudgetManager,
        preempt: PreemptionController,
        pacer: H2dLock | None,
        defer_expert_bind: bool = False,
    ) -> None:
        self.vmm = vmm
        self.budget = budget
        self.preempt = preempt
        if vmm is not None and self.config.vmm.use_expert_pager:
            stride_b = max(2 * MIB, int(vmm.config.super_handle_mib or 2) * MIB)
            plans = [LayerPackPlan(l, 4096, [], stride_bytes=stride_b) for l in range(self._num_layers)]
            spec = ExpertPartitionSpec(name=f"syn_r{self.rank}", plans=plans, layer_stride_bytes=stride_b)
            self.pager = ExpertPager(spec, numa_node=self.numa_node)
            budget.pager = self.pager
            if (not defer_expert_bind) and vmm.stats().pool_total_bytes >= self._num_layers * stride_b:
                self.pager.bind(vmm, populate_mirror=False, initial_alpha=self._alpha, pacer=pacer)

    def warmup(self) -> None:
        return None

    def _get_or_create_ctx(self, ctx_id: str) -> dict[str, Any]:
        with self._lock:
            ctx = self._contexts.get(ctx_id)
            if ctx is None:
                cache = VmmKvCache(self._num_layers, vmm=self.vmm, max_va_bytes_per_tensor=4 * MIB)
                ctx = {"cache": cache, "history": [], "kv_bytes": 0, "bridge_bytes": 0}
                self._contexts[ctx_id] = ctx
                if self.budget is not None:
                    self.budget.register_cache(ctx_id, cache)
            return ctx

    def begin_ar_decode(
        self,
        *,
        ctx_id: str,
        prompt: str,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        max_tokens: int = 48,
        prepare_for_dit: bool = False,
    ) -> dict[str, Any]:
        del image_paths, use_prev_image
        ctx = self._get_or_create_ctx(ctx_id)
        cache: VmmKvCache = ctx["cache"]
        cache.ensure_resident()
        prev_len = cache.seq_len()
        step_counter = [0]

        def _step() -> tuple[int, bool]:
            step_counter[0] += 1
            if self._layer_sleep_s > 0.0:
                time.sleep(self._layer_sleep_s * 0.5)
            tok = 1000 + step_counter[0]
            return tok, step_counter[0] >= max(1, int(max_tokens))

        def _rollback() -> None:
            cache.truncate(prev_len)

        def _finalize(tokens: list[int]) -> dict[str, Any]:
            text = f"syn_r{self.rank}_toks{len(tokens)}:{prompt[:24]}"
            ctx["history"].append((prompt, text))
            ctx["kv_bytes"] = max(4096, len(ctx["history"]) * 1 * MIB)
            ctx["bridge_bytes"] = 512 * 1024 if prepare_for_dit else ctx["bridge_bytes"]
            return {"text": text, "kv_bytes": ctx["kv_bytes"], "bridge_bytes": ctx["bridge_bytes"]}

        return {"step_fn": _step, "rollback_fn": _rollback, "finalize_fn": _finalize}

    def run_ar(
        self,
        *,
        ctx_id: str,
        prompt: str,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        max_tokens: int = 48,
        prepare_for_dit: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        it = self.begin_ar_decode(
            ctx_id=ctx_id,
            prompt=prompt,
            image_paths=image_paths,
            use_prev_image=use_prev_image,
            max_tokens=max_tokens,
            prepare_for_dit=prepare_for_dit,
        )
        toks: list[int] = []
        ts: list[float] = []
        for _ in range(max(1, int(max_tokens))):
            tok, done = it["step_fn"]()
            toks.append(tok)
            ts.append(time.perf_counter())
            if done:
                break
        final = it["finalize_fn"](toks)
        ttft = round((ts[0] - t0) * 1000.0, 2) if ts else 0.0
        tpots = [round((ts[i] - ts[i - 1]) * 1000.0, 2) for i in range(1, len(ts))]
        return {"status": "ok", "ttft_ms": ttft, "tpots_ms": tpots, **final}

    def run_dit(
        self,
        *,
        ctx_id: str,
        prompt: str,
        height: int = 512,
        width: int = 512,
        dit_steps: int = 20,
        seed: int = 42,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        save_image_path: str = "",
    ) -> dict[str, Any]:
        del prompt, seed, image_paths, use_prev_image
        ctx = self._get_or_create_ctx(ctx_id)
        t0 = time.perf_counter()
        h2d_ms = 0.0
        if self.pager is not None and self.pager.vmm is not None:
            with self.pager.generation_mode() as stall:
                h2d_ms = stall
                self._run_dit_loop(dit_steps, hw_key=(height, width))
        else:
            self._alpha = 1.0
            self._run_dit_loop(dit_steps, hw_key=(height, width))

        t_vae0 = time.perf_counter()
        if self.budget is not None:
            self.budget.scoped_vae_call(lambda: None, is_decode=True, height=height, width=width)
        vae_ms = round((time.perf_counter() - t_vae0) * 1000.0, 2)
        dit_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": "ok",
            "dit_ms": dit_ms,
            "h2d_weight_ms": h2d_ms,
            "map_ms": float(self.pager.last_map_ms) if self.pager is not None else 0.0,
            "missing_frac": float(self.pager.last_missing_frac) if self.pager is not None else 0.0,
            "vae_ms": vae_ms,
            "kv_bytes": max(4096, ctx["kv_bytes"]),
            "image_path": save_image_path,
        }

    def _run_dit_loop(self, dit_steps: int, *, hw_key: tuple[int, int] = (512, 512)) -> None:
        if self.preempt is not None:
            with self.preempt.dit_session(hw_key=hw_key):
                for _step in range(max(1, int(dit_steps))):
                    for lidx in range(self._num_layers):
                        if self.pager is not None:
                            self.pager.wait_layer(lidx)
                        if self._layer_sleep_s > 0.0:
                            time.sleep(self._layer_sleep_s)
                        self.preempt.maybe_yield(step_boundary=False)
                    self.preempt.maybe_yield(step_boundary=True)
            return
        for _step in range(max(1, int(dit_steps))):
            for lidx in range(self._num_layers):
                if self.pager is not None:
                    self.pager.wait_layer(lidx)
                if self._layer_sleep_s > 0.0:
                    time.sleep(self._layer_sleep_s)

    def pack_context(self, ctx_id: str, *, release_after_pack: bool = False) -> tuple[bytes, dict[str, Any]]:
        with self._lock:
            ctx = self._contexts.get(ctx_id)
            payload = {
                "history": list(ctx["history"]) if ctx else [],
                "kv_bytes": int(ctx["kv_bytes"]) if ctx else 4096,
                "bridge_bytes": int(ctx["bridge_bytes"]) if ctx else 0,
            }
        raw = json.dumps(payload).encode("utf-8")
        if release_after_pack:
            self.release_context(ctx_id)
        return raw, {"total_bytes": len(raw), "logical_bytes": payload["kv_bytes"]}

    def unpack_context(self, new_ctx_id: str, raw: bytes, meta: dict[str, Any]) -> None:
        del meta
        data = json.loads(raw.decode("utf-8")) if raw else {}
        ctx = self._get_or_create_ctx(new_ctx_id)
        ctx["history"] = list(data.get("history") or ())
        ctx["kv_bytes"] = int(data.get("kv_bytes", 4096))
        ctx["bridge_bytes"] = int(data.get("bridge_bytes", 0))

    def mark_thinking(self, ctx_id: str) -> None:
        with self._lock:
            ctx = self._contexts.get(ctx_id)
        if ctx is not None and self.config.vmm.kv_eviction_mode != "recompute":
            ctx["cache"].mark_thinking()

    def release_context(self, ctx_id: str) -> None:
        with self._lock:
            ctx = self._contexts.pop(ctx_id, None)
        if ctx is not None:
            ctx["cache"].close()

    def peak_reserved_mib(self) -> float:
        return 64.0

    def close(self) -> None:
        with self._lock:
            for ctx in self._contexts.values():
                ctx["cache"].close()
            self._contexts.clear()
        if self.pager is not None:
            self.pager.close()


def build_model_backend(
    *,
    rank: int,
    config: ClusterConfig,
    model_dir: Path,
    bench_root: Path,
    device_index: int = 0,
    numa_node: int = 0,
) -> ModelBackend:
    """Instantiate the concrete `ModelBackend` directly (lazy-importing heavy model modules)."""
    fam = config.model_family
    if fam == "synthetic":
        return SyntheticBackend(rank=rank, config=config, device_index=device_index, numa_node=numa_node)
    if fam == "bagel":
        from .bagel import BagelBackend

        return BagelBackend(
            rank=rank,
            config=config,
            model_dir=model_dir,
            bench_root=bench_root,
            device_index=device_index,
            numa_node=numa_node,
        )
    if fam == "internvl_u":
        from .internvl_u import InternVLUBackend

        return InternVLUBackend(
            rank=rank,
            config=config,
            model_dir=model_dir,
            vendor_dir=Path(config.vendor_dir) if config.vendor_dir else None,
            device_index=device_index,
            numa_node=numa_node,
        )
    raise ValueError(f"unsupported model_family={fam!r}")


# ==================== Chunked View Copy Helpers ====================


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


# ==================== ModelWorker ====================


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
            vmm_kv_demand_bytes=mem_profile.effective_vmm_kv_demand_bytes,
            vmm_super_demand_bytes=mem_profile.vmm_super_demand_bytes,
            preferred_super_handle_mib=int(mem_profile.preferred_super_handle_mib),
        )
        self.vmm: TriPoolVmm | None = None
        if resolved_vmm.use_vmm:
            prep_vmm = getattr(backend, "prepare_for_vmm_init", None)
            if callable(prep_vmm):
                prep_vmm(resolved_vmm=resolved_vmm)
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
        ar_headroom_bytes = (
            (lambda: self.budget.available_kv_bytes(for_dit=False))
            if mem_profile.effective_vmm_kv_demand_bytes > 0
            else self.budget.available_pt_bytes
        )
        ar_demand_b = max(1, int(mem_profile.default_ar_demand_bytes))
        self.preempt = PreemptionController(
            config.preempt,
            headroom_ok_fn=lambda: ar_headroom_bytes() >= ar_demand_b,
            hbm_batch_cap_fn=lambda: max(1, int(ar_headroom_bytes() // ar_demand_b)),
            has_sublayer_boundaries=bool(sublayer_mods),
        )

        self.backend.bind_runtime(
            vmm=self.vmm,
            budget=self.budget,
            preempt=self.preempt,
            pacer=self.pacer,
            defer_expert_bind=bool(defer_expert_bind),
        )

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
        self.backend.attach_expert_mirror(mirror, populate=populate, pacer=self.pacer)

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
        if self.config.model_family != "synthetic":
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(self.device_index)
            except Exception:
                pass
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
            "min_ar_kv_bytes": int(mem_prof.effective_vmm_kv_demand_bytes),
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
                self._main_q.put({"op": "WAKE_AR"})
                done = task.done_event.wait(timeout=300.0)
                if not done:
                    res_box: dict[str, Any] = {"status": "error", "error": "preemptive AR wait timeout"}
                elif task.error:
                    low_err = task.error.lower()
                    is_oom = ("oom" in low_err) or ("out of memory" in low_err) or ("outofmemory" in low_err)
                    res_box = {"status": "oom" if is_oom else "error", "error": task.error}
                else:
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
                        **dict(task.final_result),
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
        chunk_bytes = max(1024, int(msg.get("chunk_bytes", DEFAULT_STREAM_CHUNK_BYTES)))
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
        chunk_bytes = max(1024, int(msg.get("chunk_bytes", DEFAULT_STREAM_CHUNK_BYTES)))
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
                chunk_bytes = max(1024, int(msg.get("chunk_bytes", DEFAULT_STREAM_CHUNK_BYTES)))
                prep_fn = getattr(self.backend, "prepare_stream_send", None)
                if not callable(prep_fn):
                    self._emit_ack(cid, {"status": "error", "error": "stream_send_unsupported"})
                    return
                meta, views = prep_fn(ctx_id)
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
                chunk_bytes = max(1024, int(msg.get("chunk_bytes", DEFAULT_STREAM_CHUNK_BYTES)))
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
            if op == "WAKE_AR":
                if self.preempt.pending_ar_count() > 0:
                    self.preempt.drain_all_ar()
            elif op == "RUN_AR":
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
