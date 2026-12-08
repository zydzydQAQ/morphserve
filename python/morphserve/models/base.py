"""Deep `CPTGModelAdapter` interface, shared GPU adapter runtime mixin, and `SyntheticCPTGAdapter`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import gc
import json
import os
from pathlib import Path
import threading
import time
import traceback
from typing import Any, Callable

from morphserve.telemetry import (
    GpuNvmlPoller,
    _GpuNvmlPoller,
    _NvmlMemoryStruct,
    _NvmlUtilizationStruct,
)
from morphserve.vmm import (
    ExpertPartitionSpec,
    LayerExpertPager,
    LayerPackPlan,
    NaiveHostOffloader,
    ParamSlice,
    SimulatedTriPoolBackend,
)
from morphserve.vmm.memory_planner import compute_vmm_available_kv_bytes
from morphserve.vmm.oom import is_oom_exception
from morphserve.vmm.pager import StaticFissionDropper
from morphserve.vmm.tripool import VmmOutOfMemoryError

MIB = 1024**2
GIB = 1024**3


class SyntheticOutOfMemoryError(MemoryError):
    """Deterministic CPU test exception treated identically to CUDA/VMM OOM."""


class PostDenoiseVaeOomError(MemoryError):
    """Raised when VAE decode exhausts OOM retries AFTER denoising has already dropped CFG branches.

    Subclassing `MemoryError` preserves `is_oom_exception(...) == True` for telemetry/error reporting,
    while signaling outer wrappers (`UnifiedModelRuntime.generate_dit`) NOT to retry `execute_dit()`
    from scratch with missing CFG state.
    """


class NeedsMainThreadRecomputeError(RuntimeError):
    """Raised by streaming send preparation when a dropped/host-bundled context must be restored on the main GPU thread."""


class AdmissionRejectedError(RuntimeError):
    """Raised by worker-side graceful admission control before OOM-prone allocations."""


class AdapterDeviceProbe:
    """Shared dynamic `GpuDeviceProbe` delegating to an adapter's injected probe or CUDA device."""

    __slots__ = ("_ad",)

    def __init__(self, adapter: Any) -> None:
        self._ad = adapter

    @property
    def is_cuda(self) -> bool:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            return bool(ext.is_cuda)
        return bool(self._ad._is_cuda_device())

    @property
    def device(self) -> Any:
        ext = getattr(self._ad, "_cuda_probe", None)
        return ext.device if ext is not None else getattr(self._ad, "device", None)

    @property
    def device_index(self) -> int:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            return int(ext.device_index)
        return int(getattr(self._ad, "cuda_device_index", getattr(self._ad, "rank", 0)))

    def mem_get_info(self) -> tuple[int, int]:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            return ext.mem_get_info()
        if not self.is_cuda:
            return 0, 0
        import torch

        free_b, total_b = torch.cuda.mem_get_info(self._ad.device)
        return int(free_b), int(total_b)

    def memory_allocated(self) -> int:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            return int(ext.memory_allocated())
        if not self.is_cuda:
            return 0
        import torch

        return int(torch.cuda.memory_allocated(self._ad.device))

    def memory_reserved(self) -> int:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            return int(ext.memory_reserved())
        if not self.is_cuda:
            return 0
        import torch

        return int(torch.cuda.memory_reserved(self._ad.device))

    def max_memory_reserved(self) -> int:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            return int(ext.max_memory_reserved())
        if not self.is_cuda:
            return 0
        import torch

        return int(torch.cuda.max_memory_reserved(self._ad.device))

    def unused_reserved_bytes(self) -> int:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            return max(0, int(ext.memory_reserved()) - int(ext.memory_allocated()))
        if not self.is_cuda:
            return 0
        return max(0, int(self._ad._cuda_unused_reserved_bytes()))

    def set_memory_fraction(self, fraction: float) -> None:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            ext.set_memory_fraction(float(fraction))
            return
        if not self.is_cuda:
            return
        import torch

        torch.cuda.set_per_process_memory_fraction(float(fraction), self._ad.device)

    def empty_cache(self) -> None:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            ext.empty_cache()
            return
        if not self.is_cuda:
            return
        import torch

        torch.cuda.empty_cache()

    def reset_peak_memory_stats(self) -> None:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            ext.reset_peak_memory_stats()
            return
        if not self.is_cuda:
            return
        import torch

        torch.cuda.reset_peak_memory_stats(self._ad.device)

    def synchronize_device(self) -> None:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            ext.synchronize_device()
            return
        if not self.is_cuda:
            return
        import torch

        torch.cuda.synchronize(self._ad.device)

    def synchronize_current_stream(self) -> None:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            ext.synchronize_current_stream()
            return
        if not self.is_cuda:
            return
        import torch

        torch.cuda.current_stream(self._ad.device).synchronize()

    def current_stream_ptr(self) -> int:
        ext = getattr(self._ad, "_cuda_probe", None)
        if ext is not None:
            return int(ext.current_stream_ptr())
        if not self.is_cuda:
            return 0
        import torch

        return int(torch.cuda.current_stream(self._ad.device).cuda_stream)


def _copy_views_chunk(views: Sequence[Any], byte_offset: int, chunk: Any, *, to_chunk: bool) -> int:
    total = int(chunk.numel())
    if total <= 0:
        return 0
    cur_pos, done, end_off = 0, 0, int(byte_offset) + total
    for v in views:
        v_len = int(v.numel())
        v_end = cur_pos + v_len
        if v_end > byte_offset and cur_pos < end_off:
            lo, hi = max(0, int(byte_offset) - cur_pos), min(v_len, end_off - cur_pos)
            take = hi - lo
            if to_chunk:
                chunk[done : done + take].copy_(v[lo:hi], non_blocking=True)
            else:
                v[lo:hi].copy_(chunk[done : done + take], non_blocking=True)
            done += take
        cur_pos = v_end
        if cur_pos >= end_off:
            break
    return done


def copy_views_to_chunk(views: Sequence[Any], byte_offset: int, dst_chunk: Any) -> int:
    """Copy `dst_chunk.numel()` bytes starting at `byte_offset` across ordered flat uint8 `views` into `dst_chunk`."""
    return _copy_views_chunk(views, byte_offset, dst_chunk, to_chunk=True)


def copy_chunk_to_views(views: Sequence[Any], byte_offset: int, src_chunk: Any) -> int:
    """Scatter `src_chunk.numel()` bytes from `src_chunk` into ordered flat uint8 `views` starting at `byte_offset`."""
    return _copy_views_chunk(views, byte_offset, src_chunk, to_chunk=False)


@dataclass(frozen=True)
class PackedTransferState:
    """Serialized cross-paradigm state (`NaiveCache` KV or conditioning bridge) ready for wire shipping."""

    meta: dict[str, Any]
    payload: Any  # CUDA uint8 Tensor in GPU mode, bytes in CPU synthetic mode
    logical_bytes: int


class CPTGModelAdapter(ABC):
    """Deep model runtime interface hiding architecture-specific loading, KV/bridge packing, AR, and DiT."""

    architecture: str = "tight_mot"
    num_expert_layers: int = 28

    @staticmethod
    def normalized_enqueue_time_s(cmd: dict[str, Any], default_s: float = 0.0) -> float:
        """Return clock-skew-safe enqueue timestamp preferring worker-local `_worker_recv_s`."""
        recv_s = float(cmd.get("_worker_recv_s", 0.0))
        if recv_s > 0.0:
            return recv_s
        enq_s = float(cmd.get("enqueue_time_s", 0.0))
        return enq_s if enq_s > 0.0 else float(default_s)

    @property
    @abstractmethod
    def total_mirror_bytes(self) -> int: ...

    @abstractmethod
    def attach_expert_mirror(self, shared_mirror: Any | None, populate: bool = True) -> None: ...

    @abstractmethod
    def bind_runtime_resources(self, pacer: Any | None = None) -> dict[str, Any]: ...

    @abstractmethod
    def warmup(self) -> None: ...

    @abstractmethod
    def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int: ...

    @abstractmethod
    def decode_ar(self, ctx_id: str, max_tokens: int) -> dict[str, Any]: ...

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Execute 1..B concurrent AR requests (subclasses override with `[B, D]` continuous batching)."""
        results: list[dict[str, Any]] = []
        for cmd in batch_cmds:
            cid = str(cmd["ctx_id"])
            enq_s = self.normalized_enqueue_time_s(cmd)
            t_start = time.perf_counter()
            if not cmd.get("_skip_prepare", False):
                self.prepare_turn(cid, cmd)
            out = dict(self.decode_ar(cid, int(cmd.get("max_ar_tokens", 32))))
            q_wait_ms = max(0.0, (t_start - enq_s) * 1000.0) if enq_s > 0.0 else 0.0
            out["ttft_ms"] = round(q_wait_ms + float(out.get("ttft_ms", 0.0)), 2)
            out["resident_alpha"] = self.resident_alpha()
            out["kv_free_bytes"] = self.reported_kv_free_bytes()
            results.append(out)
        return results

    @abstractmethod
    def generate_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def pack_state(self, ctx_id: str, include_cfg_dup: bool = False) -> PackedTransferState: ...

    @abstractmethod
    def unpack_state(self, new_ctx_id: str, meta: dict[str, Any], raw_payload: Any) -> int: ...

    @abstractmethod
    def set_residency_alpha(self, alpha: float) -> float: ...

    @abstractmethod
    def resident_alpha(self) -> float: ...

    def reset_peak_memory_stats(self) -> None:
        return None

    def reset_for_new_suite(self) -> float:
        """Reset worker residency to its initial bound alpha and clear peak memory stats for a new suite."""
        pol = getattr(self, "policy", None)
        default_alpha = (
            float(pol.initial_alphas.get(getattr(self, "rank", 0), 1.0)) if hasattr(pol, "initial_alphas") else 1.0
        )
        target = float(getattr(self, "_initial_bound_alpha", default_alpha))
        alpha_now = self.set_residency_alpha(target)
        self.reset_peak_memory_stats()
        return alpha_now

    @abstractmethod
    def available_kv_bytes(self, *, for_dit: bool = False) -> int: ...

    def reported_kv_free_bytes(self) -> int:
        return self.available_kv_bytes()

    def reported_pt_free_bytes(self) -> int | None:
        return None

    def set_release_drain_cb(self, cb: Callable[[], int] | None) -> None:
        return None

    def ensure_ctx_resident(self, ctx_id: str) -> int:
        return 0

    def evict_idle_kv_to_host(
        self,
        target_free_bytes: int,
        exclude_ctx_ids: Iterable[str] = (),
        *,
        for_dit: bool = False,
    ) -> int:
        return 0

    def reclaim_driver_headroom(self, needed_bytes: int, exclude_ctx_ids: Iterable[str] = ()) -> int:
        return 0

    def speculative_prewarm_loopback(
        self,
        ctx_id: str,
        *,
        abort_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Optional think-time read-only speculative VAE/ViT feature prewarm (Innovation 3; never mutates KV)."""
        return {"status": "unsupported"}

    def is_context_pinned(self, ctx_id: str) -> bool:
        """Return True while `ctx_id` is actively pinned by in-flight compute or streaming transfer."""
        return False

    def supports_stream_transfer(self) -> bool:
        """Return True if this adapter supports zero-copy chunked streaming transfer."""
        return False

    @abstractmethod
    def release_context(self, ctx_id: str) -> None: ...

    @abstractmethod
    def memory_and_vmm_stats(self) -> dict[str, Any]: ...

    @abstractmethod
    def close(self) -> None: ...


class GpuCPTGAdapterMixin(CPTGModelAdapter):
    """Deep shared GPU runtime machinery: device/NVML HWM accounting, OOM reclaim, suite reset, and partition binding."""

    rank: int
    cuda_device_index: int
    policy: Any
    device: Any
    numa_node: int
    bench_root: Path
    pager: LayerExpertPager | None
    naive_offloader: NaiveHostOffloader | None
    fission_dropper: StaticFissionDropper | None
    vmm: Any
    pacer: Any
    _ctx_store: dict[str, Any]
    _vmm_initial_pool_mib: float
    _max_reserved_mib: float
    _max_driver_used_mib: float
    _max_pytorch_reserved_mib: float
    _nvml_poller: _GpuNvmlPoller | None
    _nvml_sm_util_mean_pct: float
    _nvml_sm_util_samples: int
    _nvml_mem_util_mean_pct: float
    _nvml_mem_util_samples: int
    _effective_hbm_util_mean_pct: float
    _effective_hbm_util_samples: int
    _quota_constrained: bool
    _memory_plan: dict[str, Any]
    _cuda_probe: Any

    def _init_gpu_lifecycle_state(self) -> None:
        self.pager = None
        self.naive_offloader = None
        self.fission_dropper = None
        self.vmm = None
        self.pacer = None
        self._ctx_store = {}
        self._vmm_initial_pool_mib = 0.0
        self._max_reserved_mib = 0.0
        self._max_driver_used_mib = 0.0
        self._max_pytorch_reserved_mib = 0.0
        self._nvml_poller = None
        self._quota_constrained = False
        self._memory_plan = {}
        self._cuda_probe = None
        self._external_update_hwm_cb: Callable[[], None] | None = None
        self._reset_nvml_util_accumulators()

    def _reset_nvml_util_accumulators(self) -> None:
        self._nvml_sm_util_mean_pct = 0.0
        self._nvml_sm_util_samples = 0
        self._nvml_mem_util_mean_pct = 0.0
        self._nvml_mem_util_samples = 0
        self._effective_hbm_util_mean_pct = 0.0
        self._effective_hbm_util_samples = 0

    def _resolve_gpu_device(self, device: Any | None, pipeline: Any | None) -> Any:
        if device is not None:
            if isinstance(device, str):
                import torch

                resolved = torch.device(device)
            else:
                resolved = device
        elif pipeline is not None and getattr(pipeline, "device", None) is not None:
            resolved = pipeline.device
        else:
            import torch

            resolved = torch.device(f"cuda:{self.cuda_device_index}")
        if getattr(resolved, "index", None) is not None:
            self.cuda_device_index = int(resolved.index)
        return resolved

    def _is_cuda_device(self) -> bool:
        probe = getattr(self, "_cuda_probe", None)
        if probe is not None:
            return bool(probe.is_cuda)
        import torch

        return bool(torch.cuda.is_available() and getattr(self.device, "type", "cuda") == "cuda")

    def _cuda_unused_reserved_bytes(self) -> int:
        probe = getattr(self, "_cuda_probe", None)
        if probe is not None:
            return max(0, int(probe.memory_reserved()) - int(probe.memory_allocated()))
        import torch

        return max(0, int(torch.cuda.memory_reserved(self.device)) - int(torch.cuda.memory_allocated(self.device)))

    def _release_torch_cache(
        self,
        reason: str,
        *,
        min_unused_bytes: int = 0,
        record_hwm: bool = True,
        allow_inside_pool: bool = False,
    ) -> int:
        if not self._is_cuda_device():
            return 0
        budget = getattr(self, "budget", None)
        if budget is not None and callable(getattr(budget, "release_torch_cache", None)):
            return int(
                budget.release_torch_cache(
                    reason,
                    min_unused_bytes=min_unused_bytes,
                    record_hwm=record_hwm,
                    allow_inside_pool=allow_inside_pool,
                )
            )
        if int(min_unused_bytes) > 0 and self._cuda_unused_reserved_bytes() < int(min_unused_bytes):
            return 0
        if record_hwm:
            self._update_hwm()
        probe = getattr(self, "_cuda_probe", None)
        if probe is not None:
            probe.empty_cache()
        else:
            import torch

            torch.cuda.empty_cache()
        return 0

    def _maybe_empty_cache(self, *, min_unused_mib: int = 256, require_quota: bool = True) -> None:
        if (require_quota and not self._quota_constrained) or not self._is_cuda_device():
            return
        self._release_torch_cache("adapter_maybe_empty_cache", min_unused_bytes=int(min_unused_mib) * MIB)

    def _load_pil_from_disk(self, rel_or_abs: str, *, allow_missing: bool = False) -> Any:
        from PIL import Image

        p = self.bench_root / rel_or_abs if not os.path.isabs(rel_or_abs) else Path(rel_or_abs)
        if allow_missing and not p.is_file():
            return None
        with Image.open(p) as raw:
            im = raw.convert("RGB")
            im.load()
            return im

    @staticmethod
    def _save_pil_if_requested(pil_img: Any, save_tmp_path: Any) -> None:
        if save_tmp_path:
            Path(save_tmp_path).parent.mkdir(parents=True, exist_ok=True)
            pil_img.save(save_tmp_path, format="PNG")

    @staticmethod
    def _clear_exc_traceback(exc: BaseException | None) -> None:
        if exc is not None and exc.__traceback__ is not None:
            try:
                traceback.clear_frames(exc.__traceback__)
            except Exception:
                pass

    def _vmm_h2d_delta(self, vmm_st0: dict[str, Any] | None) -> tuple[float, int, int]:
        """Compute `(h2d_weight_ms, loaded_layers, h2d_weight_bytes)` delta since `vmm_st0`."""
        if vmm_st0 is None or self.vmm is None:
            return 0.0, 0, 0
        st1 = self.vmm.stats_dict()
        d_us = sum(
            max(0.0, float(st1.get(k, 0.0)) - float(vmm_st0.get(k, 0.0)))
            for k in ("expert_map_us", "expert_h2d_submit_us", "expert_wait_us")
        )
        d_layers = max(0, int(st1.get("expert_prefetch_layers_completed", 0)) - int(vmm_st0.get("expert_prefetch_layers_completed", 0)))
        d_bytes = max(0, int(st1.get("expert_h2d_bytes_total", 0)) - int(vmm_st0.get("expert_h2d_bytes_total", 0)))
        return d_us / 1000.0, d_layers, d_bytes

    def _release_vmm_overflow_to_driver(self, target_bytes: int = 0) -> int:
        if self.vmm is None:
            return 0
        fn = getattr(self.vmm, "release_free_overflow_bytes", None)
        return int(fn(int(max(0, target_bytes)))) if callable(fn) else 0

    def _reclaim_cuda_and_vmm_for_oom(
        self,
        exclude_ctx_ids: Iterable[str] = (),
        *,
        exc: BaseException | None = None,
        allow_kv_swap: bool = True,
        kv_target_bytes: int = 1 << 50,
        kv_fallback_full: bool = False,
        overflow_trim_bytes: int = 0,
    ) -> bool:
        """Unified OOM recovery: clear traceback locals, evict idle KV, flush/trim VMM, defragment PyTorch cache."""
        import torch

        is_cuda = self._is_cuda_device()
        self._update_hwm()
        free_before = int(torch.cuda.mem_get_info(self.device)[0]) if is_cuda else 0
        pt_res_before = int(torch.cuda.memory_reserved(self.device)) if is_cuda else 0
        pt_alloc_before = int(torch.cuda.memory_allocated(self.device)) if is_cuda else 0
        pt_unused_before = max(0, pt_res_before - pt_alloc_before)
        vmm_free_before = int(self.vmm.stats_dict().get("pool_free_bytes", 0)) if self.vmm is not None else 0
        self._clear_exc_traceback(exc)

        spec_freed = 0
        clear_spec_fn = getattr(self, "clear_all_speculative_loopback_caches", None)
        if callable(clear_spec_fn):
            spec_freed = int(clear_spec_fn(exclude_ctx_ids=exclude_ctx_ids) or 0)
        freed = 0
        if allow_kv_swap:
            freed = int(self.evict_idle_kv_to_host(kv_target_bytes, exclude_ctx_ids=exclude_ctx_ids, for_dit=False))
            if freed == 0 and kv_fallback_full and kv_target_bytes < (1 << 50):
                freed = int(self.evict_idle_kv_to_host(1 << 50, exclude_ctx_ids=exclude_ctx_ids, for_dit=False))
        vmm_trimmed = 0
        if self.vmm is not None:
            flush_fn = getattr(self.vmm, "flush_kv_swaps", None)
            if callable(flush_fn):
                flush_fn()
            vmm_trimmed = int(self._release_vmm_overflow_to_driver(overflow_trim_bytes))
        vmm_free_after = int(self.vmm.stats_dict().get("pool_free_bytes", 0)) if self.vmm is not None else 0
        if is_cuda:
            gc.collect()
            self._release_torch_cache("adapter_oom_reclaim", record_hwm=False, allow_inside_pool=True)
        free_after = int(torch.cuda.mem_get_info(self.device)[0]) if is_cuda else 0
        pt_res_after = int(torch.cuda.memory_reserved(self.device)) if is_cuda else 0
        pt_alloc_after = int(torch.cuda.memory_allocated(self.device)) if is_cuda else 0
        return bool(
            spec_freed > 0
            or freed > 0
            or vmm_trimmed > 0
            or (vmm_free_after - vmm_free_before) >= 2 * MIB
            or (free_after - free_before) >= 32 * MIB
            or (pt_res_before - pt_res_after) >= 32 * MIB
            or (pt_alloc_before - pt_alloc_after) >= 32 * MIB
            or (self._quota_constrained and pt_unused_before >= 64 * MIB)
        )

    def _emit_preempt_error_ack(
        self,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None,
        cmd_id: Any,
        exc: BaseException | None,
        *,
        default_error: str = "aborted mid-dit",
        include_telemetry_on_oom: bool = False,
    ) -> None:
        if emit_preempt_ack is None:
            return
        if exc is not None and isinstance(exc, AdmissionRejectedError):
            emit_preempt_ack({
                "cmd_id": cmd_id,
                "rank": self.rank,
                "status": "rejected",
                "error": str(exc)[:300],
                "resident_alpha": self.resident_alpha(),
                "kv_free_bytes": self.reported_kv_free_bytes(),
            })
        elif exc is not None and is_oom_exception(exc):
            if self._is_cuda_device():
                self._release_torch_cache("preempt_error_oom_ack", record_hwm=True, allow_inside_pool=True)
            payload: dict[str, Any] = {"cmd_id": cmd_id, "rank": self.rank, "status": "oom", "error": str(exc)[:200]}
            if include_telemetry_on_oom:
                payload["resident_alpha"] = self.resident_alpha()
                payload["kv_free_bytes"] = self.reported_kv_free_bytes()
            emit_preempt_ack(payload)
        elif exc is not None:
            emit_preempt_ack({"cmd_id": cmd_id, "rank": self.rank, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
        else:
            emit_preempt_ack({"cmd_id": cmd_id, "rank": self.rank, "status": "oom", "error": default_error})

    def _ensure_nvml_poller(self) -> _GpuNvmlPoller | None:
        if not self._is_cuda_device():
            return None
        if self._nvml_poller is None:
            self._nvml_poller = _GpuNvmlPoller(self.device, rank=self.rank, interval_s=0.075)
        self._nvml_poller.start()
        return self._nvml_poller

    def _sync_poller_snapshot(self, poller: _GpuNvmlPoller) -> float:
        snap = poller.snapshot_extended()
        if int(snap["sm_util_samples"]) > 0:
            self._nvml_sm_util_mean_pct, self._nvml_sm_util_samples = float(snap["sm_util_mean_pct"]), int(snap["sm_util_samples"])
        if int(snap["mem_util_samples"]) > 0:
            self._nvml_mem_util_mean_pct, self._nvml_mem_util_samples = float(snap["mem_util_mean_pct"]), int(snap["mem_util_samples"])
        if int(snap["hbm_util_samples"]) > 0:
            self._effective_hbm_util_mean_pct, self._effective_hbm_util_samples = float(snap["hbm_util_mean_pct"]), int(snap["hbm_util_samples"])
        return float(snap["peak_used_mib"])

    def _stop_nvml_poller(self) -> None:
        poller = getattr(self, "_nvml_poller", None)
        if poller is None:
            return
        try:
            pk = self._sync_poller_snapshot(poller)
            self._max_driver_used_mib = max(self._max_driver_used_mib, pk)
            self._max_reserved_mib = max(self._max_reserved_mib, pk)
        finally:
            poller.stop()
            self._nvml_poller = None

    def bind_expert_partition(
        self,
        spec: ExpertPartitionSpec,
        *,
        drop_for_fission: bool = False,
        vae_output_cloner: Callable[[Any], Any] | None = None,
    ) -> LayerExpertPager | None:
        """Bind a secondary expert via 3-way policy dispatch (`StaticFissionDropper` / `NaiveHostOffloader` / `LayerExpertPager`)."""
        budget = getattr(self, "budget", None)
        if self.policy.routing_mode in ("static_nccl_fission", "twostage_shm"):
            if drop_for_fission:
                self.fission_dropper = StaticFissionDropper(spec, device=self.device, budget_coordinator=budget)
                self._update_hwm()
                self.fission_dropper.drop()
            return None
        if self.policy.use_naive_offload:
            self.naive_offloader = NaiveHostOffloader(spec, device=self.device, budget_coordinator=budget)
            self._update_hwm()
            self.naive_offloader.offload_to_cpu()
            return None
        if self.policy.use_expert_pager:
            self.pager = LayerExpertPager(
                spec, numa_node=self.numa_node, vae_output_cloner=vae_output_cloner, budget_coordinator=budget
            )
            return self.pager
        return None

    def _vmm_physical_pool_mib(self) -> float:
        if self.vmm is None:
            return 0.0
        st = self.vmm.stats_dict()
        for key in ("pool_total_bytes", "physical_pool_bytes"):
            if key in st:
                return float(st[key]) / MIB
        overflow_b = int(st.get("overflow_creates", 0)) * int(
            st.get("super_handle_bytes", int(self.policy.super_handle_mib) * MIB)
        )
        return self._vmm_initial_pool_mib + float(overflow_b) / MIB

    def _sync_vmm_async_barriers(self, pagers: Sequence[Any] | None = None) -> None:
        if self.vmm is None:
            return
        flush_fn = getattr(self.vmm, "flush_kv_swaps", None)
        if callable(flush_fn):
            flush_fn()
        sync_h2d_fn = getattr(self.vmm, "sync_expert_h2d", None)
        if callable(sync_h2d_fn):
            targets = pagers if pagers is not None else (getattr(self, "pager", None), getattr(self, "vlm_pager", None))
            for pgr in targets:
                eid = int(getattr(pgr, "expert_id", -1)) if pgr is not None else -1
                if eid >= 0:
                    sync_h2d_fn(eid)

    def _prepare_vmm_for_suite_reset(self, pagers: Sequence[Any]) -> None:
        """Drain async VMM DMA, unmap fine-bundled experts, trim overflow, and coalesce fine->super before suite reset."""
        if self.vmm is None:
            return
        self._sync_vmm_async_barriers(pagers)
        vmm_st = self.vmm.stats_dict() if callable(getattr(self.vmm, "stats_dict", None)) else {}
        if int(vmm_st.get("expert_fine_bundles_current", 0)) > 0:
            for pgr in pagers:
                if pgr is not None:
                    pgr.set_residency_alpha(0.0)
        try:
            if self._is_cuda_device():
                self._release_torch_cache("prepare_vmm_suite_reset", record_hwm=False)
        except Exception:
            pass
        if bool(getattr(self.vmm, "allow_overflow", False)):
            self._release_vmm_overflow_to_driver(1 << 40)
        coal_fn = getattr(self.vmm, "coalesce_fine_to_super", None)
        if callable(coal_fn):
            coal_fn(0)

    def _finish_suite_reset_coalesce(self) -> None:
        if self.vmm is None:
            return
        coal_fn = getattr(self.vmm, "coalesce_fine_to_super", None)
        if callable(coal_fn):
            coal_fn(0)
        self.reset_peak_memory_stats()

    def reset_peak_memory_stats(self) -> None:
        gc.collect()
        if self.vmm is not None:
            self._sync_vmm_async_barriers()
            if callable(getattr(self.vmm, "reset_suite_stats", None)):
                self.vmm.reset_suite_stats()
            if callable(getattr(self.vmm, "reset_scope_default_peak", None)):
                self.vmm.reset_scope_default_peak()
        self._reset_nvml_util_accumulators()
        if not self._is_cuda_device():
            self._max_pytorch_reserved_mib = 0.0
            self._max_driver_used_mib = self._vmm_physical_pool_mib()
            self._max_reserved_mib = self._max_driver_used_mib
            return
        probe = getattr(self, "_cuda_probe", None)
        if probe is not None:
            probe.synchronize_device()
            self._release_torch_cache("reset_peak_memory_stats", record_hwm=False)
            probe.reset_peak_memory_stats()
            pt_mib = float(probe.memory_reserved() / MIB)
            free_drv, total_drv = probe.mem_get_info()
            poller_base = 0.0
        else:
            import torch

            torch.cuda.synchronize(self.device)
            self._release_torch_cache("reset_peak_memory_stats", record_hwm=False)
            torch.cuda.reset_peak_memory_stats(self.device)
            poller = self._ensure_nvml_poller()
            poller_base = poller.reset() if poller is not None else 0.0
            pt_mib = float(torch.cuda.memory_reserved(self.device) / MIB)
            free_drv, total_drv = torch.cuda.mem_get_info(self.device)
        drv_used_mib = (
            float((int(total_drv) - int(free_drv)) / MIB)
            if int(total_drv) > 0
            else (pt_mib + self._vmm_physical_pool_mib())
        )
        base_phys = max(drv_used_mib, poller_base)
        self._max_pytorch_reserved_mib = pt_mib
        self._max_driver_used_mib = base_phys
        self._max_reserved_mib = base_phys

    def _update_hwm(self) -> None:
        ext_cb = getattr(self, "_external_update_hwm_cb", None)
        if callable(ext_cb):
            ext_cb()
            return
        if not self._is_cuda_device():
            return
        probe = getattr(self, "_cuda_probe", None)
        if probe is not None:
            cur = float(probe.memory_reserved() / MIB)
            pk = float(probe.max_memory_reserved() / MIB)
            free_drv, total_drv = probe.mem_get_info()
            poller_peak = 0.0
        else:
            import torch

            cur = float(torch.cuda.memory_reserved(self.device) / MIB)
            pk = float(torch.cuda.max_memory_reserved(self.device) / MIB)
            poller_peak = 0.0
            poller = getattr(self, "_nvml_poller", None)
            if poller is not None:
                sample_used = poller.sample_once()
                poller_peak = max(self._sync_poller_snapshot(poller), sample_used)
            free_drv, total_drv = torch.cuda.mem_get_info(self.device)
        vmm_scope_pk = (
            float(getattr(self.vmm, "last_scope_default_peak_bytes", 0) or 0) / MIB if self.vmm is not None else 0.0
        )
        pt_peak = max(cur, pk, vmm_scope_pk)
        self._max_pytorch_reserved_mib = max(self._max_pytorch_reserved_mib, pt_peak)
        vmm_pool_mib = self._vmm_physical_pool_mib()
        if int(total_drv) > 0:
            drv_used_mib = float((int(total_drv) - int(free_drv)) / MIB)
            tot_mib = float(int(total_drv) / MIB)
            nvml_now = min(tot_mib, max(drv_used_mib, poller_peak))
            phys_now = max(nvml_now, min(tot_mib, cur + vmm_pool_mib), min(tot_mib, pt_peak))
            if self.vmm is None or not bool(getattr(self.policy, "allow_vmm_overflow", True)):
                phys_now = max(phys_now, min(tot_mib, pt_peak + vmm_pool_mib))
            self._max_driver_used_mib = max(self._max_driver_used_mib, nvml_now)
            self._max_reserved_mib = max(self._max_reserved_mib, phys_now)
        else:
            self._max_reserved_mib = max(self._max_reserved_mib, pt_peak + vmm_pool_mib)

    def set_residency_alpha(self, alpha: float) -> float:
        if self.pager is not None and self.vmm is not None:
            self.pager.set_residency_alpha(float(alpha))
        return self.resident_alpha()

    def resident_alpha(self) -> float:
        if self.pager is not None and self.vmm is not None and callable(getattr(self.pager, "resident_alpha", None)):
            return round(self.pager.resident_alpha(), 3)
        return round(float(self.policy.initial_alphas.get(self.rank, 1.0)), 3)

    def _close_gpu_resources(self, extra_pagers: Sequence[Any] = ()) -> None:
        import torch

        self._stop_nvml_poller()
        for cid in list(self._ctx_store.keys()):
            self.release_context(cid)
        for attr in ("pager", "naive_offloader", "fission_dropper"):
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.close()
                setattr(self, attr, None)
        for pgr in extra_pagers:
            if pgr is not None:
                pgr.close()
        if self.vmm is not None:
            self.vmm.shutdown()
            self.vmm = None
        gc.collect()
        budget = getattr(self, "budget", None)
        if budget is not None and callable(getattr(budget, "release_torch_cache", None)):
            budget.release_torch_cache("close_gpu_resources", record_hwm=False)
        elif self._is_cuda_device():
            self._release_torch_cache("close_gpu_resources", record_hwm=False)
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    def memory_and_vmm_stats(self) -> dict[str, Any]:
        self._update_hwm()
        vmm_st = self.vmm.stats_dict() if self.vmm is not None else {}
        nvml_peak = self._max_driver_used_mib if self._max_driver_used_mib > 0.0 else self._max_reserved_mib
        poller = getattr(self, "_nvml_poller", None)
        comp_apps = poller.compute_apps_summary() if poller is not None else {}
        swap_in_sess = int(vmm_st.get("kv_swap_in_sessions_total", 0))
        swap_in_us = float(vmm_st.get("kv_swap_in_us_total", 0.0))
        swap_in_p95_us = float(vmm_st.get("kv_swap_in_p95_us", 0.0))
        swap_in_mean_ms = round((swap_in_us / 1000.0) / float(swap_in_sess), 2) if swap_in_sess > 0 else 0.0
        swap_in_p95_ms = round(swap_in_p95_us / 1000.0, 2)
        return {
            "peak_reserved_mib": round(self._max_pytorch_reserved_mib, 2),
            "combined_physical_mib": round(self._max_reserved_mib, 2),
            "nvml_peak_used_mib": round(nvml_peak, 2),
            "peak_nvml_used_mib": round(nvml_peak, 2),
            "nvml_sm_util_mean_pct": round(self._nvml_sm_util_mean_pct, 2),
            "nvml_sm_util_samples": int(self._nvml_sm_util_samples),
            "nvml_mem_util_mean_pct": round(self._nvml_mem_util_mean_pct, 2),
            "nvml_mem_util_samples": int(self._nvml_mem_util_samples),
            "effective_hbm_util_mean_pct": round(self._effective_hbm_util_mean_pct, 2),
            "effective_hbm_util_samples": int(self._effective_hbm_util_samples),
            "pytorch_reserved_mib": round(self._max_pytorch_reserved_mib, 2),
            "vmm_physical_pool_mib": round(self._vmm_physical_pool_mib(), 2),
            "vmm_stats": vmm_st,
            "active_contexts": len(self._ctx_store),
            "kv_free_bytes": self.reported_kv_free_bytes(),
            "swapped_kv_contexts": 0,
            "kv_host_swap_outs": int(vmm_st.get("kv_swap_outs_total", 0)),
            "kv_host_swap_ins": int(vmm_st.get("kv_swap_ins_total", 0)),
            "kv_host_swap_sessions": swap_in_sess,
            "kv_host_swap_regions": int(vmm_st.get("kv_swap_ins_total", 0)),
            "kv_swap_in_sessions_total": swap_in_sess,
            "kv_swap_in_us_total": round(swap_in_us, 2),
            "kv_swap_in_p95_us": round(swap_in_p95_us, 2),
            "kv_swap_in_mean_ms": swap_in_mean_ms,
            "kv_swap_in_p95_ms": swap_in_p95_ms,
            "kv_host_pinned_bytes": int(vmm_st.get("kv_swapped_bytes_current", 0)),
            **comp_apps,
        }


class _FallbackHostMirror:
    """In-memory host mirror fallback for synthetic tests lacking `os.memfd_create`."""

    def __init__(self, nbytes: int, numa_node: int = 0) -> None:
        self.nbytes, self.numa_node, self.numa_bound, self.inode, self.pinned = int(nbytes), int(numa_node), False, 0, False
        self.mm = bytearray(self.nbytes)
        self._c_buf = (ctypes.c_uint8 * self.nbytes).from_buffer(self.mm)
        self.ptr = int(ctypes.addressof(self._c_buf))

    def write_bytes(self, offset: int, data: bytes | bytearray | memoryview) -> None:
        self.mm[offset : offset + len(data)] = data

    def read_bytes(self, offset: int, nbytes: int) -> bytes:
        return bytes(self.mm[offset : offset + nbytes])

    def pin_cuda(self, vmm: Any = None) -> None:
        self.pinned = True

    def close(self) -> None:
        self.pinned, self._c_buf, self.mm = False, None, bytearray(0)


class _SyntheticVae:
    def __init__(self, vmm_getter: Callable[[], SimulatedTriPoolBackend | None]) -> None:
        self._vmm_getter = vmm_getter

    def _alloc(self, spike_mib: int) -> None:
        vmm = self._vmm_getter()
        if vmm is not None:
            vmm.allocate_transient_mib(spike_mib)

    decode = encode = _alloc


@dataclass
class _SyntheticSessionEntry:
    turns_prepared: int = 0
    logical_bytes: int = 0
    prompt_history: list[str] = field(default_factory=list)
    last_image_tag: str | None = None
    kv_region_id: int | None = None
    swapped_to_host: bool = False
    swapped_bytes: int = 0
    last_used_s: float = field(default_factory=time.perf_counter)


class SyntheticCPTGAdapter(CPTGModelAdapter):
    """Pure-Python deterministic `CPTGModelAdapter` exercising real `SimulatedTriPoolBackend` + `LayerExpertPager`."""

    def __init__(
        self,
        rank: int,
        policy: Any,
        *,
        architecture: str | None = None,
        dit_step_sleep_s: float = 0.0,
        oom_prompts: tuple[str, ...] = (),
        oom_ranks: tuple[int, ...] = (),
        oom_on_mid_dit_preempt: bool = False,
        max_kv_region_mib: int = 64,
    ) -> None:
        self.rank, self.policy = int(rank), policy
        self.architecture = architecture or policy.cptg_architecture
        self.num_expert_layers = 20 if self.architecture == "bridge_mllm_dit" else 28
        self.dit_step_sleep_s = float(dit_step_sleep_s)
        self.oom_prompts = tuple(oom_prompts)
        self.oom_ranks = tuple(int(r) for r in oom_ranks)
        self.oom_on_mid_dit_preempt = bool(oom_on_mid_dit_preempt)
        self._max_kv_region_bytes = max(2 * MIB, int(max_kv_region_mib) * MIB)
        self._vmm: SimulatedTriPoolBackend | None = None
        self._vae = _SyntheticVae(lambda: self._vmm)
        self._pager: LayerExpertPager | None = None
        self._alpha = float(policy.initial_alphas.get(self.rank, 1.0))
        self._contexts: dict[str, _SyntheticSessionEntry] = {}
        self._active_pins: dict[str, int] = {}
        self._kv_host_swap_outs = self._kv_host_swap_ins = self._kv_host_pinned_bytes = 0
        self._peak_mib = 15_500.0 + 12_200.0 * self._alpha
        self._rank_oom_triggered = False

        if policy.use_expert_pager:
            stride_mib = 256 if self.architecture == "bridge_mllm_dit" else 448
            plans = [
                LayerPackPlan(
                    layer_idx=lid,
                    used_bytes=stride_mib * MIB,
                    params=[ParamSlice(name="w", offset=0, nbytes=4096, shape=(2048,), dtype_str="bf16")],
                )
                for lid in range(self.num_expert_layers)
            ]
            spec = ExpertPartitionSpec(
                name=f"syn_{self.architecture}",
                plans=plans,
                layer_stride_bytes=stride_mib * MIB,
                hook_modules=[],
                vae_module=self._vae if policy.use_scoped_vae else None,
                install_module_hooks=False,
                vae_encode_restore="none",
            )
            self._pager = LayerExpertPager(spec, numa_node=0)

    @property
    def total_mirror_bytes(self) -> int:
        return 4 * MIB if self.policy.use_expert_pager else 0

    def attach_expert_mirror(self, shared_mirror: Any | None, populate: bool = True) -> None:
        if self._pager is None:
            return
        from morphserve.vmm import NumaMemfdMirror

        if shared_mirror is not None:
            self._pager.attach_mirror(shared_mirror, owns_mirror=False)
        elif hasattr(os, "memfd_create"):
            self._pager.attach_mirror(NumaMemfdMirror.create(nbytes=4 * MIB, numa_node=0, name=f"syn_m_{self.rank}"), owns_mirror=True)
        else:
            self._pager.attach_mirror(_FallbackHostMirror(nbytes=4 * MIB, numa_node=0), owns_mirror=True)

    def bind_runtime_resources(self, pacer: Any | None = None) -> dict[str, Any]:
        if self.policy.use_tripool_vmm:
            self._vmm = SimulatedTriPoolBackend(
                device=self.rank,
                super_pool_mib=self.policy.super_pool_mib,
                fine_kv_pool_mib=self.policy.fine_kv_pool_mib,
                super_handle_mib=self.policy.super_handle_mib,
                allow_overflow=self.policy.allow_vmm_overflow,
            )
            if self._pager is not None:
                for plan in self._pager.plans:
                    plan.used_bytes = 4096
                self._pager.bind_vmm(self._vmm, initial_alpha=self._alpha)
        return {"resident_alpha": self.resident_alpha(), "reserved_mib": round(self._peak_mib, 2), "kv_free_bytes": self.available_kv_bytes()}

    def warmup(self) -> None:
        return None

    @contextmanager
    def _pinned_ctx(self, *ctx_ids: str):
        for cid in ctx_ids:
            self._active_pins[cid] = self._active_pins.get(cid, 0) + 1
        try:
            yield
        finally:
            now_s = time.perf_counter()
            for cid in ctx_ids:
                rem = self._active_pins.get(cid, 1) - 1
                if rem <= 0:
                    self._active_pins.pop(cid, None)
                else:
                    self._active_pins[cid] = rem
                ent = self._contexts.get(cid)
                if ent is not None:
                    ent.last_used_s = now_s

    def is_context_pinned(self, ctx_id: str) -> bool:
        return int(self._active_pins.get(ctx_id, 0)) > 0

    def available_kv_bytes(self, *, for_dit: bool = False, include_reclaimable_experts: bool = True) -> int:
        if self._vmm is not None:
            return compute_vmm_available_kv_bytes(
                self._vmm, has_pageable_experts=(self._pager is not None and include_reclaimable_experts), for_dit=for_dit
            )
        budget = 22 * GIB if self.policy.role_of(self.rank) == "und" else 12 * GIB
        return max(0, budget - sum(e.logical_bytes for e in self._contexts.values() if not e.swapped_to_host))

    def evict_idle_kv_to_host(
        self,
        target_free_bytes: int,
        exclude_ctx_ids: Iterable[str] = (),
        *,
        for_dit: bool = False,
        include_reclaimable_experts: bool = True,
    ) -> int:
        if self._vmm is None or self.architecture == "bridge_mllm_dit":
            return 0
        excluded = set(exclude_ctx_ids) | {cid for cid, cnt in self._active_pins.items() if cnt > 0}
        candidates = sorted(
            ((e.last_used_s, e) for cid, e in self._contexts.items() if cid not in excluded and not e.swapped_to_host and e.kv_region_id is not None),
            key=lambda item: item[0],
        )
        swap_out_fn = getattr(self._vmm, "kv_region_swap_out", None)
        evicted_bytes = 0
        for _, ent in candidates:
            if self.available_kv_bytes(for_dit=for_dit, include_reclaimable_experts=include_reclaimable_experts) >= int(target_free_bytes):
                break
            rid = ent.kv_region_id
            assert rid is not None
            valid_b = max(self._vmm.kv_region_mapped_bytes(rid), min(self._max_kv_region_bytes, max(2 * MIB, ent.logical_bytes)))
            if callable(swap_out_fn):
                swap_out_fn(rid, valid_b)
            else:
                self._vmm.kv_region_free(rid)
                ent.kv_region_id = None
            ent.swapped_to_host, ent.swapped_bytes = True, valid_b
            self._kv_host_swap_outs += 1
            self._kv_host_pinned_bytes += valid_b
            evicted_bytes += valid_b
        return evicted_bytes

    def _ensure_kv_region(self, ctx_id: str, entry: _SyntheticSessionEntry) -> None:
        if self._vmm is None or self.architecture == "bridge_mllm_dit":
            return
        needed = max(2 * MIB, min(self._max_kv_region_bytes, entry.logical_bytes))
        was_swapped = entry.swapped_to_host
        cur_mapped = self._vmm.kv_region_mapped_bytes(entry.kv_region_id) if (entry.kv_region_id is not None and not was_swapped) else 0
        delta = max(0, needed - cur_mapped)
        if delta > 0:
            if self.available_kv_bytes() < delta + 4 * MIB:
                self.evict_idle_kv_to_host(delta + 8 * MIB, exclude_ctx_ids=(ctx_id,))
            elif (
                not self.policy.allow_vmm_overflow
                and self._pager is not None
                and "kv_dit_headroom_bytes" not in self._vmm.stats_dict()
                and self.available_kv_bytes(include_reclaimable_experts=False) < delta
            ):
                self.evict_idle_kv_to_host(delta, exclude_ctx_ids=(ctx_id,), include_reclaimable_experts=False)

        def _retry_on_oom(fn: Callable[[], None]) -> None:
            try:
                fn()
            except (MemoryError, RuntimeError):
                if self.evict_idle_kv_to_host(1 << 50, exclude_ctx_ids=(ctx_id,)) <= 0:
                    raise
                fn()

        if entry.kv_region_id is None:
            entry.kv_region_id = self._vmm.kv_region_alloc(self._max_kv_region_bytes)
        elif was_swapped and callable(getattr(self._vmm, "kv_region_swap_in", None)):
            _retry_on_oom(lambda: self._vmm.kv_region_swap_in(entry.kv_region_id))  # type: ignore[union-attr]
        _retry_on_oom(lambda: self._vmm.kv_region_ensure(entry.kv_region_id, needed))  # type: ignore[union-attr]
        if was_swapped:
            self._kv_host_pinned_bytes = max(0, self._kv_host_pinned_bytes - entry.swapped_bytes)
            entry.swapped_to_host, entry.swapped_bytes = False, 0
            self._kv_host_swap_ins += 1

    def _maybe_raise_synthetic_oom(self, prompt: str) -> None:
        if self.rank in self.oom_ranks and not self._rank_oom_triggered:
            self._rank_oom_triggered = True
            raise SyntheticOutOfMemoryError(f"synthetic rank-{self.rank} transient OOM")
        if any(tag in prompt for tag in self.oom_prompts):
            raise SyntheticOutOfMemoryError(f"synthetic OOM on prompt={prompt!r}")

    def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int:
        prompt = str(cmd.get("prompt", ""))
        self._maybe_raise_synthetic_oom(prompt)
        with self._pinned_ctx(ctx_id):
            entry = self._contexts.setdefault(ctx_id, _SyntheticSessionEntry())
            entry.turns_prepared += 1
            entry.prompt_history.append(prompt)
            if self.architecture == "bridge_mllm_dit":
                entry.logical_bytes = 24 * MIB if bool(cmd.get("prepare_for_dit", False)) else 2 * MIB
            else:
                delta = 4 * MIB if (entry.turns_prepared == 1 and not cmd.get("image_paths")) else (
                    620 * MIB if self.policy.eff_use_cow_cfg else int(620 * MIB * 1.95)
                )
                entry.logical_bytes += delta
            self._ensure_kv_region(ctx_id, entry)
            self._peak_mib = max(self._peak_mib, 15_500.0 + (entry.logical_bytes / MIB))
            return entry.logical_bytes

    def decode_ar(self, ctx_id: str, max_tokens: int) -> dict[str, Any]:
        with self._pinned_ctx(ctx_id):
            entry = self._contexts[ctx_id]
            n_tok = max(1, min(int(max_tokens), 8))
            entry.logical_bytes += n_tok * 4096
            self._ensure_kv_region(ctx_id, entry)
            prompt_tail = entry.prompt_history[-1] if entry.prompt_history else ""
            return {
                "text": f"syn_ar({prompt_tail[:24]}):{n_tok}",
                "tokens": n_tok,
                "ttft_ms": 12.0,
                "tpots_ms": [18.0] * max(0, n_tok - 1),
                "kv_bytes": entry.logical_bytes,
                "resident_alpha": self.resident_alpha(),
                "kv_free_bytes": self.available_kv_bytes(),
            }

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not batch_cmds:
            return []
        t_batch0 = time.perf_counter()
        cids = [str(cmd["ctx_id"]) for cmd in batch_cmds]
        results: list[dict[str, Any]] = []
        with self._pinned_ctx(*cids):
            for idx, cmd in enumerate(batch_cmds):
                cid = str(cmd["ctx_id"])
                enq_s = self.normalized_enqueue_time_s(cmd)
                if not cmd.get("_skip_prepare", False):
                    self.prepare_turn(cid, cmd)
                out = self.decode_ar(cid, int(cmd.get("max_ar_tokens", 8)))
                q_wait_ms = max(0.0, (t_batch0 - enq_s) * 1000.0) if enq_s > 0.0 else 0.0
                out["ttft_ms"] = round(q_wait_ms + float(out["ttft_ms"]) + idx * 1.5, 2)
                out["batched_width"] = len(batch_cmds)
                out["kv_free_bytes"] = self.available_kv_bytes()
                results.append(out)
        return results

    def generate_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        self._maybe_raise_synthetic_oom(str(cmd.get("prompt", "")))
        with self._pinned_ctx(ctx_id):
            entry = self._contexts[ctx_id]
            self._ensure_kv_region(ctx_id, entry)
            if self._pager is not None and self._vmm is not None:
                needed_exp = self._pager.num_layers * self._pager.layer_stride_bytes
                if self.available_kv_bytes(for_dit=False) < needed_exp:
                    self.evict_idle_kv_to_host(needed_exp, exclude_ctx_ids=(ctx_id,), for_dit=False)

            steps = max(1, min(int(cmd.get("dit_steps", 4)), 6))
            height = int(cmd.get("height", 512))
            yield_count, t0 = 0, time.perf_counter()

            def _run_denoising() -> None:
                nonlocal yield_count
                for _ in range(steps):
                    if self.dit_step_sleep_s > 0.0:
                        time.sleep(self.dit_step_sleep_s)
                    if poll_preempt_cmds is not None and emit_preempt_ack is not None and self.policy.preemption_mode != "non_preemptive":
                        urgent = poll_preempt_cmds()
                        if urgent:
                            for ar_msg in urgent:
                                if self.oom_on_mid_dit_preempt or any(tag in str(ar_msg.get("prompt", "")) for tag in self.oom_prompts):
                                    raise SyntheticOutOfMemoryError("synthetic mid-DiT AR preemption OOM")
                            ar_outs = self.decode_ar_batch(urgent)
                            yield_count += 1
                            for ar_msg, ar_out in zip(urgent, ar_outs):
                                emit_preempt_ack({"cmd_id": ar_msg["cmd_id"], "rank": self.rank, "status": "ok", "ctx_id": str(ar_msg["ctx_id"]), "preempted_mid_dit": True, **ar_out})

            loaded_layers = h2d_weight_bytes = 0
            if self._pager is not None and self._vmm is not None:
                vmm_st0 = self._vmm.stats_dict()
                with self._pager.generation_mode(prefetch_all=True):
                    _run_denoising()
                vmm_st1 = self._vmm.stats_dict()
                loaded_layers = max(0, int(vmm_st1.get("expert_prefetch_layers_completed", 0)) - int(vmm_st0.get("expert_prefetch_layers_completed", 0)))
                h2d_weight_bytes = max(0, int(vmm_st1.get("expert_h2d_bytes_total", 0)) - int(vmm_st0.get("expert_h2d_bytes_total", 0)))
                if loaded_layers > 0 and h2d_weight_bytes == 0:
                    h2d_weight_bytes = loaded_layers * int(self._pager.layer_stride_bytes)
                if self.policy.use_scoped_vae:
                    self._vae.decode((1_800 if height >= 1024 else 512) if self.architecture == "bridge_mllm_dit" else (5_600 if height >= 1024 else 1_600))
            else:
                _run_denoising()

            img_tag = f"img_{ctx_id}_{cmd.get('seed', 52)}"
            entry.last_image_tag = img_tag
            if cmd.get("save_tmp_image_path"):
                p = Path(str(cmd["save_tmp_image_path"]))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(img_tag.encode("utf-8"))
            self._peak_mib = max(self._peak_mib, 24_000.0 if height >= 1024 else 19_000.0)
            return {
                "status": "ok",
                "ctx_id": ctx_id,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "h2d_weight_ms": 0.0,
                "loaded_layers": int(loaded_layers),
                "h2d_weight_bytes": int(h2d_weight_bytes),
                "vae_ms": 0.0,
                "preempt_yield_ms": 0.0,
                "kv_bytes": entry.logical_bytes,
                "resident_alpha": self.resident_alpha(),
                "kv_free_bytes": self.available_kv_bytes(),
                "yield_count": yield_count,
            }

    def pack_state(self, ctx_id: str, include_cfg_dup: bool = False) -> PackedTransferState:
        with self._pinned_ctx(ctx_id):
            entry = self._contexts[ctx_id]
            self._ensure_kv_region(ctx_id, entry)
            mult = 2 if (include_cfg_dup and self.architecture == "tight_mot" and entry.turns_prepared > 1) else 1
            wire_logical_b = int(entry.logical_bytes * mult)
            raw = json.dumps(
                {
                    "turns_prepared": entry.turns_prepared,
                    "base_logical_bytes": int(entry.logical_bytes),
                    "logical_bytes": wire_logical_b,
                    "prompt_history": list(entry.prompt_history),
                    "last_image_tag": entry.last_image_tag,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            meta = {"total_bytes": len(raw), "logical_bytes": wire_logical_b, "base_logical_bytes": int(entry.logical_bytes), "architecture": self.architecture}
            return PackedTransferState(meta=meta, payload=raw, logical_bytes=wire_logical_b)

    def unpack_state(self, new_ctx_id: str, meta: dict[str, Any], raw_payload: Any) -> int:
        raw_bytes = bytes(raw_payload)
        wire_obj = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {}
        wire_logical_b = int(meta.get("logical_bytes", wire_obj.get("logical_bytes", 0)))
        base_logical_b = int(meta.get("base_logical_bytes", wire_obj.get("base_logical_bytes", wire_logical_b)))
        self.release_context(new_ctx_id)
        with self._pinned_ctx(new_ctx_id):
            ent = _SyntheticSessionEntry(
                turns_prepared=int(wire_obj.get("turns_prepared", 1)),
                logical_bytes=base_logical_b,
                prompt_history=list(wire_obj.get("prompt_history", [])),
                last_image_tag=wire_obj.get("last_image_tag"),
            )
            self._contexts[new_ctx_id] = ent
            self._ensure_kv_region(new_ctx_id, ent)
        return base_logical_b

    def set_residency_alpha(self, alpha: float) -> float:
        if self._pager is not None and self._vmm is not None:
            self._pager.set_residency_alpha(float(alpha))
            return self.resident_alpha()
        if self.policy.use_expert_pager:
            self._alpha = max(0.0, min(1.0, round(float(alpha) * self.num_expert_layers) / float(self.num_expert_layers)))
        return round(self._alpha, 3)

    def resident_alpha(self) -> float:
        return round(self._pager.resident_alpha(), 3) if (self._pager is not None and self._vmm is not None) else round(self._alpha, 3)

    def release_context(self, ctx_id: str) -> None:
        entry = self._contexts.pop(ctx_id, None)
        self._active_pins.pop(ctx_id, None)
        if entry is None:
            return
        if entry.swapped_to_host:
            self._kv_host_pinned_bytes = max(0, self._kv_host_pinned_bytes - entry.swapped_bytes)
        if entry.kv_region_id is not None and self._vmm is not None:
            self._vmm.kv_region_free(entry.kv_region_id)

    def memory_and_vmm_stats(self) -> dict[str, Any]:
        vmm_st = self._vmm.stats_dict() if self._vmm is not None else {}
        vmm_pool_mib = round(float(vmm_st.get("pool_total_bytes", 0)) / MIB, 2) if vmm_st else 0.0
        return {
            "peak_reserved_mib": round(self._peak_mib, 2),
            "combined_physical_mib": round(self._peak_mib + vmm_pool_mib, 2),
            "nvml_peak_used_mib": round(self._peak_mib + vmm_pool_mib, 2),
            "peak_nvml_used_mib": round(self._peak_mib + vmm_pool_mib, 2),
            "nvml_sm_util_mean_pct": 0.0,
            "nvml_sm_util_samples": 0,
            "vmm_physical_pool_mib": vmm_pool_mib,
            "vmm_stats": vmm_st,
            "active_contexts": len(self._contexts),
            "kv_free_bytes": self.available_kv_bytes(),
            "swapped_kv_contexts": sum(1 for e in self._contexts.values() if e.swapped_to_host),
            "kv_host_swap_outs": self._kv_host_swap_outs,
            "kv_host_swap_ins": self._kv_host_swap_ins,
            "kv_host_pinned_bytes": self._kv_host_pinned_bytes,
        }

    def close(self) -> None:
        for cid in list(self._contexts.keys()):
            self.release_context(cid)
        if self._pager is not None:
            self._pager.close()
            self._pager = None
        if self._vmm is not None:
            self._vmm.shutdown()
            self._vmm = None
