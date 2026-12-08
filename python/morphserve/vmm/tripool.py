"""Python interface to C++17 `TriPoolVMM` (`CudaPageAdapter` + `HostMmapPageAdapter`) and `NumaMemfdMirror`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import contextmanager
import ctypes
import gc
import logging
from pathlib import Path
import threading
import traceback
from typing import Any, Callable
import weakref

from morphserve._core import (
    MS_ERR_INVALID_ARG,
    MS_ERR_OOM,
    MsMirrorInfoC,
    MsVmmConfigC,
    UnifiedVmmStatsC,
    VmmOutOfMemoryError,
    get_core_lib,
    last_error,
    last_error_code,
    load_core_lib,
    raise_last_error,
    resolve_core_so,
)

from .allocator_scope import AllocatorScopeController
from .device_probe import CudaGpuDeviceProbe, FakeGpuDeviceProbe

_LOG = logging.getLogger(__name__)
MIB = 1024**2
UnifiedVmmStats = UnifiedVmmStatsC

try:
    import torch as _TORCH
except ImportError:  # pragma: no cover
    _TORCH = None  # type: ignore[assignment]


class _CudaVAView:
    """Zero-copy non-owning CUDA Array Interface v3 view over a raw cuMemMap VA pointer."""

    def __init__(self, ptr: int, nbytes: int, owner: Any) -> None:
        self._owner, self.ptr, self.nbytes = owner, int(ptr), int(nbytes)
        self.__cuda_array_interface__ = {"shape": (self.nbytes,), "typestr": "|u1", "data": (self.ptr, False), "version": 3}

    def __len__(self) -> int:
        return self.nbytes

    def __getitem__(self, item: slice) -> "_CudaVAView":
        if not isinstance(item, slice):
            raise TypeError("_CudaVAView only supports contiguous byte slicing")
        start, stop, step = item.indices(self.nbytes)
        if step != 1:
            raise ValueError("_CudaVAView requires step=1 slicing")
        return _CudaVAView(self.ptr + start, max(0, stop - start), self._owner)


def resolve_vmm_so(lib_dir: Path | str | None = None) -> Path:
    return resolve_core_so(lib_dir=lib_dir, prefer_vmm_alias=True, auto_build=(lib_dir is None))


def _clone_outputs(obj: Any) -> Any:
    if _TORCH is not None and _TORCH.is_tensor(obj):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_outputs(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_outputs(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_outputs(v) for k, v in obj.items()}
    return obj


class NumaMemfdMirror:
    """Unified single-process & cross-process NUMA-bound, CUDA-pinned `memfd` host weight mirror (`ms_mirror_*`)."""

    def __init__(
        self,
        nbytes: int,
        numa_node: int = 0,
        name: str = "morphserve_expert",
        populate_bytes: bytes | None = None,
        *,
        _raw_handle: int | None = None,
        _is_owner: bool = True,
    ) -> None:
        self._lib = get_core_lib()
        self._pin_mu = threading.RLock()
        self._cuda_pin_refcount = 0
        self._handle, self._c_buf, self.mm = 0, None, None
        self.fd, self.inode, self.nbytes, self.numa_node = -1, 0, int(nbytes), int(numa_node)
        self.numa_bound, self.ptr, self.pinned, self.is_owner = False, 0, False, bool(_is_owner)

        if _raw_handle is not None:
            h = int(_raw_handle)
        else:
            if "\x00" in name:
                raise ValueError("embedded null character")
            if self.nbytes <= 0:
                raise ValueError("nbytes must be > 0")
            pop_len, pop_ptr, pop_buf = 0, ctypes.c_void_p(0), None
            if populate_bytes is not None:
                raw_pop = bytes(populate_bytes)
                if len(raw_pop) > self.nbytes:
                    raise ValueError(f"populate_bytes ({len(raw_pop)}) exceeds mirror size ({self.nbytes})")
                pop_len = len(raw_pop)
                if pop_len > 0:
                    pop_buf = ctypes.create_string_buffer(raw_pop, pop_len)
                    pop_ptr = ctypes.cast(pop_buf, ctypes.c_void_p)
            h = int(self._lib.ms_mirror_create(ctypes.c_size_t(self.nbytes), ctypes.c_int(self.numa_node), name.encode("utf-8"), pop_ptr, ctypes.c_size_t(pop_len)) or 0)
            del pop_buf
            if h == 0:
                if last_error_code(self._lib) == MS_ERR_INVALID_ARG:
                    raise ValueError(last_error(self._lib))
                raise OSError(last_error(self._lib))

        self._handle = h
        info = MsMirrorInfoC()
        if int(self._lib.ms_mirror_info(ctypes.c_void_p(h), ctypes.byref(info))) != 0:
            raise_last_error(self._lib, "ms_mirror_info failed")
        self.ptr, self.nbytes, self.fd, self.numa_node = int(info.ptr), int(info.nbytes), int(info.fd), int(info.numa_node)
        self.inode, self.numa_bound, self.pinned = int(info.inode), bool(info.numa_bound), bool(info.is_pinned)
        self._cuda_pin_refcount = 1 if self.pinned else 0
        self._c_buf = (ctypes.c_uint8 * self.nbytes).from_address(self.ptr)
        self.mm = memoryview(self._c_buf).cast("B")

    @property
    def cuda_pin_refcount(self) -> int:
        with self._pin_mu:
            return self._cuda_pin_refcount

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @classmethod
    def create(cls, nbytes: int, numa_node: int = 0, name: str = "morphserve_shared_expert", populate_bytes: bytes | None = None) -> "NumaMemfdMirror":
        return cls(nbytes=nbytes, numa_node=numa_node, name=name, populate_bytes=populate_bytes)

    @classmethod
    def attach_proc_fd(cls, leader_pid: int, leader_fd: int, nbytes: int, numa_node: int = 0) -> "NumaMemfdMirror":
        L = get_core_lib()
        h = int(L.ms_mirror_attach_proc_fd(ctypes.c_int(int(leader_pid)), ctypes.c_int(int(leader_fd)), ctypes.c_size_t(int(nbytes)), ctypes.c_int(int(numa_node))) or 0)
        if h == 0:
            raise OSError(last_error(L))
        return cls(nbytes=int(nbytes), numa_node=int(numa_node), _raw_handle=h, _is_owner=False)

    def as_uint8_tensor(self) -> Any:
        import torch

        if self._c_buf is None:
            raise RuntimeError("NumaMemfdMirror is closed")
        return torch.frombuffer(self._c_buf, dtype=torch.uint8)

    def write_bytes(self, offset: int, data: bytes | bytearray | memoryview) -> None:
        if not self._handle:
            raise RuntimeError("NumaMemfdMirror is closed")
        raw = bytes(data)
        if not raw:
            return
        buf = ctypes.create_string_buffer(raw, len(raw))
        if int(self._lib.ms_mirror_write(ctypes.c_void_p(self._handle), ctypes.c_size_t(int(offset)), ctypes.cast(buf, ctypes.c_void_p), ctypes.c_size_t(len(raw)))) != 0:
            raise_last_error(self._lib, "ms_mirror_write failed")

    def read_bytes(self, offset: int, nbytes: int) -> bytes:
        if not self._handle:
            raise RuntimeError("NumaMemfdMirror is closed")
        nb = max(0, int(nbytes))
        if nb == 0:
            return b""
        out = (ctypes.c_char * nb)()
        if int(self._lib.ms_mirror_read(ctypes.c_void_p(self._handle), ctypes.c_size_t(int(offset)), ctypes.cast(out, ctypes.c_void_p), ctypes.c_size_t(nb))) != 0:
            raise_last_error(self._lib, "ms_mirror_read failed")
        return out.raw

    def pin_cuda(self, vmm: Any = None) -> None:
        with self._pin_mu:
            if not self._handle:
                raise RuntimeError("NumaMemfdMirror is closed")
            if self._cuda_pin_refcount == 0:
                is_sim = bool(vmm is not None and getattr(vmm, "is_simulated", False))
                if int(self._lib.ms_mirror_pin_cuda_ex(ctypes.c_void_p(self._handle), 1 if is_sim else 0)) != 0:
                    raise_last_error(self._lib, "ms_mirror_pin_cuda_ex failed")
                self.pinned = True
            self._cuda_pin_refcount += 1
        if vmm is not None and hasattr(vmm, "_track_pinned_mirror"):
            vmm._track_pinned_mirror(self)

    def unpin_cuda(self) -> None:
        with self._pin_mu:
            if self._cuda_pin_refcount > 1:
                self._cuda_pin_refcount -= 1
                return
            self._cuda_pin_refcount = 0
            if self._handle and self.pinned:
                self._lib.ms_mirror_unpin_cuda(ctypes.c_void_p(self._handle))
            self.pinned = False

    def stream_h2d_chunks(self, dst_device_tensor: Any, chunk_bytes: int = 64 * MIB) -> float:
        import torch

        if not self.pinned:
            self.pin_cuda()
        dst_u8 = dst_device_tensor.view(torch.uint8).reshape(-1)
        stream = torch.cuda.current_stream(dst_u8.device)
        torch.cuda.synchronize(dst_u8.device)
        gbps = float(
            self._lib.ms_mirror_stream_h2d_gbps(
                ctypes.c_void_p(self._handle), ctypes.c_uint64(int(dst_u8.data_ptr())),
                ctypes.c_size_t(min(self.nbytes, int(dst_u8.numel()))), ctypes.c_size_t(int(chunk_bytes)), ctypes.c_void_p(int(stream.cuda_stream)),
            )
        )
        if gbps < 0.0:
            raise_last_error(self._lib, "ms_mirror_stream_h2d_gbps failed")
        torch.cuda.synchronize(dst_u8.device)
        return gbps

    def close(self) -> None:
        pin_mu = getattr(self, "_pin_mu", None)
        if pin_mu is not None:
            with pin_mu:
                h = getattr(self, "_handle", 0)
                if not h:
                    return
                self._cuda_pin_refcount = 0
                self.pinned = False
                self._handle, self.fd, self.ptr = 0, -1, 0
        else:
            h = getattr(self, "_handle", 0)
            if not h:
                return
            self.pinned = False
            self._handle, self.fd, self.ptr = 0, -1, 0
        if getattr(self, "mm", None) is not None:
            try:
                self.mm.release()
            except Exception:
                pass
            self.mm = None
        self._c_buf = None
        self._lib.ms_mirror_close(ctypes.c_void_p(h))
        self._lib.ms_mirror_destroy(ctypes.c_void_p(h))


class TriPoolVMM:
    """Instance-owned three-arena Virtual Memory Manager backed by C++17 `morphserve::vmm::TriPoolVMM`."""

    is_simulated = False
    _CUMULATIVE_STAT_KEYS: tuple[str, ...] = (
        "super_to_fine_carves", "fine_to_super_bundles", "transient_alloc_calls", "transient_free_calls",
        "transient_scope_flushes", "transient_map_us", "transient_unmap_us", "expert_prefetch_layers_completed",
        "expert_wait_calls", "expert_wait_stalls", "expert_manual_evictions", "expert_auto_evictions_for_transient",
        "expert_auto_evictions_for_kv", "expert_h2d_bytes_total", "expert_map_us", "expert_unmap_us",
        "expert_h2d_submit_us", "expert_wait_us", "overflow_creates", "kv_swap_outs_total", "kv_swap_ins_total",
        "kv_swap_d2h_bytes_total", "kv_swap_h2d_bytes_total", "kv_swap_in_sessions_total", "kv_swap_in_us_total",
    )

    def __init__(
        self,
        device: int = 0,
        super_pool_mib: int = 18432,
        fine_kv_pool_mib: int = 1024,
        super_handle_mib: int = 64,
        transient_va_gib: int = 16,
        kv_va_gib: int = 16,
        allow_overflow: bool = False,
        so_path: Path | str | None = None,
        *,
        simulated: bool = False,
        materialize_va_bytes: bool = False,
        kv_swap_high_watermark: float = 0.85,
        kv_swap_low_watermark: float = 0.65,
        kv_swap_min_idle_s: float = 1.0,
        max_pool_bytes: int | None = None,
        prefer_kv_swap_over_expert_evict: bool = False,
        kv_vmm_only: bool = False,
        init_torch_cuda: bool = True,
    ) -> None:
        self._closed, self._handle, self._has_torch_cuda, self._pluggable = True, 0, False, None
        self._pt_quota_fraction: float | None = None
        self._pre_scope_hwm_cb: Callable[[], None] | None = None
        self._budget_coordinator: Any | None = None
        self._allocator_controller: AllocatorScopeController | None = None
        self._last_scope_default_peak_bytes, self._scope_depth = 0, 0
        self._suite_stats_baseline: dict[str, int | float] = {}
        self._raw_transient_frames: list[list[tuple[int, int]]] = []
        self._mu = threading.RLock()
        self._pinned_mirrors: dict[int, tuple[weakref.ReferenceType[NumaMemfdMirror], int]] = {}

        hi, lo = float(kv_swap_high_watermark), float(kv_swap_low_watermark)
        if not (0.0 < lo <= hi <= 1.0):
            raise ValueError(f"expected 0.0 < kv_swap_low_watermark ({lo}) <= kv_swap_high_watermark ({hi}) <= 1.0")
        self.device, self.allow_overflow, self.super_handle_mib = int(device), bool(allow_overflow), int(super_handle_mib)
        self.is_simulated = bool(simulated or type(self).is_simulated)
        self.materialize_va_bytes = bool(materialize_va_bytes)
        self.kv_swap_high_watermark, self.kv_swap_low_watermark = hi, lo
        self.kv_swap_min_idle_s = max(0.0, float(kv_swap_min_idle_s))
        self.max_pool_bytes = int(max_pool_bytes) if max_pool_bytes is not None else None
        self.prefer_kv_swap_over_expert_evict = bool(prefer_kv_swap_over_expert_evict)
        self.kv_vmm_only = bool(kv_vmm_only)

        self.lib, self.so_path = load_core_lib(so_path, prefer_vmm_alias=(not self.is_simulated))
        has_torch_cuda = bool((not self.is_simulated) and init_torch_cuda and _TORCH is not None and _TORCH.cuda.is_available())
        self._has_torch_cuda = has_torch_cuda
        if has_torch_cuda:
            assert _TORCH is not None
            _TORCH.cuda.set_device(self.device)
            _ = _TORCH.zeros(1, device=f"cuda:{self.device}")
            _TORCH.cuda.synchronize(self.device)

        cfg = MsVmmConfigC(
            device=self.device, super_pool_mib=max(0, int(super_pool_mib)), fine_kv_pool_mib=max(0, int(fine_kv_pool_mib)),
            super_handle_mib=max(2, int(super_handle_mib)), transient_va_gib=max(1, int(transient_va_gib)), kv_va_gib=max(1, int(kv_va_gib)),
            allow_overflow=int(self.allow_overflow), simulated=int(self.is_simulated), materialize_sim_va=int(self.materialize_va_bytes),
            kv_swap_high_watermark=hi, kv_swap_low_watermark=lo, kv_swap_min_idle_s=self.kv_swap_min_idle_s,
            max_pool_bytes=int(self.max_pool_bytes or 0), prefer_kv_swap_over_expert_evict=int(self.prefer_kv_swap_over_expert_evict),
            kv_vmm_only=int(self.kv_vmm_only),
        )
        h = int(self.lib.ms_vmm_create(ctypes.byref(cfg)) or 0)
        if h == 0:
            raise_last_error(self.lib, "ms_vmm_create failed")
        self._handle, self._closed = h, False
        try:
            self._pluggable = _TORCH.cuda.CUDAPluggableAllocator(str(self.so_path), "tripool_alloc", "tripool_free") if (has_torch_cuda and _TORCH is not None) else None
        except BaseException:
            self.shutdown()
            raise

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            try:
                self._shutdown_impl(from_del=True)
            except Exception:
                pass

    @property
    def _hp(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(self._handle)

    def _lock(self) -> threading.RLock:
        mu = getattr(self, "_mu", None)
        if mu is None:
            mu = threading.RLock()
            self._mu = mu
        return mu

    def _active(self) -> bool:
        return (not getattr(self, "_closed", False)) and bool(getattr(self, "_handle", 0))

    def _check_rc(self, rc: int, label: str) -> None:
        if rc != 0:
            raise_last_error(self.lib, f"{label} failed (rc={rc})")

    def _check_nonneg(self, val: int, label: str) -> int:
        if val < 0:
            raise_last_error(self.lib, f"{label} failed (rc={val})")
        return val

    def _torch_cuda_ready(self) -> bool:
        return bool((not self.is_simulated) and _TORCH is not None and (self._has_torch_cuda or _TORCH.cuda.is_initialized()))

    def _current_stream_ptr(self) -> int:
        return int(_TORCH.cuda.current_stream(self.device).cuda_stream) if (self._torch_cuda_ready() and _TORCH is not None) else 0

    def _resolve_stream(self, stream: int = 0, stream_ptr: int | None = None) -> int:
        if stream_ptr is not None:
            return int(stream_ptr)
        return int(stream) if int(stream or 0) != 0 else self._current_stream_ptr()

    @staticmethod
    def _collect_excluded_session_ids(exclude_caches: Iterable[Any] = (), exclude_session_ids: Iterable[int] = ()) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        raw_ids = [int(x or 0) for x in exclude_session_ids] + [
            int(getattr(c, "session_id", 0) or getattr(c, "_session_id", 0) or 0) for c in exclude_caches if c is not None
        ]
        for sid in raw_ids:
            if sid > 0 and sid not in seen:
                seen.add(sid)
                out.append(sid)
        return out

    @staticmethod
    def _to_u64_array(ids: Sequence[int]) -> tuple[Any, int]:
        return ((ctypes.c_uint64 * len(ids))(*(int(x) for x in ids)), len(ids)) if ids else (None, 0)

    def _raw_stats(self) -> UnifiedVmmStats:
        st = UnifiedVmmStats()
        if self._active():
            self.lib.ms_vmm_get_stats(self._hp, ctypes.byref(st))
        return st

    def reset_suite_stats(self) -> None:
        if not self._active():
            self._suite_stats_baseline = {}
            return
        if hasattr(self.lib, "ms_vmm_reset_suite_stats"):
            self.lib.ms_vmm_reset_suite_stats(self._hp)
            self._suite_stats_baseline = {}
            return
        raw = self._raw_stats()
        self._suite_stats_baseline = {k: getattr(raw, k) for k in self._CUMULATIVE_STAT_KEYS}

    def stats(self) -> UnifiedVmmStats:
        st = self._raw_stats()
        for k, base_v in (getattr(self, "_suite_stats_baseline", None) or {}).items():
            cur_v = getattr(st, k)
            setattr(st, k, max(0.0, float(cur_v) - float(base_v)) if isinstance(base_v, float) else max(0, int(cur_v) - int(base_v)))
        return st

    def stats_dict(self) -> dict[str, Any]:
        d = self.stats().to_dict()
        d["physical_pool_bytes"] = int(d["pool_total_bytes"])
        d["fine_to_super_coalesces"] = int(self.fine_to_super_coalesces())
        return d

    def quick_pool_bytes(self) -> tuple[int, int, int]:
        """Return `(pool_total_bytes, pool_free_bytes, kv_free_bytes)` via fast C ABI or `stats_dict()` fallback."""
        if not self._active():
            return 0, 0, 0
        fn = getattr(self.lib, "ms_vmm_quick_pool_bytes", None)
        if callable(fn):
            out_total = ctypes.c_uint64(0)
            out_free = ctypes.c_uint64(0)
            out_kv_free = ctypes.c_uint64(0)
            rc = fn(self._hp, ctypes.byref(out_total), ctypes.byref(out_free), ctypes.byref(out_kv_free))
            if rc is None or int(rc) == 0:
                return int(out_total.value), int(out_free.value), int(out_kv_free.value)
        st = self.stats_dict()
        return (
            int(st.get("pool_total_bytes", 0)),
            int(st.get("pool_free_bytes", 0)),
            int(st.get("kv_free_bytes", 0)),
        )

    def kv_session_any_swapped(self, session_id: int) -> bool | None:
        """O(1) query whether any region in `session_id` is currently swapped out, or `None` if unavailable."""
        if not self._active() or int(session_id) <= 0:
            return False
        fn = getattr(self.lib, "ms_vmm_kv_session_any_swapped", None)
        if not callable(fn):
            return None
        rc = int(fn(self._hp, ctypes.c_uint64(int(session_id))))
        if rc < 0:
            return None
        return bool(rc)

    def kv_free_bytes(self, for_dit: bool = False, extra_driver_free_bytes: int = 0) -> int:
        return int(self.lib.ms_vmm_kv_free_bytes(self._hp, int(bool(for_dit)), ctypes.c_uint64(max(0, int(extra_driver_free_bytes))))) if self._active() else 0

    def sync_kv_free_bytes(self, for_dit: bool = False, extra_driver_free_bytes: int = 0) -> int:
        return int(self.lib.ms_vmm_sync_kv_free_bytes(self._hp, int(bool(for_dit)), ctypes.c_uint64(max(0, int(extra_driver_free_bytes))))) if self._active() else 0

    # --- Session Lifecycle & Watermark Swap Governance ---
    def kv_session_create(self) -> int:
        return int(self.lib.ms_vmm_kv_session_create(self._hp)) if self._active() else 0

    def kv_session_destroy(self, session_id: int) -> None:
        if self._active() and int(session_id) > 0:
            self.lib.ms_vmm_kv_session_destroy(self._hp, ctypes.c_uint64(int(session_id)))

    def kv_session_touch(self, session_id: int) -> None:
        if self._active() and int(session_id) > 0:
            self.lib.ms_vmm_kv_session_touch(self._hp, ctypes.c_uint64(int(session_id)))

    def kv_session_set_pinned(self, session_id: int, pinned: bool) -> None:
        if self._active() and int(session_id) > 0:
            self.lib.ms_vmm_kv_session_set_pinned(self._hp, ctypes.c_uint64(int(session_id)), int(bool(pinned)))

    def kv_session_mark_active(self, session_id: int, stream_ptr: int = 0) -> int:
        if self._active() and int(session_id) > 0:
            return self._check_nonneg(
                int(self.lib.ms_vmm_kv_session_mark_active(self._hp, ctypes.c_uint64(int(session_id)), ctypes.c_void_p(int(stream_ptr)))),
                f"ms_vmm_kv_session_mark_active({session_id})",
            )
        return 0

    def kv_session_mark_thinking(self, session_id: int, region_ids: list[int], valid_bytes: list[int], *, trigger_watermark: bool = True, stream_ptr: int = 0) -> int:
        if not self._active():
            return 0
        n = len(region_ids)
        r_arr = (ctypes.c_int32 * n)(*(int(x) for x in region_ids)) if n > 0 else None
        v_arr = (ctypes.c_size_t * n)(*(max(0, int(x)) for x in valid_bytes)) if n > 0 else None
        return int(self.lib.ms_vmm_kv_session_mark_thinking(self._hp, ctypes.c_uint64(int(session_id)), r_arr, v_arr, ctypes.c_size_t(n), int(bool(trigger_watermark)), ctypes.c_void_p(int(stream_ptr))))

    def reclaim_thinking_kv_bytes(self, target_reclaim_bytes: int, sync: bool = True, exclude_caches: Sequence[Any] = (), stream: int = 0, *, exclude_session_ids: Sequence[int] = (), stream_ptr: int | None = None) -> int:
        if not self._active() or int(target_reclaim_bytes) <= 0:
            return 0
        excl_arr, excl_n = self._to_u64_array(self._collect_excluded_session_ids(exclude_caches, exclude_session_ids))
        return int(self.lib.ms_vmm_reclaim_thinking_kv_bytes_multi(self._hp, ctypes.c_size_t(int(target_reclaim_bytes)), int(bool(sync)), excl_arr, ctypes.c_size_t(excl_n), ctypes.c_void_p(self._resolve_stream(stream, stream_ptr))))

    def maybe_evict_thinking_kv_on_high_watermark(self, sync: bool = False, exclude_caches: Sequence[Any] = (), extra_needed_bytes: int = 0, for_dit: bool = False, stream: int = 0, *, exclude_session_ids: Sequence[int] = (), stream_ptr: int | None = None) -> int:
        if not self._active():
            return 0
        excl_arr, excl_n = self._to_u64_array(self._collect_excluded_session_ids(exclude_caches, exclude_session_ids))
        return int(self.lib.ms_vmm_maybe_evict_watermark_multi(self._hp, int(bool(sync)), excl_arr, ctypes.c_size_t(excl_n), ctypes.c_size_t(max(0, int(extra_needed_bytes))), int(bool(for_dit)), ctypes.c_void_p(self._resolve_stream(stream, stream_ptr))))

    # --- Arena 1: Persistent KV 2 MiB Paged Pool & Contiguous Regions ---
    def kv_va_base(self) -> int:
        return int(self.lib.ms_vmm_kv_va_base(self._hp))

    def kv_alloc_page(self) -> int:
        return self._check_nonneg(int(self.lib.ms_vmm_kv_alloc_page(self._hp)), "ms_vmm_kv_alloc_page")

    def kv_free_page(self, slot_idx: int, stream_ptr: int = 0) -> None:
        if self._active():
            self._check_rc(int(self.lib.ms_vmm_kv_free_page(self._hp, ctypes.c_int32(int(slot_idx)), ctypes.c_void_p(int(stream_ptr)))), f"ms_vmm_kv_free_page({slot_idx})")

    def _wrap_va_u8(self, ptr: int, nbytes: int) -> Any:
        if self.is_simulated:
            return memoryview((ctypes.c_uint8 * nbytes).from_address(ptr)).cast("B")
        view = _CudaVAView(ptr, nbytes, self)
        return _TORCH.as_tensor(view, device=f"cuda:{self.device}") if (self._torch_cuda_ready() and _TORCH is not None) else view

    def kv_page_tensor(self, slot_idx: int) -> Any:
        gran = int(self.stats().min_granularity_bytes)
        return self._wrap_va_u8(self.kv_va_base() + int(slot_idx) * gran, gran)

    def kv_region_alloc(self, max_va_bytes: int, *, session_id: int = 0) -> int:
        return self._check_nonneg(int(self.lib.ms_vmm_kv_region_alloc(self._hp, ctypes.c_size_t(int(max_va_bytes)), ctypes.c_uint64(max(0, int(session_id))))), f"ms_vmm_kv_region_alloc({max_va_bytes})")

    def kv_region_ensure(self, region_id: int, needed_bytes: int, stream_ptr: int = 0) -> int:
        va = int(self.lib.ms_vmm_kv_region_ensure(self._hp, ctypes.c_int32(int(region_id)), ctypes.c_size_t(max(1, int(needed_bytes))), ctypes.c_void_p(int(stream_ptr))))
        if va == 0:
            if last_error_code(self.lib) != MS_ERR_OOM:
                raise_last_error(self.lib, f"ms_vmm_kv_region_ensure(region={region_id}, bytes={needed_bytes}) failed")
            raise VmmOutOfMemoryError(f"ms_vmm_kv_region_ensure(region={region_id}, bytes={needed_bytes}): {last_error(self.lib)}")
        return va

    def kv_region_va(self, region_id: int) -> int:
        return int(self.lib.ms_vmm_kv_region_va(self._hp, ctypes.c_int32(int(region_id))))

    def kv_region_mapped_bytes(self, region_id: int) -> int:
        return int(self.lib.ms_vmm_kv_region_mapped_bytes(self._hp, ctypes.c_int32(int(region_id)))) if self._active() else 0

    def kv_region_uint8_view(self, region_id: int, nbytes: int | None = None) -> Any:
        if self.is_simulated and self.kv_region_is_swapped(region_id):
            raise RuntimeError(f"simulated kv_region {region_id} is currently swapped out to Host Pinned DRAM")
        ptr, mapped = self.kv_region_va(region_id), self.kv_region_mapped_bytes(region_id)
        target = mapped if nbytes is None else (min(mapped, int(nbytes)) if self.is_simulated else int(nbytes))
        if ptr == 0 or target <= 0:
            raise RuntimeError(f"kv_region {region_id} has no mapped VA")
        return self._wrap_va_u8(ptr, target)

    def kv_region_set_evictable(self, region_id: int, evictable: bool, valid_bytes: int = 0, stream_ptr: int = 0) -> None:
        if self._active():
            self._check_rc(
                int(self.lib.ms_vmm_kv_region_set_evictable(self._hp, ctypes.c_int32(int(region_id)), int(bool(evictable)), ctypes.c_size_t(max(0, int(valid_bytes))), ctypes.c_void_p(int(stream_ptr)))),
                f"ms_vmm_kv_region_set_evictable({region_id})",
            )

    def kv_region_swap_out_async(self, region_id: int, valid_bytes: int, stream_ptr: int = 0) -> int:
        return self._check_nonneg(int(self.lib.ms_vmm_kv_region_swap_out_async(self._hp, ctypes.c_int32(int(region_id)), ctypes.c_size_t(max(0, int(valid_bytes))), ctypes.c_void_p(int(stream_ptr)))), f"ms_vmm_kv_region_swap_out_async({region_id})")

    kv_region_swap_out = kv_region_swap_out_async

    def kv_region_swap_in_async(self, region_id: int, stream_ptr: int = 0) -> int:
        return self._check_nonneg(int(self.lib.ms_vmm_kv_region_swap_in_async(self._hp, ctypes.c_int32(int(region_id)), ctypes.c_void_p(int(stream_ptr)))), f"ms_vmm_kv_region_swap_in_async({region_id})")

    kv_region_swap_in = kv_region_swap_in_async

    def kv_region_is_swapped(self, region_id: int) -> bool:
        return bool(self.lib.ms_vmm_kv_region_is_swapped(self._hp, ctypes.c_int32(int(region_id)))) if self._active() else False

    def kv_region_swapped_bytes(self, region_id: int) -> int:
        return int(self.lib.ms_vmm_kv_region_swapped_bytes(self._hp, ctypes.c_int32(int(region_id)))) if self._active() else 0

    def kv_region_host_swap_view(self, region_id: int) -> tuple[int, int] | None:
        """Return `(host_pinned_ptr, valid_bytes)` if `region_id` is swapped in host RAM, else `None`."""
        if not self._active() or not hasattr(self.lib, "ms_vmm_kv_region_host_swap_view"):
            return None
        out_ptr, out_bytes = ctypes.c_uint64(0), ctypes.c_size_t(0)
        rc = int(self.lib.ms_vmm_kv_region_host_swap_view(self._hp, ctypes.c_int32(int(region_id)), ctypes.byref(out_ptr), ctypes.byref(out_bytes)))
        if rc == 0 and int(out_ptr.value) != 0:
            return int(out_ptr.value), int(out_bytes.value)
        if rc < 0:
            raise_last_error(self.lib, f"ms_vmm_kv_region_host_swap_view({region_id}) failed (rc={rc})")
        return None

    def flush_kv_swaps(self) -> None:
        if self._active():
            self._check_rc(int(self.lib.ms_vmm_kv_flush_swaps(self._hp)), "ms_vmm_kv_flush_swaps")

    def kv_region_free(self, region_id: int, stream_ptr: int = 0) -> None:
        if self._active():
            self._check_rc(int(self.lib.ms_vmm_kv_region_free(self._hp, ctypes.c_int32(int(region_id)), ctypes.c_void_p(int(stream_ptr)))), f"ms_vmm_kv_region_free({region_id})")

    def kv_regions_free_batch(self, region_ids: Sequence[int], stream_ptr: int = 0) -> None:
        if not self._active() or not region_ids:
            return
        ids = [int(r) for r in region_ids]
        if hasattr(self.lib, "ms_vmm_kv_regions_free_batch"):
            arr = (ctypes.c_int32 * len(ids))(*ids)
            self._check_rc(int(self.lib.ms_vmm_kv_regions_free_batch(self._hp, arr, ctypes.c_size_t(len(ids)), ctypes.c_void_p(int(stream_ptr)))), f"ms_vmm_kv_regions_free_batch(n={len(ids)})")
            return
        for rid in ids:
            self.kv_region_free(rid, stream_ptr=stream_ptr)

    # --- Arena 2: Scoped Transient Scratchpad (VAE / DiT Spikes) ---
    @property
    def scope_depth(self) -> int:
        with self._lock():
            return int(getattr(self, "_scope_depth", 0))

    def _end_vmm_scope(self, stream_ptr: int, *, unwinding_exc: bool = False) -> int:
        if not self._active():
            return 0
        rc = int(self.lib.ms_vmm_scope_end(self._hp, ctypes.c_void_p(int(stream_ptr))))
        if rc < 0:
            if unwinding_exc:
                _LOG.warning("ms_vmm_scope_end failed during exception unwind (rc=%d): %s", rc, last_error(self.lib))
                return rc
            raise_last_error(self.lib, f"ms_vmm_scope_end failed (rc={rc})")
        return rc

    def _pop_raw_transient_frame(self, frame: list[tuple[int, int]]) -> list[tuple[int, int]]:
        with self._lock():
            self._scope_depth = max(0, int(getattr(self, "_scope_depth", 0)) - 1)
            frames = getattr(self, "_raw_transient_frames", None)
            if not frames:
                return frame
            if frames[-1] is frame:
                return frames.pop()
            for idx in range(len(frames) - 1, -1, -1):
                if frames[idx] is frame:
                    return frames.pop(idx)
            return frames.pop()

    def allocate_transient_mib(self, size_mib: int) -> int:
        with self._lock():
            if int(getattr(self, "_scope_depth", 0)) <= 0 or not getattr(self, "_raw_transient_frames", None):
                raise RuntimeError("allocate_transient_mib requires an active transient scope")
        nbytes, s_ptr = max(4096, int(size_mib) * MIB), self._current_stream_ptr()
        self.maybe_evict_thinking_kv_on_high_watermark(sync=self.is_simulated, extra_needed_bytes=nbytes, stream=s_ptr)
        ptr = int(self.lib.ms_vmm_transient_alloc(self._hp, ctypes.c_ssize_t(nbytes), ctypes.c_void_p(s_ptr)) or 0)
        if ptr == 0:
            self.reclaim_thinking_kv_bytes(nbytes, sync=True, stream=s_ptr)
            ptr = int(self.lib.ms_vmm_transient_alloc(self._hp, ctypes.c_ssize_t(nbytes), ctypes.c_void_p(s_ptr)) or 0)
        if ptr == 0:
            if last_error_code(self.lib) == MS_ERR_OOM:
                raise_last_error(self.lib, f"ms_vmm_transient_alloc({nbytes}) failed")
            raise VmmOutOfMemoryError(f"ms_vmm_transient_alloc({nbytes}) exhausted Arena-2 VMM pool: {last_error(self.lib)}")
        with self._lock():
            if self._raw_transient_frames:
                self._raw_transient_frames[-1].append((ptr, nbytes))
            else:
                self.lib.ms_vmm_transient_free(self._hp, ctypes.c_void_p(ptr), ctypes.c_ssize_t(nbytes), ctypes.c_void_p(s_ptr))
                raise RuntimeError("allocate_transient_mib: transient scope closed concurrently")
        return ptr

    def _release_raw_transient_frame(self, frame: list[tuple[int, int]], stream_ptr: int) -> None:
        while frame:
            ptr, nbytes = frame.pop()
            self.lib.ms_vmm_transient_free(self._hp, ctypes.c_void_p(ptr), ctypes.c_ssize_t(nbytes), ctypes.c_void_p(stream_ptr))

    def set_budget_coordinator(self, coordinator: Any | None) -> None:
        self._budget_coordinator = coordinator
        if coordinator is not None:
            ctrl = getattr(coordinator, "allocator", None)
            if isinstance(ctrl, AllocatorScopeController):
                self._allocator_controller = ctrl
                if self._pt_quota_fraction is not None and ctrl.baseline_pt_fraction is None:
                    ctrl.set_baseline_memory_fraction(self._pt_quota_fraction, apply_now=False)

    def set_allocator_controller(self, controller: AllocatorScopeController | None) -> None:
        self._allocator_controller = controller
        if controller is not None and self._pt_quota_fraction is not None and controller.baseline_pt_fraction is None:
            controller.set_baseline_memory_fraction(self._pt_quota_fraction, apply_now=False)

    def _get_allocator_controller(self) -> AllocatorScopeController:
        coord = getattr(self, "_budget_coordinator", None)
        if coord is not None:
            ctrl = getattr(coord, "allocator", None)
            if isinstance(ctrl, AllocatorScopeController):
                return ctrl
        ctrl = getattr(self, "_allocator_controller", None)
        pt_frac = getattr(self, "_pt_quota_fraction", None)
        if ctrl is None:
            is_sim = bool(getattr(self, "is_simulated", False))
            has_pluggable = getattr(self, "_pluggable", None) is not None
            probe = (
                FakeGpuDeviceProbe(is_cuda=False, device_index=int(getattr(self, "device", 0)))
                if (is_sim and not has_pluggable)
                else CudaGpuDeviceProbe(
                    device=getattr(self, "device", 0),
                    device_index=int(getattr(self, "device", 0)),
                    torch_getter=lambda: _TORCH,
                    assume_cuda=has_pluggable,
                )
            )
            ctrl = AllocatorScopeController(
                probe=probe,
                update_hwm_cb=getattr(self, "_pre_scope_hwm_cb", None),
            )
            self._allocator_controller = ctrl
        if pt_frac is not None and ctrl.baseline_pt_fraction != float(pt_frac):
            ctrl.set_baseline_memory_fraction(pt_frac, apply_now=False)
        return ctrl

    @contextmanager
    def transient_scope(self, stream: int = 0):
        explicit_stream = int(stream or 0)
        ctrl = self._get_allocator_controller()
        want_lift = bool(self._pt_quota_fraction is not None or ctrl.baseline_pt_fraction is not None)
        with ctrl.allocator_scope("tripool_arena2", lift_memory_fraction=want_lift):
            self.maybe_evict_thinking_kv_on_high_watermark(sync=False, stream=explicit_stream or self._current_stream_ptr())
            frame: list[tuple[int, int]] = []
            pool = _TORCH.cuda.MemPool(self._pluggable.allocator()) if (self._pluggable is not None and _TORCH is not None) else None
            self.lib.ms_vmm_scope_begin(self._hp)
            with self._lock():
                self._scope_depth = int(getattr(self, "_scope_depth", 0)) + 1
                if not hasattr(self, "_raw_transient_frames"):
                    self._raw_transient_frames = []
                self._raw_transient_frames.append(frame)
            unwinding_exc = False
            try:
                if pool is not None:
                    assert _TORCH is not None
                    with _TORCH.cuda.use_mem_pool(pool):
                        yield pool
                else:
                    yield self
            except BaseException:
                unwinding_exc = True
                raise
            finally:
                popped = self._pop_raw_transient_frame(frame)
                del pool
                end_s = explicit_stream or self._current_stream_ptr()
                self._release_raw_transient_frame(popped, end_s)
                self._end_vmm_scope(end_s, unwinding_exc=unwinding_exc)

    def set_scoped_torch_hooks(self, *, pt_quota_fraction: float | None = None, pre_scope_hwm_cb: Callable[[], None] | None = None) -> None:
        self._pt_quota_fraction = None if pt_quota_fraction is None else float(pt_quota_fraction)
        self._pre_scope_hwm_cb = pre_scope_hwm_cb
        ctrl = (
            getattr(self._budget_coordinator, "allocator", None)
            if self._budget_coordinator is not None
            else self._allocator_controller
        )
        if isinstance(ctrl, AllocatorScopeController):
            if self._pt_quota_fraction is not None:
                ctrl.set_baseline_memory_fraction(self._pt_quota_fraction, apply_now=False)
            if pre_scope_hwm_cb is not None:
                ctrl.set_update_hwm_cb(pre_scope_hwm_cb)

    @property
    def last_scope_default_peak_bytes(self) -> int:
        return int(getattr(self, "_last_scope_default_peak_bytes", 0))

    def reset_scope_default_peak(self) -> None:
        self._last_scope_default_peak_bytes = 0

    def run_in_transient_scope(self, fn: Callable[..., Any], *args: Any, stream: int = 0, clone_fn: Callable[[Any], Any] | None = None, **kwargs: Any) -> Any:
        explicit_stream = int(stream or 0)
        ctrl = self._get_allocator_controller()
        want_lift = bool(self._pt_quota_fraction is not None or ctrl.baseline_pt_fraction is not None)
        cloner = clone_fn if clone_fn is not None else _clone_outputs
        frame: list[tuple[int, int]] = []

        # Bug A5: keep `allocator_scope("tripool_arena2", ...)` active ALL THE WAY through
        # `_release_raw_transient_frame` and `ms_vmm_scope_end` so Arena-2 is fully unmapped
        # before releasing pool-tag isolation or restoring the baseline memory fraction!
        if self._pluggable is None or _TORCH is None:
            with ctrl.allocator_scope("tripool_arena2", lift_memory_fraction=want_lift):
                entered_sim = False
                had_exc_sim = False
                popped_sim: list[tuple[int, int]] = frame
                try:
                    self.maybe_evict_thinking_kv_on_high_watermark(sync=False, stream=explicit_stream or self._current_stream_ptr())
                    self.lib.ms_vmm_scope_begin(self._hp)
                    entered_sim = True
                    with self._lock():
                        self._scope_depth = int(getattr(self, "_scope_depth", 0)) + 1
                        if not hasattr(self, "_raw_transient_frames"):
                            self._raw_transient_frames = []
                        self._raw_transient_frames.append(frame)
                    pooled_out = None
                    try:
                        pooled_out = fn(*args, **kwargs)
                        safe_out = cloner(pooled_out)
                    except BaseException as exc:
                        had_exc_sim = True
                        pooled_out = None
                        try:
                            if exc.__traceback__ is not None:
                                traceback.clear_frames(exc.__traceback__)
                        except Exception:
                            pass
                        raise
                    finally:
                        popped_sim = self._pop_raw_transient_frame(frame)
                        pooled_out = None
                finally:
                    if entered_sim:
                        end_s = explicit_stream or self._current_stream_ptr()
                        self._release_raw_transient_frame(popped_sim, end_s)
                        self._end_vmm_scope(end_s, unwinding_exc=had_exc_sim)
            return safe_out

        if self._pre_scope_hwm_cb is not None and self.scope_depth == 0:
            self._pre_scope_hwm_cb()
        with ctrl.allocator_scope("tripool_arena2", lift_memory_fraction=want_lift):
            entered_cuda = False
            mempool_peak_cleared = cloner_ok = had_exc = False
            peak_after_clone_b: int | None = None
            res_before_drop_b: int | None = None
            popped_cuda: list[tuple[int, int]] = frame
            try:
                self.maybe_evict_thinking_kv_on_high_watermark(sync=False, stream=explicit_stream or self._current_stream_ptr())
                pool = _TORCH.cuda.MemPool(self._pluggable.allocator())
                self.lib.ms_vmm_scope_begin(self._hp)
                entered_cuda = True
                with self._lock():
                    self._scope_depth = int(getattr(self, "_scope_depth", 0)) + 1
                    depth_now = self._scope_depth
                    if not hasattr(self, "_raw_transient_frames"):
                        self._raw_transient_frames = []
                    self._raw_transient_frames.append(frame)
                pooled_out = None
                try:
                    with _TORCH.cuda.use_mem_pool(pool):
                        pooled_out = fn(*args, **kwargs)
                    if self._pre_scope_hwm_cb is not None and depth_now == 1 and self._torch_cuda_ready():
                        _TORCH.cuda.reset_peak_memory_stats(self.device)
                        mempool_peak_cleared = True
                    try:
                        safe_out = cloner(pooled_out)
                    except BaseException:
                        ctrl.release_torch_cache("tripool_cloner_retry", record_hwm=False, allow_inside_pool=True)
                        safe_out = cloner(pooled_out)
                    cloner_ok = True
                except BaseException as exc:
                    had_exc = True
                    pooled_out = None
                    try:
                        if exc.__traceback__ is not None:
                            traceback.clear_frames(exc.__traceback__)
                    except Exception:
                        pass
                    raise
                finally:
                    popped_cuda = self._pop_raw_transient_frame(frame)
                    depth_after = self.scope_depth
                    has_res_api = (
                        mempool_peak_cleared and cloner_ok and self._pre_scope_hwm_cb is not None and depth_after == 0
                        and self._torch_cuda_ready()
                        and callable(getattr(_TORCH.cuda, "max_memory_reserved", None))
                        and callable(getattr(_TORCH.cuda, "memory_reserved", None))
                    )
                    peak_after_clone_b = int(_TORCH.cuda.max_memory_reserved(self.device)) if has_res_api else None
                    res_before_drop_b = int(_TORCH.cuda.memory_reserved(self.device)) if has_res_api else None
                    pooled_out = None
                    del pool
                    try:
                        live_after_del = int(self._raw_stats().transient_live_allocs)
                    except Exception:
                        live_after_del = 1
                    if had_exc or live_after_del > 0:
                        gc.collect()
                        if self._torch_cuda_ready():
                            try:
                                ctrl.release_torch_cache("tripool_scope_cleanup", record_hwm=False, allow_inside_pool=True)
                            except Exception:
                                pass
                        try:
                            if int(self._raw_stats().transient_live_allocs) > 0:
                                gc.collect()
                        except Exception:
                            pass
            finally:
                if entered_cuda:
                    if self._pre_scope_hwm_cb is not None and self.scope_depth == 0 and self._torch_cuda_ready():
                        if not (mempool_peak_cleared and cloner_ok):
                            _TORCH.cuda.reset_peak_memory_stats(self.device)
                        elif peak_after_clone_b is not None and res_before_drop_b is not None:
                            res_after_drop_b = int(_TORCH.cuda.memory_reserved(self.device))
                            pool_live_b = max(0, res_before_drop_b - res_after_drop_b)
                            self._last_scope_default_peak_bytes = max(
                                self.last_scope_default_peak_bytes,
                                max(res_after_drop_b, peak_after_clone_b - pool_live_b),
                            )
                            if pool_live_b > 0:
                                _TORCH.cuda.reset_peak_memory_stats(self.device)
                        self._pre_scope_hwm_cb()
                    end_s = explicit_stream or self._current_stream_ptr()
                    self._release_raw_transient_frame(popped_cuda, end_s)
                    self._end_vmm_scope(end_s, unwinding_exc=had_exc)
        return safe_out

    # --- Arena 3: Opportunistic Expert Cache ---
    def register_expert(self, num_layers: int, layer_stride_mib: int, mirror: NumaMemfdMirror | None, *, mirror_offset: int = 0, mirror_nbytes: int | None = None) -> int:
        if mirror is not None:
            mirror.pin_cuda(self)
            off = max(0, int(mirror_offset))
            rem = max(0, int(mirror.nbytes) - off)
            eff = rem if mirror_nbytes is None else min(rem, max(0, int(mirror_nbytes)))
            base_ptr = (int(mirror.ptr) + off) if int(mirror.ptr) != 0 else 0
        else:
            base_ptr, eff = 0, 0
        return self._check_nonneg(int(self.lib.ms_vmm_expert_register(self._hp, int(num_layers), ctypes.c_size_t(int(layer_stride_mib)), ctypes.c_void_p(base_ptr), ctypes.c_size_t(eff))), "ms_vmm_expert_register")

    def register_expert_variable(
        self,
        layer_strides_mib: Sequence[int],
        mirror: NumaMemfdMirror | None,
        *,
        mirror_offset: int = 0,
        mirror_nbytes: int | None = None,
    ) -> int:
        """Innovation 5A: Register a variable-stride expert bank with per-layer super-aligned VA strides."""
        strides = [max(1, int(s)) for s in layer_strides_mib]
        if not strides:
            raise ValueError("layer_strides_mib must be non-empty")
        if mirror is not None:
            mirror.pin_cuda(self)
            off = max(0, int(mirror_offset))
            rem = max(0, int(mirror.nbytes) - off)
            eff = rem if mirror_nbytes is None else min(rem, max(0, int(mirror_nbytes)))
            base_ptr = (int(mirror.ptr) + off) if int(mirror.ptr) != 0 else 0
        else:
            base_ptr, eff = 0, 0
        arr = (ctypes.c_size_t * len(strides))(*strides)
        return self._check_nonneg(
            int(self.lib.ms_vmm_expert_register_variable(self._hp, int(len(strides)), arr, ctypes.c_void_p(base_ptr), ctypes.c_size_t(eff))),
            "ms_vmm_expert_register_variable",
        )

    def set_expert_host_mirror(
        self,
        expert_id: int,
        mirror: NumaMemfdMirror | None,
        *,
        mirror_offset: int = 0,
        mirror_nbytes: int | None = None,
    ) -> None:
        if mirror is not None:
            mirror.pin_cuda(self)
            off = max(0, int(mirror_offset))
            rem = max(0, int(mirror.nbytes) - off)
            eff = rem if mirror_nbytes is None else min(rem, max(0, int(mirror_nbytes)))
            base_ptr = (int(mirror.ptr) + off) if int(mirror.ptr) != 0 else 0
        else:
            base_ptr, eff = 0, 0
        self._check_rc(
            int(self.lib.ms_vmm_expert_set_host_mirror(self._hp, int(expert_id), ctypes.c_void_p(base_ptr), ctypes.c_size_t(eff))),
            "ms_vmm_expert_set_host_mirror",
        )

    def expert_layer_va(self, expert_id: int, layer_idx: int) -> int:
        return int(self.lib.ms_vmm_expert_layer_va(self._hp, int(expert_id), int(layer_idx)))

    def expert_layer_stride_bytes(self, expert_id: int) -> int:
        return int(self.lib.ms_vmm_expert_layer_stride_bytes(self._hp, int(expert_id)))

    def expert_layer_stride_bytes_at(self, expert_id: int, layer_idx: int) -> int:
        if hasattr(self.lib, "ms_vmm_expert_layer_stride_bytes_at"):
            return int(self.lib.ms_vmm_expert_layer_stride_bytes_at(self._hp, int(expert_id), int(layer_idx)))
        return self.expert_layer_stride_bytes(expert_id)

    def expert_layer_uint8_view(self, expert_id: int, layer_idx: int) -> Any:
        if self.is_simulated and not self.materialize_va_bytes:
            return memoryview(b"")
        return self._wrap_va_u8(self.expert_layer_va(expert_id, layer_idx), self.expert_layer_stride_bytes_at(expert_id, layer_idx))

    def set_expert_pinned(self, expert_id: int, pinned: bool) -> None:
        self._check_rc(int(self.lib.ms_vmm_expert_set_pinned(self._hp, int(expert_id), int(bool(pinned)))), "ms_vmm_expert_set_pinned")

    def set_expert_layer_used_bytes(self, expert_id: int, layer_idx: int, used_bytes: int) -> None:
        self._check_rc(int(self.lib.ms_vmm_expert_set_layer_used_bytes(self._hp, int(expert_id), int(layer_idx), ctypes.c_size_t(int(used_bytes)))), "ms_vmm_expert_set_layer_used_bytes")

    def load_expert_layers_sync(self, expert_id: int, start_layer: int, end_layer: int) -> None:
        self._check_rc(int(self.lib.ms_vmm_expert_load_layers_sync(self._hp, int(expert_id), int(start_layer), int(end_layer))), "ms_vmm_expert_load_layers_sync")

    def prefetch_expert_async(self, expert_id: int, start_layer: int, end_layer: int) -> int:
        return self._check_nonneg(int(self.lib.ms_vmm_expert_prefetch_async(self._hp, int(expert_id), int(start_layer), int(end_layer))), "ms_vmm_expert_prefetch_async")

    def wait_expert_layer(self, expert_id: int, layer_idx: int, stream_ptr: int = 0) -> None:
        self._check_rc(int(self.lib.ms_vmm_expert_wait_layer(self._hp, int(expert_id), int(layer_idx), ctypes.c_void_p(int(stream_ptr)))), f"ms_vmm_expert_wait_layer({expert_id}, {layer_idx})")

    def sync_expert_h2d(self, expert_id: int) -> None:
        if self._active():
            self._check_rc(int(self.lib.ms_vmm_expert_sync_h2d(self._hp, int(expert_id))), f"ms_vmm_expert_sync_h2d({expert_id})")

    def coalesce_fine_to_super(self, max_super: int = 0) -> int:
        return int(self.lib.ms_vmm_coalesce_fine_to_super(self._hp, ctypes.c_size_t(max(0, int(max_super))))) if self._active() else 0

    def fine_to_super_coalesces(self) -> int:
        if not self._active():
            return 0
        fn = getattr(self.lib, "ms_vmm_fine_to_super_coalesces", None)
        return int(fn(self._hp)) if callable(fn) else 0

    def release_free_overflow_bytes(self, target_bytes: int = 0) -> int:
        return int(self.lib.ms_vmm_release_free_overflow(self._hp, ctypes.c_size_t(max(0, int(target_bytes))))) if self._active() else 0

    def ensure_expert_headroom(self, expert_id: int, needed_bytes: int, exclude_session_ids: Sequence[int] = (), stream: int = 0) -> int:
        if not self._active() or int(needed_bytes) <= 0:
            return 0
        excl_arr, excl_n = self._to_u64_array(self._collect_excluded_session_ids(exclude_session_ids=exclude_session_ids))
        return int(self.lib.ms_vmm_ensure_expert_headroom(self._hp, ctypes.c_int(int(expert_id)), ctypes.c_size_t(int(needed_bytes)), excl_arr, ctypes.c_size_t(excl_n), ctypes.c_void_p(self._resolve_stream(stream))))

    def evict_expert_range(self, expert_id: int, start_layer: int, end_layer: int, stream_ptr: int = 0) -> int:
        return self._check_nonneg(int(self.lib.ms_vmm_expert_evict_range(self._hp, int(expert_id), int(start_layer), int(end_layer), ctypes.c_void_p(int(stream_ptr)))), "ms_vmm_expert_evict_range")

    def expert_resident_count(self, expert_id: int) -> int:
        return int(self.lib.ms_vmm_expert_resident_count(self._hp, int(expert_id)))

    def expert_is_resident(self, expert_id: int, layer_idx: int) -> bool:
        return bool(self.lib.ms_vmm_expert_is_resident(self._hp, int(expert_id), int(layer_idx)))

    def _track_pinned_mirror(self, mirror: NumaMemfdMirror) -> None:
        with self._mu:
            mid = id(mirror)
            prev = self._pinned_mirrors.get(mid)
            prev_cnt = prev[1] if (prev is not None and prev[0]() is mirror) else 0
            self._pinned_mirrors[mid] = (weakref.ref(mirror), prev_cnt + 1)

    def _shutdown_impl(self, *, from_del: bool = False) -> None:
        if getattr(self, "_closed", True):
            return
        with self._mu:
            if self._closed:
                return
            self._closed, h, self._handle, self._pluggable, self._scope_depth = True, self._handle, 0, None, 0
            mirrors, frames = list(self._pinned_mirrors.values()), list(self._raw_transient_frames)
            self._pinned_mirrors.clear()
            self._raw_transient_frames.clear()
        if not from_del and gc is not None:
            gc.collect()
        rc = 0
        # Bug A7: ALWAYS shut down C++ TriPoolVMM (joining `streamer_thread_` and draining H2D DMAs)
        # BEFORE unpinning shared host mirrors!
        try:
            if h:
                for frame in frames:
                    for ptr, nbytes in frame:
                        self.lib.ms_vmm_transient_free(ctypes.c_void_p(h), ctypes.c_void_p(ptr), ctypes.c_ssize_t(nbytes), ctypes.c_void_p(0))
                rc = int(self.lib.ms_vmm_shutdown(ctypes.c_void_p(h)))
                self.lib.ms_vmm_destroy(ctypes.c_void_p(h))
        finally:
            for ref, hold_cnt in mirrors:
                m_obj = ref()
                if m_obj is not None:
                    for _ in range(max(1, int(hold_cnt))):
                        try:
                            m_obj.unpin_cuda()
                        except Exception:
                            pass
        if rc != 0 and not from_del:
            raise RuntimeError(f"ms_vmm_shutdown failed (rc={rc})")

    def shutdown(self) -> None:
        self._shutdown_impl(from_del=False)


class SimulatedTriPoolBackend(TriPoolVMM):
    """Convenience `TriPoolVMM(simulated=True)` subclass executing identical C++17 `HostMmapPageAdapter`."""

    is_simulated = True

    def __init__(
        self,
        device: int = 0,
        super_pool_mib: int = 14336,
        fine_kv_pool_mib: int = 128,
        super_handle_mib: int = 64,
        allow_overflow: bool = False,
        materialize_va_bytes: bool = False,
        *,
        kv_swap_high_watermark: float = 0.85,
        kv_swap_low_watermark: float = 0.65,
        kv_swap_min_idle_s: float = 1.0,
        max_pool_bytes: int | None = None,
        prefer_kv_swap_over_expert_evict: bool = False,
        kv_vmm_only: bool = False,
    ) -> None:
        pool_gib = max(16, (max(0, int(super_pool_mib)) + max(0, int(fine_kv_pool_mib)) + 2047) // 1024)
        super().__init__(
            device=device, super_pool_mib=super_pool_mib, fine_kv_pool_mib=fine_kv_pool_mib, super_handle_mib=super_handle_mib,
            transient_va_gib=pool_gib, kv_va_gib=16, allow_overflow=allow_overflow, simulated=True, materialize_va_bytes=materialize_va_bytes,
            kv_swap_high_watermark=kv_swap_high_watermark, kv_swap_low_watermark=kv_swap_low_watermark, kv_swap_min_idle_s=kv_swap_min_idle_s,
            max_pool_bytes=max_pool_bytes, prefer_kv_swap_over_expert_evict=prefer_kv_swap_over_expert_evict, kv_vmm_only=kv_vmm_only, init_torch_cuda=False,
        )
