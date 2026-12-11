"""Thin RAII wrappers over `libcrossfade_runtime.so` plus real GPU-VA `VmmKvCache` and `ExpertPager`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
import ctypes
from dataclasses import dataclass, field
import gc
import math
import threading
import time
from typing import Any, Iterator

from .._ffi import (
    CF_OK,
    CfMirrorInfoC,
    CfVmmStatsC,
    VmmOutOfMemoryError,
    VmmStats,
    check_runtime_rc,
    runtime_lib,
    runtime_lib_path,
)
from ..config import MIB, TopologySpec, VmmConfig

ALIGN_BYTES = 512


class _CudaVAView:
    """Zero-copy non-owning CUDA Array Interface v3 view over a raw `cuMemMap` device VA."""

    def __init__(self, ptr: int, nbytes: int, owner: Any) -> None:
        self._owner = owner
        self.ptr = int(ptr)
        self.nbytes = int(nbytes)
        self.__cuda_array_interface__ = {
            "shape": (self.nbytes,),
            "typestr": "|u1",
            "data": (self.ptr, False),
            "version": 3,
        }

    def __len__(self) -> int:
        return self.nbytes

    def __getitem__(self, item: slice) -> "_CudaVAView":
        if not isinstance(item, slice):
            raise TypeError("_CudaVAView only supports contiguous byte slicing")
        start, stop, step = item.indices(self.nbytes)
        if step != 1:
            raise ValueError("_CudaVAView requires step=1 slicing")
        return _CudaVAView(self.ptr + start, max(0, stop - start), self._owner)


def _current_stream_ptr(device: Any = 0) -> int:
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.current_stream(device).cuda_stream)
    except Exception:
        pass
    return 0


def _sync_stream(device: Any = 0) -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.current_stream(device).synchronize()
    except Exception:
        pass


# ==================== TriPoolVmm ====================


class TriPoolVmm:
    """RAII wrapper around C++17 `TriPoolVMM` (`cf_vmm_*` + `cf_alloc`/`cf_free` in `libcrossfade_runtime.so`)."""

    def __init__(
        self,
        config: VmmConfig,
        *,
        device: int = 0,
        simulated: bool = False,
        max_pool_bytes: int = 0,
    ) -> None:
        self._lib = runtime_lib()
        self.device = int(device)
        self.is_simulated = bool(simulated)
        self.config = config
        self._handle = None
        self._closed = True
        self._pluggable: Any = None
        self._has_torch_cuda = False
        self._allocator_ctrl: Any = None
        self._scope_depth = 0
        self._lock = threading.RLock()

        if not self.is_simulated:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.set_device(self.device)
                    _ = torch.zeros(1, device=f"cuda:{self.device}")
                    torch.cuda.synchronize(self.device)
                    self._has_torch_cuda = True
            except Exception:
                self._has_torch_cuda = False

        c_cfg = config.to_c(device=self.device, simulated=self.is_simulated, max_pool_bytes=int(max_pool_bytes))
        handle = self._lib.cf_vmm_create(ctypes.byref(c_cfg))
        if not handle:
            check_runtime_rc(1, "cf_vmm_create", self._lib)
        self._handle = handle
        self._closed = False

        if self._has_torch_cuda:
            try:
                import torch

                self._pluggable = torch.cuda.CUDAPluggableAllocator(str(runtime_lib_path()), "cf_alloc", "cf_free")
            except BaseException:
                self.close()
                raise

    @property
    def lib_path(self) -> str:
        return str(runtime_lib_path())

    @property
    def has_pluggable_allocator(self) -> bool:
        return self._pluggable is not None

    def set_allocator_controller(self, controller: Any | None) -> None:
        self._allocator_ctrl = controller

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        self._pluggable = None
        h, self._handle = self._handle, None
        if h:
            try:
                self._lib.cf_vmm_shutdown(h)
            finally:
                self._lib.cf_vmm_destroy(h)

    def __del__(self) -> None:
        self.close()

    def stats(self) -> VmmStats:
        st = CfVmmStatsC()
        if not self._closed and self._handle:
            self._lib.cf_vmm_get_stats(self._handle, ctypes.byref(st))
        return VmmStats.from_c(st)

    def reset_suite_stats(self) -> None:
        if not self._closed and self._handle:
            self._lib.cf_vmm_reset_suite_stats(self._handle)

    def quick_pool_bytes(self) -> tuple[int, int, int]:
        if self._closed or not self._handle:
            return 0, 0, 0
        pt, pf, kf = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
        rc = int(self._lib.cf_vmm_quick_pool_bytes(self._handle, ctypes.byref(pt), ctypes.byref(pf), ctypes.byref(kf)))
        check_runtime_rc(rc, "cf_vmm_quick_pool_bytes", self._lib)
        return int(pt.value), int(pf.value), int(kf.value)

    def kv_free_bytes(self, *, for_dit: bool = False, extra_driver_free_bytes: int = 0) -> int:
        if self._closed or not self._handle:
            return 0
        return int(self._lib.cf_vmm_kv_free_bytes(self._handle, 1 if for_dit else 0, int(extra_driver_free_bytes)))

    def coalesce_fine_to_super(self, max_super: int = 1024) -> int:
        if self._closed or not self._handle:
            return 0
        return int(self._lib.cf_vmm_coalesce_fine_to_super(self._handle, int(max_super)))

    def release_free_overflow(self, target_bytes: int) -> int:
        if self._closed or not self._handle:
            return 0
        return int(self._lib.cf_vmm_release_free_overflow(self._handle, int(target_bytes)))

    def maybe_evict_watermark(
        self,
        *,
        sync: bool = False,
        exclude_sessions: Sequence[int] = (),
        extra_needed_bytes: int = 0,
        for_dit: bool = False,
        stream_ptr: int = 0,
    ) -> int:
        if self._closed or not self._handle:
            return 0
        n = len(exclude_sessions)
        c_ex = (ctypes.c_uint64 * n)(*(int(x) for x in exclude_sessions)) if n else None
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        return int(
            self._lib.cf_vmm_maybe_evict_watermark(
                self._handle,
                1 if sync else 0,
                c_ex,
                n,
                int(max(0, extra_needed_bytes)),
                1 if for_dit else 0,
                ctypes.c_void_p(eff_s),
            )
        )

    def wrap_va_u8(self, ptr: int, nbytes: int) -> Any:
        """Create a zero-copy `uint8` view (CUDA Tensor on real GPU, `memoryview` on simulated VMM)."""
        if self.is_simulated:
            return memoryview((ctypes.c_uint8 * int(nbytes)).from_address(int(ptr))).cast("B")
        view = _CudaVAView(int(ptr), int(nbytes), self)
        if self._has_torch_cuda:
            import torch

            return torch.as_tensor(view, device=f"cuda:{self.device}")
        return view

    @contextmanager
    def transient_scope(self, stream_ptr: int = 0) -> Iterator[Any]:
        """Enter Arena-2 transient scratchpad wired to PyTorch `CUDAPluggableAllocator` + `MemPool`."""
        explicit_s = int(stream_ptr or 0)
        eff_s = explicit_s if explicit_s else (0 if self.is_simulated else _current_stream_ptr(self.device))
        ctrl = self._allocator_ctrl
        want_lift = bool(ctrl is not None and getattr(ctrl, "baseline_pt_fraction", None) is not None)
        alloc_cm = ctrl.allocator_scope("tripool_arena2", lift_memory_fraction=want_lift) if ctrl is not None else nullcontext()

        if self.config.allow_overflow and not self.is_simulated and ctrl is not None:
            ctrl.release_torch_cache()

        with alloc_cm:
            self.maybe_evict_watermark(sync=False, stream_ptr=eff_s)
            pool = None
            if self._pluggable is not None:
                import torch

                pool = torch.cuda.MemPool(self._pluggable.allocator())
            self._lib.cf_vmm_scope_begin(self._handle)
            with self._lock:
                self._scope_depth += 1
            unwinding = False
            try:
                if pool is not None:
                    import torch

                    with torch.cuda.use_mem_pool(pool):
                        yield pool
                else:
                    yield self
            except BaseException:
                unwinding = True
                raise
            finally:
                with self._lock:
                    self._scope_depth = max(0, self._scope_depth - 1)
                    at_root = self._scope_depth == 0
                del pool
                end_s = explicit_s if explicit_s else (0 if self.is_simulated else _current_stream_ptr(self.device))
                rc = int(self._lib.cf_vmm_scope_end(self._handle, ctypes.c_void_p(end_s)))
                if self.config.allow_overflow and not self.is_simulated and at_root:
                    self.release_free_overflow(64 * 1024 * MIB)
                if rc != CF_OK and not unwinding:
                    check_runtime_rc(rc, "cf_vmm_scope_end", self._lib)

    def run_in_transient_scope(
        self,
        fn: Callable[..., Any],
        *args: Any,
        clone_fn: Callable[[Any], Any] | None = None,
        stream_ptr: int = 0,
        **kwargs: Any,
    ) -> Any:
        """Execute `fn` in Arena-2 `MemPool`, then clone output into default PyTorch HBM BEFORE unmapping Arena 2."""
        explicit_s = int(stream_ptr or 0)
        eff_s = explicit_s if explicit_s else (0 if self.is_simulated else _current_stream_ptr(self.device))
        ctrl = self._allocator_ctrl
        want_lift = bool(ctrl is not None and getattr(ctrl, "baseline_pt_fraction", None) is not None)
        alloc_cm = ctrl.allocator_scope("tripool_arena2", lift_memory_fraction=want_lift) if ctrl is not None else nullcontext()

        if self.config.allow_overflow and not self.is_simulated and ctrl is not None:
            ctrl.release_torch_cache()

        with alloc_cm:
            self.maybe_evict_watermark(sync=False, stream_ptr=eff_s)
            pool = None
            if self._pluggable is not None:
                import torch

                pool = torch.cuda.MemPool(self._pluggable.allocator())
            self._lib.cf_vmm_scope_begin(self._handle)
            with self._lock:
                self._scope_depth += 1
            unwinding = False
            raw_out = None
            try:
                if pool is not None:
                    import torch

                    with torch.cuda.use_mem_pool(pool):
                        raw_out = fn(*args, **kwargs)
                    # Now outside `use_mem_pool`: default allocator is active while Arena-2 pages remain mapped!
                    cloned = clone_fn(raw_out) if clone_fn is not None else raw_out
                    if cloned is not raw_out:
                        raw_out = None
                        gc.collect()
                    return cloned
                raw_out = fn(*args, **kwargs)
                return clone_fn(raw_out) if clone_fn is not None else raw_out
            except BaseException:
                unwinding = True
                raise
            finally:
                raw_out = None
                with self._lock:
                    self._scope_depth = max(0, self._scope_depth - 1)
                    at_root = self._scope_depth == 0
                del pool
                end_s = explicit_s if explicit_s else (0 if self.is_simulated else _current_stream_ptr(self.device))
                rc = int(self._lib.cf_vmm_scope_end(self._handle, ctypes.c_void_p(end_s)))
                if self.config.allow_overflow and not self.is_simulated and at_root:
                    self.release_free_overflow(64 * 1024 * MIB)
                if rc != CF_OK and not unwinding:
                    check_runtime_rc(rc, "cf_vmm_scope_end", self._lib)

    # --- Arena 1: KV sessions & regions ---
    def kv_session_create(self) -> int:
        return int(self._lib.cf_vmm_kv_session_create(self._handle))

    def kv_session_destroy(self, session_id: int) -> None:
        if not self._closed and self._handle and session_id > 0:
            self._lib.cf_vmm_kv_session_destroy(self._handle, int(session_id))

    def kv_session_set_pinned(self, session_id: int, pinned: bool) -> None:
        if not self._closed and self._handle and session_id > 0:
            self._lib.cf_vmm_kv_session_set_pinned(self._handle, int(session_id), 1 if pinned else 0)

    def kv_session_mark_active(self, session_id: int, stream_ptr: int = 0) -> None:
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        rc = int(self._lib.cf_vmm_kv_session_mark_active(self._handle, int(session_id), ctypes.c_void_p(eff_s)))
        check_runtime_rc(rc, "cf_vmm_kv_session_mark_active", self._lib)

    def kv_session_mark_thinking(
        self,
        session_id: int,
        region_ids: Sequence[int],
        valid_bytes: Sequence[int],
        *,
        trigger_watermark: bool = True,
        stream_ptr: int = 0,
    ) -> int:
        n = len(region_ids)
        c_rids = (ctypes.c_int32 * n)(*(int(x) for x in region_ids)) if n else None
        c_vb = (ctypes.c_size_t * n)(*(int(x) for x in valid_bytes)) if n else None
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        return int(
            self._lib.cf_vmm_kv_session_mark_thinking(
                self._handle, int(session_id), c_rids, c_vb, n, 1 if trigger_watermark else 0, ctypes.c_void_p(eff_s)
            )
        )

    def kv_session_any_swapped(self, session_id: int) -> bool:
        if self._closed or not self._handle or session_id <= 0:
            return False
        return int(self._lib.cf_vmm_kv_session_any_swapped(self._handle, int(session_id))) != 0

    def reclaim_thinking_kv(
        self, target_bytes: int, *, sync: bool = True, exclude_sessions: Sequence[int] = (), stream_ptr: int = 0
    ) -> int:
        n = len(exclude_sessions)
        c_ex = (ctypes.c_uint64 * n)(*(int(x) for x in exclude_sessions)) if n else None
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        return int(
            self._lib.cf_vmm_reclaim_thinking_kv(
                self._handle, int(target_bytes), 1 if sync else 0, c_ex, n, ctypes.c_void_p(eff_s)
            )
        )

    def kv_region_alloc(self, max_va_bytes: int, session_id: int = 0) -> int:
        rid = int(self._lib.cf_vmm_kv_region_alloc(self._handle, int(max_va_bytes), int(session_id)))
        if rid < 0:
            check_runtime_rc(int(self._lib.cf_last_error_code()) or 1, "cf_vmm_kv_region_alloc", self._lib)
        return rid

    def kv_region_ensure(self, region_id: int, needed_bytes: int, stream_ptr: int = 0) -> int:
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        va = int(self._lib.cf_vmm_kv_region_ensure(self._handle, int(region_id), int(needed_bytes), ctypes.c_void_p(eff_s)))
        if va == 0:
            check_runtime_rc(int(self._lib.cf_last_error_code()) or 1, "cf_vmm_kv_region_ensure", self._lib)
        return va

    def kv_region_va(self, region_id: int) -> int:
        return int(self._lib.cf_vmm_kv_region_va(self._handle, int(region_id)))

    def kv_region_mapped_bytes(self, region_id: int) -> int:
        return int(self._lib.cf_vmm_kv_region_mapped_bytes(self._handle, int(region_id)))

    def kv_region_uint8_view(self, region_id: int, nbytes: int | None = None) -> Any:
        if self.is_simulated and self.kv_region_is_swapped(region_id):
            raise RuntimeError(f"simulated kv_region {region_id} is currently swapped out to host RAM")
        ptr = self.kv_region_va(region_id)
        mapped = self.kv_region_mapped_bytes(region_id)
        target = mapped if nbytes is None else (min(mapped, int(nbytes)) if self.is_simulated else int(nbytes))
        if ptr == 0 or target <= 0:
            raise RuntimeError(f"kv_region {region_id} has no mapped VA (ptr={ptr}, mapped={mapped})")
        return self.wrap_va_u8(ptr, target)

    def kv_regions_free_batch(self, region_ids: Sequence[int], stream_ptr: int = 0) -> None:
        if not region_ids or self._closed or not self._handle:
            return
        n = len(region_ids)
        arr = (ctypes.c_int32 * n)(*(int(x) for x in region_ids))
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        rc = int(self._lib.cf_vmm_kv_regions_free_batch(self._handle, arr, n, ctypes.c_void_p(eff_s)))
        check_runtime_rc(rc, "cf_vmm_kv_regions_free_batch", self._lib)

    def kv_region_swap_out_async(self, region_id: int, valid_bytes: int, stream_ptr: int = 0) -> None:
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        rc = int(self._lib.cf_vmm_kv_region_swap_out_async(self._handle, int(region_id), int(valid_bytes), ctypes.c_void_p(eff_s)))
        check_runtime_rc(rc, "cf_vmm_kv_region_swap_out_async", self._lib)

    def kv_region_swap_in_async(self, region_id: int, stream_ptr: int = 0) -> None:
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        rc = int(self._lib.cf_vmm_kv_region_swap_in_async(self._handle, int(region_id), ctypes.c_void_p(eff_s)))
        check_runtime_rc(rc, "cf_vmm_kv_region_swap_in_async", self._lib)

    def kv_region_is_swapped(self, region_id: int) -> bool:
        return int(self._lib.cf_vmm_kv_region_is_swapped(self._handle, int(region_id))) != 0

    def kv_region_host_swap_view(self, region_id: int) -> tuple[int, int] | None:
        ptr = ctypes.c_uint64(0)
        vb = ctypes.c_size_t(0)
        rc = int(self._lib.cf_vmm_kv_region_host_swap_view(self._handle, int(region_id), ctypes.byref(ptr), ctypes.byref(vb)))
        if rc != CF_OK or ptr.value == 0:
            return None
        return int(ptr.value), int(vb.value)

    def kv_flush_swaps(self) -> None:
        rc = int(self._lib.cf_vmm_kv_flush_swaps(self._handle))
        check_runtime_rc(rc, "cf_vmm_kv_flush_swaps", self._lib)

    # --- Arena 3: Experts ---
    def expert_register(self, layer_strides_mib: Sequence[int], host_ptr: int = 0, host_bytes: int = 0) -> int:
        n = len(layer_strides_mib)
        arr = (ctypes.c_size_t * n)(*(int(x) for x in layer_strides_mib))
        eid = int(self._lib.cf_vmm_expert_register(self._handle, n, arr, ctypes.c_void_p(int(host_ptr)), int(host_bytes)))
        if eid < 0:
            check_runtime_rc(int(self._lib.cf_last_error_code()) or 1, "cf_vmm_expert_register", self._lib)
        return eid

    def expert_layer_va(self, expert_id: int, layer_idx: int) -> int:
        return int(self._lib.cf_vmm_expert_layer_va(self._handle, int(expert_id), int(layer_idx)))

    def expert_layer_stride_bytes(self, expert_id: int, layer_idx: int) -> int:
        return int(self._lib.cf_vmm_expert_layer_stride_bytes(self._handle, int(expert_id), int(layer_idx)))

    def expert_layer_uint8_view(self, expert_id: int, layer_idx: int) -> Any:
        va = self.expert_layer_va(expert_id, layer_idx)
        stride_b = self.expert_layer_stride_bytes(expert_id, layer_idx)
        if va == 0 or stride_b <= 0:
            raise RuntimeError(f"expert {expert_id} layer {layer_idx} has no valid VA (va={va}, stride={stride_b})")
        return self.wrap_va_u8(va, stride_b)

    def expert_set_pinned(self, expert_id: int, pinned: bool) -> None:
        check_runtime_rc(
            int(self._lib.cf_vmm_expert_set_pinned(self._handle, int(expert_id), 1 if pinned else 0)),
            "cf_vmm_expert_set_pinned",
            self._lib,
        )

    def expert_set_host_mirror(self, expert_id: int, host_ptr: int, host_bytes: int) -> None:
        check_runtime_rc(
            int(self._lib.cf_vmm_expert_set_host_mirror(self._handle, int(expert_id), ctypes.c_void_p(int(host_ptr)), int(host_bytes))),
            "cf_vmm_expert_set_host_mirror",
            self._lib,
        )

    def expert_set_layer_used_bytes(self, expert_id: int, layer_idx: int, used_bytes: int) -> None:
        check_runtime_rc(
            int(self._lib.cf_vmm_expert_set_layer_used_bytes(self._handle, int(expert_id), int(layer_idx), int(used_bytes))),
            "cf_vmm_expert_set_layer_used_bytes",
            self._lib,
        )

    def expert_load_sync(self, expert_id: int, start_layer: int, end_layer: int) -> None:
        check_runtime_rc(
            int(self._lib.cf_vmm_expert_load_sync(self._handle, int(expert_id), int(start_layer), int(end_layer))),
            "cf_vmm_expert_load_sync",
            self._lib,
        )

    def expert_prefetch_async(self, expert_id: int, start_layer: int, end_layer: int) -> None:
        check_runtime_rc(
            int(self._lib.cf_vmm_expert_prefetch_async(self._handle, int(expert_id), int(start_layer), int(end_layer))),
            "cf_vmm_expert_prefetch_async",
            self._lib,
        )

    def expert_wait_layer(self, expert_id: int, layer_idx: int, stream_ptr: int = 0) -> None:
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        check_runtime_rc(
            int(self._lib.cf_vmm_expert_wait_layer(self._handle, int(expert_id), int(layer_idx), ctypes.c_void_p(eff_s))),
            "cf_vmm_expert_wait_layer",
            self._lib,
        )

    def expert_sync_h2d(self, expert_id: int) -> None:
        check_runtime_rc(int(self._lib.cf_vmm_expert_sync_h2d(self._handle, int(expert_id))), "cf_vmm_expert_sync_h2d", self._lib)

    def expert_evict_range(self, expert_id: int, start_layer: int, end_layer: int, stream_ptr: int = 0) -> None:
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        check_runtime_rc(
            int(self._lib.cf_vmm_expert_evict_range(self._handle, int(expert_id), int(start_layer), int(end_layer), ctypes.c_void_p(eff_s))),
            "cf_vmm_expert_evict_range",
            self._lib,
        )

    def expert_is_resident(self, expert_id: int, layer_idx: int) -> bool:
        return int(self._lib.cf_vmm_expert_is_resident(self._handle, int(expert_id), int(layer_idx))) != 0

    def expert_resident_count(self, expert_id: int) -> int:
        return int(self._lib.cf_vmm_expert_resident_count(self._handle, int(expert_id)))

    def ensure_expert_headroom(
        self, expert_id: int, needed_bytes: int, *, exclude_sessions: Sequence[int] = (), stream_ptr: int = 0
    ) -> int:
        if self._closed or not self._handle or needed_bytes <= 0:
            return 0
        n = len(exclude_sessions)
        c_ex = (ctypes.c_uint64 * n)(*(int(x) for x in exclude_sessions)) if n else None
        eff_s = int(stream_ptr) if stream_ptr else (0 if self.is_simulated else _current_stream_ptr(self.device))
        return int(
            self._lib.cf_vmm_ensure_expert_headroom(
                self._handle, int(expert_id), int(needed_bytes), c_ex, n, ctypes.c_void_p(eff_s)
            )
        )


# ==================== NumaMirror, H2dLock, PeerTransport ====================


class NumaMirror:
    """RAII wrapper around C++17 `NumaMirror` (`memfd_create` + NUMA `mbind` + optional CUDA pinning)."""

    def __init__(self, handle: Any) -> None:
        self._lib = runtime_lib()
        self._handle = handle

    @classmethod
    def create(cls, nbytes: int, numa_node: int = 0, name: str = "cf_mirror", data: bytes | None = None) -> "NumaMirror":
        lib = runtime_lib()
        buf = ctypes.create_string_buffer(data) if data else None
        h = lib.cf_mirror_create(int(nbytes), int(numa_node), name.encode("utf-8"), buf, len(data) if data else 0)
        if not h:
            check_runtime_rc(1, "cf_mirror_create", lib)
        return cls(h)

    @classmethod
    def attach_proc_fd(cls, leader_pid: int, leader_fd: int, nbytes: int, numa_node: int = 0) -> "NumaMirror":
        lib = runtime_lib()
        h = lib.cf_mirror_attach_proc_fd(int(leader_pid), int(leader_fd), int(nbytes), int(numa_node))
        if not h:
            check_runtime_rc(1, "cf_mirror_attach_proc_fd", lib)
        return cls(h)

    def info(self) -> dict[str, int]:
        out = CfMirrorInfoC()
        check_runtime_rc(int(self._lib.cf_mirror_info(self._handle, ctypes.byref(out))), "cf_mirror_info", self._lib)
        return {
            "ptr": int(out.ptr),
            "nbytes": int(out.nbytes),
            "fd": int(out.fd),
            "numa_node": int(out.numa_node),
            "inode": int(out.inode),
            "numa_bound": int(out.numa_bound),
            "is_pinned": int(out.is_pinned),
        }

    @property
    def ptr(self) -> int:
        return self.info()["ptr"]

    @property
    def nbytes(self) -> int:
        return self.info()["nbytes"]

    def pin_cuda(self, *, simulated: bool = False) -> None:
        if self.info()["is_pinned"]:
            return
        check_runtime_rc(int(self._lib.cf_mirror_pin_cuda(self._handle, 1 if simulated else 0)), "cf_mirror_pin_cuda", self._lib)

    def unpin_cuda(self) -> None:
        if self._handle:
            self._lib.cf_mirror_unpin_cuda(self._handle)

    def as_uint8_tensor(self) -> Any:
        import torch

        info = self.info()
        buf = (ctypes.c_uint8 * info["nbytes"]).from_address(info["ptr"])
        return torch.frombuffer(buf, dtype=torch.uint8)

    def write(self, offset: int, data: bytes) -> None:
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        check_runtime_rc(int(self._lib.cf_mirror_write(self._handle, int(offset), buf, len(data))), "cf_mirror_write", self._lib)

    def read(self, offset: int, length: int) -> bytes:
        buf = (ctypes.c_uint8 * int(length))()
        check_runtime_rc(int(self._lib.cf_mirror_read(self._handle, int(offset), buf, int(length))), "cf_mirror_read", self._lib)
        return bytes(buf)

    def close(self) -> None:
        h, self._handle = self._handle, None
        if h:
            self._lib.cf_mirror_destroy(h)

    def __del__(self) -> None:
        self.close()


class H2dLock:
    """Per-PCIe-half-node concurrency limiter backed by C++17 `H2dLock` (thread + cross-process POSIX `flock`)."""

    def __init__(
        self,
        topology: TopologySpec,
        *,
        max_concurrent_per_half: int = 1,
        lock_dir: str = "",
        cross_process: bool | None = None,
    ) -> None:
        self._lib = runtime_lib()
        self.lock_dir = str(lock_dir or "")
        self.cross_process = bool(cross_process) if cross_process is not None else bool(self.lock_dir)
        n = int(topology.num_gpus)
        g_ids = (ctypes.c_int * n)(*range(n))
        grp_ids = (ctypes.c_int * n)(*(topology.half_group_id(g) for g in range(n)))
        self._handle = self._lib.cf_h2d_lock_create(
            g_ids, grp_ids, n, int(max_concurrent_per_half), self.lock_dir.encode("utf-8") if self.lock_dir else None
        )
        if not self._handle:
            check_runtime_rc(1, "cf_h2d_lock_create", self._lib)

    @contextmanager
    def process_slot(self, gpu_id: int) -> Iterator[int]:
        """Acquire cross-process POSIX `flock` + intra-process slot for `gpu_id`'s PCIe half-node."""
        check_runtime_rc(
            int(self._lib.cf_h2d_lock_acquire_thread(self._handle, int(gpu_id))),
            "cf_h2d_lock_acquire_thread",
            self._lib,
        )
        gid = ctypes.c_int(-1)
        fd = -1
        try:
            fd = int(self._lib.cf_h2d_lock_acquire_flock(self._handle, int(gpu_id), ctypes.byref(gid)))
            if fd < 0:
                check_runtime_rc(int(self._lib.cf_last_error_code()) or 1, "cf_h2d_lock_acquire_flock", self._lib)
            yield int(gid.value)
        finally:
            if fd >= 0:
                self._lib.cf_h2d_lock_release_flock(fd)
            self._lib.cf_h2d_lock_release_thread(self._handle, int(gpu_id))

    @contextmanager
    def slot(self, gpu_id: int) -> Iterator[None]:
        """Acquire half-node H2D pacing slot (uses cross-process POSIX `flock` when `cross_process=True`)."""
        if self.cross_process:
            with self.process_slot(gpu_id):
                yield
            return
        check_runtime_rc(
            int(self._lib.cf_h2d_lock_acquire_thread(self._handle, int(gpu_id))),
            "cf_h2d_lock_acquire_thread",
            self._lib,
        )
        try:
            yield
        finally:
            self._lib.cf_h2d_lock_release_thread(self._handle, int(gpu_id))

    def close(self) -> None:
        h, self._handle = self._handle, None
        if h:
            self._lib.cf_h2d_lock_destroy(h)

    def __del__(self) -> None:
        self.close()


class PeerTransport:
    """RAII wrapper around C++17 `PeerTransport` (`NCCL` / `TCP` / `InMemory`)."""

    def __init__(
        self,
        handle: Any,
        *,
        rank: int,
        world_size: int,
        kind: str = "inmem",
        device_index: int = 0,
        mem_bus_handle: Any = None,
    ) -> None:
        self._lib = runtime_lib()
        self._handle = handle
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.kind = str(kind)
        self.device_index = int(device_index)
        self._mem_bus = mem_bus_handle

    @property
    def is_nccl(self) -> bool:
        return self.kind == "nccl"

    @classmethod
    def create_nccl(cls, rank: int, world_size: int, uid_bytes: bytes, device_index: int) -> "PeerTransport":
        lib = runtime_lib()
        uid = (ctypes.c_uint8 * 128).from_buffer_copy(uid_bytes)
        h = lib.cf_nccl_create(int(rank), int(world_size), uid, int(device_index), None)
        if not h:
            check_runtime_rc(1, "cf_nccl_create", lib)
        return cls(h, rank=rank, world_size=world_size, kind="nccl", device_index=device_index)

    @classmethod
    def create_tcp(cls, rank: int, world_size: int, bind_host: str = "127.0.0.1") -> "PeerTransport":
        lib = runtime_lib()
        h = lib.cf_tcp_create(int(rank), int(world_size), bind_host.encode("utf-8"))
        if not h:
            check_runtime_rc(1, "cf_tcp_create", lib)
        return cls(h, rank=rank, world_size=world_size, kind="tcp")

    @property
    def bound_port(self) -> int:
        return int(self._lib.cf_tcp_bound_port(self._handle))

    def set_peer(self, peer_rank: int, host: str, port: int) -> None:
        rc = int(self._lib.cf_tcp_set_peer(self._handle, int(peer_rank), host.encode("utf-8"), int(port)))
        check_runtime_rc(rc, "cf_tcp_set_peer", self._lib)

    def send_bytes(self, data: bytes, dst_rank: int) -> float:
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        ms = float(self._lib.cf_transport_send(self._handle, buf, len(data), int(dst_rank), None, 1))
        if ms < 0.0:
            check_runtime_rc(1, "cf_transport_send", self._lib)
        return ms

    def recv_bytes(self, nbytes: int, src_rank: int) -> tuple[bytes, float]:
        buf = (ctypes.c_uint8 * int(nbytes))()
        actual = ctypes.c_size_t(0)
        elapsed = ctypes.c_double(0.0)
        rc = int(
            self._lib.cf_transport_recv(
                self._handle, buf, int(nbytes), int(src_rank), None, 1, ctypes.byref(actual), ctypes.byref(elapsed)
            )
        )
        check_runtime_rc(rc, "cf_transport_recv", self._lib)
        return bytes(buf[: actual.value]), float(elapsed.value)

    def send_tensor(self, tensor: Any, dst_rank: int, *, stream_ptr: int = 0, sync_stream: bool = True) -> float:
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        ms = float(
            self._lib.cf_transport_send(
                self._handle,
                ctypes.c_void_p(int(tensor.data_ptr())),
                nbytes,
                int(dst_rank),
                ctypes.c_void_p(int(stream_ptr)),
                1 if sync_stream else 0,
            )
        )
        if ms < 0.0:
            check_runtime_rc(1, "cf_transport_send", self._lib)
        return ms

    def recv_tensor(self, dst_tensor: Any, src_rank: int, *, stream_ptr: int = 0, sync_stream: bool = True) -> float:
        nbytes = int(dst_tensor.numel()) * int(dst_tensor.element_size())
        actual = ctypes.c_size_t(0)
        elapsed = ctypes.c_double(0.0)
        rc = int(
            self._lib.cf_transport_recv(
                self._handle,
                ctypes.c_void_p(int(dst_tensor.data_ptr())),
                nbytes,
                int(src_rank),
                ctypes.c_void_p(int(stream_ptr)),
                1 if sync_stream else 0,
                ctypes.byref(actual),
                ctypes.byref(elapsed),
            )
        )
        check_runtime_rc(rc, "cf_transport_recv", self._lib)
        return float(elapsed.value)

    def wait_cuda_event(self, cu_event: int, stream_ptr: int = 0) -> None:
        rc = int(self._lib.cf_transport_wait_event(self._handle, ctypes.c_void_p(int(cu_event)), ctypes.c_void_p(int(stream_ptr))))
        check_runtime_rc(rc, "cf_transport_wait_event", self._lib)

    def record_cuda_event(self, cu_event: int, stream_ptr: int = 0) -> None:
        rc = int(self._lib.cf_transport_record_event(self._handle, ctypes.c_void_p(int(cu_event)), ctypes.c_void_p(int(stream_ptr))))
        check_runtime_rc(rc, "cf_transport_record_event", self._lib)

    def sync_transfer_stream(self, stream_ptr: int = 0) -> None:
        rc = int(self._lib.cf_transport_sync_stream(self._handle, ctypes.c_void_p(int(stream_ptr))))
        check_runtime_rc(rc, "cf_transport_sync_stream", self._lib)

    def close(self) -> None:
        h, self._handle = self._handle, None
        if h:
            self._lib.cf_transport_close(h)
            self._lib.cf_transport_destroy(h)

    def __del__(self) -> None:
        self.close()


# ==================== VmmKvCache ====================


class _AutoResidentLayerMap(dict):
    """Layer tensor map intercepting `NaiveCache` reads & writes with auto swap-in and Arena-1 VMM routing."""

    def __init__(self, owner: "VmmKvCache", kind: str, num_layers: int) -> None:
        super().__init__({l: None for l in range(num_layers)})
        self._owner = owner
        self._kind = kind

    def _prepare_read(self) -> None:
        if self._owner.is_swapped:
            self._owner.ensure_resident()

    def __getitem__(self, layer_idx: int) -> Any:
        self._prepare_read()
        return super().__getitem__(int(layer_idx))

    def get(self, layer_idx: int, default: Any = None) -> Any:
        self._prepare_read()
        return super().get(int(layer_idx), default)

    def values(self) -> Any:
        self._prepare_read()
        return super().values()

    def items(self) -> Any:
        self._prepare_read()
        return super().items()

    def __setitem__(self, layer_idx: int, value: Any) -> None:
        lidx = int(layer_idx)
        stored = self._owner._store_layer_tensor(self._kind, lidx, value)
        super().__setitem__(lidx, stored)


class VmmKvCache:
    """Contiguous-VA KV cache backed directly by `TriPoolVmm` Arena-1 2 MiB pages with zero-copy views & host swap."""

    _compat_subclasses: dict[type, type] = {}
    _compat_base_cls: type | None = None

    @classmethod
    def create_compat(
        cls,
        base_cls: type,
        num_layers: int,
        vmm: TriPoolVmm | None = None,
        *,
        max_va_bytes_per_tensor: int = 32 * MIB,
    ) -> "VmmKvCache":
        """Create a `VmmKvCache` dynamically subclassing `base_cls` (e.g. `NaiveCache`) with zero `vllm_omni` imports."""
        if base_cls is object or issubclass(cls, base_cls):
            return cls(num_layers, vmm=vmm, max_va_bytes_per_tensor=max_va_bytes_per_tensor)
        sub = cls._compat_subclasses.get(base_cls)
        if sub is None:

            class _CompatVmmKvCache(cls, base_cls):  # type: ignore[valid-type, misc]
                _compat_base_cls = base_cls

                def __init__(
                    self,
                    n_layers: int,
                    vmm: TriPoolVmm | None = None,
                    *,
                    max_va_bytes_per_tensor: int = 32 * MIB,
                ) -> None:
                    cls.__init__(self, n_layers, vmm=vmm, max_va_bytes_per_tensor=max_va_bytes_per_tensor)

                @staticmethod
                def merge(caches: Sequence[Any]) -> Any:
                    return base_cls.merge(caches)

            _CompatVmmKvCache.__name__ = f"VmmKvCache_{base_cls.__name__}"
            sub = _CompatVmmKvCache
            cls._compat_subclasses[base_cls] = sub
        return sub(num_layers, vmm=vmm, max_va_bytes_per_tensor=max_va_bytes_per_tensor)

    def __init__(
        self,
        num_layers: int,
        vmm: TriPoolVmm | None = None,
        *,
        max_va_bytes_per_tensor: int = 32 * MIB,
    ) -> None:
        self._closed = False
        self._num_layers = int(num_layers)
        self.vmm = vmm
        self.max_va_bytes = max(2 * MIB, int(max_va_bytes_per_tensor))
        self.key_cache: dict[int, Any] = _AutoResidentLayerMap(self, "k", self._num_layers)
        self.value_cache: dict[int, Any] = _AutoResidentLayerMap(self, "v", self._num_layers)
        self.key_values_lens: list[int] | None = None
        self.cow_shared_prefix_len = 0
        self._session_id = vmm.kv_session_create() if vmm is not None else 0
        self._regions: dict[tuple[str, int], int] = {}
        self._region_caps: dict[tuple[str, int], int] = {}
        self._mapped_bytes: dict[tuple[str, int], int] = {}
        self._capacity_views: dict[tuple[str, int], Any] = {}
        self._lengths: dict[tuple[str, int], int] = {}
        self._row_bytes: dict[tuple[str, int], int] = {}
        self._dtypes: dict[tuple[str, int], Any] = {}
        self._trailing_shapes: dict[tuple[str, int], tuple[int, ...]] = {}
        self._valid_bytes: dict[tuple[str, int], int] = {}
        self._swapped = False
        self._reclaim_cb: Callable[[int], int] | None = None

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def session_id(self) -> int:
        return self._session_id

    @property
    def is_swapped(self) -> bool:
        if self._swapped:
            return True
        if self.vmm is not None and not self.vmm._closed and self._session_id > 0:
            return self.vmm.kv_session_any_swapped(self._session_id)
        return False

    def logical_bytes(self) -> int:
        if self._valid_bytes:
            return sum(int(v) for v in self._valid_bytes.values())
        total = 0
        for l in range(self.num_layers):
            for mp in (self.key_cache, self.value_cache):
                t = dict.get(mp, l)
                if t is not None and hasattr(t, "numel"):
                    total += int(t.numel()) * int(t.element_size())
        return total

    def seq_len(self) -> int:
        if ("k", 0) in self._lengths:
            return int(self._lengths[("k", 0)])
        k0 = dict.get(self.key_cache, 0)
        return int(k0.shape[0]) if k0 is not None else 0

    def _build_capacity_view(
        self,
        key: tuple[str, int],
        rid: int,
        mapped_b: int,
        row_b: int,
        trailing: tuple[int, ...],
        dtype: Any,
    ) -> Any:
        assert self.vmm is not None
        import torch

        cap_tokens = max(1, int(mapped_b) // max(1, int(row_b)))
        usable_b = cap_tokens * int(row_b)
        u8_view = self.vmm.kv_region_uint8_view(rid, int(mapped_b))
        if self.vmm.is_simulated:
            cap = torch.frombuffer(u8_view[:usable_b], dtype=torch.uint8, count=usable_b).view(dtype).reshape((cap_tokens, *trailing))
        else:
            cap = u8_view[:usable_b].view(dtype).reshape((cap_tokens, *trailing))
        self._capacity_views[key] = cap
        return cap

    def _ensure_region_with_reclaim(self, rid: int, needed_bytes: int, stream_ptr: int) -> None:
        assert self.vmm is not None
        excl = (self._session_id,) if self._session_id > 0 else ()
        try:
            self.vmm.kv_region_ensure(rid, needed_bytes, stream_ptr=stream_ptr)
            return
        except VmmOutOfMemoryError:
            pass
        if self.vmm.reclaim_thinking_kv(max(2 * MIB, needed_bytes), sync=True, exclude_sessions=excl, stream_ptr=stream_ptr) > 0:
            try:
                self.vmm.kv_region_ensure(rid, needed_bytes, stream_ptr=stream_ptr)
                return
            except VmmOutOfMemoryError:
                pass
        if callable(self._reclaim_cb):
            self._reclaim_cb(max(256 * MIB, needed_bytes))
        self.vmm.kv_region_ensure(rid, needed_bytes, stream_ptr=stream_ptr)

    def _ensure_capacity_view(
        self,
        kind: str,
        layer_idx: int,
        needed_tokens: int,
        row_b: int,
        trailing: tuple[int, ...],
        dtype: Any,
        stream_ptr: int,
    ) -> Any:
        assert self.vmm is not None
        key = (kind, layer_idx)
        needed_bytes = max(1, int(needed_tokens) * int(row_b))
        cv = self._capacity_views.get(key)
        if (
            cv is not None
            and not self.is_swapped
            and self._mapped_bytes.get(key, 0) >= needed_bytes
            and int(cv.shape[0]) >= needed_tokens
            and tuple(int(d) for d in cv.shape[1:]) == trailing
            and cv.dtype == dtype
        ):
            return cv

        rid = self._regions.get(key)
        cur_cap = self._region_caps.get(key, 0)
        if rid is not None and needed_bytes > cur_cap:
            # Grow VA region cleanly by allocating a 2x region, copying live rows, and freeing old region.
            old_len = int(self._lengths.get(key, 0))
            old_cv = self._capacity_views.get(key)
            new_cap = max(self.max_va_bytes, needed_bytes * 2, cur_cap * 2)
            new_rid = self.vmm.kv_region_alloc(new_cap, self._session_id)
            try:
                self._ensure_region_with_reclaim(new_rid, needed_bytes, stream_ptr)
                new_mapped = self.vmm.kv_region_mapped_bytes(new_rid)
                new_cv = self._build_capacity_view(key, new_rid, new_mapped, row_b, trailing, dtype)
                if old_cv is not None and old_len > 0:
                    new_cv[:old_len].copy_(old_cv[:old_len])
            except BaseException:
                self.vmm.kv_regions_free_batch([new_rid], stream_ptr=stream_ptr)
                raise
            self._regions[key] = new_rid
            self._region_caps[key] = new_cap
            self._mapped_bytes[key] = new_mapped
            self.vmm.kv_regions_free_batch([rid], stream_ptr=stream_ptr)
            return new_cv

        allocated_new = False
        if rid is None:
            cap = max(self.max_va_bytes, needed_bytes)
            rid = self.vmm.kv_region_alloc(cap, self._session_id)
            self._regions[key] = rid
            self._region_caps[key] = cap
            allocated_new = True
        try:
            self._ensure_region_with_reclaim(rid, needed_bytes, stream_ptr)
        except BaseException:
            if allocated_new:
                self._regions.pop(key, None)
                self._region_caps.pop(key, None)
                self.vmm.kv_regions_free_batch([rid], stream_ptr=stream_ptr)
            raise
        mapped = self.vmm.kv_region_mapped_bytes(rid)
        self._mapped_bytes[key] = mapped
        return self._build_capacity_view(key, rid, mapped, row_b, trailing, dtype)

    def prealloc_layer_tensor(self, kind: str, layer_idx: int, shape: Sequence[int], dtype: Any) -> Any:
        """Pre-allocate a writable zero-copy Arena-1 VA tensor for streaming NCCL receive."""
        import torch

        lidx = int(layer_idx)
        key = (kind, lidx)
        shp = tuple(int(d) for d in shape)
        seq_l = shp[0] if shp else 0
        trailing = shp[1:]
        elem_sz = int(torch.empty((), dtype=dtype).element_size())
        row_b = max(1, (math.prod(trailing) if trailing else 1) * elem_sz)
        target_map = self.key_cache if kind == "k" else self.value_cache

        if self.vmm is None:
            dev = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
            t = torch.empty(shp, dtype=dtype, device=dev)
            dict.__setitem__(target_map, lidx, t)
            self._lengths[key] = seq_l
            self._row_bytes[key] = row_b
            self._dtypes[key] = dtype
            self._trailing_shapes[key] = trailing
            self._valid_bytes[key] = seq_l * row_b
            return t

        self.ensure_resident()
        stream_ptr = 0 if self.vmm.is_simulated else _current_stream_ptr(self.vmm.device)
        cv = self._ensure_capacity_view(kind, lidx, max(1, seq_l), row_b, trailing, dtype, stream_ptr)
        view = cv[:seq_l]
        dict.__setitem__(target_map, lidx, view)
        self._lengths[key] = seq_l
        self._row_bytes[key] = row_b
        self._dtypes[key] = dtype
        self._trailing_shapes[key] = trailing
        self._valid_bytes[key] = seq_l * row_b
        return view

    def _store_layer_tensor(self, kind: str, layer_idx: int, value: Any) -> Any:
        """Route `cache.key_cache[l] = tensor` writes into `TriPoolVmm` Arena-1 VA pages (zero duplicate HBM)."""
        key = (kind, layer_idx)
        if value is None:
            rid = self._regions.pop(key, None)
            self._region_caps.pop(key, None)
            self._mapped_bytes.pop(key, None)
            self._capacity_views.pop(key, None)
            self._lengths.pop(key, None)
            self._row_bytes.pop(key, None)
            self._dtypes.pop(key, None)
            self._trailing_shapes.pop(key, None)
            self._valid_bytes.pop(key, None)
            if rid is not None and self.vmm is not None and not self.vmm._closed:
                self.vmm.kv_regions_free_batch([rid])
            return None

        if not hasattr(value, "shape") or not hasattr(value, "numel"):
            return value

        seq_l = int(value.shape[0]) if len(value.shape) > 0 else 0
        trailing = tuple(int(d) for d in value.shape[1:])
        row_b = max(1, (int(value.numel()) // max(1, seq_l)) * int(value.element_size()))

        if self.vmm is None:
            self._lengths[key] = seq_l
            self._row_bytes[key] = row_b
            self._dtypes[key] = value.dtype
            self._trailing_shapes[key] = trailing
            self._valid_bytes[key] = seq_l * row_b
            return value

        self.ensure_resident()
        rid = self._regions.get(key)
        # Fast-path: if `value` is already a zero-copy prefix view into our own Arena-1 VA region, avoid copy.
        if (
            rid is not None
            and not self.vmm.is_simulated
            and hasattr(value, "data_ptr")
            and int(value.data_ptr()) == self.vmm.kv_region_va(rid)
            and seq_l * row_b <= self._mapped_bytes.get(key, 0)
        ):
            self._lengths[key] = seq_l
            self._row_bytes[key] = row_b
            self._dtypes[key] = value.dtype
            self._trailing_shapes[key] = trailing
            self._valid_bytes[key] = seq_l * row_b
            return value

        stream_ptr = 0 if self.vmm.is_simulated else _current_stream_ptr(self.vmm.device)
        cv = self._ensure_capacity_view(kind, layer_idx, max(1, seq_l), row_b, trailing, value.dtype, stream_ptr)
        if seq_l > 0:
            src = value.detach().cpu() if self.vmm.is_simulated else value.detach()
            cv[:seq_l].copy_(src)
        view = cv[:seq_l]
        if self.vmm.is_simulated and getattr(value, "is_cuda", False):
            view = view.to(value.device)
        self._lengths[key] = seq_l
        self._row_bytes[key] = row_b
        self._dtypes[key] = value.dtype
        self._trailing_shapes[key] = trailing
        self._valid_bytes[key] = seq_l * row_b
        return view

    def append_layer(self, layer_idx: int, k_new: Any, v_new: Any) -> tuple[Any, Any]:
        """Append `[T_new, ...]` K/V tensors in-place into `TriPoolVmm` Arena-1 VA (zero duplicate PyTorch HBM)."""
        import torch

        self.ensure_resident()
        lidx = int(layer_idx)
        for kind, store, tensor in (("k", self.key_cache, k_new), ("v", self.value_cache, v_new)):
            key = (kind, lidx)
            if self.vmm is None:
                old = dict.get(store, lidx)
                merged = tensor if old is None else torch.cat([old, tensor], dim=0)
                dict.__setitem__(store, lidx, merged)
                seq_l = int(merged.shape[0])
                trailing = tuple(int(d) for d in merged.shape[1:])
                row_b = max(1, (int(merged.numel()) // max(1, seq_l)) * int(merged.element_size()))
                self._lengths[key] = seq_l
                self._row_bytes[key] = row_b
                self._dtypes[key] = merged.dtype
                self._trailing_shapes[key] = trailing
                self._valid_bytes[key] = seq_l * row_b
                continue

            delta = int(tensor.shape[0])
            trailing = tuple(int(d) for d in tensor.shape[1:])
            row_b = max(1, (int(tensor.numel()) // max(1, delta)) * int(tensor.element_size()))
            old_len = int(self._lengths.get(key, 0))
            new_len = old_len + delta
            stream_ptr = 0 if self.vmm.is_simulated else _current_stream_ptr(self.vmm.device)
            cv = self._ensure_capacity_view(kind, lidx, max(1, new_len), row_b, trailing, tensor.dtype, stream_ptr)
            if delta > 0:
                src = tensor.detach().cpu() if self.vmm.is_simulated else tensor.detach()
                cv[old_len:new_len].copy_(src)
            view = cv[:new_len]
            if self.vmm.is_simulated and getattr(tensor, "is_cuda", False):
                view = view.to(tensor.device)
            dict.__setitem__(store, lidx, view)
            self._lengths[key] = new_len
            self._row_bytes[key] = row_b
            self._dtypes[key] = tensor.dtype
            self._trailing_shapes[key] = trailing
            self._valid_bytes[key] = new_len * row_b
        return dict.get(self.key_cache, lidx), dict.get(self.value_cache, lidx)

    def truncate(self, target_seq_len: int) -> None:
        target = max(0, int(target_seq_len))
        if target == 0 and self.vmm is not None and self._regions:
            rids = list(self._regions.values())
            self._regions.clear()
            self._region_caps.clear()
            self._mapped_bytes.clear()
            self._capacity_views.clear()
            self._lengths.clear()
            self._row_bytes.clear()
            self._dtypes.clear()
            self._trailing_shapes.clear()
            self._valid_bytes.clear()
            for l in range(self.num_layers):
                dict.__setitem__(self.key_cache, l, None)
                dict.__setitem__(self.value_cache, l, None)
            self._swapped = False
            self.vmm.kv_regions_free_batch(rids)
            return

        for l in range(self.num_layers):
            for kind, store in (("k", self.key_cache), ("v", self.value_cache)):
                key = (kind, l)
                cur = dict.get(store, l)
                if cur is not None and int(cur.shape[0]) > target:
                    dict.__setitem__(store, l, None if target == 0 else cur[:target])
                if key in self._lengths and self._lengths[key] > target:
                    self._lengths[key] = target
                    self._valid_bytes[key] = target * self._row_bytes.get(key, 0)

    def set_pinned(self, pinned: bool) -> None:
        if self.vmm is not None and self._session_id > 0:
            self.vmm.kv_session_set_pinned(self._session_id, pinned)

    def pin_without_swap_in(self, pinned: bool) -> None:
        """Pin/unpin VMM session without forcing H2D swap-in (for direct host-to-NCCL streaming)."""
        self.set_pinned(pinned)

    def mark_thinking(self, *, trigger_watermark: bool = False, stream_ptr: int = 0) -> int:
        """Mark all Arena-1 regions as evictable during think-time WITHOUT eager PCIe swap-out."""
        if self.vmm is None or self._swapped or not self._regions or self._session_id <= 0:
            return 0
        rids: list[int] = []
        vbytes: list[int] = []
        for key, rid in self._regions.items():
            vb = int(self._valid_bytes.get(key, 0))
            if vb > 0:
                rids.append(int(rid))
                vbytes.append(vb)
        if not rids:
            return 0
        return self.vmm.kv_session_mark_thinking(
            self._session_id,
            rids,
            vbytes,
            trigger_watermark=trigger_watermark,
            stream_ptr=stream_ptr,
        )

    def swap_out(self, *, stream_ptr: int = 0) -> int:
        """Async-swap all Arena-1 regions to host pinned memory, releasing VA tensor refs and returning reclaimed bytes."""
        if self.vmm is None or self._swapped or not self._regions:
            return 0
        reclaimed = 0
        for key, rid in self._regions.items():
            vb = self._valid_bytes.get(key, 0)
            if vb > 0:
                self.vmm.kv_region_swap_out_async(rid, vb, stream_ptr=stream_ptr)
                reclaimed += vb
        self.vmm.kv_flush_swaps()
        # Drop tensor views pointing at now-unmapped VA pages; metadata retains exact shapes/dtypes for restore.
        self._capacity_views.clear()
        for l in range(self.num_layers):
            dict.__setitem__(self.key_cache, l, None)
            dict.__setitem__(self.value_cache, l, None)
        self._swapped = True
        return reclaimed

    def ensure_resident(self, *, stream_ptr: int = 0) -> None:
        if self.vmm is None or not self.is_swapped:
            return
        excl = (self._session_id,) if self._session_id > 0 else ()

        def _do_swap_in() -> None:
            assert self.vmm is not None
            if self._session_id > 0:
                self.vmm.kv_session_mark_active(self._session_id, stream_ptr=stream_ptr)
            else:
                for rid in self._regions.values():
                    if self.vmm.kv_region_is_swapped(rid):
                        self.vmm.kv_region_swap_in_async(rid, stream_ptr=stream_ptr)
            self.vmm.kv_flush_swaps()

        try:
            _do_swap_in()
        except VmmOutOfMemoryError:
            need_b = max(256 * MIB, self.logical_bytes())
            self.vmm.reclaim_thinking_kv(need_b, sync=True, exclude_sessions=excl, stream_ptr=stream_ptr)
            if callable(self._reclaim_cb):
                self._reclaim_cb(need_b)
            _do_swap_in()
        self._swapped = False
        # Rebuild zero-copy VA views for all restored layers.
        for key, rid in self._regions.items():
            kind, lidx = key
            seq_l = int(self._lengths.get(key, 0))
            row_b = int(self._row_bytes.get(key, 0))
            dtype = self._dtypes.get(key)
            trailing = self._trailing_shapes.get(key)
            mapped = self.vmm.kv_region_mapped_bytes(rid)
            self._mapped_bytes[key] = mapped
            if seq_l > 0 and row_b > 0 and dtype is not None and trailing is not None and mapped > 0:
                cv = self._build_capacity_view(key, rid, mapped, row_b, trailing, dtype)
                dict.__setitem__(self.key_cache if kind == "k" else self.value_cache, lidx, cv[:seq_l])

    def collect_direct_stream_views(self) -> list[tuple[int, int]]:
        """Return `(host_ptr, valid_bytes)` views for swapped regions without H2D swap-in."""
        if self.vmm is None:
            return []
        views: list[tuple[int, int]] = []
        for rid in self._regions.values():
            hv = self.vmm.kv_region_host_swap_view(rid)
            if hv is not None:
                views.append(hv)
        return views

    def collect_stream_layer_views(self) -> tuple[list[dict[str, Any] | None], list[Any], int]:
        """Collect flat `uint8` tensor views (CUDA VA or host-swapped pinned RAM) for chunked streaming NCCL."""
        import torch

        layers_meta: list[dict[str, Any] | None] = []
        views: list[Any] = []
        total_bytes = 0

        for lidx in range(self.num_layers):
            k_key, v_key = ("k", lidx), ("v", lidx)
            k_len = int(self._lengths.get(k_key, 0))
            v_len = int(self._lengths.get(v_key, 0))
            if k_len <= 0 or v_len <= 0:
                kt, vt = dict.get(self.key_cache, lidx), dict.get(self.value_cache, lidx)
                if kt is None or vt is None:
                    layers_meta.append(None)
                    continue
                k_u8 = kt.detach().contiguous().view(torch.uint8).reshape(-1)
                v_u8 = vt.detach().contiguous().view(torch.uint8).reshape(-1)
                layers_meta.append({
                    "k_shape": list(kt.shape),
                    "v_shape": list(vt.shape),
                    "dtype": str(kt.dtype).removeprefix("torch."),
                })
                views.extend((k_u8, v_u8))
                total_bytes += int(k_u8.numel()) + int(v_u8.numel())
                continue

            k_shape = [k_len, *self._trailing_shapes[k_key]]
            v_shape = [v_len, *self._trailing_shapes[v_key]]
            dtype_str = str(self._dtypes[k_key]).removeprefix("torch.")
            pair_views: list[Any] = []
            for kind, key, store in (("k", k_key, self.key_cache), ("v", v_key, self.value_cache)):
                nb = int(self._valid_bytes.get(key, 0))
                rid = self._regions.get(key)
                hv = self.vmm.kv_region_host_swap_view(rid) if (self.vmm is not None and rid is not None) else None
                if hv is not None:
                    host_ptr, valid_b = hv
                    take = min(nb, valid_b)
                    u8 = torch.frombuffer((ctypes.c_uint8 * take).from_address(int(host_ptr)), dtype=torch.uint8)
                    pair_views.append(u8)
                else:
                    t = dict.get(store, lidx)
                    if t is None:
                        self.ensure_resident()
                        t = dict.get(store, lidx)
                    assert t is not None
                    pair_views.append(t.detach().contiguous().view(torch.uint8).reshape(-1))
            layers_meta.append({"k_shape": k_shape, "v_shape": v_shape, "dtype": dtype_str})
            views.extend(pair_views)
            total_bytes += sum(int(u.numel()) for u in pair_views)

        return layers_meta, views, int(total_bytes)

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        self._capacity_views.clear()
        dict.clear(self.key_cache)
        dict.clear(self.value_cache)
        if self.vmm is not None and not self.vmm._closed:
            if self._regions:
                self.vmm.kv_regions_free_batch(list(self._regions.values()))
            if self._session_id > 0:
                self.vmm.kv_session_destroy(self._session_id)
        self._regions.clear()
        self._region_caps.clear()
        self._mapped_bytes.clear()
        self._lengths.clear()
        self._valid_bytes.clear()

    def __del__(self) -> None:
        self.close()


# ==================== ExpertPager ====================


@dataclass(frozen=True)
class ParamSlice:
    name: str
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype_str: str
    param_ref: Any = field(default=None, repr=False)


@dataclass
class LayerPackPlan:
    layer_idx: int
    used_bytes: int
    params: list[ParamSlice] = field(default_factory=list)
    stride_bytes: int = 0


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def build_layer_pack_plans(
    layers_module: Any,
    *,
    param_filter: Callable[[str], bool] | None = None,
    super_handle_mib: int = 64,
) -> tuple[list[LayerPackPlan], int]:
    """Pack per-layer parameters into 512B-aligned contiguous slabs rounded up to `super_handle_mib`."""
    pred = param_filter or (lambda _name: True)
    plans: list[LayerPackPlan] = []
    max_used = 0
    for lidx, layer in enumerate(layers_module):
        offset = 0
        entries: list[ParamSlice] = []
        for pname, p in layer.named_parameters():
            if not pred(pname):
                continue
            nb = int(p.numel()) * int(p.element_size())
            entries.append(ParamSlice(pname, offset, nb, tuple(int(d) for d in p.shape), str(p.dtype), p))
            offset = align_up(offset + nb, ALIGN_BYTES)
        max_used = max(max_used, offset)
        plans.append(LayerPackPlan(lidx, offset, entries))
    super_b = int(super_handle_mib) * MIB
    return plans, max(super_b, int(math.ceil(max(1, max_used) / super_b)) * super_b)


@dataclass
class ExpertPartitionSpec:
    """Declarative expert weight partition driving `ExpertPager`."""

    name: str
    plans: list[LayerPackPlan]
    layer_stride_bytes: int
    hook_modules: list[Any] = field(default_factory=list)
    hook_layer_indices: list[int] = field(default_factory=list)
    install_module_hooks: bool = True

    @property
    def num_layers(self) -> int:
        return len(self.plans)

    @property
    def layer_strides_bytes(self) -> list[int]:
        return [int(p.stride_bytes) if p.stride_bytes > 0 else int(self.layer_stride_bytes) for p in self.plans]

    @property
    def layer_strides_mib(self) -> list[int]:
        return [max(1, sb // MIB) for sb in self.layer_strides_bytes]

    @property
    def total_mirror_bytes(self) -> int:
        return sum(self.layer_strides_bytes)


class ExpertPager:
    """Model-agnostic TriPool-VMM super-handle pager with parameter VA rebinding, async Step-1 H2D & NUMA mirror."""

    def __init__(self, spec: ExpertPartitionSpec, *, numa_node: int = 0) -> None:
        self.spec = spec
        self.numa_node = int(numa_node)
        self.num_layers = spec.num_layers
        self.total_mirror_bytes = spec.total_mirror_bytes
        self.vmm: TriPoolVmm | None = None
        self.mirror: NumaMirror | None = None
        self._mirror_offset: int = 0
        self._owns_mirror = False
        self._lazy_pinned_no_mirror = False
        self.expert_id = -1
        self._pacer: H2dLock | None = None
        self._wait_gate: Callable[[], bool] | None = None
        self._va_views: list[Any] = []
        self._hook_handles: list[Any] = []
        self._lock = threading.RLock()
        self._generation_active = False
        self._active_pacer_release_cb: Callable[[bool], None] | None = None
        self._active_pacer_thread: threading.Thread | None = None
        self.last_map_ms: float = 0.0
        self.last_missing_frac: float = 0.0

    def set_wait_gate(self, gate: Callable[[], bool] | None) -> None:
        """Install optional predicate gating module pre-hooks (e.g. skip waiting during AR preemption yields)."""
        self._wait_gate = gate

    def _flush_torch_cache(self) -> None:
        if self.vmm is not None and self.vmm._allocator_ctrl is not None:
            self.vmm._allocator_ctrl.release_torch_cache(allow_inside_pool=False)
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def bind(
        self,
        vmm: TriPoolVmm,
        *,
        mirror: NumaMirror | None = None,
        populate_mirror: bool = False,
        initial_alpha: float = 1.0,
        pacer: H2dLock | None = None,
        mirror_offset: int = 0,
    ) -> None:
        """Bind expert layers into `TriPoolVmm` Arena 3, rebinding CUDA/CPU `param.data` onto Arena-3 VAs."""
        if pacer is not None:
            self._pacer = pacer

        eff_off = max(0, int(mirror_offset))
        # Idempotent guard: never register duplicate expert_id or duplicate hooks.
        if self.expert_id >= 0:
            if mirror is not None and self.mirror is None:
                mirror.pin_cuda(simulated=vmm.is_simulated)
                if populate_mirror:
                    self._populate_mirror_from_params(mirror, populate=True, drop_gpu_weights=False, mirror_offset=eff_off)
                vmm.expert_set_host_mirror(self.expert_id, mirror.ptr + eff_off, self.total_mirror_bytes)
                self.mirror = mirror
                self._mirror_offset = eff_off
                self._owns_mirror = False
                self._lazy_pinned_no_mirror = False
                if not self._generation_active:
                    vmm.expert_set_pinned(self.expert_id, False)
            return

        self.vmm = vmm
        self._mirror_offset = eff_off
        if mirror is not None:
            self.mirror = mirror
            self._owns_mirror = False
            self.mirror.pin_cuda(simulated=vmm.is_simulated)
        elif populate_mirror and self.total_mirror_bytes > 0:
            self.mirror = NumaMirror.create(self.total_mirror_bytes, numa_node=self.numa_node, name=f"cf_{self.spec.name}")
            self._owns_mirror = True
            self.mirror.pin_cuda(simulated=vmm.is_simulated)

        lazy_d2d = self.mirror is None and (not vmm.is_simulated) and self.num_layers > 0
        if self.mirror is not None:
            # Populate mirror (leader) or drop original GPU/CPU parameter storage (leader + follower) BEFORE loading VMM.
            self._populate_mirror_from_params(
                self.mirror,
                populate=bool(populate_mirror),
                drop_gpu_weights=(not vmm.is_simulated),
                mirror_offset=eff_off,
            )

        host_ptr = (self.mirror.ptr + eff_off) if self.mirror is not None else 0
        host_bytes = self.total_mirror_bytes if self.mirror is not None else 0
        self.expert_id = vmm.expert_register(self.spec.layer_strides_mib, host_ptr=host_ptr, host_bytes=host_bytes)
        self._va_views.clear()

        if lazy_d2d:
            # Lazy 40 GB host-mirror fast path: migrate live CUDA/CPU weights layer-by-layer into Arena-3 VAs.
            import torch

            for idx, plan in enumerate(self.spec.plans):
                vmm.expert_set_layer_used_bytes(self.expert_id, plan.layer_idx, max(4096, plan.used_bytes))
                vmm.expert_load_sync(self.expert_id, plan.layer_idx, plan.layer_idx + 1)
                layer_u8 = vmm.expert_layer_uint8_view(self.expert_id, plan.layer_idx)
                self._va_views.append(layer_u8)
                commits: list[tuple[Any, Any]] = []
                for ps in plan.params:
                    p = ps.param_ref
                    if p is None or not hasattr(p, "data"):
                        continue
                    dst_u8 = layer_u8[ps.offset : ps.offset + ps.nbytes]
                    if ps.nbytes > 0 and int(p.numel()) > 0:
                        src_t = p.detach().contiguous()
                        if src_t.device != dst_u8.device:
                            src_t = src_t.to(dst_u8.device)
                        dst_u8.copy_(src_t.reshape(-1).view(torch.uint8))
                    commits.append((p, dst_u8.view(p.dtype).view(ps.shape)))
                for p, new_view in commits:
                    p.data = new_view
                del commits
                if (idx + 1) % 2 == 0 or (idx + 1) == len(self.spec.plans):
                    _sync_stream(vmm.device)
                    gc.collect()
                    self._flush_torch_cache()
            vmm.expert_set_pinned(self.expert_id, True)
            self._lazy_pinned_no_mirror = True
        else:
            for plan in self.spec.plans:
                vmm.expert_set_layer_used_bytes(self.expert_id, plan.layer_idx, max(4096, plan.used_bytes))
                layer_u8 = vmm.expert_layer_uint8_view(self.expert_id, plan.layer_idx)
                self._va_views.append(layer_u8)
                if not vmm.is_simulated:
                    for ps in plan.params:
                        p = ps.param_ref
                        if p is not None and hasattr(p, "data"):
                            p.data = layer_u8[ps.offset : ps.offset + ps.nbytes].view(p.dtype).view(ps.shape)
            init_n = max(0, min(self.num_layers, int(round(float(initial_alpha) * self.num_layers))))
            if init_n > 0:
                vmm.expert_load_sync(self.expert_id, 0, init_n)
            self._lazy_pinned_no_mirror = False

        if self.spec.install_module_hooks:
            self._install_pre_hooks()

    def materialize_host_mirror_from_vmm(self) -> NumaMirror:
        """Materialize a host `NumaMirror` from resident Arena-3 VAs before evicting lazy-bound layers."""
        if self.mirror is not None:
            return self.mirror
        if self.vmm is None or self.expert_id < 0:
            raise RuntimeError("cannot materialize host mirror before bind()")
        mirror = NumaMirror.create(max(4096, self.total_mirror_bytes), numa_node=self.numa_node, name=f"cf_lazy_{self.spec.name}")
        try:
            mirror.pin_cuda(simulated=self.vmm.is_simulated)
            if not self.vmm.is_simulated:
                _sync_stream(self.vmm.device)
                layer_off = 0
                for plan, stride_b in zip(self.spec.plans, self.spec.layer_strides_bytes):
                    copy_b = min(int(plan.used_bytes), int(stride_b))
                    src_va = self.vmm.expert_layer_va(self.expert_id, plan.layer_idx)
                    if copy_b > 0 and src_va != 0:
                        rc = int(
                            self.vmm._lib.cf_cuda_memcpy_dtoh(
                                int(self.vmm.device), ctypes.c_void_p(mirror.ptr + layer_off), src_va, copy_b
                            )
                        )
                        check_runtime_rc(rc, "cf_cuda_memcpy_dtoh", self.vmm._lib)
                    layer_off += int(stride_b)
            self.vmm.expert_set_host_mirror(self.expert_id, mirror.ptr, mirror.nbytes)
            self.mirror = mirror
            self._owns_mirror = True
            self._lazy_pinned_no_mirror = False
            if not self._generation_active:
                self.vmm.expert_set_pinned(self.expert_id, False)
            return mirror
        except BaseException:
            mirror.close()
            raise

    def _populate_mirror_from_params(
        self,
        mirror: NumaMirror,
        *,
        populate: bool = True,
        drop_gpu_weights: bool = False,
        mirror_offset: int = 0,
    ) -> None:
        import torch

        layer_off = max(0, int(mirror_offset))
        host_u8 = mirror.as_uint8_tensor() if populate else None
        dropped_any = False
        for plan, stride_b in zip(self.spec.plans, self.spec.layer_strides_bytes):
            for ps in plan.params:
                p = ps.param_ref
                if p is None or not hasattr(p, "detach"):
                    continue
                if populate and ps.nbytes > 0 and int(p.numel()) > 0:
                    assert host_u8 is not None
                    host_u8[layer_off + ps.offset : layer_off + ps.offset + ps.nbytes].copy_(
                        p.detach().contiguous().cpu().view(torch.uint8).reshape(-1)
                    )
                if drop_gpu_weights:
                    p.data = torch.empty(0, dtype=p.dtype, device=p.device)
                    dropped_any = True
            layer_off += int(stride_b)
        del host_u8
        if dropped_any:
            gc.collect()
            self._flush_torch_cache()

    def _install_pre_hooks(self) -> None:
        if self._hook_handles:
            return
        indices = self.spec.hook_layer_indices if len(self.spec.hook_layer_indices) == len(self.spec.hook_modules) else list(range(len(self.spec.hook_modules)))
        for mod, lidx in zip(self.spec.hook_modules, indices):
            if hasattr(mod, "register_forward_pre_hook"):
                h = mod.register_forward_pre_hook(lambda _m, _inp, li=int(lidx): self.wait_layer_if_needed(li))
                self._hook_handles.append(h)

    def resident_alpha(self) -> float:
        if self.vmm is None or self.expert_id < 0 or self.num_layers == 0:
            return 1.0
        return float(self.vmm.expert_resident_count(self.expert_id)) / float(self.num_layers)

    def wait_layer(self, layer_idx: int) -> None:
        if self.vmm is None or self.expert_id < 0 or not self._generation_active:
            return
        self.vmm.expert_wait_layer(self.expert_id, layer_idx, stream_ptr=_current_stream_ptr(self.vmm.device))

    def wait_layer_if_needed(self, layer_idx: int) -> None:
        if self._wait_gate is not None and not self._wait_gate():
            return
        self.wait_layer(layer_idx)

    def ensure_all_resident_sync(self) -> int:
        """Synchronously load all missing layers into Arena 3; returns number of layers loaded."""
        if self.vmm is None or self.expert_id < 0:
            return 0
        missing = [i for i in range(self.num_layers) if not self.vmm.expert_is_resident(self.expert_id, i)]
        if not missing:
            return 0
        self._ensure_missing_headroom(missing[0])
        self.vmm.expert_load_sync(self.expert_id, missing[0], self.num_layers)
        return len(missing)

    def _ensure_missing_headroom(self, missing_start: int) -> None:
        if self.vmm is None or self.expert_id < 0 or missing_start >= self.num_layers:
            return
        missing_bytes = sum(
            self.spec.layer_strides_bytes[i]
            for i in range(missing_start, self.num_layers)
            if not self.vmm.expert_is_resident(self.expert_id, i)
        )
        if missing_bytes > 0:
            self.vmm.ensure_expert_headroom(self.expert_id, missing_bytes)

    def suspend_generation_for_preemption(self, *, unpin_expert: bool = False) -> None:
        """Release any held H2D pacer cleanly before yielding to an AR preemption wave."""
        with self._lock:
            thr = self._active_pacer_thread
            self._active_pacer_thread = None
            cb = self._active_pacer_release_cb
        if thr is not None and thr is not threading.current_thread():
            thr.join(timeout=10.0)
        if callable(cb):
            cb(True)
        with self._lock:
            if self._active_pacer_release_cb is cb:
                self._active_pacer_release_cb = None
            self._generation_active = False
        if unpin_expert and self.vmm is not None and self.expert_id >= 0 and not self._lazy_pinned_no_mirror:
            self.vmm.expert_set_pinned(self.expert_id, False)

    @contextmanager
    def generation_mode(self, *, async_prefetch: bool = True) -> Iterator[float]:
        """Pin & stream missing expert layers asynchronously during Step 1, holding `H2dLock` until H2D completes."""
        self.last_map_ms = 0.0
        self.last_missing_frac = 0.0
        if self.vmm is None or self.expert_id < 0:
            yield 0.0
            return

        vmm = self.vmm
        t0 = time.perf_counter()
        map_ns_before = int(vmm.stats().expert_map_ns)
        missing_layers = max(0, self.num_layers - vmm.expert_resident_count(self.expert_id))
        missing_frac = float(missing_layers) / float(max(1, self.num_layers))
        missing_start = next(
            (i for i in range(self.num_layers) if not vmm.expert_is_resident(self.expert_id, i)),
            self.num_layers,
        )
        need_h2d = missing_start < self.num_layers
        pacer_cm = self._pacer.slot(vmm.device) if (need_h2d and self._pacer is not None) else None
        pacer_lock = threading.Lock() if pacer_cm is not None else None
        pacer_held = False
        h2d_thread: threading.Thread | None = None

        def _release_pacer_once(sync_stream: bool = False) -> None:
            nonlocal pacer_held
            if pacer_cm is None or pacer_lock is None:
                return
            with pacer_lock:
                if not pacer_held:
                    return
                if sync_stream and not vmm.is_simulated:
                    _sync_stream(vmm.device)
                pacer_held = False
                pacer_cm.__exit__(None, None, None)

        if pacer_cm is not None:
            pacer_cm.__enter__()
            pacer_held = True
            with self._lock:
                self._active_pacer_release_cb = _release_pacer_once

        pinned = False
        try:
            with self._lock:
                self._generation_active = True
                if need_h2d:
                    self._ensure_missing_headroom(missing_start)
                vmm.expert_set_pinned(self.expert_id, True)
                pinned = True
                if need_h2d:
                    if async_prefetch:
                        vmm.expert_prefetch_async(self.expert_id, missing_start, self.num_layers)
                        if pacer_cm is not None and not vmm.is_simulated:
                            eid = int(self.expert_id)

                            def _wait_and_release() -> None:
                                try:
                                    vmm.expert_sync_h2d(eid)
                                except Exception:
                                    pass
                                finally:
                                    _release_pacer_once(False)

                            h2d_thread = threading.Thread(target=_wait_and_release, name=f"cf-h2d-rel-{eid}", daemon=True)
                            self._active_pacer_thread = h2d_thread
                            h2d_thread.start()
                        elif pacer_cm is not None:
                            # Simulated VMM completes H2D on streamer thread; sync before releasing pacer.
                            vmm.expert_sync_h2d(self.expert_id)
                            _release_pacer_once(False)
                    else:
                        vmm.expert_load_sync(self.expert_id, missing_start, self.num_layers)
                        _release_pacer_once(False)
            stall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            yield stall_ms
        finally:
            if h2d_thread is not None:
                h2d_thread.join(timeout=10.0)
            with self._lock:
                if self._active_pacer_thread is h2d_thread:
                    self._active_pacer_thread = None
                if self._active_pacer_release_cb is _release_pacer_once:
                    self._active_pacer_release_cb = None
            _release_pacer_once(False)
            with self._lock:
                try:
                    vmm.expert_sync_h2d(self.expert_id)
                    if need_h2d:
                        map_ns_after = int(vmm.stats().expert_map_ns)
                        self.last_map_ms = round(max(0.0, float(map_ns_after - map_ns_before) / 1e6), 3)
                        self.last_missing_frac = round(missing_frac, 4)
                finally:
                    if pinned and not self._lazy_pinned_no_mirror:
                        vmm.expert_set_pinned(self.expert_id, False)
                    self._generation_active = False

    def evict_all(self) -> None:
        if self.vmm is None or self.expert_id < 0:
            return
        if self._lazy_pinned_no_mirror and self.mirror is None:
            self.materialize_host_mirror_from_vmm()
        _sync_stream(self.vmm.device)
        self.vmm.expert_evict_range(self.expert_id, 0, self.num_layers, stream_ptr=_current_stream_ptr(self.vmm.device))

    def close(self) -> None:
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()
        self._va_views.clear()
        if self._owns_mirror and self.mirror is not None:
            self.mirror.close()
            self.mirror = None
