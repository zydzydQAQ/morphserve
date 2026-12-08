"""Thin RAII wrappers over `libcrossfade_runtime.so` plus `VmmKvCache` and `ExpertPager`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Iterator

from .._ffi import (
    CF_OK,
    CfMirrorInfoC,
    CfVmmStatsC,
    VmmStats,
    check_runtime_rc,
    runtime_lib,
    runtime_lib_path,
)
from ..config import MIB, TopologySpec, VmmConfig

ALIGN_BYTES = 512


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
    """RAII wrapper around C++17 `TriPoolVMM` (`cf_vmm_*` in `libcrossfade_runtime.so`)."""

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
        c_cfg = config.to_c(device=self.device, simulated=self.is_simulated, max_pool_bytes=max_pool_bytes)
        handle = self._lib.cf_vmm_create(ctypes.byref(c_cfg))
        if not handle:
            check_runtime_rc(1, "cf_vmm_create", self._lib)
        self._handle = handle
        self._closed = False

    @property
    def lib_path(self) -> str:
        return str(runtime_lib_path())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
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
        self._lib.cf_vmm_get_stats(self._handle, ctypes.byref(st))
        return VmmStats.from_c(st)

    def reset_suite_stats(self) -> None:
        self._lib.cf_vmm_reset_suite_stats(self._handle)

    def kv_free_bytes(self, *, for_dit: bool = False, extra_driver_free_bytes: int = 0) -> int:
        return int(self._lib.cf_vmm_kv_free_bytes(self._handle, 1 if for_dit else 0, int(extra_driver_free_bytes)))

    def coalesce_fine_to_super(self, max_super: int = 1024) -> int:
        return int(self._lib.cf_vmm_coalesce_fine_to_super(self._handle, int(max_super)))

    def release_free_overflow(self, target_bytes: int) -> int:
        return int(self._lib.cf_vmm_release_free_overflow(self._handle, int(target_bytes)))

    @contextmanager
    def transient_scope(self, stream_ptr: int = 0) -> Iterator[None]:
        self._lib.cf_vmm_scope_begin(self._handle)
        try:
            yield
        finally:
            rc = int(self._lib.cf_vmm_scope_end(self._handle, ctypes.c_void_p(int(stream_ptr))))
            check_runtime_rc(rc, "cf_vmm_scope_end", self._lib)

    # --- Arena 1: KV sessions & regions ---
    def kv_session_create(self) -> int:
        return int(self._lib.cf_vmm_kv_session_create(self._handle))

    def kv_session_destroy(self, session_id: int) -> None:
        if not self._closed and session_id > 0:
            self._lib.cf_vmm_kv_session_destroy(self._handle, int(session_id))

    def kv_session_set_pinned(self, session_id: int, pinned: bool) -> None:
        if not self._closed and session_id > 0:
            self._lib.cf_vmm_kv_session_set_pinned(self._handle, int(session_id), 1 if pinned else 0)

    def kv_session_mark_active(self, session_id: int, stream_ptr: int = 0) -> None:
        rc = int(self._lib.cf_vmm_kv_session_mark_active(self._handle, int(session_id), ctypes.c_void_p(stream_ptr)))
        check_runtime_rc(rc, "cf_vmm_kv_session_mark_active", self._lib)

    def kv_session_mark_thinking(
        self, session_id: int, region_ids: Sequence[int], valid_bytes: Sequence[int], *, trigger_watermark: bool = True, stream_ptr: int = 0
    ) -> int:
        n = len(region_ids)
        c_rids = (ctypes.c_int32 * n)(*(int(x) for x in region_ids)) if n else None
        c_vb = (ctypes.c_size_t * n)(*(int(x) for x in valid_bytes)) if n else None
        return int(
            self._lib.cf_vmm_kv_session_mark_thinking(
                self._handle, int(session_id), c_rids, c_vb, n, 1 if trigger_watermark else 0, ctypes.c_void_p(stream_ptr)
            )
        )

    def reclaim_thinking_kv(
        self, target_bytes: int, *, sync: bool = True, exclude_sessions: Sequence[int] = (), stream_ptr: int = 0
    ) -> int:
        n = len(exclude_sessions)
        c_ex = (ctypes.c_uint64 * n)(*(int(x) for x in exclude_sessions)) if n else None
        return int(
            self._lib.cf_vmm_reclaim_thinking_kv(
                self._handle, int(target_bytes), 1 if sync else 0, c_ex, n, ctypes.c_void_p(stream_ptr)
            )
        )

    def kv_region_alloc(self, max_va_bytes: int, session_id: int = 0) -> int:
        rid = int(self._lib.cf_vmm_kv_region_alloc(self._handle, int(max_va_bytes), int(session_id)))
        if rid < 0:
            check_runtime_rc(1, "cf_vmm_kv_region_alloc", self._lib)
        return rid

    def kv_region_ensure(self, region_id: int, needed_bytes: int, stream_ptr: int = 0) -> int:
        va = int(self._lib.cf_vmm_kv_region_ensure(self._handle, int(region_id), int(needed_bytes), ctypes.c_void_p(stream_ptr)))
        if va == 0:
            check_runtime_rc(int(self._lib.cf_last_error_code()) or 1, "cf_vmm_kv_region_ensure", self._lib)
        return va

    def kv_region_va(self, region_id: int) -> int:
        return int(self._lib.cf_vmm_kv_region_va(self._handle, int(region_id)))

    def kv_region_mapped_bytes(self, region_id: int) -> int:
        return int(self._lib.cf_vmm_kv_region_mapped_bytes(self._handle, int(region_id)))

    def kv_regions_free_batch(self, region_ids: Sequence[int], stream_ptr: int = 0) -> None:
        if not region_ids or self._closed:
            return
        n = len(region_ids)
        arr = (ctypes.c_int32 * n)(*(int(x) for x in region_ids))
        rc = int(self._lib.cf_vmm_kv_regions_free_batch(self._handle, arr, n, ctypes.c_void_p(stream_ptr)))
        check_runtime_rc(rc, "cf_vmm_kv_regions_free_batch", self._lib)

    def kv_region_swap_out_async(self, region_id: int, valid_bytes: int, stream_ptr: int = 0) -> None:
        rc = int(self._lib.cf_vmm_kv_region_swap_out_async(self._handle, int(region_id), int(valid_bytes), ctypes.c_void_p(stream_ptr)))
        check_runtime_rc(rc, "cf_vmm_kv_region_swap_out_async", self._lib)

    def kv_region_swap_in_async(self, region_id: int, stream_ptr: int = 0) -> None:
        rc = int(self._lib.cf_vmm_kv_region_swap_in_async(self._handle, int(region_id), ctypes.c_void_p(stream_ptr)))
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
            check_runtime_rc(1, "cf_vmm_expert_register", self._lib)
        return eid

    def expert_layer_va(self, expert_id: int, layer_idx: int) -> int:
        return int(self._lib.cf_vmm_expert_layer_va(self._handle, int(expert_id), int(layer_idx)))

    def expert_set_pinned(self, expert_id: int, pinned: bool) -> None:
        check_runtime_rc(int(self._lib.cf_vmm_expert_set_pinned(self._handle, int(expert_id), 1 if pinned else 0)), "cf_vmm_expert_set_pinned", self._lib)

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
        check_runtime_rc(int(self._lib.cf_vmm_expert_load_sync(self._handle, int(expert_id), int(start_layer), int(end_layer))), "cf_vmm_expert_load_sync", self._lib)

    def expert_prefetch_async(self, expert_id: int, start_layer: int, end_layer: int) -> None:
        check_runtime_rc(int(self._lib.cf_vmm_expert_prefetch_async(self._handle, int(expert_id), int(start_layer), int(end_layer))), "cf_vmm_expert_prefetch_async", self._lib)

    def expert_wait_layer(self, expert_id: int, layer_idx: int, stream_ptr: int = 0) -> None:
        check_runtime_rc(int(self._lib.cf_vmm_expert_wait_layer(self._handle, int(expert_id), int(layer_idx), ctypes.c_void_p(stream_ptr))), "cf_vmm_expert_wait_layer", self._lib)

    def expert_sync_h2d(self, expert_id: int) -> None:
        check_runtime_rc(int(self._lib.cf_vmm_expert_sync_h2d(self._handle, int(expert_id))), "cf_vmm_expert_sync_h2d", self._lib)

    def expert_evict_range(self, expert_id: int, start_layer: int, end_layer: int, stream_ptr: int = 0) -> None:
        check_runtime_rc(
            int(self._lib.cf_vmm_expert_evict_range(self._handle, int(expert_id), int(start_layer), int(end_layer), ctypes.c_void_p(stream_ptr))),
            "cf_vmm_expert_evict_range",
            self._lib,
        )

    def expert_is_resident(self, expert_id: int, layer_idx: int) -> bool:
        return int(self._lib.cf_vmm_expert_is_resident(self._handle, int(expert_id), int(layer_idx))) != 0

    def expert_resident_count(self, expert_id: int) -> int:
        return int(self._lib.cf_vmm_expert_resident_count(self._handle, int(expert_id)))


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
        check_runtime_rc(int(self._lib.cf_mirror_pin_cuda(self._handle, 1 if simulated else 0)), "cf_mirror_pin_cuda", self._lib)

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
    """Per-PCIe-half-node concurrency limiter backed by C++17 `H2dLock`."""

    def __init__(self, topology: TopologySpec, *, max_concurrent_per_half: int = 1, lock_dir: str = "") -> None:
        self._lib = runtime_lib()
        n = int(topology.num_gpus)
        g_ids = (ctypes.c_int * n)(*range(n))
        grp_ids = (ctypes.c_int * n)(*(topology.half_group_id(g) for g in range(n)))
        self._handle = self._lib.cf_h2d_lock_create(
            g_ids, grp_ids, n, int(max_concurrent_per_half), lock_dir.encode("utf-8") if lock_dir else None
        )
        if not self._handle:
            check_runtime_rc(1, "cf_h2d_lock_create", self._lib)

    @contextmanager
    def slot(self, gpu_id: int) -> Iterator[None]:
        check_runtime_rc(int(self._lib.cf_h2d_lock_acquire_thread(self._handle, int(gpu_id))), "cf_h2d_lock_acquire_thread", self._lib)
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

    def __init__(self, handle: Any, *, rank: int, world_size: int, mem_bus_handle: Any = None) -> None:
        self._lib = runtime_lib()
        self._handle = handle
        self.rank = int(rank)
        self.world_size = int(world_size)
        self._mem_bus = mem_bus_handle

    @classmethod
    def create_nccl(cls, rank: int, world_size: int, uid_bytes: bytes, device_index: int) -> "PeerTransport":
        lib = runtime_lib()
        uid = (ctypes.c_uint8 * 128).from_buffer_copy(uid_bytes)
        h = lib.cf_nccl_create(int(rank), int(world_size), uid, int(device_index), None)
        if not h:
            check_runtime_rc(1, "cf_nccl_create", lib)
        return cls(h, rank=rank, world_size=world_size)

    @classmethod
    def create_tcp(cls, rank: int, world_size: int, bind_host: str = "127.0.0.1") -> "PeerTransport":
        lib = runtime_lib()
        h = lib.cf_tcp_create(int(rank), int(world_size), bind_host.encode("utf-8"))
        if not h:
            check_runtime_rc(1, "cf_tcp_create", lib)
        return cls(h, rank=rank, world_size=world_size)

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

    def send_tensor(self, tensor: Any, dst_rank: int, *, stream_ptr: int = 0) -> float:
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        ms = float(
            self._lib.cf_transport_send(
                self._handle, ctypes.c_void_p(int(tensor.data_ptr())), nbytes, int(dst_rank), ctypes.c_void_p(stream_ptr), 1
            )
        )
        if ms < 0.0:
            check_runtime_rc(1, "cf_transport_send", self._lib)
        return ms

    def recv_tensor(self, dst_tensor: Any, src_rank: int, *, stream_ptr: int = 0) -> float:
        nbytes = int(dst_tensor.numel()) * int(dst_tensor.element_size())
        actual = ctypes.c_size_t(0)
        elapsed = ctypes.c_double(0.0)
        rc = int(
            self._lib.cf_transport_recv(
                self._handle,
                ctypes.c_void_p(int(dst_tensor.data_ptr())),
                nbytes,
                int(src_rank),
                ctypes.c_void_p(stream_ptr),
                1,
                ctypes.byref(actual),
                ctypes.byref(elapsed),
            )
        )
        check_runtime_rc(rc, "cf_transport_recv", self._lib)
        return float(elapsed.value)

    def close(self) -> None:
        h, self._handle = self._handle, None
        if h:
            self._lib.cf_transport_close(h)
            self._lib.cf_transport_destroy(h)

    def __del__(self) -> None:
        self.close()


# ==================== VmmKvCache ====================


class VmmKvCache:
    """Contiguous-VA KV cache backed by `TriPoolVmm` Arena-1 2 MiB pages with demand grow & host swap."""

    def __init__(
        self,
        num_layers: int,
        vmm: TriPoolVmm | None = None,
        *,
        max_va_bytes_per_tensor: int = 32 * MIB,
    ) -> None:
        self.num_layers = int(num_layers)
        self.vmm = vmm
        self.max_va_bytes = max(2 * MIB, int(max_va_bytes_per_tensor))
        self.key_cache: dict[int, Any] = {l: None for l in range(self.num_layers)}
        self.value_cache: dict[int, Any] = {l: None for l in range(self.num_layers)}
        self.key_values_lens: list[int] | None = None
        self.cow_shared_prefix_len = 0
        self._session_id = vmm.kv_session_create() if vmm is not None else 0
        self._regions: dict[tuple[str, int], int] = {}
        self._valid_bytes: dict[tuple[str, int], int] = {}
        self._swapped = False
        self._closed = False

    @property
    def session_id(self) -> int:
        return self._session_id

    @property
    def is_swapped(self) -> bool:
        return self._swapped

    def logical_bytes(self) -> int:
        total = 0
        for l in range(self.num_layers):
            for t in (self.key_cache[l], self.value_cache[l]):
                if t is not None and hasattr(t, "numel"):
                    total += int(t.numel()) * int(t.element_size())
        return total

    def seq_len(self) -> int:
        k0 = self.key_cache.get(0)
        return int(k0.shape[0]) if k0 is not None else 0

    def append_layer(self, layer_idx: int, k_new: Any, v_new: Any) -> tuple[Any, Any]:
        """Append `[T_new, ...]` K/V tensors for `layer_idx`, backing mapped pages in `TriPoolVmm`."""
        import torch

        self.ensure_resident()
        for kind, store, tensor in (("k", self.key_cache, k_new), ("v", self.value_cache, v_new)):
            old = store[layer_idx]
            merged = tensor if old is None else torch.cat([old, tensor], dim=0)
            nbytes = int(merged.numel()) * int(merged.element_size())
            if self.vmm is not None:
                rid = self._regions.get((kind, layer_idx))
                if rid is None:
                    rid = self.vmm.kv_region_alloc(max(self.max_va_bytes, nbytes), self._session_id)
                    self._regions[(kind, layer_idx)] = rid
                va = self.vmm.kv_region_ensure(rid, nbytes)
                self._valid_bytes[(kind, layer_idx)] = nbytes
                if self.vmm.is_simulated and nbytes > 0:
                    raw = merged.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
                    ctypes.memmove(ctypes.c_void_p(va), raw, nbytes)
            store[layer_idx] = merged
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def truncate(self, target_seq_len: int) -> None:
        target = max(0, int(target_seq_len))
        for l in range(self.num_layers):
            for store in (self.key_cache, self.value_cache):
                cur = store[l]
                if cur is not None and int(cur.shape[0]) > target:
                    store[l] = None if target == 0 else cur[:target]

    def set_pinned(self, pinned: bool) -> None:
        if self.vmm is not None and self._session_id > 0:
            self.vmm.kv_session_set_pinned(self._session_id, pinned)

    def swap_out(self) -> int:
        """Async-swap all Arena-1 regions to host pinned memory, returning reclaimed bytes."""
        if self.vmm is None or self._swapped or not self._regions:
            return 0
        reclaimed = 0
        for key, rid in self._regions.items():
            vb = self._valid_bytes.get(key, 0)
            if vb > 0:
                self.vmm.kv_region_swap_out_async(rid, vb)
                reclaimed += vb
        self.vmm.kv_flush_swaps()
        self._swapped = True
        return reclaimed

    def ensure_resident(self) -> None:
        if not self._swapped or self.vmm is None:
            return
        for rid in self._regions.values():
            if self.vmm.kv_region_is_swapped(rid):
                self.vmm.kv_region_swap_in_async(rid)
        self.vmm.kv_flush_swaps()
        self._swapped = False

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

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.vmm is not None and not self.vmm._closed:
            if self._regions:
                self.vmm.kv_regions_free_batch(list(self._regions.values()))
            if self._session_id > 0:
                self.vmm.kv_session_destroy(self._session_id)
        self._regions.clear()
        self.key_cache.clear()
        self.value_cache.clear()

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
    """Model-agnostic TriPool-VMM super-handle pager with async Step-1 H2D prefetch & NUMA mirror."""

    def __init__(self, spec: ExpertPartitionSpec, *, numa_node: int = 0) -> None:
        self.spec = spec
        self.numa_node = int(numa_node)
        self.num_layers = spec.num_layers
        self.total_mirror_bytes = spec.total_mirror_bytes
        self.vmm: TriPoolVmm | None = None
        self.mirror: NumaMirror | None = None
        self._owns_mirror = False
        self.expert_id = -1
        self._pacer: H2dLock | None = None
        self._hook_handles: list[Any] = []
        self._lock = threading.RLock()
        self._generation_active = False

    def bind(
        self,
        vmm: TriPoolVmm,
        *,
        mirror: NumaMirror | None = None,
        populate_mirror: bool = False,
        initial_alpha: float = 1.0,
        pacer: H2dLock | None = None,
    ) -> None:
        """Bind expert layers into `TriPoolVmm` Arena 3 and load `initial_alpha` fraction."""
        self.vmm = vmm
        self._pacer = pacer
        if mirror is not None:
            self.mirror = mirror
            self._owns_mirror = False
        elif populate_mirror and self.total_mirror_bytes > 0:
            self.mirror = NumaMirror.create(self.total_mirror_bytes, numa_node=self.numa_node, name=f"cf_{self.spec.name}")
            self._owns_mirror = True
            self.mirror.pin_cuda(simulated=vmm.is_simulated)

        if populate_mirror and self.mirror is not None:
            self._populate_mirror_from_params()

        host_ptr = self.mirror.ptr if self.mirror is not None else 0
        host_bytes = self.mirror.nbytes if self.mirror is not None else 0
        self.expert_id = vmm.expert_register(self.spec.layer_strides_mib, host_ptr=host_ptr, host_bytes=host_bytes)
        for plan in self.spec.plans:
            vmm.expert_set_layer_used_bytes(self.expert_id, plan.layer_idx, max(4096, plan.used_bytes))

        init_n = max(0, min(self.num_layers, int(round(float(initial_alpha) * self.num_layers))))
        if init_n > 0:
            vmm.expert_load_sync(self.expert_id, 0, init_n)
        self._install_pre_hooks()

    def _populate_mirror_from_params(self) -> None:
        assert self.mirror is not None
        import torch

        layer_off = 0
        for plan, stride_b in zip(self.spec.plans, self.spec.layer_strides_bytes):
            for ps in plan.params:
                if ps.param_ref is not None and ps.nbytes > 0:
                    raw = ps.param_ref.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
                    self.mirror.write(layer_off + ps.offset, raw)
            layer_off += stride_b

    def _install_pre_hooks(self) -> None:
        for idx, mod in enumerate(self.spec.hook_modules):
            if hasattr(mod, "register_forward_pre_hook"):
                h = mod.register_forward_pre_hook(lambda _m, _inp, li=idx: self.wait_layer(li))
                self._hook_handles.append(h)

    def resident_alpha(self) -> float:
        if self.vmm is None or self.expert_id < 0 or self.num_layers == 0:
            return 1.0
        return float(self.vmm.expert_resident_count(self.expert_id)) / float(self.num_layers)

    def wait_layer(self, layer_idx: int) -> None:
        if self.vmm is None or self.expert_id < 0 or not self._generation_active:
            return
        self.vmm.expert_wait_layer(self.expert_id, layer_idx, stream_ptr=_current_stream_ptr(self.vmm.device))

    @contextmanager
    def generation_mode(self, *, async_prefetch: bool = True) -> Iterator[float]:
        """Pin & stream missing expert layers asynchronously during Step 1, yielding H2D stall time in ms."""
        if self.vmm is None or self.expert_id < 0:
            yield 0.0
            return
        t0 = time.perf_counter()
        with self._lock:
            self._generation_active = True
            self.vmm.expert_set_pinned(self.expert_id, True)
            missing_start = next(
                (i for i in range(self.num_layers) if not self.vmm.expert_is_resident(self.expert_id, i)),
                self.num_layers,
            )
            if missing_start < self.num_layers:
                if self._pacer is not None:
                    with self._pacer.slot(self.vmm.device):
                        if async_prefetch:
                            self.vmm.expert_prefetch_async(self.expert_id, missing_start, self.num_layers)
                        else:
                            self.vmm.expert_load_sync(self.expert_id, missing_start, self.num_layers)
                else:
                    if async_prefetch:
                        self.vmm.expert_prefetch_async(self.expert_id, missing_start, self.num_layers)
                    else:
                        self.vmm.expert_load_sync(self.expert_id, missing_start, self.num_layers)
        stall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        try:
            yield stall_ms
        finally:
            with self._lock:
                self.vmm.expert_sync_h2d(self.expert_id)
                self.vmm.expert_set_pinned(self.expert_id, False)
                self._generation_active = False

    def evict_all(self) -> None:
        if self.vmm is None or self.expert_id < 0:
            return
        _sync_stream(self.vmm.device)
        self.vmm.expert_evict_range(self.expert_id, 0, self.num_layers, stream_ptr=_current_stream_ptr(self.vmm.device))

    def close(self) -> None:
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()
        if self._owns_mirror and self.mirror is not None:
            self.mirror.close()
            self.mirror = None
