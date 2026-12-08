"""Single authoritative `ctypes` binding layer to `libmorphserve_core.so` (`morphserve/c_api.h`)."""

from __future__ import annotations

from collections.abc import Mapping
import ctypes
import json
import os
from pathlib import Path
import subprocess
import threading
from typing import Any, NoReturn

MS_OK = 0
MS_ERR_RUNTIME = 1
MS_ERR_OOM = 2
MS_ERR_INVALID_ARG = 3


class VmmOutOfMemoryError(MemoryError):
    """Typed VMM physical pool exhaustion exception raised across the C ABI (`MS_ERR_OOM`)."""


class UnifiedVmmStatsC(ctypes.Structure):
    _fields_ = [
        ("min_granularity_bytes", ctypes.c_uint64),
        ("super_handle_bytes", ctypes.c_uint64),
        ("super_pool_total_handles", ctypes.c_uint64),
        ("super_pool_free_handles", ctypes.c_uint64),
        ("fine_pool_total_pages", ctypes.c_uint64),
        ("fine_pool_free_pages", ctypes.c_uint64),
        ("kv_mapped_pages_current", ctypes.c_uint64),
        ("kv_mapped_pages_peak", ctypes.c_uint64),
        ("super_to_fine_carves", ctypes.c_uint64),
        ("transient_mapped_handles_current", ctypes.c_uint64),
        ("transient_mapped_handles_peak", ctypes.c_uint64),
        ("transient_live_allocs", ctypes.c_uint64),
        ("transient_alloc_calls", ctypes.c_uint64),
        ("transient_free_calls", ctypes.c_uint64),
        ("transient_scope_flushes", ctypes.c_uint64),
        ("expert_mapped_handles_current", ctypes.c_uint64),
        ("expert_resident_layers_total", ctypes.c_uint64),
        ("expert_prefetch_layers_completed", ctypes.c_uint64),
        ("expert_wait_calls", ctypes.c_uint64),
        ("expert_wait_stalls", ctypes.c_uint64),
        ("expert_manual_evictions", ctypes.c_uint64),
        ("expert_auto_evictions_for_transient", ctypes.c_uint64),
        ("expert_auto_evictions_for_kv", ctypes.c_uint64),
        ("expert_h2d_bytes_total", ctypes.c_uint64),
        ("overflow_creates", ctypes.c_uint64),
        ("transient_map_us", ctypes.c_double),
        ("transient_unmap_us", ctypes.c_double),
        ("expert_map_us", ctypes.c_double),
        ("expert_unmap_us", ctypes.c_double),
        ("expert_h2d_submit_us", ctypes.c_double),
        ("fine_to_super_bundles", ctypes.c_uint64),
        ("transient_fine_bundles_current", ctypes.c_uint64),
        ("expert_fine_bundles_current", ctypes.c_uint64),
        ("pool_total_bytes", ctypes.c_uint64),
        ("pool_free_bytes", ctypes.c_uint64),
        ("expert_unpinned_bytes", ctypes.c_uint64),
        ("kv_free_bytes", ctypes.c_uint64),
        ("kv_dit_headroom_bytes", ctypes.c_uint64),
        ("kv_swapped_pages_current", ctypes.c_uint64),
        ("kv_swapped_bytes_current", ctypes.c_uint64),
        ("kv_swap_outs_total", ctypes.c_uint64),
        ("kv_swap_ins_total", ctypes.c_uint64),
        ("kv_swap_d2h_bytes_total", ctypes.c_uint64),
        ("kv_swap_h2d_bytes_total", ctypes.c_uint64),
        ("kv_host_pinned_pool_bytes", ctypes.c_uint64),
        ("kv_swap_in_sessions_total", ctypes.c_uint64),
        ("kv_swap_in_us_total", ctypes.c_double),
        ("kv_swap_in_p95_us", ctypes.c_double),
        ("expert_wait_us", ctypes.c_uint64),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name, _ in self._fields_}


class MsVmmConfigC(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int),
        ("super_pool_mib", ctypes.c_size_t),
        ("fine_kv_pool_mib", ctypes.c_size_t),
        ("super_handle_mib", ctypes.c_size_t),
        ("transient_va_gib", ctypes.c_size_t),
        ("kv_va_gib", ctypes.c_size_t),
        ("allow_overflow", ctypes.c_int),
        ("simulated", ctypes.c_int),
        ("materialize_sim_va", ctypes.c_int),
        ("kv_swap_high_watermark", ctypes.c_double),
        ("kv_swap_low_watermark", ctypes.c_double),
        ("kv_swap_min_idle_s", ctypes.c_double),
        ("max_pool_bytes", ctypes.c_uint64),
        ("prefer_kv_swap_over_expert_evict", ctypes.c_int),
        ("kv_vmm_only", ctypes.c_int),
    ]


class MsMirrorInfoC(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_uint64),
        ("nbytes", ctypes.c_size_t),
        ("fd", ctypes.c_int),
        ("numa_node", ctypes.c_int),
        ("inode", ctypes.c_uint64),
        ("numa_bound", ctypes.c_int),
        ("is_pinned", ctypes.c_int),
    ]


_P = ctypes.c_void_p
_C = ctypes.c_char_p
_I = ctypes.c_int
_I32 = ctypes.c_int32
_U64 = ctypes.c_uint64
_SZ = ctypes.c_size_t
_SSZ = ctypes.c_ssize_t
_D = ctypes.c_double
_PI = ctypes.POINTER(ctypes.c_int)
_PI32 = ctypes.POINTER(ctypes.c_int32)
_PU8 = ctypes.POINTER(ctypes.c_uint8)
_PU64 = ctypes.POINTER(ctypes.c_uint64)
_PSZ = ctypes.POINTER(ctypes.c_size_t)
_PD = ctypes.POINTER(ctypes.c_double)
_PP = ctypes.POINTER(ctypes.c_void_p)

_BINDINGS: dict[str, tuple[list[Any], Any]] = {
    # Error & heap buffer release
    "ms_last_error": ([], _C),
    "ms_last_error_code": ([], _I),
    "ms_free_cstr": ([_P], None),
    "ms_free_bytes": ([_P], None),
    # TriPoolVMM
    "ms_vmm_create": ([ctypes.POINTER(MsVmmConfigC)], _P),
    "ms_vmm_destroy": ([_P], None),
    "ms_vmm_shutdown": ([_P], _I),
    "ms_vmm_is_simulated": ([_P], _I),
    "ms_vmm_device": ([_P], _I),
    "ms_vmm_get_stats": ([_P, ctypes.POINTER(UnifiedVmmStatsC)], None),
    "ms_vmm_reset_suite_stats": ([_P], None),
    "ms_vmm_kv_free_bytes": ([_P, _I, _U64], _U64),
    "ms_vmm_sync_kv_free_bytes": ([_P, _I, _U64], _U64),
    "ms_vmm_scope_begin": ([_P], None),
    "ms_vmm_scope_end": ([_P, _P], _I),
    "ms_vmm_transient_alloc": ([_P, _SSZ, _P], _U64),
    "ms_vmm_transient_free": ([_P, _P, _SSZ, _P], None),
    "ms_vmm_kv_va_base": ([_P], _U64),
    "ms_vmm_kv_alloc_page": ([_P], _I32),
    "ms_vmm_kv_free_page": ([_P, _I32, _P], _I),
    "ms_vmm_kv_session_create": ([_P], _U64),
    "ms_vmm_kv_session_destroy": ([_P, _U64], None),
    "ms_vmm_kv_session_touch": ([_P, _U64], None),
    "ms_vmm_kv_session_set_pinned": ([_P, _U64, _I], None),
    "ms_vmm_kv_session_mark_active": ([_P, _U64, _P], _I),
    "ms_vmm_kv_session_mark_thinking": ([_P, _U64, _PI32, _PSZ, _SZ, _I, _P], _SZ),
    "ms_vmm_reclaim_thinking_kv_bytes_multi": ([_P, _SZ, _I, _PU64, _SZ, _P], _SZ),
    "ms_vmm_maybe_evict_watermark_multi": ([_P, _I, _PU64, _SZ, _SZ, _I, _P], _SZ),
    "ms_vmm_kv_region_alloc": ([_P, _SZ, _U64], _I32),
    "ms_vmm_kv_region_ensure": ([_P, _I32, _SZ, _P], _U64),
    "ms_vmm_kv_region_va": ([_P, _I32], _U64),
    "ms_vmm_kv_region_mapped_bytes": ([_P, _I32], _SZ),
    "ms_vmm_kv_region_free": ([_P, _I32, _P], _I),
    "ms_vmm_kv_regions_free_batch": ([_P, _PI32, _SZ, _P], _I),
    "ms_vmm_kv_region_set_evictable": ([_P, _I32, _I, _SZ, _P], _I),
    "ms_vmm_kv_region_swap_out_async": ([_P, _I32, _SZ, _P], _I),
    "ms_vmm_kv_region_swap_in_async": ([_P, _I32, _P], _I),
    "ms_vmm_kv_region_is_swapped": ([_P, _I32], _I),
    "ms_vmm_kv_region_swapped_bytes": ([_P, _I32], _SZ),
    "ms_vmm_kv_region_host_swap_view": ([_P, _I32, _PU64, _PSZ], _I),
    "ms_vmm_kv_flush_swaps": ([_P], _I),
    "ms_vmm_expert_register": ([_P, _I, _SZ, _P, _SZ], _I),
    "ms_vmm_expert_register_variable": ([_P, _I, _PSZ, _P, _SZ], _I),
    "ms_vmm_expert_layer_va": ([_P, _I, _I], _U64),
    "ms_vmm_expert_layer_stride_bytes": ([_P, _I], _SZ),
    "ms_vmm_expert_layer_stride_bytes_at": ([_P, _I, _I], _SZ),
    "ms_vmm_expert_set_pinned": ([_P, _I, _I], _I),
    "ms_vmm_expert_set_host_mirror": ([_P, _I, _P, _SZ], _I),
    "ms_vmm_expert_set_layer_used_bytes": ([_P, _I, _I, _SZ], _I),
    "ms_vmm_expert_load_layers_sync": ([_P, _I, _I, _I], _I),
    "ms_vmm_expert_prefetch_async": ([_P, _I, _I, _I], _I),
    "ms_vmm_expert_wait_layer": ([_P, _I, _I, _P], _I),
    "ms_vmm_expert_sync_h2d": ([_P, _I], _I),
    "ms_vmm_coalesce_fine_to_super": ([_P, _SZ], _SZ),
    "ms_vmm_fine_to_super_coalesces": ([_P], _U64),
    "ms_vmm_release_free_overflow": ([_P, _SZ], _SZ),
    "ms_vmm_expert_evict_range": ([_P, _I, _I, _I, _P], _I),
    "ms_vmm_expert_is_resident": ([_P, _I, _I], _I),
    "ms_vmm_expert_resident_count": ([_P, _I], _I),
    "ms_vmm_ensure_expert_headroom": ([_P, _I, _SZ, _PU64, _SZ, _P], _SZ),
    "ms_cuda_memcpy_htod": ([_I, _U64, _P, _SZ], _I),
    "ms_cuda_memcpy_dtoh": ([_I, _P, _U64, _SZ], _I),
    "tripool_alloc": ([_SSZ, _I, _P], _U64),
    "tripool_free": ([_P, _SSZ, _I, _P], None),
    # NumaMemfdMirror
    "ms_mirror_create": ([_SZ, _I, _C, _P, _SZ], _P),
    "ms_mirror_attach_proc_fd": ([_I, _I, _SZ, _I], _P),
    "ms_mirror_destroy": ([_P], None),
    "ms_mirror_close": ([_P], None),
    "ms_mirror_info": ([_P, ctypes.POINTER(MsMirrorInfoC)], _I),
    "ms_mirror_pin_cuda_ex": ([_P, _I], _I),
    "ms_mirror_unpin_cuda": ([_P], None),
    "ms_mirror_stream_h2d_gbps": ([_P, _U64, _SZ, _SZ, _P], _D),
    "ms_mirror_write": ([_P, _SZ, _P, _SZ], _I),
    "ms_mirror_read": ([_P, _SZ, _P, _SZ], _I),
    # HalfNodeH2DPacer
    "ms_pacer_create": ([_PI, _PI, _SZ, _I, _C], _P),
    "ms_pacer_destroy": ([_P], None),
    "ms_pacer_predicted_wait_ms": ([_P, _I, _D], _D),
    "ms_pacer_reserve_slot": ([_P, _I, _D, _D], _D),
    "ms_pacer_reset_slots": ([_P], None),
    "ms_pacer_acquire_thread": ([_P, _I], None),
    "ms_pacer_release_thread": ([_P, _I], None),
    "ms_pacer_acquire_process_flock": ([_P, _I, _PI], _I),
    "ms_pacer_release_process_flock": ([_I], None),
    # PeerByteTransport
    "ms_nccl_generate_uid": ([_C, _PU8], _I),
    "ms_nccl_create": ([_I, _I, _PU8, _I, _C], _P),
    "ms_tcp_create": ([_I, _I, _C], _P),
    "ms_tcp_bound_port": ([_P], _I),
    "ms_tcp_set_peer": ([_P, _I, _C, _I], _I),
    "ms_mem_bus_create": ([_I], _P),
    "ms_mem_bus_destroy": ([_P], None),
    "ms_mem_bus_endpoint": ([_P, _I], _P),
    "ms_mem_bus_put_shm": ([_P, _C, _P, _SZ], _I),
    "ms_mem_bus_pop_shm_size": ([_P, _C, _PP], _SZ),
    "ms_transport_send": ([_P, _P, _SZ, _I, _P, _I], _D),
    "ms_transport_recv": ([_P, _P, _SZ, _I, _P, _I, _PSZ, _PD], _I),
    "ms_transport_wait_event": ([_P, _P, _P], _I),
    "ms_transport_record_event": ([_P, _P, _P], _I),
    "ms_transport_sync_stream": ([_P, _P], _I),
    "ms_transport_close": ([_P], None),
    "ms_transport_destroy": ([_P], None),
    # PreemptEdfController
    "ms_edf_create": ([_I, _D, _D, _D, _D, _I], _P),
    "ms_edf_destroy": ([_P], None),
    "ms_edf_set_state": ([_P, _D, _D, _D, _D, _I], None),
    "ms_edf_get_emas": ([_P, _PD, _PD], None),
    "ms_edf_adaptive_chunk_layers": ([_P, _D], _I),
    "ms_edf_adaptive_chunk_layers_for_width": ([_P, _D, _I], _I),
    "ms_edf_record_layer": ([_P, _D], _D),
    "ms_edf_record_ar_batch": ([_P, _D], _D),
    "ms_edf_record_ar_batch_width": ([_P, _D, _I], _D),
    "ms_edf_predicted_ar_step_ms": ([_P, _I], _D),
    "ms_edf_should_yield": ([_P, _D, _D, _D], _I),
    "ms_edf_should_yield_for_width": ([_P, _D, _D, _D, _I], _I),
    "ms_edf_select_microbatch": ([_P, _D, _PD, _SZ, _I, _PSZ, _PSZ, _PSZ, _PSZ], _I),
    # Unified Deep JSON RPC Entrypoints
    "ms_control_rpc_json": ([_C, _C], _P),
    "ms_router_create": ([_C, _P, _C], _P),
    "ms_router_destroy": ([_P], None),
    "ms_router_op_json": ([_P, _C, _C], _P),
    "ms_ctrl_create": ([_C, _C, _P], _P),
    "ms_ctrl_destroy": ([_P], None),
    "ms_ctrl_op_json": ([_P, _C, _C], _P),
    "ms_gpu_queue_create": ([_C], _P),
    "ms_gpu_queue_destroy": ([_P], None),
    "ms_gpu_queue_op_json": ([_P, _C, _C], _P),
}

# Additive fast-path symbols bound opportunistically when exported by the loaded .so.
_OPTIONAL_BINDINGS: dict[str, tuple[list[Any], Any]] = {
    "ms_vmm_quick_pool_bytes": ([_P, _PU64, _PU64, _PU64], _I),
    "ms_vmm_kv_session_any_swapped": ([_P, _U64], _I),
}

_LOAD_LOCK = threading.RLock()
_LIB_CACHE: dict[tuple[int, int], tuple[ctypes.CDLL, Path]] = {}


def _pkg_parent_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_core_so(
    so_path: Path | str | None = None,
    *,
    lib_dir: Path | str | None = None,
    prefer_vmm_alias: bool = False,
    auto_build: bool = True,
) -> Path:
    """Resolve `libmorphserve_core.so` (or `libtripool_vmm.so`) without mutating read-only staged builds."""
    names = ("libtripool_vmm.so", "libmorphserve_core.so") if prefer_vmm_alias else ("libmorphserve_core.so", "libtripool_vmm.so")

    if so_path is not None:
        p = Path(so_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"shared library not found at {p}")

    if lib_dir is not None:
        base = Path(lib_dir)
        for nm in names:
            cand = base / nm
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"neither libmorphserve_core.so nor libtripool_vmm.so found in {base}")

    candidates: list[Path] = []
    env_dir = os.environ.get("MORPHSERVE_LIB_DIR", "").strip()
    if env_dir:
        eb = Path(env_dir)
        candidates.extend(eb / nm for nm in names)

    root = _pkg_parent_root()
    for sub in ("lib", "build/install/lib", "build/cmake"):
        candidates.extend(root / sub / nm for nm in names)

    local_tmp = os.environ.get("MORPHSERVE_LOCAL_TMP", "").strip()
    if local_tmp:
        candidates.extend(Path(local_tmp) / "native_install" / "lib" / nm for nm in names)

    for cand in candidates:
        if cand.is_file():
            return cand

    disable_auto = any(
        os.environ.get(var, "").strip().lower() in ("1", "true", "yes")
        for var in ("MORPHSERVE_NO_AUTO_BUILD", "MORPHSERVE_DISABLE_AUTO_BUILD")
    )
    if auto_build and not disable_auto:
        with _LOAD_LOCK:
            for cand in candidates:
                if cand.is_file():
                    return cand
            build_sh = root / "deploy" / "kairos" / "scripts" / "build_stage.sh"
            hdr = root / "include" / "morphserve" / "c_api.h"
            if build_sh.is_file() and hdr.is_file():
                if os.access(root, os.W_OK):
                    b_tmp, i_tmp = root / "build" / "stage_cmake", root / "build" / "install"
                else:
                    uid = getattr(os, "getuid", lambda: 0)()
                    scratch = Path(local_tmp) if local_tmp else Path(f"/tmp/morphserve_native_{uid}")
                    b_tmp, i_tmp = scratch / "native_cmake", scratch / "native_install"
                env = dict(os.environ, SRC_DIR=str(root), BUILD_TMP=str(b_tmp), INSTALL_TMP=str(i_tmp))
                proc = subprocess.run(["bash", str(build_sh)], env=env, capture_output=True, text=True, timeout=180)
                if proc.returncode != 0:
                    raise RuntimeError(f"auto-build of libmorphserve_core.so failed:\n{proc.stderr}")
                for nm in names:
                    built = i_tmp / "lib" / nm
                    if built.is_file():
                        return built

    raise FileNotFoundError(f"libmorphserve_core.so not found; checked {[str(c) for c in candidates]}")


def _bind_all_symbols(L: ctypes.CDLL) -> None:
    for sym, (argtypes, restype) in _BINDINGS.items():
        fn = getattr(L, sym)
        fn.argtypes = argtypes
        fn.restype = restype
    for sym, (argtypes, restype) in _OPTIONAL_BINDINGS.items():
        fn = getattr(L, sym, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype


def load_core_lib(
    so_path: Path | str | None = None,
    *,
    prefer_vmm_alias: bool = False,
) -> tuple[ctypes.CDLL, Path]:
    resolved = resolve_core_so(so_path, prefer_vmm_alias=prefer_vmm_alias, auto_build=(so_path is None))
    st = os.stat(resolved)
    key = (int(st.st_dev), int(st.st_ino))
    with _LOAD_LOCK:
        cached = _LIB_CACHE.get(key)
        if cached is not None:
            return cached[0], resolved
        lib = ctypes.CDLL(str(resolved))
        _bind_all_symbols(lib)
        _LIB_CACHE[key] = (lib, resolved)
        return lib, resolved


def get_core_lib() -> ctypes.CDLL:
    return load_core_lib()[0]


def last_error(lib: ctypes.CDLL | None = None) -> str:
    L = lib if lib is not None else get_core_lib()
    raw = L.ms_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown C++ error"


def last_error_code(lib: ctypes.CDLL | None = None) -> int:
    L = lib if lib is not None else get_core_lib()
    return int(L.ms_last_error_code())


def raise_last_error(lib: ctypes.CDLL | None = None, prefix: str = "") -> NoReturn:
    """Translate the thread-local C ABI `MsErrorCode` into the canonical Python exception type."""
    L = lib if lib is not None else get_core_lib()
    code = last_error_code(L)
    err = last_error(L)
    msg = f"{prefix}: {err}" if prefix else err
    if code == MS_ERR_OOM:
        raise VmmOutOfMemoryError(msg)
    if code == MS_ERR_INVALID_ARG:
        raise ValueError(msg)
    raise RuntimeError(msg)


def encode_json(obj: Any) -> bytes:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def call_json(lib: ctypes.CDLL, fn: Any, *args: Any) -> Any:
    ptr = fn(*args)
    if not ptr:
        raise_last_error(lib)
    try:
        raw_str = ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.ms_free_cstr(ctypes.c_void_p(ptr))
    return json.loads(raw_str)


def control_rpc(op: str, req: Mapping[str, Any] | None = None, *, lib: ctypes.CDLL | None = None) -> Any:
    L = lib if lib is not None else get_core_lib()
    return call_json(L, L.ms_control_rpc_json, op.encode("utf-8"), encode_json(req or {}))


def bagel_quota_cuda_reserve_mib(num_gpus: int, *, use_tripool_vmm: bool = False) -> float:
    """Empirically grounded non-PyTorch CUDA/cuBLAS/cuDNN/NCCL + pinned-DMA/VMM reserve for BAGEL quotas."""
    return float(
        control_rpc(
            "budget.bagel_cuda_reserve",
            {"num_gpus": int(num_gpus), "use_tripool_vmm": bool(use_tripool_vmm)},
        )["cuda_reserve_mib"]
    )


def internvlu_quota_cuda_reserve_mib(num_gpus: int, *, use_tripool_vmm: bool = False) -> float:
    """Empirically grounded non-PyTorch CUDA/cuBLAS/cuDNN/NCCL + pinned-DMA/VMM reserve for InternVL-U quotas."""
    return float(
        control_rpc(
            "budget.internvlu_cuda_reserve",
            {"num_gpus": int(num_gpus), "use_tripool_vmm": bool(use_tripool_vmm)},
        )["cuda_reserve_mib"]
    )


def router_op(handle: int, op: str, req: Mapping[str, Any] | None = None, *, lib: ctypes.CDLL | None = None) -> Any:
    L = lib if lib is not None else get_core_lib()
    return call_json(L, L.ms_router_op_json, ctypes.c_void_p(int(handle)), op.encode("utf-8"), encode_json(req or {}))


def ctrl_op(handle: int, op: str, req: Mapping[str, Any] | None = None, *, lib: ctypes.CDLL | None = None) -> Any:
    L = lib if lib is not None else get_core_lib()
    return call_json(L, L.ms_ctrl_op_json, ctypes.c_void_p(int(handle)), op.encode("utf-8"), encode_json(req or {}))


def gpu_queue_op(handle: int, op: str, req: Mapping[str, Any] | None = None, *, lib: ctypes.CDLL | None = None) -> Any:
    L = lib if lib is not None else get_core_lib()
    return call_json(L, L.ms_gpu_queue_op_json, ctypes.c_void_p(int(handle)), op.encode("utf-8"), encode_json(req or {}))


def cuda_memcpy_htod(device: int, dst_va: int, src_ptr: int, nbytes: int) -> None:
    if nbytes <= 0:
        return
    L = get_core_lib()
    rc = int(L.ms_cuda_memcpy_htod(int(device), ctypes.c_uint64(int(dst_va)), ctypes.c_void_p(int(src_ptr)), ctypes.c_size_t(int(nbytes))))
    if rc != 0:
        raise_last_error(L, "ms_cuda_memcpy_htod failed")


def cuda_memcpy_dtoh(device: int, dst_ptr: int, src_va: int, nbytes: int) -> None:
    if nbytes <= 0:
        return
    L = get_core_lib()
    rc = int(L.ms_cuda_memcpy_dtoh(int(device), ctypes.c_void_p(int(dst_ptr)), ctypes.c_uint64(int(src_va)), ctypes.c_size_t(int(nbytes))))
    if rc != 0:
        raise_last_error(L, "ms_cuda_memcpy_dtoh failed")
