"""Pure ctypes binary FFI bindings for `libcrossfade_control.so` and `libcrossfade_runtime.so`.

Zero JSON-RPC, zero subprocess compilation. Both shared libraries are loaded
independently so control-plane tests never touch runtime/CUDA symbols and
runtime tests never pull in scheduling policy code.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import threading
from typing import Any

# Status codes matching `CfRuntimeStatus` / `CfControlStatus`.
CF_OK = 0
CF_ERR_RUNTIME = 1
CF_ERR_OOM = 2
CF_ERR_INVALID_ARG = 3


class CrossfadeError(RuntimeError):
    """Base error raised when a Crossfade C++ library call fails."""


class VmmOutOfMemoryError(CrossfadeError, MemoryError):
    """Typed OOM exception raised on `CF_ERR_OOM` from `libcrossfade_runtime.so`."""


# ==================== Plane 1: Control C ABI structs ====================


class CfTopologyC(ctypes.Structure):
    _fields_ = [
        ("num_gpus", ctypes.c_int),
        ("gpus_per_node", ctypes.c_int),
        ("intra_half_bw_gbps", ctypes.c_double),
        ("inter_socket_bw_gbps", ctypes.c_double),
        ("inter_node_bw_gbps", ctypes.c_double),
        ("solo_h2d_gbps", ctypes.c_double),
        ("agg_h2d_gbps", ctypes.c_double),
        ("intra_node_handoff_ms", ctypes.c_double),
        ("inter_node_handoff_ms", ctypes.c_double),
        ("intra_half_cap_gbps", ctypes.c_double),
        ("inter_socket_cap_gbps", ctypes.c_double),
        ("inter_node_cap_gbps", ctypes.c_double),
    ]


class CfRouterConfigC(ctypes.Structure):
    _fields_ = [
        ("routing_mode", ctypes.c_int),
        ("use_h2d_pacer", ctypes.c_int),
        ("max_concurrent_h2d_per_half", ctypes.c_int),
        ("allow_cross_half_ship", ctypes.c_int),
        ("allow_inter_node_ship", ctypes.c_int),
        ("state_handoff_ms_override", ctypes.c_double),
    ]


class CfWorkerStateC(ctypes.Structure):
    _fields_ = [
        ("gpu_id", ctypes.c_int),
        ("role", ctypes.c_int),
        ("expert_alpha", ctypes.c_double),
        ("queue_wait_ms", ctypes.c_double),
        ("kv_free_bytes", ctypes.c_int64),
        ("post_evict", ctypes.c_int),
        ("colocated_ar_b", ctypes.c_int),
    ]


class CfRouteRequestC(ctypes.Structure):
    _fields_ = [
        ("src_gpu", ctypes.c_int),
        ("arch", ctypes.c_int),
        ("model_family", ctypes.c_int),
        ("kv_bytes", ctypes.c_int64),
        ("bridge_bytes", ctypes.c_int64),
        ("gen_expert_bytes", ctypes.c_int64),
        ("dit_step1_ms", ctypes.c_double),
        ("dit_total_steps", ctypes.c_int),
        ("num_layers", ctypes.c_int),
        ("resolution", ctypes.c_int),
        ("est_dit_ms", ctypes.c_double),
        ("now_ms", ctypes.c_double),
        ("src_hold_credit_ms", ctypes.c_double),
        ("src_lock_held", ctypes.c_int),
    ]


class CfRouteDecisionC(ctypes.Structure):
    _fields_ = [
        ("path", ctypes.c_int),
        ("ship_mode", ctypes.c_int),
        ("src_gpu", ctypes.c_int),
        ("dst_gpu", ctypes.c_int),
        ("t_ship_ms", ctypes.c_double),
        ("t_morph_ms", ctypes.c_double),
        ("chosen_cost_ms", ctypes.c_double),
        ("selected_bw_gbps", ctypes.c_double),
        ("hop_tier", ctypes.c_int),
        ("reserved_kv_bytes", ctypes.c_int64),
    ]


class CfWorkStealCandC(ctypes.Structure):
    _fields_ = [
        ("waiter_id", ctypes.c_uint64),
        ("src_gpu", ctypes.c_int),
        ("origin_gpu", ctypes.c_int),
        ("wait_ahead_ms", ctypes.c_double),
        ("est_mem_bytes", ctypes.c_int64),
        ("state_bytes", ctypes.c_int64),
        ("gen_expert_bytes", ctypes.c_int64),
        ("dit_step1_ms", ctypes.c_double),
        ("num_layers", ctypes.c_int),
        ("resolution", ctypes.c_int),
        ("arch", ctypes.c_int),
        ("model_family", ctypes.c_int),
    ]


class CfQueueWaiterC(ctypes.Structure):
    _fields_ = [
        ("waiter_id", ctypes.c_uint64),
        ("enqueue_ms", ctypes.c_double),
        ("est_mem_bytes", ctypes.c_int64),
        ("est_exec_ms", ctypes.c_double),
        ("slo_deadline_ms", ctypes.c_double),
        ("op_priority", ctypes.c_int),
        ("session_slo_intact", ctypes.c_int),
        ("completed_turns", ctypes.c_int),
    ]


class CfQueueSelectionC(ctypes.Structure):
    _fields_ = [
        ("waiter_id", ctypes.c_uint64),
        ("chosen_index", ctypes.c_size_t),
        ("reordered", ctypes.c_int),
        ("memory_bypass", ctypes.c_int),
        ("starvation_promoted", ctypes.c_int),
    ]


class CfQueueStatsC(ctypes.Structure):
    _fields_ = [
        ("dispatches_total", ctypes.c_uint64),
        ("reorders_total", ctypes.c_uint64),
        ("memory_bypasses_total", ctypes.c_uint64),
        ("starvation_promotions_total", ctypes.c_uint64),
    ]


class CfEdfDiagnosticsC(ctypes.Structure):
    _fields_ = [
        ("seg_c_ms_per_tok", ctypes.c_double * 3),
        ("seg_sigma_ms", ctypes.c_double * 3),
        ("seg_init", ctypes.c_int * 3),
        ("ar_a_ms", ctypes.c_double),
        ("ar_b_ms", ctypes.c_double),
        ("ar_sigma_ms", ctypes.c_double),
        ("ar_a_init", ctypes.c_int),
        ("ar_b_init", ctypes.c_int),
        ("pre_c_ms_per_tok", ctypes.c_double),
        ("pre_sigma_ms", ctypes.c_double),
        ("pre_init", ctypes.c_int),
        ("guard_layer_ms", ctypes.c_double),
        ("guard_attn_ms", ctypes.c_double),
        ("guard_mlp_ms", ctypes.c_double),
        ("guard_prefill_ms", ctypes.c_double),
    ]


# ==================== Plane 2: Runtime C ABI structs ====================


class CfVmmStatsC(ctypes.Structure):
    _fields_ = [
        ("pool_total_bytes", ctypes.c_uint64),
        ("pool_free_bytes", ctypes.c_uint64),
        ("kv_free_bytes", ctypes.c_uint64),
        ("kv_mapped_pages", ctypes.c_uint64),
        ("kv_swapped_pages", ctypes.c_uint64),
        ("kv_swap_outs", ctypes.c_uint64),
        ("kv_swap_ins", ctypes.c_uint64),
        ("kv_swap_d2h_bytes", ctypes.c_uint64),
        ("kv_swap_h2d_bytes", ctypes.c_uint64),
        ("transient_live_allocs", ctypes.c_uint64),
        ("transient_peak_handles", ctypes.c_uint64),
        ("expert_resident_layers", ctypes.c_uint64),
        ("expert_evictions_kv", ctypes.c_uint64),
        ("expert_evictions_transient", ctypes.c_uint64),
        ("expert_wait_stalls", ctypes.c_uint64),
        ("expert_h2d_bytes", ctypes.c_uint64),
        ("super_to_fine_carves", ctypes.c_uint64),
        ("fine_to_super_coalesces", ctypes.c_uint64),
        ("expert_map_ns", ctypes.c_uint64),
    ]


class CfVmmConfigC(ctypes.Structure):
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
    ]


class CfMirrorInfoC(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_uint64),
        ("nbytes", ctypes.c_size_t),
        ("fd", ctypes.c_int),
        ("numa_node", ctypes.c_int),
        ("inode", ctypes.c_uint64),
        ("numa_bound", ctypes.c_int),
        ("is_pinned", ctypes.c_int),
    ]


@dataclass(frozen=True)
class VmmStats:
    """Immutable Python snapshot of `CfVmmStatsC`."""

    pool_total_bytes: int = 0
    pool_free_bytes: int = 0
    kv_free_bytes: int = 0
    kv_mapped_pages: int = 0
    kv_swapped_pages: int = 0
    kv_swap_outs: int = 0
    kv_swap_ins: int = 0
    kv_swap_d2h_bytes: int = 0
    kv_swap_h2d_bytes: int = 0
    transient_live_allocs: int = 0
    transient_peak_handles: int = 0
    expert_resident_layers: int = 0
    expert_evictions_kv: int = 0
    expert_evictions_transient: int = 0
    expert_wait_stalls: int = 0
    expert_h2d_bytes: int = 0
    super_to_fine_carves: int = 0
    fine_to_super_coalesces: int = 0
    expert_map_ns: int = 0

    @classmethod
    def from_c(cls, raw: CfVmmStatsC) -> "VmmStats":
        return cls(**{name: int(getattr(raw, name)) for name, _ in CfVmmStatsC._fields_})


# ==================== Library discovery & loading ====================

_LIB_LOCK = threading.Lock()
_CONTROL_LIB: ctypes.CDLL | None = None
_RUNTIME_LIB: ctypes.CDLL | None = None
_RUNTIME_PATH: Path | None = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_library(stem: str) -> Path:
    """Locate `lib{stem}.so` from env override or standard build paths."""
    env_override = os.environ.get(f"CROSSFADE_{stem.upper()}_LIB", "").strip()
    if env_override:
        p = Path(env_override)
        if p.is_file():
            return p
        raise FileNotFoundError(f"CROSSFADE_{stem.upper()}_LIB points to missing file: {p}")

    lib_name = f"libcrossfade_{stem}.so"
    candidates: list[Path] = []
    if build_dir := os.environ.get("CROSSFADE_BUILD_DIR", "").strip():
        bd = Path(build_dir)
        candidates.extend([bd / "lib" / lib_name, bd / lib_name])
    root = _repo_root()
    candidates.extend([
        root / "build" / "lib" / lib_name,
        root / "build" / lib_name,
        Path("/usr/local/lib") / lib_name,
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Cannot find {lib_name} in {[str(c) for c in candidates]}. "
        "Build C++ libraries first with `bash deploy/build.sh` or set CROSSFADE_BUILD_DIR."
    )


def _bind_control_signatures(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    i32, i64, sz, f64 = ctypes.c_int, ctypes.c_int64, ctypes.c_size_t, ctypes.c_double
    p_i32, p_i64, p_f64, p_sz = ctypes.POINTER(i32), ctypes.POINTER(i64), ctypes.POINTER(f64), ctypes.POINTER(sz)

    sigs: dict[str, tuple[list[Any], Any]] = {
        "cf_router_create": (
            [ctypes.POINTER(CfTopologyC), ctypes.POINTER(CfRouterConfigC)],
            vp,
        ),
        "cf_router_destroy": ([vp], None),
        "cf_router_init_workers": ([vp, sz, p_i32, p_f64, p_i64], i32),
        "cf_router_get_worker": ([vp, i32, ctypes.POINTER(CfWorkerStateC)], i32),
        "cf_router_update_worker": ([vp, i32, i32, f64, i32, i64, i32, i64], i32),
        "cf_router_set_colocated_ar": ([vp, i32, i32], None),
        "cf_router_set_active_dit": ([vp, i32, i32, f64], None),
        "cf_router_begin_p2p": ([vp, i32, i32], None),
        "cf_router_end_p2p": ([vp, i32, i32], None),
        "cf_router_begin_h2d": ([vp, i32], None),
        "cf_router_end_h2d": ([vp, i32], None),
        "cf_router_record_map": ([vp, f64, f64], None),
        "cf_router_estimated_full_map_ms": ([vp], f64),
        "cf_router_set_ar_tdm": ([vp, f64, f64, f64], None),
        "cf_router_select_initial_gpu": ([vp, i32, i32, i32, i32, i64, sz, p_i32, p_i32, p_i32, p_i32, p_f64], i32),
        "cf_router_select_oom_retry": ([vp, i32, i64, sz, p_i32], i32),
        "cf_router_plan_transition": (
            [vp, ctypes.POINTER(CfRouteRequestC), sz, p_i32, p_f64, ctypes.POINTER(CfRouteDecisionC)],
            i32,
        ),
        "cf_router_select_work_steal": ([vp, i32, f64, ctypes.POINTER(CfWorkStealCandC), sz], i32),
        "cf_router_reserve_queue": ([vp, i32, f64], None),
        "cf_router_release_queue": ([vp, i32, f64], None),
        "cf_router_reserve_kv": ([vp, i32, i64], None),
        "cf_router_release_kv": ([vp, i32, i64, i32, i64, i32, i64], None),
        "cf_router_reassign_dit": ([vp, i32, i32, f64, i64, i32], None),
        "cf_queue_create": ([i32], vp),
        "cf_queue_destroy": ([vp], None),
        "cf_queue_select_and_pop": (
            [vp, ctypes.POINTER(CfQueueWaiterC), sz, f64, i64, ctypes.POINTER(CfQueueSelectionC)],
            i32,
        ),
        "cf_queue_get_stats": ([vp, ctypes.POINTER(CfQueueStatsC)], None),
        "cf_queue_reset_stats": ([vp], None),
        "cf_edf_create": ([i32, f64, i32], vp),
        "cf_edf_destroy": ([vp], None),
        "cf_edf_record_segment": ([vp, i32, f64, i32], f64),
        "cf_edf_predicted_segment_ms": ([vp, i32, i32], f64),
        "cf_edf_record_ar_batch": ([vp, f64, i32], f64),
        "cf_edf_predicted_ar_step_ms": ([vp, i32], f64),
        "cf_edf_record_prefill": ([vp, f64, i32], f64),
        "cf_edf_predicted_prefill_ms": ([vp, i32], f64),
        "cf_edf_guard_ms": ([vp, i32], f64),
        "cf_edf_prefill_guard_ms": ([vp], f64),
        "cf_edf_analytical_max_batch": ([vp, f64, i32], i32),
        "cf_edf_should_yield": ([vp, f64, f64, i32, i32, i32], i32),
        "cf_edf_should_yield_prefill": ([vp, f64, f64, i32, i32, i32], i32),
        "cf_edf_select_microbatch": ([vp, f64, p_f64, p_f64, sz, i32, p_sz, p_sz, p_sz, p_sz], i32),
        "cf_edf_should_admit_prefill": ([vp, f64, f64, i32, f64, i32], i32),
        "cf_edf_get_diagnostics": ([vp, ctypes.POINTER(CfEdfDiagnosticsC)], None),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype


def _bind_runtime_signatures(lib: ctypes.CDLL) -> None:
    vp, cp = ctypes.c_void_p, ctypes.c_char_p
    i32, u64, sz, ssz, f64 = ctypes.c_int, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_ssize_t, ctypes.c_double
    p_i32, p_u64, p_sz, p_f64 = ctypes.POINTER(i32), ctypes.POINTER(u64), ctypes.POINTER(sz), ctypes.POINTER(f64)
    p_u8 = ctypes.POINTER(ctypes.c_uint8)

    sigs: dict[str, tuple[list[Any], Any]] = {
        "cf_last_error": ([], cp),
        "cf_last_error_code": ([], i32),
        "cf_free_bytes": ([p_u8], None),
        "cf_vmm_create": ([ctypes.POINTER(CfVmmConfigC)], vp),
        "cf_vmm_destroy": ([vp], None),
        "cf_vmm_shutdown": ([vp], i32),
        "cf_vmm_get_stats": ([vp, ctypes.POINTER(CfVmmStatsC)], None),
        "cf_vmm_reset_suite_stats": ([vp], None),
        "cf_vmm_quick_pool_bytes": ([vp, p_u64, p_u64, p_u64], i32),
        "cf_vmm_kv_free_bytes": ([vp, i32, u64], u64),
        "cf_vmm_coalesce_fine_to_super": ([vp, sz], sz),
        "cf_vmm_release_free_overflow": ([vp, sz], sz),
        "cf_vmm_scope_begin": ([vp], None),
        "cf_vmm_scope_end": ([vp, vp], i32),
        "cf_vmm_transient_alloc": ([vp, ssz, vp], vp),
        "cf_vmm_transient_free": ([vp, vp, ssz, vp], None),
        "cf_vmm_kv_session_create": ([vp], u64),
        "cf_vmm_kv_session_destroy": ([vp, u64], None),
        "cf_vmm_kv_session_set_pinned": ([vp, u64, i32], None),
        "cf_vmm_kv_session_mark_active": ([vp, u64, vp], i32),
        "cf_vmm_kv_session_mark_thinking": ([vp, u64, p_i32, p_sz, sz, i32, vp], sz),
        "cf_vmm_kv_session_any_swapped": ([vp, u64], i32),
        "cf_vmm_reclaim_thinking_kv": ([vp, sz, i32, p_u64, sz, vp], sz),
        "cf_vmm_maybe_evict_watermark": ([vp, i32, p_u64, sz, sz, i32, vp], sz),
        "cf_vmm_kv_region_alloc": ([vp, sz, u64], ctypes.c_int32),
        "cf_vmm_kv_region_ensure": ([vp, ctypes.c_int32, sz, vp], u64),
        "cf_vmm_kv_region_va": ([vp, ctypes.c_int32], u64),
        "cf_vmm_kv_region_mapped_bytes": ([vp, ctypes.c_int32], sz),
        "cf_vmm_kv_regions_free_batch": ([vp, p_i32, sz, vp], i32),
        "cf_vmm_kv_region_swap_out_async": ([vp, ctypes.c_int32, sz, vp], i32),
        "cf_vmm_kv_region_swap_in_async": ([vp, ctypes.c_int32, vp], i32),
        "cf_vmm_kv_region_is_swapped": ([vp, ctypes.c_int32], i32),
        "cf_vmm_kv_region_host_swap_view": ([vp, ctypes.c_int32, p_u64, p_sz], i32),
        "cf_vmm_kv_flush_swaps": ([vp], i32),
        "cf_vmm_expert_register": ([vp, i32, p_sz, vp, sz], i32),
        "cf_vmm_expert_layer_va": ([vp, i32, i32], u64),
        "cf_vmm_expert_layer_stride_bytes": ([vp, i32, i32], sz),
        "cf_vmm_expert_set_pinned": ([vp, i32, i32], i32),
        "cf_vmm_expert_set_host_mirror": ([vp, i32, vp, sz], i32),
        "cf_vmm_expert_set_layer_used_bytes": ([vp, i32, i32, sz], i32),
        "cf_vmm_expert_load_sync": ([vp, i32, i32, i32], i32),
        "cf_vmm_expert_prefetch_async": ([vp, i32, i32, i32], i32),
        "cf_vmm_expert_wait_layer": ([vp, i32, i32, vp], i32),
        "cf_vmm_expert_sync_h2d": ([vp, i32], i32),
        "cf_vmm_expert_evict_range": ([vp, i32, i32, i32, vp], i32),
        "cf_vmm_expert_is_resident": ([vp, i32, i32], i32),
        "cf_vmm_expert_resident_count": ([vp, i32], i32),
        "cf_vmm_ensure_expert_headroom": ([vp, i32, sz, p_u64, sz, vp], sz),
        "cf_cuda_memcpy_htod": ([i32, u64, vp, sz], i32),
        "cf_cuda_memcpy_dtoh": ([i32, vp, u64, sz], i32),
        "cf_mirror_create": ([sz, i32, cp, vp, sz], vp),
        "cf_mirror_attach_proc_fd": ([i32, i32, sz, i32], vp),
        "cf_mirror_destroy": ([vp], None),
        "cf_mirror_info": ([vp, ctypes.POINTER(CfMirrorInfoC)], i32),
        "cf_mirror_pin_cuda": ([vp, i32], i32),
        "cf_mirror_unpin_cuda": ([vp], None),
        "cf_mirror_write": ([vp, sz, vp, sz], i32),
        "cf_mirror_read": ([vp, sz, vp, sz], i32),
        "cf_mirror_stream_h2d_gbps": ([vp, u64, sz, sz, vp], f64),
        "cf_h2d_lock_create": ([p_i32, p_i32, sz, i32, cp], vp),
        "cf_h2d_lock_destroy": ([vp], None),
        "cf_h2d_lock_acquire_thread": ([vp, i32], i32),
        "cf_h2d_lock_release_thread": ([vp, i32], None),
        "cf_h2d_lock_acquire_flock": ([vp, i32, p_i32], i32),
        "cf_h2d_lock_release_flock": ([i32], None),
        "cf_nccl_generate_uid": ([cp, ctypes.c_uint8 * 128], i32),
        "cf_nccl_create": ([i32, i32, ctypes.c_uint8 * 128, i32, cp], vp),
        "cf_tcp_create": ([i32, i32, cp], vp),
        "cf_tcp_bound_port": ([vp], i32),
        "cf_tcp_set_peer": ([vp, i32, cp, i32], i32),
        "cf_mem_bus_create": ([i32], vp),
        "cf_mem_bus_destroy": ([vp], None),
        "cf_mem_bus_endpoint": ([vp, i32], vp),
        "cf_mem_bus_put_shm": ([vp, cp, vp, sz], i32),
        "cf_mem_bus_pop_shm": ([vp, cp, ctypes.POINTER(p_u8)], sz),
        "cf_transport_send": ([vp, vp, sz, i32, vp, i32], f64),
        "cf_transport_recv": ([vp, vp, sz, i32, vp, i32, p_sz, p_f64], i32),
        "cf_transport_wait_event": ([vp, vp, vp], i32),
        "cf_transport_record_event": ([vp, vp, vp], i32),
        "cf_transport_sync_stream": ([vp, vp], i32),
        "cf_transport_close": ([vp], None),
        "cf_transport_destroy": ([vp], None),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype


def control_lib() -> ctypes.CDLL:
    """Return cached handle to `libcrossfade_control.so`."""
    global _CONTROL_LIB
    if _CONTROL_LIB is not None:
        return _CONTROL_LIB
    with _LIB_LOCK:
        if _CONTROL_LIB is None:
            lib = ctypes.CDLL(str(find_library("control")))
            _bind_control_signatures(lib)
            _CONTROL_LIB = lib
    return _CONTROL_LIB


def _preload_pip_nccl() -> None:
    """Preload pip-packaged `nvidia/nccl/lib/libnccl.so.2` with RTLD_GLOBAL so C++ dlopen finds it."""
    import importlib.util

    cands: list[Path] = []
    try:
        spec = importlib.util.find_spec("nvidia.nccl")
        if spec is not None and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                cands.append(Path(loc) / "lib" / "libnccl.so.2")
    except Exception:
        pass
    for base in (
        Path("/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"),
        Path("/usr/lib/x86_64-linux-gnu/libnccl.so.2"),
    ):
        cands.append(base)
    for cand in cands:
        if cand.is_file():
            try:
                ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                os.environ.setdefault("CROSSFADE_NCCL_LIB", str(cand))
                return
            except OSError:
                continue


def runtime_lib() -> ctypes.CDLL:
    """Return cached handle to `libcrossfade_runtime.so`."""
    global _RUNTIME_LIB, _RUNTIME_PATH
    if _RUNTIME_LIB is not None:
        return _RUNTIME_LIB
    with _LIB_LOCK:
        if _RUNTIME_LIB is None:
            _preload_pip_nccl()
            path = find_library("runtime")
            lib = ctypes.CDLL(str(path))
            _bind_runtime_signatures(lib)
            _RUNTIME_LIB = lib
            _RUNTIME_PATH = path
    return _RUNTIME_LIB


def runtime_lib_path() -> Path:
    """Return resolved filesystem path of `libcrossfade_runtime.so` (for PyTorch CUDAPluggableAllocator)."""
    runtime_lib()
    assert _RUNTIME_PATH is not None
    return _RUNTIME_PATH


def check_runtime_rc(rc: int, what: str, lib: ctypes.CDLL | None = None) -> None:
    """Raise `VmmOutOfMemoryError` or `CrossfadeError` when a runtime C call returns non-zero."""
    if rc == CF_OK:
        return
    rlib = lib or runtime_lib()
    code = int(rlib.cf_last_error_code())
    raw = rlib.cf_last_error()
    msg = raw.decode("utf-8", errors="replace") if raw else f"rc={rc}"
    if rc == CF_ERR_OOM or code == CF_ERR_OOM:
        raise VmmOutOfMemoryError(f"{what}: {msg}")
    raise CrossfadeError(f"{what}: {msg}")
