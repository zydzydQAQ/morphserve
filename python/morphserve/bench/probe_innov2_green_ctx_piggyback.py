"""Branch 2: CUDA Green Contexts SM-Pareto Sweep & Additive Physics Extrapolation Probe.

Measures complementary DiT + AR Green Context spatial partitioning across a full SM Pareto
frontier (default on 108-SM A100: `92:16, 88:20, 76:32, 64:44, 54:54`) and corrects the
extrapolation physics model so CPU Python dispatch overhead is NEVER multiplied by GPU SM
slowdown ratios:

  - Pure GPU kernel metrics:
      `gpu_kernel_ar_solo_ms`, `gpu_kernel_ar_iso_green_ms`, `gpu_kernel_ar_concurrent_ms`,
      `gpu_kernel_ar_delta_ms = concurrent - solo`,
      `gpu_kernel_ar_slowdown_x = concurrent / solo`,
      `gpu_kernel_exceeds_2x_slo = (concurrent > 2.0 * solo)`.
  - Physically valid additive Eager projection:
      `additive_eager_tpot_ms = baseline_eager_tpot_ms + gpu_kernel_ar_delta_ms`
      (adds pure GPU kernel delta to the measured eager baseline without scaling ~40 ms of
      host Python dispatch overhead by the GPU SM slowdown ratio).
  - DiT impact & combined normalized throughput vs 108-SM temporal M4 time-sharing:
      `dit_solo_ms_per_layer`, `dit_concurrent_ms_per_layer`, `dit_concurrent_slowdown_x`,
      `combined_normalized_throughput = (1.0 / ar_slowdown) + (1.0 / dit_slowdown)`
      (compared against the temporal M4 time-sharing sum of `1.0`).

Runtime Green Context backend discovery (zero C++ repo edits required):
  1. `morphserve._core` (`green_ctx_probe` / `green_ctx_create` if compiled in),
  2. Container-local JIT C helper compiled into `$MORPHSERVE_LOCAL_TMP` / `/tmp` against the
     installed CUDA >= 12.4 `<cuda.h>` (exact driver ABI, zero struct-layout guesswork),
  3. `--synthetic` pure-Python analytical mode for offline / CI verification without CUDA.

Usage (inside Kairos 1x1 A100 container, < 2 minutes):
  PYTHONPATH=python python3 -m morphserve.bench.probe_innov2_green_ctx_piggyback \
    --sm-splits "92:16,88:20,76:32,64:44,54:54" \
    --batch-sizes "1,2,4" \
    --output-json /shared/output/morphserve/branch2_green_ctx_pareto.json
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Sequence

DEFAULT_SM_SPLITS = "92:16,88:20,76:32,64:44,54:54"
DEFAULT_BATCH_SIZES = "1,2,4"
DEFAULT_BASELINE_EAGER_TPOT_MS = 51.2
DEFAULT_SLO_K15_MS = 76.0
DEFAULT_SLO_K20_MS = 101.4
DEFAULT_INTERACTIVE_SLA_MS = 50.0


# ==================== Pure-Python Physics Model & SM-Split Parsing ====================


def _align_sm_count(value: int, alignment: int, min_sm: int, max_sm: int) -> int:
    align = max(1, int(alignment))
    lo = int(math.ceil(max(1, int(min_sm)) / float(align)) * align)
    hi = int(math.floor(max(lo, int(max_sm)) / float(align)) * align)
    if hi < lo:
        return max(1, min(int(max_sm), int(min_sm)))
    rounded = int(round(float(value) / float(align)) * align)
    return max(lo, min(hi, rounded))


def parse_sm_splits(
    raw: str,
    *,
    total_sm_count: int = 108,
    min_partition_sm: int = 4,
    sm_alignment: int = 2,
) -> list[tuple[int, int]]:
    """Parse `DiT:AR` SM partition pairs (e.g. `"92:16,88:20,76:32,64:44,54:54"`).

    Also accepts legacy single-integer AR SM tokens (e.g. `"20,16"` -> `(total-20, 20)`).
    Gracefully scales and aligns partitions to the active GPU's `total_sm_count`,
    `min_partition_sm`, and `sm_alignment` while preserving order and deduplicating.
    """
    if not raw or not str(raw).strip():
        raise ValueError("sm_splits must be a non-empty comma-separated specification")

    tot = int(total_sm_count)
    min_sm = max(1, int(min_partition_sm))
    align = max(1, int(sm_alignment))
    if tot < 2 * min_sm:
        raise ValueError(
            f"total_sm_count={tot} is too small for two partitions of at least {min_sm} SMs"
        )

    parsed: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for token in str(raw).split(","):
        tok = token.strip()
        if not tok:
            continue
        if ":" in tok:
            parts = tok.split(":")
            if len(parts) != 2:
                raise ValueError(f"invalid DiT:AR SM split token: {tok!r}")
            try:
                req_dit = int(parts[0].strip())
                req_ar = int(parts[1].strip())
            except ValueError as exc:
                raise ValueError(f"non-integer DiT:AR SM split token: {tok!r}") from exc
            if req_dit <= 0 or req_ar <= 0:
                raise ValueError(f"SM counts must be positive in split token: {tok!r}")
            req_sum = req_dit + req_ar
            if req_sum == tot and req_dit >= min_sm and req_ar >= min_sm and (req_ar % align == 0) and (req_dit % align == 0):
                eff_dit, eff_ar = req_dit, req_ar
            else:
                ar_target = int(round(tot * (float(req_ar) / float(req_sum))))
                eff_ar = _align_sm_count(ar_target, align, min_sm, tot - min_sm)
                eff_dit = tot - eff_ar
                if eff_dit < min_sm:
                    eff_dit = min_sm
                    eff_ar = max(min_sm, tot - eff_dit)
        else:
            try:
                req_ar = int(tok)
            except ValueError as exc:
                raise ValueError(f"invalid AR SM token: {tok!r}") from exc
            if req_ar <= 0:
                raise ValueError(f"AR SM count must be positive: {tok!r}")
            eff_ar = _align_sm_count(req_ar, align, min_sm, tot - min_sm)
            eff_dit = tot - eff_ar

        pair = (int(eff_dit), int(eff_ar))
        if pair not in seen:
            seen.add(pair)
            parsed.append(pair)

    if not parsed:
        raise ValueError(f"no valid SM splits parsed from {raw!r}")
    return parsed


def parse_batch_sizes(raw: str) -> list[int]:
    if not raw or not str(raw).strip():
        raise ValueError("batch_sizes must be non-empty")
    out: list[int] = []
    for tok in str(raw).split(","):
        t = tok.strip()
        if not t:
            continue
        val = int(t)
        if val <= 0:
            raise ValueError(f"batch size must be positive, got {val}")
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError(f"no valid batch sizes parsed from {raw!r}")
    return out


def compute_green_ctx_physics_metrics(
    *,
    gpu_kernel_ar_solo_ms: float,
    gpu_kernel_ar_iso_green_ms: float,
    gpu_kernel_ar_concurrent_ms: float,
    dit_solo_ms_per_layer: float,
    dit_iso_green_ms_per_layer: float,
    dit_concurrent_ms_per_layer: float,
    baseline_eager_tpot_ms: float = DEFAULT_BASELINE_EAGER_TPOT_MS,
    slo_k15_ms: float = DEFAULT_SLO_K15_MS,
    slo_k20_ms: float = DEFAULT_SLO_K20_MS,
    interactive_sla_ms: float = DEFAULT_INTERACTIVE_SLA_MS,
) -> dict[str, Any]:
    """Compute physically valid Green Context GPU-kernel, additive Eager, and throughput metrics.

    Crucial physical invariant:
      Eager PyTorch TPOT consists of `T_cpu_dispatch + T_gpu_kernel`. Partitioning GPU SMs
      and sharing HBM2e bandwidth slows down ONLY `T_gpu_kernel`, NOT host Python dispatch!
      Therefore:
        `gpu_kernel_ar_delta_ms = gpu_kernel_ar_concurrent_ms - gpu_kernel_ar_solo_ms`
        `additive_eager_tpot_ms = baseline_eager_tpot_ms + gpu_kernel_ar_delta_ms`
      (Equivalently: `T_cpu_dispatch + gpu_kernel_ar_concurrent_ms`.)
      CPU overhead is NEVER multiplied by `gpu_kernel_ar_slowdown_x`.
    """
    ar_solo = float(gpu_kernel_ar_solo_ms)
    ar_iso = float(gpu_kernel_ar_iso_green_ms)
    ar_conc = float(gpu_kernel_ar_concurrent_ms)
    dit_solo = float(dit_solo_ms_per_layer)
    dit_iso = float(dit_iso_green_ms_per_layer)
    dit_conc = float(dit_concurrent_ms_per_layer)
    base_eager = float(baseline_eager_tpot_ms)

    if ar_solo <= 0.0 or ar_conc <= 0.0 or dit_solo <= 0.0 or dit_conc <= 0.0:
        raise ValueError("latency inputs must all be strictly positive")

    ar_delta_ms = ar_conc - ar_solo
    ar_slowdown_x = ar_conc / ar_solo
    ar_sm_only_x = ar_iso / ar_solo if ar_iso > 0.0 else ar_slowdown_x
    ar_hbm_contention_x = ar_conc / ar_iso if ar_iso > 0.0 else 1.0
    gpu_kernel_exceeds_2x_slo = bool(ar_conc > (2.0 * ar_solo))

    cpu_dispatch_overhead_ms = max(0.0, base_eager - ar_solo)
    additive_eager_tpot_ms = base_eager + ar_delta_ms
    additive_eager_slowdown_x = additive_eager_tpot_ms / max(1e-9, base_eager)

    dit_sm_only_x = dit_iso / dit_solo if dit_iso > 0.0 else (dit_conc / dit_solo)
    dit_hbm_contention_x = dit_conc / dit_iso if dit_iso > 0.0 else 1.0
    dit_concurrent_slowdown_x = dit_conc / dit_solo

    # Under temporal M4 time-sharing of all 108 SMs, if AR gets time fraction f and DiT gets (1-f),
    # normalized aggregate rate sum is f + (1 - f) = 1.0.
    # Under concurrent Green Context spatial execution, AR runs at rate 1/ar_slowdown_x and DiT at
    # rate 1/dit_concurrent_slowdown_x simultaneously.
    combined_norm_tp = (1.0 / ar_slowdown_x) + (1.0 / dit_concurrent_slowdown_x)

    return {
        # Pure GPU-kernel metrics (28-layer AR decode ring)
        "gpu_kernel_ar_solo_ms": round(ar_solo, 3),
        "gpu_kernel_ar_iso_green_ms": round(ar_iso, 3),
        "gpu_kernel_ar_concurrent_ms": round(ar_conc, 3),
        "gpu_kernel_ar_delta_ms": round(ar_delta_ms, 3),
        "gpu_kernel_ar_sm_only_slowdown_x": round(ar_sm_only_x, 4),
        "gpu_kernel_ar_hbm_contention_x": round(ar_hbm_contention_x, 4),
        "gpu_kernel_ar_slowdown_x": round(ar_slowdown_x, 4),
        "gpu_kernel_exceeds_2x_slo": gpu_kernel_exceeds_2x_slo,
        "gpu_kernel_meets_50ms_sla": bool(ar_conc <= float(interactive_sla_ms)),
        # Physically valid additive Eager projection (never multiplies CPU dispatch by GPU SM ratio)
        "baseline_eager_tpot_ms": round(base_eager, 3),
        "baseline_eager_cpu_dispatch_overhead_ms": round(cpu_dispatch_overhead_ms, 3),
        "additive_eager_tpot_ms": round(additive_eager_tpot_ms, 3),
        "additive_eager_slowdown_x": round(additive_eager_slowdown_x, 4),
        "additive_eager_meets_k15_slo": bool(additive_eager_tpot_ms <= float(slo_k15_ms)),
        "additive_eager_meets_k20_slo": bool(additive_eager_tpot_ms <= float(slo_k20_ms)),
        # DiT per-layer slowdown & combined spatial-vs-temporal normalized throughput
        "dit_solo_ms_per_layer": round(dit_solo, 3),
        "dit_iso_green_ms_per_layer": round(dit_iso, 3),
        "dit_concurrent_ms_per_layer": round(dit_conc, 3),
        "dit_sm_only_slowdown_x": round(dit_sm_only_x, 4),
        "dit_hbm_contention_x": round(dit_hbm_contention_x, 4),
        "dit_concurrent_slowdown_x": round(dit_concurrent_slowdown_x, 4),
        "combined_normalized_throughput": round(combined_norm_tp, 4),
        "temporal_m4_normalized_throughput_baseline": 1.0,
        "spatial_vs_temporal_throughput_efficiency": round(combined_norm_tp, 4),
    }


def summarize_sm_pareto_curve(
    partitions: Sequence[dict[str, Any]],
    *,
    batch_sizes: Sequence[int],
) -> dict[str, Any]:
    """Summarize the complete SM Pareto frontier across all partitions and batch sizes."""
    by_batch: dict[str, Any] = {}
    for b in batch_sizes:
        rows: list[dict[str, Any]] = []
        for part in partitions:
            if not part.get("initialized"):
                continue
            match = [r for r in part.get("curve", []) if int(r.get("batch_size", -1)) == int(b)]
            if not match:
                continue
            r = match[0]
            rows.append(
                {
                    "split_label": f"{part['dit_sm_count']}:{part['ar_sm_count']}",
                    "dit_sm_count": int(part["dit_sm_count"]),
                    "ar_sm_count": int(part["ar_sm_count"]),
                    "total_sm_count": int(part["total_sm_count"]),
                    "gpu_kernel_ar_solo_ms": r["gpu_kernel_ar_solo_ms"],
                    "gpu_kernel_ar_concurrent_ms": r["gpu_kernel_ar_concurrent_ms"],
                    "gpu_kernel_ar_delta_ms": r["gpu_kernel_ar_delta_ms"],
                    "gpu_kernel_ar_slowdown_x": r["gpu_kernel_ar_slowdown_x"],
                    "gpu_kernel_exceeds_2x_slo": r["gpu_kernel_exceeds_2x_slo"],
                    "additive_eager_tpot_ms": r["additive_eager_tpot_ms"],
                    "additive_eager_meets_k15_slo": r["additive_eager_meets_k15_slo"],
                    "dit_solo_ms_per_layer": r["dit_solo_ms_per_layer"],
                    "dit_concurrent_ms_per_layer": r["dit_concurrent_ms_per_layer"],
                    "dit_concurrent_slowdown_x": r["dit_concurrent_slowdown_x"],
                    "combined_normalized_throughput": r["combined_normalized_throughput"],
                }
            )
        rows.sort(key=lambda item: int(item["ar_sm_count"]))

        within_2x = [r for r in rows if not r["gpu_kernel_exceeds_2x_slo"]]
        min_ar_2x = within_2x[0] if within_2x else None
        max_tp = max(rows, key=lambda item: float(item["combined_normalized_throughput"])) if rows else None
        eager_k15 = [r for r in rows if r["additive_eager_meets_k15_slo"]]
        best_eager_k15 = (
            min(eager_k15, key=lambda item: float(item["dit_concurrent_slowdown_x"])) if eager_k15 else None
        )

        by_batch[f"B={int(b)}"] = {
            "pareto_points": rows,
            "min_ar_sm_for_gpu_kernel_within_2x_slo": min_ar_2x,
            "max_combined_normalized_throughput_split": max_tp,
            "best_additive_eager_k15_split": best_eager_k15,
        }

    b1_summary = by_batch.get("B=1", {})
    b1_min_2x = b1_summary.get("min_ar_sm_for_gpu_kernel_within_2x_slo")
    b1_max_tp = b1_summary.get("max_combined_normalized_throughput_split")
    return {
        "by_batch_size": by_batch,
        "b1_min_ar_sm_within_2x_gpu_kernel_slo": b1_min_2x,
        "b1_max_combined_normalized_throughput": b1_max_tp,
        "fundamental_tradeoff_note": (
            "Smaller AR SM slices (16-20 SMs) preserve DiT compute (~1.06-1.13x slowdown) and keep "
            "additive Eager TPOT within 76 ms, but starve pure GPU-kernel AR decode (>2.0x kernel "
            "slowdown). Widening AR SMs (32-54 SMs) lowers pure GPU-kernel AR slowdown toward/below "
            "2.0x at the direct cost of proportional DiT slowdown and shared HBM2e contention."
        ),
    }


def recompute_report_physics(
    raw_report: dict[str, Any],
    *,
    baseline_eager_tpot_ms: float = DEFAULT_BASELINE_EAGER_TPOT_MS,
    slo_k15_ms: float = DEFAULT_SLO_K15_MS,
    slo_k20_ms: float = DEFAULT_SLO_K20_MS,
    interactive_sla_ms: float = DEFAULT_INTERACTIVE_SLA_MS,
) -> dict[str, Any]:
    """Recompute an existing innov2-probe-report JSON with the corrected additive physics model."""
    c2 = raw_report.get("check2_sm_l2_hbm_curve") or raw_report
    out_parts: list[dict[str, Any]] = []
    seen_batches: list[int] = []
    for part in c2.get("partitions") or []:
        if not part.get("initialized"):
            out_parts.append(dict(part))
            continue
        new_curve: list[dict[str, Any]] = []
        for row in part.get("curve") or []:
            b = int(row["batch_size"])
            if b not in seen_batches:
                seen_batches.append(b)
            ar_solo = float(row.get("gpu_kernel_ar_solo_ms", row["ar_solo_28l_ms"]))
            ar_iso = float(row.get("gpu_kernel_ar_iso_green_ms", row.get("ar_iso_green_28l_ms", ar_solo)))
            ar_conc = float(row.get("gpu_kernel_ar_concurrent_ms", row["ar_concurrent_28l_ms"]))
            dit_solo = float(row.get("dit_solo_ms_per_layer", row["dit_solo_layer_ms"]))
            dit_iso = float(row.get("dit_iso_green_ms_per_layer", row.get("dit_iso_green_layer_ms", dit_solo)))
            dit_conc = float(row.get("dit_concurrent_ms_per_layer", row["dit_concurrent_layer_ms"]))
            phys = compute_green_ctx_physics_metrics(
                gpu_kernel_ar_solo_ms=ar_solo,
                gpu_kernel_ar_iso_green_ms=ar_iso,
                gpu_kernel_ar_concurrent_ms=ar_conc,
                dit_solo_ms_per_layer=dit_solo,
                dit_iso_green_ms_per_layer=dit_iso,
                dit_concurrent_ms_per_layer=dit_conc,
                baseline_eager_tpot_ms=baseline_eager_tpot_ms,
                slo_k15_ms=slo_k15_ms,
                slo_k20_ms=slo_k20_ms,
                interactive_sla_ms=interactive_sla_ms,
            )
            merged = {"batch_size": b, **phys}
            if "projected_bagel_ar_tpot_ms" in row:
                merged["legacy_buggy_multiplicative_tpot_ms"] = round(float(row["projected_bagel_ar_tpot_ms"]), 3)
            new_curve.append(merged)
        out_parts.append(
            {
                "initialized": True,
                "total_sm_count": int(part["total_sm_count"]),
                "dit_sm_count": int(part["dit_sm_count"]),
                "ar_sm_count": int(part["ar_sm_count"]),
                "curve": new_curve,
            }
        )
    seen_batches.sort()
    pareto = summarize_sm_pareto_curve(out_parts, batch_sizes=seen_batches or [1])
    return {
        "schema": "morphserve.branch2.green_ctx_pareto.v2",
        "mode": "recomputed_from_json",
        "baseline_eager_tpot_ms": baseline_eager_tpot_ms,
        "partitions": out_parts,
        "sm_pareto_summary": pareto,
    }


# ==================== Self-Contained Green Context Driver Backends ====================

_JIT_GREEN_CTX_CPP_SRC = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>

#include <cuda.h>

namespace {

template <typename Fn>
void assign_fn(Fn& out, void* sym) noexcept {
    std::memcpy(&out, &sym, sizeof(out));
}

struct DriverApi {
    void* lib = nullptr;
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDriverGetVersion)(int*) = nullptr;
    CUresult (*cuGetErrorName)(CUresult, const char**) = nullptr;
    CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
    CUresult (*cuCtxGetCurrent)(CUcontext*) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuCtxGetStreamPriorityRange)(int*, int*) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuStreamDestroy)(CUstream) = nullptr;
    CUresult (*fn_cuGetProcAddress_v2)(const char*, void**, int, uint64_t, int*) = nullptr;

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
    CUresult (*fn_cuDeviceGetDevResource)(CUdevice, CUdevResource*, CUdevResourceType) = nullptr;
    CUresult (*fn_cuDevSmResourceSplitByCount)(
        CUdevResource*, unsigned int*, const CUdevResource*, CUdevResource*, unsigned int, unsigned int) = nullptr;
    CUresult (*fn_cuDevResourceGenerateDesc)(CUdevResourceDesc*, CUdevResource*, unsigned int) = nullptr;
    CUresult (*fn_cuGreenCtxCreate)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int) = nullptr;
    CUresult (*fn_cuGreenCtxStreamCreate)(CUstream*, CUgreenCtx, unsigned int, int) = nullptr;
    CUresult (*fn_cuGreenCtxDestroy)(CUgreenCtx) = nullptr;
#endif

    bool loaded = false;
    bool has_gc = false;

    template <typename Fn>
    void load_req(Fn& out, const char* primary, const char* fallback = nullptr) {
        void* sym = dlsym(lib, primary);
        if (!sym && fallback) sym = dlsym(lib, fallback);
        if (sym) assign_fn(out, sym);
    }

    template <typename Fn>
    void try_load_gc(int target_ver, Fn& out, const char* name) {
        out = nullptr;
        void* sym = nullptr;
        if (fn_cuGetProcAddress_v2 && target_ver > 0) {
            int status = 0;
            if (fn_cuGetProcAddress_v2(name, &sym, target_ver, 0ULL, &status) == CUDA_SUCCESS && status == 0 && sym) {
                assign_fn(out, sym);
                return;
            }
            if (target_ver > 12040) {
                sym = nullptr;
                status = 0;
                if (fn_cuGetProcAddress_v2(name, &sym, 12040, 0ULL, &status) == CUDA_SUCCESS && status == 0 && sym) {
                    assign_fn(out, sym);
                    return;
                }
            }
        }
        sym = dlsym(lib, name);
        if (sym) assign_fn(out, sym);
    }

    DriverApi() {
        lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
        load_req(cuInit, "cuInit");
        load_req(cuDriverGetVersion, "cuDriverGetVersion");
        load_req(cuGetErrorName, "cuGetErrorName");
        load_req(cuGetErrorString, "cuGetErrorString");
        load_req(cuDeviceGetCount, "cuDeviceGetCount");
        load_req(cuDeviceGet, "cuDeviceGet");
        load_req(cuDeviceGetName, "cuDeviceGetName");
        load_req(cuDeviceGetAttribute, "cuDeviceGetAttribute");
        load_req(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
        load_req(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease");
        load_req(cuCtxGetCurrent, "cuCtxGetCurrent");
        load_req(cuCtxSetCurrent, "cuCtxSetCurrent");
        load_req(cuCtxGetStreamPriorityRange, "cuCtxGetStreamPriorityRange");
        load_req(cuStreamSynchronize, "cuStreamSynchronize");
        load_req(cuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy");
        load_req(fn_cuGetProcAddress_v2, "cuGetProcAddress_v2");
        loaded = (cuInit && cuDeviceGetCount && cuDeviceGet && cuDeviceGetAttribute && cuStreamSynchronize && cuStreamDestroy);
        if (!loaded) return;

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
        int drv_ver = 0;
        if (cuDriverGetVersion) (void)cuDriverGetVersion(&drv_ver);
        const int target_ver = (drv_ver > 0) ? std::min<int>(drv_ver, static_cast<int>(CUDA_VERSION))
                                             : static_cast<int>(CUDA_VERSION);
        try_load_gc(target_ver, fn_cuDeviceGetDevResource, "cuDeviceGetDevResource");
        try_load_gc(target_ver, fn_cuDevSmResourceSplitByCount, "cuDevSmResourceSplitByCount");
        try_load_gc(target_ver, fn_cuDevResourceGenerateDesc, "cuDevResourceGenerateDesc");
        try_load_gc(target_ver, fn_cuGreenCtxCreate, "cuGreenCtxCreate");
        try_load_gc(target_ver, fn_cuGreenCtxStreamCreate, "cuGreenCtxStreamCreate");
        try_load_gc(target_ver, fn_cuGreenCtxDestroy, "cuGreenCtxDestroy");
        has_gc = (fn_cuDeviceGetDevResource && fn_cuDevSmResourceSplitByCount &&
                  fn_cuDevResourceGenerateDesc && fn_cuGreenCtxCreate &&
                  fn_cuGreenCtxStreamCreate && fn_cuGreenCtxDestroy);
#endif
    }

    std::string err_str(CUresult rc) const {
        const char* n = nullptr;
        const char* s = nullptr;
        if (cuGetErrorName) (void)cuGetErrorName(rc, &n);
        if (cuGetErrorString) (void)cuGetErrorString(rc, &s);
        return std::string(n ? n : "CUresult") + ": " + (s ? s : "unknown");
    }
};

DriverApi& api() {
    static DriverApi inst;
    return inst;
}

void copy_str(char* dst, int cap, const std::string& s) {
    if (!dst || cap <= 0) return;
    std::snprintf(dst, static_cast<size_t>(cap), "%s", s.c_str());
}

struct ScopedPrimaryCtx {
    DriverApi& d;
    CUdevice dev = 0;
    bool retained = false;
    ScopedPrimaryCtx(DriverApi& drv, int device) : d(drv) {
        if (device < 0 || !d.cuCtxGetCurrent || !d.cuDevicePrimaryCtxRetain || !d.cuCtxSetCurrent) return;
        CUcontext cur = nullptr;
        if (d.cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur != nullptr) return;
        if (d.cuDeviceGet(&dev, device) != CUDA_SUCCESS) return;
        CUcontext pri = nullptr;
        if (d.cuDevicePrimaryCtxRetain(&pri, dev) != CUDA_SUCCESS || !pri) return;
        if (d.cuCtxSetCurrent(pri) != CUDA_SUCCESS) {
            if (d.cuDevicePrimaryCtxRelease) (void)d.cuDevicePrimaryCtxRelease(dev);
            return;
        }
        retained = true;
    }
    ~ScopedPrimaryCtx() {
        if (retained) {
            (void)d.cuCtxSetCurrent(nullptr);
            if (d.cuDevicePrimaryCtxRelease) (void)d.cuDevicePrimaryCtxRelease(dev);
        }
    }
};

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
struct GcPairHandle {
    int device = 0;
    int total_sm = 0;
    int dit_sm = 0;
    int ar_sm = 0;
    CUgreenCtx ar_ctx = nullptr;
    CUgreenCtx dit_ctx = nullptr;
    CUstream ar_stream = nullptr;
    CUstream dit_stream = nullptr;
};
#endif

}  // namespace

extern "C" {

int gcp_probe(
    int device,
    int* supported,
    int* driver_ver,
    int* cc_maj,
    int* cc_min,
    int* total_sm,
    int* min_part,
    int* align,
    char* name_buf,
    int name_cap,
    char* reason_buf,
    int reason_cap) {
    if (supported) *supported = 0;
    if (driver_ver) *driver_ver = 0;
    if (cc_maj) *cc_maj = 0;
    if (cc_min) *cc_min = 0;
    if (total_sm) *total_sm = 0;
    if (min_part) *min_part = 4;
    if (align) *align = 2;
    copy_str(name_buf, name_cap, "");
    copy_str(reason_buf, reason_cap, "unprobed");

    auto& d = api();
    if (!d.loaded) {
        copy_str(reason_buf, reason_cap, "libcuda.so.1 unavailable");
        return -1;
    }
    if (d.cuInit(0) != CUDA_SUCCESS) {
        copy_str(reason_buf, reason_cap, "cuInit failed");
        return -1;
    }
    int dv = 0;
    if (d.cuDriverGetVersion) (void)d.cuDriverGetVersion(&dv);
    if (driver_ver) *driver_ver = dv;
    int cnt = 0;
    if (d.cuDeviceGetCount(&cnt) != CUDA_SUCCESS || device < 0 || device >= cnt) {
        copy_str(reason_buf, reason_cap, "invalid CUDA device");
        return -1;
    }
    CUdevice dev = 0;
    if (d.cuDeviceGet(&dev, device) != CUDA_SUCCESS) {
        copy_str(reason_buf, reason_cap, "cuDeviceGet failed");
        return -1;
    }
    char nb[256];
    std::memset(nb, 0, sizeof(nb));
    if (d.cuDeviceGetName && d.cuDeviceGetName(nb, sizeof(nb) - 1, dev) == CUDA_SUCCESS) {
        copy_str(name_buf, name_cap, nb);
    }
    int sm_cnt = 0, maj = 0, minr = 0;
    (void)d.cuDeviceGetAttribute(&sm_cnt, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    (void)d.cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    (void)d.cuDeviceGetAttribute(&minr, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    if (total_sm) *total_sm = sm_cnt;
    if (cc_maj) *cc_maj = maj;
    if (cc_min) *cc_min = minr;
    const unsigned int min_req = (maj >= 9) ? 8U : 4U;
    if (min_part) *min_part = static_cast<int>(min_req);
    if (align) *align = (maj >= 9) ? 8 : 2;

#if !defined(CUDA_VERSION) || (CUDA_VERSION < 12040)
    copy_str(reason_buf, reason_cap, "CUDA header < 12.4");
    return 0;
#else
    if (!d.has_gc) {
        copy_str(reason_buf, reason_cap, "CUDA driver missing Green Context symbols");
        return 0;
    }
    CUdevResource dev_sm;
    std::memset(&dev_sm, 0, sizeof(dev_sm));
    CUresult qrc = d.fn_cuDeviceGetDevResource(dev, &dev_sm, CU_DEV_RESOURCE_TYPE_SM);
    if (qrc != CUDA_SUCCESS || dev_sm.type != CU_DEV_RESOURCE_TYPE_SM || dev_sm.sm.smCount == 0U) {
        copy_str(reason_buf, reason_cap, "cuDeviceGetDevResource failed: " + d.err_str(qrc));
        return 0;
    }
    if (total_sm) *total_sm = static_cast<int>(dev_sm.sm.smCount);
    if (dev_sm.sm.smCount < min_req * 2U) {
        copy_str(reason_buf, reason_cap, "insufficient SM count for split");
        return 0;
    }
    CUdevResource grp, rem;
    std::memset(&grp, 0, sizeof(grp));
    std::memset(&rem, 0, sizeof(rem));
    unsigned int nb_groups = 1U;
    CUresult src = d.fn_cuDevSmResourceSplitByCount(&grp, &nb_groups, &dev_sm, &rem, 0U, min_req);
    if (src != CUDA_SUCCESS) {
        std::memset(&grp, 0, sizeof(grp));
        std::memset(&rem, 0, sizeof(rem));
        nb_groups = 1U;
        src = d.fn_cuDevSmResourceSplitByCount(&grp, &nb_groups, &dev_sm, &rem, 0x1U, min_req);
    }
    if (src != CUDA_SUCCESS || nb_groups < 1U || grp.sm.smCount == 0U || rem.sm.smCount == 0U) {
        copy_str(reason_buf, reason_cap, "cuDevSmResourceSplitByCount dry-run failed: " + d.err_str(src));
        return 0;
    }
    if (supported) *supported = 1;
    copy_str(reason_buf, reason_cap, "ok");
    return 0;
#endif
}

void* gcp_create(
    int device,
    unsigned int ar_sm,
    unsigned int dit_sm,
    unsigned int split_flags,
    int* out_total_sm,
    int* out_dit_sm,
    int* out_ar_sm,
    unsigned long long* out_dit_stream,
    unsigned long long* out_ar_stream,
    char* err_buf,
    int err_cap) {
    copy_str(err_buf, err_cap, "");
#if !defined(CUDA_VERSION) || (CUDA_VERSION < 12040)
    (void)device; (void)ar_sm; (void)dit_sm; (void)split_flags;
    (void)out_total_sm; (void)out_dit_sm; (void)out_ar_sm;
    (void)out_dit_stream; (void)out_ar_stream;
    copy_str(err_buf, err_cap, "CUDA header < 12.4");
    return nullptr;
#else
    auto& d = api();
    if (!d.loaded || !d.has_gc) {
        copy_str(err_buf, err_cap, "Green Context symbols unavailable");
        return nullptr;
    }
    CUresult rc = d.cuInit(0);
    if (rc != CUDA_SUCCESS) {
        copy_str(err_buf, err_cap, "cuInit: " + d.err_str(rc));
        return nullptr;
    }
    CUdevice dev = 0;
    rc = d.cuDeviceGet(&dev, device);
    if (rc != CUDA_SUCCESS) {
        copy_str(err_buf, err_cap, "cuDeviceGet: " + d.err_str(rc));
        return nullptr;
    }
    int maj = 8;
    (void)d.cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    const unsigned int min_req = (maj >= 9) ? 8U : 4U;

    CUdevResource dev_sm;
    std::memset(&dev_sm, 0, sizeof(dev_sm));
    rc = d.fn_cuDeviceGetDevResource(dev, &dev_sm, CU_DEV_RESOURCE_TYPE_SM);
    if (rc != CUDA_SUCCESS || dev_sm.sm.smCount < min_req * 2U) {
        copy_str(err_buf, err_cap, "cuDeviceGetDevResource: " + d.err_str(rc));
        return nullptr;
    }
    const unsigned int eff_ar = std::max<unsigned int>(min_req, ar_sm);
    if (eff_ar > dev_sm.sm.smCount - min_req) {
        copy_str(err_buf, err_cap, "ar_sm leaves too few SMs for DiT");
        return nullptr;
    }

    CUdevResource ar_res, dit_rem;
    std::memset(&ar_res, 0, sizeof(ar_res));
    std::memset(&dit_rem, 0, sizeof(dit_rem));
    unsigned int nb_groups = 1U;
    unsigned int used_flags = split_flags;
    rc = d.fn_cuDevSmResourceSplitByCount(&ar_res, &nb_groups, &dev_sm, &dit_rem, used_flags, eff_ar);
    if (rc != CUDA_SUCCESS && split_flags == 0U) {
        std::memset(&ar_res, 0, sizeof(ar_res));
        std::memset(&dit_rem, 0, sizeof(dit_rem));
        nb_groups = 1U;
        used_flags = 0x1U;
        rc = d.fn_cuDevSmResourceSplitByCount(&ar_res, &nb_groups, &dev_sm, &dit_rem, used_flags, eff_ar);
    }
    if (rc != CUDA_SUCCESS || nb_groups < 1U || ar_res.sm.smCount == 0U || dit_rem.sm.smCount < min_req) {
        copy_str(err_buf, err_cap, "cuDevSmResourceSplitByCount: " + d.err_str(rc));
        return nullptr;
    }

    CUdevResource dit_res = dit_rem;
    if (dit_sm > 0U && dit_sm < dit_rem.sm.smCount) {
        CUdevResource dit_sub, unused_rem;
        std::memset(&dit_sub, 0, sizeof(dit_sub));
        std::memset(&unused_rem, 0, sizeof(unused_rem));
        unsigned int nb_dit = 1U;
        const unsigned int eff_dit = std::max<unsigned int>(min_req, dit_sm);
        if (d.fn_cuDevSmResourceSplitByCount(&dit_sub, &nb_dit, &dit_rem, &unused_rem, used_flags, eff_dit) == CUDA_SUCCESS &&
            nb_dit >= 1U && dit_sub.sm.smCount > 0U) {
            dit_res = dit_sub;
        }
    }

    int ar_prio = 0, dit_prio = 0;
    CUcontext cur_ctx = nullptr;
    if (d.cuCtxGetCurrent && d.cuCtxGetStreamPriorityRange &&
        d.cuCtxGetCurrent(&cur_ctx) == CUDA_SUCCESS && cur_ctx != nullptr) {
        int least = 0, greatest = 0;
        if (d.cuCtxGetStreamPriorityRange(&least, &greatest) == CUDA_SUCCESS) {
            ar_prio = greatest;
        }
    }

    CUdevResourceDesc ar_desc = nullptr, dit_desc = nullptr;
    rc = d.fn_cuDevResourceGenerateDesc(&ar_desc, &ar_res, 1U);
    if (rc != CUDA_SUCCESS) {
        copy_str(err_buf, err_cap, "cuDevResourceGenerateDesc(AR): " + d.err_str(rc));
        return nullptr;
    }
    rc = d.fn_cuDevResourceGenerateDesc(&dit_desc, &dit_res, 1U);
    if (rc != CUDA_SUCCESS) {
        copy_str(err_buf, err_cap, "cuDevResourceGenerateDesc(DiT): " + d.err_str(rc));
        return nullptr;
    }

    auto* h = new GcPairHandle();
    h->device = device;
    h->total_sm = static_cast<int>(dev_sm.sm.smCount);
    h->dit_sm = static_cast<int>(dit_res.sm.smCount);
    h->ar_sm = static_cast<int>(ar_res.sm.smCount);

    auto cleanup_err = [&](const std::string& msg) -> void* {
        copy_str(err_buf, err_cap, msg);
        if (h->ar_stream) (void)d.cuStreamDestroy(h->ar_stream);
        if (h->dit_stream) (void)d.cuStreamDestroy(h->dit_stream);
        if (h->ar_ctx) (void)d.fn_cuGreenCtxDestroy(h->ar_ctx);
        if (h->dit_ctx) (void)d.fn_cuGreenCtxDestroy(h->dit_ctx);
        delete h;
        return nullptr;
    };

    rc = d.fn_cuGreenCtxCreate(&h->ar_ctx, ar_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
    if (rc != CUDA_SUCCESS) return cleanup_err("cuGreenCtxCreate(AR): " + d.err_str(rc));
    rc = d.fn_cuGreenCtxCreate(&h->dit_ctx, dit_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
    if (rc != CUDA_SUCCESS) return cleanup_err("cuGreenCtxCreate(DiT): " + d.err_str(rc));
    rc = d.fn_cuGreenCtxStreamCreate(&h->ar_stream, h->ar_ctx, CU_STREAM_NON_BLOCKING, ar_prio);
    if (rc != CUDA_SUCCESS) return cleanup_err("cuGreenCtxStreamCreate(AR): " + d.err_str(rc));
    rc = d.fn_cuGreenCtxStreamCreate(&h->dit_stream, h->dit_ctx, CU_STREAM_NON_BLOCKING, dit_prio);
    if (rc != CUDA_SUCCESS) return cleanup_err("cuGreenCtxStreamCreate(DiT): " + d.err_str(rc));

    if (out_total_sm) *out_total_sm = h->total_sm;
    if (out_dit_sm) *out_dit_sm = h->dit_sm;
    if (out_ar_sm) *out_ar_sm = h->ar_sm;
    if (out_dit_stream) *out_dit_stream = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(h->dit_stream));
    if (out_ar_stream) *out_ar_stream = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(h->ar_stream));
    return static_cast<void*>(h);
#endif
}

int gcp_sync(void* handle, int which) {
#if !defined(CUDA_VERSION) || (CUDA_VERSION < 12040)
    (void)handle; (void)which;
    return -1;
#else
    if (!handle) return -1;
    auto* h = static_cast<GcPairHandle*>(handle);
    auto& d = api();
    ScopedPrimaryCtx guard(d, h->device);
    int rc = 0;
    if ((which == 0 || which == 1) && h->dit_stream) {
        if (d.cuStreamSynchronize(h->dit_stream) != CUDA_SUCCESS) rc = -1;
    }
    if ((which == 0 || which == 2) && h->ar_stream) {
        if (d.cuStreamSynchronize(h->ar_stream) != CUDA_SUCCESS) rc = -1;
    }
    return rc;
#endif
}

void gcp_destroy(void* handle) {
#if !defined(CUDA_VERSION) || (CUDA_VERSION < 12040)
    (void)handle;
#else
    if (!handle) return;
    auto* h = static_cast<GcPairHandle*>(handle);
    auto& d = api();
    ScopedPrimaryCtx guard(d, h->device);
    if (h->ar_stream) {
        (void)d.cuStreamSynchronize(h->ar_stream);
        (void)d.cuStreamDestroy(h->ar_stream);
    }
    if (h->dit_stream) {
        (void)d.cuStreamSynchronize(h->dit_stream);
        (void)d.cuStreamDestroy(h->dit_stream);
    }
    if (h->ar_ctx && d.fn_cuGreenCtxDestroy) (void)d.fn_cuGreenCtxDestroy(h->ar_ctx);
    if (h->dit_ctx && d.fn_cuGreenCtxDestroy) (void)d.fn_cuGreenCtxDestroy(h->dit_ctx);
    delete h;
#endif
}

}  // extern "C"
"""


class _StandaloneGreenCtxPair:
    """Thin lifecycle wrapper around complementary DiT & AR CUDA Green Context ExternalStreams."""

    def __init__(
        self,
        *,
        backend_name: str,
        device: int,
        handle: Any,
        total_sm_count: int,
        dit_sm_count: int,
        ar_sm_count: int,
        dit_stream_ptr: int,
        ar_stream_ptr: int,
        sync_fn: Any,
        destroy_fn: Any,
    ) -> None:
        import torch

        self.backend_name = backend_name
        self.device = int(device)
        self._handle = handle
        self.total_sm_count = int(total_sm_count)
        self.dit_sm_count = int(dit_sm_count)
        self.ar_sm_count = int(ar_sm_count)
        self.dit_stream_ptr = int(dit_stream_ptr)
        self.ar_stream_ptr = int(ar_stream_ptr)
        self._sync_fn = sync_fn
        self._destroy_fn = destroy_fn
        dev = torch.device(f"cuda:{self.device}")
        self.dit_stream = torch.cuda.ExternalStream(self.dit_stream_ptr, device=dev)
        self.ar_stream = torch.cuda.ExternalStream(self.ar_stream_ptr, device=dev)

    def sync(self, which: str = "both") -> None:
        if self._handle is not None:
            self._sync_fn(self._handle, which)

    def close(self) -> None:
        h = self._handle
        self._handle = None
        self.dit_stream = None
        self.ar_stream = None
        if h is not None:
            try:
                self._sync_fn(h, "both")
            except Exception:
                pass
            try:
                import torch

                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.synchronize(self.device)
                    torch.cuda.empty_cache()
            except Exception:
                pass
            try:
                self._destroy_fn(h)
            except Exception:
                pass


class _GreenCtxRuntime:
    """Resolves `morphserve._core` or compiles a container-local `<cuda.h>` helper into `/tmp`."""

    def __init__(self) -> None:
        self.backend_name = "unavailable"
        self._core_mod: Any = None
        self._jit_lib: ctypes.CDLL | None = None
        self._init_error = ""
        self._init_backend()

    def _init_backend(self) -> None:
        # Priority 1: Native `morphserve._core` bindings (when `feat/innov2-green-contexts` is compiled in).
        try:
            import morphserve._core as core_mod

            if all(
                hasattr(core_mod, fn)
                for fn in (
                    "green_ctx_probe",
                    "green_ctx_create",
                    "green_ctx_destroy",
                    "green_ctx_info",
                    "green_ctx_streams",
                    "green_ctx_sync",
                )
            ):
                self._core_mod = core_mod
                self.backend_name = "morphserve_core"
                return
        except Exception:
            pass

        # Priority 2: Compile a tiny `<cuda.h>` C helper into container-local `/tmp`.
        cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        inc_candidates = []
        if os.environ.get("CUDA_HOME"):
            inc_candidates.append(Path(os.environ["CUDA_HOME"]) / "include")
        inc_candidates.extend([Path("/usr/local/cuda/include"), Path("/usr/include")])
        cuda_inc = next((p for p in inc_candidates if (p / "cuda.h").is_file()), None)
        if not cxx or cuda_inc is None:
            self._init_error = (
                f"neither morphserve._core.green_ctx_* nor container <cuda.h> + C++ compiler available "
                f"(cxx={cxx!r}, cuda_inc={str(cuda_inc) if cuda_inc else None!r})"
            )
            return

        tmp_root = Path(os.environ.get("MORPHSERVE_LOCAL_TMP", "").strip() or "/tmp")
        tmp_root.mkdir(parents=True, exist_ok=True)
        src_hash = hashlib.sha256(_JIT_GREEN_CTX_CPP_SRC.encode("utf-8")).hexdigest()[:12]
        so_path = tmp_root / f"morphserve_branch2_green_ctx_{src_hash}.so"
        if not so_path.is_file():
            src_path = tmp_root / f"morphserve_branch2_green_ctx_{src_hash}_{os.getpid()}.cpp"
            tmp_so = tmp_root / f"morphserve_branch2_green_ctx_{src_hash}_{os.getpid()}.so"
            try:
                src_path.write_text(_JIT_GREEN_CTX_CPP_SRC, encoding="utf-8")
                cmd = [
                    cxx,
                    "-std=c++17",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    f"-I{cuda_inc}",
                    str(src_path),
                    "-ldl",
                    "-o",
                    str(tmp_so),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if proc.returncode != 0:
                    self._init_error = f"JIT green_ctx helper build failed: {(proc.stderr or proc.stdout).strip()[:400]}"
                    return
                os.replace(tmp_so, so_path)
            except Exception as exc:
                self._init_error = f"JIT green_ctx helper exception: {type(exc).__name__}: {exc}"
                return
            finally:
                for p in (src_path, tmp_so):
                    try:
                        if p.exists():
                            p.unlink()
                    except OSError:
                        pass

        try:
            lib = ctypes.CDLL(str(so_path))
            lib.gcp_probe.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            lib.gcp_probe.restype = ctypes.c_int
            lib.gcp_create.argtypes = [
                ctypes.c_int,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_ulonglong),
                ctypes.POINTER(ctypes.c_ulonglong),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            lib.gcp_create.restype = ctypes.c_void_p
            lib.gcp_sync.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.gcp_sync.restype = ctypes.c_int
            lib.gcp_destroy.argtypes = [ctypes.c_void_p]
            lib.gcp_destroy.restype = None
            self._jit_lib = lib
            self.backend_name = "jit_cuda_h_ctypes"
        except Exception as exc:
            self._init_error = f"failed loading JIT green_ctx helper: {type(exc).__name__}: {exc}"

    def probe(self, device: int) -> dict[str, Any]:
        if self._core_mod is not None:
            raw = dict(self._core_mod.green_ctx_probe(int(device)))
            raw["backend"] = self.backend_name
            return raw
        if self._jit_lib is None:
            return {
                "supported": False,
                "cuda_available": False,
                "device": int(device),
                "total_sm_count": 0,
                "min_sm_partition_size": 4,
                "sm_alignment": 2,
                "backend": self.backend_name,
                "reason": self._init_error or "no green context backend available",
            }
        sup = ctypes.c_int(0)
        dver = ctypes.c_int(0)
        maj = ctypes.c_int(0)
        minr = ctypes.c_int(0)
        tot = ctypes.c_int(0)
        mpart = ctypes.c_int(4)
        align = ctypes.c_int(2)
        nbuf = ctypes.create_string_buffer(256)
        rbuf = ctypes.create_string_buffer(512)
        self._jit_lib.gcp_probe(
            int(device),
            ctypes.byref(sup),
            ctypes.byref(dver),
            ctypes.byref(maj),
            ctypes.byref(minr),
            ctypes.byref(tot),
            ctypes.byref(mpart),
            ctypes.byref(align),
            nbuf,
            256,
            rbuf,
            512,
        )
        return {
            "supported": bool(sup.value),
            "cuda_available": bool(tot.value > 0),
            "device": int(device),
            "driver_version": int(dver.value),
            "compute_major": int(maj.value),
            "compute_minor": int(minr.value),
            "total_sm_count": int(tot.value),
            "min_sm_partition_size": int(mpart.value),
            "sm_alignment": int(align.value),
            "device_name": nbuf.value.decode("utf-8", errors="replace"),
            "reason": rbuf.value.decode("utf-8", errors="replace"),
            "backend": self.backend_name,
        }

    def create_pair(self, device: int, dit_sm: int, ar_sm: int, split_flags: int = 0) -> _StandaloneGreenCtxPair:
        if self._core_mod is not None:
            h = int(self._core_mod.green_ctx_create(int(device), int(ar_sm), int(dit_sm), int(split_flags)))
            info = dict(self._core_mod.green_ctx_info(h))
            dit_ptr, ar_ptr = self._core_mod.green_ctx_streams(h)
            return _StandaloneGreenCtxPair(
                backend_name=self.backend_name,
                device=device,
                handle=h,
                total_sm_count=int(info["total_sm_count"]),
                dit_sm_count=int(info["dit_sm_count"]),
                ar_sm_count=int(info["ar_sm_count"]),
                dit_stream_ptr=int(dit_ptr),
                ar_stream_ptr=int(ar_ptr),
                sync_fn=lambda hh, w: self._core_mod.green_ctx_sync(hh, which=w),
                destroy_fn=lambda hh: self._core_mod.green_ctx_destroy(hh),
            )
        if self._jit_lib is None:
            raise RuntimeError(self._init_error or "no green context backend available")

        o_tot = ctypes.c_int(0)
        o_dit = ctypes.c_int(0)
        o_ar = ctypes.c_int(0)
        o_dst = ctypes.c_ulonglong(0)
        o_ast = ctypes.c_ulonglong(0)
        ebuf = ctypes.create_string_buffer(512)
        h = self._jit_lib.gcp_create(
            int(device),
            int(ar_sm),
            int(dit_sm),
            int(split_flags),
            ctypes.byref(o_tot),
            ctypes.byref(o_dit),
            ctypes.byref(o_ar),
            ctypes.byref(o_dst),
            ctypes.byref(o_ast),
            ebuf,
            512,
        )
        if not h:
            raise RuntimeError(ebuf.value.decode("utf-8", errors="replace") or "gcp_create failed")

        which_map = {"both": 0, "dit": 1, "ar": 2}
        lib = self._jit_lib
        return _StandaloneGreenCtxPair(
            backend_name=self.backend_name,
            device=device,
            handle=ctypes.c_void_p(h),
            total_sm_count=int(o_tot.value),
            dit_sm_count=int(o_dit.value),
            ar_sm_count=int(o_ar.value),
            dit_stream_ptr=int(o_dst.value),
            ar_stream_ptr=int(o_ast.value),
            sync_fn=lambda hh, w: lib.gcp_sync(hh, which_map.get(w, 0)),
            destroy_fn=lambda hh: lib.gcp_destroy(hh),
        )


# ==================== GPU Benchmark Kernels & Live Pareto Measurement ====================


def _run_bagel_block_ring(x: Any, weights: Sequence[tuple[Any, Any, Any, Any]]) -> Any:
    """Representative BAGEL-7B-MoT transformer layer ring (D=3584, QKV=4608, FFN=18944)."""
    import torch.nn.functional as F

    h = x
    for w_qkv, w_o, w_up, w_down in weights:
        qkv = F.linear(h, w_qkv)
        h = h + F.linear(qkv[:, :3584], w_o)
        gu = F.linear(h, w_up)
        g, u = gu.chunk(2, dim=-1)
        h = h + F.linear(F.silu(g) * u, w_down)
    return h


def run_green_ctx_sm_pareto_probe(
    *,
    device_idx: int = 0,
    sm_splits_raw: str = DEFAULT_SM_SPLITS,
    batch_sizes: Sequence[int] = (1, 2, 4),
    ring_layers: int = 4,
    dit_tokens: int = 3072,
    baseline_eager_tpot_ms: float = DEFAULT_BASELINE_EAGER_TPOT_MS,
    slo_k15_ms: float = DEFAULT_SLO_K15_MS,
    slo_k20_ms: float = DEFAULT_SLO_K20_MS,
    interactive_sla_ms: float = DEFAULT_INTERACTIVE_SLA_MS,
    warmup: int = 3,
    iters: int = 10,
) -> dict[str, Any]:
    """Run live 1xGPU CUDA Green Contexts SM-Pareto sweep with corrected additive physics."""
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run inside a GPU container or pass --synthetic")

    t0 = time.perf_counter()
    dev = torch.device(f"cuda:{int(device_idx)}")
    torch.cuda.set_device(dev)

    rt = _GreenCtxRuntime()
    probe_info = rt.probe(device_idx)
    total_sm = int(probe_info.get("total_sm_count") or torch.cuda.get_device_properties(dev).multi_processor_count)
    min_part = int(probe_info.get("min_sm_partition_size") or 4)
    sm_align = int(probe_info.get("sm_alignment") or 2)
    sm_splits = parse_sm_splits(
        sm_splits_raw,
        total_sm_count=total_sm,
        min_partition_sm=min_part,
        sm_alignment=sm_align,
    )

    report: dict[str, Any] = {
        "schema": "morphserve.branch2.green_ctx_pareto.v2",
        "mode": "live_cuda",
        "probe": probe_info,
        "requested_sm_splits_raw": sm_splits_raw,
        "resolved_sm_splits": [f"{d}:{a}" for d, a in sm_splits],
        "batch_sizes": [int(b) for b in batch_sizes],
        "ring_layers": int(ring_layers),
        "dit_tokens": int(dit_tokens),
        "baseline_eager_tpot_ms": float(baseline_eager_tpot_ms),
    }

    if not probe_info.get("supported", False):
        report["status"] = "unsupported"
        report["partitions"] = []
        report["sm_pareto_summary"] = summarize_sm_pareto_curve([], batch_sizes=batch_sizes)
        report["elapsed_s"] = round(time.perf_counter() - t0, 2)
        return report

    # Allocate `ring_layers` distinct BAGEL-7B-MoT layers (~444 MiB/layer -> 1.78 GiB for 4 layers,
    # ~45x larger than A100's 40 MB L2 cache so HBM2e bandwidth contention is faithful).
    d_model = 3584
    qkv_dim = 3584 + 2 * 512  # 28 Q heads + 4 KV heads * 128
    ffn_dim = 18944

    def _alloc_layers(n_layers: int) -> list[tuple[Any, Any, Any, Any]]:
        out = []
        for _ in range(n_layers):
            out.append(
                (
                    torch.randn((qkv_dim, d_model), dtype=torch.bfloat16, device=dev) * 0.02,
                    torch.randn((d_model, d_model), dtype=torch.bfloat16, device=dev) * 0.02,
                    torch.randn((2 * ffn_dim, d_model), dtype=torch.bfloat16, device=dev) * 0.02,
                    torch.randn((d_model, ffn_dim), dtype=torch.bfloat16, device=dev) * 0.02,
                )
            )
        return out

    dit_weights = _alloc_layers(ring_layers)
    ar_weights = _alloc_layers(ring_layers)
    x_dit = torch.randn((dit_tokens, d_model), dtype=torch.bfloat16, device=dev)
    x_ar_by_b = {int(b): torch.randn((int(b), d_model), dtype=torch.bfloat16, device=dev) for b in batch_sizes}
    ring_bytes_per_expert = ring_layers * (qkv_dim * d_model + d_model * d_model + 2 * ffn_dim * d_model + d_model * ffn_dim) * 2
    scale_to_28 = 28.0 / float(ring_layers)

    def _time_stream_ms(fn: Any, stream_obj: Any | None) -> float:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        target_stream = stream_obj if stream_obj is not None else torch.cuda.current_stream(dev)
        with torch.cuda.stream(target_stream):
            cur = torch.cuda.current_stream(dev)
            for _ in range(warmup):
                fn()
            cur.synchronize()
            samples: list[float] = []
            for _ in range(iters):
                ev0.record(cur)
                fn()
                ev1.record(cur)
                ev1.synchronize()
                samples.append(float(ev0.elapsed_time(ev1)))
        return float(np.median(samples))

    with torch.inference_mode():
        dit_solo_ring_ms = _time_stream_ms(lambda: _run_bagel_block_ring(x_dit, dit_weights), None)
        ar_solo_ring_ms = {
            int(b): _time_stream_ms(lambda bb=int(b): _run_bagel_block_ring(x_ar_by_b[bb], ar_weights), None)
            for b in batch_sizes
        }

    report["ring_weight_mib_per_expert"] = round(ring_bytes_per_expert / (1024**2), 1)
    report["solo_full_gpu"] = {
        "total_sm_count": total_sm,
        "dit_solo_ms_per_layer": round(dit_solo_ring_ms / float(ring_layers), 3),
        "dit_solo_28l_step_ms": round(dit_solo_ring_ms * scale_to_28, 2),
        "gpu_kernel_ar_solo_28l_ms_by_b": {str(int(b)): round(ar_solo_ring_ms[int(b)] * scale_to_28, 3) for b in batch_sizes},
    }

    partitions_out: list[dict[str, Any]] = []
    bar_a = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)
    bar_b = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)
    ver_a = torch.randn((256, 256), dtype=torch.bfloat16, device=dev)
    ver_b = torch.randn((256, 256), dtype=torch.bfloat16, device=dev)
    ver_ref = torch.matmul(ver_a, ver_b)

    for req_dit_sm, req_ar_sm in sm_splits:
        pair: _StandaloneGreenCtxPair | None = None
        try:
            pair = rt.create_pair(device_idx, dit_sm=req_dit_sm, ar_sm=req_ar_sm, split_flags=0)
        except Exception as exc:
            partitions_out.append(
                {
                    "requested_dit_sm": int(req_dit_sm),
                    "requested_ar_sm": int(req_ar_sm),
                    "initialized": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        try:
            with torch.inference_mode():
                # Quick numerical parity check on both complementary Green Context streams
                with torch.cuda.stream(pair.dit_stream):
                    out_dit = torch.matmul(ver_a, ver_b)
                with torch.cuda.stream(pair.ar_stream):
                    out_ar = torch.matmul(ver_a, ver_b)
                pair.sync("both")
                dit_stream_exact = bool(torch.equal(out_dit, ver_ref))
                ar_stream_exact = bool(torch.equal(out_ar, ver_ref))
                del out_dit, out_ar

                dit_iso_ms = _time_stream_ms(lambda: _run_bagel_block_ring(x_dit, dit_weights), pair.dit_stream)
                ar_iso_by_b = {
                    int(b): _time_stream_ms(
                        lambda bb=int(b): _run_bagel_block_ring(x_ar_by_b[bb], ar_weights),
                        pair.ar_stream,
                    )
                    for b in batch_sizes
                }

                curve_rows: list[dict[str, Any]] = []
                default_s = torch.cuda.default_stream(dev)
                for b in batch_sizes:
                    bi = int(b)
                    ar_iso_b = max(0.05, float(ar_iso_by_b[bi]))
                    ar_timed_reps = max(1, int(math.floor(0.75 * dit_iso_ms / ar_iso_b)))
                    ar_total_reps = max(ar_timed_reps + 1, int(math.ceil(1.35 * dit_iso_ms / ar_iso_b)))
                    ar_tail_reps = max(1, ar_total_reps - ar_timed_reps)

                    dit_ev0 = torch.cuda.Event(enable_timing=True)
                    dit_ev1 = torch.cuda.Event(enable_timing=True)
                    ar_ev0 = torch.cuda.Event(enable_timing=True)
                    ar_ev1 = torch.cuda.Event(enable_timing=True)
                    start_ev = torch.cuda.Event()

                    for _ in range(warmup):
                        with torch.cuda.stream(pair.dit_stream):
                            _run_bagel_block_ring(x_dit, dit_weights)
                        with torch.cuda.stream(pair.ar_stream):
                            for _ in range(min(4, ar_total_reps)):
                                _run_bagel_block_ring(x_ar_by_b[bi], ar_weights)
                    pair.sync("both")

                    dit_conc_samples: list[float] = []
                    ar_conc_samples: list[float] = []
                    for _ in range(iters):
                        with torch.cuda.stream(default_s):
                            _ = torch.matmul(bar_a, bar_b)
                            start_ev.record(default_s)
                        pair.dit_stream.wait_event(start_ev)
                        pair.ar_stream.wait_event(start_ev)

                        with torch.cuda.stream(pair.dit_stream):
                            dit_ev0.record(pair.dit_stream)
                            _run_bagel_block_ring(x_dit, dit_weights)
                            dit_ev1.record(pair.dit_stream)
                        with torch.cuda.stream(pair.ar_stream):
                            ar_ev0.record(pair.ar_stream)
                            for _ in range(ar_timed_reps):
                                _run_bagel_block_ring(x_ar_by_b[bi], ar_weights)
                            ar_ev1.record(pair.ar_stream)
                            for _ in range(ar_tail_reps):
                                _run_bagel_block_ring(x_ar_by_b[bi], ar_weights)

                        pair.sync("both")
                        dit_conc_samples.append(float(dit_ev0.elapsed_time(dit_ev1)))
                        ar_conc_samples.append(float(ar_ev0.elapsed_time(ar_ev1)) / float(ar_timed_reps))

                    dit_conc_ms = float(np.median(dit_conc_samples))
                    ar_conc_ms = float(np.median(ar_conc_samples))
                    phys = compute_green_ctx_physics_metrics(
                        gpu_kernel_ar_solo_ms=ar_solo_ring_ms[bi] * scale_to_28,
                        gpu_kernel_ar_iso_green_ms=ar_iso_by_b[bi] * scale_to_28,
                        gpu_kernel_ar_concurrent_ms=ar_conc_ms * scale_to_28,
                        dit_solo_ms_per_layer=dit_solo_ring_ms / float(ring_layers),
                        dit_iso_green_ms_per_layer=dit_iso_ms / float(ring_layers),
                        dit_concurrent_ms_per_layer=dit_conc_ms / float(ring_layers),
                        baseline_eager_tpot_ms=baseline_eager_tpot_ms,
                        slo_k15_ms=slo_k15_ms,
                        slo_k20_ms=slo_k20_ms,
                        interactive_sla_ms=interactive_sla_ms,
                    )
                    curve_rows.append(
                        {
                            "batch_size": bi,
                            "ar_timed_reps_per_dit": int(ar_timed_reps),
                            "ar_total_reps_per_dit": int(ar_total_reps),
                            **phys,
                        }
                    )

                partitions_out.append(
                    {
                        "initialized": True,
                        "requested_dit_sm": int(req_dit_sm),
                        "requested_ar_sm": int(req_ar_sm),
                        "total_sm_count": pair.total_sm_count,
                        "dit_sm_count": pair.dit_sm_count,
                        "ar_sm_count": pair.ar_sm_count,
                        "dit_stream_exact": dit_stream_exact,
                        "ar_stream_exact": ar_stream_exact,
                        "curve": curve_rows,
                    }
                )
        finally:
            if pair is not None:
                pair.close()

    dit_weights.clear()
    ar_weights.clear()
    x_ar_by_b.clear()
    del x_dit, bar_a, bar_b, ver_a, ver_b, ver_ref
    gc.collect()
    torch.cuda.empty_cache()

    report["status"] = "ok" if any(p.get("initialized") for p in partitions_out) else "failed"
    report["partitions"] = partitions_out
    report["sm_pareto_summary"] = summarize_sm_pareto_curve(partitions_out, batch_sizes=batch_sizes)
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return report


def run_synthetic_sm_pareto_probe(
    *,
    sm_splits_raw: str = DEFAULT_SM_SPLITS,
    batch_sizes: Sequence[int] = (1, 2, 4),
    total_sm_count: int = 108,
    baseline_eager_tpot_ms: float = DEFAULT_BASELINE_EAGER_TPOT_MS,
    slo_k15_ms: float = DEFAULT_SLO_K15_MS,
    slo_k20_ms: float = DEFAULT_SLO_K20_MS,
    interactive_sla_ms: float = DEFAULT_INTERACTIVE_SLA_MS,
) -> dict[str, Any]:
    """Deterministic pure-Python synthetic SM Pareto sweep for CPU unit tests & CI (zero CUDA)."""
    sm_splits = parse_sm_splits(sm_splits_raw, total_sm_count=total_sm_count)
    dit_solo_layer_ms = 7.702
    ar_solo_by_b = {1: 11.18, 2: 10.95, 4: 11.06, 8: 11.45}

    partitions_out: list[dict[str, Any]] = []
    for dit_sm, ar_sm in sm_splits:
        dit_iso_layer = dit_solo_layer_ms * (0.15 + 0.85 * (float(total_sm_count) / float(dit_sm)))
        curve_rows: list[dict[str, Any]] = []
        for b in batch_sizes:
            bi = int(b)
            ar_solo = float(ar_solo_by_b.get(bi, 11.18 + 0.05 * bi))
            # Calibrated analytical model anchored to real A100 92:16 & 88:20 measurements
            ar_sm_slow = 1.0 + 0.34 * ((float(total_sm_count) / float(ar_sm)) - 1.0)
            ar_iso = ar_solo * ar_sm_slow
            hbm_cont = 1.0 + 0.09 + 0.035 * float(max(0, bi - 1))
            ar_conc = ar_iso * hbm_cont
            dit_conc = dit_iso_layer * (1.0 + 0.01 * float(bi))
            phys = compute_green_ctx_physics_metrics(
                gpu_kernel_ar_solo_ms=ar_solo,
                gpu_kernel_ar_iso_green_ms=ar_iso,
                gpu_kernel_ar_concurrent_ms=ar_conc,
                dit_solo_ms_per_layer=dit_solo_layer_ms,
                dit_iso_green_ms_per_layer=dit_iso_layer,
                dit_concurrent_ms_per_layer=dit_conc,
                baseline_eager_tpot_ms=baseline_eager_tpot_ms,
                slo_k15_ms=slo_k15_ms,
                slo_k20_ms=slo_k20_ms,
                interactive_sla_ms=interactive_sla_ms,
            )
            curve_rows.append({"batch_size": bi, **phys})
        partitions_out.append(
            {
                "initialized": True,
                "requested_dit_sm": dit_sm,
                "requested_ar_sm": ar_sm,
                "total_sm_count": total_sm_count,
                "dit_sm_count": dit_sm,
                "ar_sm_count": ar_sm,
                "dit_stream_exact": True,
                "ar_stream_exact": True,
                "curve": curve_rows,
            }
        )

    return {
        "schema": "morphserve.branch2.green_ctx_pareto.v2",
        "mode": "synthetic_cpu",
        "status": "ok",
        "probe": {
            "supported": True,
            "cuda_available": False,
            "device": 0,
            "device_name": "Synthetic A100-PCIE-40GB",
            "total_sm_count": total_sm_count,
            "min_sm_partition_size": 4,
            "sm_alignment": 2,
            "backend": "synthetic_analytical",
            "reason": "synthetic_mode",
        },
        "requested_sm_splits_raw": sm_splits_raw,
        "resolved_sm_splits": [f"{d}:{a}" for d, a in sm_splits],
        "batch_sizes": [int(b) for b in batch_sizes],
        "baseline_eager_tpot_ms": float(baseline_eager_tpot_ms),
        "partitions": partitions_out,
        "sm_pareto_summary": summarize_sm_pareto_curve(partitions_out, batch_sizes=batch_sizes),
        "elapsed_s": 0.0,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "MorphServe Branch 2: CUDA Green Contexts Full SM Pareto Sweep & "
            "Additive Eager Extrapolation Probe"
        )
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument(
        "--sm-splits",
        type=str,
        default=DEFAULT_SM_SPLITS,
        help=f"Comma-separated DiT:AR SM split pairs (default: {DEFAULT_SM_SPLITS})",
    )
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default=DEFAULT_BATCH_SIZES,
        help=f"Comma-separated AR decode batch sizes (default: {DEFAULT_BATCH_SIZES})",
    )
    parser.add_argument(
        "--ring-layers",
        type=int,
        default=4,
        help="Multi-layer weight ring depth (4 => ~1.78 GiB >> 40 MB A100 L2)",
    )
    parser.add_argument(
        "--dit-tokens",
        type=int,
        default=3072,
        help="DiT packed token count (3072 = 3-branch 512x512 CFG)",
    )
    parser.add_argument(
        "--baseline-eager-tpot-ms",
        type=float,
        default=DEFAULT_BASELINE_EAGER_TPOT_MS,
        help="Measured solo BAGEL-7B-MoT eager AR TPOT baseline (ms) for additive Eager model",
    )
    parser.add_argument("--slo-k15-ms", type=float, default=DEFAULT_SLO_K15_MS)
    parser.add_argument("--slo-k20-ms", type=float, default=DEFAULT_SLO_K20_MS)
    parser.add_argument("--interactive-sla-ms", type=float, default=DEFAULT_INTERACTIVE_SLA_MS)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run deterministic analytical CPU mode without CUDA hardware",
    )
    parser.add_argument(
        "--recompute-from-json",
        type=str,
        default="",
        help="Optional existing innov2-probe-report.json to recompute with corrected additive physics",
    )
    parser.add_argument(
        "--output-json",
        "--out",
        dest="output_json",
        type=str,
        default="",
        help="Output JSON report path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    batch_sizes = parse_batch_sizes(args.batch_sizes)

    if args.recompute_from_json:
        src = Path(args.recompute_from_json)
        raw = json.loads(src.read_text(encoding="utf-8"))
        report = recompute_report_physics(
            raw,
            baseline_eager_tpot_ms=args.baseline_eager_tpot_ms,
            slo_k15_ms=args.slo_k15_ms,
            slo_k20_ms=args.slo_k20_ms,
            interactive_sla_ms=args.interactive_sla_ms,
        )
    elif args.synthetic:
        report = run_synthetic_sm_pareto_probe(
            sm_splits_raw=args.sm_splits,
            batch_sizes=batch_sizes,
            baseline_eager_tpot_ms=args.baseline_eager_tpot_ms,
            slo_k15_ms=args.slo_k15_ms,
            slo_k20_ms=args.slo_k20_ms,
            interactive_sla_ms=args.interactive_sla_ms,
        )
    else:
        report = run_green_ctx_sm_pareto_probe(
            device_idx=args.device,
            sm_splits_raw=args.sm_splits,
            batch_sizes=batch_sizes,
            ring_layers=args.ring_layers,
            dit_tokens=args.dit_tokens,
            baseline_eager_tpot_ms=args.baseline_eager_tpot_ms,
            slo_k15_ms=args.slo_k15_ms,
            slo_k20_ms=args.slo_k20_ms,
            interactive_sla_ms=args.interactive_sla_ms,
            warmup=args.warmup,
            iters=args.iters,
        )

    txt = json.dumps(report, indent=2)
    print(txt, flush=True)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(txt + "\n", encoding="utf-8")
    return 0


__all__ = [
    "DEFAULT_BASELINE_EAGER_TPOT_MS",
    "DEFAULT_BATCH_SIZES",
    "DEFAULT_INTERACTIVE_SLA_MS",
    "DEFAULT_SLO_K15_MS",
    "DEFAULT_SLO_K20_MS",
    "DEFAULT_SM_SPLITS",
    "build_arg_parser",
    "compute_green_ctx_physics_metrics",
    "main",
    "parse_batch_sizes",
    "parse_sm_splits",
    "recompute_report_physics",
    "run_green_ctx_sm_pareto_probe",
    "run_synthetic_sm_pareto_probe",
    "summarize_sm_pareto_curve",
]


if __name__ == "__main__":
    raise SystemExit(main())
