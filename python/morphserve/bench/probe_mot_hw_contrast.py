"""One-command hardware-agnostic OSDI '27 Motivation Hardware Contrast Probe.

Measures and packages into a single JSON (`schema: "morphserve.motivation.hw_contrast.v1"`)
the key hardware & temporal granularity contrasts between PCIe A100-40GB and NVLink A800-80GB:

  1. GPU / topology metadata (`device_name`, `gpu_count`, `hbm_gib`, `interconnect_type`,
     `is_nvlink`, `sm_count`, `numa_nodes`, `half_groups`, driver/CUDA/torch versions).
  2. Bandwidth contrast:
       - Reuses `morphserve.router.topology.probe_live_topology` (the same live primitive
         used by `calibrate_hw_profile.py`) for full `N x N` CUDA P2P matrix & link caps,
       - Lightweight 2-rank NCCL P2P verification (`0->1`, and `0->4` on 8-GPU nodes),
       - Solo pinned H2D vs concurrent 4-way pinned H2D contention benchmark,
       - Supports `--skip-multi-gpu` for 1-GPU smoke runs and `--dry-run` / `--synthetic`.
  3. Temporal granularity contrast on `BAGEL-7B-MoT`:
       - `512x512` and `1024x1024` full 3-way CFG DiT step latency + per-layer median & CV,
       - Eager AR TPOT (`B=1`, `2x` SLO) vs CUDA-Graph AR TPOT (`B=1`, `2x` SLO),
       - Exact step-to-SLO (`step_ms / ar_slo_ms`) and layer-to-SLO ratios + Eq. (3) feasibility.

Usage:
  # One-command run on 8xA800-80GB NVLink (host 17501) or 8xA100-40GB PCIe:
  python3 -m morphserve.bench.probe_mot_hw_contrast \\
    --model-dir "${BAGEL_DIR}" \\
    --output-json "${OUT_DIR}/mot-hw-contrast.json"

  # 1-GPU smoke (skips multi-GPU P2P & 4-way H2D):
  python3 -m morphserve.bench.probe_mot_hw_contrast \\
    --model-dir "${BAGEL_DIR}" --skip-multi-gpu --output-json "${OUT_DIR}/mot-hw-contrast-1g.json"

  # Offline dry-run (zero GPU / zero torch import):
  python3 -m morphserve.bench.probe_mot_hw_contrast --dry-run --output-json /tmp/hw_contrast_dry.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import threading
import time
from typing import Any, Sequence

from morphserve.bench.probe_m4_cudagraph_sensitivity import (
    DEFAULT_CTX_LEN,
    DEFAULT_CUDAGRAPH_GUARD_MS,
    DEFAULT_INTERACTIVE_SLA_MS,
    DEFAULT_NUM_LAYERS,
    evaluate_dual_slo_regimes,
    evaluate_eq3_feasibility,
    parse_csv_ints,
)

SCHEMA_VERSION = "morphserve.motivation.hw_contrast.v1"

MIB = 1024**2
GIB = 1024**3

DEFAULT_MODEL_DIR = os.environ.get(
    "MORPHSERVE_BAGEL_MODEL_DIR",
    "/shared/data/MORPHSERVE/models/BAGEL-7B-MoT",
)
DEFAULT_RESOLUTIONS = "512,1024"
DEFAULT_P2P_MIB = 256
DEFAULT_H2D_MIB = 512
DEFAULT_DIT_STEPS_512 = 4  # yields 3 full denoising steps (84 layers) on BAGEL scheduler
DEFAULT_DIT_STEPS_1024 = 3  # yields 2 full denoising steps (56 layers) on BAGEL scheduler
BAGEL_GEN_EXPERT_GIB = 12.208

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_NVLINK_RE = re.compile(r"\bNV(\d+)\b")


# ==================== Pure-Python Helpers (Zero Torch Import for Unit Tests) ====================


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    pos = (max(0.0, min(100.0, float(q))) / 100.0) * float(len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - float(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _mean_std_cv(values: Sequence[float]) -> tuple[float, float, float]:
    """Return `(mean, sample_std, cv)` cleanly for any non-empty numeric sequence."""
    vals = [float(v) for v in values]
    if not vals:
        return 0.0, 0.0, 0.0
    mean_v = sum(vals) / float(len(vals))
    if len(vals) < 2:
        return mean_v, 0.0, 0.0
    var_v = sum((x - mean_v) ** 2 for x in vals) / float(len(vals) - 1)
    std_v = math.sqrt(max(0.0, var_v))
    cv_v = (std_v / mean_v) if mean_v > 0.0 else 0.0
    return mean_v, std_v, cv_v


def parse_interconnect_from_topo_text(
    topo_stdout: str,
    *,
    p2p_median_gbps: float = 0.0,
    gpu_count: int = 1,
) -> dict[str, Any]:
    """Infer GPU interconnect class (`NVLink (NV8)`, `PCIe (PHB)`, `single_gpu`, etc.) from `nvidia-smi topo -m`."""
    if int(gpu_count) <= 1:
        return {
            "interconnect_type": "single_gpu",
            "is_nvlink": False,
            "nvlink_bond_width": 0,
            "pcie_tiers_observed": [],
            "detection_source": "single_gpu",
        }

    cleaned = _ANSI_RE.sub("", str(topo_stdout or ""))
    matrix_lines = [ln for ln in cleaned.splitlines() if re.match(r"^\s*GPU\d+\s+", ln)]
    matrix_blob = "\n".join(matrix_lines)

    nv_matches = [int(m.group(1)) for m in _NVLINK_RE.finditer(matrix_blob)]
    if nv_matches:
        bond = max(nv_matches)
        return {
            "interconnect_type": f"NVLink (NV{bond})",
            "is_nvlink": True,
            "nvlink_bond_width": bond,
            "pcie_tiers_observed": [],
            "detection_source": "nvidia_smi_topo",
        }

    pcie_tokens: list[str] = []
    for tok in ("PIX", "PXB", "PHB", "NODE", "SYS"):
        if re.search(rf"\b{tok}\b", matrix_blob):
            pcie_tokens.append(tok)

    if float(p2p_median_gbps) >= 40.0:
        return {
            "interconnect_type": "NVLink (inferred_from_p2p_bw)",
            "is_nvlink": True,
            "nvlink_bond_width": 0,
            "pcie_tiers_observed": pcie_tokens,
            "detection_source": "p2p_bandwidth_threshold",
        }

    if pcie_tokens:
        primary = pcie_tokens[0] if len(pcie_tokens) == 1 else "/".join(pcie_tokens)
        return {
            "interconnect_type": f"PCIe ({primary})",
            "is_nvlink": False,
            "nvlink_bond_width": 0,
            "pcie_tiers_observed": pcie_tokens,
            "detection_source": "nvidia_smi_topo",
        }

    return {
        "interconnect_type": "unknown",
        "is_nvlink": False,
        "nvlink_bond_width": 0,
        "pcie_tiers_observed": [],
        "detection_source": "fallback",
    }


def compute_bandwidth_contrast_metrics(
    *,
    solo_h2d_gbps: float,
    concurrent_4way_h2d_per_gpu_gbps: float | None = None,
    concurrent_4way_h2d_agg_gbps: float | None = None,
    concurrent_h2d_gpus: Sequence[int] = (),
    p2p_0_1_gbps: float | None = None,
    p2p_intra_half_median_gbps: float | None = None,
    p2p_cross_half_median_gbps: float | None = None,
    intra_half_p2p_cap_gbps: float | None = None,
    cross_half_p2p_cap_gbps: float | None = None,
    p2p_bw_matrix_gbps: list[list[float]] | None = None,
    nccl_p2p: dict[str, Any] | None = None,
    multi_gpu_skipped: bool = False,
) -> dict[str, Any]:
    """Assemble standardized bandwidth contrast summary, contention ratios, and expert reload estimates."""
    solo = float(solo_h2d_gbps)
    c4_per = float(concurrent_4way_h2d_per_gpu_gbps) if concurrent_4way_h2d_per_gpu_gbps is not None else None
    c4_agg = float(concurrent_4way_h2d_agg_gbps) if concurrent_4way_h2d_agg_gbps is not None else None
    p2p_intra = float(p2p_intra_half_median_gbps) if p2p_intra_half_median_gbps is not None else None
    p2p_cross = float(p2p_cross_half_median_gbps) if p2p_cross_half_median_gbps is not None else None

    h2d_drop_x = round(solo / max(c4_per, 1e-6), 3) if (c4_per is not None and c4_per > 0.0) else None
    p2p_vs_solo_x = round(p2p_intra / max(solo, 1e-6), 3) if (p2p_intra is not None and solo > 0.0) else None
    p2p_vs_4way_x = round(p2p_intra / max(c4_per, 1e-6), 3) if (p2p_intra is not None and c4_per is not None and c4_per > 0.0) else None

    expert_bytes = BAGEL_GEN_EXPERT_GIB * GIB

    def _xfer_ms(bw_gbps: float | None) -> float | None:
        if bw_gbps is None or bw_gbps <= 0.0:
            return None
        return round(((expert_bytes / 1e9) / bw_gbps) * 1000.0, 2)

    return {
        "multi_gpu_skipped": bool(multi_gpu_skipped),
        "solo_h2d_gbps": round(solo, 3),
        "concurrent_h2d_gpus": [int(g) for g in concurrent_h2d_gpus],
        "concurrent_4way_h2d_per_gpu_gbps": round(c4_per, 3) if c4_per is not None else None,
        "concurrent_4way_h2d_agg_gbps": round(c4_agg, 3) if c4_agg is not None else None,
        "h2d_contention_drop_x": h2d_drop_x,
        "p2p_0_1_gbps": round(float(p2p_0_1_gbps), 3) if p2p_0_1_gbps is not None else None,
        "p2p_intra_half_median_gbps": round(p2p_intra, 3) if p2p_intra is not None else None,
        "p2p_cross_half_median_gbps": round(p2p_cross, 3) if p2p_cross is not None else None,
        "intra_half_p2p_cap_gbps": round(float(intra_half_p2p_cap_gbps), 3) if intra_half_p2p_cap_gbps is not None else None,
        "cross_half_p2p_cap_gbps": round(float(cross_half_p2p_cap_gbps), 3) if cross_half_p2p_cap_gbps is not None else None,
        "p2p_vs_solo_h2d_ratio_x": p2p_vs_solo_x,
        "p2p_vs_4way_h2d_ratio_x": p2p_vs_4way_x,
        "nccl_p2p": nccl_p2p if nccl_p2p is not None else {"status": "skipped", "pairs": {}},
        "bagel_gen_expert_transfer_est_ms": {
            "expert_gib": BAGEL_GEN_EXPERT_GIB,
            "solo_h2d_ms": _xfer_ms(solo),
            "concurrent_4way_h2d_ms": _xfer_ms(c4_per),
            "p2p_intra_half_ms": _xfer_ms(p2p_intra),
            "p2p_cross_half_ms": _xfer_ms(p2p_cross),
        },
        "p2p_bw_matrix_gbps": p2p_bw_matrix_gbps if p2p_bw_matrix_gbps is not None else [],
    }


def compute_temporal_contrast_summary(
    *,
    eager_ar_stats: dict[str, Any],
    cudagraph_ar_stats: dict[str, Any],
    dit_layer_samples_by_res: dict[int, Sequence[float]],
    dit_wall_ms_by_res: dict[int, float] | None = None,
    num_layers: int = DEFAULT_NUM_LAYERS,
    interactive_sla_ms: float = DEFAULT_INTERACTIVE_SLA_MS,
    guard_ms: float = DEFAULT_CUDAGRAPH_GUARD_MS,
) -> dict[str, Any]:
    """Compute exact DiT-vs-AR temporal granularity ratios, per-layer median/CV, and Eq. (3) feasibility."""
    n_layers = max(1, int(num_layers))
    eager_p50 = float(eager_ar_stats["p50_ms"])
    cg_p50 = float(cudagraph_ar_stats["p50_ms"])
    eager_2x_slo = round(2.0 * eager_p50, 3)
    cg_2x_slo = round(2.0 * cg_p50, 3)

    ar_block = {
        "batch_size": 1,
        "eager_ar_tpot": {
            "p50_ms": round(eager_p50, 3),
            "p95_ms": round(float(eager_ar_stats.get("p95_ms", eager_p50)), 3),
            "mean_ms": round(float(eager_ar_stats.get("mean_ms", eager_p50)), 3),
            "slo_2x_ms": eager_2x_slo,
        },
        "cudagraph_ar_tpot": {
            "p50_ms": round(cg_p50, 3),
            "p95_ms": round(float(cudagraph_ar_stats.get("p95_ms", cg_p50)), 3),
            "p99_ms": round(float(cudagraph_ar_stats.get("p99_ms", cg_p50)), 3),
            "mean_ms": round(float(cudagraph_ar_stats.get("mean_ms", cg_p50)), 3),
            "capture_backend": str(cudagraph_ar_stats.get("capture_backend", "unknown")),
            "slo_2x_ms": cg_2x_slo,
        },
        "interactive_sla_ms": round(float(interactive_sla_ms), 3),
        "python_dispatch_tax_ms": round(eager_p50 - cg_p50, 3),
        "cudagraph_speedup_vs_eager_x": round(eager_p50 / max(cg_p50, 1e-6), 3),
    }

    dit_by_res: dict[str, Any] = {}
    step_to_slo_ratios: dict[str, dict[str, float]] = {}

    for res in sorted(int(r) for r in dit_layer_samples_by_res):
        raw_layers = [float(x) for x in dit_layer_samples_by_res[res]]
        if not raw_layers:
            continue
        lay_med = _percentile(raw_layers, 50.0)
        lay_p95 = _percentile(raw_layers, 95.0)
        lay_mean, lay_std, lay_cv = _mean_std_cv(raw_layers)

        num_steps = len(raw_layers) // n_layers
        if num_steps >= 1:
            step_samples = [
                round(sum(raw_layers[s * n_layers : (s + 1) * n_layers]), 3)
                for s in range(num_steps)
            ]
            step_med = _percentile(step_samples, 50.0)
            step_mean, step_std, step_cv = _mean_std_cv(step_samples)
        else:
            step_samples = [round(lay_med * float(n_layers), 3)]
            step_med = step_samples[0]
            step_mean, step_std, step_cv = step_med, 0.0, 0.0

        wall_ms = float((dit_wall_ms_by_res or {}).get(res, sum(step_samples)))
        wall_per_step = wall_ms / float(max(1, num_steps))

        r_step_eager = round(step_med / max(eager_2x_slo, 1e-6), 3)
        r_step_cg = round(step_med / max(cg_2x_slo, 1e-6), 3)
        r_step_50 = round(step_med / max(float(interactive_sla_ms), 1e-6), 3)
        r_lay_eager = round(lay_med / max(eager_2x_slo, 1e-6), 4)
        r_lay_cg = round(lay_med / max(cg_2x_slo, 1e-6), 4)
        r_lay_50 = round(lay_med / max(float(interactive_sla_ms), 1e-6), 4)

        ratios = {
            "step_to_eager_2x_slo_ratio": r_step_eager,
            "step_to_cudagraph_2x_slo_ratio": r_step_cg,
            "step_to_interactive_50ms_slo_ratio": r_step_50,
            "layer_to_eager_2x_slo_ratio": r_lay_eager,
            "layer_to_cudagraph_2x_slo_ratio": r_lay_cg,
            "layer_to_interactive_50ms_slo_ratio": r_lay_50,
        }

        eq3_cg = evaluate_dual_slo_regimes(
            t0_cudagraph_ms=cg_p50,
            t_lay_ms=lay_med,
            interactive_sla_ms=interactive_sla_ms,
            guard_ms=guard_ms,
            num_layers=n_layers,
        )
        eq3_eager_2x = evaluate_eq3_feasibility(
            regime_name="eager_2x_t0",
            d_ar_ms=eager_2x_slo,
            t_ar_ms=eager_p50,
            t_lay_ms=lay_med,
            t_grd_ms=guard_ms,
            num_layers=n_layers,
        ).to_dict()

        key = f"{res}x{res}"
        dit_by_res[key] = {
            "resolution": key,
            "height": res,
            "width": res,
            "cfg_branches": 3,
            "num_layers": n_layers,
            "num_layer_samples": len(raw_layers),
            "num_steps_measured": int(max(1, num_steps)),
            "step_median_ms": round(step_med, 3),
            "step_mean_ms": round(step_mean, 3),
            "step_std_ms": round(step_std, 3),
            "step_cv": round(step_cv, 5),
            "step_ms_samples": step_samples,
            "solo_wall_ms": round(wall_ms, 2),
            "wall_per_step_ms": round(wall_per_step, 3),
            "layer_median_ms": round(lay_med, 3),
            "layer_mean_ms": round(lay_mean, 3),
            "layer_std_ms": round(lay_std, 3),
            "layer_p95_ms": round(lay_p95, 3),
            "layer_cv": round(lay_cv, 5),
            "layer_cv_pct": round(lay_cv * 100.0, 2),
            "ratios": ratios,
            "eq3_feasibility": {
                **eq3_cg,
                "eager_2x_t0": eq3_eager_2x,
            },
        }
        step_to_slo_ratios[key] = ratios

    return {
        "ar_tpot_b1": ar_block,
        "dit_3way_cfg_by_resolution": dit_by_res,
        "step_to_slo_ratios": step_to_slo_ratios,
    }


def run_dry_run_hw_contrast(
    *,
    model_dir: str = DEFAULT_MODEL_DIR,
    resolutions: Sequence[int] = (512, 1024),
    ctx_len: int = DEFAULT_CTX_LEN,
    skip_multi_gpu: bool = False,
    synthetic_hw: str = "a800_nvlink",
    interactive_sla_ms: float = DEFAULT_INTERACTIVE_SLA_MS,
    guard_ms: float = DEFAULT_CUDAGRAPH_GUARD_MS,
) -> dict[str, Any]:
    """Deterministic zero-CUDA `--dry-run` / `--synthetic` probe for unit tests & offline pipeline checks."""
    is_a800 = str(synthetic_hw).lower() == "a800_nvlink"
    gpu_count = 1 if skip_multi_gpu else 8

    if is_a800:
        device_name = "Synthetic NVIDIA A800-SXM4-80GB"
        hbm_gib = 79.15
        topo_txt = (
            "GPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\n"
            "GPU0\t X \tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\n"
            "GPU1\tNV8\t X \tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\n"
        )
        solo_h2d = 24.8
        c4_h2d_per = 12.1
        c4_h2d_agg = 48.4
        p2p_intra = 165.0
        p2p_cross = 162.0
        eager_ar = {"p50_ms": 48.2, "p95_ms": 49.8, "mean_ms": 48.4}
        cg_ar = {"p50_ms": 11.4, "p95_ms": 11.8, "p99_ms": 12.1, "mean_ms": 11.45, "capture_backend": "synthetic_analytical"}
        lay_base = {512: 7.95, 1024: 31.6}
    else:
        device_name = "Synthetic NVIDIA A100-PCIE-40GB"
        hbm_gib = 39.49
        topo_txt = (
            "GPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\n"
            "GPU0\t X \tPHB\tPHB\tPHB\tPHB\tPHB\tPHB\tPHB\n"
            "GPU1\tPHB\t X \tPHB\tPHB\tPHB\tPHB\tPHB\tPHB\n"
        )
        # Grounded in real A100 measurements (`topo-8gpu-report.json` + `branch3_m4_cudagraph_sensitivity.json`).
        solo_h2d = 8.75
        c4_h2d_per = 2.58
        c4_h2d_agg = 10.31
        p2p_intra = 9.55
        p2p_cross = 9.55
        eager_ar = {"p50_ms": 51.995, "p95_ms": 53.289, "mean_ms": 52.1}
        cg_ar = {"p50_ms": 14.31, "p95_ms": 16.792, "p99_ms": 16.794, "mean_ms": 14.52, "capture_backend": "synthetic_analytical"}
        lay_base = {512: 10.279, 1024: 41.035}

    interconnect = parse_interconnect_from_topo_text(
        topo_txt if not skip_multi_gpu else "",
        p2p_median_gbps=0.0 if skip_multi_gpu else p2p_intra,
        gpu_count=gpu_count,
    )

    p2p_mat: list[list[float]] = []
    half_groups: list[dict[str, Any]] = []
    if not skip_multi_gpu:
        for i in range(gpu_count):
            row: list[float] = []
            for j in range(gpu_count):
                if i == j:
                    row.append(0.0)
                else:
                    row.append(p2p_intra if (i // 4) == (j // 4) else p2p_cross)
            p2p_mat.append(row)
        half_groups = [
            {"group_id": 0, "numa_node": 0, "gpu_ids": [0, 1, 2, 3], "solo_h2d_gbps": solo_h2d, "aggregate_h2d_gbps": c4_h2d_agg},
            {"group_id": 1, "numa_node": 1, "gpu_ids": [4, 5, 6, 7], "solo_h2d_gbps": solo_h2d, "aggregate_h2d_gbps": c4_h2d_agg},
        ]
    else:
        half_groups = [
            {"group_id": 0, "numa_node": 0, "gpu_ids": [0], "solo_h2d_gbps": solo_h2d, "aggregate_h2d_gbps": solo_h2d},
        ]

    bw = compute_bandwidth_contrast_metrics(
        solo_h2d_gbps=solo_h2d,
        concurrent_4way_h2d_per_gpu_gbps=None if skip_multi_gpu else c4_h2d_per,
        concurrent_4way_h2d_agg_gbps=None if skip_multi_gpu else c4_h2d_agg,
        concurrent_h2d_gpus=() if skip_multi_gpu else (0, 1, 2, 3),
        p2p_0_1_gbps=None if skip_multi_gpu else p2p_intra,
        p2p_intra_half_median_gbps=None if skip_multi_gpu else p2p_intra,
        p2p_cross_half_median_gbps=None if skip_multi_gpu else p2p_cross,
        intra_half_p2p_cap_gbps=None if skip_multi_gpu else (p2p_intra * 4.0 if is_a800 else 19.67),
        cross_half_p2p_cap_gbps=None if skip_multi_gpu else (p2p_cross * 4.0 if is_a800 else 9.98),
        p2p_bw_matrix_gbps=p2p_mat,
        nccl_p2p=(
            {"status": "skipped", "pairs": {}}
            if skip_multi_gpu
            else {
                "status": "synthetic",
                "pairs": {
                    "0->1": {"gbps_p50": round(p2p_intra * 1.04, 2)},
                    "0->4": {"gbps_p50": round(p2p_cross * 1.04, 2)},
                },
            }
        ),
        multi_gpu_skipped=skip_multi_gpu,
    )

    dit_samples: dict[int, list[float]] = {}
    dit_walls: dict[int, float] = {}
    for r in resolutions:
        ri = int(r)
        base_l = lay_base.get(ri, lay_base[512] * ((float(ri) / 512.0) ** 2))
        n_steps = 3 if ri <= 512 else 2
        # Realistic deterministic ~1% layer-to-layer jitter across 28 uniform MoT layers.
        samples = [
            round(base_l * (1.0 + 0.008 * math.sin(0.7 * (s * DEFAULT_NUM_LAYERS + l))), 4)
            for s in range(n_steps)
            for l in range(DEFAULT_NUM_LAYERS)
        ]
        dit_samples[ri] = samples
        dit_walls[ri] = round(sum(samples), 2)

    temporal = compute_temporal_contrast_summary(
        eager_ar_stats=eager_ar,
        cudagraph_ar_stats=cg_ar,
        dit_layer_samples_by_res=dit_samples,
        dit_wall_ms_by_res=dit_walls,
        num_layers=DEFAULT_NUM_LAYERS,
        interactive_sla_ms=interactive_sla_ms,
        guard_ms=guard_ms,
    )

    return {
        "schema": SCHEMA_VERSION,
        "mode": "dry_run_synthetic",
        "status": "ok",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(model_dir),
        "config": {
            "resolutions": [int(r) for r in resolutions],
            "ctx_len": int(ctx_len),
            "skip_multi_gpu": bool(skip_multi_gpu),
            "synthetic_hw": str(synthetic_hw),
        },
        "gpu_topology_metadata": {
            "device_name": device_name,
            "gpu_count": gpu_count,
            "hbm_gib": hbm_gib,
            "usable_hbm_gib": hbm_gib,
            "sm_count": 108,
            "compute_capability": "8.0",
            "interconnect_type": interconnect["interconnect_type"],
            "is_nvlink": interconnect["is_nvlink"],
            "nvlink_bond_width": interconnect["nvlink_bond_width"],
            "numa_nodes": len(half_groups),
            "half_groups": half_groups,
            "driver_version": "synthetic",
            "cuda_version": "synthetic",
            "torch_version": "synthetic",
            "nvidia_smi_topo_raw": topo_txt if not skip_multi_gpu else "",
        },
        "bandwidth_contrast": bw,
        "temporal_granularity_contrast": temporal,
        "elapsed_s": 0.0,
    }


# ==================== Live GPU Measurement Primitives (Lazy Torch Imports) ====================


def _find_free_tcp_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _run_cmd_stdout(cmd: Sequence[str], timeout_s: float = 10.0) -> str:
    try:
        return subprocess.check_output(list(cmd), text=True, stderr=subprocess.DEVNULL, timeout=timeout_s)
    except Exception:
        return ""


def _measure_solo_h2d_gbps(device_idx: int, *, size_mib: int = DEFAULT_H2D_MIB, iters: int = 4) -> float:
    """Measure solo pinned-host-to-device DMA bandwidth on `device_idx` in GB/s."""
    import torch

    nbytes = max(16, int(size_mib)) * MIB
    torch.cuda.set_device(device_idx)
    device = torch.device(f"cuda:{device_idx}")
    src = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
    src.fill_(7)
    dst = torch.empty((nbytes,), dtype=torch.uint8, device=device)
    try:
        dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize(device)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(max(1, int(iters))):
            dst.copy_(src, non_blocking=True)
        ev1.record()
        torch.cuda.synchronize(device)
        elapsed_s = max(float(ev0.elapsed_time(ev1)) / 1000.0, 1e-6)
        return round((float(iters) * float(nbytes) / 1e9) / elapsed_s, 3)
    finally:
        del dst, src
        gc.collect()
        torch.cuda.empty_cache()


def _measure_concurrent_h2d_gbps(
    gpu_ids: Sequence[int],
    *,
    size_mib: int = DEFAULT_H2D_MIB,
    iters: int = 4,
) -> tuple[float, float]:
    """Measure simultaneous multi-GPU pinned H2D bandwidth across `gpu_ids`; returns `(per_gpu_gbps, agg_gbps)`."""
    import torch

    gids = [int(g) for g in gpu_ids]
    if len(gids) < 2:
        bw = _measure_solo_h2d_gbps(gids[0] if gids else 0, size_mib=size_mib, iters=iters)
        return bw, bw

    nbytes = max(16, int(size_mib)) * MIB
    barrier = threading.Barrier(len(gids))
    per_gpu_bw: list[float] = [0.0] * len(gids)
    errors: list[BaseException] = []

    def _worker(slot: int, gid: int) -> None:
        src = dst = None
        try:
            torch.cuda.set_device(gid)
            dev = torch.device(f"cuda:{gid}")
            stream = torch.cuda.Stream(device=dev)
            src = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
            src.fill_(11 + slot)
            dst = torch.empty((nbytes,), dtype=torch.uint8, device=dev)
            with torch.cuda.stream(stream):
                dst.copy_(src, non_blocking=True)
            stream.synchronize()

            barrier.wait()
            t0 = time.perf_counter()
            with torch.cuda.stream(stream):
                for _ in range(max(1, int(iters))):
                    dst.copy_(src, non_blocking=True)
            stream.synchronize()
            elapsed_s = max(time.perf_counter() - t0, 1e-6)
            per_gpu_bw[slot] = (float(iters) * float(nbytes) / 1e9) / elapsed_s
            barrier.wait()
        except BaseException as exc:
            errors.append(exc)
            try:
                barrier.abort()
            except Exception:
                pass
        finally:
            del dst, src

    threads = [threading.Thread(target=_worker, args=(idx, gid)) for idx, gid in enumerate(gids)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    gc.collect()
    for gid in gids:
        with torch.cuda.device(gid):
            torch.cuda.empty_cache()

    if errors:
        raise errors[0]

    agg = sum(per_gpu_bw)
    per_gpu = agg / float(len(gids))
    return round(per_gpu, 3), round(agg, 3)


def _nccl_p2p_pair_worker(
    rank: int,
    src_gpu: int,
    dst_gpu: int,
    master_port: int,
    size_mib: int,
    iters: int,
    out_queue: Any,
) -> None:
    """Spawned 2-rank NCCL P2P microbenchmark worker (`rank 0 = src_gpu`, `rank 1 = dst_gpu`)."""
    import torch
    import torch.distributed as dist

    gpu_id = src_gpu if rank == 0 else dst_gpu
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=2)
    try:
        nbytes = max(16, int(size_mib)) * MIB
        buf = torch.empty((nbytes,), dtype=torch.uint8, device=device)
        if rank == 0:
            buf.fill_(42)

        # Warmup
        for _ in range(2):
            if rank == 0:
                dist.send(buf, dst=1)
            else:
                dist.recv(buf, src=0)
        torch.cuda.synchronize(device)
        dist.barrier()

        samples_gbps: list[float] = []
        for _ in range(max(1, int(iters))):
            dist.barrier()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            if rank == 0:
                dist.send(buf, dst=1)
            else:
                dist.recv(buf, src=0)
            torch.cuda.synchronize(device)
            elapsed_s = max(time.perf_counter() - t0, 1e-6)
            samples_gbps.append((float(nbytes) / 1e9) / elapsed_s)

        if rank == 1:
            verified = bool(int(buf[0].item()) == 42 and int(buf[-1].item()) == 42)
            out_queue.put({
                "pair": f"{src_gpu}->{dst_gpu}",
                "gbps_p50": round(_percentile(samples_gbps, 50.0), 3),
                "gbps_samples": [round(x, 3) for x in samples_gbps],
                "verified": verified,
            })
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _probe_nccl_p2p_pairs(gpu_count: int, *, size_mib: int = DEFAULT_P2P_MIB, iters: int = 5) -> dict[str, Any]:
    """Run lightweight 2-rank NCCL P2P probes (`0->1`, plus `0->4` when `gpu_count >= 5`)."""
    if gpu_count < 2:
        return {"status": "skipped_single_gpu", "pairs": {}}

    pair_list = [(0, 1)]
    if gpu_count >= 5:
        pair_list.append((0, 4))

    ctx = mp.get_context("spawn")
    pairs_out: dict[str, Any] = {}
    errors: list[str] = []
    for src_g, dst_g in pair_list:
        port = _find_free_tcp_port()
        q = ctx.Queue()
        procs = [
            ctx.Process(target=_nccl_p2p_pair_worker, args=(r, src_g, dst_g, port, size_mib, iters, q))
            for r in (0, 1)
        ]
        try:
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=60)
            failed = [p.exitcode for p in procs if p.exitcode != 0]
            if failed:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                errors.append(f"{src_g}->{dst_g}: exitcodes={failed}")
                continue
            if not q.empty():
                rec = q.get_nowait()
                pairs_out[f"{src_g}->{dst_g}"] = {
                    "gbps_p50": rec["gbps_p50"],
                    "gbps_samples": rec["gbps_samples"],
                    "verified": rec["verified"],
                }
        except Exception as exc:
            errors.append(f"{src_g}->{dst_g}: {type(exc).__name__}: {exc}")
            for p in procs:
                if p.is_alive():
                    p.terminate()

    status = "ok" if (pairs_out and not errors) else ("partial" if pairs_out else f"unavailable: {'; '.join(errors)}")
    return {"status": status, "size_mib": int(size_mib), "pairs": pairs_out, **({"errors": errors} if errors else {})}


def _measure_dit_resolution_layers(
    pipeline: Any,
    *,
    resolution: int,
    dit_steps: int,
    device: Any,
    seed: int,
) -> tuple[list[float], float]:
    """Measure per-layer CUDA event durations for full 3-way CFG BAGEL DiT at `resolution x resolution`."""
    import torch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from morphserve.bench.harness import bagel_prepare_text_ctx
    from morphserve.bench.probe_m4_cudagraph_sensitivity import (
        _hook_bagel_gen_layers,
        _run_dit_denoise_steps,
    )

    prompt = "A serene wooden cabin beside an alpine lake at golden hour, realistic photography."
    main_ctx = bagel_prepare_text_ctx(pipeline, prompt)
    cfg_img_ctx = bagel_prepare_text_ctx(pipeline, prompt)
    cfg_txt_ctx = bagel_prepare_text_ctx(pipeline, "")

    def _make_prep(steps_n: int) -> dict[str, Any]:
        sampling = OmniDiffusionSamplingParams(
            height=int(resolution),
            width=int(resolution),
            num_inference_steps=max(2, int(steps_n)),
            seed=int(seed),
            extra_args={
                "cfg_text_scale": 4.0,
                "cfg_img_scale": 1.5,
                # Force full 3-branch CFG on every step to capture exact worst-case DiT granularity.
                "cfg_interval": [0.0, 1.0],
                "cfg_renorm_type": "global",
                "cfg_renorm_min": 0.0,
                "timestep_shift": 3.0,
            },
        )
        sampling.past_key_values = main_ctx["past_key_values"]
        sampling.kv_metadata = {"ropes": main_ctx["ropes"], "image_shape": [int(resolution), int(resolution)]}
        sampling.cfg_text_past_key_values = cfg_txt_ctx["past_key_values"]
        sampling.cfg_text_kv_metadata = {"ropes": cfg_txt_ctx["ropes"], "image_shape": [int(resolution), int(resolution)]}
        sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
        sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [int(resolution), int(resolution)]}
        with torch.inference_mode():
            return pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True)

    # Warmup pass so FlashAttention / cuBLAS shapes are initialized.
    prep_warm = _make_prep(2)
    _ = _run_dit_denoise_steps(pipeline, prep_warm, device)
    del prep_warm
    gc.collect()
    torch.cuda.empty_cache()

    prep_run = _make_prep(dit_steps)
    ev_pairs: list[tuple[Any, Any]] = []

    def _on_layer(_lidx: int, _n_l: int, ev_pair: Any) -> None:
        if ev_pair is not None:
            ev_pairs.append(ev_pair)

    with _hook_bagel_gen_layers(pipeline.bagel.language_model.model, _on_layer, record_layer_events=True):
        wall_ms = _run_dit_denoise_steps(pipeline, prep_run, device)
    del prep_run

    layer_ms = [float(e0.elapsed_time(e1)) for e0, e1 in ev_pairs]
    ev_pairs.clear()
    del main_ctx, cfg_img_ctx, cfg_txt_ctx
    gc.collect()
    torch.cuda.empty_cache()
    return layer_ms, float(wall_ms)


def run_live_hw_contrast(
    *,
    model_dir: Path,
    device_idx: int = 0,
    resolutions: Sequence[int] = (512, 1024),
    ctx_len: int = DEFAULT_CTX_LEN,
    p2p_mib: int = DEFAULT_P2P_MIB,
    h2d_mib: int = DEFAULT_H2D_MIB,
    skip_multi_gpu: bool = False,
    skip_nccl: bool = False,
    dit_steps_512: int = DEFAULT_DIT_STEPS_512,
    dit_steps_1024: int = DEFAULT_DIT_STEPS_1024,
    warmup: int = 5,
    ar_iters: int = 25,
    eager_iters: int = 10,
    interactive_sla_ms: float = DEFAULT_INTERACTIVE_SLA_MS,
    guard_ms: float = DEFAULT_CUDAGRAPH_GUARD_MS,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute full live Motivation Hardware Contrast probe on current GPU node."""
    import torch
    from morphserve.bench.harness import destroy_dist_if_initialized
    from morphserve.bench.probe_m4_cudagraph_sensitivity import (
        _StaticKvBagelArRunner,
        _time_cuda_fn_ms,
        _time_eager_interceptor_ms,
    )
    from morphserve.models import load_bagel_pipeline
    from morphserve.router.topology import probe_live_topology

    t_start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; pass --dry-run / --synthetic for offline execution")

    gpu_count = int(torch.cuda.device_count())
    eff_skip_multi = bool(skip_multi_gpu or gpu_count < 2)

    # 1. Run spawned 2-rank NCCL P2P first while GPU 0 is completely empty (prevents OOM & fork issues).
    nccl_p2p = (
        {"status": "skipped", "pairs": {}}
        if (eff_skip_multi or skip_nccl)
        else _probe_nccl_p2p_pairs(gpu_count, size_mib=p2p_mib, iters=5)
    )

    # 2. Collect GPU & topology metadata + CUDA P2P matrix via `probe_live_topology` (same primitive as calibrate_hw_profile).
    props0 = torch.cuda.get_device_properties(device_idx)
    _free0, total0_b = torch.cuda.mem_get_info(device_idx)
    topo_raw = _run_cmd_stdout(["nvidia-smi", "topo", "-m"])
    driver_ver = _run_cmd_stdout(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines()
    driver_str = driver_ver[0].strip() if driver_ver else "unknown"

    topo = None
    topo_source = "probe_live_topology"
    p2p_bw_matrix: list[list[float]] = []
    half_groups_out: list[dict[str, Any]] = []
    intra_cap: float | None = None
    cross_cap: float | None = None
    p2p_intra_vals: list[float] = []
    p2p_cross_vals: list[float] = []

    try:
        topo = probe_live_topology(quick_p2p_mib=(0 if eff_skip_multi else int(p2p_mib)))
        half_groups_out = [
            {
                "group_id": g.group_id,
                "numa_node": g.numa_node,
                "gpu_ids": list(g.gpu_ids),
                "solo_h2d_gbps": g.solo_h2d_gbps,
                "aggregate_h2d_gbps": g.aggregate_h2d_gbps,
            }
            for g in topo.half_groups
        ]
        if not eff_skip_multi and topo.num_gpus >= 2:
            p2p_bw_matrix = [[round(float(x), 2) for x in r] for r in topo.p2p_bw_gbps]
            intra_cap = float(topo.intra_half_p2p_cap_gbps)
            cross_cap = float(topo.cross_half_p2p_cap_gbps)
            for i in range(topo.num_gpus):
                for j in range(topo.num_gpus):
                    if i == j:
                        continue
                    v = float(topo.p2p_bw_gbps[i][j])
                    if v <= 0.0:
                        continue
                    if topo.same_half(i, j):
                        p2p_intra_vals.append(v)
                    else:
                        p2p_cross_vals.append(v)
    except Exception:
        # Pure-PyTorch fallback when libmorphserve_core.so has not been built yet on a fresh node.
        topo_source = "torch_cuda_p2p_fallback"
        half_split = max(1, (gpu_count + 1) // 2)
        if gpu_count >= 2:
            half_groups_out = [
                {"group_id": 0, "numa_node": 0, "gpu_ids": list(range(0, half_split))},
                {"group_id": 1, "numa_node": 1, "gpu_ids": list(range(half_split, gpu_count))},
            ]
        else:
            half_groups_out = [{"group_id": 0, "numa_node": 0, "gpu_ids": [0]}]

        if not eff_skip_multi and gpu_count >= 2:
            nbytes = max(16, int(p2p_mib)) * MIB
            bufs = [torch.empty((nbytes // 2,), dtype=torch.bfloat16, device=f"cuda:{i}") for i in range(gpu_count)]
            p2p_bw_matrix = [[0.0] * gpu_count for _ in range(gpu_count)]
            try:
                for i in range(gpu_count):
                    for j in range(gpu_count):
                        if i == j:
                            continue
                        if not torch.cuda.can_device_access_peer(i, j):
                            bw_ij = 5.0
                        else:
                            with torch.cuda.device(j):
                                bufs[j].copy_(bufs[i], non_blocking=True)
                                torch.cuda.synchronize(j)
                                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                e0.record()
                                for _ in range(4):
                                    bufs[j].copy_(bufs[i], non_blocking=True)
                                e1.record()
                                torch.cuda.synchronize(j)
                            bw_ij = round((4.0 * float(nbytes) / 1e9) / max(float(e0.elapsed_time(e1)) / 1000.0, 1e-6), 2)
                        p2p_bw_matrix[i][j] = bw_ij
                        if (i < half_split) == (j < half_split):
                            p2p_intra_vals.append(bw_ij)
                        else:
                            p2p_cross_vals.append(bw_ij)
            finally:
                del bufs
                gc.collect()
                torch.cuda.empty_cache()

    p2p_intra_med = float(statistics.median(p2p_intra_vals)) if p2p_intra_vals else None
    p2p_cross_med = float(statistics.median(p2p_cross_vals)) if p2p_cross_vals else p2p_intra_med
    p2p_0_1 = float(p2p_bw_matrix[0][1]) if (not eff_skip_multi and len(p2p_bw_matrix) >= 2) else None

    interconnect = parse_interconnect_from_topo_text(
        topo_raw,
        p2p_median_gbps=float(p2p_intra_med or 0.0),
        gpu_count=gpu_count,
    )

    # 3. Measure solo H2D and 4-way concurrent H2D contention.
    solo_h2d = _measure_solo_h2d_gbps(device_idx, size_mib=h2d_mib, iters=4)
    c4_per = c4_agg = None
    h2d_gpus: list[int] = []
    if not eff_skip_multi:
        half0_gids = list(half_groups_out[0]["gpu_ids"]) if half_groups_out else list(range(gpu_count))
        h2d_gpus = half0_gids[:4] if len(half0_gids) >= 2 else list(range(min(4, gpu_count)))
        c4_per, c4_agg = _measure_concurrent_h2d_gbps(h2d_gpus, size_mib=h2d_mib, iters=4)

    bandwidth_contrast = compute_bandwidth_contrast_metrics(
        solo_h2d_gbps=solo_h2d,
        concurrent_4way_h2d_per_gpu_gbps=c4_per,
        concurrent_4way_h2d_agg_gbps=c4_agg,
        concurrent_h2d_gpus=h2d_gpus,
        p2p_0_1_gbps=p2p_0_1,
        p2p_intra_half_median_gbps=p2p_intra_med,
        p2p_cross_half_median_gbps=p2p_cross_med,
        intra_half_p2p_cap_gbps=intra_cap,
        cross_half_p2p_cap_gbps=cross_cap,
        p2p_bw_matrix_gbps=p2p_bw_matrix,
        nccl_p2p=nccl_p2p,
        multi_gpu_skipped=eff_skip_multi,
    )
    bandwidth_contrast["topology_probe_source"] = topo_source

    # 4. Load BAGEL-7B-MoT on `device_idx` and measure temporal granularity contrast.
    torch.cuda.set_device(device_idx)
    device = torch.device(f"cuda:{device_idx}")
    try:
        t_load0 = time.perf_counter()
        pipeline = load_bagel_pipeline(Path(model_dir), device_index=device_idx)
        load_seconds = round(time.perf_counter() - t_load0, 2)
        num_layers = len(pipeline.bagel.language_model.model.layers)

        # (a) Eager AR TPOT (B=1)
        eager_ar = _time_eager_interceptor_ms(
            pipeline,
            batch_size=1,
            ctx_len=int(ctx_len),
            device=device,
            warmup=min(3, int(warmup)),
            iters=int(eager_iters),
            seed=int(seed),
        )

        # (b) CUDA-Graph AR TPOT (B=1)
        ar_runner = _StaticKvBagelArRunner(
            pipeline,
            batch_size=1,
            ctx_len=int(ctx_len),
            device=device,
            use_batch_invariant=False,
            seed=int(seed),
        )
        try:
            backend = ar_runner.capture(warmup_iters=max(2, int(warmup)), allow_compile_fallback=True)
            cg_ar = _time_cuda_fn_ms(ar_runner.replay, device, warmup=int(warmup), iters=int(ar_iters))
            cg_ar["capture_backend"] = backend
        finally:
            ar_runner.release()
            del ar_runner
            gc.collect()
            torch.cuda.empty_cache()

        # (c) 512^2 and 1024^2 3-way CFG DiT step latency & per-layer median/CV
        dit_samples: dict[int, list[float]] = {}
        dit_walls: dict[int, float] = {}
        for res in sorted(int(r) for r in resolutions):
            steps_n = int(dit_steps_1024) if res >= 1024 else int(dit_steps_512)
            layer_ms, wall_ms = _measure_dit_resolution_layers(
                pipeline,
                resolution=res,
                dit_steps=steps_n,
                device=device,
                seed=int(seed),
            )
            dit_samples[res] = layer_ms
            dit_walls[res] = wall_ms

        temporal = compute_temporal_contrast_summary(
            eager_ar_stats=eager_ar,
            cudagraph_ar_stats=cg_ar,
            dit_layer_samples_by_res=dit_samples,
            dit_wall_ms_by_res=dit_walls,
            num_layers=num_layers,
            interactive_sla_ms=interactive_sla_ms,
            guard_ms=guard_ms,
        )
        temporal["load_seconds"] = load_seconds

        return {
            "schema": SCHEMA_VERSION,
            "mode": "live_cuda",
            "status": "ok",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_dir": str(model_dir),
            "config": {
                "device_index": int(device_idx),
                "resolutions": [int(r) for r in resolutions],
                "ctx_len": int(ctx_len),
                "p2p_mib": int(p2p_mib),
                "h2d_mib": int(h2d_mib),
                "skip_multi_gpu": bool(eff_skip_multi),
                "skip_nccl": bool(skip_nccl),
                "dit_steps_512": int(dit_steps_512),
                "dit_steps_1024": int(dit_steps_1024),
                "seed": int(seed),
            },
            "gpu_topology_metadata": {
                "device_name": str(torch.cuda.get_device_name(device_idx)),
                "gpu_count": gpu_count,
                "hbm_gib": round(float(props0.total_memory) / GIB, 3),
                "usable_hbm_gib": round(float(total0_b) / GIB, 3),
                "sm_count": int(props0.multi_processor_count),
                "compute_capability": f"{int(props0.major)}.{int(props0.minor)}",
                "interconnect_type": interconnect["interconnect_type"],
                "is_nvlink": interconnect["is_nvlink"],
                "nvlink_bond_width": interconnect["nvlink_bond_width"],
                "numa_nodes": len(half_groups_out),
                "half_groups": half_groups_out,
                "driver_version": driver_str,
                "cuda_version": str(torch.version.cuda or "unknown"),
                "torch_version": str(torch.__version__),
                "nvidia_smi_topo_raw": topo_raw,
            },
            "bandwidth_contrast": bandwidth_contrast,
            "temporal_granularity_contrast": temporal,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
    finally:
        destroy_dist_if_initialized()


# ==================== CLI Entry Point ====================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "One-command hardware-agnostic OSDI '27 Motivation Hardware Contrast Probe "
            "(GPU topology, P2P/NCCL vs solo/4-way H2D bandwidth, and BAGEL-7B-MoT DiT vs AR TPOT)."
        )
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=DEFAULT_MODEL_DIR,
        help="Path to BAGEL-7B-MoT checkpoint directory (env: MORPHSERVE_BAGEL_MODEL_DIR)",
    )
    parser.add_argument(
        "--output-json",
        "--out",
        dest="output_json",
        type=str,
        default="",
        help="Optional output JSON report path",
    )
    parser.add_argument("--device", type=int, default=0, help="Primary CUDA device index (default: 0)")
    parser.add_argument(
        "--resolutions",
        type=str,
        default=DEFAULT_RESOLUTIONS,
        help=f"Comma-separated square DiT resolutions (default: {DEFAULT_RESOLUTIONS})",
    )
    parser.add_argument(
        "--ctx-len",
        type=int,
        default=DEFAULT_CTX_LEN,
        help=f"KV context length for AR TPOT probe (default: {DEFAULT_CTX_LEN})",
    )
    parser.add_argument(
        "--p2p-mib",
        type=int,
        default=DEFAULT_P2P_MIB,
        help=f"Payload size in MiB for P2P / NCCL bandwidth probe (default: {DEFAULT_P2P_MIB})",
    )
    parser.add_argument(
        "--h2d-mib",
        type=int,
        default=DEFAULT_H2D_MIB,
        help=f"Payload size in MiB for solo & 4-way pinned H2D probe (default: {DEFAULT_H2D_MIB})",
    )
    parser.add_argument(
        "--skip-multi-gpu",
        action="store_true",
        help="Skip multi-GPU P2P, NCCL, and 4-way H2D probes (1-GPU smoke mode)",
    )
    parser.add_argument(
        "--skip-nccl",
        action="store_true",
        help="Skip spawned 2-rank NCCL P2P probe (still runs CUDA P2P matrix and 4-way H2D)",
    )
    parser.add_argument("--dit-steps-512", type=int, default=DEFAULT_DIT_STEPS_512)
    parser.add_argument("--dit-steps-1024", type=int, default=DEFAULT_DIT_STEPS_1024)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--ar-iters", type=int, default=25)
    parser.add_argument("--eager-iters", type=int, default=10)
    parser.add_argument("--interactive-sla-ms", type=float, default=DEFAULT_INTERACTIVE_SLA_MS)
    parser.add_argument("--guard-ms", type=float, default=DEFAULT_CUDAGRAPH_GUARD_MS)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--dry-run",
        "--synthetic",
        dest="dry_run",
        action="store_true",
        help="Run deterministic offline mode without GPU or heavy torch imports",
    )
    parser.add_argument(
        "--synthetic-hw",
        type=str,
        choices=("a100_pcie", "a800_nvlink"),
        default="a800_nvlink",
        help="Hardware profile simulated in --dry-run / --synthetic mode (default: a800_nvlink)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    resolutions = parse_csv_ints(args.resolutions, name="resolutions")

    if args.dry_run:
        report = run_dry_run_hw_contrast(
            model_dir=args.model_dir,
            resolutions=resolutions,
            ctx_len=args.ctx_len,
            skip_multi_gpu=args.skip_multi_gpu,
            synthetic_hw=args.synthetic_hw,
            interactive_sla_ms=args.interactive_sla_ms,
            guard_ms=args.guard_ms,
        )
    else:
        report = run_live_hw_contrast(
            model_dir=Path(args.model_dir),
            device_idx=args.device,
            resolutions=resolutions,
            ctx_len=args.ctx_len,
            p2p_mib=args.p2p_mib,
            h2d_mib=args.h2d_mib,
            skip_multi_gpu=args.skip_multi_gpu,
            skip_nccl=args.skip_nccl,
            dit_steps_512=args.dit_steps_512,
            dit_steps_1024=args.dit_steps_1024,
            warmup=args.warmup,
            ar_iters=args.ar_iters,
            eager_iters=args.eager_iters,
            interactive_sla_ms=args.interactive_sla_ms,
            guard_ms=args.guard_ms,
            seed=args.seed,
        )

    txt = json.dumps(report, indent=2)
    print(txt, flush=True)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(txt + "\n", encoding="utf-8")
    return 0


__all__ = [
    "BAGEL_GEN_EXPERT_GIB",
    "DEFAULT_DIT_STEPS_1024",
    "DEFAULT_DIT_STEPS_512",
    "DEFAULT_H2D_MIB",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_P2P_MIB",
    "DEFAULT_RESOLUTIONS",
    "SCHEMA_VERSION",
    "build_arg_parser",
    "compute_bandwidth_contrast_metrics",
    "compute_temporal_contrast_summary",
    "main",
    "parse_interconnect_from_topo_text",
    "run_dry_run_hw_contrast",
    "run_live_hw_contrast",
]


if __name__ == "__main__":
    raise SystemExit(main())
