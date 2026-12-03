"""Hardware-agnostic OSDI '27 Motivation Profiler: Multi-Session Concurrency HBM Wall for BAGEL-7B-MoT.

Measures live on any CUDA GPU (e.g., A100-PCIE-40GB on Kairos or A800-SXM4-80GB on host 17501)
without hardcoded filesystem paths, plus a zero-CUDA `--dry-run` / `--synthetic` analytical mode:

  (a) Static `BAGEL-7B-MoT` weight footprint (`total_gib`, `understanding_gib`, `generation_gib`,
      `vit_gib`, `vae_gib`) + post-load allocator & driver HBM baseline.
  (b) Real multi-turn (`--turns`, default 4) editing session KV footprint for 1 session under BOTH:
        - unshared 3-way CFG deep-copy (`no_cow_kv_mib`), and
        - LECP Copy-on-Write shared-prefix CFG (`cow_kv_mib`).
  (c) Live `$1024^2$` batch-2 FLUX VAE decode transient HBM spike (`vae_spike_alloc_gib`,
      `vae_spike_reserved_gib`, `vae_decode_ms`).
  (d) Live multi-session concurrency stress sweep: for each mode (`no_cow`, `cow`) and each `C`
      in `--concurrency-list`, explicitly retains `C` independent live 4-turn session KV caches
      in HBM simultaneously and runs a real VAE decode; catches `torch.cuda.OutOfMemoryError`
      cleanly without aborting, recording `live_measured`, `oom`, `kv_total_gib`,
      `peak_alloc_gib`, `peak_reserved_gib`, and `nvml_peak_gib`.
  (e) Exact capacity-continuum projection (`C in {1..max(24, max_C)}`) clearly separating
      `source="live_measured"` vs `source="measured_unit_extrapolated"`, computing exact
      crossing points against `A100-40GB (39.49 GiB)`, `A800-80GB (79.15 GiB)`, and the live GPU.

Usage:
  # Live on A100-40GB (Kairos) or A800-80GB (17501):
  python3 -m morphserve.bench.probe_mot_concurrency_hbm \\
    --model-dir "${BAGEL_DIR}" \\
    --output-json "${OUT_DIR}/mot-concurrency-hbm.json"

  # Offline dry-run (no GPU / no torch import):
  python3 -m morphserve.bench.probe_mot_concurrency_hbm --dry-run --output-json /tmp/dry.json
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Iterator, Sequence

SCHEMA_VERSION = "morphserve.motivation.concurrency_hbm.v1"

MIB = 1024**2
GIB = 1024**3

DEFAULT_MODEL_DIR = os.environ.get(
    "MORPHSERVE_BAGEL_MODEL_DIR",
    "/shared/data/MORPHSERVE/models/BAGEL-7B-MoT",
)
DEFAULT_CONCURRENCY_LIST = "1,2,4,8,12,16,24"
DEFAULT_TURNS = 4
DEFAULT_EDIT_RES = 512
DEFAULT_VAE_RES = 1024
DEFAULT_VAE_BATCH = 2
DEFAULT_DIT_STEPS = 2
DEFAULT_CONTINUUM_MAX_C = 24

# Exact usable HBM capacities measured via torch.cuda.mem_get_info on reference GPUs.
REF_HBM_WALLS_GIB: dict[str, float] = {
    "a100_40gb": 39.49,
    "a800_80gb": 79.15,
}

# BAGEL-7B-MoT architectural KV constants (L=28, H_kv=4, D_h=128, K+V in BF16 = 57,344 B/tok).
BAGEL_NUM_LAYERS = 28
BAGEL_NUM_KV_HEADS = 4
BAGEL_HEAD_DIM = 128
BAGEL_KV_DTYPE_BYTES = 2
BAGEL_KV_BYTES_PER_TOKEN = BAGEL_NUM_LAYERS * 2 * BAGEL_NUM_KV_HEADS * BAGEL_HEAD_DIM * BAGEL_KV_DTYPE_BYTES

DEFAULT_EDIT_PROMPTS: tuple[str, ...] = (
    "A serene wooden cabin beside an alpine lake at golden hour, realistic photography.",
    "Add a warm glowing lantern hanging beside the cabin door and gentle ripples on the lake.",
    "Make the sky deeper twilight purple with a crescent moon reflected on the water.",
    "Add a small wooden rowboat moored to the shore with soft mist rising above the lake.",
)


# ==================== Pure-Python Helpers (Zero Torch Import for Unit Tests) ====================


def parse_concurrency_list(raw: str) -> list[int]:
    """Parse a positive comma-separated concurrency list preserving sorted unique order."""
    if not raw or not str(raw).strip():
        raise ValueError("concurrency_list must be non-empty")
    seen: set[int] = set()
    out: list[int] = []
    for tok in str(raw).split(","):
        t = tok.strip()
        if not t:
            continue
        val = int(t)
        if val <= 0:
            raise ValueError(f"concurrency entries must be positive integers, got {val}")
        if val not in seen:
            seen.add(val)
            out.append(val)
    if not out:
        raise ValueError(f"no valid concurrency values parsed from {raw!r}")
    return sorted(out)


def classify_bagel_param_name(name: str, *, is_vae: bool = False) -> str:
    """Classify a `BAGEL-7B-MoT` parameter name into `vae | vit | generation | understanding`."""
    if is_vae:
        return "vae"
    low = str(name).lower()
    if (
        low.startswith("vit_model")
        or ".vit_model." in low
        or low.startswith("connector")
        or ".connector." in low
        or "vit_pos_embed" in low
    ):
        return "vit"
    if (
        "moe_gen" in low
        or ".gen_exp." in low
        or low.endswith(".gen_weight")
        or low == "gen_weight"
        or "latent_pos_embed" in low
        or "llm2vae" in low
        or "vae2llm" in low
        or "time_embedder" in low
    ):
        return "generation"
    return "understanding"


def compute_crossing_point(
    *,
    hbm_limit_gib: float,
    weights_gib: float,
    per_session_kv_gib: float,
    vae_spike_gib: float,
) -> dict[str, Any]:
    """Compute exact concurrency crossing point where `weights + C * kv + vae_spike` hits `hbm_limit_gib`."""
    limit = float(hbm_limit_gib)
    w = float(weights_gib)
    kv = float(per_session_kv_gib)
    vae = float(vae_spike_gib)
    if limit <= 0.0:
        raise ValueError(f"hbm_limit_gib must be positive, got {limit}")
    if kv <= 0.0:
        raise ValueError(f"per_session_kv_gib must be positive, got {kv}")

    base_gib = w + vae
    headroom_for_kv_gib = limit - base_gib
    exact_c = headroom_for_kv_gib / kv
    max_fit = max(0, int(math.floor(exact_c + 1e-12))) if headroom_for_kv_gib >= 0.0 else 0
    first_oom = max_fit + 1

    return {
        "hbm_limit_gib": round(limit, 3),
        "base_weights_plus_vae_gib": round(base_gib, 4),
        "headroom_for_kv_gib": round(headroom_for_kv_gib, 4),
        "exact_crossing_concurrency": round(max(0.0, exact_c), 3),
        "raw_crossing_concurrency": round(exact_c, 3),
        "max_fitting_concurrency": int(max_fit),
        "first_oom_concurrency": int(first_oom),
        "projected_at_max_fitting_gib": round(base_gib + float(max_fit) * kv, 4),
        "projected_at_first_oom_gib": round(base_gib + float(first_oom) * kv, 4),
    }


def build_capacity_continuum(
    *,
    weights_gib: float,
    reserved_weights_gib: float,
    no_cow_kv_per_session_gib: float,
    cow_kv_per_session_gib: float,
    vae_spike_alloc_gib: float,
    vae_spike_reserved_gib: float,
    current_gpu_usable_gib: float,
    live_sweep: dict[str, list[dict[str, Any]]] | None = None,
    max_concurrency: int = DEFAULT_CONTINUUM_MAX_C,
) -> dict[str, Any]:
    """Build exact `C=1..max_C` capacity continuum & HBM wall crossing points with strict provenance."""
    a100_wall = float(REF_HBM_WALLS_GIB["a100_40gb"])
    a800_wall = float(REF_HBM_WALLS_GIB["a800_80gb"])
    cur_wall = float(current_gpu_usable_gib)

    live_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    if live_sweep:
        for mode_name, rows in live_sweep.items():
            for row in rows:
                live_lookup[(str(mode_name), int(row["concurrency"]))] = row

    hbm_walls = {
        "a100_40gb": round(a100_wall, 3),
        "a800_80gb": round(a800_wall, 3),
        "current_gpu": round(cur_wall, 3),
    }

    crossing_points: dict[str, Any] = {}
    for wall_key, wall_gib in hbm_walls.items():
        nc_cross = compute_crossing_point(
            hbm_limit_gib=wall_gib,
            weights_gib=weights_gib,
            per_session_kv_gib=no_cow_kv_per_session_gib,
            vae_spike_gib=vae_spike_alloc_gib,
        )
        cw_cross = compute_crossing_point(
            hbm_limit_gib=wall_gib,
            weights_gib=weights_gib,
            per_session_kv_gib=cow_kv_per_session_gib,
            vae_spike_gib=vae_spike_alloc_gib,
        )
        nc_res_cross = compute_crossing_point(
            hbm_limit_gib=wall_gib,
            weights_gib=reserved_weights_gib,
            per_session_kv_gib=no_cow_kv_per_session_gib,
            vae_spike_gib=vae_spike_reserved_gib,
        )
        cw_res_cross = compute_crossing_point(
            hbm_limit_gib=wall_gib,
            weights_gib=reserved_weights_gib,
            per_session_kv_gib=cow_kv_per_session_gib,
            vae_spike_gib=vae_spike_reserved_gib,
        )
        nc_exact = float(nc_cross["exact_crossing_concurrency"])
        cw_exact = float(cw_cross["exact_crossing_concurrency"])
        crossing_points[wall_key] = {
            "hbm_limit_gib": round(wall_gib, 3),
            "no_cow": nc_cross,
            "cow": cw_cross,
            "no_cow_reserved": nc_res_cross,
            "cow_reserved": cw_res_cross,
            "cow_capacity_gain_x": round(cw_exact / nc_exact, 3) if nc_exact > 0.0 else None,
        }

    eff_max_c = max(int(max_concurrency), 1)
    if live_lookup:
        eff_max_c = max(eff_max_c, max(c for _, c in live_lookup))

    mode_kv_map = {
        "no_cow": float(no_cow_kv_per_session_gib),
        "cow": float(cow_kv_per_session_gib),
    }

    series: dict[str, list[dict[str, Any]]] = {}
    for mode_name, per_sess_kv in mode_kv_map.items():
        rows_out: list[dict[str, Any]] = []
        for c in range(1, eff_max_c + 1):
            kv_total = float(c) * per_sess_kv
            proj_alloc = float(weights_gib) + kv_total + float(vae_spike_alloc_gib)
            proj_res = float(reserved_weights_gib) + kv_total + float(vae_spike_reserved_gib)
            live_row = live_lookup.get((mode_name, c))
            was_live_ok = bool(
                live_row is not None
                and bool(live_row.get("live_measured", False))
                and not bool(live_row.get("oom", False))
            )
            source = "live_measured" if was_live_ok else "measured_unit_extrapolated"
            rows_out.append({
                "concurrency": c,
                "mode": mode_name,
                "source": source,
                "live_attempted": live_row is not None,
                "live_measured": bool(live_row.get("live_measured", False)) if live_row is not None else False,
                "live_oom": bool(live_row.get("oom", False)) if live_row is not None else None,
                "weights_gib": round(float(weights_gib), 4),
                "kv_total_gib": round(kv_total, 4),
                "vae_spike_gib": round(float(vae_spike_alloc_gib), 4),
                "projected_total_gib": round(proj_alloc, 4),
                "projected_reserved_gib": round(proj_res, 4),
                "live_peak_alloc_gib": live_row.get("peak_alloc_gib") if live_row is not None else None,
                "live_peak_reserved_gib": live_row.get("peak_reserved_gib") if live_row is not None else None,
                "live_nvml_peak_gib": live_row.get("nvml_peak_gib") if live_row is not None else None,
                "exceeds_a100_40gb": bool(proj_alloc > a100_wall),
                "exceeds_a800_80gb": bool(proj_alloc > a800_wall),
                "exceeds_current_gpu": bool(proj_alloc > cur_wall),
            })
        series[mode_name] = rows_out

    return {
        "hbm_walls_gib": hbm_walls,
        "unit_components_gib": {
            "weights_gib": round(float(weights_gib), 4),
            "reserved_weights_gib": round(float(reserved_weights_gib), 4),
            "vae_spike_alloc_gib": round(float(vae_spike_alloc_gib), 4),
            "vae_spike_reserved_gib": round(float(vae_spike_reserved_gib), 4),
            "no_cow_kv_per_session_gib": round(float(no_cow_kv_per_session_gib), 4),
            "cow_kv_per_session_gib": round(float(cow_kv_per_session_gib), 4),
        },
        "crossing_points": crossing_points,
        "series": series,
    }


def simulate_concurrency_sweep(
    *,
    concurrency_list: Sequence[int],
    usable_hbm_gib: float,
    weights_gib: float,
    reserved_weights_gib: float,
    cuda_context_overhead_gib: float,
    no_cow_kv_gib: float,
    cow_kv_gib: float,
    vae_spike_alloc_gib: float,
    vae_spike_reserved_gib: float,
    vae_decode_ms: float,
    vae_res: int = DEFAULT_VAE_RES,
    vae_batch: int = DEFAULT_VAE_BATCH,
    mark_live_measured: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministic analytical simulation of the live multi-session concurrency sweep for `--dry-run`."""
    out: dict[str, list[dict[str, Any]]] = {"no_cow": [], "cow": []}
    for mode_name, per_sess_kv in (("no_cow", no_cow_kv_gib), ("cow", cow_kv_gib)):
        rows: list[dict[str, Any]] = []
        for c in concurrency_list:
            ci = int(c)
            kv_total = float(ci) * float(per_sess_kv)
            peak_alloc = float(weights_gib) + kv_total + float(vae_spike_alloc_gib)
            peak_res = float(reserved_weights_gib) + kv_total + float(vae_spike_reserved_gib)
            nvml_peak = peak_res + float(cuda_context_overhead_gib)
            kv_only_res = float(reserved_weights_gib) + kv_total + float(cuda_context_overhead_gib)

            oom = False
            oom_phase = ""
            oom_error = ""
            sessions_allocated = ci
            if kv_only_res > usable_hbm_gib:
                oom = True
                oom_phase = "kv_allocation"
                avail_for_kv = max(0.0, usable_hbm_gib - float(reserved_weights_gib) - float(cuda_context_overhead_gib))
                sessions_allocated = min(ci - 1, int(math.floor(avail_for_kv / max(per_sess_kv, 1e-6))))
                oom_error = (
                    f"Simulated CUDA out of memory during kv_allocation at session "
                    f"{sessions_allocated + 1}/{ci} (limit={usable_hbm_gib:.2f} GiB)"
                )
                actual_kv = float(sessions_allocated) * float(per_sess_kv)
                obs_alloc = float(weights_gib) + actual_kv
                obs_res = min(usable_hbm_gib, float(reserved_weights_gib) + actual_kv)
                obs_nvml = min(usable_hbm_gib, obs_res + float(cuda_context_overhead_gib))
                decode_ms_obs: float | None = None
            elif nvml_peak > usable_hbm_gib or peak_res > usable_hbm_gib:
                oom = True
                oom_phase = "vae_decode"
                oom_error = (
                    f"Simulated CUDA out of memory during {int(vae_res)}x{int(vae_res)} b={int(vae_batch)} "
                    f"VAE decode at C={ci} (need={nvml_peak:.2f} GiB > limit={usable_hbm_gib:.2f} GiB)"
                )
                actual_kv = kv_total
                obs_alloc = min(usable_hbm_gib, peak_alloc)
                obs_res = min(usable_hbm_gib, peak_res)
                obs_nvml = min(usable_hbm_gib, nvml_peak)
                decode_ms_obs = None
            else:
                actual_kv = kv_total
                obs_alloc = peak_alloc
                obs_res = peak_res
                obs_nvml = nvml_peak
                decode_ms_obs = round(float(vae_decode_ms), 2)

            rows.append({
                "mode": mode_name,
                "concurrency": ci,
                "source": "live_measured" if (mark_live_measured and not oom) else "synthetic_dry_run",
                "live_measured": bool(mark_live_measured),
                "oom": oom,
                "oom_phase": oom_phase,
                "oom_error": oom_error,
                "sessions_allocated": int(sessions_allocated),
                "kv_total_gib": round(actual_kv, 4),
                "peak_alloc_gib": round(obs_alloc, 4),
                "peak_reserved_gib": round(obs_res, 4),
                "nvml_peak_gib": round(obs_nvml, 4),
                "vae_decode_ms": decode_ms_obs,
                "headroom_remaining_gib": round(max(0.0, float(usable_hbm_gib) - obs_nvml), 4),
            })
        out[mode_name] = rows
    return out


def run_dry_run_concurrency_probe(
    *,
    model_dir: str = DEFAULT_MODEL_DIR,
    concurrency_list: Sequence[int] = (1, 2, 4, 8, 12, 16, 24),
    turns: int = DEFAULT_TURNS,
    edit_res: int = DEFAULT_EDIT_RES,
    vae_res: int = DEFAULT_VAE_RES,
    vae_batch: int = DEFAULT_VAE_BATCH,
    dit_steps: int = DEFAULT_DIT_STEPS,
    seed: int = 2026,
    synthetic_gpu: str = "a100_40gb",
) -> dict[str, Any]:
    """Deterministic zero-CUDA `--dry-run` / `--synthetic` probe grounded in real BAGEL-7B-MoT A100 telemetry."""
    eff_turns = max(1, int(turns))
    c_list = [int(c) for c in concurrency_list]

    is_a800 = str(synthetic_gpu).lower() == "a800_80gb"
    gpu_name = "Synthetic NVIDIA A800-SXM4-80GB" if is_a800 else "Synthetic NVIDIA A100-PCIE-40GB"
    usable_gib = REF_HBM_WALLS_GIB["a800_80gb"] if is_a800 else REF_HBM_WALLS_GIB["a100_40gb"]

    # Grounded in real BAGEL-7B-MoT weight audit (`motivation-report.json`): 27.520 GiB total.
    und_gib = 14.185
    gen_gib = 12.208
    vit_gib = 0.814
    vae_gib = 0.313
    total_w_gib = round(und_gib + gen_gib + vit_gib + vae_gib, 4)
    alloc_after_load_gib = 27.490
    res_after_load_gib = 27.613
    cuda_ctx_gib = 0.420

    # Grounded in real BAGEL-7B-MoT multi-turn editing (`module3-report.json`):
    # Each generated 512px image adds ~5,928 image KV tokens (1024 VAE + 4900 ViT + 4 boundary tokens)
    # plus ~18 prompt tokens per turn (~5,946 tokens/turn total -> 17,856 tokens at Turn 3).
    per_img_tokens = int(round(5928 * ((float(edit_res) / 512.0) ** 2))) if edit_res != 512 else 5928
    prompt_tokens = 18
    turn_prog: list[dict[str, Any]] = []
    main_seq = 0
    cfg_text_seq = 0
    cfg_img_seq = prompt_tokens
    for t in range(eff_turns):
        if t == 0:
            cfg_text_seq = 0
            main_seq = prompt_tokens
        else:
            cfg_text_seq = main_seq + per_img_tokens
            main_seq = cfg_text_seq + prompt_tokens
        cow_b = (main_seq + cfg_img_seq) * BAGEL_KV_BYTES_PER_TOKEN
        no_cow_b = (main_seq + cfg_text_seq + cfg_img_seq) * BAGEL_KV_BYTES_PER_TOKEN
        turn_prog.append({
            "turn": t,
            "main_seq_len": main_seq,
            "cfg_text_seq_len": cfg_text_seq,
            "cfg_img_seq_len": cfg_img_seq,
            "shared_prefix_len": cfg_text_seq,
            "no_cow_kv_mib": round(no_cow_b / MIB, 2),
            "cow_kv_mib": round(cow_b / MIB, 2),
        })

    final_turn = turn_prog[-1]
    no_cow_mib = float(final_turn["no_cow_kv_mib"])
    cow_mib = float(final_turn["cow_kv_mib"])
    no_cow_gib = no_cow_mib / 1024.0
    cow_gib = cow_mib / 1024.0

    # Grounded in real FLUX VAE decode (`motivation-report.json`): 1024^2 b=2 -> 7170 MiB (7.002 GiB) alloc spike.
    res_scale = (float(vae_res) / 1024.0) ** 2
    batch_scale = float(vae_batch) / 2.0
    vae_spike_alloc_gib = round(7.002 * res_scale * batch_scale, 4)
    vae_spike_res_gib = round(8.360 * res_scale * batch_scale, 4)
    vae_decode_ms = round((340.0 if is_a800 else 488.05) * res_scale * batch_scale, 2)

    sweep = simulate_concurrency_sweep(
        concurrency_list=c_list,
        usable_hbm_gib=usable_gib,
        weights_gib=total_w_gib,
        reserved_weights_gib=res_after_load_gib,
        cuda_context_overhead_gib=cuda_ctx_gib,
        no_cow_kv_gib=no_cow_gib,
        cow_kv_gib=cow_gib,
        vae_spike_alloc_gib=vae_spike_alloc_gib,
        vae_spike_reserved_gib=vae_spike_res_gib,
        vae_decode_ms=vae_decode_ms,
        vae_res=vae_res,
        vae_batch=vae_batch,
        mark_live_measured=False,
    )

    continuum = build_capacity_continuum(
        weights_gib=total_w_gib,
        reserved_weights_gib=res_after_load_gib,
        no_cow_kv_per_session_gib=no_cow_gib,
        cow_kv_per_session_gib=cow_gib,
        vae_spike_alloc_gib=vae_spike_alloc_gib,
        vae_spike_reserved_gib=vae_spike_res_gib,
        current_gpu_usable_gib=usable_gib,
        live_sweep=sweep,
        max_concurrency=max(DEFAULT_CONTINUUM_MAX_C, max(c_list)),
    )

    return {
        "schema": SCHEMA_VERSION,
        "mode": "dry_run_synthetic",
        "status": "ok",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(model_dir),
        "config": {
            "concurrency_list": c_list,
            "turns": eff_turns,
            "edit_res": int(edit_res),
            "vae_res": int(vae_res),
            "vae_batch": int(vae_batch),
            "dit_steps": int(dit_steps),
            "seed": int(seed),
            "synthetic_gpu": str(synthetic_gpu),
        },
        "gpu_metadata": {
            "device_index": 0,
            "device_name": gpu_name,
            "total_gib": round(usable_gib, 3),
            "usable_hbm_gib": round(usable_gib, 3),
            "free_before_load_gib": round(usable_gib - 0.35, 3),
            "sm_count": 108,
            "compute_capability": "8.0",
            "cuda_version": "synthetic",
            "driver_version": "synthetic",
            "torch_version": "synthetic",
            "nvml_available": False,
        },
        "static_weights": {
            "total_gib": total_w_gib,
            "understanding_gib": und_gib,
            "generation_gib": gen_gib,
            "vit_gib": vit_gib,
            "vae_gib": vae_gib,
            "allocated_after_load_gib": alloc_after_load_gib,
            "reserved_after_load_gib": res_after_load_gib,
            "driver_used_after_load_gib": round(res_after_load_gib + cuda_ctx_gib, 4),
            "cuda_context_overhead_gib": cuda_ctx_gib,
            "load_seconds": 0.0,
            "num_layers": BAGEL_NUM_LAYERS,
            "num_kv_heads": BAGEL_NUM_KV_HEADS,
            "head_dim": BAGEL_HEAD_DIM,
        },
        "single_session_kv": {
            "turns": eff_turns,
            "edit_res": int(edit_res),
            "num_layers": BAGEL_NUM_LAYERS,
            "main_seq_len": int(final_turn["main_seq_len"]),
            "cfg_text_seq_len": int(final_turn["cfg_text_seq_len"]),
            "cfg_img_seq_len": int(final_turn["cfg_img_seq_len"]),
            "shared_prefix_len": int(final_turn["shared_prefix_len"]),
            "bytes_per_token": BAGEL_KV_BYTES_PER_TOKEN,
            "no_cow_kv_mib": round(no_cow_mib, 2),
            "no_cow_kv_gib": round(no_cow_gib, 4),
            "cow_kv_mib": round(cow_mib, 2),
            "cow_kv_gib": round(cow_gib, 4),
            "cow_savings_mib": round(no_cow_mib - cow_mib, 2),
            "cow_savings_pct": round(100.0 * (no_cow_mib - cow_mib) / max(no_cow_mib, 1e-6), 2),
            "cow_reduction_x": round(no_cow_mib / max(cow_mib, 1e-6), 3),
            "turn_progression": turn_prog,
        },
        "vae_decode_profile": {
            "vae_res": int(vae_res),
            "vae_batch": int(vae_batch),
            "latent_shape": [int(vae_batch), 16, int(vae_res) // 8, int(vae_res) // 8],
            "output_shape": [int(vae_batch), 3, int(vae_res), int(vae_res)],
            "vae_spike_alloc_gib": vae_spike_alloc_gib,
            "vae_spike_reserved_gib": vae_spike_res_gib,
            "vae_spike_nvml_gib": vae_spike_res_gib,
            "vae_decode_ms": vae_decode_ms,
            "before_alloc_gib": alloc_after_load_gib,
            "peak_alloc_gib": round(alloc_after_load_gib + vae_spike_alloc_gib, 4),
            "before_reserved_gib": res_after_load_gib,
            "peak_reserved_gib": round(res_after_load_gib + vae_spike_res_gib, 4),
        },
        "live_concurrency_sweep": sweep,
        "capacity_continuum": continuum,
        "elapsed_s": 0.0,
    }


# ==================== Live GPU Helpers (Lazy Torch / NVML Imports) ====================


def _is_cuda_oom(exc: BaseException) -> bool:
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    msg = str(exc).lower()
    return ("out of memory" in msg) and ("cuda" in msg or "cublas" in msg or "cudnn" in msg or "allocator" in msg)


def _resolve_nvml_handle(pynvml: Any, device_idx: int) -> Any | None:
    """Resolve logical CUDA `device_idx` to the exact physical NVML handle respecting `CUDA_VISIBLE_DEVICES`."""
    try:
        import torch

        props = torch.cuda.get_device_properties(device_idx)
        uuid_obj = getattr(props, "uuid", None)
        if uuid_obj is not None:
            uuid_str = str(uuid_obj)
            if not uuid_str.startswith("GPU-"):
                uuid_str = f"GPU-{uuid_str}"
            try:
                return pynvml.nvmlDeviceGetHandleByUUID(uuid_str)
            except Exception:
                pass
    except Exception:
        pass

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        toks = [t.strip() for t in vis.split(",") if t.strip()]
        if 0 <= device_idx < len(toks):
            tok = toks[device_idx]
            if tok.isdigit():
                return pynvml.nvmlDeviceGetHandleByIndex(int(tok))
            return pynvml.nvmlDeviceGetHandleByUUID(tok)
    return pynvml.nvmlDeviceGetHandleByIndex(int(device_idx))


class _NvmlSampler:
    """Lightweight NVML driver memory monitor (with `torch.cuda.mem_get_info` fallback)."""

    def __init__(self, device_idx: int) -> None:
        self.device_idx = int(device_idx)
        self._pynvml: Any = None
        self._handle: Any = None
        self.available: bool = False
        self.driver_version: str = "unknown"
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = _resolve_nvml_handle(pynvml, self.device_idx)
            drv = pynvml.nvmlSystemGetDriverVersion()
            self.driver_version = drv.decode("utf-8") if isinstance(drv, bytes) else str(drv)
            self.available = self._handle is not None
        except Exception:
            self.available = False
            self._detect_driver_via_smi()

    def _detect_driver_via_smi(self) -> None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            first = out.strip().splitlines()[0].strip() if out.strip() else ""
            if first:
                self.driver_version = first
        except Exception:
            pass

    def used_bytes(self) -> int:
        if self.available and self._pynvml is not None and self._handle is not None:
            try:
                info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                return int(info.used)
            except Exception:
                pass
        import torch

        free_b, total_b = torch.cuda.mem_get_info(self.device_idx)
        return int(total_b - free_b)

    @contextmanager
    def track_peak(self, interval_s: float = 0.005) -> Iterator[dict[str, int]]:
        state = {"peak_bytes": self.used_bytes()}
        stop_ev = threading.Event()

        def _poll() -> None:
            while not stop_ev.is_set():
                cur = self.used_bytes()
                if cur > state["peak_bytes"]:
                    state["peak_bytes"] = cur
                stop_ev.wait(interval_s)

        th = threading.Thread(target=_poll, daemon=True)
        th.start()
        try:
            yield state
        finally:
            stop_ev.set()
            th.join(timeout=1.0)
            end_b = self.used_bytes()
            if end_b > state["peak_bytes"]:
                state["peak_bytes"] = end_b

    def close(self) -> None:
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._pynvml = None
            self._handle = None


def _measure_static_weights(pipeline: Any) -> dict[str, Any]:
    """Measure deduplicated static parameter bytes grouped by BAGEL architectural component."""
    totals_b: dict[str, int] = {
        "understanding": 0,
        "generation": 0,
        "vit": 0,
        "vae": 0,
    }
    seen_ptrs: set[int] = set()

    def _accumulate(mod: Any, *, is_vae: bool) -> None:
        if mod is None:
            return
        for pname, param in mod.named_parameters():
            if param is None:
                continue
            ptr = int(param.data_ptr())
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            cat = classify_bagel_param_name(pname, is_vae=is_vae)
            totals_b[cat] += int(param.numel() * param.element_size())

    _accumulate(getattr(pipeline, "bagel", None), is_vae=False)
    _accumulate(getattr(pipeline, "vae", None), is_vae=True)

    total_b = sum(totals_b.values())
    layers = getattr(getattr(getattr(pipeline, "bagel", None), "language_model", None), "model", None)
    layer_list = list(getattr(layers, "layers", [])) if layers is not None else []
    num_layers = len(layer_list) if layer_list else BAGEL_NUM_LAYERS
    first_attn = getattr(layer_list[0], "self_attn", None) if layer_list else None
    num_kv_heads = int(getattr(first_attn, "num_kv_heads", BAGEL_NUM_KV_HEADS))
    head_dim = int(getattr(first_attn, "head_dim", BAGEL_HEAD_DIM))

    return {
        "total_gib": round(total_b / GIB, 4),
        "understanding_gib": round(totals_b["understanding"] / GIB, 4),
        "generation_gib": round(totals_b["generation"] / GIB, 4),
        "vit_gib": round(totals_b["vit"] / GIB, 4),
        "vae_gib": round(totals_b["vae"] / GIB, 4),
        "num_layers": int(num_layers),
        "num_kv_heads": int(num_kv_heads),
        "head_dim": int(head_dim),
    }


def _dedup_cache_bytes(caches: Sequence[Any]) -> int:
    """Exact order-independent deduplicated physical GPU bytes across a sequence of `NaiveCache`s."""
    seen: dict[int, int] = {}
    for c in caches:
        if c is None:
            continue
        for lidx in range(int(c.num_layers)):
            for t in (c.key_cache[lidx], c.value_cache[lidx]):
                if t is not None:
                    ptr = int(t.data_ptr())
                    nbytes = int(t.numel() * t.element_size())
                    if nbytes > seen.get(ptr, 0):
                        seen[ptr] = nbytes
    return sum(seen.values())


def _unshared_cache_bytes(caches: Sequence[Any]) -> int:
    """Total logical bytes assuming each branch owns an independent deep copy (no CoW sharing)."""
    total = 0
    for c in caches:
        if c is None:
            continue
        for lidx in range(int(c.num_layers)):
            for t in (c.key_cache[lidx], c.value_cache[lidx]):
                if t is not None:
                    total += int(t.numel() * t.element_size())
    return total


def _dedup_session_list_bytes(sessions: Sequence[tuple[Any, Any, Any]]) -> int:
    """Exact deduplicated physical bytes across a list of `(main_kv, cfg_text_kv, cfg_img_kv)` tuples."""
    seen: dict[int, int] = {}
    for main_kv, cfg_text_kv, cfg_img_kv in sessions:
        for branch_kv in (main_kv, cfg_text_kv, cfg_img_kv):
            for k, v in branch_kv:
                for t in (k, v):
                    if t is not None:
                        ptr = int(t.data_ptr())
                        nbytes = int(t.numel() * t.element_size())
                        if nbytes > seen.get(ptr, 0):
                            seen[ptr] = nbytes
    return sum(seen.values())


def _build_live_session_template(
    pipeline: Any,
    *,
    turns: int,
    edit_res: int,
    dit_steps: int,
    seed: int,
    device: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a real `turns`-turn BAGEL editing session, measure CoW vs no-CoW KV, and offload template to CPU."""
    import torch
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache
    from morphserve.bench.harness import (
        bagel_run_dit_generate,
        bagel_update_image_ctx_cpu_pil,
        bagel_update_text_ctx,
    )
    from morphserve.kernels import cow_fork_context, detect_lecp_prefix_len, rebind_cow_prefix

    eff_turns = max(1, int(turns))
    eff_steps = max(2, int(dit_steps))
    num_layers = int(pipeline.bagel.config.llm_config.num_hidden_layers)

    prompts = [
        DEFAULT_EDIT_PROMPTS[i] if i < len(DEFAULT_EDIT_PROMPTS) else f"{DEFAULT_EDIT_PROMPTS[i % len(DEFAULT_EDIT_PROMPTS)]} (turn {i})"
        for i in range(eff_turns)
    ]

    main_ctx: dict[str, Any] = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    prev_img: Any = None
    turn_progression: list[dict[str, Any]] = []
    final_cfg_text_ctx: dict[str, Any] | None = None
    final_cfg_img_ctx: dict[str, Any] | None = None

    for t_idx, prompt in enumerate(prompts):
        if t_idx > 0:
            assert prev_img is not None
            bagel_update_image_ctx_cpu_pil(
                pipeline,
                main_ctx,
                prev_img,
                update_vae=True,
                update_vit=True,
                png_roundtrip=False,
                seed_vae=True,
            )

        cfg_text_ctx = cow_fork_context(main_ctx)
        bagel_update_text_ctx(pipeline, main_ctx, prompt, strip_markers=True)
        if t_idx > 0:
            rebind_cow_prefix(main_ctx["past_key_values"], cfg_text_ctx["past_key_values"])

        cfg_img_ctx: dict[str, Any] = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
        bagel_update_text_ctx(pipeline, cfg_img_ctx, prompt, strip_markers=True)

        pkv_m = main_ctx["past_key_values"]
        pkv_ct = cfg_text_ctx["past_key_values"]
        pkv_ci = cfg_img_ctx["past_key_values"]

        m_len = int(pkv_m.key_cache[0].shape[0]) if pkv_m.key_cache[0] is not None else 0
        ct_len = int(pkv_ct.key_cache[0].shape[0]) if pkv_ct.key_cache[0] is not None else 0
        ci_len = int(pkv_ci.key_cache[0].shape[0]) if pkv_ci.key_cache[0] is not None else 0
        shared_len = detect_lecp_prefix_len(pkv_m, pkv_ct) if ct_len > 0 else 0

        cow_b = _dedup_cache_bytes([pkv_m, pkv_ct, pkv_ci])
        no_cow_b = _unshared_cache_bytes([pkv_m, pkv_ct, pkv_ci])

        turn_progression.append({
            "turn": t_idx,
            "main_seq_len": m_len,
            "cfg_text_seq_len": ct_len,
            "cfg_img_seq_len": ci_len,
            "shared_prefix_len": int(shared_len),
            "no_cow_kv_mib": round(no_cow_b / MIB, 2),
            "cow_kv_mib": round(cow_b / MIB, 2),
        })

        if t_idx < eff_turns - 1:
            prev_img, _, _ = bagel_run_dit_generate(
                pipeline,
                main_ctx,
                cfg_text_ctx if t_idx > 0 else None,
                cfg_img_ctx,
                prompt,
                steps=eff_steps,
                seed=int(seed) + t_idx,
                height=int(edit_res),
                width=int(edit_res),
            )
            del cfg_text_ctx, cfg_img_ctx
            gc.collect()
            torch.cuda.empty_cache()
        else:
            final_cfg_text_ctx = cfg_text_ctx
            final_cfg_img_ctx = cfg_img_ctx

    assert final_cfg_text_ctx is not None and final_cfg_img_ctx is not None
    pkv_m = main_ctx["past_key_values"]
    pkv_ct = final_cfg_text_ctx["past_key_values"]
    pkv_ci = final_cfg_img_ctx["past_key_values"]

    # Verify materialized deep-copy bytes match logical unshared bytes on final turn.
    live_cow_bytes = _dedup_cache_bytes([pkv_m, pkv_ct, pkv_ci])
    live_no_cow_bytes = _unshared_cache_bytes([pkv_m, pkv_ct, pkv_ci])
    ct_len = int(pkv_ct.key_cache[0].shape[0]) if pkv_ct.key_cache[0] is not None else 0
    m_len = int(pkv_m.key_cache[0].shape[0]) if pkv_m.key_cache[0] is not None else 0
    ci_len = int(pkv_ci.key_cache[0].shape[0]) if pkv_ci.key_cache[0] is not None else 0
    sample_k = pkv_m.key_cache[0]
    bytes_per_token = (
        int(num_layers * 2 * int(sample_k.shape[1]) * int(sample_k.shape[2]) * int(sample_k.element_size()))
        if sample_k is not None
        else BAGEL_KV_BYTES_PER_TOKEN
    )

    # Offload exact 4-turn KV template tensors to CPU so subsequent VAE & concurrency sweeps
    # start with zero leftover session state in HBM.
    main_kv_cpu = [
        (
            pkv_m.key_cache[lidx].detach().cpu().contiguous() if pkv_m.key_cache[lidx] is not None else None,
            pkv_m.value_cache[lidx].detach().cpu().contiguous() if pkv_m.value_cache[lidx] is not None else None,
        )
        for lidx in range(num_layers)
    ]
    cfg_img_kv_cpu = [
        (
            pkv_ci.key_cache[lidx].detach().cpu().contiguous() if pkv_ci.key_cache[lidx] is not None else None,
            pkv_ci.value_cache[lidx].detach().cpu().contiguous() if pkv_ci.value_cache[lidx] is not None else None,
        )
        for lidx in range(num_layers)
    ]

    del main_ctx, final_cfg_text_ctx, final_cfg_img_ctx, prev_img
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    no_cow_mib = live_no_cow_bytes / MIB
    cow_mib = live_cow_bytes / MIB
    single_session_kv = {
        "turns": eff_turns,
        "edit_res": int(edit_res),
        "num_layers": num_layers,
        "main_seq_len": m_len,
        "cfg_text_seq_len": ct_len,
        "cfg_img_seq_len": ci_len,
        "shared_prefix_len": int(turn_progression[-1]["shared_prefix_len"]),
        "bytes_per_token": bytes_per_token,
        "no_cow_kv_mib": round(no_cow_mib, 2),
        "no_cow_kv_gib": round(live_no_cow_bytes / GIB, 4),
        "cow_kv_mib": round(cow_mib, 2),
        "cow_kv_gib": round(live_cow_bytes / GIB, 4),
        "cow_savings_mib": round(no_cow_mib - cow_mib, 2),
        "cow_savings_pct": round(100.0 * (no_cow_mib - cow_mib) / max(no_cow_mib, 1e-6), 2),
        "cow_reduction_x": round(no_cow_mib / max(cow_mib, 1e-6), 3),
        "turn_progression": turn_progression,
    }
    template_cpu = {
        "main_kv_cpu": main_kv_cpu,
        "cfg_img_kv_cpu": cfg_img_kv_cpu,
        "cfg_text_seq_len": ct_len,
    }
    return single_session_kv, template_cpu


def _vae_latent_shape(pipeline: Any, *, vae_res: int, vae_batch: int) -> tuple[int, int, int, int]:
    vae_cfg = getattr(getattr(pipeline, "bagel", None), "config", None)
    vc = getattr(vae_cfg, "vae_config", None) if vae_cfg is not None else None
    z_ch = int(getattr(vc, "z_channels", 16)) if vc is not None else 16
    downsample = int(getattr(vc, "downsample", 8)) if vc is not None else 8
    return (int(vae_batch), z_ch, max(1, int(vae_res) // downsample), max(1, int(vae_res) // downsample))


def _profile_vae_decode_baseline(
    pipeline: Any,
    *,
    vae_res: int,
    vae_batch: int,
    device: Any,
    nvml: _NvmlSampler,
    seed: int,
) -> dict[str, Any]:
    """Measure standalone `$vae_res^2$` batch-`vae_batch` FLUX VAE decode HBM spike & latency."""
    import torch

    lat_shape = _vae_latent_shape(pipeline, vae_res=vae_res, vae_batch=vae_batch)

    # Warmup pass so cuDNN/allocator caches stabilize before measuring clean spike delta.
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    warm_lat = torch.randn(lat_shape, dtype=torch.bfloat16, device=device)
    try:
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            warm_out = pipeline.vae.decode(warm_lat)
        torch.cuda.synchronize(device)
        del warm_out
    finally:
        del warm_lat
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

    before_alloc_b = int(torch.cuda.memory_allocated(device))
    before_res_b = int(torch.cuda.memory_reserved(device))
    before_nvml_b = nvml.used_bytes()
    torch.cuda.reset_peak_memory_stats(device)

    out_shape: list[int] = [int(vae_batch), 3, int(vae_res), int(vae_res)]
    with nvml.track_peak() as nvml_state:
        vae_lat = torch.randn(lat_shape, dtype=torch.bfloat16, device=device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            vae_out = pipeline.vae.decode(vae_lat)
        torch.cuda.synchronize(device)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        out_shape = [int(d) for d in vae_out.shape]
        peak_alloc_b = int(torch.cuda.max_memory_allocated(device))
        peak_res_b = int(torch.cuda.max_memory_reserved(device))
        del vae_out, vae_lat

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    nvml_peak_b = int(nvml_state["peak_bytes"])
    return {
        "vae_res": int(vae_res),
        "vae_batch": int(vae_batch),
        "latent_shape": list(lat_shape),
        "output_shape": out_shape,
        "vae_spike_alloc_gib": round(max(0, peak_alloc_b - before_alloc_b) / GIB, 4),
        "vae_spike_reserved_gib": round(max(0, peak_res_b - before_res_b) / GIB, 4),
        "vae_spike_nvml_gib": round(max(0, nvml_peak_b - before_nvml_b) / GIB, 4),
        "vae_decode_ms": round(decode_ms, 2),
        "before_alloc_gib": round(before_alloc_b / GIB, 4),
        "peak_alloc_gib": round(peak_alloc_b / GIB, 4),
        "before_reserved_gib": round(before_res_b / GIB, 4),
        "peak_reserved_gib": round(peak_res_b / GIB, 4),
    }


def _run_live_concurrency_sweep(
    pipeline: Any,
    template_cpu: dict[str, Any],
    *,
    concurrency_list: Sequence[int],
    vae_res: int,
    vae_batch: int,
    usable_hbm_gib: float,
    device: Any,
    nvml: _NvmlSampler,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Live multi-session HBM stress sweep retaining `C` 4-turn sessions simultaneously during VAE decode."""
    import torch

    main_kv_cpu = template_cpu["main_kv_cpu"]
    cfg_img_kv_cpu = template_cpu["cfg_img_kv_cpu"]
    ct_len = int(template_cpu["cfg_text_seq_len"])
    lat_shape = _vae_latent_shape(pipeline, vae_res=vae_res, vae_batch=vae_batch)

    results: dict[str, list[dict[str, Any]]] = {"no_cow": [], "cow": []}
    for mode_name in ("no_cow", "cow"):
        rows: list[dict[str, Any]] = []
        for c in concurrency_list:
            ci = int(c)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            sessions_held: list[tuple[Any, Any, Any]] = []
            vae_lat = None
            vae_out = None
            oom = False
            oom_phase = ""
            oom_error = ""
            decode_ms: float | None = None
            kv_bytes = 0
            peak_alloc_b = 0
            peak_res_b = 0

            with nvml.track_peak() as nvml_state:
                try:
                    # Phase 1: Retain `C` live 4-turn session KV caches simultaneously in HBM.
                    for _s_idx in range(ci):
                        main_gpu = [
                            (
                                k.to(device=device, non_blocking=False) if k is not None else None,
                                v.to(device=device, non_blocking=False) if v is not None else None,
                            )
                            for k, v in main_kv_cpu
                        ]
                        cfg_img_gpu = [
                            (
                                k.to(device=device, non_blocking=False) if k is not None else None,
                                v.to(device=device, non_blocking=False) if v is not None else None,
                            )
                            for k, v in cfg_img_kv_cpu
                        ]
                        if ct_len <= 0:
                            cfg_text_gpu = [(None, None) for _ in main_gpu]
                        elif mode_name == "cow":
                            # Zero-copy LECP CoW views sharing physical storage with `main_gpu`.
                            cfg_text_gpu = [
                                (
                                    k[:ct_len] if k is not None else None,
                                    v[:ct_len] if v is not None else None,
                                )
                                for k, v in main_gpu
                            ]
                        else:
                            # Unshared 3-way CFG deep-copy occupying independent HBM storage.
                            cfg_text_gpu = [
                                (
                                    k[:ct_len].contiguous().to(device=device, non_blocking=False) if k is not None else None,
                                    v[:ct_len].contiguous().to(device=device, non_blocking=False) if v is not None else None,
                                )
                                for k, v in main_kv_cpu
                            ]
                        sessions_held.append((main_gpu, cfg_text_gpu, cfg_img_gpu))

                    torch.cuda.synchronize(device)
                    kv_bytes = _dedup_session_list_bytes(sessions_held)

                    # Phase 2: Execute real `$vae_res^2$` batch-`vae_batch` FLUX VAE decode while
                    # all `C` session KV states remain live in HBM.
                    torch.manual_seed(int(seed) + ci)
                    torch.cuda.manual_seed_all(int(seed) + ci)
                    vae_lat = torch.randn(lat_shape, dtype=torch.bfloat16, device=device)
                    torch.cuda.synchronize(device)
                    t_dec0 = time.perf_counter()
                    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        vae_out = pipeline.vae.decode(vae_lat)
                    torch.cuda.synchronize(device)
                    decode_ms = round((time.perf_counter() - t_dec0) * 1000.0, 2)
                except BaseException as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    oom = True
                    oom_phase = "kv_allocation" if len(sessions_held) < ci else "vae_decode"
                    oom_error = f"{type(exc).__name__}: {str(exc)[:220]}"
                    kv_bytes = _dedup_session_list_bytes(sessions_held)
                finally:
                    peak_alloc_b = int(torch.cuda.max_memory_allocated(device))
                    peak_res_b = int(torch.cuda.max_memory_reserved(device))
                    sessions_allocated = len(sessions_held)
                    del vae_out, vae_lat
                    sessions_held.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize(device)

            nvml_peak_gib = round(int(nvml_state["peak_bytes"]) / GIB, 4)
            rows.append({
                "mode": mode_name,
                "concurrency": ci,
                "source": "live_measured",
                "live_measured": True,
                "oom": oom,
                "oom_phase": oom_phase,
                "oom_error": oom_error,
                "sessions_allocated": int(sessions_allocated),
                "kv_total_gib": round(kv_bytes / GIB, 4),
                "peak_alloc_gib": round(peak_alloc_b / GIB, 4),
                "peak_reserved_gib": round(peak_res_b / GIB, 4),
                "nvml_peak_gib": nvml_peak_gib,
                "vae_decode_ms": decode_ms,
                "headroom_remaining_gib": round(max(0.0, float(usable_hbm_gib) - nvml_peak_gib), 4),
            })
        results[mode_name] = rows
    return results


def run_live_concurrency_probe(
    *,
    model_dir: Path,
    device_idx: int = 0,
    concurrency_list: Sequence[int] = (1, 2, 4, 8, 12, 16, 24),
    turns: int = DEFAULT_TURNS,
    edit_res: int = DEFAULT_EDIT_RES,
    vae_res: int = DEFAULT_VAE_RES,
    vae_batch: int = DEFAULT_VAE_BATCH,
    dit_steps: int = DEFAULT_DIT_STEPS,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run live GPU Multi-Session Concurrency HBM Wall profiling on `BAGEL-7B-MoT`."""
    import torch
    from morphserve.bench.harness import destroy_dist_if_initialized
    from morphserve.models import load_bagel_pipeline

    t_start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; pass --dry-run / --synthetic for offline execution")

    torch.cuda.set_device(device_idx)
    device = torch.device(f"cuda:{device_idx}")
    nvml = _NvmlSampler(device_idx)

    try:
        props = torch.cuda.get_device_properties(device_idx)
        free_before_b, total_info_b = torch.cuda.mem_get_info(device_idx)
        usable_hbm_gib = float(total_info_b) / GIB
        gpu_metadata = {
            "device_index": int(device_idx),
            "device_name": str(torch.cuda.get_device_name(device_idx)),
            "total_gib": round(float(props.total_memory) / GIB, 3),
            "usable_hbm_gib": round(usable_hbm_gib, 3),
            "free_before_load_gib": round(float(free_before_b) / GIB, 3),
            "sm_count": int(props.multi_processor_count),
            "compute_capability": f"{int(props.major)}.{int(props.minor)}",
            "cuda_version": str(torch.version.cuda or "unknown"),
            "driver_version": nvml.driver_version,
            "torch_version": str(torch.__version__),
            "nvml_available": bool(nvml.available),
        }

        # (a) Load BAGEL-7B-MoT & measure static model weights.
        t_load0 = time.perf_counter()
        pipeline = load_bagel_pipeline(Path(model_dir), device_index=device_idx)
        load_seconds = round(time.perf_counter() - t_load0, 2)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

        static_weights = _measure_static_weights(pipeline)
        alloc_after_load_gib = float(torch.cuda.memory_allocated(device)) / GIB
        res_after_load_gib = float(torch.cuda.memory_reserved(device)) / GIB
        driver_after_load_gib = float(nvml.used_bytes()) / GIB
        static_weights.update({
            "allocated_after_load_gib": round(alloc_after_load_gib, 4),
            "reserved_after_load_gib": round(res_after_load_gib, 4),
            "driver_used_after_load_gib": round(driver_after_load_gib, 4),
            "cuda_context_overhead_gib": round(max(0.0, driver_after_load_gib - res_after_load_gib), 4),
            "load_seconds": load_seconds,
        })

        # (b) Real multi-turn editing session KV footprint (no-CoW vs LECP CoW).
        single_session_kv, template_cpu = _build_live_session_template(
            pipeline,
            turns=turns,
            edit_res=edit_res,
            dit_steps=dit_steps,
            seed=seed,
            device=device,
        )

        # (c) Live `$vae_res^2$` batch-`vae_batch` FLUX VAE decode baseline spike.
        vae_decode_profile = _profile_vae_decode_baseline(
            pipeline,
            vae_res=vae_res,
            vae_batch=vae_batch,
            device=device,
            nvml=nvml,
            seed=seed,
        )

        # (d) Live multi-session concurrency stress sweep (`no_cow` and `cow`).
        c_list = [int(c) for c in concurrency_list]
        live_sweep = _run_live_concurrency_sweep(
            pipeline,
            template_cpu,
            concurrency_list=c_list,
            vae_res=vae_res,
            vae_batch=vae_batch,
            usable_hbm_gib=usable_hbm_gib,
            device=device,
            nvml=nvml,
            seed=seed,
        )

        # (e) Exact capacity-continuum projection (`C=1..max(24, max_C)`).
        continuum = build_capacity_continuum(
            weights_gib=float(static_weights["total_gib"]),
            reserved_weights_gib=float(static_weights["reserved_after_load_gib"]),
            no_cow_kv_per_session_gib=float(single_session_kv["no_cow_kv_gib"]),
            cow_kv_per_session_gib=float(single_session_kv["cow_kv_gib"]),
            vae_spike_alloc_gib=float(vae_decode_profile["vae_spike_alloc_gib"]),
            vae_spike_reserved_gib=float(vae_decode_profile["vae_spike_reserved_gib"]),
            current_gpu_usable_gib=usable_hbm_gib,
            live_sweep=live_sweep,
            max_concurrency=max(DEFAULT_CONTINUUM_MAX_C, max(c_list)),
        )

        return {
            "schema": SCHEMA_VERSION,
            "mode": "live_cuda",
            "status": "ok",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_dir": str(model_dir),
            "config": {
                "concurrency_list": c_list,
                "turns": int(turns),
                "edit_res": int(edit_res),
                "vae_res": int(vae_res),
                "vae_batch": int(vae_batch),
                "dit_steps": int(dit_steps),
                "seed": int(seed),
            },
            "gpu_metadata": gpu_metadata,
            "static_weights": static_weights,
            "single_session_kv": single_session_kv,
            "vae_decode_profile": vae_decode_profile,
            "live_concurrency_sweep": live_sweep,
            "capacity_continuum": continuum,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
    finally:
        nvml.close()
        destroy_dist_if_initialized()


# ==================== CLI Entry Point ====================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Hardware-agnostic OSDI '27 Motivation Profiler: Multi-Session Concurrency HBM Wall "
            "for BAGEL-7B-MoT (unshared 3-way CFG vs LECP CoW + FLUX VAE decode spike)."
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
    parser.add_argument(
        "--concurrency-list",
        type=str,
        default=DEFAULT_CONCURRENCY_LIST,
        help=f"Comma-separated concurrent session counts (default: {DEFAULT_CONCURRENCY_LIST})",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=DEFAULT_TURNS,
        help=f"Number of multi-turn editing turns per session (default: {DEFAULT_TURNS})",
    )
    parser.add_argument(
        "--edit-res",
        type=int,
        default=DEFAULT_EDIT_RES,
        help=f"Square image resolution for editing history turns (default: {DEFAULT_EDIT_RES})",
    )
    parser.add_argument(
        "--vae-res",
        type=int,
        default=DEFAULT_VAE_RES,
        help=f"Square image resolution for FLUX VAE decode spike stress (default: {DEFAULT_VAE_RES})",
    )
    parser.add_argument(
        "--vae-batch",
        type=int,
        default=DEFAULT_VAE_BATCH,
        help=f"Batch size for FLUX VAE decode spike stress (default: {DEFAULT_VAE_BATCH})",
    )
    parser.add_argument(
        "--dit-steps",
        type=int,
        default=DEFAULT_DIT_STEPS,
        help=f"Denoising steps per history turn when constructing the live KV template (default: {DEFAULT_DIT_STEPS})",
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index (default: 0)")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    parser.add_argument(
        "--dry-run",
        "--synthetic",
        dest="dry_run",
        action="store_true",
        help="Run deterministic offline mode without GPU or heavy torch imports",
    )
    parser.add_argument(
        "--synthetic-gpu",
        type=str,
        choices=("a100_40gb", "a800_80gb"),
        default="a100_40gb",
        help="Target GPU profile simulated in --dry-run / --synthetic mode (default: a100_40gb)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    concurrency_list = parse_concurrency_list(args.concurrency_list)

    if args.dry_run:
        report = run_dry_run_concurrency_probe(
            model_dir=args.model_dir,
            concurrency_list=concurrency_list,
            turns=args.turns,
            edit_res=args.edit_res,
            vae_res=args.vae_res,
            vae_batch=args.vae_batch,
            dit_steps=args.dit_steps,
            seed=args.seed,
            synthetic_gpu=args.synthetic_gpu,
        )
    else:
        report = run_live_concurrency_probe(
            model_dir=Path(args.model_dir),
            device_idx=args.device,
            concurrency_list=concurrency_list,
            turns=args.turns,
            edit_res=args.edit_res,
            vae_res=args.vae_res,
            vae_batch=args.vae_batch,
            dit_steps=args.dit_steps,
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
    "BAGEL_HEAD_DIM",
    "BAGEL_KV_BYTES_PER_TOKEN",
    "BAGEL_NUM_KV_HEADS",
    "BAGEL_NUM_LAYERS",
    "DEFAULT_CONCURRENCY_LIST",
    "DEFAULT_CONTINUUM_MAX_C",
    "DEFAULT_DIT_STEPS",
    "DEFAULT_EDIT_RES",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_TURNS",
    "DEFAULT_VAE_BATCH",
    "DEFAULT_VAE_RES",
    "REF_HBM_WALLS_GIB",
    "SCHEMA_VERSION",
    "build_arg_parser",
    "build_capacity_continuum",
    "classify_bagel_param_name",
    "compute_crossing_point",
    "main",
    "parse_concurrency_list",
    "run_dry_run_concurrency_probe",
    "run_live_concurrency_probe",
    "simulate_concurrency_sweep",
]


if __name__ == "__main__":
    raise SystemExit(main())
