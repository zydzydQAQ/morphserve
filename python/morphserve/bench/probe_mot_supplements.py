"""OSDI '27 Motivation Supplement Probes (S1, S3, S4) on Live A100 Hardware.

Subcommands (`--mode`):
  - `vmm-carve-bench` (S1 Part B):
      Direct TriPoolVMM 64 MiB -> 32x2 MiB carve latency, native vs. bundled
      32x2 MiB super-slot Arena-2 acquire latency, and 500-cycle churn/fragmentation
      stability with zero-leak verification.
  - `whole-turn-1024-and-ivlu` (S4):
      (a) BAGEL-7B-MoT 28-layer CUDA-event duration distribution & CV at 512^2 and 1024^2;
      (b) BAGEL 4-arm preemption comparison with long AR (128 tok, 2 staggered AR streams)
          at 512^2 (20 steps) and 1024^2 (10 steps), quantifying whole-turn TTFT blocking
          and mid-generation DiT freeze (`max_dit_inter_step_gap_ms`, `dit_wall_ms`);
      (c) InternVL-U live unloaded AR TPOT + 20-block diffusion step/block granularity
          & CV at 512^2 and 1024^2.
  - `singlehop-8gpu-crossover` (S3):
      8xA100 DirectNcclMesh single-hop (zero gamma=2) transfer latency & effective BW
      across real CPTG state payloads (0.44 MiB InternVL-U bridge, 4.92 MiB BAGEL T0,
      977.92 MiB BAGEL T3 CoW, 1302.77 MiB BAGEL T3 24K, 1953.55 MiB BAGEL T3 No-CoW)
      under solo 1-pair and contended 4-pair intra-half / cross-socket regimes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

MIB = 1024**2
GIB = 1024**3


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "std": 0.0, "cv_pct": 0.0, "min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    s = sorted(float(x) for x in vals)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n
    std = math.sqrt(var)

    def _pct(p: float) -> float:
        idx = (p / 100.0) * (n - 1)
        lo, hi = int(math.floor(idx)), int(math.ceil(idx))
        frac = idx - lo
        return s[lo] * (1.0 - frac) + s[hi] * frac

    return {
        "count": n,
        "mean": round(mean, 3),
        "std": round(std, 3),
        "cv_pct": round(100.0 * std / mean, 2) if mean > 1e-9 else 0.0,
        "min": round(s[0], 3),
        "p50": round(_pct(50.0), 3),
        "p95": round(_pct(95.0), 3),
        "p99": round(_pct(99.0), 3),
        "max": round(s[-1], 3),
    }


def _write_json(path: Path | None, payload: dict[str, Any]) -> None:
    txt = json.dumps(payload, indent=2) + "\n"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(txt, encoding="utf-8")


# ==============================================================================
# S1 Part B: TriPoolVMM Carve / Bundle Latency & 500-Cycle Fragmentation Stability
# ==============================================================================


def run_vmm_carve_bench(*, carve_iters: int = 20, bundle_iters: int = 20, churn_cycles: int = 500) -> dict[str, Any]:
    import torch
    from morphserve.vmm import TriPoolVMM

    torch.cuda.set_device(0)
    _ = torch.zeros(1, device="cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free_before_all, total_bytes = torch.cuda.mem_get_info(0)

    # 1. Native 64 MiB super-handle Arena-2 acquire baseline (64 MiB, 1024 MiB, 4096 MiB)
    native_results: dict[str, Any] = {}
    vmm_nat = TriPoolVMM(
        device=0,
        super_pool_mib=4096,
        fine_kv_pool_mib=64,
        super_handle_mib=64,
        transient_va_gib=6,
        kv_va_gib=2,
        allow_overflow=False,
    )
    try:
        for sz_mib in (64, 1024, 4096):
            acq_ms: list[float] = []
            unmap_ms: list[float] = []
            for it in range(-3, bundle_iters):
                t0 = time.perf_counter()
                with vmm_nat.transient_scope():
                    _ = vmm_nat.allocate_transient_mib(sz_mib)
                    t1 = time.perf_counter()
                t2 = time.perf_counter()
                if it >= 0:
                    acq_ms.append((t1 - t0) * 1000.0)
                    unmap_ms.append((t2 - t1) * 1000.0)
            st = vmm_nat.stats_dict()
            native_results[f"{sz_mib}mib"] = {
                "acquire_ms": _stats(acq_ms),
                "release_unmap_ms": _stats(unmap_ms),
                "fine_to_super_bundles_total": int(st.get("fine_to_super_bundles", 0)),
                "overflow_creates": int(st.get("overflow_creates", 0)),
            }
    finally:
        vmm_nat.shutdown()

    # 2. Direct 64 MiB -> 32x2 MiB carve latency & 32x2 MiB -> 64 MiB bundle acquire latency
    # Pool has 16 x 64 MiB = 1024 MiB super handles + 64 MiB (32 pages) base fine pool.
    # Exhausting base fine pool then allocating 16 x 64 MiB KV forces 16 super->fine carves
    # (draining free_super_handles to 0). Freeing all KV leaves 17 x 32 = 544 fine pages
    # so subsequent 64/1024 MiB Arena-2 transient acquires MUST bundle 32x2 MiB fine pages.
    carve_count = min(max(8, int(carve_iters)), 20)
    pool_super_mib = carve_count * 64
    vmm_cb = TriPoolVMM(
        device=0,
        super_pool_mib=pool_super_mib,
        fine_kv_pool_mib=64,
        super_handle_mib=64,
        transient_va_gib=4,
        kv_va_gib=4,
        allow_overflow=False,
    )
    carve_lat_ms: list[float] = []
    bundled_results: dict[str, Any] = {}
    try:
        sid = vmm_cb.kv_session_create()
        base_rid = vmm_cb.kv_region_alloc(64 * MIB, session_id=sid)
        vmm_cb.kv_region_ensure(base_rid, 64 * MIB)
        st0 = vmm_cb.stats_dict()
        carves_before = int(st0.get("super_to_fine_carves", 0))

        carved_rids: list[int] = []
        for _ in range(carve_count):
            rid = vmm_cb.kv_region_alloc(64 * MIB, session_id=sid)
            c_prev = int(vmm_cb.stats_dict().get("super_to_fine_carves", 0))
            t0 = time.perf_counter()
            vmm_cb.kv_region_ensure(rid, 64 * MIB)
            t1 = time.perf_counter()
            c_now = int(vmm_cb.stats_dict().get("super_to_fine_carves", 0))
            if c_now > c_prev:
                carve_lat_ms.append((t1 - t0) * 1000.0)
            carved_rids.append(rid)

        st_carved = vmm_cb.stats_dict()
        total_carves = int(st_carved.get("super_to_fine_carves", 0)) - carves_before
        free_super_after_carve = int(st_carved.get("super_pool_free_handles", -1))

        # Free all KV regions -> fine pages stay in free_fine_handles_, ready for VA super-slot bundling
        vmm_cb.kv_regions_free_batch([base_rid, *carved_rids])
        vmm_cb.kv_session_destroy(sid)
        st_freed = vmm_cb.stats_dict()

        for sz_mib in (64, 1024):
            acq_ms = []
            unmap_ms = []
            b_start = int(vmm_cb.stats_dict().get("fine_to_super_bundles", 0))
            for it in range(-3, bundle_iters):
                t0 = time.perf_counter()
                with vmm_cb.transient_scope():
                    _ = vmm_cb.allocate_transient_mib(sz_mib)
                    t1 = time.perf_counter()
                t2 = time.perf_counter()
                if it >= 0:
                    acq_ms.append((t1 - t0) * 1000.0)
                    unmap_ms.append((t2 - t1) * 1000.0)
            st_b = vmm_cb.stats_dict()
            bundled_results[f"{sz_mib}mib"] = {
                "acquire_ms": _stats(acq_ms),
                "release_unmap_ms": _stats(unmap_ms),
                "fine_to_super_bundles_delta": int(st_b.get("fine_to_super_bundles", 0)) - b_start,
                "overflow_creates": int(st_b.get("overflow_creates", 0)),
            }
    finally:
        vmm_cb.shutdown()

    # 3. 500-cycle alternating KV + Arena-2 transient churn (long-run fragmentation check)
    vmm_churn = TriPoolVMM(
        device=0,
        super_pool_mib=2048,
        fine_kv_pool_mib=256,
        super_handle_mib=64,
        transient_va_gib=4,
        kv_va_gib=4,
        allow_overflow=False,
    )
    churn_transient_acq_ms: list[float] = []
    churn_kv_alloc_ms: list[float] = []
    carves_at_50 = 0
    bundles_at_50 = 0
    try:
        for cyc in range(int(churn_cycles)):
            sid = vmm_churn.kv_session_create()
            tk0 = time.perf_counter()
            rids = [vmm_churn.kv_region_alloc(128 * MIB, session_id=sid) for _ in range(4)]
            for r in rids:
                vmm_churn.kv_region_ensure(r, 128 * MIB)
            tk1 = time.perf_counter()
            churn_kv_alloc_ms.append((tk1 - tk0) * 1000.0)

            tt0 = time.perf_counter()
            with vmm_churn.transient_scope():
                _ = vmm_churn.allocate_transient_mib(1024)
                tt1 = time.perf_counter()
            churn_transient_acq_ms.append((tt1 - tt0) * 1000.0)

            vmm_churn.kv_regions_free_batch(rids)
            vmm_churn.kv_session_destroy(sid)

            if cyc == 49:
                st50 = vmm_churn.stats_dict()
                carves_at_50 = int(st50.get("super_to_fine_carves", 0))
                bundles_at_50 = int(st50.get("fine_to_super_bundles", 0))

        st_end = vmm_churn.stats_dict()
    finally:
        vmm_churn.shutdown()

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free_after_all, _ = torch.cuda.mem_get_info(0)
    residual_bytes = int(free_before_all) - int(free_after_all)

    early_50 = _stats(churn_transient_acq_ms[:50])
    late_50 = _stats(churn_transient_acq_ms[-50:])
    total_carves_churn = int(st_end.get("super_to_fine_carves", 0))
    passed = bool(
        total_carves == carve_count
        and free_super_after_carve == 0
        and bundled_results["1024mib"]["fine_to_super_bundles_delta"] > 0
        and int(st_end.get("overflow_creates", 1)) == 0
        and abs(residual_bytes) <= 2 * MIB
    )
    return {
        "schema": "morphserve.motivation.vmm_carve_bundle_stability.v1",
        "status": "ok" if passed else "failed",
        "passed": passed,
        "device_name": torch.cuda.get_device_name(0),
        "total_memory_bytes": int(total_bytes),
        "residual_memory_delta_bytes": residual_bytes,
        "native_64mib_transient": native_results,
        "carve_64mib_to_32x2mib": {
            "carves_triggered": total_carves,
            "free_super_after_carve": free_super_after_carve,
            "free_fine_after_kv_release": int(st_freed.get("fine_pool_free_pages", 0)),
            "latency_ms": _stats(carve_lat_ms),
        },
        "bundled_32x2mib_transient": bundled_results,
        "churn_500_cycles": {
            "cycles": int(churn_cycles),
            "kv_512mib_alloc_ms": _stats(churn_kv_alloc_ms),
            "transient_1024mib_early50_ms": early_50,
            "transient_1024mib_late50_ms": late_50,
            "late_vs_early_p50_ratio": round(late_50["p50"] / max(early_50["p50"], 1e-6), 3),
            "carves_first_50": carves_at_50,
            "carves_total": total_carves_churn,
            "carves_after_warmup_50": total_carves_churn - carves_at_50,
            "bundles_first_50": bundles_at_50,
            "bundles_total": int(st_end.get("fine_to_super_bundles", 0)),
            "overflow_creates": int(st_end.get("overflow_creates", 0)),
            "super_handles_remaining": int(st_end.get("super_pool_free_handles", 0)),
            "fine_pages_remaining": int(st_end.get("fine_pool_free_pages", 0)),
        },
    }


# ==============================================================================
# S4: BAGEL 1024^2 + Long-AR (128 tok) Whole-Turn Double-Kill + 28L CV + InternVL-U Profile
# ==============================================================================


def _profile_bagel_layers_cuda_events(
    pipeline: Any, main_ctx: Any, cfg_text_ctx: Any, cfg_img_ctx: Any, prompt: str, *, height: int, width: int, steps: int
) -> dict[str, Any]:
    import torch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    layers = list(pipeline.bagel.language_model.model.layers)
    num_layers = len(layers)

    def _make_prep(steps_n: int) -> dict[str, Any]:
        sampling = OmniDiffusionSamplingParams(
            height=height,
            width=width,
            num_inference_steps=steps_n,
            seed=52,
            extra_args={
                "cfg_text_scale": 4.0,
                "cfg_img_scale": 1.5,
                # Force active 3-way CFG on every measured step for pure layer-duration CV
                "cfg_interval": [0.0, 1.0],
                "cfg_renorm_type": "global",
                "cfg_renorm_min": 0.0,
                "timestep_shift": 3.0,
            },
        )
        sampling.past_key_values = main_ctx["past_key_values"]
        sampling.kv_metadata = {"ropes": main_ctx["ropes"], "image_shape": [height, width]}
        sampling.cfg_text_past_key_values = cfg_text_ctx["past_key_values"]
        sampling.cfg_text_kv_metadata = {"ropes": cfg_text_ctx["ropes"], "image_shape": [height, width]}
        sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
        sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [height, width]}
        with torch.inference_mode():
            return pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True)

    # Warmup 2 steps at this resolution
    prep_w = _make_prep(2)
    gp_w = prep_w["gen_params"]
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        pipeline.bagel.generate_image(
            past_key_values=prep_w["gen_context"]["past_key_values"],
            cfg_text_past_key_values=prep_w["cfg_text_context"]["past_key_values"],
            cfg_img_past_key_values=prep_w["cfg_img_context"]["past_key_values"],
            num_timesteps=gp_w.num_timesteps,
            timestep_shift=gp_w.timestep_shift,
            cfg_text_scale=gp_w.cfg_text_scale,
            cfg_img_scale=gp_w.cfg_img_scale,
            cfg_interval=gp_w.cfg_interval,
            cfg_renorm_min=gp_w.cfg_renorm_min,
            cfg_renorm_type=gp_w.cfg_renorm_type,
            **prep_w["generation_input"],
            cfg_text_packed_position_ids=prep_w["cfg_text_packed_position_ids"],
            cfg_img_packed_position_ids=prep_w["cfg_img_packed_position_ids"],
            return_trajectory_latents=False,
            scheduler=pipeline.scheduler,
            scheduler_kwargs=pipeline.scheduler_kwargs,
        )
    del prep_w
    torch.cuda.synchronize()

    events: list[tuple[int, Any, Any]] = []
    pending_start: dict[int, Any] = {}
    handles: list[Any] = []

    def _make_pre(lid: int):
        def _pre(_mod: Any, _inp: Any) -> None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            pending_start[lid] = ev
        return _pre

    def _make_post(lid: int):
        def _post(_mod: Any, _inp: Any, _out: Any) -> None:
            ev_s = pending_start.pop(lid, None)
            if ev_s is not None:
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_e.record()
                events.append((lid, ev_s, ev_e))
        return _post

    for i, lay in enumerate(layers):
        handles.append(lay.register_forward_pre_hook(_make_pre(i)))
        handles.append(lay.register_forward_hook(_make_post(i)))

    prep = _make_prep(steps)
    gp = prep["gen_params"]
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pipeline.bagel.generate_image(
                past_key_values=prep["gen_context"]["past_key_values"],
                cfg_text_past_key_values=prep["cfg_text_context"]["past_key_values"],
                cfg_img_past_key_values=prep["cfg_img_context"]["past_key_values"],
                num_timesteps=gp.num_timesteps,
                timestep_shift=gp.timestep_shift,
                cfg_text_scale=gp.cfg_text_scale,
                cfg_img_scale=gp.cfg_img_scale,
                cfg_interval=gp.cfg_interval,
                cfg_renorm_min=gp.cfg_renorm_min,
                cfg_renorm_type=gp.cfg_renorm_type,
                **prep["generation_input"],
                cfg_text_packed_position_ids=prep["cfg_text_packed_position_ids"],
                cfg_img_packed_position_ids=prep["cfg_img_packed_position_ids"],
                return_trajectory_latents=False,
                scheduler=pipeline.scheduler,
                scheduler_kwargs=pipeline.scheduler_kwargs,
            )
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        for h in handles:
            h.remove()
        del prep

    call_ms_all = [float(s.elapsed_time(e)) for _, s, e in events]
    num_passes = len(events) // num_layers
    pass_layer_lists: list[list[float]] = []
    pass_totals_ms: list[float] = []
    for p_idx in range(num_passes):
        chunk = events[p_idx * num_layers : (p_idx + 1) * num_layers]
        dts = [float(s.elapsed_time(e)) for _, s, e in chunk]
        pass_layer_lists.append(dts)
        pass_totals_ms.append(sum(dts))

    # All passes in cfg_interval=[0.0, 1.0] are full 3-way CFG passes
    max_pass = max(pass_totals_ms) if pass_totals_ms else 0.0
    active_passes = [dts for dts, tot in zip(pass_layer_lists, pass_totals_ms) if tot >= 0.85 * max_pass]
    active_layer_samples = [x for dts in active_passes for x in dts]
    active_per_layer_mean = [
        round(sum(p[i] for p in active_passes) / max(1, len(active_passes)), 3)
        for i in range(num_layers)
    ] if active_passes else []

    return {
        "resolution": f"{height}x{width}",
        "steps": int(steps),
        "cfg_interval": [0.0, 1.0],
        "num_layers": num_layers,
        "total_wall_ms": round(wall_ms, 2),
        "total_layer_calls": len(events),
        "num_28layer_passes": num_passes,
        "active_passes_count": len(active_passes),
        "all_calls_ms": _stats(call_ms_all),
        "active_pass_layer_ms": _stats(active_layer_samples),
        "active_pass_total_ms": _stats([sum(p) for p in active_passes]),
        "per_layer_mean_ms": active_per_layer_mean,
        "spatial_across_28_layers_ms": _stats(active_per_layer_mean),
        "pass_totals_ms": [round(x, 2) for x in pass_totals_ms],
    }


def _run_bagel_long_ar_arms(
    pipeline: Any,
    interceptor: Any,
    main_ctx: Any,
    cfg_text_ctx: Any,
    cfg_img_ctx: Any,
    ar_base_1: Any,
    ar_base_2: Any,
    dit_prompt: str,
    *,
    height: int,
    width: int,
    steps: int,
    ar_tokens: int,
    tpot_slo_ms: float,
    arrive_offsets_ms: tuple[float, float],
) -> dict[str, Any]:
    import torch
    from morphserve.bench.exactness import pil_sha256
    from morphserve.bench.harness import bagel_run_dit_generate
    from morphserve.bench.validate_module4_preemption import _make_ar_task
    from morphserve.worker import UnifiedPreemptiveScheduler

    # Warmup at this resolution
    _ = bagel_run_dit_generate(
        pipeline, main_ctx, cfg_text_ctx, cfg_img_ctx, dit_prompt,
        steps=2, seed=52, height=height, width=width, sync_before=True, sync_after=True,
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ref_img, _, _ = bagel_run_dit_generate(
        pipeline, main_ctx, cfg_text_ctx, cfg_img_ctx, dit_prompt,
        steps=steps, seed=52, height=height, width=width, sync_before=False, sync_after=False,
    )
    torch.cuda.synchronize()
    solo_dit_ms = (time.perf_counter() - t0) * 1000.0
    ref_sha = pil_sha256(ref_img)

    init_layer_ms = 41.0 if height >= 1024 else 10.5
    arms = (
        ("layer_chunk_b1_uncoalesced", "layer_chunk", 1),
        ("layer_chunk_b2_coalesced", "layer_chunk", 8),
        ("step_preemptive_1tok", "step_preemptive", 8),
        ("step_preemptive_whole_turn", "step_preemptive_whole_turn", 8),
    )

    # Track inter-step wall gaps via UnifiedPreemptiveScheduler.on_dit_step_done
    arm_rows: list[dict[str, Any]] = []
    for label, mode, max_cap in arms:
        step_times: list[float] = []

        sched = UnifiedPreemptiveScheduler(
            pipeline,
            mode=mode,
            tpot_slo_ms=tpot_slo_ms,
            guard_ms=12.0,
            init_layer_ms=init_layer_ms,
            init_ar_step_ms=50.7,
            max_microbatch_cap=max_cap,
            on_dit_step_done=lambda: step_times.append(time.perf_counter()),
        )
        t_ar1 = _make_ar_task(pipeline, ar_base_1, f"{label}_ar1", ar_tokens, tpot_slo_ms)
        t_ar2 = _make_ar_task(pipeline, ar_base_2, f"{label}_ar2", ar_tokens, tpot_slo_ms)
        sched.schedule_ar_arrival(arrive_offsets_ms[0] / 1000.0, t_ar1)
        sched.schedule_ar_arrival(arrive_offsets_ms[1] / 1000.0, t_ar2)

        torch.cuda.synchronize()
        t_start = time.perf_counter()
        step_times.append(t_start)
        with interceptor.generation_session(scheduler=sched, use_cfg_patch=True):
            img, _, _ = bagel_run_dit_generate(
                pipeline, main_ctx, cfg_text_ctx, cfg_img_ctx, dit_prompt,
                steps=steps, seed=52, height=height, width=width, sync_before=False, sync_after=False,
            )
            torch.cuda.synchronize()
            dit_done_t = time.perf_counter()
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                sched.drain_remaining_ar_tasks()
        torch.cuda.synchronize()
        wall_end_t = time.perf_counter()

        dit_wall_ms = (dit_done_t - t_start) * 1000.0
        total_wall_ms = (wall_end_t - t_start) * 1000.0
        inter_step_gaps_ms = [
            (step_times[i] - step_times[i - 1]) * 1000.0 for i in range(1, len(step_times))
        ]
        all_tpots = t_ar1.inter_token_latencies_ms() + t_ar2.inter_token_latencies_ms()
        tpot_st = _stats(all_tpots)
        ttft_1, ttft_2 = float(t_ar1.ttft_ms()), float(t_ar2.ttft_ms())
        ttft_max = max(ttft_1, ttft_2)
        slo_pct = round(100.0 * sum(1 for x in all_tpots if x <= tpot_slo_ms) / max(1, len(all_tpots)), 1)
        arm_rows.append({
            "arm": label,
            "mode": mode,
            "max_microbatch_cap": max_cap,
            "ar1_tokens_emitted": len(t_ar1.generated_token_ids),
            "ar2_tokens_emitted": len(t_ar2.generated_token_ids),
            "ar1_ttft_ms": round(ttft_1, 2),
            "ar2_ttft_ms": round(ttft_2, 2),
            "ar_ttft_max_ms": round(ttft_max, 2),
            "ttft_meets_250ms_text_slo": bool(ttft_max <= 250.0),
            "ar_tpot_p50_ms": tpot_st["p50"],
            "ar_tpot_p95_ms": tpot_st["p95"],
            "ar_tpot_p99_ms": tpot_st["p99"],
            "ar_tpot_max_ms": tpot_st["max"],
            "tpot_slo_attainment_pct": slo_pct,
            "dit_wall_ms": round(dit_wall_ms, 2),
            "dit_slowdown_vs_solo_x": round(dit_wall_ms / max(solo_dit_ms, 1e-6), 3),
            "max_dit_inter_step_gap_ms": round(max(inter_step_gaps_ms) if inter_step_gaps_ms else 0.0, 2),
            "median_dit_inter_step_gap_ms": _stats(inter_step_gaps_ms)["p50"],
            "total_wall_ms": round(total_wall_ms, 2),
            "yield_count": int(sched.yield_count),
            "batched_ar_yields": int(sched.batched_ar_yields),
            "max_microbatch_size": int(sched.max_microbatch_size),
            "dit_bit_exact": bool(pil_sha256(img) == ref_sha),
        })
        del img, t_ar1, t_ar2, sched
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "resolution": f"{height}x{width}",
        "steps": int(steps),
        "ar_tokens": int(ar_tokens),
        "tpot_slo_ms": float(tpot_slo_ms),
        "arrive_offsets_ms": list(arrive_offsets_ms),
        "solo_dit_ms": round(solo_dit_ms, 2),
        "arms": arm_rows,
    }


def _profile_internvl_u_granularity(
    *, ivlu_dir: Path, vendor_dir: Path, bench_root: Path, steps: int = 16
) -> dict[str, Any]:
    import torch
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.models.internvl_u_adapter import InternVLUCPTGAdapter
    from morphserve.models.internvl_u_loader import build_internvlu_decoder_partition

    pol = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=1, model_family="internvl_u", vendor_dir=str(vendor_dir)
    )
    adapter = InternVLUCPTGAdapter(rank=0, policy=pol, model_dir=ivlu_dir, bench_root=bench_root, device_index=0)
    try:
        adapter.attach_expert_mirror(None, populate=True)
        adapter.bind_runtime_resources()
        if adapter.pager is not None:
            adapter.pager.set_residency_alpha(1.0)

        # 1. Unloaded AR TPOT & TTFT (32 tokens, 1 warmup + 3 trials)
        ar_prompt = "Explain how fine-grained preemption protects autoregressive decoding latency during diffusion."
        adapter.prepare_turn("ivlu_ar_warm", {"prompt": ar_prompt, "prepare_for_dit": False})
        _ = adapter.decode_ar("ivlu_ar_warm", max_tokens=16)
        adapter.release_context("ivlu_ar_warm")

        ar_ttfts: list[float] = []
        ar_tpots: list[float] = []
        ar_tok_counts: list[int] = []
        for t_i in range(3):
            cid = f"ivlu_ar_{t_i}"
            adapter.prepare_turn(cid, {"prompt": ar_prompt, "prepare_for_dit": False})
            res = adapter.decode_ar(cid, max_tokens=32)
            adapter.release_context(cid)
            ar_tok_counts.append(int(res.get("tokens", 0)))
            if res.get("ttft_ms") is not None:
                ar_ttfts.append(float(res["ttft_ms"]))
            if isinstance(res.get("tpots_ms"), list):
                ar_tpots.extend(float(x) for x in res["tpots_ms"])
        ar_tpot_p50 = _stats(ar_tpots)["p50"]
        ar_slo_2x = round(2.0 * ar_tpot_p50, 2)

        # 2. Diffusion 20-block per-block & per-step CUDA-event profile at 512^2 and 1024^2
        part = build_internvlu_decoder_partition(adapter.pipe)
        blocks = list(part.hook_modules)
        num_blocks = len(blocks)
        dit_prompt = "A crisp architectural photograph of a modern glass pavilion beside a calm lake."

        res_profiles: dict[str, Any] = {}
        for res_px in (512, 1024):
            # Warmup
            adapter.prepare_turn(f"ivlu_w_{res_px}", {"prompt": dit_prompt, "prepare_for_dit": True, "height": res_px, "width": res_px})
            _ = adapter.generate_dit(f"ivlu_w_{res_px}", {"ctx_id": f"ivlu_w_{res_px}", "prompt": dit_prompt, "height": res_px, "width": res_px, "dit_steps": 2, "seed": 42})
            adapter.release_context(f"ivlu_w_{res_px}")

            events: list[tuple[int, Any, Any]] = []
            pending: dict[int, Any] = {}
            handles: list[Any] = []

            def _mk_pre(bid: int):
                def _pre(_m: Any, _i: Any) -> None:
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    pending[bid] = ev
                return _pre

            def _mk_post(bid: int):
                def _post(_m: Any, _i: Any, _o: Any) -> None:
                    ev_s = pending.pop(bid, None)
                    if ev_s is not None:
                        ev_e = torch.cuda.Event(enable_timing=True)
                        ev_e.record()
                        events.append((bid, ev_s, ev_e))
                return _post

            for bi, blk in enumerate(blocks):
                handles.append(blk.register_forward_pre_hook(_mk_pre(bi)))
                handles.append(blk.register_forward_hook(_mk_post(bi)))

            cid = f"ivlu_dit_{res_px}"
            adapter.prepare_turn(cid, {"prompt": dit_prompt, "prepare_for_dit": True, "height": res_px, "width": res_px})
            try:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = adapter.generate_dit(cid, {"ctx_id": cid, "prompt": dit_prompt, "height": res_px, "width": res_px, "dit_steps": steps, "seed": 42})
                torch.cuda.synchronize()
                dit_total_ms = (time.perf_counter() - t0) * 1000.0
            finally:
                for h in handles:
                    h.remove()
                adapter.release_context(cid)

            block_dts = [float(s.elapsed_time(e)) for _, s, e in events]
            num_passes = len(events) // max(1, num_blocks)
            step_dts = [
                sum(block_dts[p * num_blocks : (p + 1) * num_blocks])
                for p in range(num_passes)
            ]
            # Per-block means across passes
            per_block_mean = [
                round(sum(block_dts[p * num_blocks + bi] for p in range(num_passes)) / max(1, num_passes), 3)
                for bi in range(num_blocks)
            ] if num_passes > 0 else []

            blk_st = _stats(block_dts)
            stp_st = _stats(step_dts)
            res_profiles[f"{res_px}x{res_px}"] = {
                "steps": int(steps),
                "num_blocks": num_blocks,
                "num_step_passes": num_passes,
                "dit_total_ms": round(dit_total_ms, 2),
                "block_ms": blk_st,
                "step_ms": stp_st,
                "per_block_mean_ms": per_block_mean,
                "spatial_across_blocks_ms": _stats(per_block_mean),
                "step_to_ar_2x_slo_ratio": round(stp_st["p50"] / max(ar_slo_2x, 1e-6), 2),
                "block_to_ar_2x_slo_ratio": round(blk_st["p50"] / max(ar_slo_2x, 1e-6), 3),
            }

        return {
            "status": "ok",
            "model": "InternVL-U",
            "ar_trial_token_counts": ar_tok_counts,
            "ar_unloaded_ttft_ms": _stats(ar_ttfts),
            "ar_unloaded_tpot_ms": _stats(ar_tpots),
            "ar_tpot_2x_slo_ms": ar_slo_2x,
            "dit_profiles": res_profiles,
        }
    finally:
        adapter.close()
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_whole_turn_1024_and_ivlu_probe(
    *,
    bagel_dir: Path,
    ivlu_dir: Path,
    vendor_dir: Path,
    bench_root: Path,
    ar_tokens: int = 128,
    tpot_slo_ms: float = 101.4,
) -> dict[str, Any]:
    import torch
    from morphserve.bench.harness import bagel_prepare_text_ctx, bagel_run_dit_generate
    from morphserve.bench.validate_module4_preemption import _drain_ar_tasks, _make_ar_task
    from morphserve.models import load_bagel_pipeline
    from morphserve.worker import BagelExecutionInterceptor

    out: dict[str, Any] = {
        "schema": "morphserve.motivation.whole_turn_1024_and_ivlu.v1",
        "status": "ok",
        "device_name": torch.cuda.get_device_name(0),
    }

    pipeline = load_bagel_pipeline(bagel_dir, device_index=0)
    interceptor = BagelExecutionInterceptor.for_pipeline(pipeline)
    try:
        dit_prompt = "A detailed botanical illustration of an iris flower on ivory paper."
        ar_p1 = "Explain in detail why asynchronous DMA pipelines overlap memory transfer with compute on modern GPUs."
        ar_p2 = "Describe step by step how virtual memory page tables decouple virtual address space from physical frames."

        dit_main = bagel_prepare_text_ctx(pipeline, dit_prompt)
        dit_cfg_t = bagel_prepare_text_ctx(pipeline, "")
        dit_cfg_i = bagel_prepare_text_ctx(pipeline, dit_prompt)
        ar_base_1 = bagel_prepare_text_ctx(pipeline, ar_p1)
        ar_base_2 = bagel_prepare_text_ctx(pipeline, ar_p2)

        # Warmup DiT + B=1/B=2 AR decode
        _ = bagel_run_dit_generate(pipeline, dit_main, dit_cfg_t, dit_cfg_i, dit_prompt, steps=3, seed=52, height=512, width=512)
        _drain_ar_tasks(pipeline, [_make_ar_task(pipeline, ar_base_1, "warm_b1", 2, tpot_slo_ms)])
        _drain_ar_tasks(
            pipeline,
            [
                _make_ar_task(pipeline, ar_base_1, "warm_b2a", 2, tpot_slo_ms),
                _make_ar_task(pipeline, ar_base_2, "warm_b2b", 2, tpot_slo_ms),
            ],
        )

        # (a) Per-layer duration & CV across 28 layers at 512^2 and 1024^2 (forced 3-way CFG)
        out["bagel_layer_cv"] = {
            "512x512": _profile_bagel_layers_cuda_events(
                pipeline, dit_main, dit_cfg_t, dit_cfg_i, dit_prompt, height=512, width=512, steps=6
            ),
            "1024x1024": _profile_bagel_layers_cuda_events(
                pipeline, dit_main, dit_cfg_t, dit_cfg_i, dit_prompt, height=1024, width=1024, steps=5
            ),
        }

        # (b) Long-AR (128 tok) 4-arm preemption comparison at 512^2 (20 steps) and 1024^2 (10 steps)
        out["bagel_long_ar_512"] = _run_bagel_long_ar_arms(
            pipeline, interceptor, dit_main, dit_cfg_t, dit_cfg_i, ar_base_1, ar_base_2, dit_prompt,
            height=512, width=512, steps=20, ar_tokens=ar_tokens,
            tpot_slo_ms=tpot_slo_ms, arrive_offsets_ms=(450.0, 520.0),
        )
        out["bagel_long_ar_1024"] = _run_bagel_long_ar_arms(
            pipeline, interceptor, dit_main, dit_cfg_t, dit_cfg_i, ar_base_1, ar_base_2, dit_prompt,
            height=1024, width=1024, steps=10, ar_tokens=ar_tokens,
            tpot_slo_ms=tpot_slo_ms, arrive_offsets_ms=(1300.0, 1370.0),
        )
    finally:
        del pipeline, interceptor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # (c) InternVL-U live 20-block granularity + unloaded AR TPOT profile
    if ivlu_dir.is_dir() and vendor_dir.is_dir():
        out["internvl_u_granularity"] = _profile_internvl_u_granularity(
            ivlu_dir=ivlu_dir, vendor_dir=vendor_dir, bench_root=bench_root, steps=16
        )

    return out


# ==============================================================================
# S3: 8xA100 Single-Hop Multi-Tier Transfer Crossover Probe (Zero gamma=2)
# ==============================================================================

SINGLEHOP_PAYLOADS: tuple[tuple[str, str, int], ...] = (
    ("internvl_u_bridge_0p44mib", "InternVL-U Bridge (0.44 MiB)", 461_376),
    ("bagel_t0_kv_4p92mib", "BAGEL Turn-0 KV (4.92 MiB)", 5_158_992),
    ("bagel_t3_cow_978mib", "BAGEL Turn-3 CoW KV (978 MiB)", 1_025_422_960),
    ("bagel_t3_24k_1303mib", "BAGEL Turn-3 24K KV (1,303 MiB)", 1_366_053_520),
    ("bagel_t3_nocow_1954mib", "BAGEL Turn-3 Unshared KV (1,954 MiB)", 2_048_445_648),
)

SINGLEHOP_REGIMES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("solo_1pair_intra_half", ((0, 1),)),
    ("solo_1pair_cross_socket", ((0, 4),)),
    ("contended_4pair_intra_half", ((0, 1), (2, 3), (4, 5), (6, 7))),
    ("contended_4pair_cross_socket", ((0, 4), (1, 5), (2, 6), (3, 7))),
)


def _s3_worker(
    rank: int,
    world_size: int,
    master_port: int,
    nccl_port: int,
    warmup: int,
    iters: int,
    out_file: str,
) -> None:
    import torch
    import torch.distributed as dist
    from morphserve.bench.harness import destroy_dist_if_initialized
    from morphserve.runtime.peer_transport import DirectNcclMesh

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    mesh: DirectNcclMesh | None = None
    try:
        store = dist.TCPStore("127.0.0.1", nccl_port, world_size, is_master=(rank == 0))
        if rank == 0:
            uid_bytes = DirectNcclMesh.generate_unique_id_bytes()
            store.set("nccl_uid", uid_bytes)
        else:
            uid_bytes = store.get("nccl_uid")
        mesh = DirectNcclMesh(rank=rank, world_size=world_size, uid_bytes=uid_bytes, device_index=rank)

        max_bytes = max(sz for _, _, sz in SINGLEHOP_PAYLOADS)
        send_buf = torch.empty((max_bytes,), dtype=torch.uint8, device=device)
        send_buf[:4096].fill_(rank + 1)
        recv_buf = torch.empty((max_bytes,), dtype=torch.uint8, device=device)
        torch.cuda.synchronize()
        dist.barrier()

        regime_rows: dict[str, Any] = {}
        for regime_name, pairs in SINGLEHOP_REGIMES:
            send_dst = {s: d for s, d in pairs}.get(rank)
            recv_src = {d: s for s, d in pairs}.get(rank)
            payload_results: list[dict[str, Any]] = []

            for p_key, p_label, nbytes in SINGLEHOP_PAYLOADS:
                s_view = send_buf[:nbytes]
                r_view = recv_buf[:nbytes]
                times_ms: list[float] = []

                for it in range(-warmup, iters):
                    torch.cuda.synchronize()
                    dist.barrier()
                    t0 = time.perf_counter()
                    if send_dst is not None:
                        mesh.send_u8(s_view, send_dst, sync_stream=True)
                    elif recv_src is not None:
                        mesh.recv_u8(nbytes, recv_src, out_tensor=r_view, sync_stream=True)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    dist.barrier()
                    if it >= 0 and (send_dst is not None or recv_src is not None):
                        times_ms.append((t1 - t0) * 1000.0)

                gathered: list[Any] = [None] * world_size if rank == 0 else []
                local_rec = {
                    "rank": rank,
                    "role": "sender" if send_dst is not None else ("receiver" if recv_src is not None else "idle"),
                    "peer": send_dst if send_dst is not None else recv_src,
                    "latency_ms": _stats(times_ms) if times_ms else None,
                }
                dist.gather_object(local_rec, gathered if rank == 0 else None, dst=0)

                if rank == 0:
                    sender_p50s = [g["latency_ms"]["p50"] for g in gathered if g["role"] == "sender" and g["latency_ms"]]
                    recv_p50s = [g["latency_ms"]["p50"] for g in gathered if g["role"] == "receiver" and g["latency_ms"]]
                    all_pair_p50s = [max(s, r) for s, r in zip(sender_p50s, recv_p50s)]
                    med_ms = _stats(all_pair_p50s)["p50"]
                    max_ms = max(all_pair_p50s) if all_pair_p50s else 0.0
                    eff_gbps_per_link = round((nbytes / 1e9) / max(med_ms / 1e3, 1e-9), 3) if med_ms > 0 else 0.0
                    agg_gbps = round(eff_gbps_per_link * len(pairs), 3)
                    payload_results.append({
                        "payload_key": p_key,
                        "payload_label": p_label,
                        "payload_bytes": nbytes,
                        "payload_mib": round(nbytes / MIB, 2),
                        "num_pairs": len(pairs),
                        "single_hop_p50_ms": round(med_ms, 3),
                        "single_hop_max_pair_p50_ms": round(max_ms, 3),
                        "per_link_gbps": eff_gbps_per_link,
                        "aggregate_gbps": agg_gbps,
                        "per_rank": [g for g in gathered if g["role"] != "idle"],
                    })
            if rank == 0:
                regime_rows[regime_name] = {
                    "pairs": [list(p) for p in pairs],
                    "payloads": payload_results,
                }

        if rank == 0:
            # Build clean zero-gamma=2 single-hop crossover table against calibrated 1.12 GB/s Ethernet
            # and measured BAGEL 1024^2 pipelined local morph stall (48.5 / 78.8 / 194.3 ms for alpha=0.5/0.25/0.0).
            eth_gbps = 1.12
            crossover_rows: list[dict[str, Any]] = []
            by_reg = {
                rn: {row["payload_key"]: row for row in rv["payloads"]}
                for rn, rv in regime_rows.items()
            }
            for p_key, p_label, nbytes in SINGLEHOP_PAYLOADS:
                eth_single_hop_ms = round((nbytes / 1e9) / eth_gbps * 1000.0 + 8.0, 2)
                crossover_rows.append({
                    "payload_key": p_key,
                    "payload_label": p_label,
                    "payload_mib": round(nbytes / MIB, 2),
                    "solo_1p_intra_ms": by_reg["solo_1pair_intra_half"][p_key]["single_hop_p50_ms"],
                    "solo_1p_xsock_ms": by_reg["solo_1pair_cross_socket"][p_key]["single_hop_p50_ms"],
                    "contended_4p_intra_ms": by_reg["contended_4pair_intra_half"][p_key]["single_hop_p50_ms"],
                    "contended_4p_xsock_ms": by_reg["contended_4pair_cross_socket"][p_key]["single_hop_p50_ms"],
                    "inter_node_eth_1p12gbps_est_ms": eth_single_hop_ms,
                    "morph_1024_alpha050_ref_ms": 48.5,
                    "morph_1024_alpha025_ref_ms": 78.8,
                    "morph_1024_alpha000_ref_ms": 194.3,
                    "beats_cold_morph_on_4p_xsock": bool(
                        by_reg["contended_4pair_cross_socket"][p_key]["single_hop_p50_ms"] > 194.3
                    ),
                    "beats_cold_morph_on_eth": bool(eth_single_hop_ms > 194.3),
                })

            _write_json(
                Path(out_file),
                {
                    "schema": "morphserve.motivation.singlehop_crossover_8gpu.v1",
                    "status": "ok",
                    "gamma": 1.0,
                    "world_size": world_size,
                    "device_name": torch.cuda.get_device_name(0),
                    "warmup": warmup,
                    "iters": iters,
                    "regimes": regime_rows,
                    "singlehop_crossover_summary": crossover_rows,
                },
            )
    finally:
        if mesh is not None:
            mesh.close()
        destroy_dist_if_initialized()


def run_singlehop_8gpu_crossover(*, output_json: Path, warmup: int = 3, iters: int = 10) -> dict[str, Any]:
    import torch
    import torch.multiprocessing as mp
    from morphserve.runtime.peer_transport import find_free_tcp_port

    n_gpus = torch.cuda.device_count()
    if n_gpus < 8:
        raise RuntimeError(f"singlehop-8gpu-crossover requires 8 GPUs, found {n_gpus}")
    master_port = find_free_tcp_port()
    nccl_port = find_free_tcp_port()
    while nccl_port == master_port:
        nccl_port = find_free_tcp_port()

    output_json.parent.mkdir(parents=True, exist_ok=True)
    mp.spawn(
        _s3_worker,
        args=(8, master_port, nccl_port, int(warmup), int(iters), str(output_json)),
        nprocs=8,
        join=True,
    )
    return json.loads(output_json.read_text(encoding="utf-8"))


# ==============================================================================
# CLI
# ==============================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OSDI '27 Motivation Supplements (S1, S3, S4)")
    parser.add_argument(
        "--mode",
        required=True,
        choices=("vmm-carve-bench", "whole-turn-1024-and-ivlu", "singlehop-8gpu-crossover"),
    )
    parser.add_argument("--bagel-dir", type=Path, default=Path("/shared/data/MORPHSERVE/models/BAGEL-7B-MoT"))
    parser.add_argument("--ivlu-dir", type=Path, default=Path("/shared/data/MORPHSERVE/models/InternVL-U"))
    parser.add_argument("--vendor-dir", type=Path, default=Path("/shared/data/MORPHSERVE/vendor/internvlu_pkg"))
    parser.add_argument("--bench-root", type=Path, default=Path("/shared/data/MORPHSERVE/benchmarks/interleaved-bench-v2"))
    parser.add_argument("--ar-tokens", type=int, default=128)
    parser.add_argument("--churn-cycles", type=int, default=500)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.mode == "vmm-carve-bench":
        res = run_vmm_carve_bench(churn_cycles=args.churn_cycles)
        _write_json(args.output_json, res)
    elif args.mode == "whole-turn-1024-and-ivlu":
        res = run_whole_turn_1024_and_ivlu_probe(
            bagel_dir=args.bagel_dir,
            ivlu_dir=args.ivlu_dir,
            vendor_dir=args.vendor_dir,
            bench_root=args.bench_root,
            ar_tokens=args.ar_tokens,
        )
        _write_json(args.output_json, res)
    else:
        res = run_singlehop_8gpu_crossover(output_json=args.output_json, iters=args.iters)

    print(json.dumps({"mode": args.mode, "status": res.get("status"), "output_json": str(args.output_json)}, indent=2), flush=True)
    return 0 if res.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
