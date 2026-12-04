"""OSDI '27 R1 Fixes Wave-A 1x1 A100 Verification Probes.

Provides four targeted, self-contained 1xA100 probe modes (covering 5 live checks)
executed by `deploy/kairos/scripts/23_osdi27_r1_fixes_1gpu_gate.sh`:

  1. `morph-exactness`: Active weight-morphing bit-exactness verification on BOTH
     35 GiB BAGEL and 12 GiB InternVL-U (forced Drop-Clean eviction to alpha=0.0 +
     H2D reload vs alpha=1.0 resident ref: asserts SSIM == 1.0000 and 0 pixel/token
     drift, plus non-zero `expert_wait_us` telemetry and 35 GiB 512px VAE non-thrashing).
  2. `coalesce-pingpong`: Direct head-to-head 2-AR anti-phase preemption microbenchmark
     comparing uncoalesced `B=1` `layer_chunk` (`max_microbatch_cap=1`) vs coalesced
     `B=2` `layer_chunk` (Eq. 4 `w_coal(B, k)`) vs `step_preemptive` vs
     `step_preemptive_whole_turn`.
  3. `vmm-cudagraph-overhead`: Direct 2 MiB 28-layer cold-map latency (`TriPoolVMM`
     `kv_region_ensure`) AND CUDA-Graph VMM fast-path TPOT overhead (`+X.XX ms` for
     2 MiB VMM-backed static KV vs raw PyTorch static KV under `torch.cuda.CUDAGraph`).
  4. `lazy-mirror-shm`: Native 40 GB lazy `NumaMemfdMirror` SHM footprint across both
     512px and 1024px DiT + AR, followed by fast pinned-DMA on-demand materialization,
     bit-exact reload verification, and zero-leak cleanup.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence


MIB = 1024**2


def _pct(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    if len(s) == 1:
        return round(s[0], 3)
    pos = (max(0.0, min(100.0, float(q))) / 100.0) * float(len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - float(lo)
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 3)


def _image_exactness(img_a: Any, img_b: Any) -> dict[str, Any]:
    import numpy as np

    arr_a = np.asarray(img_a.convert("RGB"), dtype=np.uint8)
    arr_b = np.asarray(img_b.convert("RGB"), dtype=np.uint8)
    if arr_a.shape != arr_b.shape:
        return {"shape_match": False, "max_abs_diff": 255, "ssim": 0.0, "sha256_match": False}
    diff = np.abs(arr_a.astype(np.int16) - arr_b.astype(np.int16))
    max_diff = int(diff.max()) if diff.size else 0
    sha_a = hashlib.sha256(arr_a.tobytes()).hexdigest()
    sha_b = hashlib.sha256(arr_b.tobytes()).hexdigest()
    if max_diff == 0:
        ssim = 1.0
    else:
        fa = arr_a.astype(np.float64)
        fb = arr_b.astype(np.float64)
        c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
        mu_a, mu_b = float(fa.mean()), float(fb.mean())
        var_a, var_b = float(fa.var()), float(fb.var())
        cov_ab = float(((fa - mu_a) * (fb - mu_b)).mean())
        ssim = float(((2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)))
    return {
        "shape_match": True,
        "max_abs_diff": max_diff,
        "ssim": round(ssim, 6),
        "sha256_ref": sha_a,
        "sha256_morphed": sha_b,
        "sha256_match": bool(sha_a == sha_b),
    }


def run_morph_exactness_probe(
    *,
    bagel_dir: Path | None,
    ivlu_dir: Path | None,
    vendor_dir: Path | None,
    bench_root: Path,
    steps: int = 12,
    seed: int = 52,
) -> dict[str, Any]:
    """Run forced Drop-Clean eviction (alpha=0.0) + H2D reload bit-exactness checks on 35 GiB BAGEL & 12 GiB InternVL-U."""
    import torch
    from PIL import Image

    from morphserve.engine.config import EnginePolicyConfig, WorkerBudgetPlanner

    out: dict[str, Any] = {"schema": "morphserve.r1_fixes.morph_exactness.v1", "status": "ok"}
    prompt = "A red ceramic teapot resting on a wooden table in soft morning light."
    ar_prompt = "Summarize the key visual details in one concise sentence."

    if bagel_dir is not None and bagel_dir.is_dir():
        from morphserve.models.bagel_adapter import BagelCPTGAdapter

        q_ov, _ = WorkerBudgetPlanner.compute_bagel_quota_overrides("morphserve", num_gpus=1, constrained_gib=35.0)
        pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=1, **q_ov)
        adapter = BagelCPTGAdapter(rank=0, policy=pol, model_dir=bagel_dir, bench_root=bench_root, device_index=0)
        try:
            adapter.attach_expert_mirror(None, populate=True)
            adapter.bind_runtime_resources()
            assert adapter.pager is not None and adapter.vmm is not None

            # 1) Resident alpha=1.0 reference (DiT + AR)
            adapter.pager.set_residency_alpha(1.0)
            adapter.vmm.reset_suite_stats()
            tmp_ref = Path("/tmp/ms_r1_bagel_ref.png")
            tmp_morph = Path("/tmp/ms_r1_bagel_morph.png")
            adapter.prepare_turn("ref_dit", {"prompt": prompt, "prepare_for_dit": True, "height": 512, "width": 512})
            ref_dit = adapter.generate_dit(
                "ref_dit",
                {"ctx_id": "ref_dit", "prompt": prompt, "height": 512, "width": 512, "dit_steps": steps, "seed": seed, "return_pil": True, "save_tmp_image_path": str(tmp_ref)},
            )
            st_after_ref = adapter.vmm.stats_dict()
            adapter.prepare_turn("ref_ar", {"prompt": ar_prompt, "prepare_for_dit": False})
            ref_ar = adapter.decode_ar("ref_ar", max_tokens=16)
            img_ref = Image.open(tmp_ref).convert("RGB")
            img_ref.load()
            adapter.release_context("ref_dit")
            adapter.release_context("ref_ar")

            # 2) Forced Drop-Clean eviction to alpha=0.0 -> live H2D reload during DiT!
            adapter.pager.set_residency_alpha(0.0)
            alpha_after_evict = float(adapter.resident_alpha())
            adapter.vmm.reset_suite_stats()
            adapter.prepare_turn("morph_dit", {"prompt": prompt, "prepare_for_dit": True, "height": 512, "width": 512})
            morph_dit = adapter.generate_dit(
                "morph_dit",
                {"ctx_id": "morph_dit", "prompt": prompt, "height": 512, "width": 512, "dit_steps": steps, "seed": seed, "return_pil": True, "save_tmp_image_path": str(tmp_morph)},
            )
            st_after_morph = adapter.vmm.stats_dict()
            adapter.prepare_turn("morph_ar", {"prompt": ar_prompt, "prepare_for_dit": False})
            morph_ar = adapter.decode_ar("morph_ar", max_tokens=16)
            img_morph = Image.open(tmp_morph).convert("RGB")
            img_morph.load()
            adapter.release_context("morph_dit")
            adapter.release_context("morph_ar")

            cmp_dit = _image_exactness(img_ref, img_morph)
            ar_exact = str(ref_ar.get("text", "")) == str(morph_ar.get("text", ""))
            out["bagel_35gib"] = {
                "ref_loaded_layers": int(ref_dit.get("loaded_layers", 0)),
                "alpha_after_evict": alpha_after_evict,
                "alpha_after_reload": float(adapter.resident_alpha()),
                "loaded_layers": int(morph_dit.get("loaded_layers", 0)),
                "h2d_weight_ms": float(morph_dit.get("h2d_weight_ms", 0.0)),
                "expert_wait_us": int(st_after_morph.get("expert_wait_us", 0)),
                "ref_512_vae_transient_evictions": int(st_after_ref.get("expert_auto_evictions_for_transient", 0)),
                "dit_exactness": cmp_dit,
                "ar_ref_text": str(ref_ar.get("text", "")),
                "ar_morph_text": str(morph_ar.get("text", "")),
                "ar_text_exact": ar_exact,
                "passed": bool(
                    int(ref_dit.get("loaded_layers", 0)) == 0
                    and int(st_after_ref.get("expert_auto_evictions_for_transient", 0)) == 0
                    and alpha_after_evict == 0.0
                    and int(morph_dit.get("loaded_layers", 0)) == adapter.pager.num_layers
                    and int(st_after_morph.get("expert_wait_us", 0)) > 0
                    and cmp_dit["max_abs_diff"] == 0
                    and cmp_dit["ssim"] == 1.0
                    and cmp_dit["sha256_match"]
                    and ar_exact
                ),
            }
            for p in (tmp_ref, tmp_morph):
                p.unlink(missing_ok=True)
        finally:
            adapter.close()
            del adapter
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.set_per_process_memory_fraction(1.0, 0)

    if ivlu_dir is not None and ivlu_dir.is_dir() and vendor_dir is not None and vendor_dir.is_dir():
        from morphserve.models.internvl_u_adapter import InternVLUCPTGAdapter

        tmp_ref = Path("/tmp/ms_r1_ivlu_ref.png")
        tmp_morph = Path("/tmp/ms_r1_ivlu_morph.png")
        try:
            # 1) Native 40 GB co-resident alpha=1.0 reference (0 Decoder evictions / 0 reloads)
            pol_ref = EnginePolicyConfig.from_preset(
                "morphserve", num_gpus=1, model_family="internvl_u", vendor_dir=str(vendor_dir)
            )
            adapter_ref = InternVLUCPTGAdapter(rank=0, policy=pol_ref, model_dir=ivlu_dir, bench_root=bench_root, device_index=0)
            try:
                adapter_ref.attach_expert_mirror(None, populate=True)
                adapter_ref.bind_runtime_resources()
                assert adapter_ref.pager is not None and adapter_ref.vmm is not None
                adapter_ref.pager.set_residency_alpha(1.0)
                adapter_ref.vmm.reset_suite_stats()
                adapter_ref.prepare_turn("ivlu_ref", {"prompt": prompt, "prepare_for_dit": True, "height": 512, "width": 512})
                ref_dit = adapter_ref.generate_dit(
                    "ivlu_ref",
                    {"ctx_id": "ivlu_ref", "prompt": prompt, "height": 512, "width": 512, "dit_steps": steps, "seed": seed, "return_pil": True, "save_tmp_image_path": str(tmp_ref)},
                )
                ref_loaded_layers = int(ref_dit.get("loaded_layers", 0))
                img_ref = Image.open(tmp_ref).convert("RGB")
                img_ref.load()
                adapter_ref.release_context("ivlu_ref")
            finally:
                adapter_ref.close()
                del adapter_ref
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # 2) 12 GiB quota co-paged active weight-morphing (forced alpha=0.0 eviction + live H2D reload)
            q_ov, _ = WorkerBudgetPlanner.compute_internvlu_quota_overrides(
                "morphserve", num_gpus=1, vendor_dir=str(vendor_dir), constrained_gib=12.0, total_gpu_gib=40.0
            )
            pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=1, **q_ov)
            adapter = InternVLUCPTGAdapter(rank=0, policy=pol, model_dir=ivlu_dir, bench_root=bench_root, device_index=0)
            try:
                adapter.attach_expert_mirror(None, populate=True)
                adapter.bind_runtime_resources()
                assert adapter.pager is not None and adapter.vmm is not None

                adapter.pager.set_residency_alpha(0.0)
                alpha_after_evict = float(adapter.resident_alpha())
                adapter.vmm.reset_suite_stats()
                adapter.prepare_turn("ivlu_morph", {"prompt": prompt, "prepare_for_dit": True, "height": 512, "width": 512})
                morph_dit = adapter.generate_dit(
                    "ivlu_morph",
                    {"ctx_id": "ivlu_morph", "prompt": prompt, "height": 512, "width": 512, "dit_steps": steps, "seed": seed, "return_pil": True, "save_tmp_image_path": str(tmp_morph)},
                )
                st_after_morph = adapter.vmm.stats_dict()
                img_morph = Image.open(tmp_morph).convert("RGB")
                img_morph.load()
                adapter.release_context("ivlu_morph")

                cmp_dit = _image_exactness(img_ref, img_morph)
                out["internvl_u_12gib"] = {
                    "ref_loaded_layers": ref_loaded_layers,
                    "alpha_after_evict": alpha_after_evict,
                    "alpha_after_reload": float(adapter.resident_alpha()),
                    "loaded_layers": int(morph_dit.get("loaded_layers", 0)),
                    "h2d_weight_ms": float(morph_dit.get("h2d_weight_ms", 0.0)),
                    "expert_wait_us": int(st_after_morph.get("expert_wait_us", 0)),
                    "dit_exactness": cmp_dit,
                    "passed": bool(
                        ref_loaded_layers == 0
                        and alpha_after_evict == 0.0
                        and int(morph_dit.get("loaded_layers", 0)) == adapter.pager.num_layers
                        and int(st_after_morph.get("expert_wait_us", 0)) > 0
                        and cmp_dit["max_abs_diff"] == 0
                        and cmp_dit["ssim"] == 1.0
                        and cmp_dit["sha256_match"]
                    ),
                }
            finally:
                adapter.close()
                del adapter
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            for p in (tmp_ref, tmp_morph):
                p.unlink(missing_ok=True)

    all_ok = all(v.get("passed", False) for k, v in out.items() if isinstance(v, dict) and "passed" in v)
    out["all_passed"] = bool(all_ok)
    if not all_ok:
        out["status"] = "failed"
    return out


def run_coalesce_pingpong_probe(
    *,
    bagel_dir: Path,
    steps: int = 20,
    ar_tokens: int = 16,
    tpot_slo_ms: float = 101.4,
    arrive_offsets_ms: tuple[float, float] = (450.0, 520.0),
    trials: int = 2,
) -> dict[str, Any]:
    """Direct uncoalesced B=1 vs coalesced B=2 layer_chunk vs step_preemptive vs step_preemptive_whole_turn microbenchmark."""
    import torch

    from morphserve.bench.exactness import pil_sha256
    from morphserve.bench.harness import bagel_prepare_text_ctx
    from morphserve.bench.validate_module4_preemption import _drain_ar_tasks, _make_ar_task, _run_dit_nosync
    from morphserve.models import load_bagel_pipeline
    from morphserve.worker import BagelExecutionInterceptor, UnifiedPreemptiveScheduler

    pipeline = load_bagel_pipeline(bagel_dir, device_index=0)
    interceptor = BagelExecutionInterceptor.for_pipeline(pipeline)
    try:
        dit_prompt = "A detailed botanical illustration of an iris flower on ivory paper."
        ar_p1 = "Explain why asynchronous DMA pipelines overlap memory transfer with compute."
        ar_p2 = "Describe how virtual memory page tables decouple virtual address space from physical frames."

        dit_main = bagel_prepare_text_ctx(pipeline, dit_prompt)
        dit_cfg_i = bagel_prepare_text_ctx(pipeline, dit_prompt)
        ar_base_1 = bagel_prepare_text_ctx(pipeline, ar_p1)
        ar_base_2 = bagel_prepare_text_ctx(pipeline, ar_p2)

        # Warmup DiT + B=1 & B=2 AR decode kernels so Trial 1 has zero cold CUDA/cuBLAS JIT bias.
        _ = _run_dit_nosync(pipeline, dit_main, None, dit_cfg_i, dit_prompt, steps=4, seed=52)
        _drain_ar_tasks(pipeline, [_make_ar_task(pipeline, ar_base_1, "warm_b1", 2, tpot_slo_ms)])
        _drain_ar_tasks(
            pipeline,
            [
                _make_ar_task(pipeline, ar_base_1, "warm_b2a", 2, tpot_slo_ms),
                _make_ar_task(pipeline, ar_base_2, "warm_b2b", 2, tpot_slo_ms),
            ],
        )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ref_img = _run_dit_nosync(pipeline, dit_main, None, dit_cfg_i, dit_prompt, steps=steps, seed=52)
        torch.cuda.synchronize()
        solo_dit_ms = (time.perf_counter() - t0) * 1000.0
        ref_sha = pil_sha256(ref_img)

        arms = (
            ("layer_chunk_b1_uncoalesced", "layer_chunk", 1),
            ("layer_chunk_b2_coalesced", "layer_chunk", 8),
            ("step_preemptive_1tok", "step_preemptive", 8),
            ("step_preemptive_whole_turn", "step_preemptive_whole_turn", 8),
        )
        rows: list[dict[str, Any]] = []
        for label, mode, max_cap in arms:
            trial_rows: list[dict[str, Any]] = []
            for _ in range(max(1, int(trials))):
                sched = UnifiedPreemptiveScheduler(
                    pipeline,
                    mode=mode,
                    tpot_slo_ms=tpot_slo_ms,
                    guard_ms=12.0,
                    init_layer_ms=10.5,
                    init_ar_step_ms=50.7,
                    max_microbatch_cap=max_cap,
                )
                t_ar1 = _make_ar_task(pipeline, ar_base_1, f"{label}_ar1", ar_tokens, tpot_slo_ms)
                t_ar2 = _make_ar_task(pipeline, ar_base_2, f"{label}_ar2", ar_tokens, tpot_slo_ms)
                sched.schedule_ar_arrival(arrive_offsets_ms[0] / 1000.0, t_ar1)
                sched.schedule_ar_arrival(arrive_offsets_ms[1] / 1000.0, t_ar2)

                torch.cuda.synchronize()
                t_start = time.perf_counter()
                with interceptor.generation_session(scheduler=sched, use_cfg_patch=True):
                    img = _run_dit_nosync(pipeline, dit_main, None, dit_cfg_i, dit_prompt, steps=steps, seed=52)
                    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        sched.drain_remaining_ar_tasks()
                torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t_start) * 1000.0
                all_tpots = t_ar1.inter_token_latencies_ms() + t_ar2.inter_token_latencies_ms()
                trial_rows.append({
                    "ar_tpot_p50_ms": _pct(all_tpots, 50),
                    "ar_tpot_p95_ms": _pct(all_tpots, 95),
                    "ar_tpot_p99_ms": _pct(all_tpots, 99),
                    "ar_tpot_max_ms": round(max(all_tpots) if all_tpots else 0.0, 2),
                    "ar_ttft_max_ms": round(max(t_ar1.ttft_ms(), t_ar2.ttft_ms()), 2),
                    "tpot_slo_attainment_pct": round(100.0 * sum(1 for x in all_tpots if x <= tpot_slo_ms) / max(1, len(all_tpots)), 1),
                    "yield_count": int(sched.yield_count),
                    "batched_ar_yields": int(sched.batched_ar_yields),
                    "max_microbatch_size": int(sched.max_microbatch_size),
                    "total_wall_ms": round(wall_ms, 2),
                    "ar_compute_ms": round(float(sched.ar_compute_total_ms), 2),
                    "dit_bit_exact": bool(pil_sha256(img) == ref_sha),
                })
                del img, t_ar1, t_ar2, sched
                gc.collect()
                torch.cuda.empty_cache()

            rows.append({
                "arm": label,
                "mode": mode,
                "max_microbatch_cap": max_cap,
                "ar_tpot_p50_ms": _pct([r["ar_tpot_p50_ms"] for r in trial_rows], 50),
                "ar_tpot_p95_ms": _pct([r["ar_tpot_p95_ms"] for r in trial_rows], 50),
                "ar_tpot_p99_ms": _pct([r["ar_tpot_p99_ms"] for r in trial_rows], 50),
                "ar_ttft_max_ms": _pct([r["ar_ttft_max_ms"] for r in trial_rows], 50),
                "tpot_slo_attainment_pct": _pct([r["tpot_slo_attainment_pct"] for r in trial_rows], 50),
                "yield_count": int(round(_pct([r["yield_count"] for r in trial_rows], 50))),
                "batched_ar_yields": int(round(_pct([r["batched_ar_yields"] for r in trial_rows], 50))),
                "max_microbatch_size": max(r["max_microbatch_size"] for r in trial_rows),
                "total_wall_ms": _pct([r["total_wall_ms"] for r in trial_rows], 50),
                "dit_bit_exact": all(r["dit_bit_exact"] for r in trial_rows),
                "trials": trial_rows,
            })

        by_arm = {r["arm"]: r for r in rows}
        arm_b1 = by_arm["layer_chunk_b1_uncoalesced"]
        arm_b2 = by_arm["layer_chunk_b2_coalesced"]
        passed = bool(
            all(r["dit_bit_exact"] for r in rows)
            and int(arm_b1["batched_ar_yields"]) == 0
            and int(arm_b1["max_microbatch_size"]) == 1
            and int(arm_b2["max_microbatch_size"]) >= 2
            and int(arm_b2["batched_ar_yields"]) > 0
            and float(arm_b2["ar_tpot_p50_ms"]) < float(arm_b1["ar_tpot_p50_ms"])
        )
        return {
            "schema": "morphserve.r1_fixes.coalesce_pingpong.v1",
            "status": "ok" if passed else "failed",
            "passed": passed,
            "solo_dit_ms": round(solo_dit_ms, 2),
            "tpot_slo_ms": float(tpot_slo_ms),
            "arrive_offsets_ms": list(arrive_offsets_ms),
            "ar_tokens": int(ar_tokens),
            "arms": rows,
        }
    finally:
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_vmm_cudagraph_overhead_probe(
    *,
    bagel_dir: Path,
    ctx_len: int = 1024,
    cold_map_trials: int = 20,
    warmup: int = 5,
    iters: int = 30,
    seed: int = 2026,
) -> dict[str, Any]:
    """Measure direct 2 MiB 28-layer cold-map latency AND CUDA-Graph VMM fast-path TPOT overhead."""
    import torch

    from morphserve.bench.probe_m4_cudagraph_sensitivity import _StaticKvBagelArRunner
    from morphserve.models import load_bagel_pipeline
    from morphserve.vmm import TriPoolVMM

    device = torch.device("cuda:0")
    vmm = TriPoolVMM(
        device=0,
        super_pool_mib=0,
        fine_kv_pool_mib=512,
        super_handle_mib=64,
        transient_va_gib=2,
        kv_va_gib=4,
        allow_overflow=True,
        kv_vmm_only=True,
    )
    try:
        # 1. Direct 2 MiB 28-layer cold-map latency (alloc + map 28 independent 2 MiB regions = 56 MiB)
        cold_map_ms: list[float] = []
        for _ in range(max(5, int(cold_map_trials))):
            sid = vmm.kv_session_create()
            rids = [vmm.kv_region_alloc(8 * MIB, session_id=sid) for _ in range(28)]
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for rid in rids:
                vmm.kv_region_ensure(rid, 2 * MIB)
            torch.cuda.synchronize(device)
            cold_map_ms.append((time.perf_counter() - t0) * 1000.0)
            vmm.kv_regions_free_batch(rids)
            vmm.kv_session_destroy(sid)

        # 2. Direct CUDA-Graph VMM fast-path TPOT overhead (B=1, ctx_len=1024, 28 layers)
        pipeline = load_bagel_pipeline(bagel_dir, device_index=0)
        try:
            runner = _StaticKvBagelArRunner(
                pipeline, batch_size=1, ctx_len=ctx_len, device=device, use_batch_invariant=False, seed=seed
            )
            init_k_cpu = [kc.detach().cpu().clone() for kc in runner.k_caches]
            init_v_cpu = [vc.detach().cpu().clone() for vc in runner.v_caches]
            pt_backend = runner.capture(warmup_iters=warmup, allow_compile_fallback=True)
            pt_times_ms: list[float] = []
            for _ in range(warmup):
                runner.replay()
            torch.cuda.synchronize(device)
            for _ in range(iters):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                runner.replay()
                ev1.record()
                ev1.synchronize()
                pt_times_ms.append(float(ev0.elapsed_time(ev1)))
            ref_logits = runner.static_logits_out.detach().clone()

            # Replace runner's K/V caches with 2 MiB TriPool-VMM VA-backed tensors initialized from the
            # exact same pristine K/V data before capturing the VMM-backed CUDA Graph.
            runner.cuda_graph = None
            runner.compiled_fn = None
            vmm_sid = vmm.kv_session_create()
            vmm_rids: list[int] = []
            try:
                for lidx in range(runner.num_layers):
                    orig_k = init_k_cpu[lidx]
                    orig_v = init_v_cpu[lidx]
                    nbytes_k = int(orig_k.numel() * orig_k.element_size())
                    nbytes_v = int(orig_v.numel() * orig_v.element_size())
                    rk = vmm.kv_region_alloc(max(4 * MIB, nbytes_k), session_id=vmm_sid)
                    rv = vmm.kv_region_alloc(max(4 * MIB, nbytes_v), session_id=vmm_sid)
                    vmm_rids.extend((rk, rv))
                    vmm.kv_region_ensure(rk, nbytes_k)
                    vmm.kv_region_ensure(rv, nbytes_v)
                    vk_u8 = vmm.kv_region_uint8_view(rk, nbytes_k)
                    vv_u8 = vmm.kv_region_uint8_view(rv, nbytes_v)
                    vk_t = vk_u8[:nbytes_k].view(orig_k.dtype).view(orig_k.shape)
                    vv_t = vv_u8[:nbytes_v].view(orig_v.dtype).view(orig_v.shape)
                    vk_t.copy_(orig_k, non_blocking=False)
                    vv_t.copy_(orig_v, non_blocking=False)
                    runner.k_caches[lidx] = vk_t
                    runner.v_caches[lidx] = vv_t
                torch.cuda.synchronize(device)

                vmm_backend = runner.capture(warmup_iters=warmup, allow_compile_fallback=True)
                vmm_times_ms: list[float] = []
                for _ in range(warmup):
                    runner.replay()
                torch.cuda.synchronize(device)
                for _ in range(iters):
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    runner.replay()
                    ev1.record()
                    ev1.synchronize()
                    vmm_times_ms.append(float(ev0.elapsed_time(ev1)))
                vmm_logits = runner.static_logits_out.detach().clone()
                max_abs_logit_diff = float((ref_logits - vmm_logits).abs().max().item())
            finally:
                runner.cuda_graph = None
                runner.compiled_fn = None
                runner.k_caches.clear()
                runner.v_caches.clear()
                torch.cuda.synchronize(device)
                if vmm_rids:
                    vmm.kv_regions_free_batch(vmm_rids)
                vmm.kv_session_destroy(vmm_sid)
        finally:
            del pipeline
            gc.collect()
            torch.cuda.empty_cache()

        pt_p50 = _pct(pt_times_ms, 50)
        vmm_p50 = _pct(vmm_times_ms, 50)
        delta_ms = round(vmm_p50 - pt_p50, 3)
        passed = bool(
            len(cold_map_ms) >= 5
            and pt_backend == "cuda_graph"
            and vmm_backend == "cuda_graph"
            and max_abs_logit_diff == 0.0
        )
        return {
            "schema": "morphserve.r1_fixes.vmm_cudagraph_overhead.v1",
            "status": "ok" if passed else "failed",
            "passed": passed,
            "cold_map_2mib_28layers": {
                "trials": len(cold_map_ms),
                "p50_ms": _pct(cold_map_ms, 50),
                "p95_ms": _pct(cold_map_ms, 95),
                "mean_ms": round(sum(cold_map_ms) / max(1, len(cold_map_ms)), 3),
                "per_layer_us": round((_pct(cold_map_ms, 50) * 1000.0) / 28.0, 2),
            },
            "cudagraph_vmm_fastpath_tpot": {
                "ctx_len": int(ctx_len),
                "iters": int(iters),
                "pt_capture_backend": pt_backend,
                "vmm_capture_backend": vmm_backend,
                "pt_tpot_p50_ms": pt_p50,
                "pt_tpot_p95_ms": _pct(pt_times_ms, 95),
                "vmm_tpot_p50_ms": vmm_p50,
                "vmm_tpot_p95_ms": _pct(vmm_times_ms, 95),
                "delta_ms": delta_ms,
                "overhead_pct": round((delta_ms / max(pt_p50, 1e-6)) * 100.0, 3),
                "max_abs_logit_diff": max_abs_logit_diff,
                "logits_bit_exact": bool(max_abs_logit_diff == 0.0),
            },
        }
    finally:
        vmm.shutdown()


def run_lazy_mirror_shm_probe(
    *,
    bagel_dir: Path,
    bench_root: Path,
    steps: int = 4,
    seed: int = 52,
) -> dict[str, Any]:
    """Verify native 40 GB lazy `NumaMemfdMirror` keeps host SHM delta ~0 GiB and materializes on demand."""
    import torch
    from PIL import Image

    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.engine.worker_proc import should_use_lazy_host_mirror
    from morphserve.models.bagel_adapter import BagelCPTGAdapter
    from morphserve.telemetry import read_shmem_kib

    prompt = "A red ceramic teapot resting on a wooden table in soft morning light."
    ar_prompt = "Summarize the scene in one concise sentence."
    pol_1g = EnginePolicyConfig.from_preset("morphserve", num_gpus=1)
    pol_8g = EnginePolicyConfig.from_preset("morphserve", num_gpus=8)
    lazy_1g = bool(should_use_lazy_host_mirror(pol_1g))
    lazy_8g = bool(should_use_lazy_host_mirror(pol_8g))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shm_before_kib = int(read_shmem_kib())

    tmp_lazy = Path("/tmp/ms_r1_lazy_init.png")
    tmp_reloaded = Path("/tmp/ms_r1_lazy_reloaded.png")
    adapter = BagelCPTGAdapter(rank=0, policy=pol_1g, model_dir=bagel_dir, bench_root=bench_root, device_index=0)
    try:
        # Mirror `worker_proc.py`: do NOT call `attach_expert_mirror()` when `should_use_lazy_host_mirror(pol)` is True.
        bind_info = adapter.bind_runtime_resources()
        assert adapter.pager is not None and adapter.vmm is not None
        shm_after_bind_kib = int(read_shmem_kib())
        mirror_none_after_bind = adapter.pager.mirror is None
        lazy_flag = bool((getattr(adapter, "_memory_plan", None) or {}).get("lazy_host_mirror", False))
        alpha_after_bind = float(adapter.resident_alpha())

        # Run live 512px DiT + AR + 1024px DiT on native 40 GB without allocating the 12.25/24.5 GiB host memfd mirror.
        adapter.prepare_turn("lazy_dit", {"prompt": prompt, "prepare_for_dit": True, "height": 512, "width": 512})
        lazy_dit = adapter.generate_dit(
            "lazy_dit",
            {"ctx_id": "lazy_dit", "prompt": prompt, "height": 512, "width": 512, "dit_steps": steps, "seed": seed, "return_pil": True, "save_tmp_image_path": str(tmp_lazy)},
        )
        img_lazy = Image.open(tmp_lazy).convert("RGB")
        img_lazy.load()
        adapter.prepare_turn("lazy_ar", {"prompt": ar_prompt, "prepare_for_dit": False})
        lazy_ar = adapter.decode_ar("lazy_ar", max_tokens=8)
        adapter.release_context("lazy_dit")
        adapter.release_context("lazy_ar")
        shm_after_infer_kib = int(read_shmem_kib())
        mirror_none_after_infer = adapter.pager.mirror is None

        # Also verify live 1024x1024 DiT + VAE decode keeps lazy host mirror unmaterialized (~0 GiB SHM)!
        adapter.prepare_turn("lazy_1024", {"prompt": prompt, "prepare_for_dit": True, "height": 1024, "width": 1024})
        lazy_1024 = adapter.generate_dit(
            "lazy_1024",
            {"ctx_id": "lazy_1024", "prompt": prompt, "height": 1024, "width": 1024, "dit_steps": 2, "seed": seed},
        )
        adapter.release_context("lazy_1024")
        shm_after_1024_kib = int(read_shmem_kib())
        mirror_none_after_1024 = adapter.pager.mirror is None
        st_lazy_infer = adapter.vmm.stats_dict()

        # Verify on-demand lazy host-mirror materialization when an eviction is explicitly requested.
        t_mat0 = time.perf_counter()
        adapter.pager.set_residency_alpha(0.5)
        materialize_ms = round((time.perf_counter() - t_mat0) * 1000.0, 2)
        shm_after_mat_kib = int(read_shmem_kib())
        mirror_present_after_evict = adapter.pager.mirror is not None
        mirror_nbytes_gib = round(float(adapter.pager.mirror.nbytes) / (1024.0**3), 3) if adapter.pager.mirror is not None else 0.0
        alpha_after_evict = float(adapter.resident_alpha())

        # Reload from lazily materialized mirror and assert bit-exact image match.
        adapter.prepare_turn("lazy_reload", {"prompt": prompt, "prepare_for_dit": True, "height": 512, "width": 512})
        reload_dit = adapter.generate_dit(
            "lazy_reload",
            {"ctx_id": "lazy_reload", "prompt": prompt, "height": 512, "width": 512, "dit_steps": steps, "seed": seed, "return_pil": True, "save_tmp_image_path": str(tmp_reloaded)},
        )
        img_reloaded = Image.open(tmp_reloaded).convert("RGB")
        img_reloaded.load()
        adapter.release_context("lazy_reload")
        cmp_reload = _image_exactness(img_lazy, img_reloaded)
    finally:
        for p in (tmp_lazy, tmp_reloaded):
            p.unlink(missing_ok=True)
        adapter.close()
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    shm_after_close_kib = int(read_shmem_kib())
    kib_to_gib = 1024.0 * 1024.0
    bind_shm_delta_gib = round((shm_after_bind_kib - shm_before_kib) / kib_to_gib, 4)
    infer_shm_delta_gib = round((shm_after_infer_kib - shm_before_kib) / kib_to_gib, 4)
    infer_1024_shm_delta_gib = round((shm_after_1024_kib - shm_before_kib) / kib_to_gib, 4)
    mat_shm_delta_gib = round((shm_after_mat_kib - shm_before_kib) / kib_to_gib, 4)
    close_shm_delta_gib = round((shm_after_close_kib - shm_before_kib) / kib_to_gib, 4)

    passed = bool(
        lazy_1g
        and lazy_8g
        and lazy_flag
        and mirror_none_after_bind
        and mirror_none_after_infer
        and mirror_none_after_1024
        and alpha_after_bind == 1.0
        and int(lazy_dit.get("loaded_layers", 0)) == 0
        and int(lazy_1024.get("loaded_layers", 0)) == 0
        and int(st_lazy_infer.get("expert_auto_evictions_for_transient", 0)) == 0
        and bind_shm_delta_gib < 1.0
        and infer_shm_delta_gib < 1.0
        and infer_1024_shm_delta_gib < 1.0
        and close_shm_delta_gib < 1.0
        and mirror_present_after_evict
        and mirror_nbytes_gib >= 11.0
        and abs(alpha_after_evict - 0.5) < 0.05
        and int(reload_dit.get("loaded_layers", 0)) > 0
        and cmp_reload["max_abs_diff"] == 0
        and cmp_reload["ssim"] == 1.0
        and cmp_reload["sha256_match"]
    )
    return {
        "schema": "morphserve.r1_fixes.lazy_mirror_shm.v1",
        "status": "ok" if passed else "failed",
        "passed": passed,
        "should_use_lazy_host_mirror_1gpu": lazy_1g,
        "should_use_lazy_host_mirror_8gpu": lazy_8g,
        "memory_plan_lazy_host_mirror": lazy_flag,
        "mirror_is_none_after_bind": mirror_none_after_bind,
        "mirror_is_none_after_infer": mirror_none_after_infer,
        "mirror_is_none_after_1024": mirror_none_after_1024,
        "alpha_after_bind": alpha_after_bind,
        "lazy_dit_loaded_layers": int(lazy_dit.get("loaded_layers", 0)),
        "lazy_1024_loaded_layers": int(lazy_1024.get("loaded_layers", 0)),
        "lazy_ar_tokens": int(lazy_ar.get("tokens", 0)),
        "lazy_infer_vmm_stats": {
            "transient_scope_flushes": int(st_lazy_infer.get("transient_scope_flushes", 0)),
            "expert_auto_evictions_for_transient": int(st_lazy_infer.get("expert_auto_evictions_for_transient", 0)),
            "overflow_creates": int(st_lazy_infer.get("overflow_creates", 0)),
        },
        "shm_before_gib": round(shm_before_kib / kib_to_gib, 4),
        "shm_delta_after_bind_gib": bind_shm_delta_gib,
        "shm_delta_after_infer_gib": infer_shm_delta_gib,
        "shm_delta_after_1024_gib": infer_1024_shm_delta_gib,
        "on_demand_materialize_ms": materialize_ms,
        "mirror_present_after_evict": mirror_present_after_evict,
        "materialized_mirror_nbytes_gib": mirror_nbytes_gib,
        "shm_delta_after_materialize_gib": mat_shm_delta_gib,
        "shm_delta_after_close_gib": close_shm_delta_gib,
        "alpha_after_evict": alpha_after_evict,
        "reload_loaded_layers": int(reload_dit.get("loaded_layers", 0)),
        "reload_exactness": cmp_reload,
        "bind_info_reserved_mib": float(bind_info.get("reserved_mib", 0.0)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OSDI '27 R1 Fixes Wave-A 1xA100 Verification Probes")
    parser.add_argument(
        "--mode",
        required=True,
        choices=("morph-exactness", "coalesce-pingpong", "vmm-cudagraph-overhead", "lazy-mirror-shm"),
    )
    parser.add_argument("--bagel-dir", type=str, default="/shared/data/MORPHSERVE/models/BAGEL-7B-MoT")
    parser.add_argument("--ivlu-dir", type=str, default="/shared/data/MORPHSERVE/models/InternVL-U")
    parser.add_argument("--vendor-dir", type=str, default="/shared/data/MORPHSERVE/vendor/internvlu_pkg")
    parser.add_argument("--bench-root", type=str, default="/shared/data/MORPHSERVE/benchmarks/interleaved-bench-v1")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--ctx-len", type=int, default=1024)
    parser.add_argument("--output-json", type=str, required=True)
    args = parser.parse_args(argv)

    if args.mode == "morph-exactness":
        res = run_morph_exactness_probe(
            bagel_dir=Path(args.bagel_dir) if args.bagel_dir else None,
            ivlu_dir=Path(args.ivlu_dir) if args.ivlu_dir else None,
            vendor_dir=Path(args.vendor_dir) if args.vendor_dir else None,
            bench_root=Path(args.bench_root),
            steps=args.steps,
        )
    elif args.mode == "coalesce-pingpong":
        res = run_coalesce_pingpong_probe(bagel_dir=Path(args.bagel_dir), steps=max(12, args.steps))
    elif args.mode == "lazy-mirror-shm":
        res = run_lazy_mirror_shm_probe(
            bagel_dir=Path(args.bagel_dir), bench_root=Path(args.bench_root), steps=max(4, min(args.steps, 8))
        )
    else:
        res = run_vmm_cudagraph_overhead_probe(bagel_dir=Path(args.bagel_dir), ctx_len=args.ctx_len)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(res, indent=2)
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(txt, flush=True)
    return 0 if res.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
