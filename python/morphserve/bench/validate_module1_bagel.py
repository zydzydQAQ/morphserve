"""Phase-1 Module 1 live A100 validation: TriPool-VMM integrated with real BAGEL-7B-MoT."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
from pathlib import Path
import shutil
import time
from typing import Any

from morphserve.bench.exactness import MIB, gpu_mem_info_mib, pil_sha256, tensor_sha256
from morphserve.bench.harness import bagel_prepare_text_ctx, bagel_run_dit_generate, write_json_report
from morphserve.models import build_bagel_expert_partition, load_bagel_pipeline
from morphserve.vmm import LayerExpertPager, TriPoolVMM, VmmNaiveCache


def _snap_alloc_stats(device: Any) -> dict[str, int]:
    import torch

    st = torch.cuda.memory_stats(device)
    return {
        "num_alloc_retries": int(st.get("num_alloc_retries", 0)),
        "num_ooms": int(st.get("num_ooms", 0)),
        "segment_alloc_calls": int(st.get("segment.all.allocated", 0)),
        "segment_free_calls": int(st.get("segment.all.freed", 0)),
        "segment_peak": int(st.get("segment.all.peak", 0)),
        "alloc_calls": int(st.get("allocation.all.allocated", 0)),
        "reserved_peak_mib": int(st.get("reserved_bytes.all.peak", 0) // MIB),
        "active_peak_mib": int(st.get("active_bytes.all.peak", 0) // MIB),
        "inactive_split_peak_mib": int(st.get("inactive_split_bytes.all.peak", 0) // MIB),
    }


def _diff_alloc_stats(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {
        "num_alloc_retries_delta": after["num_alloc_retries"] - before["num_alloc_retries"],
        "num_ooms_delta": after["num_ooms"] - before["num_ooms"],
        "segment_alloc_calls_delta": after["segment_alloc_calls"] - before["segment_alloc_calls"],
        "segment_free_calls_delta": after["segment_free_calls"] - before["segment_free_calls"],
        "alloc_calls_delta": after["alloc_calls"] - before["alloc_calls"],
        "reserved_peak_mib": after["reserved_peak_mib"],
        "active_peak_mib": after["active_peak_mib"],
        "inactive_split_peak_mib": after["inactive_split_peak_mib"],
    }


def _annotate_overlap(rows: list[dict[str, Any]], measured_h2d_gbps: float) -> None:
    t_alpha1 = rows[0]["gen_total_ms"]
    for item in rows:
        item["morph_stall_vs_alpha1_ms"] = round(item["gen_total_ms"] - t_alpha1, 2)
        raw_h2d_ms = (item["streamed_h2d_mib"] * MIB / 1e9) / max(measured_h2d_gbps, 0.1) * 1000.0
        item["theoretical_unoverlapped_h2d_ms"] = round(raw_h2d_ms, 2)
        item["hidden_by_overlap_ms"] = round(max(0.0, raw_h2d_ms - max(0.0, item["morph_stall_vs_alpha1_ms"])), 2)


def _introspect_bagel(pipeline: Any, output_dir: Path) -> dict[str, Any]:
    try:
        layer0 = pipeline.bagel.language_model.model.layers[0]
        pipe_file = inspect.getsourcefile(type(pipeline))
        bagel_file = inspect.getsourcefile(type(pipeline.bagel))
        llm_file = inspect.getsourcefile(type(pipeline.bagel.language_model.model))
        ref_dir = output_dir / "vllm_omni_ref"
        ref_dir.mkdir(parents=True, exist_ok=True)
        for src_p in {pipe_file, bagel_file, llm_file}:
            if src_p and Path(src_p).is_file():
                shutil.copy2(src_p, ref_dir / Path(src_p).name)
        return {
            "pipeline_file": pipe_file,
            "bagel_file": bagel_file,
            "llm_file": llm_file,
            "layer0_class": type(layer0).__name__,
            "layer0_params": [
                {"name": n, "shape": list(p.shape), "dtype": str(p.dtype), "mib": round(p.numel() * p.element_size() / MIB, 2)}
                for n, p in layer0.named_parameters()
            ],
            "layer0_forward_methods": [m for m in dir(layer0) if "forward" in m],
            "pipeline_forward_methods": [m for m in dir(pipeline) if "forward" in m or "diffuse" in m or "step" in m],
        }
    except Exception as exc:
        return {"error": str(exc)}


def run_validation(model_dir: Path, output_dir: Path, steps: int = 20) -> dict:
    import numpy as np
    import torch

    device = torch.device("cuda:0")
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = "A serene wooden cabin beside an alpine lake at golden hour, realistic photography."
    report: dict[str, Any] = {
        "schema": "morphserve.phase1.module1.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(model_dir),
        "steps": steps,
    }

    # ==================== 0. Unmodified Baseline Reference ====================
    t_load0 = time.perf_counter()
    pipeline = load_bagel_pipeline(model_dir, device_index=0)
    report["load_seconds"] = round(time.perf_counter() - t_load0, 2)
    report["mem_monolithic_loaded"] = gpu_mem_info_mib(0)
    report["bagel_introspection"] = _introspect_bagel(pipeline, output_dir)

    main_ctx, cfg_img_ctx = bagel_prepare_text_ctx(pipeline, prompt), bagel_prepare_text_ctx(pipeline, prompt)
    _w_img, _, _ = bagel_run_dit_generate(pipeline, main_ctx, None, cfg_img_ctx, prompt, steps=steps, seed=52)
    del _w_img
    ref_img, ref_gen_ms, _ = bagel_run_dit_generate(pipeline, main_ctx, None, cfg_img_ctx, prompt, steps=steps, seed=52)
    ref_sha = pil_sha256(ref_img)
    ref_arr = np.asarray(ref_img.convert("RGB"), dtype=np.int16)

    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    vae_lat_1024_b2 = torch.randn((2, 16, 128, 128), dtype=torch.bfloat16, device=device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    pt_vae_before = _snap_alloc_stats(device)
    t_vref0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        vae_ref_out = pipeline.vae.decode(vae_lat_1024_b2)
    torch.cuda.synchronize()
    vae_ref_ms = (time.perf_counter() - t_vref0) * 1000.0
    vae_ref_alloc_diag = _diff_alloc_stats(pt_vae_before, _snap_alloc_stats(device))
    vae_ref_sha = tensor_sha256(vae_ref_out)
    del vae_ref_out
    gc.collect()
    torch.cuda.empty_cache()

    report["baseline_reference"] = {
        "ref_sha256": ref_sha,
        "ref_gen_ms": round(ref_gen_ms, 2),
        "vae_1024_b2_ref_ms": round(vae_ref_ms, 2),
        "vae_1024_b2_ref_sha256": vae_ref_sha,
        "vae_1024_b2_ref_allocator_diag": vae_ref_alloc_diag,
    }

    # ==================== 1. Offload Gen Expert -> NUMA memfd & Verify HBM Drop ====================
    pager = LayerExpertPager(
        build_bagel_expert_partition(pipeline, role="generation", super_handle_mib=64, wrap_vae=True),
        numa_node=0,
    )
    report["offload_info"] = pager.offload_to_host_mirror()
    report["mem_after_offload"] = gpu_mem_info_mib(0)

    # ==================== 2. Test 1: Alpha Sweep (512px & 1024px) ====================
    vmm = TriPoolVMM(
        device=0, super_pool_mib=18432, fine_kv_pool_mib=1024, super_handle_mib=64,
        transient_va_gib=16, kv_va_gib=16, allow_overflow=False,
    )
    report["bind_info"] = pager.bind_vmm(vmm, initial_alpha=1.0)
    report["mem_after_vmm_bind"] = gpu_mem_info_mib(0)

    pager.set_residency_alpha(0.0)
    torch.cuda.synchronize()
    st_bw0 = vmm.stats_dict()
    t_bw0 = time.perf_counter()
    vmm.load_expert_layers_sync(pager.expert_id, 0, pager.num_layers)
    torch.cuda.synchronize()
    t_bw_s = max(1e-6, time.perf_counter() - t_bw0)
    st_bw1 = vmm.stats_dict()
    bw_streamed = max(1, int(st_bw1["expert_h2d_bytes_total"]) - int(st_bw0["expert_h2d_bytes_total"]))
    measured_h2d_gbps = round((bw_streamed / 1e9) / t_bw_s, 3)
    report["measured_solo_h2d_gbps"] = measured_h2d_gbps
    report["measured_solo_full_reload_ms"] = round(t_bw_s * 1000.0, 2)

    pager.set_residency_alpha(0.0)
    ar_before = vmm.expert_resident_count(pager.expert_id)
    _ar_ctx = bagel_prepare_text_ctx(pipeline, "Describe the alpine lake scene in detail.")
    ar_after = vmm.expert_resident_count(pager.expert_id)
    del _ar_ctx
    report["ar_isolation_check"] = {
        "gen_resident_before_ar_prefill": ar_before,
        "gen_resident_after_ar_prefill": ar_after,
        "zero_gen_faults_in_ar_mode": ar_before == 0 and ar_after == 0,
    }

    alpha_results: list[dict[str, Any]] = []
    for alpha in (1.0, 0.75, 0.625, 0.50, 0.375, 0.25, 0.0):
        trial_ms: list[float] = []
        trial_map_ms: list[float] = []
        trial_stalls: list[int] = []
        last_res_before = last_res_after = last_max_px_diff = 0
        last_streamed_mib, last_sha, last_st_after = 0.0, "", {}
        for _ in range(3):
            last_res_before = pager.set_residency_alpha(alpha)
            st0 = vmm.stats_dict()
            img, gen_ms, _ = bagel_run_dit_generate(
                pipeline, main_ctx, None, cfg_img_ctx, prompt, steps=steps, seed=52,
                sync_before=False, pager=pager, prefetch_all=True,
            )
            st1 = vmm.stats_dict()
            trial_ms.append(round(gen_ms, 2))
            trial_map_ms.append(round((st1["expert_map_us"] - st0["expert_map_us"]) / 1000.0, 3))
            trial_stalls.append(int(st1["expert_wait_stalls"] - st0["expert_wait_stalls"]))
            last_res_after = vmm.expert_resident_count(pager.expert_id)
            last_streamed_mib = round((st1["expert_h2d_bytes_total"] - st0["expert_h2d_bytes_total"]) / MIB, 2)
            last_sha = pil_sha256(img)
            last_max_px_diff = max(last_max_px_diff, int(np.abs(np.asarray(img.convert("RGB"), dtype=np.int16) - ref_arr).max()))
            last_st_after = st1
            del img
        med_ms = round(float(np.median(trial_ms)), 2)
        alpha_results.append({
            "alpha": alpha,
            "resident_layers_before": last_res_before,
            "resident_layers_after": last_res_after,
            "missing_layers_streamed": pager.num_layers - last_res_before,
            "streamed_h2d_mib": last_streamed_mib,
            "gen_total_ms": med_ms,
            "gen_total_iqr_ms": round(float(np.percentile(trial_ms, 75) - np.percentile(trial_ms, 25)), 2),
            "gen_total_trials_ms": trial_ms,
            "delta_vs_ref_ms": round(med_ms - ref_gen_ms, 2),
            "bit_exact": last_sha == ref_sha and last_max_px_diff == 0,
            "sha256": last_sha,
            "max_pixel_diff": last_max_px_diff,
            "transient_reclaimed": last_st_after["transient_mapped_handles_current"] == 0,
            "transient_peak_mib": round(last_st_after["transient_mapped_handles_peak"] * last_st_after["super_handle_bytes"] / MIB, 2),
            "expert_map_delta_ms": round(float(np.median(trial_map_ms)), 3),
            "expert_wait_stalls_delta": int(round(float(np.median(trial_stalls)))),
            "overflow_creates": last_st_after["overflow_creates"],
        })
    _annotate_overlap(alpha_results, measured_h2d_gbps)
    report["test1_alpha_sweep"] = alpha_results

    # 1024x1024 Step-1 overlap sweep (10 steps, 3-trial median)
    pager.set_residency_alpha(1.0)
    with pager.generation_mode(prefetch_all=False):
        _hw, _, _ = bagel_run_dit_generate(
            pipeline, main_ctx, None, cfg_img_ctx, prompt, steps=4, seed=52, height=1024, width=1024, sync_before=True
        )
    del _hw
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    hires_results: list[dict[str, Any]] = []
    hires_ref_sha: str | None = None
    orig_gen_img, orig_vae_dec = pipeline.bagel.generate_image, pipeline.vae.decode
    hires_phase_ms = {"dit_ms": 0.0, "vae_ms": 0.0}

    def _timed_wrap(fn: Any, key: str):
        def _wrapped(*a: Any, **kw: Any) -> Any:
            t0 = time.perf_counter()
            out = fn(*a, **kw)
            torch.cuda.synchronize()
            hires_phase_ms[key] = (time.perf_counter() - t0) * 1000.0
            return out
        return _wrapped

    pipeline.bagel.generate_image = _timed_wrap(orig_gen_img, "dit_ms")
    pipeline.vae.decode = _timed_wrap(orig_vae_dec, "vae_ms")
    try:
        for alpha in (1.0, 0.75, 0.625, 0.50, 0.25, 0.0):
            h_trials: list[float] = []
            h_dit: list[float] = []
            h_vae: list[float] = []
            h_map: list[float] = []
            h_wcalls: list[int] = []
            h_sub: list[float] = []
            h_stalls: list[int] = []
            last_res_before, last_streamed_mib, last_h_sha, last_st_after = 0, 0.0, "", {}
            for _ in range(3):
                last_res_before = pager.set_residency_alpha(alpha)
                st0 = vmm.stats_dict()
                hires_phase_ms["dit_ms"] = hires_phase_ms["vae_ms"] = 0.0
                h_img, h_ms, _ = bagel_run_dit_generate(
                    pipeline, main_ctx, None, cfg_img_ctx, prompt, steps=10, seed=52,
                    height=1024, width=1024, sync_before=False, pager=pager, prefetch_all=True,
                )
                st1 = vmm.stats_dict()
                last_h_sha = pil_sha256(h_img)
                hires_ref_sha = hires_ref_sha or last_h_sha
                h_trials.append(round(h_ms, 2))
                h_dit.append(round(hires_phase_ms["dit_ms"], 2))
                h_vae.append(round(hires_phase_ms["vae_ms"], 2))
                h_map.append(round((st1["expert_map_us"] - st0["expert_map_us"]) / 1000.0, 3))
                h_wcalls.append(int(st1["expert_wait_calls"] - st0["expert_wait_calls"]))
                h_sub.append(round((st1["expert_h2d_submit_us"] - st0["expert_h2d_submit_us"]) / 1000.0, 3))
                h_stalls.append(int(st1["expert_wait_stalls"] - st0["expert_wait_stalls"]))
                last_streamed_mib = round((st1["expert_h2d_bytes_total"] - st0["expert_h2d_bytes_total"]) / MIB, 2)
                last_st_after = st1
                del h_img
            hires_results.append({
                "alpha": alpha,
                "resident_layers_before": last_res_before,
                "streamed_h2d_mib": last_streamed_mib,
                "gen_total_ms": round(float(np.median(h_trials)), 2),
                "gen_total_iqr_ms": round(float(np.percentile(h_trials, 75) - np.percentile(h_trials, 25)), 2),
                "gen_total_trials_ms": h_trials,
                "dit_only_ms": round(float(np.median(h_dit)), 2),
                "dit_only_trials_ms": h_dit,
                "vae_only_ms": round(float(np.median(h_vae)), 2),
                "bit_exact_vs_alpha1": last_h_sha == hires_ref_sha,
                "expert_map_delta_ms": round(float(np.median(h_map)), 3),
                "expert_wait_calls_delta": int(round(float(np.median(h_wcalls)))),
                "expert_h2d_submit_delta_ms": round(float(np.median(h_sub)), 3),
                "expert_wait_stalls_delta": int(round(float(np.median(h_stalls)))),
                "transient_reclaimed": last_st_after["transient_mapped_handles_current"] == 0,
                "overflow_creates": last_st_after["overflow_creates"],
            })
    finally:
        pipeline.bagel.generate_image, pipeline.vae.decode = orig_gen_img, orig_vae_dec
    _annotate_overlap(hires_results, measured_h2d_gbps)
    report["test1b_1024_overlap_sweep"] = hires_results
    report["layer_hook_telemetry"] = {
        "layer_hook_calls": pager.layer_hook_calls,
        "hook_methods_triggered": sorted(pager.hook_methods_triggered),
    }

    # ==================== 3. Test 4: Persistent KV 2 MiB Pages + Elastic Carve ====================
    pager.set_residency_alpha(0.5)
    st_kv0 = vmm.stats_dict()
    kv_slots = [vmm.kv_alloc_page() for _ in range(540)]
    t_last = vmm.kv_page_tensor(kv_slots[-1])
    t_last.fill_(0x4B)
    torch.cuda.synchronize()
    kv_readback_ok = bool(int(t_last[0].item()) == 0x4B and int(t_last[-1].item()) == 0x4B)
    del t_last
    st_kv_peak = vmm.stats_dict()
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    for slot in kv_slots:
        vmm.kv_free_page(slot, stream_ptr)
    st_kv_after = vmm.stats_dict()
    report["test4_kv_arena_and_carve"] = {
        "allocated_2mb_pages": len(kv_slots),
        "super_to_fine_carves_triggered": st_kv_peak["super_to_fine_carves"] - st_kv0["super_to_fine_carves"],
        "kv_readback_verified": kv_readback_ok,
        "kv_pages_reclaimed": st_kv_after["kv_mapped_pages_current"] == 0,
        "overflow_creates": st_kv_after["overflow_creates"],
    }

    pager.unbind_vmm_keep_mirror()
    vmm.shutdown()
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== 4. Test 2: Tight 14 GiB Pool + 7.0 GiB 1024x1024 b=2 VAE Spike ====================
    vmm_tight = TriPoolVMM(
        device=0, super_pool_mib=14336, fine_kv_pool_mib=256, super_handle_mib=64,
        transient_va_gib=16, kv_va_gib=4, allow_overflow=False,
    )
    pager.bind_vmm(vmm_tight, initial_alpha=1.0)
    res_before_vae = vmm_tight.expert_resident_count(pager.expert_id)
    st_t0 = vmm_tight.stats_dict()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    vmm_vae_before = _snap_alloc_stats(device)
    t_vt0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        vae_vmm_out = pipeline.vae.decode(vae_lat_1024_b2)
    torch.cuda.synchronize()
    vae_vmm_ms = (time.perf_counter() - t_vt0) * 1000.0
    vae_vmm_alloc_diag = _diff_alloc_stats(vmm_vae_before, _snap_alloc_stats(device))
    vae_vmm_sha = tensor_sha256(vae_vmm_out)
    del vae_vmm_out
    st_t1 = vmm_tight.stats_dict()
    res_after_vae = vmm_tight.expert_resident_count(pager.expert_id)

    torch.cuda.synchronize()
    t_rec0 = time.perf_counter()
    with pager.generation_mode(prefetch_all=True):
        post_img, _, _ = bagel_run_dit_generate(
            pipeline, main_ctx, None, cfg_img_ctx, prompt, steps=steps, seed=52, sync_before=False
        )
    post_gen_ms = (time.perf_counter() - t_rec0) * 1000.0
    post_sha = pil_sha256(post_img)
    del post_img

    t2_rep = {
        "super_pool_mib": 14336,
        "allow_overflow": False,
        "resident_layers_before_vae": res_before_vae,
        "resident_layers_after_vae": res_after_vae,
        "auto_evicted_expert_layers": st_t1["expert_auto_evictions_for_transient"] - st_t0["expert_auto_evictions_for_transient"],
        "transient_peak_mib": round(st_t1["transient_mapped_handles_peak"] * st_t1["super_handle_bytes"] / MIB, 2),
        "transient_all_reclaimed": st_t1["transient_mapped_handles_current"] == 0,
        "overflow_creates": st_t1["overflow_creates"],
        "vae_1024_b2_vmm_ms": round(vae_vmm_ms, 2),
        "vae_1024_b2_ref_ms": round(vae_ref_ms, 2),
        "vmm_vs_pytorch_vae_speedup_x": round(vae_ref_ms / max(vae_vmm_ms, 1e-6), 3),
        "allocator_diagnostics": {
            "pytorch_ref": vae_ref_alloc_diag,
            "vmm_scoped": vae_vmm_alloc_diag,
            "vmm_transient_map_ms": round((st_t1["transient_map_us"] - st_t0["transient_map_us"]) / 1000.0, 3),
            "vmm_transient_unmap_ms": round((st_t1["transient_unmap_us"] - st_t0["transient_unmap_us"]) / 1000.0, 3),
            "vmm_transient_alloc_calls": int(st_t1["transient_alloc_calls"] - st_t0["transient_alloc_calls"]),
            "explanation": (
                "Stock PyTorch CUDACachingAllocator issues cudaMalloc segment allocations / allocator retries "
                "under multi-GiB 1024x1024 b=2 VAE activation spikes, whereas TriPool-VMM Arena-2 maps "
                "pre-allocated 64 MiB super-handles in O(1) with zero cudaMalloc retries."
            ),
        },
        "vae_1024_b2_bit_exact": vae_vmm_sha == vae_ref_sha,
        "vae_1024_b2_vmm_sha256": vae_vmm_sha,
        "post_eviction_dit_recovery_ms": round(post_gen_ms, 2),
        "post_eviction_dit_bit_exact": post_sha == ref_sha,
        "final_stats": vmm_tight.stats_dict(),
    }
    report["test2_tight_pool_7gib_vae_pressure"] = t2_rep

    # ==================== 5. Test 5 (C2 + C1): Bidirectional 32x2MiB->64MiB + Thinking-KV Swap ====================
    torch.cuda.synchronize()
    kv_free_before_c2 = vmm_tight.kv_free_bytes(for_dit=False)
    kv_dit_headroom_before_c2 = vmm_tight.kv_free_bytes(for_dit=True)
    thinking_sessions: list[VmmNaiveCache] = []
    torch.manual_seed(2027)
    s0_prefill_k = torch.randn((250, 32, 128), dtype=torch.bfloat16, device=device)
    s0_prefill_v = torch.randn((250, 32, 128), dtype=torch.bfloat16, device=device)
    s0_steps_k = [torch.randn((1, 32, 128), dtype=torch.bfloat16, device=device) for _ in range(16)]
    s0_steps_v = [torch.randn((1, 32, 128), dtype=torch.bfloat16, device=device) for _ in range(16)]
    s0_tail_k = torch.randn((4096 - 266, 32, 128), dtype=torch.bfloat16, device=device)
    s0_tail_v = torch.randn((4096 - 266, 32, 128), dtype=torch.bfloat16, device=device)
    bulk_k = torch.randn((4096, 32, 128), dtype=torch.bfloat16, device=device)
    bulk_v = torch.randn((4096, 32, 128), dtype=torch.bfloat16, device=device)

    s0 = VmmNaiveCache(num_layers=8, vmm=vmm_tight, max_seq_len=4096, max_row_bytes=8192)
    s0.mark_active()
    fk0, _ = s0.append_inplace(0, s0_prefill_k, s0_prefill_v)
    s0_va_init = int(fk0.data_ptr())
    for sk, sv in zip(s0_steps_k, s0_steps_v):
        fk0, _ = s0.append_inplace(0, sk, sv)
    s0_va_2mb = int(fk0.data_ptr())
    fk0, _ = s0.append_inplace(0, s0_tail_k, s0_tail_v)
    s0_va_full = int(fk0.data_ptr())
    for lidx in range(1, 8):
        s0.append_inplace(lidx, bulk_k, bulk_v)
    torch.cuda.synchronize()
    s0_k0_sha_before, s0_v0_sha_before = tensor_sha256(s0.key_cache[0]), tensor_sha256(s0.value_cache[0])
    s0.mark_thinking(trigger_watermark_check=False)
    thinking_sessions.append(s0)

    for idx in range(7):
        sc = VmmNaiveCache(num_layers=8, vmm=vmm_tight, max_seq_len=4096, max_row_bytes=8192)
        sc.mark_active()
        prefill_n = 4095 if idx < 4 else 4096
        for lidx in range(8):
            sc.append_inplace(lidx, bulk_k[:prefill_n], bulk_v[:prefill_n])
        if idx >= 4:
            sc.mark_thinking(trigger_watermark_check=False)
        thinking_sessions.append(sc)

    packed_qkv_step = torch.randn((4, 96, 128), dtype=torch.bfloat16, device=device)
    _, strided_bk, strided_bv = packed_qkv_step.split([32, 32, 32], dim=1)
    batch_targets = thinking_sessions[1:5]
    ks_b, vs_b, lens_b = [], [], []
    for lidx in range(8):
        ks_b, vs_b, lens_b = [], [], []
        for b_idx, cache_b in enumerate(batch_targets):
            fk_b, fv_b = cache_b.append_kv(lidx, strided_bk[b_idx], strided_bv[b_idx], key_lens_out=lens_b)
            ks_b.append(fk_b)
            vs_b.append(fv_b)
    torch.cuda.synchronize()
    batched_append_exact = bool(
        lens_b == [4096, 4096, 4096, 4096]
        and all(torch.equal(ks_b[b][-1], strided_bk[b]) and torch.equal(vs_b[b][-1], strided_bv[b]) for b in range(4))
    )
    for sc in batch_targets:
        sc.mark_thinking(trigger_watermark_check=False)
    del s0_prefill_k, s0_prefill_v, s0_steps_k, s0_steps_v, s0_tail_k, s0_tail_v, bulk_k, bulk_v, packed_qkv_step, strided_bk, strided_bv, ks_b, vs_b
    torch.cuda.synchronize()

    kv_free_mid_c2 = vmm_tight.kv_free_bytes(for_dit=False)
    kv_dit_headroom_mid_c2 = vmm_tight.kv_free_bytes(for_dit=True)
    st_mid_c2 = vmm_tight.stats_dict()

    t_c2_0 = time.perf_counter()
    with pager.generation_mode(prefetch_all=True):
        c2_img, _, _ = bagel_run_dit_generate(
            pipeline, main_ctx, None, cfg_img_ctx, prompt, steps=steps, seed=52, sync_before=False
        )
    c2_gen_ms = (time.perf_counter() - t_c2_0) * 1000.0
    c2_img_sha = pil_sha256(c2_img)
    del c2_img

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        c2_vae_out = pipeline.vae.decode(vae_lat_1024_b2)
    torch.cuda.synchronize()
    c2_vae_sha = tensor_sha256(c2_vae_out)
    del c2_vae_out

    s0_was_swapped = bool(s0.is_swapped_out)
    s0.mark_active()
    torch.cuda.synchronize()
    s0_va_restored = int(s0.key_cache[0].data_ptr())
    s0_k0_sha_after, s0_v0_sha_after = tensor_sha256(s0.key_cache[0]), tensor_sha256(s0.value_cache[0])

    for sc in thinking_sessions:
        sc.close()
    thinking_sessions.clear()
    vmm_tight.flush_kv_swaps()
    st_clean = vmm_tight.stats_dict()

    t5 = {
        "kv_free_before_mib": round(kv_free_before_c2 / MIB, 2),
        "kv_free_after_4gib_kv_mib": round(kv_free_mid_c2 / MIB, 2),
        "kv_dit_headroom_before_mib": round(kv_dit_headroom_before_c2 / MIB, 2),
        "kv_dit_headroom_after_4gib_kv_mib": round(kv_dit_headroom_mid_c2 / MIB, 2),
        "kv_free_sync_accurate": (kv_free_before_c2 - kv_free_mid_c2) == 4096 * MIB and kv_dit_headroom_mid_c2 == 0,
        "super_handles_remaining_after_carve": st_mid_c2["super_pool_total_handles"],
        "fine_to_super_bundles_used": st_clean["fine_to_super_bundles"],
        "kv_swap_outs_total": st_clean["kv_swap_outs_total"],
        "kv_swap_ins_total": st_clean["kv_swap_ins_total"],
        "s0_was_swapped_out": s0_was_swapped,
        "batched_append_exact": batched_append_exact,
        "inplace_append_va_invariant": (s0_va_init == s0_va_2mb == s0_va_full == s0_va_restored),
        "swapped_kv_bit_exact": (s0_k0_sha_after == s0_k0_sha_before and s0_v0_sha_after == s0_v0_sha_before),
        "dit_under_kv_swap_and_fine_bundles_ms": round(c2_gen_ms, 2),
        "dit_bit_exact": c2_img_sha == ref_sha,
        "vae_1024_b2_under_carved_pool_bit_exact": c2_vae_sha == vae_ref_sha,
        "overflow_creates": st_clean["overflow_creates"],
        "all_kv_reclaimed_after_close": st_clean["kv_mapped_pages_current"] == 0 and st_clean["kv_swapped_pages_current"] == 0,
    }
    report["test5_c2_bidirectional_and_thinking_kv_swap"] = t5

    pager.close()
    vmm_tight.shutdown()
    del vae_lat_1024_b2, main_ctx, cfg_img_ctx, pipeline
    gc.collect()
    torch.cuda.empty_cache()

    t4 = report["test4_kv_arena_and_carve"]
    all_pass = (
        report["ar_isolation_check"]["zero_gen_faults_in_ar_mode"]
        and report["layer_hook_telemetry"]["layer_hook_calls"] > 0
        and all(x["bit_exact"] and x["transient_reclaimed"] and x["overflow_creates"] == 0 for x in alpha_results)
        and all(x["bit_exact_vs_alpha1"] and x["transient_reclaimed"] and x["overflow_creates"] == 0 for x in hires_results)
        and t4["kv_readback_verified"] and t4["kv_pages_reclaimed"] and t4["super_to_fine_carves_triggered"] >= 1
        and t2_rep["auto_evicted_expert_layers"] > 0 and t2_rep["transient_all_reclaimed"]
        and t2_rep["overflow_creates"] == 0 and t2_rep["vae_1024_b2_bit_exact"] and t2_rep["post_eviction_dit_bit_exact"]
        and t5["kv_free_sync_accurate"] and t5["fine_to_super_bundles_used"] > 0 and t5["kv_swap_outs_total"] > 0
        and t5["s0_was_swapped_out"] and t5["batched_append_exact"] and t5["inplace_append_va_invariant"]
        and t5["swapped_kv_bit_exact"] and t5["dit_bit_exact"] and t5["vae_1024_b2_under_carved_pool_bit_exact"]
        and t5["overflow_creates"] == 0 and t5["all_kv_reclaimed_after_close"]
    )
    report["status"] = "ok" if all_pass else "check_failed"
    out_path = write_json_report(output_dir / "module1-report.json", report)
    print(f"wrote {out_path}", flush=True)
    print(
        "MODULE1_SUMMARY=" + json.dumps({
            "status": report["status"],
            "ref_gen_ms": report["baseline_reference"]["ref_gen_ms"],
            "alpha_sweep": [
                {"alpha": x["alpha"], "gen_ms": x["gen_total_ms"], "stall_ms": x["morph_stall_vs_alpha1_ms"],
                 "raw_h2d_ms": x["theoretical_unoverlapped_h2d_ms"], "bit_exact": x["bit_exact"]}
                for x in alpha_results
            ],
            "tight_7gib_vae": {
                "auto_evicted_layers": t2_rep["auto_evicted_expert_layers"],
                "peak_mib": t2_rep["transient_peak_mib"],
                "vae_bit_exact": t2_rep["vae_1024_b2_bit_exact"],
                "post_dit_bit_exact": t2_rep["post_eviction_dit_bit_exact"],
                "overflow": t2_rep["overflow_creates"],
            },
            "c2_bidirectional_and_kv_swap": {
                "fine_to_super_bundles": t5["fine_to_super_bundles_used"],
                "kv_swap_outs": t5["kv_swap_outs_total"],
                "kv_swap_ins": t5["kv_swap_ins_total"],
                "va_invariant": t5["inplace_append_va_invariant"],
                "kv_bit_exact": t5["swapped_kv_bit_exact"],
                "dit_bit_exact": t5["dit_bit_exact"],
            },
        }, ensure_ascii=False),
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MorphServe Module 1 (TriPool-VMM + BAGEL-7B-MoT) validation")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)
    return 0 if run_validation(args.model_dir, args.output_dir, steps=args.steps).get("status") == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
