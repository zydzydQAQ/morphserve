"""Phase-1 Module 3 live A100 validation: Cross-Paradigm State De-Redundancy (LECP CoW, GPU Loopback & Cascade-CFG)."""

from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import io
import json
import math
from pathlib import Path
import time
from typing import Any

from morphserve.bench.exactness import (
    ClipEditingScorer,
    MIB,
    OwlV2GenEvalScorer,
    compute_ssim_rgb as _compute_ssim_rgb,
    pil_sha256,
    score_mmvet_answer,
)
from morphserve.bench.harness import (
    bagel_generate_ar_text,
    bagel_run_dit_generate,
    bagel_strip_chat_markers,
    bagel_update_image_ctx_cpu_pil,
    bagel_update_text_ctx,
    destroy_dist_if_initialized,
    write_json_report,
)
from morphserve.kernels import (
    GpuInPlaceLoopback,
    SharedPrefixCache,
    cow_fork_context,
    decode_latent_to_u8_gpu,
    get_fa2_backend_status,
    prepare_vae_images_gpu,
    prepare_vit_images_gpu,
    rebind_cow_prefix,
    shared_prefix_cfg_attention,
    shared_prefix_cfg_attention_ref,
)
from morphserve.models import load_bagel_pipeline
from morphserve.worker import BagelExecutionInterceptor


def _left_pad_stack_stock(tensors: list[Any]) -> tuple[Any, Any]:
    """Exact replica of stock vllm_omni `left_pad_stack` (materializes padded 4D KV + dense mask)."""
    import torch

    max_len = max(t.shape[0] for t in tensors)
    if all(t.shape[0] == max_len for t in tensors):
        return torch.stack(tensors, dim=0), None
    bsz = len(tensors)
    out = tensors[0].new_zeros((bsz, max_len, *tensors[0].shape[1:]))
    mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=tensors[0].device)
    for i, t in enumerate(tensors):
        ln = t.shape[0]
        out[i, max_len - ln :] = t
        mask[i, max_len - ln :] = True
    return out, mask


def _run_stock_cfg_layer(q_list: list[Any], k_loc: list[Any], v_loc: list[Any], ck: list[Any], cv: list[Any], sm_scale: float, attn_noncausal: Any) -> Any:
    import torch
    import torch.nn.functional as F
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata as DiffusionAttentionMetadata

    q_4d = torch.stack(q_list, dim=0)
    kb = [torch.cat([ck[i], k_loc[i]], dim=0) for i in range(3)]
    vb = [torch.cat([cv[i], v_loc[i]], dim=0) for i in range(3)]
    k_4d, mask = _left_pad_stack_stock(kb)
    v_4d, _ = _left_pad_stack_stock(vb)
    if attn_noncausal is not None:
        meta = DiffusionAttentionMetadata(attn_mask=mask) if mask is not None else None
        return attn_noncausal(q_4d, k_4d, v_4d, meta)
    outs = [
        F.scaled_dot_product_attention(
            q_list[i].unsqueeze(0).permute(0, 2, 1, 3),
            kb[i].unsqueeze(0).permute(0, 2, 1, 3),
            vb[i].unsqueeze(0).permute(0, 2, 1, 3),
            is_causal=False, scale=sm_scale, enable_gqa=True,
        ).permute(0, 2, 1, 3).squeeze(0)
        for i in range(3)
    ]
    return torch.stack(outs, dim=0)


def bench_triton_cfg_attention_micro(device: Any, attn_noncausal: Any = None) -> list[dict[str, Any]]:
    """Microbenchmark + exactness check of Triton Single-HBM-Read CFG Attention vs real vLLM-Omni FlashAttn left_pad_stack."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    h_q, h_kv, d = 28, 4, 128
    sm_scale = 1.0 / math.sqrt(d)
    configs = [
        ("512px_turn1_2k", 1026, 2048, 24, 0, 24),
        ("512px_turn2_4k", 1026, 4096, 24, 0, 24),
        ("512px_turn4_8k", 1026, 8192, 32, 0, 32),
        ("512px_turn8_16k", 1026, 16384, 32, 0, 32),
        ("1024px_turn2_8k", 4098, 8192, 32, 0, 32),
    ]
    results: list[dict[str, Any]] = []
    with torch.inference_mode():
        for label, q_len, l_shared, l_suf0, l_suf1, l_img in configs:
            q_list = [torch.randn((q_len, h_q, d), dtype=torch.bfloat16, device=device) * 0.5 for _ in range(3)]
            k_loc = [torch.randn((q_len, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5 for _ in range(3)]
            v_loc = [torch.randn((q_len, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5 for _ in range(3)]
            k_pre = torch.randn((l_shared, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
            v_pre = torch.randn((l_shared, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
            k_suf0 = torch.randn((l_suf0, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
            v_suf0 = torch.randn((l_suf0, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
            k_suf1 = None if l_suf1 == 0 else torch.randn((l_suf1, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
            v_suf1 = None if l_suf1 == 0 else torch.randn((l_suf1, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
            k_img = torch.randn((l_img, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
            v_img = torch.randn((l_img, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
            k_suf_list, v_suf_list = [k_suf0, k_suf1, k_img], [v_suf0, v_suf1, v_img]
            ck = [torch.cat([k_pre, k_suf0], dim=0), k_pre.clone() if k_suf1 is None else torch.cat([k_pre, k_suf1], dim=0), k_img]
            cv = [torch.cat([v_pre, v_suf0], dim=0), v_pre.clone() if v_suf1 is None else torch.cat([v_pre, v_suf1], dim=0), v_img]

            ref_fp32 = shared_prefix_cfg_attention_ref(
                q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf_list, v_suf_list, sm_scale=sm_scale, fp32_accum=True
            )
            out_ms = shared_prefix_cfg_attention(
                q_list=q_list, k_loc_list=k_loc, v_loc_list=v_loc, k_prefix=k_pre, v_prefix=v_pre,
                shared_branch_ids=[0, 1], k_suffix_list=k_suf_list, v_suffix_list=v_suf_list,
                sm_scale=sm_scale, attn_noncausal=attn_noncausal,
            )
            out_stock = _run_stock_cfg_layer(q_list, k_loc, v_loc, ck, cv, sm_scale, attn_noncausal)

            max_err = mean_err = stock_max_err = 0.0
            min_cos = 1.0
            for b in range(3):
                diff = (out_ms[b].float() - ref_fp32[b].float()).abs()
                max_err = max(max_err, float(diff.max().item()))
                mean_err += float(diff.mean().item()) / 3.0
                min_cos = min(min_cos, float(F.cosine_similarity(out_ms[b].float().reshape(-1), ref_fp32[b].float().reshape(-1), dim=0).item()))
                stock_max_err = max(stock_max_err, float((out_stock[b].float() - ref_fp32[b].float()).abs().max().item()))

            for _ in range(5):
                _run_stock_cfg_layer(q_list, k_loc, v_loc, ck, cv, sm_scale, attn_noncausal)
                shared_prefix_cfg_attention(
                    q_list=q_list, k_loc_list=k_loc, v_loc_list=v_loc, k_prefix=k_pre, v_prefix=v_pre,
                    shared_branch_ids=[0, 1], k_suffix_list=k_suf_list, v_suffix_list=v_suf_list,
                    sm_scale=sm_scale, attn_noncausal=attn_noncausal,
                )
            torch.cuda.synchronize()

            iters = 20
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                _run_stock_cfg_layer(q_list, k_loc, v_loc, ck, cv, sm_scale, attn_noncausal)
            ev1.record()
            torch.cuda.synchronize()
            stock_ms = ev0.elapsed_time(ev1) / iters

            ev0.record()
            for _ in range(iters):
                shared_prefix_cfg_attention(
                    q_list=q_list, k_loc_list=k_loc, v_loc_list=v_loc, k_prefix=k_pre, v_prefix=v_pre,
                    shared_branch_ids=[0, 1], k_suffix_list=k_suf_list, v_suffix_list=v_suf_list,
                    sm_scale=sm_scale, attn_noncausal=attn_noncausal,
                )
            ev1.record()
            torch.cuda.synchronize()
            ms_ms = ev0.elapsed_time(ev1) / iters

            stock_toks = 3 * (l_shared + l_suf0 + q_len)
            ms_toks = l_shared + l_suf0 + l_suf1 + l_img + 3 * q_len
            results.append({
                "case": label, "q_len": q_len, "l_shared": l_shared,
                "stock_ms": round(stock_ms, 3), "morphserve_ms": round(ms_ms, 3),
                "speedup": round(stock_ms / max(ms_ms, 1e-6), 2),
                "kv_hbm_read_reduction_x": round(stock_toks / ms_toks, 2),
                "max_abs_err_vs_fp32": round(max_err, 5), "stock_max_abs_err_vs_fp32": round(stock_max_err, 5),
                "mean_abs_err_vs_fp32": round(mean_err, 6), "min_cosine_sim": round(min_cos, 7),
                "exact_pass": max_err <= 0.02 and mean_err <= 0.002 and min_cos >= 0.9999,
            })
            del q_list, k_loc, v_loc, k_pre, v_pre, k_suf0, v_suf0, k_img, v_img, ck, cv, ref_fp32, out_ms, out_stock
            torch.cuda.empty_cache()
    return results


def _extract_cot_rubric_clause(text: str, max_words: int = 4) -> str:
    cleaned = bagel_strip_chat_markers(text).replace("<think>", " ").replace("</think>", " ")
    words = [tok for raw in cleaned.split() if (tok := raw.strip(".,;:!?\"'()[]{}")).isalpha()][:max_words]
    return "<AND>".join(words)


def _kv_cache_unique_bytes(caches: list[Any]) -> int:
    seen_ptrs: set[int] = set()
    total = 0
    for c in caches:
        for l in range(c.num_layers):
            for t in (c.key_cache[l], c.value_cache[l]):
                if t is not None and (ptr := int(t.data_ptr())) not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    total += int(t.numel() * t.element_size())
    return total


def _run_4turn_session(
    pipeline: Any,
    loopback: GpuInPlaceLoopback,
    interceptor: BagelExecutionInterceptor,
    prompts: list[str],
    *,
    steps: int,
    use_morphserve: bool,
    capture_turn3_ctx: bool = False,
    allow_cascade_split: bool = True,
) -> tuple[list[dict[str, Any]], list[Any], Any]:
    import torch
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

    num_layers = pipeline.bagel.config.llm_config.num_hidden_layers
    SharedPrefixCache.clear_memo()
    main_ctx: dict[str, Any] = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    turn_logs: list[dict[str, Any]] = []
    imgs: list[Any] = []
    last_u8_gpu = turn3_snapshot = None
    for turn_idx, p in enumerate(prompts):
        loopback_ms = 0.0
        if turn_idx > 0:
            torch.cuda.synchronize()
            t_lb0 = time.perf_counter()
            if use_morphserve:
                assert last_u8_gpu is not None
                loopback.update_context_from_u8_gpu(main_ctx, last_u8_gpu)
            else:
                bagel_update_image_ctx_cpu_pil(pipeline, main_ctx, imgs[-1], png_roundtrip=True, seed_vae=True)
            torch.cuda.synchronize()
            loopback_ms = (time.perf_counter() - t_lb0) * 1000.0

        t_fork0 = time.perf_counter()
        cfg_text_ctx = cow_fork_context(main_ctx) if use_morphserve else deepcopy(main_ctx)
        torch.cuda.synchronize()
        fork_ms = (time.perf_counter() - t_fork0) * 1000.0

        bagel_update_text_ctx(pipeline, main_ctx, p, strip_markers=True)
        if use_morphserve:
            rebind_cow_prefix(main_ctx["past_key_values"], cfg_text_ctx["past_key_values"])

        cfg_img_ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
        bagel_update_text_ctx(pipeline, cfg_img_ctx, p, strip_markers=True)
        kv_unique_mib = round(
            _kv_cache_unique_bytes([main_ctx["past_key_values"], cfg_text_ctx["past_key_values"], cfg_img_ctx["past_key_values"]]) / MIB, 2
        )
        if capture_turn3_ctx and turn_idx == len(prompts) - 1:
            turn3_snapshot = (deepcopy(main_ctx), deepcopy(cfg_text_ctx), deepcopy(cfg_img_ctx), p)

        if use_morphserve:
            with interceptor.shared_prefix_cfg_scope(reset_stats=True, allow_cascade_split=bool(allow_cascade_split)):
                img, gen_ms, last_u8_gpu = bagel_run_dit_generate(
                    pipeline, main_ctx, cfg_text_ctx, cfg_img_ctx, p, steps=steps, seed=52 + turn_idx, decode_gpu_u8=True
                )
            shared_len, shared_calls, cascade_calls = (
                interceptor.last_shared_prefix_len, interceptor.shared_attn_calls, interceptor.cascade_split_calls
            )
            naive_toks, padded_toks, uniq_toks = (
                interceptor.last_naive_kv_tokens, interceptor.last_padded_naive_kv_tokens, interceptor.last_unique_kv_tokens
            )
        else:
            img, gen_ms, _ = bagel_run_dit_generate(
                pipeline, main_ctx, cfg_text_ctx, cfg_img_ctx, p, steps=steps, seed=52 + turn_idx
            )
            shared_len = shared_calls = cascade_calls = 0
            l0, l1, l2 = main_ctx["past_key_values"].seq_lens, cfg_text_ctx["past_key_values"].seq_lens, cfg_img_ctx["past_key_values"].seq_lens
            naive_toks = uniq_toks = l0 + l1 + l2
            padded_toks = max(l0, l1, l2) * 3

        imgs.append(img)
        turn_logs.append({
            "turn": turn_idx,
            "main_seq_len": main_ctx["past_key_values"].seq_lens,
            "cfg_text_seq_len": cfg_text_ctx["past_key_values"].seq_lens,
            "cfg_img_seq_len": cfg_img_ctx["past_key_values"].seq_lens,
            "kv_unique_hbm_mib": kv_unique_mib,
            "fork_copy_ms": round(fork_ms, 2),
            "loopback_total_ms": round(loopback_ms, 2),
            "gen_ms": round(gen_ms, 2),
            "shared_prefix_len": shared_len,
            "shared_triton_attn_calls": shared_calls,
            "cascade_split_calls": cascade_calls,
            "unique_kv_tokens": uniq_toks,
            "naive_kv_tokens": naive_toks,
            "padded_naive_kv_tokens": padded_toks,
        })
        del cfg_text_ctx, cfg_img_ctx
        torch.cuda.empty_cache()
    del main_ctx, last_u8_gpu
    gc.collect()
    torch.cuda.empty_cache()
    return turn_logs, imgs, turn3_snapshot


def _run_visual_cot_once(
    pipeline: Any,
    loopback: GpuInPlaceLoopback,
    interceptor: BagelExecutionInterceptor,
    cot_plan_prompt: str,
    cot_prompt: str,
    *,
    steps: int,
    use_ms: bool,
    allow_cascade_split: bool = True,
) -> tuple[Any, float, int, int, str, str]:
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

    num_layers = pipeline.bagel.config.llm_config.num_hidden_layers
    ctx_m = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    bagel_update_text_ctx(pipeline, ctx_m, cot_plan_prompt, strip_markers=True)
    think_txt = bagel_generate_ar_text(pipeline, ctx_m, max_tokens=48)
    bagel_update_text_ctx(pipeline, ctx_m, think_txt, strip_markers=True)
    ct_ctx = cow_fork_context(ctx_m) if use_ms else deepcopy(ctx_m)
    bagel_update_text_ctx(pipeline, ctx_m, cot_prompt, strip_markers=True)
    if use_ms:
        rebind_cow_prefix(ctx_m["past_key_values"], ct_ctx["past_key_values"])
    ci_ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    bagel_update_text_ctx(pipeline, ci_ctx, cot_prompt, strip_markers=True)
    SharedPrefixCache.clear_memo()
    if use_ms:
        with interceptor.shared_prefix_cfg_scope(reset_stats=True, allow_cascade_split=bool(allow_cascade_split)):
            im, gms, u8_cot = bagel_run_dit_generate(
                pipeline, ctx_m, ct_ctx, ci_ctx, cot_prompt, steps=steps, seed=77, decode_gpu_u8=True
            )
        sh_l, sh_c = interceptor.last_shared_prefix_len, interceptor.shared_attn_calls
    else:
        im, gms, u8_cot = bagel_run_dit_generate(pipeline, ctx_m, ct_ctx, ci_ctx, cot_prompt, steps=steps, seed=77)
        sh_l = sh_c = 0

    vqa_ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    if use_ms and u8_cot is not None:
        loopback.update_context_from_u8_gpu(vqa_ctx, u8_cot, update_vae=False, update_vit=True)
    else:
        bagel_update_image_ctx_cpu_pil(pipeline, vqa_ctx, im, update_vae=False, update_vit=True, png_roundtrip=True, seed_vae=True)
    bagel_update_text_ctx(pipeline, vqa_ctx, "What color is the fire hydrant in this image?", strip_markers=True)
    vqa_ans = bagel_generate_ar_text(pipeline, vqa_ctx, max_tokens=160)
    return im, gms, sh_l, sh_c, think_txt, vqa_ans


def run_validation(model_dir: Path, output_dir: Path, steps: int = 20, allow_eval_download: bool = False) -> dict:
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

    device = torch.device("cuda:0")
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": "morphserve.phase1.module3.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(model_dir),
        "steps": steps,
    }

    t_load0 = time.perf_counter()
    pipeline = load_bagel_pipeline(model_dir, device_index=0)
    report["load_seconds"] = round(time.perf_counter() - t_load0, 2)
    num_layers = pipeline.bagel.config.llm_config.num_hidden_layers
    loopback = GpuInPlaceLoopback(pipeline)
    interceptor = BagelExecutionInterceptor.for_pipeline(pipeline).enable_shared_prefix_cfg(
        min_shared_tokens=32, allow_cascade_split=True
    )

    # ==================== Test 1: Triton Shared-Prefix CFG Attention Microbenchmark ====================
    attn_noncausal = pipeline.bagel.language_model.model.layers[0].self_attn.attn_noncausal
    micro_res = bench_triton_cfg_attention_micro(device, attn_noncausal=attn_noncausal)
    report["test1_triton_cfg_microbench"] = micro_res
    report["fa2_backend_used"] = get_fa2_backend_status()
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== Test 2: GPU In-Place Loopback vs CPU PIL/PNG Loopback ====================
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    lat_512 = torch.randn((1024, 64), dtype=torch.bfloat16, device=device) * 0.5
    image_shape = (512, 512)
    with torch.inference_mode():
        _ = decode_latent_to_u8_gpu(pipeline.bagel, pipeline.vae, lat_512, image_shape)
    torch.cuda.synchronize()

    t_cpu_full0 = time.perf_counter()
    with torch.inference_mode():
        pil_ref = pipeline._decode_image_from_latent(pipeline.bagel, pipeline.vae, lat_512, image_shape)
    buf = io.BytesIO()
    pil_ref.save(buf, format="PNG")
    buf.seek(0)
    pil_reloaded = Image.open(buf).convert("RGB")
    vae_cpu_t = (torch.from_numpy(np.array(pil_reloaded)).float() / 127.5 - 1.0).permute(2, 0, 1).to(device)
    vit_cpu_inp, _, _ = pipeline.bagel.prepare_vit_images(
        [0], [0], [pil_reloaded], lambda im: pipeline.image_processor(images=im, return_tensors="pt").pixel_values[0], pipeline.new_token_ids
    )
    vit_cpu_tokens = vit_cpu_inp["packed_vit_tokens"].to(device)
    torch.cuda.synchronize()
    cpu_loopback_ms = (time.perf_counter() - t_cpu_full0) * 1000.0

    gpu_times: list[float] = []
    img_u8_gpu = vae_gpu_inp = vit_gpu_inp = None
    for _ in range(5):
        torch.cuda.synchronize()
        t_g0 = time.perf_counter()
        with torch.inference_mode():
            img_u8_gpu = decode_latent_to_u8_gpu(pipeline.bagel, pipeline.vae, lat_512, image_shape)
            vae_gpu_inp, _, _ = prepare_vae_images_gpu(pipeline.bagel, [img_u8_gpu], [0], [0], pipeline.new_token_ids)
            vit_gpu_inp, _, _ = prepare_vit_images_gpu(pipeline.bagel, pipeline.image_processor, [img_u8_gpu], [0], [0], pipeline.new_token_ids)
        torch.cuda.synchronize()
        gpu_times.append((time.perf_counter() - t_g0) * 1000.0)

    torch.cuda.synchronize()
    t_prep_g0 = time.perf_counter()
    with torch.inference_mode():
        vae_gpu_inp, _, _ = prepare_vae_images_gpu(pipeline.bagel, [img_u8_gpu], [0], [0], pipeline.new_token_ids)
        vit_gpu_inp, _, _ = prepare_vit_images_gpu(pipeline.bagel, pipeline.image_processor, [img_u8_gpu], [0], [0], pipeline.new_token_ids)
    torch.cuda.synchronize()
    gpu_prep_only_ms = (time.perf_counter() - t_prep_g0) * 1000.0

    t_prep_c0 = time.perf_counter()
    buf2 = io.BytesIO()
    pil_ref.save(buf2, format="PNG")
    buf2.seek(0)
    pil_r2 = Image.open(buf2).convert("RGB")
    _ = (torch.from_numpy(np.array(pil_r2)).float() / 127.5 - 1.0).permute(2, 0, 1).to(device)
    _ = pipeline.bagel.prepare_vit_images(
        [0], [0], [pil_r2], lambda im: pipeline.image_processor(images=im, return_tensors="pt").pixel_values[0], pipeline.new_token_ids
    )
    torch.cuda.synchronize()
    cpu_prep_only_ms = (time.perf_counter() - t_prep_c0) * 1000.0

    u8_cpu_ref = torch.from_numpy(np.array(pil_reloaded)).permute(2, 0, 1).to(device)
    u8_diff_max = int((img_u8_gpu.to(torch.int16) - u8_cpu_ref.to(torch.int16)).abs().max().item())
    vae_diff_max = float((vae_gpu_inp["padded_images"][0] - vae_cpu_t).abs().max().item())
    vit_gpu_tokens = vit_gpu_inp["packed_vit_tokens"]
    vit_diff_max = float((vit_gpu_tokens - vit_cpu_tokens).abs().max().item())
    vit_cos = float(F.cosine_similarity(vit_gpu_tokens.float().reshape(-1), vit_cpu_tokens.float().reshape(-1), dim=0).item())

    ctx_ar_cpu = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    bagel_update_image_ctx_cpu_pil(pipeline, ctx_ar_cpu, pil_ref, png_roundtrip=True, seed_vae=True)
    bagel_update_text_ctx(pipeline, ctx_ar_cpu, "Describe the colors and textures in this image concisely.", strip_markers=True)
    ar_text_cpu = bagel_generate_ar_text(pipeline, ctx_ar_cpu, max_tokens=24)

    ctx_ar_gpu = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    loopback.update_context_from_u8_gpu(ctx_ar_gpu, img_u8_gpu)
    bagel_update_text_ctx(pipeline, ctx_ar_gpu, "Describe the colors and textures in this image concisely.", strip_markers=True)
    ar_text_gpu = bagel_generate_ar_text(pipeline, ctx_ar_gpu, max_tokens=24)

    ip_dict = pipeline.image_processor.to_dict() if hasattr(pipeline.image_processor, "to_dict") else {}
    t2_rep = {
        "image_processor_class": type(pipeline.image_processor).__name__,
        "image_processor_cfg": {k: ip_dict.get(k) for k in ("do_resize", "size", "do_rescale", "do_normalize", "image_mean", "image_std")},
        "cpu_decode_plus_prep_ms": round(cpu_loopback_ms, 2),
        "gpu_decode_plus_prep_p50_ms": round(float(np.median(gpu_times)), 2),
        "cpu_png_pil_prep_only_ms": round(cpu_prep_only_ms, 2),
        "gpu_inplace_prep_only_ms": round(gpu_prep_only_ms, 3),
        "prep_speedup_x": round(cpu_prep_only_ms / max(gpu_prep_only_ms, 1e-4), 1),
        "u8_decode_max_abs_diff": u8_diff_max, "u8_decode_bit_exact": u8_diff_max == 0,
        "vae_input_max_abs_diff": vae_diff_max, "vae_input_fp32_exact": vae_diff_max <= 1e-6,
        "vit_tokens_max_abs_diff": round(vit_diff_max, 6), "vit_tokens_cosine_sim": round(vit_cos, 7),
        "ar_text_cpu": ar_text_cpu, "ar_text_gpu": ar_text_gpu, "ar_text_exact_match": ar_text_cpu == ar_text_gpu,
    }
    report["test2_gpu_inplace_loopback"] = t2_rep
    del ctx_ar_cpu, ctx_ar_gpu, lat_512, img_u8_gpu, vae_gpu_inp, vit_gpu_inp, vae_cpu_t, vit_cpu_tokens
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== Test 3: End-to-End 4-Turn Interleaved Editing ====================
    prompts = [
        "A serene wooden cabin beside an alpine lake at golden hour, realistic photography.",
        "Add warm glowing lights inside the cabin windows and a wooden rowboat at the dock.",
        "Change the season to crisp autumn with golden maple trees reflecting in the lake.",
        "Make it twilight with a starry night sky and soft mist rising over the water.",
    ]
    w_ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    bagel_update_text_ctx(pipeline, w_ctx, prompts[0], strip_markers=True)
    bagel_run_dit_generate(pipeline, w_ctx, deepcopy(w_ctx), deepcopy(w_ctx), prompts[0], steps=4, seed=1)
    del w_ctx
    torch.cuda.empty_cache()

    stock_turns, stock_imgs, turn3_snap = _run_4turn_session(
        pipeline, loopback, interceptor, prompts, steps=steps, use_morphserve=False, capture_turn3_ctx=True
    )
    m_c, ct_c, ci_c, p_t3 = turn3_snap
    m_l, ct_l, ci_l = deepcopy(m_c), deepcopy(ct_c), deepcopy(ci_c)
    rebind_cow_prefix(m_c["past_key_values"], ct_c["past_key_values"])
    SharedPrefixCache.clear_memo()
    with interceptor.shared_prefix_cfg_scope(reset_stats=True, allow_cascade_split=True):
        same_ctx_t3_img, same_ctx_t3_ms, _ = bagel_run_dit_generate(
            pipeline, m_c, ct_c, ci_c, p_t3, steps=steps, seed=52 + len(prompts) - 1
        )
    same_ctx_turn3_qual = _compute_ssim_rgb(stock_imgs[-1], same_ctx_t3_img)

    rebind_cow_prefix(m_l["past_key_values"], ct_l["past_key_values"])
    SharedPrefixCache.clear_memo()
    with interceptor.shared_prefix_cfg_scope(reset_stats=True, allow_cascade_split=False):
        lossless_t3_img, _, _ = bagel_run_dit_generate(
            pipeline, m_l, ct_l, ci_l, p_t3, steps=steps, seed=52 + len(prompts) - 1
        )
    lossless_t3_bit_exact = pil_sha256(stock_imgs[-1]) == pil_sha256(lossless_t3_img)
    del turn3_snap, m_c, ct_c, ci_c, m_l, ct_l, ci_l, same_ctx_t3_img, lossless_t3_img
    gc.collect()
    torch.cuda.empty_cache()

    strict_turns, strict_imgs, _ = _run_4turn_session(
        pipeline, loopback, interceptor, prompts, steps=steps, use_morphserve=True, allow_cascade_split=False
    )
    ms_turns, ms_imgs, _ = _run_4turn_session(
        pipeline, loopback, interceptor, prompts, steps=steps, use_morphserve=True, allow_cascade_split=True
    )

    def _build_turn_comparisons(cand_turns: list[dict[str, Any]], cand_imgs: list[Any]) -> list[dict[str, Any]]:
        return [
            {
                "turn": st["turn"], "main_seq_len": st["main_seq_len"], "shared_prefix_len": mt["shared_prefix_len"],
                "stock_kv_hbm_mib": st["kv_unique_hbm_mib"], "morphserve_kv_hbm_mib": mt["kv_unique_hbm_mib"],
                "kv_hbm_saved_pct": round(100.0 * (st["kv_unique_hbm_mib"] - mt["kv_unique_hbm_mib"]) / max(st["kv_unique_hbm_mib"], 1e-6), 1),
                "stock_fork_ms": st["fork_copy_ms"], "morphserve_fork_ms": mt["fork_copy_ms"],
                "stock_loopback_ms": st["loopback_total_ms"], "morphserve_loopback_ms": mt["loopback_total_ms"],
                "stock_gen_ms": st["gen_ms"], "morphserve_gen_ms": mt["gen_ms"],
                "gen_speedup_x": round(st["gen_ms"] / max(mt["gen_ms"], 1e-6), 3),
                "shared_triton_attn_calls": mt["shared_triton_attn_calls"],
                "cascade_split_calls": mt["cascade_split_calls"],
                "bit_exact": pil_sha256(simg) == pil_sha256(mimg),
                **_compute_ssim_rgb(simg, mimg),
            }
            for st, mt, simg, mimg in zip(stock_turns, cand_turns, stock_imgs, cand_imgs)
        ]

    strict_cmp = _build_turn_comparisons(strict_turns, strict_imgs)
    fast_cmp = _build_turn_comparisons(ms_turns, ms_imgs)
    strict_tot_lb_stock = round(sum(t["stock_loopback_ms"] for t in strict_cmp), 2)
    strict_tot_lb_ms = round(sum(t["morphserve_loopback_ms"] for t in strict_cmp), 2)
    strict_tot_gen_ms = round(sum(t["morphserve_gen_ms"] for t in strict_cmp), 2)
    fast_tot_gen_ms = round(sum(t["morphserve_gen_ms"] for t in fast_cmp), 2)
    stock_tot_gen_ms = round(sum(t["stock_gen_ms"] for t in fast_cmp), 2)
    mean_4turn_ssim = sum(t["ssim"] for t in fast_cmp) / max(1, len(fast_cmp))

    report["test3_4turn_interleaved_e2e"] = {
        "turns": fast_cmp,
        "strict_lossless": {
            "allow_cascade_split": False, "turns": strict_cmp,
            "total_stock_gen_ms": stock_tot_gen_ms, "total_morphserve_gen_ms": strict_tot_gen_ms,
            "total_stock_loopback_ms": strict_tot_lb_stock, "total_morphserve_loopback_ms": strict_tot_lb_ms,
            "loopback_speedup_x": round(strict_tot_lb_stock / max(strict_tot_lb_ms, 1e-6), 2),
            "min_ssim_across_4turns": min(t["ssim"] for t in strict_cmp),
            "mean_ssim_across_4turns": round(sum(t["ssim"] for t in strict_cmp) / max(1, len(strict_cmp)), 6),
            "bit_exact_all_turns": all(t["bit_exact"] for t in strict_cmp),
            "kv_hbm_saved_pct_turn3": strict_cmp[-1]["kv_hbm_saved_pct"],
        },
        "cascade_cfg_fast": {
            "allow_cascade_split": True, "turns": fast_cmp,
            "total_stock_gen_ms": stock_tot_gen_ms, "total_morphserve_gen_ms": fast_tot_gen_ms,
            "gen_speedup_vs_stock_x": round(stock_tot_gen_ms / max(fast_tot_gen_ms, 1e-6), 3),
            "total_stock_loopback_ms": round(sum(t["stock_loopback_ms"] for t in fast_cmp), 2),
            "total_morphserve_loopback_ms": round(sum(t["morphserve_loopback_ms"] for t in fast_cmp), 2),
            "min_ssim_across_4turns": min(t["ssim"] for t in fast_cmp),
            "mean_ssim_across_4turns": round(mean_4turn_ssim, 6),
            "kv_hbm_saved_pct_turn3": fast_cmp[-1]["kv_hbm_saved_pct"],
        },
        "same_ctx_turn3_isolation": {
            "morphserve_gen_ms": round(same_ctx_t3_ms, 2), "stock_gen_ms": stock_turns[-1]["gen_ms"],
            "speedup_x": round(stock_turns[-1]["gen_ms"] / max(same_ctx_t3_ms, 1e-6), 3),
            "lossless_fallback_bit_exact": lossless_t3_bit_exact, **same_ctx_turn3_qual,
        },
        "total_stock_gen_ms": stock_tot_gen_ms, "total_morphserve_gen_ms": fast_tot_gen_ms,
        "total_stock_loopback_ms": round(sum(t["stock_loopback_ms"] for t in fast_cmp), 2),
        "total_morphserve_loopback_ms": round(sum(t["morphserve_loopback_ms"] for t in fast_cmp), 2),
        "min_ssim_across_4turns": min(t["ssim"] for t in fast_cmp),
        "mean_ssim_across_4turns": round(mean_4turn_ssim, 6),
    }

    # ==================== Test 4: Visual-CoT & Downstream Scorers ====================
    cot_prompt = "a photo of a red fire hydrant"
    cot_plan_prompt = (
        "Think step by step to plan the exact object count, vivid red color, centered foreground placement, "
        f"and clean outdoor street background before generating the image: {cot_prompt}"
    )
    cot_meta = {"tag": "colors", "include": [{"class": "fire hydrant", "count": 1, "color": "red"}], "prompt": cot_prompt}

    cot_stock_img, cot_stock_ms, _, _, cot_think_stock, cot_vqa_stock = _run_visual_cot_once(
        pipeline, loopback, interceptor, cot_plan_prompt, cot_prompt, steps=steps, use_ms=False
    )
    cot_strict_img, cot_strict_ms, cot_strict_l, _, cot_think_strict, cot_vqa_strict = _run_visual_cot_once(
        pipeline, loopback, interceptor, cot_plan_prompt, cot_prompt, steps=steps, use_ms=True, allow_cascade_split=False
    )
    cot_ms_img, cot_ms_ms, cot_l_shared, cot_sh_calls, cot_think_ms, cot_vqa_ms = _run_visual_cot_once(
        pipeline, loopback, interceptor, cot_plan_prompt, cot_prompt, steps=steps, use_ms=True, allow_cascade_split=True
    )
    cot_strict_qual = _compute_ssim_rgb(cot_stock_img, cot_strict_img)
    cot_strict_bit_exact = pil_sha256(cot_stock_img) == pil_sha256(cot_strict_img)
    cot_qual = _compute_ssim_rgb(cot_stock_img, cot_ms_img)

    clip_scorer = ClipEditingScorer(allow_hf_download=allow_eval_download)
    owlv2_scorer = OwlV2GenEvalScorer(allow_hf_download=allow_eval_download)
    clip_turn_deltas: list[float] = []
    if clip_scorer.available:
        src_img = stock_imgs[0]
        for ti_idx, p_txt in enumerate(prompts):
            sr = clip_scorer.score_edit_turn(stock_imgs[ti_idx], p_txt, source_img=src_img)
            mr = clip_scorer.score_edit_turn(ms_imgs[ti_idx], p_txt, source_img=src_img)
            if sr["clip_t_pct"] is not None and mr["clip_t_pct"] is not None:
                clip_turn_deltas.append(float(mr["clip_t_pct"]) - float(sr["clip_t_pct"]))
    owl_ref, owl_ms = owlv2_scorer.score_image(cot_stock_img, cot_meta), owlv2_scorer.score_image(cot_ms_img, cot_meta)
    mmvet_ref_score = score_mmvet_answer(cot_vqa_stock, "red")
    mmvet_ms_score = score_mmvet_answer(cot_vqa_ms, "red")
    mmvet_cot_parity = score_mmvet_answer(cot_think_ms, _extract_cot_rubric_clause(cot_think_stock))
    cot_think_exact_match = cot_think_stock == cot_think_ms
    cot_vqa_exact_match = cot_vqa_stock == cot_vqa_ms
    mmvet_parity_valid = bool(
        (mmvet_ref_score > 0.0 and abs(mmvet_ms_score - mmvet_ref_score) <= 1e-6)
        or (cot_vqa_exact_match and bool(cot_vqa_ms.strip()) and mmvet_ms_score >= mmvet_ref_score - 1e-6)
    )
    test4_lossless_pass = bool(
        cot_l_shared > 0 and cot_sh_calls > 0 and cot_think_exact_match and cot_qual["ssim"] >= 0.985 and mmvet_parity_valid
    )

    report["test4_visual_cot_and_downstream"] = {
        "cot_shared_prefix_len": cot_l_shared, "cot_shared_attn_calls": cot_sh_calls,
        "cot_think_exact_match": cot_think_exact_match, "cot_vqa_exact_match": cot_vqa_exact_match,
        "cot_vqa_loopback_flags": {"update_vae": False, "update_vit": True},
        "cot_stock_gen_ms": round(cot_stock_ms, 2), "cot_morphserve_gen_ms": round(cot_ms_ms, 2),
        "cot_ssim": cot_qual["ssim"],
        "strict_lossless_cot": {
            "allow_cascade_split": False, "cot_shared_prefix_len": cot_strict_l,
            "cot_gen_ms": round(cot_strict_ms, 2), "cot_ssim": cot_strict_qual["ssim"],
            "cot_bit_exact": cot_strict_bit_exact,
            "cot_think_exact_match": cot_think_stock == cot_think_strict,
            "cot_vqa_exact_match": cot_vqa_stock == cot_vqa_strict,
        },
        "clip_backend": clip_scorer.backend,
        "clip_t_mean_delta_pct": round(sum(clip_turn_deltas) / len(clip_turn_deltas), 4) if clip_turn_deltas else None,
        "owlv2_backend": owlv2_scorer.backend,
        "owlv2_ref_score": owl_ref["score"], "owlv2_morphserve_score": owl_ms["score"],
        "mmvet_vqa_ref_score": mmvet_ref_score, "mmvet_vqa_morphserve_score": mmvet_ms_score,
        "mmvet_vqa_parity_valid": mmvet_parity_valid, "mmvet_rubric_smoke_score": mmvet_cot_parity,
        "lossless_pass": test4_lossless_pass, "cot_vqa_stock": cot_vqa_stock, "cot_vqa_morphserve": cot_vqa_ms,
    }

    interceptor.uninstall()
    stock_imgs = strict_imgs = ms_imgs = cot_stock_img = cot_strict_img = cot_ms_img = pipeline = None
    gc.collect()
    torch.cuda.empty_cache()

    fa2_status = report.get("fa2_backend_used", {})
    all_pass = (
        bool(fa2_status.get("has_active_fa2"))
        and all(x["exact_pass"] and x["speedup"] >= 1.0 for x in micro_res)
        and t2_rep["u8_decode_bit_exact"] and t2_rep["vae_input_fp32_exact"]
        and t2_rep["vit_tokens_cosine_sim"] >= 0.99999 and t2_rep["ar_text_exact_match"]
        and all(t["shared_triton_attn_calls"] > 0 for t in fast_cmp if t["turn"] >= 1)
        and same_ctx_turn3_qual["ssim"] >= 0.995 and lossless_t3_bit_exact and strict_cmp[0]["bit_exact"]
        and report["test3_4turn_interleaved_e2e"]["strict_lossless"]["min_ssim_across_4turns"] >= 0.995
        and cot_strict_bit_exact and test4_lossless_pass
        and fast_cmp[0]["ssim"] >= 0.99 and mean_4turn_ssim >= 0.965
        and all(t["ssim"] >= 0.945 for t in fast_cmp)
        and (owl_ms["score"] is None or owl_ref["score"] is None or float(owl_ms["score"]) >= float(owl_ref["score"]) - 1e-6)
        and (not clip_turn_deltas or abs(sum(clip_turn_deltas) / len(clip_turn_deltas)) <= 0.5)
        and all(t["kv_hbm_saved_pct"] >= 45.0 for t in fast_cmp if t["turn"] >= 1)
        and fast_tot_gen_ms < stock_tot_gen_ms
    )
    report["status"] = "ok" if all_pass else "check_failed"
    destroy_dist_if_initialized()
    out_path = write_json_report(output_dir / "module3-report.json", report)
    print(f"wrote {out_path}", flush=True)
    print(
        "MODULE3_SUMMARY=" + json.dumps({
            "status": report["status"], "fa2_backend": fa2_status,
            "micro": [{"case": x["case"], "stock_ms": x["stock_ms"], "ms_ms": x["morphserve_ms"],
                       "speedup": x["speedup"], "max_err": x["max_abs_err_vs_fp32"]} for x in micro_res],
            "loopback": {"cpu_prep_ms": t2_rep["cpu_png_pil_prep_only_ms"], "gpu_prep_ms": t2_rep["gpu_inplace_prep_only_ms"],
                         "u8_exact": t2_rep["u8_decode_bit_exact"], "vit_cos": t2_rep["vit_tokens_cosine_sim"],
                         "ar_match": t2_rep["ar_text_exact_match"]},
            "same_ctx_turn3_ssim": same_ctx_turn3_qual["ssim"], "lossless_t3_bit_exact": lossless_t3_bit_exact,
            "visual_cot_l_shared": cot_l_shared,
            "e2e_4turn": [{"turn": t["turn"], "seq": t["main_seq_len"], "kv_saved_pct": t["kv_hbm_saved_pct"],
                           "stock_gen_ms": t["stock_gen_ms"], "ms_gen_ms": t["morphserve_gen_ms"], "ssim": t["ssim"]} for t in fast_cmp],
        }, ensure_ascii=False),
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MorphServe Module 3 (LECP CoW + GPU Loopback + Cascade-CFG) validation")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--allow-eval-download", action="store_true")
    args = parser.parse_args(argv)
    return 0 if run_validation(
        args.model_dir, args.output_dir, steps=args.steps, allow_eval_download=args.allow_eval_download
    ).get("status") == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
