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

from morphserve.bench.exactness import (
    ClipEditingScorer,
    MIB,
    OwlV2GenEvalScorer,
    compute_ssim_rgb as _compute_ssim_rgb,
    pil_sha256,
    score_mmvet_answer,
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


def _left_pad_stack_stock(tensors):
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


def bench_triton_cfg_attention_micro(device, attn_noncausal=None) -> list[dict]:
    """Microbenchmark + exactness check of Triton Single-HBM-Read CFG Attention vs real vLLM-Omni FlashAttn left_pad_stack."""
    import torch
    import torch.nn.functional as F
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata as DiffusionAttentionMetadata

    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    h_q, h_kv, d = 28, 4, 128
    sm_scale = 1.0 / math.sqrt(d)

    results = []
    # Sweep realistic BAGEL-7B-MoT multi-turn shapes:
    #   Branch 0 (main): L_shared + suffix + Q local
    #   Branch 1 (cfg_text): L_shared + 0 suffix + Q local
    #   Branch 2 (cfg_img): text-only + Q local
    configs = [
        ("512px_turn1_2k", 1026, 2048, 24, 0, 24),
        ("512px_turn2_4k", 1026, 4096, 24, 0, 24),
        ("512px_turn4_8k", 1026, 8192, 32, 0, 32),
        ("512px_turn8_16k", 1026, 16384, 32, 0, 32),
        ("1024px_turn2_8k", 4098, 8192, 32, 0, 32),
    ]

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

            k_suf_list = [k_suf0, k_suf1, k_img]
            v_suf_list = [v_suf0, v_suf1, v_img]

            # Pre-built stock branch caches (simulating NaiveCache copies held by main, cfg_text, cfg_img)
            ck0 = torch.cat([k_pre, k_suf0], dim=0)
            cv0 = torch.cat([v_pre, v_suf0], dim=0)
            ck1 = k_pre.clone() if k_suf1 is None else torch.cat([k_pre, k_suf1], dim=0)
            cv1 = v_pre.clone() if v_suf1 is None else torch.cat([v_pre, v_suf1], dim=0)
            ck2, cv2 = k_img, v_img

            def run_stock_layer():
                q_4d = torch.stack(q_list, dim=0)  # (3, Q, H_q, D)
                kb = [
                    torch.cat([ck0, k_loc[0]], dim=0),
                    torch.cat([ck1, k_loc[1]], dim=0),
                    torch.cat([ck2, k_loc[2]], dim=0),
                ]
                vb = [
                    torch.cat([cv0, v_loc[0]], dim=0),
                    torch.cat([cv1, v_loc[1]], dim=0),
                    torch.cat([cv2, v_loc[2]], dim=0),
                ]
                k_4d, mask = _left_pad_stack_stock(kb)
                v_4d, _ = _left_pad_stack_stock(vb)
                if attn_noncausal is not None:
                    meta = DiffusionAttentionMetadata(attn_mask=mask) if mask is not None else None
                    return attn_noncausal(q_4d, k_4d, v_4d, meta)
                # Fallback if attn_noncausal not supplied: run unmasked per-branch FlashAttn/SDPA
                outs = []
                for i in range(3):
                    ob = F.scaled_dot_product_attention(
                        q_list[i].unsqueeze(0).permute(0, 2, 1, 3),
                        kb[i].unsqueeze(0).permute(0, 2, 1, 3),
                        vb[i].unsqueeze(0).permute(0, 2, 1, 3),
                        is_causal=False,
                        scale=sm_scale,
                        enable_gqa=True,
                    )
                    outs.append(ob.permute(0, 2, 1, 3).squeeze(0))
                return torch.stack(outs, dim=0)

            def run_morphserve_layer():
                return shared_prefix_cfg_attention(
                    q_list=q_list,
                    k_loc_list=k_loc,
                    v_loc_list=v_loc,
                    k_prefix=k_pre,
                    v_prefix=v_pre,
                    shared_branch_ids=[0, 1],
                    k_suffix_list=k_suf_list,
                    v_suffix_list=v_suf_list,
                    sm_scale=sm_scale,
                    attn_noncausal=attn_noncausal,
                )

            # Exactness vs FP32 reference
            ref_fp32 = shared_prefix_cfg_attention_ref(
                q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf_list, v_suf_list, sm_scale=sm_scale, fp32_accum=True
            )
            out_ms = run_morphserve_layer()
            out_stock = run_stock_layer()

            max_err = 0.0
            mean_err = 0.0
            min_cos = 1.0
            stock_max_err = 0.0
            for b in range(3):
                diff = (out_ms[b].float() - ref_fp32[b].float()).abs()
                max_err = max(max_err, float(diff.max().item()))
                mean_err += float(diff.mean().item()) / 3.0
                cos = float(
                    F.cosine_similarity(out_ms[b].float().reshape(-1), ref_fp32[b].float().reshape(-1), dim=0).item()
                )
                min_cos = min(min_cos, cos)
                sdiff = (out_stock[b].float() - ref_fp32[b].float()).abs()
                stock_max_err = max(stock_max_err, float(sdiff.max().item()))

            # Warmup (triggers Triton autotune on first call!)
            for _ in range(5):
                _ = run_stock_layer()
                _ = run_morphserve_layer()
            torch.cuda.synchronize()

            iters = 20
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                _ = run_stock_layer()
            ev1.record()
            torch.cuda.synchronize()
            stock_ms = ev0.elapsed_time(ev1) / iters

            ev0.record()
            for _ in range(iters):
                _ = run_morphserve_layer()
            ev1.record()
            torch.cuda.synchronize()
            ms_ms = ev0.elapsed_time(ev1) / iters

            stock_kv_tokens_read = 3 * (l_shared + l_suf0 + q_len)
            ms_kv_tokens_read = l_shared + l_suf0 + l_suf1 + l_img + 3 * q_len
            results.append(
                {
                    "case": label,
                    "q_len": q_len,
                    "l_shared": l_shared,
                    "stock_ms": round(stock_ms, 3),
                    "morphserve_ms": round(ms_ms, 3),
                    "speedup": round(stock_ms / max(ms_ms, 1e-6), 2),
                    "kv_hbm_read_reduction_x": round(stock_kv_tokens_read / ms_kv_tokens_read, 2),
                    "max_abs_err_vs_fp32": round(max_err, 5),
                    "stock_max_abs_err_vs_fp32": round(stock_max_err, 5),
                    "mean_abs_err_vs_fp32": round(mean_err, 6),
                    "min_cosine_sim": round(min_cos, 7),
                    "exact_pass": max_err <= 0.02 and mean_err <= 0.002 and min_cos >= 0.9999,
                }
            )
            del (
                q_list,
                k_loc,
                v_loc,
                k_pre,
                v_pre,
                k_suf0,
                v_suf0,
                k_img,
                v_img,
                ck0,
                cv0,
                ck1,
                cv1,
                ref_fp32,
                out_ms,
                out_stock,
            )
            torch.cuda.empty_cache()

    return results


def _run_bagel_generate_3branch(
    pipeline,
    main_ctx,
    cfg_text_ctx,
    cfg_img_ctx,
    prompt: str,
    steps: int = 20,
    seed: int = 52,
    height: int = 512,
    width: int = 512,
    decode_gpu_u8: bool = False,
):
    from PIL import Image
    import torch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    sampling = OmniDiffusionSamplingParams(
        height=height,
        width=width,
        num_inference_steps=steps,
        seed=seed,
        extra_args={
            "cfg_text_scale": 4.0,
            "cfg_img_scale": 1.5,
            "cfg_interval": [0.4, 1.0],
            "cfg_renorm_type": "global",
            "cfg_renorm_min": 0.0,
            "timestep_shift": 3.0,
        },
    )
    sampling.past_key_values = main_ctx["past_key_values"]
    sampling.kv_metadata = {"ropes": main_ctx["ropes"], "image_shape": [height, width]}
    if cfg_text_ctx is not None and cfg_text_ctx["past_key_values"].key_cache[0] is not None:
        sampling.cfg_text_past_key_values = cfg_text_ctx["past_key_values"]
        sampling.cfg_text_kv_metadata = {"ropes": cfg_text_ctx["ropes"], "image_shape": [height, width]}
    if cfg_img_ctx is not None and cfg_img_ctx["past_key_values"].key_cache[0] is not None:
        sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
        sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [height, width]}

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        if decode_gpu_u8:
            prep = pipeline._forward_single(
                {"prompt": prompt, "modalities": ["image"]},
                sampling,
                prepare_only=True,
            )
            gp = prep["gen_params"]
            img_shape = prep["image_shape"]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                latents, *_ = pipeline.bagel.generate_image(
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
            # Match stock `BagelPipeline._forward_single` (which exits `torch.autocast(bf16)` before
            # `_build_image_output -> _decode_image_from_latent -> vae.decode`) for exact bit-parity.
            img_u8 = decode_latent_to_u8_gpu(pipeline.bagel, pipeline.vae, latents[0], img_shape)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pil_img = Image.fromarray(img_u8.permute(1, 2, 0).contiguous().cpu().numpy())
            return pil_img, elapsed_ms, img_u8

        out = pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out.output["payload"]["image"], elapsed_ms, None


def _strip_chat_markers(text: str) -> str:
    clean = text.split("<|im_end|>")[0].split("<|im_start|>")[-1].strip()
    return clean if clean else text.strip()


def _extract_cot_rubric_clause(text: str, max_words: int = 4) -> str:
    cleaned = _strip_chat_markers(text).replace("<think>", " ").replace("</think>", " ")
    words = [
        tok
        for raw in cleaned.split()
        if (tok := raw.strip(".,;:!?\"'()[]{}")).isalpha()
    ][:max_words]
    return "<AND>".join(words)


def _update_text_ctx(pipeline, ctx: dict, prompt: str) -> None:
    import torch

    clean = _strip_chat_markers(prompt) or prompt
    inp, new_lens, new_rope = pipeline.bagel.prepare_prompts(
        curr_kvlens=ctx["kv_lens"],
        curr_rope=ctx["ropes"],
        prompts=[clean],
        tokenizer=pipeline.tokenizer,
        new_token_ids=pipeline.new_token_ids,
    )
    inp = {k: (v.to(pipeline.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        ctx["past_key_values"] = pipeline.bagel.forward_cache_update_text(ctx["past_key_values"], **inp)
    ctx["kv_lens"] = new_lens
    ctx["ropes"] = new_rope


def _update_image_ctx_cpu_pil(
    pipeline,
    ctx: dict,
    pil_img,
    *,
    update_vae: bool = True,
    update_vit: bool = True,
) -> float:
    """Stock CPU PIL/PNG round-trip + configurable VAE/ViT KV update; returns CPU loopback overhead ms."""
    import numpy as np
    from PIL import Image
    import torch

    t_cpu0 = time.perf_counter()
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    reloaded = Image.open(buf).convert("RGB")

    def vae_transforms(img):
        arr = torch.from_numpy(np.array(img)).float() / 127.5 - 1.0
        return arr.permute(2, 0, 1)

    def vit_transforms(img):
        return pipeline.image_processor(images=img, return_tensors="pt").pixel_values[0]

    curr_lens = ctx["kv_lens"]
    curr_rope = ctx["ropes"]
    vae_inp = None
    new_lens_vae = curr_lens
    new_rope_vae = curr_rope
    if update_vae:
        vae_inp, new_lens_vae, new_rope_vae = pipeline.bagel.prepare_vae_images(
            curr_kvlens=curr_lens,
            curr_rope=curr_rope,
            images=[reloaded],
            transforms=vae_transforms,
            new_token_ids=pipeline.new_token_ids,
        )
        vae_inp = {k: (v.to(pipeline.device) if torch.is_tensor(v) else v) for k, v in vae_inp.items()}
        curr_lens, curr_rope = new_lens_vae, new_rope_vae

    vit_inp = None
    new_lens_vit = curr_lens
    new_rope_vit = curr_rope
    if update_vit:
        vit_inp, new_lens_vit, new_rope_vit = pipeline.bagel.prepare_vit_images(
            curr_kvlens=curr_lens,
            curr_rope=curr_rope,
            images=[reloaded],
            transforms=vit_transforms,
            new_token_ids=pipeline.new_token_ids,
        )
        vit_inp = {k: (v.to(pipeline.device) if torch.is_tensor(v) else v) for k, v in vit_inp.items()}
    cpu_prep_ms = (time.perf_counter() - t_cpu0) * 1000.0

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        if update_vae and vae_inp is not None:
            vae_seed = 10007 + (int(ctx["ropes"][0]) if ctx.get("ropes") else 0)
            torch.manual_seed(vae_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(vae_seed)
            ctx["past_key_values"] = pipeline.bagel.forward_cache_update_vae(
                pipeline.vae, ctx["past_key_values"], **vae_inp
            )
            ctx["kv_lens"] = new_lens_vae
            ctx["ropes"] = new_rope_vae
        if update_vit and vit_inp is not None:
            ctx["past_key_values"] = pipeline.bagel.forward_cache_update_vit(ctx["past_key_values"], **vit_inp)
            ctx["kv_lens"] = new_lens_vit
            ctx["ropes"] = new_rope_vit
    return cpu_prep_ms


def _generate_ar_text(pipeline, ctx: dict, max_tokens: int = 32) -> str:
    import torch

    ctx_copy = cow_fork_context(ctx)
    start_inp = pipeline.bagel.prepare_start_tokens(ctx_copy["kv_lens"], ctx_copy["ropes"], pipeline.new_token_ids)
    start_inp = {k: (v.to(pipeline.device) if torch.is_tensor(v) else v) for k, v in start_inp.items()}
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        tok_ids = pipeline.bagel.generate_text(
            past_key_values=ctx_copy["past_key_values"],
            max_length=max_tokens,
            do_sample=False,
            temperature=0.0,
            end_token_id=pipeline.new_token_ids["eos_token_id"],
            **start_inp,
        )
    return pipeline.tokenizer.decode(tok_ids[:, 0].tolist())


def _kv_cache_unique_bytes(caches: list) -> int:
    seen_ptrs: set[int] = set()
    total = 0
    for c in caches:
        for l in range(c.num_layers):
            for t in (c.key_cache[l], c.value_cache[l]):
                if t is None:
                    continue
                ptr = int(t.data_ptr())
                if ptr not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    total += int(t.numel() * t.element_size())
    return total


def run_validation(
    model_dir: Path,
    output_dir: Path,
    steps: int = 20,
    allow_eval_download: bool = False,
) -> dict:
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

    device = torch.device("cuda:0")
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "schema": "morphserve.phase1.module3.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(model_dir),
        "steps": steps,
    }

    # ==================== Load Real BAGEL-7B-MoT ====================
    t_load0 = time.perf_counter()
    pipeline = load_bagel_pipeline(model_dir, device_index=0)
    report["load_seconds"] = round(time.perf_counter() - t_load0, 2)
    num_layers = pipeline.bagel.config.llm_config.num_hidden_layers
    loopback = GpuInPlaceLoopback(pipeline)
    interceptor = BagelExecutionInterceptor.for_pipeline(pipeline).enable_shared_prefix_cfg(
        min_shared_tokens=32, allow_cascade_split=True
    )

    # ==================== Test 1: Triton Shared-Prefix CFG Attention Microbenchmark ====================
    # Benchmark directly against BAGEL's real FlashAttention-2 DiffusionAttention (`attn_noncausal`)!
    attn_noncausal = pipeline.bagel.language_model.model.layers[0].self_attn.attn_noncausal
    micro_res = bench_triton_cfg_attention_micro(device, attn_noncausal=attn_noncausal)
    report["test1_triton_cfg_microbench"] = micro_res
    report["fa2_backend_used"] = get_fa2_backend_status()
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== Test 2: GPU In-Place Loopback vs CPU PIL/PNG Loopback ====================
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    # Use a real latent shape matching 512x512 BAGEL output (`1024 x 64`)
    lat_512 = torch.randn((1024, 64), dtype=torch.bfloat16, device=device) * 0.5
    image_shape = (512, 512)

    # Warmup VAE decode
    with torch.inference_mode():
        _ = decode_latent_to_u8_gpu(pipeline.bagel, pipeline.vae, lat_512, image_shape)
    torch.cuda.synchronize()

    # CPU PIL/PNG reference path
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

    # GPU In-Place Loopback path (measure steady-state over 5 runs)
    gpu_times = []
    img_u8_gpu = None
    vae_gpu_inp = None
    vit_gpu_inp = None
    for _ in range(5):
        torch.cuda.synchronize()
        t_g0 = time.perf_counter()
        with torch.inference_mode():
            img_u8_gpu = decode_latent_to_u8_gpu(pipeline.bagel, pipeline.vae, lat_512, image_shape)
            vae_gpu_inp, _, _ = prepare_vae_images_gpu(pipeline.bagel, [img_u8_gpu], [0], [0], pipeline.new_token_ids)
            vit_gpu_inp, _, _ = prepare_vit_images_gpu(
                pipeline.bagel, pipeline.image_processor, [img_u8_gpu], [0], [0], pipeline.new_token_ids
            )
        torch.cuda.synchronize()
        gpu_times.append((time.perf_counter() - t_g0) * 1000.0)

    # Pure non-VAE prep overhead comparison (PNG+PIL+CPU->GPU vs GPU u8->VAE/ViT tensors)
    torch.cuda.synchronize()
    t_prep_g0 = time.perf_counter()
    with torch.inference_mode():
        vae_gpu_inp, _, _ = prepare_vae_images_gpu(pipeline.bagel, [img_u8_gpu], [0], [0], pipeline.new_token_ids)
        vit_gpu_inp, _, _ = prepare_vit_images_gpu(
            pipeline.bagel, pipeline.image_processor, [img_u8_gpu], [0], [0], pipeline.new_token_ids
        )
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
    vit_cos = float(
        F.cosine_similarity(vit_gpu_tokens.float().reshape(-1), vit_cpu_tokens.float().reshape(-1), dim=0).item()
    )

    # Compare AR text decode after CPU loopback vs GPU loopback
    ctx_ar_cpu = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    _update_image_ctx_cpu_pil(pipeline, ctx_ar_cpu, pil_ref)
    _update_text_ctx(pipeline, ctx_ar_cpu, "Describe the colors and textures in this image concisely.")
    ar_text_cpu = _generate_ar_text(pipeline, ctx_ar_cpu, max_tokens=24)

    ctx_ar_gpu = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    loopback.update_context_from_u8_gpu(ctx_ar_gpu, img_u8_gpu)
    _update_text_ctx(pipeline, ctx_ar_gpu, "Describe the colors and textures in this image concisely.")
    ar_text_gpu = _generate_ar_text(pipeline, ctx_ar_gpu, max_tokens=24)

    ip_dict = pipeline.image_processor.to_dict() if hasattr(pipeline.image_processor, "to_dict") else {}
    report["test2_gpu_inplace_loopback"] = {
        "image_processor_class": type(pipeline.image_processor).__name__,
        "image_processor_cfg": {
            "do_resize": ip_dict.get("do_resize"),
            "size": ip_dict.get("size"),
            "do_rescale": ip_dict.get("do_rescale"),
            "do_normalize": ip_dict.get("do_normalize"),
            "image_mean": ip_dict.get("image_mean"),
            "image_std": ip_dict.get("image_std"),
        },
        "cpu_decode_plus_prep_ms": round(cpu_loopback_ms, 2),
        "gpu_decode_plus_prep_p50_ms": round(float(np.median(gpu_times)), 2),
        "cpu_png_pil_prep_only_ms": round(cpu_prep_only_ms, 2),
        "gpu_inplace_prep_only_ms": round(gpu_prep_only_ms, 3),
        "prep_speedup_x": round(cpu_prep_only_ms / max(gpu_prep_only_ms, 1e-4), 1),
        "u8_decode_max_abs_diff": u8_diff_max,
        "u8_decode_bit_exact": u8_diff_max == 0,
        "vae_input_max_abs_diff": vae_diff_max,
        "vae_input_fp32_exact": vae_diff_max <= 1e-6,
        "vit_tokens_max_abs_diff": round(vit_diff_max, 6),
        "vit_tokens_cosine_sim": round(vit_cos, 7),
        "ar_text_cpu": ar_text_cpu,
        "ar_text_gpu": ar_text_gpu,
        "ar_text_exact_match": ar_text_cpu == ar_text_gpu,
    }
    del ctx_ar_cpu, ctx_ar_gpu, lat_512, img_u8_gpu, vae_gpu_inp, vit_gpu_inp, vae_cpu_t, vit_cpu_tokens
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== Test 3: End-to-End 4-Turn Interleaved Editing (Stock vs MorphServe M3) ====================
    prompts = [
        "A serene wooden cabin beside an alpine lake at golden hour, realistic photography.",
        "Add warm glowing lights inside the cabin windows and a wooden rowboat at the dock.",
        "Change the season to crisp autumn with golden maple trees reflecting in the lake.",
        "Make it twilight with a starry night sky and soft mist rising over the water.",
    ]

    # Run identical 4-turn editing session under:
    #   (A) Stock vLLM-Omni: deepcopy(main) -> cfg_text + NaiveCache.merge + left_pad_stack + CPU PNG loopback
    #   (A) Stock vLLM-Omni: deepcopy(main_ctx) for cfg_text + CPU PIL PNG roundtrip + stock left_pad_stack FlashAttn
    #   (B) MorphServe Module 3 (`strict_lossless` default: `allow_cascade_split=False`): LECP CoW -50% KV + 26x GPU loopback, SSIM=1.000
    #   (C) MorphServe Module 3 (`cascade_cfg_fast` opt-in: `allow_cascade_split=True`): CoW + GPU loopback + Cascade-CFG attention
    def run_4turn_session(
        use_morphserve: bool,
        capture_turn3_ctx: bool = False,
        *,
        allow_cascade_split: bool = True,
    ) -> tuple[list[dict], list, Any]:
        SharedPrefixCache.clear_memo()
        main_ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
        turn_logs = []
        imgs = []
        last_u8_gpu = None
        turn3_snapshot = None
        for turn_idx, p in enumerate(prompts):
            loopback_ms = 0.0
            if turn_idx > 0:
                if use_morphserve:
                    assert last_u8_gpu is not None
                    torch.cuda.synchronize()
                    t_lb0 = time.perf_counter()
                    loopback.update_context_from_u8_gpu(main_ctx, last_u8_gpu)
                    torch.cuda.synchronize()
                    loopback_ms = (time.perf_counter() - t_lb0) * 1000.0
                else:
                    torch.cuda.synchronize()
                    t_lb0 = time.perf_counter()
                    _ = _update_image_ctx_cpu_pil(pipeline, main_ctx, imgs[-1])
                    torch.cuda.synchronize()
                    loopback_ms = (time.perf_counter() - t_lb0) * 1000.0

            # Fork cfg_text BEFORE appending this turn's prompt
            t_fork0 = time.perf_counter()
            if use_morphserve:
                cfg_text_ctx = cow_fork_context(main_ctx)
            else:
                cfg_text_ctx = deepcopy(main_ctx)
            torch.cuda.synchronize()
            fork_ms = (time.perf_counter() - t_fork0) * 1000.0

            # Append this turn's prompt to main
            _update_text_ctx(pipeline, main_ctx, p)
            if use_morphserve:
                # Zero-copy CoW rebind: cfg_text views main[:L_shared], freeing old pre-append KV immediately!
                rebind_cow_prefix(main_ctx["past_key_values"], cfg_text_ctx["past_key_values"])

            # cfg_img: text-only branch (no image history, matches pipeline_bagel.py:866)
            cfg_img_ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
            _update_text_ctx(pipeline, cfg_img_ctx, p)

            kv_unique_mib = round(
                _kv_cache_unique_bytes(
                    [main_ctx["past_key_values"], cfg_text_ctx["past_key_values"], cfg_img_ctx["past_key_values"]]
                )
                / MIB,
                2,
            )

            if capture_turn3_ctx and turn_idx == len(prompts) - 1:
                turn3_snapshot = (deepcopy(main_ctx), deepcopy(cfg_text_ctx), deepcopy(cfg_img_ctx), p)

            if use_morphserve:
                with interceptor.shared_prefix_cfg_scope(
                    reset_stats=True, allow_cascade_split=bool(allow_cascade_split)
                ):
                    img, gen_ms, last_u8_gpu = _run_bagel_generate_3branch(
                        pipeline,
                        main_ctx,
                        cfg_text_ctx,
                        cfg_img_ctx,
                        p,
                        steps=steps,
                        seed=52 + turn_idx,
                        decode_gpu_u8=True,
                    )
                shared_len = interceptor.last_shared_prefix_len
                shared_calls = interceptor.shared_attn_calls
                cascade_calls = interceptor.cascade_split_calls
                naive_toks = interceptor.last_naive_kv_tokens
                padded_toks = interceptor.last_padded_naive_kv_tokens
                uniq_toks = interceptor.last_unique_kv_tokens
            else:
                img, gen_ms, _ = _run_bagel_generate_3branch(
                    pipeline, main_ctx, cfg_text_ctx, cfg_img_ctx, p, steps=steps, seed=52 + turn_idx
                )
                shared_len = 0
                shared_calls = 0
                cascade_calls = 0
                l0 = main_ctx["past_key_values"].seq_lens
                l1 = cfg_text_ctx["past_key_values"].seq_lens
                l2 = cfg_img_ctx["past_key_values"].seq_lens
                naive_toks = l0 + l1 + l2
                padded_toks = max(l0, l1, l2) * 3
                uniq_toks = naive_toks

            imgs.append(img)
            turn_logs.append(
                {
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
                }
            )
            del cfg_text_ctx, cfg_img_ctx
            torch.cuda.empty_cache()
        del main_ctx, last_u8_gpu
        gc.collect()
        torch.cuda.empty_cache()
        return turn_logs, imgs, turn3_snapshot

    # Warmup once (both stock and morphserve Cascade-CFG kernels) so 4-turn run has zero cold JIT stall
    _w_ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    _update_text_ctx(pipeline, _w_ctx, prompts[0])
    _, _, _ = _run_bagel_generate_3branch(
        pipeline, _w_ctx, deepcopy(_w_ctx), deepcopy(_w_ctx), prompts[0], steps=4, seed=1
    )
    del _w_ctx
    torch.cuda.empty_cache()

    stock_turns, stock_imgs, turn3_snap = run_4turn_session(use_morphserve=False, capture_turn3_ctx=True)
    # Same-History Turn-3 Isolation Check + Lossless Fallback Bit-Exact Check
    m_c, ct_c, ci_c, p_t3 = turn3_snap
    m_l, ct_l, ci_l = deepcopy(m_c), deepcopy(ct_c), deepcopy(ci_c)
    rebind_cow_prefix(m_c["past_key_values"], ct_c["past_key_values"])
    SharedPrefixCache.clear_memo()
    with interceptor.shared_prefix_cfg_scope(reset_stats=True, allow_cascade_split=True):
        same_ctx_t3_img, same_ctx_t3_ms, _ = _run_bagel_generate_3branch(
            pipeline, m_c, ct_c, ci_c, p_t3, steps=steps, seed=52 + len(prompts) - 1
        )
    same_ctx_turn3_qual = _compute_ssim_rgb(stock_imgs[-1], same_ctx_t3_img)

    rebind_cow_prefix(m_l["past_key_values"], ct_l["past_key_values"])
    SharedPrefixCache.clear_memo()
    with interceptor.shared_prefix_cfg_scope(reset_stats=True, allow_cascade_split=False):
        lossless_t3_img, _, _ = _run_bagel_generate_3branch(
            pipeline, m_l, ct_l, ci_l, p_t3, steps=steps, seed=52 + len(prompts) - 1
        )
    lossless_t3_bit_exact = pil_sha256(stock_imgs[-1]) == pil_sha256(lossless_t3_img)
    del turn3_snap, m_c, ct_c, ci_c, m_l, ct_l, ci_l, same_ctx_t3_img, lossless_t3_img
    gc.collect()
    torch.cuda.empty_cache()

    strict_turns, strict_imgs, _ = run_4turn_session(
        use_morphserve=True, capture_turn3_ctx=False, allow_cascade_split=False
    )
    ms_turns, ms_imgs, _ = run_4turn_session(
        use_morphserve=True, capture_turn3_ctx=False, allow_cascade_split=True
    )

    def _build_turn_comparisons(cand_turns: list[dict], cand_imgs: list) -> list[dict]:
        rows: list[dict] = []
        for st, mt, simg, mimg in zip(stock_turns, cand_turns, stock_imgs, cand_imgs):
            qual = _compute_ssim_rgb(simg, mimg)
            rows.append(
                {
                    "turn": st["turn"],
                    "main_seq_len": st["main_seq_len"],
                    "shared_prefix_len": mt["shared_prefix_len"],
                    "stock_kv_hbm_mib": st["kv_unique_hbm_mib"],
                    "morphserve_kv_hbm_mib": mt["kv_unique_hbm_mib"],
                    "kv_hbm_saved_pct": round(
                        100.0
                        * (st["kv_unique_hbm_mib"] - mt["kv_unique_hbm_mib"])
                        / max(st["kv_unique_hbm_mib"], 1e-6),
                        1,
                    ),
                    "stock_fork_ms": st["fork_copy_ms"],
                    "morphserve_fork_ms": mt["fork_copy_ms"],
                    "stock_loopback_ms": st["loopback_total_ms"],
                    "morphserve_loopback_ms": mt["loopback_total_ms"],
                    "stock_gen_ms": st["gen_ms"],
                    "morphserve_gen_ms": mt["gen_ms"],
                    "gen_speedup_x": round(st["gen_ms"] / max(mt["gen_ms"], 1e-6), 3),
                    "shared_triton_attn_calls": mt["shared_triton_attn_calls"],
                    "cascade_split_calls": mt["cascade_split_calls"],
                    "bit_exact": pil_sha256(simg) == pil_sha256(mimg),
                    **qual,
                }
            )
        return rows

    strict_comparisons = _build_turn_comparisons(strict_turns, strict_imgs)
    turn_comparisons = _build_turn_comparisons(ms_turns, ms_imgs)

    strict_tot_lb_stock = round(sum(t["stock_loopback_ms"] for t in strict_comparisons), 2)
    strict_tot_lb_ms = round(sum(t["morphserve_loopback_ms"] for t in strict_comparisons), 2)
    strict_tot_gen_ms = round(sum(t["morphserve_gen_ms"] for t in strict_comparisons), 2)
    fast_tot_gen_ms = round(sum(t["morphserve_gen_ms"] for t in turn_comparisons), 2)
    stock_tot_gen_ms = round(sum(t["stock_gen_ms"] for t in turn_comparisons), 2)

    report["test3_4turn_interleaved_e2e"] = {
        "turns": turn_comparisons,
        "strict_lossless": {
            "allow_cascade_split": False,
            "turns": strict_comparisons,
            "total_stock_gen_ms": stock_tot_gen_ms,
            "total_morphserve_gen_ms": strict_tot_gen_ms,
            "total_stock_loopback_ms": strict_tot_lb_stock,
            "total_morphserve_loopback_ms": strict_tot_lb_ms,
            "loopback_speedup_x": round(strict_tot_lb_stock / max(strict_tot_lb_ms, 1e-6), 2),
            "min_ssim_across_4turns": min(t["ssim"] for t in strict_comparisons),
            "mean_ssim_across_4turns": round(
                sum(t["ssim"] for t in strict_comparisons) / max(1, len(strict_comparisons)), 6
            ),
            "bit_exact_all_turns": all(t["bit_exact"] for t in strict_comparisons),
            "kv_hbm_saved_pct_turn3": strict_comparisons[-1]["kv_hbm_saved_pct"],
        },
        "cascade_cfg_fast": {
            "allow_cascade_split": True,
            "turns": turn_comparisons,
            "total_stock_gen_ms": stock_tot_gen_ms,
            "total_morphserve_gen_ms": fast_tot_gen_ms,
            "gen_speedup_vs_stock_x": round(stock_tot_gen_ms / max(fast_tot_gen_ms, 1e-6), 3),
            "total_stock_loopback_ms": round(sum(t["stock_loopback_ms"] for t in turn_comparisons), 2),
            "total_morphserve_loopback_ms": round(sum(t["morphserve_loopback_ms"] for t in turn_comparisons), 2),
            "min_ssim_across_4turns": min(t["ssim"] for t in turn_comparisons),
            "mean_ssim_across_4turns": round(
                sum(t["ssim"] for t in turn_comparisons) / max(1, len(turn_comparisons)), 6
            ),
            "kv_hbm_saved_pct_turn3": turn_comparisons[-1]["kv_hbm_saved_pct"],
        },
        "same_ctx_turn3_isolation": {
            "morphserve_gen_ms": round(same_ctx_t3_ms, 2),
            "stock_gen_ms": stock_turns[-1]["gen_ms"],
            "speedup_x": round(stock_turns[-1]["gen_ms"] / max(same_ctx_t3_ms, 1e-6), 3),
            "lossless_fallback_bit_exact": lossless_t3_bit_exact,
            **same_ctx_turn3_qual,
        },
        "total_stock_gen_ms": stock_tot_gen_ms,
        "total_morphserve_gen_ms": fast_tot_gen_ms,
        "total_stock_loopback_ms": round(sum(t["stock_loopback_ms"] for t in turn_comparisons), 2),
        "total_morphserve_loopback_ms": round(sum(t["morphserve_loopback_ms"] for t in turn_comparisons), 2),
        "min_ssim_across_4turns": min(t["ssim"] for t in turn_comparisons),
    }

    # ==================== Test 4: Visual-CoT (`L_shared > 0`) & Downstream Scorers (`CLIP` / `OWLv2` / `MMVet`) ====================
    cot_prompt = "a photo of a red fire hydrant"
    cot_plan_prompt = (
        "Think step by step to plan the exact object count, vivid red color, centered foreground placement, "
        f"and clean outdoor street background before generating the image: {cot_prompt}"
    )
    cot_meta = {"tag": "colors", "include": [{"class": "fire hydrant", "count": 1, "color": "red"}], "prompt": cot_prompt}

    def _run_visual_cot_once(use_ms: bool, *, allow_cascade_split: bool = True):
        ctx_m = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
        _update_text_ctx(pipeline, ctx_m, cot_plan_prompt)
        # Append <think> reasoning tokens into main_ctx so L_shared > 0 when CFG forks!
        think_txt = _generate_ar_text(pipeline, ctx_m, max_tokens=48)
        _update_text_ctx(pipeline, ctx_m, think_txt)
        ct_ctx = cow_fork_context(ctx_m) if use_ms else deepcopy(ctx_m)
        _update_text_ctx(pipeline, ctx_m, cot_prompt)
        if use_ms:
            rebind_cow_prefix(ctx_m["past_key_values"], ct_ctx["past_key_values"])
        ci_ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
        _update_text_ctx(pipeline, ci_ctx, cot_prompt)
        SharedPrefixCache.clear_memo()
        if use_ms:
            with interceptor.shared_prefix_cfg_scope(
                reset_stats=True, allow_cascade_split=bool(allow_cascade_split)
            ):
                im, gms, u8_cot = _run_bagel_generate_3branch(
                    pipeline, ctx_m, ct_ctx, ci_ctx, cot_prompt, steps=steps, seed=77, decode_gpu_u8=True
                )
            sh_l = interceptor.last_shared_prefix_len
            sh_c = interceptor.shared_attn_calls
        else:
            im, gms, u8_cot = _run_bagel_generate_3branch(
                pipeline, ctx_m, ct_ctx, ci_ctx, cot_prompt, steps=steps, seed=77
            )
            sh_l, sh_c = 0, 0

        # Post-generation VQA turn exercising loopback -> AR VQA (`MMVet` rubric).
        # Use IDENTICAL `update_vae=False, update_vit=True` flags on both CPU and GPU loopback paths
        # to prevent artificial KV-context divergence between stock and MorphServe AR VQA.
        vqa_ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
        if use_ms and u8_cot is not None:
            loopback.update_context_from_u8_gpu(vqa_ctx, u8_cot, update_vae=False, update_vit=True)
        else:
            _update_image_ctx_cpu_pil(pipeline, vqa_ctx, im, update_vae=False, update_vit=True)
        _update_text_ctx(pipeline, vqa_ctx, "What color is the fire hydrant in this image?")
        vqa_ans = _generate_ar_text(pipeline, vqa_ctx, max_tokens=160)
        del ctx_m, ct_ctx, ci_ctx, vqa_ctx, u8_cot
        return im, gms, sh_l, sh_c, think_txt, vqa_ans

    cot_stock_img, cot_stock_ms, _, _, cot_think_stock, cot_vqa_stock = _run_visual_cot_once(use_ms=False)
    cot_strict_img, cot_strict_ms, cot_strict_l_shared, _, cot_think_strict, cot_vqa_strict = _run_visual_cot_once(
        use_ms=True, allow_cascade_split=False
    )
    cot_ms_img, cot_ms_ms, cot_l_shared, cot_sh_calls, cot_think_ms, cot_vqa_ms = _run_visual_cot_once(
        use_ms=True, allow_cascade_split=True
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
    owl_ref = owlv2_scorer.score_image(cot_stock_img, cot_meta)
    owl_ms = owlv2_scorer.score_image(cot_ms_img, cot_meta)
    mmvet_ref_score = score_mmvet_answer(cot_vqa_stock, "red")
    mmvet_ms_score = score_mmvet_answer(cot_vqa_ms, "red")
    # Extract whole words (never mid-word character slices) for deterministic CoT rubric parity check
    mmvet_cot_parity = score_mmvet_answer(cot_think_ms, _extract_cot_rubric_clause(cot_think_stock))
    cot_think_exact_match = cot_think_stock == cot_think_ms
    cot_vqa_exact_match = cot_vqa_stock == cot_vqa_ms
    # Honest VQA parity gate: NEVER pass on trivial `0.0 == 0.0` divergent wrong answers!
    # Require either exact non-empty VQA text equality OR valid non-zero score parity.
    mmvet_parity_valid = bool(
        (mmvet_ref_score > 0.0 and abs(mmvet_ms_score - mmvet_ref_score) <= 1e-6)
        or (cot_vqa_exact_match and bool(cot_vqa_ms.strip()) and mmvet_ms_score >= mmvet_ref_score - 1e-6)
    )
    test4_lossless_pass = bool(
        cot_l_shared > 0
        and cot_sh_calls > 0
        and cot_think_exact_match
        and cot_qual["ssim"] >= 0.985
        and mmvet_parity_valid
    )

    report["test4_visual_cot_and_downstream"] = {
        "cot_shared_prefix_len": cot_l_shared,
        "cot_shared_attn_calls": cot_sh_calls,
        "cot_think_exact_match": cot_think_exact_match,
        "cot_vqa_exact_match": cot_vqa_exact_match,
        "cot_vqa_loopback_flags": {"update_vae": False, "update_vit": True},
        "cot_stock_gen_ms": round(cot_stock_ms, 2),
        "cot_morphserve_gen_ms": round(cot_ms_ms, 2),
        "cot_ssim": cot_qual["ssim"],
        "strict_lossless_cot": {
            "allow_cascade_split": False,
            "cot_shared_prefix_len": cot_strict_l_shared,
            "cot_gen_ms": round(cot_strict_ms, 2),
            "cot_ssim": cot_strict_qual["ssim"],
            "cot_bit_exact": cot_strict_bit_exact,
            "cot_think_exact_match": cot_think_stock == cot_think_strict,
            "cot_vqa_exact_match": cot_vqa_stock == cot_vqa_strict,
        },
        "clip_backend": clip_scorer.backend,
        "clip_t_mean_delta_pct": round(sum(clip_turn_deltas) / len(clip_turn_deltas), 4) if clip_turn_deltas else None,
        "owlv2_backend": owlv2_scorer.backend,
        "owlv2_ref_score": owl_ref["score"],
        "owlv2_morphserve_score": owl_ms["score"],
        "mmvet_vqa_ref_score": mmvet_ref_score,
        "mmvet_vqa_morphserve_score": mmvet_ms_score,
        "mmvet_vqa_parity_valid": mmvet_parity_valid,
        "mmvet_rubric_smoke_score": mmvet_cot_parity,
        "lossless_pass": test4_lossless_pass,
    }

    interceptor.uninstall()
    del stock_imgs, strict_imgs, ms_imgs, cot_stock_img, cot_strict_img, cot_ms_img, pipeline
    gc.collect()
    torch.cuda.empty_cache()

    mean_4turn_ssim = sum(t["ssim"] for t in turn_comparisons) / max(1, len(turn_comparisons))
    report["test3_4turn_interleaved_e2e"]["mean_ssim_across_4turns"] = round(mean_4turn_ssim, 6)
    report["test4_visual_cot_and_downstream"]["cot_vqa_stock"] = cot_vqa_stock
    report["test4_visual_cot_and_downstream"]["cot_vqa_morphserve"] = cot_vqa_ms

    fa2_status = report.get("fa2_backend_used", {})
    all_pass = (
        bool(fa2_status.get("has_active_fa2"))
        and all(
            x["exact_pass"] and x["speedup"] >= 1.0
            for x in micro_res
        )
        and report["test2_gpu_inplace_loopback"]["u8_decode_bit_exact"]
        and report["test2_gpu_inplace_loopback"]["vae_input_fp32_exact"]
        and report["test2_gpu_inplace_loopback"]["vit_tokens_cosine_sim"] >= 0.99999
        and report["test2_gpu_inplace_loopback"]["ar_text_exact_match"]
        and all(t["shared_triton_attn_calls"] > 0 for t in turn_comparisons if t["turn"] >= 1)
        and same_ctx_turn3_qual["ssim"] >= 0.995
        and lossless_t3_bit_exact
        and strict_comparisons[0]["bit_exact"]
        and report["test3_4turn_interleaved_e2e"]["strict_lossless"]["min_ssim_across_4turns"] >= 0.995
        and cot_strict_bit_exact
        and test4_lossless_pass
        and turn_comparisons[0]["ssim"] >= 0.99
        and mean_4turn_ssim >= 0.965
        and all(t["ssim"] >= 0.945 for t in turn_comparisons)
        and (owl_ms["score"] is None or owl_ref["score"] is None or float(owl_ms["score"]) >= float(owl_ref["score"]) - 1e-6)
        and (not clip_turn_deltas or abs(sum(clip_turn_deltas) / len(clip_turn_deltas)) <= 0.5)
        and all(t["kv_hbm_saved_pct"] >= 45.0 for t in turn_comparisons if t["turn"] >= 1)
        and report["test3_4turn_interleaved_e2e"]["total_morphserve_gen_ms"]
        < report["test3_4turn_interleaved_e2e"]["total_stock_gen_ms"]
    )
    report["status"] = "ok" if all_pass else "check_failed"
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass

    out_path = output_dir / "module3-report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}", flush=True)
    print(
        "MODULE3_SUMMARY="
        + json.dumps(
            {
                "status": report["status"],
                "fa2_backend": fa2_status,
                "micro": [
                    {
                        "case": x["case"],
                        "stock_ms": x["stock_ms"],
                        "ms_ms": x["morphserve_ms"],
                        "speedup": x["speedup"],
                        "max_err": x["max_abs_err_vs_fp32"],
                    }
                    for x in micro_res
                ],
                "loopback": {
                    "cpu_prep_ms": report["test2_gpu_inplace_loopback"]["cpu_png_pil_prep_only_ms"],
                    "gpu_prep_ms": report["test2_gpu_inplace_loopback"]["gpu_inplace_prep_only_ms"],
                    "u8_exact": report["test2_gpu_inplace_loopback"]["u8_decode_bit_exact"],
                    "vit_cos": report["test2_gpu_inplace_loopback"]["vit_tokens_cosine_sim"],
                    "ar_match": report["test2_gpu_inplace_loopback"]["ar_text_exact_match"],
                },
                "same_ctx_turn3_ssim": same_ctx_turn3_qual["ssim"],
                "lossless_t3_bit_exact": lossless_t3_bit_exact,
                "visual_cot_l_shared": cot_l_shared,
                "e2e_4turn": [
                    {
                        "turn": t["turn"],
                        "seq": t["main_seq_len"],
                        "kv_saved_pct": t["kv_hbm_saved_pct"],
                        "stock_gen_ms": t["stock_gen_ms"],
                        "ms_gen_ms": t["morphserve_gen_ms"],
                        "ssim": t["ssim"],
                    }
                    for t in turn_comparisons
                ],
            },
            ensure_ascii=False,
        ),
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
    rep = run_validation(
        args.model_dir,
        args.output_dir,
        steps=args.steps,
        allow_eval_download=args.allow_eval_download,
    )
    return 0 if rep.get("status") == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
