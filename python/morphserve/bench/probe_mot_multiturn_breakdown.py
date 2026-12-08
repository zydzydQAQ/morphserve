"""Fine-Grained Multi-Turn Input-Sensitivity & Component Breakdown Profiler (1x1 A100).

Profiles end-to-end multi-turn inference on BAGEL-7B-MoT (tight_mot) and optionally
InternVL-U (bridge_mllm_dit) using CUDA Events to decompose every turn into disjoint
sub-components:
  - Image prep (CPU PIL/PNG vs. GPU in-place)
  - VAE encode vs. VAE KV-prefill (MoT 28-layer)
  - ViT encode (SigLIP + connector) vs. ViT KV-prefill (MoT 28-layer)
  - Text prep vs. Text KV-prefill
  - CFG fork (CoW vs. deepcopy) + cfg_img text prefill
  - AR decode (first token vs. steady TPOT; Attention vs. MLP vs. other)
  - DiT prep + DiT denoise (Attention vs. MLP vs. other) + VAE decode

Controlled sweeps:
  1. sweep1_chained_edit_turns_x_res:
       Q2 Chained Edit (T0..T3, 20 steps) at 512x512 and 1024x1024 (+ T1 CPU PIL comparison).
  2. sweep2_cocreation_interleaved:
       Q1 Co-Creation (AR -> DiT -> AR -> DiT, 4 turns, 96 AR tok, 20 DiT steps) at 512^2 & 1024^2.
  3. sweep3_vqa_image_count:
       Q3 Multi-Image VQA with 0, 1 (512^2), 1 (1024^2), 2 (512^2), 3 (512^2) images
       (fixed ~32-tok text prompt, fixed 64 AR output tokens, ignore_eos=True).
  4. sweep4_text_input_length:
       Text input length sweep (32, 128, 512, 1024, 2048 tokens) under:
         (a) 0-image pure-text AR (64 output tokens),
         (b) 1-image 512^2 VQA AR (64 output tokens),
         (c) 512^2 DiT T2I (32, 256, 1024 tokens; 20 steps).
  5. sweep5_output_length_and_steps:
       AR output length sweep (16, 64, 128, 192 tokens; 1-img VQA) and
       DiT denoising step sweep (10, 20, 30 steps; 512^2 T2I).
  6. internvl_u_comparison (optional when --ivlu-dir is provided):
       Bridge-architecture contrast across 4-turn Chained Edit (512^2 & 1024^2),
       0/1/2-image AR VQA, and text length (32, 512, 2048 tokens).

Supports `--dry-run` for fast torch-free offline schema & logic verification.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import gc
import io
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator

MIB = 1024**2
GIB = 1024**3


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "std": 0.0, "cv_pct": 0.0, "min": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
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
        "max": round(s[-1], 3),
    }


def compute_shares(components_ms: dict[str, float]) -> dict[str, Any]:
    """Compute total ms and percentage share for a disjoint component dictionary."""
    clean = {k: round(max(0.0, float(v)), 3) for k, v in components_ms.items()}
    total = sum(clean.values())
    pct = {
        k: round(100.0 * v / total, 2) if total > 1e-9 else 0.0
        for k, v in clean.items()
    }
    return {"total_ms": round(total, 3), "ms": clean, "pct": pct}


def _write_json(path: Path | None, payload: dict[str, Any]) -> None:
    txt = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(txt, encoding="utf-8")


def _make_synthetic_rgb_image(width: int, height: int, seed: int = 0) -> Any:
    """Create a deterministic structured RGB PIL image (realistic entropy for PNG/ViT/VAE)."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(2026 + int(seed))
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    r = (0.5 + 0.35 * np.sin(6.0 * x + seed) + 0.15 * y)
    g = (0.5 + 0.35 * np.cos(5.0 * y - seed) + 0.15 * x)
    b = (0.4 + 0.40 * np.sin(4.0 * (x + y) + 0.5 * seed))
    noise = rng.normal(0.0, 0.04, size=(height, width, 3)).astype(np.float32)
    arr = np.clip(np.stack([r, g, b], axis=-1) + noise, 0.0, 1.0)
    return Image.fromarray((arr * 255.0).astype(np.uint8), mode="RGB")


def _build_prompt_with_exact_tokens(tokenizer: Any, target_tokens: int) -> tuple[str, int]:
    """Build a natural English text prompt whose tokenized length matches `target_tokens`."""
    base_sentences = [
        "Describe the lighting, spatial layout, surface textures, and color palette in this scene with clear technical detail.",
        "Pay close attention to foreground objects, architectural geometry, shadows cast across the ground, and atmospheric depth.",
        "Compare the contrast between warm highlights and cool ambient reflections along edges, glass, water, and foliage.",
        "Summarize how visual elements guide the viewer eye across the frame while maintaining consistent perspective and scale.",
    ]
    raw = " ".join(base_sentences * max(4, (target_tokens // 40) + 2))
    ids = tokenizer.encode(raw, add_special_tokens=False)
    while len(ids) < target_tokens:
        raw = raw + " " + " ".join(base_sentences)
        ids = tokenizer.encode(raw, add_special_tokens=False)
    sliced = ids[:target_tokens]
    text = tokenizer.decode(sliced, skip_special_tokens=True).strip()
    actual = len(tokenizer.encode(text, add_special_tokens=False))
    return text, actual


def _kv_unique_mib(caches: list[Any]) -> float:
    seen: set[int] = set()
    total = 0
    for pkv in caches:
        if pkv is None:
            continue
        for buf in (getattr(pkv, "key_cache", None), getattr(pkv, "value_cache", None)):
            if not buf:
                continue
            vals = buf.values() if isinstance(buf, dict) else buf
            for t in vals:
                if t is not None and hasattr(t, "data_ptr"):
                    ptr = int(t.data_ptr())
                    if ptr not in seen:
                        seen.add(ptr)
                        total += int(t.numel() * t.element_size())
    return round(total / MIB, 2)


def _tensor_tree_bytes(obj: Any, seen: set[int] | None = None) -> int:
    if seen is None:
        seen = set()
    if obj is None:
        return 0
    if hasattr(obj, "data_ptr") and hasattr(obj, "numel") and hasattr(obj, "element_size"):
        ptr = int(obj.data_ptr())
        if ptr in seen:
            return 0
        seen.add(ptr)
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_tensor_tree_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_tree_bytes(v, seen) for v in obj)
    return 0


def _gpu_mem_snapshot(device: Any) -> dict[str, float]:
    import torch

    return {
        "alloc_mib": round(torch.cuda.memory_allocated(device) / MIB, 2),
        "reserved_mib": round(torch.cuda.memory_reserved(device) / MIB, 2),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / MIB, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / MIB, 2),
    }


@contextmanager
def _cuda_module_timer(modules: dict[str, list[Any]]) -> Iterator[dict[str, list[tuple[Any, Any]]]]:
    """Attach lightweight CUDA-Event forward hooks to named module groups; zero sync during execution."""
    import torch

    records: dict[str, list[tuple[Any, Any]]] = {k: [] for k in modules}
    pending: dict[int, list[Any]] = {}
    handles: list[Any] = []

    def _mk_pre(mid: int):
        def _pre(_m: Any, _inp: Any) -> None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            pending.setdefault(mid, []).append(ev)
        return _pre

    def _mk_post(group_name: str, mid: int):
        def _post(_m: Any, _inp: Any, _out: Any) -> None:
            stack = pending.get(mid)
            if stack:
                ev_s = stack.pop()
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_e.record()
                records[group_name].append((ev_s, ev_e))
        return _post

    for gname, mod_list in modules.items():
        for mod in mod_list:
            if mod is None:
                continue
            mid = id(mod)
            handles.append(mod.register_forward_pre_hook(_mk_pre(mid)))
            handles.append(mod.register_forward_hook(_mk_post(gname, mid)))
    try:
        yield records
    finally:
        for h in handles:
            h.remove()


def _sum_cuda_events_ms(pairs: list[tuple[Any, Any]]) -> float:
    return float(sum(float(s.elapsed_time(e)) for s, e in pairs))


@contextmanager
def _wrap_method_cuda_timer(obj: Any, method_name: str) -> Iterator[list[tuple[Any, Any]]]:
    """Time every call to `getattr(obj, method_name)` with CUDA events and always restore."""
    import torch

    pairs: list[tuple[Any, Any]] = []
    orig = getattr(obj, method_name)

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        out = orig(*args, **kwargs)
        ev_e.record()
        pairs.append((ev_s, ev_e))
        return out

    setattr(obj, method_name, _wrapped)
    try:
        yield pairs
    finally:
        setattr(obj, method_name, orig)


# ==============================================================================
# BAGEL-7B-MoT Fine-Grained Multi-Turn Profiler
# ==============================================================================


class BagelFineProfiler:
    """Disjoint CUDA-event profiler for BAGEL-7B-MoT multi-turn inference."""

    def __init__(self, pipeline: Any) -> None:
        from morphserve.worker import BagelExecutionInterceptor

        self.pipeline = pipeline
        self.bagel = pipeline.bagel
        self.vae = pipeline.vae
        self.device = pipeline.device
        self.num_layers = int(self.bagel.config.llm_config.num_hidden_layers)
        self.layers = list(self.bagel.language_model.model.layers)
        self.interceptor = BagelExecutionInterceptor.for_pipeline(pipeline)
        self.attn_mods = [getattr(l, "self_attn", None) for l in self.layers]
        self.qkv_mods = [getattr(getattr(l, "self_attn", None), "qkv_proj", None) for l in self.layers]
        self.o_mods = [getattr(getattr(l, "self_attn", None), "o_proj", None) for l in self.layers]
        self.mlp_und_mods = [getattr(l, "mlp", None) for l in self.layers]
        self.mlp_gen_mods = [getattr(l, "mlp_moe_gen", None) for l in self.layers]
        self.lm_head_mod = getattr(self.bagel.language_model, "lm_head", None)

    def new_ctx(self) -> dict[str, Any]:
        from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

        return {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(self.num_layers)}

    def warmup(self) -> None:
        """Warm up AR, ViT, VAE encode/decode, and DiT at 512^2 so measured trials are steady-state."""
        import torch
        from morphserve.kernels import cow_fork_context, decode_latent_to_u8_gpu

        img = _make_synthetic_rgb_image(512, 512, seed=999)
        ctx = self.new_ctx()
        _ = self.profile_image_inject_pil(ctx, [img], update_vae=True, update_vit=True, png_roundtrip=False)
        _ = self.profile_text_prefill(ctx, "Warmup prompt describing a mountain lake at sunrise.")
        _ = self.profile_ar_decode(ctx, max_tokens=8, ignore_eos=True)
        cfg_t = cow_fork_context(ctx)
        cfg_i = self.new_ctx()
        _ = self.profile_text_prefill(cfg_i, "Warmup prompt describing a mountain lake at sunrise.")
        _ = self.profile_dit_turn(ctx, cfg_t, cfg_i, "Warmup prompt.", height=512, width=512, steps=2, seed=1)
        # Also warm up 1024x1024 shapes (1 step)
        ctx1k = self.new_ctx()
        _ = self.profile_text_prefill(ctx1k, "Warmup 1024.")
        cfg1k_t = cow_fork_context(ctx1k)
        cfg1k_i = cow_fork_context(ctx1k)
        _ = self.profile_dit_turn(ctx1k, cfg1k_t, cfg1k_i, "Warmup 1024.", height=1024, width=1024, steps=2, seed=2)
        del ctx, cfg_t, cfg_i, ctx1k, cfg1k_t, cfg1k_i, img
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(self.device)

    def profile_image_inject_pil(
        self,
        ctx: dict[str, Any],
        pil_images: list[Any],
        *,
        update_vae: bool = True,
        update_vit: bool = True,
        png_roundtrip: bool = False,
    ) -> dict[str, Any]:
        """Inject 1..K PIL images one-by-one into `ctx` with disjoint timing for prep, VAE/ViT encode, and KV prefill."""
        import numpy as np
        from PIL import Image
        import torch

        seq_before = int(ctx["past_key_values"].seq_lens)
        acc = {
            "img_prep_ms": 0.0, "vae_encode_ms": 0.0, "vae_kv_prefill_ms": 0.0,
            "vit_encode_ms": 0.0, "vit_kv_prefill_ms": 0.0,
            "vae_tokens_added": 0, "vit_tokens_added": 0,
        }

        def _vae_tf(v: Any) -> Any:
            return (torch.from_numpy(np.array(v.convert("RGB"), copy=True)).float() / 127.5 - 1.0).permute(2, 0, 1)

        def _vit_tf(v: Any) -> Any:
            return self.pipeline.image_processor(images=v, return_tensors="pt").pixel_values[0]

        for im in pil_images:
            torch.cuda.synchronize(self.device)
            t_prep0 = time.perf_counter()
            if png_roundtrip:
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                buf.seek(0)
                reloaded = Image.open(buf).convert("RGB")
            else:
                reloaded = im

            curr_lens, curr_rope = ctx["kv_lens"], ctx["ropes"]
            vae_inp = vit_inp = None
            nl_vae, nr_vae = curr_lens, curr_rope
            if update_vae:
                vae_inp, nl_vae, nr_vae = self.bagel.prepare_vae_images(
                    curr_kvlens=curr_lens, curr_rope=curr_rope, images=[reloaded],
                    transforms=_vae_tf, new_token_ids=self.pipeline.new_token_ids,
                )
                vae_inp = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in vae_inp.items()}
                curr_lens, curr_rope = nl_vae, nr_vae

            nl_vit, nr_vit = curr_lens, curr_rope
            if update_vit:
                vit_inp, nl_vit, nr_vit = self.bagel.prepare_vit_images(
                    curr_kvlens=curr_lens, curr_rope=curr_rope, images=[reloaded],
                    transforms=_vit_tf, new_token_ids=self.pipeline.new_token_ids,
                )
                for k in ("packed_indexes", "packed_key_value_indexes", "key_values_lens"):
                    vit_inp.pop(k, None)
                vit_inp = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in vit_inp.items()}

            torch.cuda.synchronize(self.device)
            step_prep_ms = (time.perf_counter() - t_prep0) * 1000.0
            one = self._exec_image_updates_timed(
                ctx, vae_inp=vae_inp, nl_vae=nl_vae, nr_vae=nr_vae,
                vit_inp=vit_inp, nl_vit=nl_vit, nr_vit=nr_vit,
                img_prep_ms=step_prep_ms, seq_before=int(ctx["past_key_values"].seq_lens),
                path_kind="cpu_pil_png" if png_roundtrip else "cpu_pil",
            )
            for k in ("img_prep_ms", "vae_encode_ms", "vae_kv_prefill_ms", "vit_encode_ms", "vit_kv_prefill_ms"):
                acc[k] += float(one[k])
            acc["vae_tokens_added"] += int(one["vae_tokens_added"])
            acc["vit_tokens_added"] += int(one["vit_tokens_added"])

        seq_after = int(ctx["past_key_values"].seq_lens)
        return {
            "path": "cpu_pil_png" if png_roundtrip else "cpu_pil",
            "img_prep_ms": round(acc["img_prep_ms"], 3),
            "vae_encode_ms": round(acc["vae_encode_ms"], 3),
            "vae_kv_prefill_ms": round(acc["vae_kv_prefill_ms"], 3),
            "vit_encode_ms": round(acc["vit_encode_ms"], 3),
            "vit_kv_prefill_ms": round(acc["vit_kv_prefill_ms"], 3),
            "total_inject_ms": round(
                acc["img_prep_ms"] + acc["vae_encode_ms"] + acc["vae_kv_prefill_ms"]
                + acc["vit_encode_ms"] + acc["vit_kv_prefill_ms"], 3
            ),
            "vae_tokens_added": acc["vae_tokens_added"],
            "vit_tokens_added": acc["vit_tokens_added"],
            "total_tokens_added": seq_after - seq_before,
            "seq_len_after": seq_after,
        }

    def profile_image_inject_gpu_u8(
        self,
        ctx: dict[str, Any],
        u8_images: list[Any],
        *,
        update_vae: bool = True,
        update_vit: bool = True,
    ) -> dict[str, Any]:
        """Inject 1..K GPU uint8 images one-by-one via zero-CPU loopback with disjoint sub-component timing."""
        import torch
        from morphserve.kernels import prepare_vae_images_gpu, prepare_vit_images_gpu

        seq_before = int(ctx["past_key_values"].seq_lens)
        acc = {
            "img_prep_ms": 0.0, "vae_encode_ms": 0.0, "vae_kv_prefill_ms": 0.0,
            "vit_encode_ms": 0.0, "vit_kv_prefill_ms": 0.0,
            "vae_tokens_added": 0, "vit_tokens_added": 0,
        }
        for img_u8 in u8_images:
            torch.cuda.synchronize(self.device)
            t_prep0 = time.perf_counter()
            curr_lens, curr_rope = ctx["kv_lens"], ctx["ropes"]
            vae_inp = vit_inp = None
            nl_vae, nr_vae = curr_lens, curr_rope
            if update_vae:
                vae_inp, nl_vae, nr_vae = prepare_vae_images_gpu(
                    self.bagel, [img_u8], curr_lens, curr_rope, self.pipeline.new_token_ids
                )
                curr_lens, curr_rope = nl_vae, nr_vae
            nl_vit, nr_vit = curr_lens, curr_rope
            if update_vit:
                vit_inp, nl_vit, nr_vit = prepare_vit_images_gpu(
                    self.bagel, self.pipeline.image_processor, [img_u8], curr_lens, curr_rope, self.pipeline.new_token_ids
                )
            torch.cuda.synchronize(self.device)
            step_prep_ms = (time.perf_counter() - t_prep0) * 1000.0
            one = self._exec_image_updates_timed(
                ctx, vae_inp=vae_inp, nl_vae=nl_vae, nr_vae=nr_vae,
                vit_inp=vit_inp, nl_vit=nl_vit, nr_vit=nr_vit,
                img_prep_ms=step_prep_ms, seq_before=int(ctx["past_key_values"].seq_lens),
                path_kind="gpu_u8_loopback",
            )
            for k in ("img_prep_ms", "vae_encode_ms", "vae_kv_prefill_ms", "vit_encode_ms", "vit_kv_prefill_ms"):
                acc[k] += float(one[k])
            acc["vae_tokens_added"] += int(one["vae_tokens_added"])
            acc["vit_tokens_added"] += int(one["vit_tokens_added"])

        seq_after = int(ctx["past_key_values"].seq_lens)
        return {
            "path": "gpu_u8_loopback",
            "img_prep_ms": round(acc["img_prep_ms"], 3),
            "vae_encode_ms": round(acc["vae_encode_ms"], 3),
            "vae_kv_prefill_ms": round(acc["vae_kv_prefill_ms"], 3),
            "vit_encode_ms": round(acc["vit_encode_ms"], 3),
            "vit_kv_prefill_ms": round(acc["vit_kv_prefill_ms"], 3),
            "total_inject_ms": round(
                acc["img_prep_ms"] + acc["vae_encode_ms"] + acc["vae_kv_prefill_ms"]
                + acc["vit_encode_ms"] + acc["vit_kv_prefill_ms"], 3
            ),
            "vae_tokens_added": acc["vae_tokens_added"],
            "vit_tokens_added": acc["vit_tokens_added"],
            "total_tokens_added": seq_after - seq_before,
            "seq_len_after": seq_after,
        }

    def _exec_image_updates_timed(
        self,
        ctx: dict[str, Any],
        *,
        vae_inp: dict[str, Any] | None,
        nl_vae: list[int],
        nr_vae: list[int],
        vit_inp: dict[str, Any] | None,
        nl_vit: list[int],
        nr_vit: list[int],
        img_prep_ms: float,
        seq_before: int,
        path_kind: str,
    ) -> dict[str, Any]:
        import torch

        vae_encode_ms = 0.0
        vae_kv_prefill_ms = 0.0
        vae_tokens_added = 0
        vit_encode_ms = 0.0
        vit_kv_prefill_ms = 0.0
        vit_tokens_added = 0

        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if vae_inp is not None:
                seed = 10007 + (int(ctx["ropes"][0]) if ctx.get("ropes") else 0)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                seq_v0 = int(ctx["past_key_values"].seq_lens)
                ev_vs = torch.cuda.Event(enable_timing=True)
                ev_ve = torch.cuda.Event(enable_timing=True)
                with _wrap_method_cuda_timer(self.vae, "encode") as vae_enc_pairs:
                    ev_vs.record()
                    ctx["past_key_values"] = self.bagel.forward_cache_update_vae(
                        self.vae, ctx["past_key_values"], **vae_inp
                    )
                    ev_ve.record()
                torch.cuda.synchronize(self.device)
                ctx["kv_lens"], ctx["ropes"] = nl_vae, nr_vae
                vae_total_ms = float(ev_vs.elapsed_time(ev_ve))
                vae_encode_ms = _sum_cuda_events_ms(vae_enc_pairs)
                vae_kv_prefill_ms = max(0.0, vae_total_ms - vae_encode_ms)
                vae_tokens_added = int(ctx["past_key_values"].seq_lens) - seq_v0

            if vit_inp is not None:
                seq_i0 = int(ctx["past_key_values"].seq_lens)
                ev_is = torch.cuda.Event(enable_timing=True)
                ev_ie = torch.cuda.Event(enable_timing=True)
                vit_mod = getattr(self.bagel, "vit_model", None)
                conn_mod = getattr(self.bagel, "connector", None)
                with _wrap_method_cuda_timer(vit_mod, "forward") as vit_pairs:
                    if conn_mod is not None:
                        with _cuda_module_timer({"connector": [conn_mod]}) as conn_rec:
                            ev_is.record()
                            ctx["past_key_values"] = self.bagel.forward_cache_update_vit(
                                ctx["past_key_values"], **vit_inp
                            )
                            ev_ie.record()
                    else:
                        conn_rec = {"connector": []}
                        ev_is.record()
                        ctx["past_key_values"] = self.bagel.forward_cache_update_vit(
                            ctx["past_key_values"], **vit_inp
                        )
                        ev_ie.record()
                torch.cuda.synchronize(self.device)
                ctx["kv_lens"], ctx["ropes"] = nl_vit, nr_vit
                vit_total_ms = float(ev_is.elapsed_time(ev_ie))
                vit_encode_ms = _sum_cuda_events_ms(vit_pairs) + _sum_cuda_events_ms(conn_rec["connector"])
                vit_kv_prefill_ms = max(0.0, vit_total_ms - vit_encode_ms)
                vit_tokens_added = int(ctx["past_key_values"].seq_lens) - seq_i0

        seq_after = int(ctx["past_key_values"].seq_lens)
        return {
            "path": path_kind,
            "img_prep_ms": round(img_prep_ms, 3),
            "vae_encode_ms": round(vae_encode_ms, 3),
            "vae_kv_prefill_ms": round(vae_kv_prefill_ms, 3),
            "vit_encode_ms": round(vit_encode_ms, 3),
            "vit_kv_prefill_ms": round(vit_kv_prefill_ms, 3),
            "total_inject_ms": round(img_prep_ms + vae_encode_ms + vae_kv_prefill_ms + vit_encode_ms + vit_kv_prefill_ms, 3),
            "vae_tokens_added": vae_tokens_added,
            "vit_tokens_added": vit_tokens_added,
            "total_tokens_added": seq_after - seq_before,
            "seq_len_after": seq_after,
        }

    def profile_text_prefill(self, ctx: dict[str, Any], prompt: str) -> dict[str, Any]:
        import torch

        seq_before = int(ctx["past_key_values"].seq_lens)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        inp, nl, nr = self.bagel.prepare_prompts(
            curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], prompts=[prompt],
            tokenizer=self.pipeline.tokenizer, new_token_ids=self.pipeline.new_token_ids,
        )
        inp = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        torch.cuda.synchronize(self.device)
        text_prep_ms = (time.perf_counter() - t0) * 1000.0

        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ev_s.record()
            ctx["past_key_values"] = self.bagel.forward_cache_update_text(ctx["past_key_values"], **inp)
            ev_e.record()
        torch.cuda.synchronize(self.device)
        ctx["kv_lens"], ctx["ropes"] = nl, nr
        kv_prefill_ms = float(ev_s.elapsed_time(ev_e))
        seq_after = int(ctx["past_key_values"].seq_lens)
        return {
            "text_prep_ms": round(text_prep_ms, 3),
            "text_kv_prefill_ms": round(kv_prefill_ms, 3),
            "total_text_ms": round(text_prep_ms + kv_prefill_ms, 3),
            "tokens_added": seq_after - seq_before,
            "seq_len_after": seq_after,
        }

    def profile_ar_decode(
        self, ctx: dict[str, Any], *, max_tokens: int = 64, ignore_eos: bool = True
    ) -> dict[str, Any]:
        """Run unhooked production AR decode for exact latency + 4-step hooked probe for Attn/MLP shares."""
        import torch
        from morphserve.kernels import cow_fork_context
        import morphserve.worker.bagel_interceptor as bi_mod

        end_id = self.pipeline.new_token_ids["eos_token_id"]
        start_inp = self.bagel.prepare_start_tokens(ctx["kv_lens"], ctx["ropes"], self.pipeline.new_token_ids)
        curr_tokens = start_inp["packed_start_tokens"].to(self.device)
        pos_ids = start_inp["packed_query_position_ids"].to(self.device)

        torch.cuda.synchronize(self.device)
        step_wall_ms: list[float] = []
        gen_ids: list[int] = []

        ev_all_s = torch.cuda.Event(enable_timing=True)
        ev_all_e = torch.cuda.Event(enable_timing=True)

        # 1. Zero-overhead unhooked decode for true end-to-end AR latency & TPOT
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ev_all_s.record()
            for _ in range(int(max_tokens)):
                t_s0 = time.perf_counter()
                next_tokens, updated_caches = self.interceptor.forward_ar_step_batch(
                    [curr_tokens], [pos_ids], [ctx["past_key_values"]]
                )
                nxt_id = int(next_tokens.reshape(-1)[0].item())
                t_s1 = time.perf_counter()
                step_wall_ms.append((t_s1 - t_s0) * 1000.0)
                gen_ids.append(nxt_id)
                ctx["past_key_values"] = updated_caches[0]
                curr_tokens = next_tokens[0:1]
                pos_ids = pos_ids + 1
                if (not ignore_eos) and end_id is not None and nxt_id == int(end_id):
                    break
            ev_all_e.record()
        torch.cuda.synchronize(self.device)

        n_tok = len(gen_ids)
        ctx["kv_lens"] = [kl + n_tok for kl in ctx["kv_lens"]]
        ctx["ropes"] = [r + n_tok for r in ctx["ropes"]]
        total_decode_ms = float(ev_all_s.elapsed_time(ev_all_e))

        # 2. Lightweight 4-token hooked micro-probe on zero-copy CoW fork to extract per-token GPU op times
        probe_n = min(4, max(1, n_tok))
        p_ctx = cow_fork_context(ctx)
        p_tok = curr_tokens.clone()
        p_pos = pos_ids.clone()
        with _cuda_module_timer({
            "attn_mod": self.attn_mods,
            "qkv_proj": self.qkv_mods,
            "o_proj": self.o_mods,
            "mlp": self.mlp_und_mods,
            "lm_head": [self.lm_head_mod] if self.lm_head_mod is not None else [],
        }) as rec, _wrap_method_cuda_timer(bi_mod, "_sdpa_4d") as sdpa_pairs:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for _ in range(probe_n):
                    p_nxt, p_upd = self.interceptor.forward_ar_step_batch(
                        [p_tok], [p_pos], [p_ctx["past_key_values"]]
                    )
                    _ = int(p_nxt.reshape(-1)[0].item())
                    p_ctx["past_key_values"] = p_upd[0]
                    p_tok = p_nxt[0:1]
                    p_pos = p_pos + 1
        torch.cuda.synchronize(self.device)
        del p_ctx, p_tok, p_pos

        if rec["attn_mod"]:
            probe_attn_per_tok = _sum_cuda_events_ms(rec["attn_mod"]) / probe_n
        else:
            probe_attn_per_tok = (
                _sum_cuda_events_ms(rec["qkv_proj"])
                + _sum_cuda_events_ms(sdpa_pairs)
                + _sum_cuda_events_ms(rec["o_proj"])
            ) / probe_n
        probe_mlp_per_tok = _sum_cuda_events_ms(rec["mlp"]) / probe_n
        probe_lm_head_per_tok = _sum_cuda_events_ms(rec["lm_head"]) / probe_n

        attn_ms = min(total_decode_ms, probe_attn_per_tok * n_tok)
        mlp_ms = min(max(0.0, total_decode_ms - attn_ms), probe_mlp_per_tok * n_tok)
        lm_head_ms = min(max(0.0, total_decode_ms - attn_ms - mlp_ms), probe_lm_head_per_tok * n_tok)
        other_ms = max(0.0, total_decode_ms - attn_ms - mlp_ms - lm_head_ms)
        first_tok_ms = step_wall_ms[0] if step_wall_ms else 0.0
        tpots = step_wall_ms[1:] if len(step_wall_ms) > 1 else step_wall_ms

        return {
            "tokens_generated": n_tok,
            "first_token_step_ms": round(first_tok_ms, 3),
            "decode_rest_ms": round(sum(step_wall_ms[1:]), 3),
            "total_decode_cuda_ms": round(total_decode_ms, 3),
            "total_decode_wall_ms": round(sum(step_wall_ms), 3),
            "tpot_ms": _stats(tpots),
            "ar_attn_ms": round(attn_ms, 3),
            "ar_mlp_ms": round(mlp_ms, 3),
            "ar_lm_head_ms": round(lm_head_ms, 3),
            "ar_other_ms": round(other_ms, 3),
            "sublayer_probe_per_tok_ms": {
                "attn_ms": round(probe_attn_per_tok, 3),
                "mlp_ms": round(probe_mlp_per_tok, 3),
                "lm_head_ms": round(probe_lm_head_per_tok, 3),
            },
            "seq_len_after": int(ctx["past_key_values"].seq_lens),
        }

    def profile_dit_turn(
        self,
        main_ctx: dict[str, Any],
        cfg_text_ctx: dict[str, Any],
        cfg_img_ctx: dict[str, Any],
        prompt: str,
        *,
        height: int,
        width: int,
        steps: int,
        seed: int = 52,
    ) -> tuple[dict[str, Any], Any]:
        """Run DiT prep + generate_image (with Attn/MLP hooks) + GPU VAE decode; return (metrics, img_u8)."""
        import torch
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        from morphserve.kernels import decode_latent_to_u8_gpu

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

        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        t_prep0 = time.perf_counter()
        with torch.inference_mode():
            prep = self.pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True)
        torch.cuda.synchronize(self.device)
        dit_prep_ms = (time.perf_counter() - t_prep0) * 1000.0
        gp, img_shape = prep["gen_params"], prep["image_shape"]

        ev_ds = torch.cuda.Event(enable_timing=True)
        ev_de = torch.cuda.Event(enable_timing=True)
        with _cuda_module_timer(
            {"attn": self.attn_mods, "mlp_gen": self.mlp_gen_mods, "mlp_und": self.mlp_und_mods}
        ) as rec:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ev_ds.record()
                latents, *_ = self.bagel.generate_image(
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
                    scheduler=self.pipeline.scheduler,
                    scheduler_kwargs=self.pipeline.scheduler_kwargs,
                )
                ev_de.record()
        torch.cuda.synchronize(self.device)

        lat0 = latents[0]
        dit_denoise_ms = float(ev_ds.elapsed_time(ev_de))
        dit_attn_ms = _sum_cuda_events_ms(rec["attn"])
        dit_mlp_ms = _sum_cuda_events_ms(rec["mlp_gen"]) + _sum_cuda_events_ms(rec["mlp_und"])
        dit_other_ms = max(0.0, dit_denoise_ms - dit_attn_ms - dit_mlp_ms)

        # Free CFG branch temporary references before VAE decode spike (matches BagelCPTGAdapter)
        del prep, latents, sampling
        if height >= 1024:
            gc.collect()
            torch.cuda.empty_cache()

        ev_vs = torch.cuda.Event(enable_timing=True)
        ev_ve = torch.cuda.Event(enable_timing=True)
        with torch.inference_mode():
            ev_vs.record()
            img_u8 = decode_latent_to_u8_gpu(self.bagel, self.vae, lat0, img_shape)
            ev_ve.record()
        torch.cuda.synchronize(self.device)
        vae_decode_ms = float(ev_vs.elapsed_time(ev_ve))
        mem = _gpu_mem_snapshot(self.device)
        del lat0

        return {
            "height": int(height),
            "width": int(width),
            "steps": int(steps),
            "dit_prep_ms": round(dit_prep_ms, 3),
            "dit_denoise_ms": round(dit_denoise_ms, 3),
            "dit_attn_ms": round(dit_attn_ms, 3),
            "dit_mlp_ms": round(dit_mlp_ms, 3),
            "dit_other_ms": round(dit_other_ms, 3),
            "vae_decode_ms": round(vae_decode_ms, 3),
            "dit_plus_vae_ms": round(dit_prep_ms + dit_denoise_ms + vae_decode_ms, 3),
            "mem": mem,
        }, img_u8

    # ---------- Sweep 1: 4-Turn Chained Edit (512^2 & 1024^2) ----------

    def run_sweep1_chained_edit(self, *, steps: int = 20) -> dict[str, Any]:
        import torch
        from PIL import Image
        from morphserve.kernels import cow_fork_context, rebind_cow_prefix

        prompts = [
            "A serene wooden cabin beside an alpine lake at golden hour, realistic photography.",
            "Add warm glowing lights inside the cabin windows and a wooden rowboat at the dock.",
            "Change the season to crisp autumn with golden maple trees reflecting in the lake.",
            "Make it twilight with a starry night sky and soft mist rising over the water.",
        ]
        out: dict[str, Any] = {}
        for res in (512, 1024):
            key = f"{res}x{res}"
            turns_out: list[dict[str, Any]] = []
            cpu_pil_t1_ref: dict[str, Any] | None = None
            ctx = self.new_ctx()
            last_u8 = None
            try:
                for ti, p in enumerate(prompts):
                    lb_info: dict[str, Any] = {
                        "img_prep_ms": 0.0, "vae_encode_ms": 0.0, "vae_kv_prefill_ms": 0.0,
                        "vit_encode_ms": 0.0, "vit_kv_prefill_ms": 0.0, "total_inject_ms": 0.0,
                        "vae_tokens_added": 0, "vit_tokens_added": 0, "total_tokens_added": 0,
                    }
                    if ti > 0 and last_u8 is not None:
                        if ti == 1:
                            # Measure CPU PIL+PNG loopback on a throwaway copy for exact stock vs. GPU comparison
                            pil_t1 = Image.fromarray(last_u8.permute(1, 2, 0).contiguous().cpu().numpy())
                            tmp_ctx = self.new_ctx()
                            cpu_pil_t1_ref = self.profile_image_inject_pil(
                                tmp_ctx, [pil_t1], update_vae=True, update_vit=True, png_roundtrip=True
                            )
                            del tmp_ctx, pil_t1
                            gc.collect()
                            torch.cuda.empty_cache()
                        lb_info = self.profile_image_inject_gpu_u8(ctx, [last_u8], update_vae=True, update_vit=True)

                    # CFG fork (CoW)
                    torch.cuda.synchronize(self.device)
                    t_f0 = time.perf_counter()
                    cfg_text = cow_fork_context(ctx)
                    torch.cuda.synchronize(self.device)
                    cfg_fork_ms = (time.perf_counter() - t_f0) * 1000.0

                    txt_info = self.profile_text_prefill(ctx, p)
                    rebind_cow_prefix(ctx["past_key_values"], cfg_text["past_key_values"])

                    cfg_img = self.new_ctx()
                    cfg_img_txt = self.profile_text_prefill(cfg_img, p)

                    kv_cow_mib = _kv_unique_mib([ctx["past_key_values"], cfg_text["past_key_values"], cfg_img["past_key_values"]])
                    kv_main_mib = _kv_unique_mib([ctx["past_key_values"]])

                    dit_info, last_u8 = self.profile_dit_turn(
                        ctx, cfg_text, cfg_img, p, height=res, width=res, steps=steps, seed=52 + ti
                    )
                    del cfg_text, cfg_img
                    if res >= 1024:
                        gc.collect()
                        torch.cuda.empty_cache()

                    disjoint = {
                        "img_prep_ms": lb_info["img_prep_ms"],
                        "vae_encode_ms": lb_info["vae_encode_ms"],
                        "vae_kv_prefill_ms": lb_info["vae_kv_prefill_ms"],
                        "vit_encode_ms": lb_info["vit_encode_ms"],
                        "vit_kv_prefill_ms": lb_info["vit_kv_prefill_ms"],
                        "text_prefill_ms": txt_info["total_text_ms"] + cfg_img_txt["total_text_ms"],
                        "cfg_fork_ms": cfg_fork_ms,
                        "dit_prep_ms": dit_info["dit_prep_ms"],
                        "dit_attn_ms": dit_info["dit_attn_ms"],
                        "dit_mlp_ms": dit_info["dit_mlp_ms"],
                        "dit_other_ms": dit_info["dit_other_ms"],
                        "vae_decode_ms": dit_info["vae_decode_ms"],
                    }
                    turns_out.append({
                        "turn": ti,
                        "main_seq_len": int(ctx["past_key_values"].seq_lens),
                        "kv_main_mib": kv_main_mib,
                        "kv_cow_total_mib": kv_cow_mib,
                        "loopback_tokens_added": lb_info["total_tokens_added"],
                        "vae_tokens_added": lb_info["vae_tokens_added"],
                        "vit_tokens_added": lb_info["vit_tokens_added"],
                        "text_tokens_added": txt_info["tokens_added"],
                        "dit_denoise_ms": dit_info["dit_denoise_ms"],
                        "breakdown": compute_shares(disjoint),
                        "mem": dit_info["mem"],
                    })
                out[key] = {"status": "ok", "steps": steps, "turns": turns_out, "cpu_pil_png_t1_ref": cpu_pil_t1_ref}
            except Exception as exc:
                out[key] = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "turns": turns_out}
            finally:
                del ctx, last_u8
                gc.collect()
                torch.cuda.empty_cache()
        return out

    # ---------- Sweep 2: Q1 Interleaved Co-Creation (AR -> DiT -> AR -> DiT) ----------

    def run_sweep2_cocreation(self, *, steps: int = 20, ar_tokens: int = 96) -> dict[str, Any]:
        import torch
        from morphserve.kernels import cow_fork_context, rebind_cow_prefix

        out: dict[str, Any] = {}
        for res in (512, 1024):
            key = f"{res}x{res}"
            turns_out: list[dict[str, Any]] = []
            ctx = self.new_ctx()
            last_u8 = None
            try:
                # Turn 0: AR (pure text planning)
                t0_txt = self.profile_text_prefill(
                    ctx, "Plan the visual composition for a photorealistic glass greenhouse filled with orchids."
                )
                t0_ar = self.profile_ar_decode(ctx, max_tokens=ar_tokens, ignore_eos=True)
                t0_disjoint = {
                    "text_prefill_ms": t0_txt["total_text_ms"],
                    "ar_attn_ms": t0_ar["ar_attn_ms"],
                    "ar_mlp_ms": t0_ar["ar_mlp_ms"],
                    "ar_lm_head_ms": t0_ar["ar_lm_head_ms"],
                    "ar_other_ms": t0_ar["ar_other_ms"],
                }
                turns_out.append({
                    "turn": 0, "modality": "ar_only", "has_image": False,
                    "main_seq_len": int(ctx["past_key_values"].seq_lens),
                    "kv_main_mib": _kv_unique_mib([ctx["past_key_values"]]),
                    "ttft_ms": round(t0_txt["total_text_ms"] + t0_ar["first_token_step_ms"], 3),
                    "tpot_p50_ms": t0_ar["tpot_ms"]["p50"],
                    "tokens_generated": t0_ar["tokens_generated"],
                    "breakdown": compute_shares(t0_disjoint),
                })

                # Turn 1: DiT (T2I using Turn 0 context)
                p1 = "Generate the photorealistic glass greenhouse filled with orchids in morning sunlight."
                t_f0 = time.perf_counter()
                cfg_t1 = cow_fork_context(ctx)
                torch.cuda.synchronize(self.device)
                fork1_ms = (time.perf_counter() - t_f0) * 1000.0
                t1_txt = self.profile_text_prefill(ctx, p1)
                rebind_cow_prefix(ctx["past_key_values"], cfg_t1["past_key_values"])
                cfg_i1 = self.new_ctx()
                t1_ci = self.profile_text_prefill(cfg_i1, p1)
                t1_dit, last_u8 = self.profile_dit_turn(ctx, cfg_t1, cfg_i1, p1, height=res, width=res, steps=steps, seed=101)
                del cfg_t1, cfg_i1
                if res >= 1024:
                    gc.collect()
                    torch.cuda.empty_cache()
                t1_disjoint = {
                    "text_prefill_ms": t1_txt["total_text_ms"] + t1_ci["total_text_ms"],
                    "cfg_fork_ms": fork1_ms,
                    "dit_prep_ms": t1_dit["dit_prep_ms"],
                    "dit_attn_ms": t1_dit["dit_attn_ms"],
                    "dit_mlp_ms": t1_dit["dit_mlp_ms"],
                    "dit_other_ms": t1_dit["dit_other_ms"],
                    "vae_decode_ms": t1_dit["vae_decode_ms"],
                }
                turns_out.append({
                    "turn": 1, "modality": "dit_t2i", "has_image": False,
                    "main_seq_len": int(ctx["past_key_values"].seq_lens),
                    "kv_main_mib": _kv_unique_mib([ctx["past_key_values"]]),
                    "breakdown": compute_shares(t1_disjoint),
                })

                # Turn 2: AR critique on generated image (ViT-only loopback, no VAE encode needed for AR!)
                t2_lb = self.profile_image_inject_gpu_u8(ctx, [last_u8], update_vae=False, update_vit=True)
                t2_txt = self.profile_text_prefill(
                    ctx, "Critique the lighting and glass reflections in this generated greenhouse image and suggest edits."
                )
                t2_ar = self.profile_ar_decode(ctx, max_tokens=ar_tokens, ignore_eos=True)
                t2_disjoint = {
                    "img_prep_ms": t2_lb["img_prep_ms"],
                    "vit_encode_ms": t2_lb["vit_encode_ms"],
                    "vit_kv_prefill_ms": t2_lb["vit_kv_prefill_ms"],
                    "text_prefill_ms": t2_txt["total_text_ms"],
                    "ar_attn_ms": t2_ar["ar_attn_ms"],
                    "ar_mlp_ms": t2_ar["ar_mlp_ms"],
                    "ar_lm_head_ms": t2_ar["ar_lm_head_ms"],
                    "ar_other_ms": t2_ar["ar_other_ms"],
                }
                turns_out.append({
                    "turn": 2, "modality": "ar_vqa_on_prev_img", "has_image": True,
                    "main_seq_len": int(ctx["past_key_values"].seq_lens),
                    "kv_main_mib": _kv_unique_mib([ctx["past_key_values"]]),
                    "ttft_ms": round(t2_lb["total_inject_ms"] + t2_txt["total_text_ms"] + t2_ar["first_token_step_ms"], 3),
                    "tpot_p50_ms": t2_ar["tpot_ms"]["p50"],
                    "tokens_generated": t2_ar["tokens_generated"],
                    "breakdown": compute_shares(t2_disjoint),
                })

                # Turn 3: DiT edit (inject VAE latent for prev image since ViT was already injected in Turn 2)
                t3_lb = self.profile_image_inject_gpu_u8(ctx, [last_u8], update_vae=True, update_vit=False)
                p3 = "Apply the suggested edits: add warm sunset sunbeams and subtle mist inside the glass greenhouse."
                t_f3 = time.perf_counter()
                cfg_t3 = cow_fork_context(ctx)
                torch.cuda.synchronize(self.device)
                fork3_ms = (time.perf_counter() - t_f3) * 1000.0
                t3_txt = self.profile_text_prefill(ctx, p3)
                rebind_cow_prefix(ctx["past_key_values"], cfg_t3["past_key_values"])
                cfg_i3 = self.new_ctx()
                t3_ci = self.profile_text_prefill(cfg_i3, p3)
                t3_dit, _ = self.profile_dit_turn(ctx, cfg_t3, cfg_i3, p3, height=res, width=res, steps=steps, seed=103)
                del cfg_t3, cfg_i3
                t3_disjoint = {
                    "img_prep_ms": t3_lb["img_prep_ms"],
                    "vae_encode_ms": t3_lb["vae_encode_ms"],
                    "vae_kv_prefill_ms": t3_lb["vae_kv_prefill_ms"],
                    "text_prefill_ms": t3_txt["total_text_ms"] + t3_ci["total_text_ms"],
                    "cfg_fork_ms": fork3_ms,
                    "dit_prep_ms": t3_dit["dit_prep_ms"],
                    "dit_attn_ms": t3_dit["dit_attn_ms"],
                    "dit_mlp_ms": t3_dit["dit_mlp_ms"],
                    "dit_other_ms": t3_dit["dit_other_ms"],
                    "vae_decode_ms": t3_dit["vae_decode_ms"],
                }
                turns_out.append({
                    "turn": 3, "modality": "dit_edit", "has_image": True,
                    "main_seq_len": int(ctx["past_key_values"].seq_lens),
                    "kv_main_mib": _kv_unique_mib([ctx["past_key_values"]]),
                    "breakdown": compute_shares(t3_disjoint),
                })

                # Session-level aggregate across all 4 turns
                sess_agg: dict[str, float] = {}
                for row in turns_out:
                    for k, v in row["breakdown"]["ms"].items():
                        sess_agg[k] = sess_agg.get(k, 0.0) + v
                out[key] = {
                    "status": "ok",
                    "turns": turns_out,
                    "session_aggregate": compute_shares(sess_agg),
                }
            except Exception as exc:
                out[key] = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "turns": turns_out}
            finally:
                del ctx, last_u8
                gc.collect()
                torch.cuda.empty_cache()
        return out

    # ---------- Sweep 3: Q3 Multi-Image VQA Image Count & Input Resolution ----------

    def run_sweep3_vqa_image_count(self, *, ar_tokens: int = 64) -> list[dict[str, Any]]:
        import torch

        prompt, prompt_toks = _build_prompt_with_exact_tokens(self.pipeline.tokenizer, 32)
        cases = [
            ("0_img_text_only", 0, 0),
            ("1_img_512", 1, 512),
            ("1_img_1024", 1, 1024),
            ("2_img_512", 2, 512),
            ("3_img_512", 3, 512),
        ]
        rows: list[dict[str, Any]] = []
        for name, n_img, res in cases:
            ctx = self.new_ctx()
            try:
                img_info = {
                    "img_prep_ms": 0.0, "vit_encode_ms": 0.0, "vit_kv_prefill_ms": 0.0,
                    "total_inject_ms": 0.0, "vit_tokens_added": 0,
                }
                if n_img > 0:
                    imgs = [_make_synthetic_rgb_image(res, res, seed=200 + i) for i in range(n_img)]
                    img_info = self.profile_image_inject_pil(ctx, imgs, update_vae=False, update_vit=True, png_roundtrip=False)
                txt_info = self.profile_text_prefill(ctx, prompt)
                ar_info = self.profile_ar_decode(ctx, max_tokens=ar_tokens, ignore_eos=True)
                disjoint = {
                    "img_prep_ms": img_info["img_prep_ms"],
                    "vit_encode_ms": img_info["vit_encode_ms"],
                    "vit_kv_prefill_ms": img_info["vit_kv_prefill_ms"],
                    "text_prefill_ms": txt_info["total_text_ms"],
                    "ar_attn_ms": ar_info["ar_attn_ms"],
                    "ar_mlp_ms": ar_info["ar_mlp_ms"],
                    "ar_lm_head_ms": ar_info["ar_lm_head_ms"],
                    "ar_other_ms": ar_info["ar_other_ms"],
                }
                ttft_ms = img_info["total_inject_ms"] + txt_info["total_text_ms"] + ar_info["first_token_step_ms"]
                rows.append({
                    "case": name, "num_images": n_img, "image_res": res,
                    "text_prompt_tokens": prompt_toks,
                    "vit_tokens_added": img_info["vit_tokens_added"],
                    "seq_len_after": int(ctx["past_key_values"].seq_lens),
                    "kv_mib": _kv_unique_mib([ctx["past_key_values"]]),
                    "ttft_ms": round(ttft_ms, 3),
                    "tpot_p50_ms": ar_info["tpot_ms"]["p50"],
                    "tokens_generated": ar_info["tokens_generated"],
                    "breakdown": compute_shares(disjoint),
                })
            except Exception as exc:
                rows.append({"case": name, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                del ctx
                gc.collect()
                torch.cuda.empty_cache()
        return rows

    # ---------- Sweep 4: Text Input Length (AR 0-img, AR 1-img, DiT T2I) ----------

    def run_sweep4_text_length(self, *, ar_tokens: int = 64, dit_steps: int = 20) -> dict[str, Any]:
        import torch
        from morphserve.kernels import cow_fork_context, rebind_cow_prefix

        ar_lengths = (32, 128, 512, 1024, 2048)
        dit_lengths = (32, 256, 1024)
        img512 = _make_synthetic_rgb_image(512, 512, seed=401)

        out: dict[str, Any] = {"ar_0img": [], "ar_1img_512": [], "dit_t2i_512": []}

        for mode_key, use_img in (("ar_0img", False), ("ar_1img_512", True)):
            for tgt in ar_lengths:
                prompt, actual_toks = _build_prompt_with_exact_tokens(self.pipeline.tokenizer, tgt)
                ctx = self.new_ctx()
                try:
                    img_info = {
                        "img_prep_ms": 0.0, "vit_encode_ms": 0.0, "vit_kv_prefill_ms": 0.0,
                        "total_inject_ms": 0.0, "vit_tokens_added": 0,
                    }
                    if use_img:
                        img_info = self.profile_image_inject_pil(ctx, [img512], update_vae=False, update_vit=True, png_roundtrip=False)
                    txt_info = self.profile_text_prefill(ctx, prompt)
                    ar_info = self.profile_ar_decode(ctx, max_tokens=ar_tokens, ignore_eos=True)
                    disjoint = {
                        "img_prep_ms": img_info["img_prep_ms"],
                        "vit_encode_ms": img_info["vit_encode_ms"],
                        "vit_kv_prefill_ms": img_info["vit_kv_prefill_ms"],
                        "text_prep_ms": txt_info["text_prep_ms"],
                        "text_kv_prefill_ms": txt_info["text_kv_prefill_ms"],
                        "ar_attn_ms": ar_info["ar_attn_ms"],
                        "ar_mlp_ms": ar_info["ar_mlp_ms"],
                        "ar_other_ms": ar_info["ar_other_ms"],
                    }
                    ttft_ms = img_info["total_inject_ms"] + txt_info["total_text_ms"] + ar_info["first_token_step_ms"]
                    out[mode_key].append({
                        "target_text_tokens": tgt,
                        "actual_text_tokens": actual_toks,
                        "vit_tokens_added": img_info["vit_tokens_added"],
                        "seq_len_after": int(ctx["past_key_values"].seq_lens),
                        "kv_mib": _kv_unique_mib([ctx["past_key_values"]]),
                        "ttft_ms": round(ttft_ms, 3),
                        "tpot_p50_ms": ar_info["tpot_ms"]["p50"],
                        "breakdown": compute_shares(disjoint),
                    })
                except Exception as exc:
                    out[mode_key].append({"target_text_tokens": tgt, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    del ctx
                    gc.collect()
                    torch.cuda.empty_cache()

        for tgt in dit_lengths:
            prompt, actual_toks = _build_prompt_with_exact_tokens(self.pipeline.tokenizer, tgt)
            ctx = self.new_ctx()
            try:
                cfg_t = cow_fork_context(ctx)
                txt_info = self.profile_text_prefill(ctx, prompt)
                rebind_cow_prefix(ctx["past_key_values"], cfg_t["past_key_values"])
                cfg_i = cow_fork_context(ctx)
                dit_info, _ = self.profile_dit_turn(ctx, cfg_t, cfg_i, prompt, height=512, width=512, steps=dit_steps, seed=55)
                del cfg_t, cfg_i
                disjoint = {
                    "text_prep_ms": txt_info["text_prep_ms"],
                    "text_kv_prefill_ms": txt_info["text_kv_prefill_ms"],
                    "dit_prep_ms": dit_info["dit_prep_ms"],
                    "dit_attn_ms": dit_info["dit_attn_ms"],
                    "dit_mlp_ms": dit_info["dit_mlp_ms"],
                    "dit_other_ms": dit_info["dit_other_ms"],
                    "vae_decode_ms": dit_info["vae_decode_ms"],
                }
                out["dit_t2i_512"].append({
                    "target_text_tokens": tgt,
                    "actual_text_tokens": actual_toks,
                    "seq_len_after": int(ctx["past_key_values"].seq_lens),
                    "dit_denoise_ms": dit_info["dit_denoise_ms"],
                    "breakdown": compute_shares(disjoint),
                })
            except Exception as exc:
                out["dit_t2i_512"].append({"target_text_tokens": tgt, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                del ctx
                gc.collect()
                torch.cuda.empty_cache()

        return out

    # ---------- Sweep 5: AR Output Length & DiT Step Count ----------

    def run_sweep5_output_and_steps(self) -> dict[str, Any]:
        import torch
        from morphserve.kernels import cow_fork_context, rebind_cow_prefix

        img512 = _make_synthetic_rgb_image(512, 512, seed=501)
        prompt, _ = _build_prompt_with_exact_tokens(self.pipeline.tokenizer, 32)
        out: dict[str, Any] = {"ar_output_tokens_1img_512": [], "dit_steps_512": []}

        for n_out in (16, 64, 128, 192):
            ctx = self.new_ctx()
            try:
                img_info = self.profile_image_inject_pil(ctx, [img512], update_vae=False, update_vit=True, png_roundtrip=False)
                txt_info = self.profile_text_prefill(ctx, prompt)
                ar_info = self.profile_ar_decode(ctx, max_tokens=n_out, ignore_eos=True)
                disjoint = {
                    "img_prep_ms": img_info["img_prep_ms"],
                    "vit_encode_ms": img_info["vit_encode_ms"],
                    "vit_kv_prefill_ms": img_info["vit_kv_prefill_ms"],
                    "text_prefill_ms": txt_info["total_text_ms"],
                    "ar_decode_ms": ar_info["total_decode_cuda_ms"],
                }
                out["ar_output_tokens_1img_512"].append({
                    "output_tokens": ar_info["tokens_generated"],
                    "ttft_ms": round(img_info["total_inject_ms"] + txt_info["total_text_ms"] + ar_info["first_token_step_ms"], 3),
                    "tpot_p50_ms": ar_info["tpot_ms"]["p50"],
                    "breakdown": compute_shares(disjoint),
                })
            except Exception as exc:
                out["ar_output_tokens_1img_512"].append({"output_tokens": n_out, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                del ctx
                gc.collect()
                torch.cuda.empty_cache()

        dit_prompt = "A detailed botanical illustration of an alpine pine forest beside a mountain river."
        for st_n in (10, 20, 30):
            ctx = self.new_ctx()
            try:
                cfg_t = cow_fork_context(ctx)
                txt_info = self.profile_text_prefill(ctx, dit_prompt)
                rebind_cow_prefix(ctx["past_key_values"], cfg_t["past_key_values"])
                cfg_i = cow_fork_context(ctx)
                dit_info, _ = self.profile_dit_turn(ctx, cfg_t, cfg_i, dit_prompt, height=512, width=512, steps=st_n, seed=61)
                del cfg_t, cfg_i
                disjoint = {
                    "text_prefill_ms": txt_info["total_text_ms"],
                    "dit_prep_ms": dit_info["dit_prep_ms"],
                    "dit_attn_ms": dit_info["dit_attn_ms"],
                    "dit_mlp_ms": dit_info["dit_mlp_ms"],
                    "dit_other_ms": dit_info["dit_other_ms"],
                    "vae_decode_ms": dit_info["vae_decode_ms"],
                }
                out["dit_steps_512"].append({
                    "steps": st_n,
                    "dit_denoise_ms": dit_info["dit_denoise_ms"],
                    "ms_per_step": round(dit_info["dit_denoise_ms"] / float(st_n), 3),
                    "breakdown": compute_shares(disjoint),
                })
            except Exception as exc:
                out["dit_steps_512"].append({"steps": st_n, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                del ctx
                gc.collect()
                torch.cuda.empty_cache()

        return out


# ==============================================================================
# InternVL-U (Bridge MLLM+DiT) Fine-Grained Multi-Turn Comparison
# ==============================================================================


def run_internvl_u_comparison(
    *, ivlu_dir: Path, vendor_dir: Path, bench_root: Path, steps: int = 16
) -> dict[str, Any]:
    import torch
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.models.internvl_u_adapter import InternVLUCPTGAdapter

    t_load0 = time.perf_counter()
    pol = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=1, model_family="internvl_u", vendor_dir=str(vendor_dir)
    )
    adapter = InternVLUCPTGAdapter(rank=0, policy=pol, model_dir=ivlu_dir, bench_root=bench_root, device_index=0)
    load_s = round(time.perf_counter() - t_load0, 2)
    try:
        adapter.attach_expert_mirror(None, populate=True)
        adapter.bind_runtime_resources()
        if adapter.pager is not None:
            adapter.pager.set_residency_alpha(1.0)

        pipe = adapter.pipe
        device = adapter.device
        stride = pipe.processor.image_gen_processor.merge_size * pipe.processor.image_gen_processor.patch_size

        def _time_dit_turn(prompt: str, pil_img: Any | None, height: int, width: int, n_steps: int, seed: int) -> tuple[dict[str, Any], Any]:
            gh = (int(height) // stride) * stride
            gw = (int(width) // stride) * stride
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                inp = pipe.processor(
                    prompt=prompt, image=pil_img, generation_mode="image",
                    padding=True, return_tensors="pt", height=gh, width=gw,
                )
                inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
                torch.cuda.synchronize(device)
                proc_ms = (time.perf_counter() - t0) * 1000.0

                ev_bs = torch.cuda.Event(enable_timing=True)
                ev_be = torch.cuda.Event(enable_timing=True)
                ev_bs.record()
                v_out = pipe.vlm.generate_hidden_states(
                    input_ids=inp["input_ids"], attention_mask=inp["attention_mask"], pixel_values=inp.get("pixel_values")
                )
                ev_be.record()

                ev_ps = torch.cuda.Event(enable_timing=True)
                ev_pe = torch.cuda.Event(enable_timing=True)
                ev_ps.record()
                diff_inp = pipe._prepare_diffusion_inputs(
                    input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                    pixel_values=inp.get("pixel_values"), pixel_values_gen=inp.get("pixel_values_gen"),
                    image_grid_thw_gen=inp.get("image_grid_thw_gen"), generation_flags=inp["generation_flags"],
                    vlm_hidden_states=v_out.hidden_states,
                )
                ev_pe.record()
                torch.cuda.synchronize(device)
                vlm_bridge_ms = float(ev_bs.elapsed_time(ev_be))
                bridge_prep_ms = float(ev_ps.elapsed_time(ev_pe))
                bridge_mib = round(_tensor_tree_bytes(diff_inp) / MIB, 3)
                del inp, v_out

                gen = torch.Generator(device=device).manual_seed(seed)
                base_kw = {
                    **diff_inp, "all_cfg_scale": 4.5, "part_cfg_scale": 2.0, "num_inference_steps": n_steps,
                    "num_images_per_prompt": 1, "use_resolution_binning": False, "height": gh, "width": gw, "generator": gen,
                }
                ev_ds = torch.cuda.Event(enable_timing=True)
                ev_de = torch.cuda.Event(enable_timing=True)
                ev_ds.record()
                latents_out = pipe.image_pipeline(**base_kw, output_type="latent").images
                ev_de.record()

                lat_bf16 = latents_out.to(torch.bfloat16)
                ev_vs = torch.cuda.Event(enable_timing=True)
                ev_ve = torch.cuda.Event(enable_timing=True)
                ev_vs.record()
                imgs_t = pipe.image_pipeline.latents_to_pixels(lat_bf16)
                ev_ve.record()
                torch.cuda.synchronize(device)
                dit_denoise_ms = float(ev_ds.elapsed_time(ev_de))
                vae_decode_ms = float(ev_vs.elapsed_time(ev_ve))
                from PIL import Image
                import numpy as np

                img0 = imgs_t[0]
                out_pil = (
                    img0.convert("RGB")
                    if isinstance(img0, Image.Image)
                    else Image.fromarray(
                        (((127.5 * img0 + 128.0) / 255.0).clamp(0, 1).cpu().float().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    )
                )
                del diff_inp, latents_out, lat_bf16, imgs_t

            disjoint = {
                "processor_ms": proc_ms,
                "vlm_bridge_ms": vlm_bridge_ms,
                "bridge_prep_ms": bridge_prep_ms,
                "dit_denoise_ms": dit_denoise_ms,
                "vae_decode_ms": vae_decode_ms,
            }
            return {"bridge_mib": bridge_mib, "breakdown": compute_shares(disjoint)}, out_pil

        # Warmup
        _ = _time_dit_turn("Warmup alpine lake.", None, 512, 512, 2, 1)
        adapter.prepare_turn("ivlu_w_ar", {"prompt": "Warmup question.", "prepare_for_dit": False})
        _ = adapter.decode_ar("ivlu_w_ar", max_tokens=8)
        adapter.release_context("ivlu_w_ar")

        # 1. 4-turn Chained Edit (512^2 & 1024^2)
        edit_prompts = [
            "A serene wooden cabin beside an alpine lake at golden hour.",
            "Add warm glowing lights inside the cabin windows.",
            "Change the season to crisp autumn with golden maple trees.",
            "Make it twilight with a starry night sky and soft mist.",
        ]
        chained_edit: dict[str, Any] = {}
        for res in (512, 1024):
            rows = []
            prev_pil = None
            for ti, p in enumerate(edit_prompts):
                rec, prev_pil = _time_dit_turn(p, prev_pil, res, res, steps, 42 + ti)
                rows.append({"turn": ti, "has_prev_img": ti > 0, **rec})
            chained_edit[f"{res}x{res}"] = {"steps": steps, "turns": rows}

        # 2. AR input sensitivity (0 vs 1 image; text lengths 32, 512, 2048)
        ar_sensitivity: list[dict[str, Any]] = []
        img512 = _make_synthetic_rgb_image(512, 512, seed=701)
        for label, use_img, tgt_toks in (
            ("0img_32tok", False, 32),
            ("0img_512tok", False, 512),
            ("0img_2048tok", False, 2048),
            ("1img512_32tok", True, 32),
            ("1img512_512tok", True, 512),
        ):
            p_txt, act_toks = _build_prompt_with_exact_tokens(pipe.tokenizer, tgt_toks)
            cid = f"ivlu_sens_{label}"
            if use_img:
                adapter._ctx_store[cid] = {
                    "prompt": p_txt, "pil_img": img512, "images": [img512], "history": [], "bridge_bytes": 0
                }
            else:
                adapter.prepare_turn(cid, {"prompt": p_txt, "prepare_for_dit": False})
            res_ar = adapter.decode_ar(cid, max_tokens=64)
            adapter.release_context(cid)
            ttft = float(res_ar.get("ttft_ms", 0.0))
            tpots = [float(x) for x in res_ar.get("tpots_ms", [])]
            dec_rest = sum(tpots)
            ar_sensitivity.append({
                "case": label,
                "has_image": use_img,
                "target_text_tokens": tgt_toks,
                "actual_text_tokens": act_toks,
                "tokens_generated": int(res_ar.get("tokens", 0)),
                "ttft_ms": round(ttft, 2),
                "tpot_p50_ms": _stats(tpots)["p50"],
                "breakdown": compute_shares({"ttft_prefill_plus_first_ms": ttft, "ar_decode_rest_ms": dec_rest}),
            })

        return {
            "status": "ok",
            "model": "InternVL-U",
            "load_seconds": load_s,
            "chained_edit": chained_edit,
            "ar_sensitivity": ar_sensitivity,
        }
    finally:
        adapter.close()
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==============================================================================
# Dry-Run Synthetic Verification (Zero GPU / Zero Torch)
# ==============================================================================


def run_dry_run() -> dict[str, Any]:
    """Verify report schema and breakdown math offline without GPU or torch."""
    s1 = {
        "512x512": {
            "status": "ok",
            "steps": 20,
            "turns": [
                {"turn": 0, "main_seq_len": 18, "breakdown": compute_shares({"text_prefill_ms": 65.0, "dit_attn_ms": 1400.0, "dit_mlp_ms": 3100.0, "dit_other_ms": 350.0, "vae_decode_ms": 52.0})},
                {"turn": 3, "main_seq_len": 17857, "breakdown": compute_shares({"img_prep_ms": 2.6, "vae_encode_ms": 27.0, "vae_kv_prefill_ms": 130.0, "vit_encode_ms": 120.0, "vit_kv_prefill_ms": 610.0, "text_prefill_ms": 65.0, "dit_attn_ms": 2950.0, "dit_mlp_ms": 3100.0, "dit_other_ms": 480.0, "vae_decode_ms": 52.0})},
            ],
        }
    }
    return {
        "schema": "morphserve.motivation.multiturn_breakdown.v1",
        "status": "ok",
        "dry_run": True,
        "bagel": {"sweep1_chained_edit_turns_x_res": s1},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fine-grained multi-turn profiling & input-sensitivity breakdown")
    ap.add_argument("--dry-run", action="store_true", help="Offline torch-free schema sanity check")
    ap.add_argument("--bagel-dir", type=Path, default=None, help="Path to BAGEL-7B-MoT model directory")
    ap.add_argument("--ivlu-dir", type=Path, default=None, help="Optional path to InternVL-U model directory")
    ap.add_argument("--vendor-dir", type=Path, default=None, help="Optional InternVL-U vendor dir")
    ap.add_argument("--bench-root", type=Path, default=Path("."), help="Optional benchmark root")
    ap.add_argument("--dit-steps", type=int, default=20, help="BAGEL DiT steps (default: 20)")
    ap.add_argument("--ivlu-steps", type=int, default=16, help="InternVL-U DiT steps (default: 16)")
    ap.add_argument("--output-json", type=Path, required=True, help="Output JSON report path")
    args = ap.parse_args(argv)

    if args.dry_run:
        rep = run_dry_run()
        _write_json(args.output_json, rep)
        print(f"[dry-run] ok -> {args.output_json}")
        return 0

    if args.bagel_dir is None:
        raise SystemExit("error: --bagel-dir is required unless --dry-run is set")

    import faulthandler
    import os
    import torch
    from morphserve.models.bagel_loader import load_bagel_pipeline

    faulthandler.enable()
    faulthandler.dump_traceback_later(60, repeat=True)

    t_all0 = time.perf_counter()
    torch.cuda.set_device(0)
    dev_name = torch.cuda.get_device_name(0)

    print(
        f"== Loading BAGEL-7B-MoT from {args.bagel_dir} on {dev_name} "
        f"(RANK={os.environ.get('RANK')}, WORLD_SIZE={os.environ.get('WORLD_SIZE')}, "
        f"MASTER_ADDR={os.environ.get('MASTER_ADDR')}, HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}) ...",
        flush=True,
    )
    t_ld0 = time.perf_counter()
    pipeline = load_bagel_pipeline(args.bagel_dir, device_index=0)
    faulthandler.cancel_dump_traceback_later()
    bagel_load_s = round(time.perf_counter() - t_ld0, 2)
    print(f"== Loaded BAGEL in {bagel_load_s}s; warming up ...", flush=True)

    profiler = BagelFineProfiler(pipeline)
    profiler.warmup()

    bagel_out: dict[str, Any] = {"model": "BAGEL-7B-MoT", "load_seconds": bagel_load_s}

    print("== [Sweep 1] Chained Edit (T0..T3 x 512^2 & 1024^2) ...", flush=True)
    bagel_out["sweep1_chained_edit_turns_x_res"] = profiler.run_sweep1_chained_edit(steps=args.dit_steps)

    print("== [Sweep 2] Q1 Interleaved Co-Creation (AR->DiT->AR->DiT, 512^2 & 1024^2) ...", flush=True)
    bagel_out["sweep2_cocreation_interleaved"] = profiler.run_sweep2_cocreation(steps=args.dit_steps, ar_tokens=96)

    print("== [Sweep 3] Q3 Multi-Image VQA (0, 1x512, 1x1024, 2x512, 3x512 images) ...", flush=True)
    bagel_out["sweep3_vqa_image_count"] = profiler.run_sweep3_vqa_image_count(ar_tokens=64)

    print("== [Sweep 4] Text Input Length (32..2048 tok: 0-img AR, 1-img AR, DiT T2I) ...", flush=True)
    bagel_out["sweep4_text_input_length"] = profiler.run_sweep4_text_length(ar_tokens=64, dit_steps=args.dit_steps)

    print("== [Sweep 5] AR Output Length (16..192 tok) & DiT Steps (10..30) ...", flush=True)
    bagel_out["sweep5_output_length_and_steps"] = profiler.run_sweep5_output_and_steps()

    report: dict[str, Any] = {
        "schema": "morphserve.motivation.multiturn_breakdown.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_name": dev_name,
        "bagel": bagel_out,
        "status": "ok",
    }
    # Write BAGEL results immediately so they are durable even if InternVL-U fails
    _write_json(args.output_json, report)

    # Free BAGEL completely before optional InternVL-U comparison
    del profiler, pipeline
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    if args.ivlu_dir is not None and args.ivlu_dir.exists():
        print(f"== [Sweep 6] Running InternVL-U comparison from {args.ivlu_dir} ...", flush=True)
        try:
            report["internvl_u"] = run_internvl_u_comparison(
                ivlu_dir=args.ivlu_dir,
                vendor_dir=args.vendor_dir or (args.ivlu_dir.parent.parent / "vendor/internvlu_pkg"),
                bench_root=args.bench_root,
                steps=args.ivlu_steps,
            )
        except Exception as exc:
            report["internvl_u"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    report["elapsed_seconds"] = round(time.perf_counter() - t_all0, 2)
    _write_json(args.output_json, report)
    print(f"== Completed fine-grained multi-turn profiling in {report['elapsed_seconds']}s -> {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
