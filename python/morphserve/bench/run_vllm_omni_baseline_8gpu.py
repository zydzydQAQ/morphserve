"""Vanilla upstream vLLM-Omni 8-GPU end-to-end comparison driver for Interleaved-Bench v2.

Runs N independent data-parallel stock `vllm_omni` BAGEL workers with ZERO MorphServe runtime
hooks (no TriPool-VMM, no LayerExpertPager, no VmmNaiveCache, no shared-prefix CFG/CoW, no
BagelExecutionInterceptor, no Layer-Chunk preemption, and no CPTG dual-path routing), while
applying the exact symmetric upstream `vllm-omni 0.30.0` ViT `nhwpqc` patchify & `post_layernorm`
correctness fix so visual inputs match `ema.safetensors` identically across all systems.

Every completed/failed/OOM session outcome is aggregated through the exact same C++17
`MorphControlEngine` SLO & steady-state goodput aggregator used by `MorphServeClusterEngine`,
guaranteeing apples-to-apples comparison on identical Interleaved-Bench v2 time-windowed traces.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import threading
import time
import traceback
from typing import Any

from morphserve._core import control_rpc, get_core_lib
from morphserve.bench.harness import (
    effective_steady_window_s,
    resolve_sources_dir,
)
from morphserve.bench.interleaved_bench import (
    InterleavedSession,
    WorkloadSuite,
    load_burstgpt_interarrivals,
    load_gentd26_interarrivals,
)
from morphserve.engine import EnginePolicyConfig, SessionOutcome
from morphserve.engine.workload import build_time_window_suite

MIB = 1024**2

DEFAULT_ARRIVAL_DURATION_S = 240.0
DEFAULT_WARMUP_S = 60.0
DEFAULT_STEADY_S = 150.0
DEFAULT_COOLDOWN_S = 30.0
DEFAULT_MIN_SESSIONS = 40
DEFAULT_THINK_RANGE_S = (2.0, 25.0)
DEFAULT_THINK_DIST = "lognormal"
DEFAULT_THINK_MEDIAN_S = 6.0
DEFAULT_THINK_SIGMA = 0.75


def _is_oom_exc(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return True
    low = str(exc).lower()
    return (
        "out of memory" in low
        or "cudaerrormemoryallocation" in low
        or "cublas_status_alloc_failed" in low
        or ("torch_call_dispatcher" in low and "aten::new_empty" in low)
    )


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    xs = sorted(float(x) for x in vals)
    if len(xs) == 1:
        return xs[0]
    pos = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(len(xs) - 1, lo + 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _rescale_suite_for_qps(suite: WorkloadSuite, target_qps: float) -> WorkloadSuite:
    """Proportionally rescale arrival offsets to `target_qps` for synthetic suites without trace CSVs."""
    cloned = deepcopy(suite)
    if target_qps <= 0.0:
        return cloned
    base = float(cloned.base_qps) if float(cloned.base_qps) > 0.0 else 0.6
    scale = base / float(target_qps)
    for sess in cloned.sessions:
        sess.arrival_offset_s = round(float(sess.arrival_offset_s) * scale, 6)
    cloned.base_qps = float(target_qps)
    cloned.warmup_s = round(float(cloned.warmup_s) * scale, 4)
    cloned.steady_s = round(float(cloned.steady_s) * scale, 4)
    cloned.cooldown_s = round(float(cloned.cooldown_s) * scale, 4)
    cloned.arrival_duration_s = round(float(cloned.arrival_duration_s) * scale, 4)
    return cloned


def _probe_image_max_edge(
    rel_path: str,
    bench_root: Path,
    cache: dict[str, int],
    fallback: int = 512,
) -> int:
    """Inspect actual image max dimension (matching `MorphServeClusterEngine._probe_image_max_edge`)."""
    if rel_path in cache:
        return cache[rel_path]
    p = bench_root / rel_path if not os.path.isabs(rel_path) else Path(rel_path)
    res = int(fallback)
    try:
        from PIL import Image

        with Image.open(p) as im:
            w, h = im.size
            res = max(int(w), int(h), 1)
    except Exception:
        res = int(fallback)
    cache[rel_path] = res
    return res


def _snapshot_kv_ctx(ctx: dict[str, Any]) -> tuple[list[int], list[int], dict[int, int]]:
    """Snapshot `NaiveCache` sequence lengths (supporting both dict-backed and list-backed caches)."""
    pkv = ctx.get("past_key_values")
    kc = getattr(pkv, "key_cache", None) if pkv is not None else None
    layer_lens: dict[int, int] = {}
    if isinstance(kc, dict):
        for li, t in kc.items():
            layer_lens[int(li)] = int(t.shape[0]) if (t is not None and hasattr(t, "shape")) else 0
    elif isinstance(kc, list):
        for li, t in enumerate(kc):
            layer_lens[li] = int(t.shape[0]) if (t is not None and hasattr(t, "shape")) else 0
    return list(ctx.get("kv_lens") or []), list(ctx.get("ropes") or []), layer_lens


def _restore_kv_ctx_snapshot(ctx: dict[str, Any], snap: tuple[list[int], list[int], dict[int, int]]) -> None:
    """Zero-allocation rollback of `NaiveCache` (dict or list) after an in-worker OOM before retry."""
    kv_lens_s, ropes_s, layer_lens = snap
    ctx["kv_lens"] = list(kv_lens_s)
    ctx["ropes"] = list(ropes_s)
    pkv = ctx.get("past_key_values")
    if pkv is None:
        return
    kc = getattr(pkv, "key_cache", None)
    vc = getattr(pkv, "value_cache", None)
    if isinstance(kc, dict) and isinstance(vc, dict):
        for li in list(kc.keys()):
            prev_len = int(layer_lens.get(int(li), 0))
            kt = kc.get(li)
            if kt is not None and hasattr(kt, "shape") and int(kt.shape[0]) > prev_len:
                kc[li] = kt[:prev_len] if prev_len > 0 else None
        for li in list(vc.keys()):
            prev_len = int(layer_lens.get(int(li), 0))
            vt = vc.get(li)
            if vt is not None and hasattr(vt, "shape") and int(vt.shape[0]) > prev_len:
                vc[li] = vt[:prev_len] if prev_len > 0 else None
    elif isinstance(kc, list) and isinstance(vc, list):
        for li in range(len(kc)):
            prev_len = int(layer_lens.get(li, 0))
            kt = kc[li]
            if kt is not None and hasattr(kt, "shape") and int(kt.shape[0]) > prev_len:
                kc[li] = kt[:prev_len] if prev_len > 0 else None
        for li in range(len(vc)):
            prev_len = int(layer_lens.get(li, 0))
            vt = vc[li]
            if vt is not None and hasattr(vt, "shape") and int(vt.shape[0]) > prev_len:
                vc[li] = vt[:prev_len] if prev_len > 0 else None


def _build_aligned_suite(
    raw_suite: WorkloadSuite,
    *,
    bench_root: Path,
    offered_qps: float,
    arrival_duration_s: float = DEFAULT_ARRIVAL_DURATION_S,
    warmup_s: float = DEFAULT_WARMUP_S,
    steady_s: float = DEFAULT_STEADY_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    min_sessions: int = DEFAULT_MIN_SESSIONS,
    min_steady_sessions: int = 0,
) -> WorkloadSuite:
    """Build the exact same time-windowed Interleaved-Bench v2 suite as `run_phase2_bagel_main`."""
    try:
        src_dir = resolve_sources_dir(bench_root)
        burst_csv = src_dir / "burstgpt_1_sample.csv"
        gentd_csv = src_dir / "gentd26_lora_request_trace.csv"
        if burst_csv.is_file() and gentd_csv.is_file():
            burst_deltas = load_burstgpt_interarrivals(burst_csv)
            gentd_deltas = load_gentd26_interarrivals(gentd_csv)
            return build_time_window_suite(
                raw_suite,
                float(offered_qps),
                burst_deltas,
                gentd_deltas,
                arrival_duration_s=float(arrival_duration_s),
                min_sessions=int(min_sessions),
                min_steady_sessions=int(min_steady_sessions),
                warmup_s=float(warmup_s),
                steady_s=float(steady_s),
                cooldown_s=float(cooldown_s),
            )
    except Exception:
        pass
    return _rescale_suite_for_qps(raw_suite, offered_qps)


def _sample_think_s(
    session_id: str,
    turn_idx: int,
    lo: float,
    hi: float,
    dist: str = DEFAULT_THINK_DIST,
    median_s: float = DEFAULT_THINK_MEDIAN_S,
    sigma: float = DEFAULT_THINK_SIGMA,
) -> float:
    """Deterministic think-time sampler matching `MorphControlEngine::deterministic_think_dist_s` bit-for-bit."""
    if hi <= lo:
        return max(0.0, float(lo))
    try:
        return float(
            control_rpc(
                "ctrl.deterministic_think_dist_s",
                {
                    "session_id": str(session_id),
                    "turn_idx": int(turn_idx),
                    "lo_s": float(lo),
                    "hi_s": float(hi),
                    "dist": str(dist),
                    "median_s": float(median_s),
                    "sigma": float(sigma),
                },
            )["think_s"]
        )
    except Exception:
        eff_lo = max(0.0, float(lo))
        eff_hi = max(eff_lo, float(hi))
        key = f"{session_id}:{int(turn_idx)}"
        if dist == "constant":
            return max(eff_lo, min(eff_hi, max(0.0, float(median_s))))
        if dist == "uniform":
            h = int.from_bytes(hashlib.md5(key.encode("utf-8")).digest()[:4], "little")
            return eff_lo + (float(h % 10000) / 10000.0) * (eff_hi - eff_lo)
        h1 = int.from_bytes(hashlib.md5(f"{key}:a".encode("utf-8")).digest()[:4], "little")
        h2 = int.from_bytes(hashlib.md5(f"{key}:b".encode("utf-8")).digest()[:4], "little")
        u1 = max(1e-6, min(1.0 - 1e-6, float(h1) / 4294967296.0))
        u2 = max(1e-6, min(1.0 - 1e-6, float(h2) / 4294967296.0))
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        val = max(1e-6, float(median_s)) * math.exp(max(0.0, float(sigma)) * z)
        return max(eff_lo, min(eff_hi, val))


def _apply_symmetric_vllm_omni_vit_fix(pipeline: Any) -> None:
    """Apply the exact symmetric upstream `vllm-omni 0.30.0` BagelPipeline ViT bugfixes (zero MorphServe hooks):
    1. `bagel_transformer.patchify`: official `nhwpqc` layout matching `ema.safetensors` patch_embedding weights.
    2. `SiglipNaViTWrapper.forward`: apply `vision_model.post_layernorm` after encoder hidden states.
    """
    import torch

    try:
        import vllm_omni.diffusion.models.bagel.bagel_transformer as bt
    except ImportError:
        bt = None

    if bt is not None and not getattr(bt, "_morphserve_patchify_pqc_patched", False):
        def _bagel_patchify_pqc(imgs: Any, p: int) -> Any:
            is_batch = imgs.ndim == 4
            if not is_batch:
                imgs = imgs.unsqueeze(0)
            x = imgs.reshape(imgs.shape[0], 3, imgs.shape[2] // p, p, imgs.shape[3] // p, p)
            x = torch.einsum("nchpwq->nhwpqc", x)
            x = x.reshape(imgs.shape[0], -1, 3 * p * p)
            return x if is_batch else x.squeeze(0)

        bt.patchify = _bagel_patchify_pqc
        bt._morphserve_patchify_pqc_patched = True

    bagel = getattr(pipeline, "bagel", None)
    vit_model = getattr(bagel, "vit_model", None) if bagel is not None else None
    vision_model = getattr(vit_model, "vision_model", None) if vit_model is not None else None
    post_ln = getattr(vision_model, "post_layernorm", None) if vision_model is not None else None
    if vit_model is not None and post_ln is not None and not getattr(vit_model, "_morphserve_post_ln_patched", False):
        orig_fwd = vit_model.forward

        def _patched_vit_forward(*args: Any, **kwargs: Any) -> Any:
            out = orig_fwd(*args, **kwargs)
            return post_ln(out)

        vit_model.forward = _patched_vit_forward
        vit_model._morphserve_post_ln_patched = True


def _stock_vllm_omni_worker_main(
    rank: int,
    model_dir_str: str,
    bench_root_str: str,
    backend: str,
    cmd_q: Any,
    ack_q: Any,
) -> None:
    """Isolated per-GPU stock `vllm_omni` BagelPipeline worker process (zero MorphServe hooks)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    try:
        import numpy as np
        from PIL import Image
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.config.load import LoadConfig
        from vllm_omni.diffusion.data import OmniDiffusionConfig
        from vllm_omni.diffusion.distributed.parallel_state import (
            init_distributed_environment,
            initialize_model_parallel,
        )
        from vllm_omni.diffusion.forward_context import set_forward_context
        from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
        from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache
        from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        from vllm_omni.platforms import current_omni_platform
    except Exception as exc:
        ack_q.put({"op": "READY", "rank": rank, "status": "error", "error": f"import_failed: {exc}"})
        return

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    current_omni_platform.set_device(device)
    bench_root = Path(bench_root_str)
    model_dir = Path(model_dir_str)
    # Always use stock `vllm_omni` DiffusersPipelineLoader + BagelPipeline + NaiveCache so TTFT/TPOT are
    # measured at exact token granularity (never fabricated via `wall_ms / word_count`).
    resolved_backend = "vllm_omni_pipeline"

    pipeline: Any = None
    try:
        od_cfg = OmniDiffusionConfig(
            model=str(model_dir),
            model_class_name="BagelPipeline",
            dtype=torch.bfloat16,
            num_gpus=1,
            distributed_executor_backend="uni",
            trust_remote_code=True,
            enforce_eager=True,
        )
        vllm_cfg = create_diffusion_vllm_config(device, od_cfg)
        current_omni_platform.init_diffusion_worker_vllm_config(vllm_cfg)
        loader = DiffusersPipelineLoader(LoadConfig(), od_cfg)
        with (
            set_forward_context(vllm_config=vllm_cfg, omni_diffusion_config=od_cfg),
            set_current_vllm_config(vllm_cfg),
        ):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file:///tmp/vllm-omni-stock-r{rank}-{os.getpid()}-{time.time_ns()}",
                local_rank=0,
            )
            current_omni_platform.set_device(device)
            pc = od_cfg.parallel_config
            initialize_model_parallel(
                data_parallel_size=pc.data_parallel_size,
                cfg_parallel_size=pc.cfg_parallel_size,
                sequence_parallel_size=pc.sequence_parallel_size,
                ulysses_degree=pc.ulysses_degree,
                ring_degree=pc.ring_degree,
                allgather_degree=pc.allgather_degree,
                tensor_parallel_size=pc.tensor_parallel_size,
                pipeline_parallel_size=pc.pipeline_parallel_size,
                fully_shard_degree=pc.hsdp_shard_size if pc.use_hsdp else 1,
                enable_expert_parallel=pc.enable_expert_parallel,
                use_hsdp=pc.use_hsdp,
            )
            pipeline = loader.load_model(load_device="cuda:0")
        _apply_symmetric_vllm_omni_vit_fix(pipeline)
        pipeline.eval()
        pipeline.device = device
    except Exception as exc:
        ack_q.put(
            {
                "op": "READY",
                "rank": rank,
                "status": "error",
                "error": f"init_failed: {exc}\n{traceback.format_exc()[-600:]}",
            }
        )
        return

    num_layers = int(pipeline.bagel.config.llm_config.num_hidden_layers)
    # Stock per-session KV caches held in GPU HBM with standard PyTorch allocator (no VMM swap/CoW).
    sessions_kv: dict[str, dict[str, Any]] = {}
    last_pil_by_sid: dict[str, Any] = {}
    peak_reserved_mib = 0.0

    def _update_peak() -> float:
        nonlocal peak_reserved_mib
        cur = float(torch.cuda.max_memory_reserved(device)) / float(MIB)
        peak_reserved_mib = max(peak_reserved_mib, cur)
        return peak_reserved_mib

    def _new_ctx() -> dict[str, Any]:
        return {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}

    def _load_pil(rel_path: str) -> Any:
        p = bench_root / rel_path if not os.path.isabs(rel_path) else Path(rel_path)
        with Image.open(p) as raw:
            im = raw.convert("RGB")
            im.load()
        return im

    def _update_text(ctx: dict[str, Any], prompt: str) -> None:
        inp, nl, nr = pipeline.bagel.prepare_prompts(
            curr_kvlens=ctx["kv_lens"],
            curr_rope=ctx["ropes"],
            prompts=[prompt],
            tokenizer=pipeline.tokenizer,
            new_token_ids=pipeline.new_token_ids,
        )
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ctx["past_key_values"] = pipeline.bagel.forward_cache_update_text(ctx["past_key_values"], **inp)
        ctx["kv_lens"], ctx["ropes"] = nl, nr

    def _update_image(ctx: dict[str, Any], pil_img: Any, *, update_vae: bool, update_vit: bool) -> None:
        if update_vae:
            def _vae_tf(v: Any) -> Any:
                arr = torch.from_numpy(np.array(v.convert("RGB"), copy=True)).float() / 127.5 - 1.0
                return arr.permute(2, 0, 1)

            vi, nl, nr = pipeline.bagel.prepare_vae_images(
                curr_kvlens=ctx["kv_lens"],
                curr_rope=ctx["ropes"],
                images=[pil_img],
                transforms=_vae_tf,
                new_token_ids=pipeline.new_token_ids,
            )
            vi = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in vi.items()}
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ctx["past_key_values"] = pipeline.bagel.forward_cache_update_vae(
                    pipeline.vae, ctx["past_key_values"], **vi
                )
            ctx["kv_lens"], ctx["ropes"] = nl, nr

        if update_vit:
            def _vit_tf(v: Any) -> Any:
                return pipeline.image_processor(images=v, return_tensors="pt").pixel_values[0]

            vti, nlv, nrv = pipeline.bagel.prepare_vit_images(
                curr_kvlens=ctx["kv_lens"],
                curr_rope=ctx["ropes"],
                images=[pil_img],
                transforms=_vit_tf,
                new_token_ids=pipeline.new_token_ids,
            )
            vti = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in vti.items()}
            for k in ("packed_indexes", "packed_key_value_indexes", "key_values_lens"):
                vti.pop(k, None)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ctx["past_key_values"] = pipeline.bagel.forward_cache_update_vit(ctx["past_key_values"], **vti)
            ctx["kv_lens"], ctx["ropes"] = nlv, nrv

    def _run_ar_decode(
        ctx: dict[str, Any], prompt: str, max_toks: int, enq_s: float
    ) -> tuple[str, int, float, list[float]]:
        _update_text(ctx, prompt)
        eos_id = int(pipeline.new_token_ids["eos_token_id"])
        st = pipeline.bagel.prepare_start_tokens(ctx["kv_lens"], ctx["ropes"], pipeline.new_token_ids)
        st = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in st.items()}
        stream = torch.cuda.current_stream(device)
        tok_events: list[Any] = []

        def _tok_hook(_mod: Any, _inp: Any, _out: Any) -> None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(stream)
            tok_events.append(ev)

        hook_handle = pipeline.bagel.language_model.lm_head.register_forward_hook(_tok_hook)
        ev_after_gen = torch.cuda.Event(enable_timing=True)
        try:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                tok_ids = pipeline.bagel.generate_text(
                    past_key_values=ctx["past_key_values"],
                    max_length=max(1, int(max_toks)),
                    do_sample=False,
                    temperature=0.0,
                    end_token_id=eos_id,
                    **st,
                )
            ev_after_gen.record(stream)
        finally:
            hook_handle.remove()

        stream.synchronize()
        t_all_done = time.perf_counter()

        if torch.is_tensor(tok_ids):
            gen_ids = [
                int(x)
                for x in (tok_ids[:, 0] if tok_ids.ndim >= 2 else tok_ids.reshape(-1)).detach().cpu().tolist()
            ]
        else:
            gen_ids = [int(x) for x in tok_ids]

        k0 = getattr(ctx["past_key_values"], "key_cache", [None])[0]
        if torch.is_tensor(k0):
            actual_len = int(k0.shape[0])
            delta_len = max(0, actual_len - int(ctx["kv_lens"][0]))
            ctx["kv_lens"] = [actual_len]
            ctx["ropes"] = [int(ctx["ropes"][0]) + delta_len]
        else:
            ctx["kv_lens"] = [kl + len(gen_ids) for kl in ctx["kv_lens"]]
            ctx["ropes"] = [r + len(gen_ids) for r in ctx["ropes"]]

        txt = pipeline.tokenizer.decode(gen_ids) if gen_ids else ""
        total_until_done_ms = max(0.0, (t_all_done - enq_s) * 1000.0)
        if tok_events:
            gpu_after_tok0_ms = max(0.0, float(tok_events[0].elapsed_time(ev_after_gen)))
            ttft_ms = max(0.0, total_until_done_ms - gpu_after_tok0_ms)
            tpots = [
                round(max(0.0, float(tok_events[i - 1].elapsed_time(tok_events[i]))), 2)
                for i in range(1, len(tok_events))
            ]
        else:
            ttft_ms = total_until_done_ms
            tpots = []
        return txt, len(gen_ids), round(ttft_ms, 2), tpots

    # Lightweight warmup
    try:
        w_ctx = _new_ctx()
        _update_text(w_ctx, "Warmup.")
        del w_ctx
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    except Exception:
        pass

    ack_q.put(
        {
            "op": "READY",
            "rank": rank,
            "status": "ok",
            "resolved_backend": resolved_backend,
            "requested_backend": backend,
            "peak_reserved_mib": round(_update_peak(), 2),
        }
    )

    worker_oom_events = 0
    max_worker_oom_retries = 2

    while True:
        cmd = cmd_q.get()
        if cmd is None or cmd.get("op") == "SHUTDOWN":
            break
        op = str(cmd.get("op", ""))
        sid = str(cmd.get("session_id", ""))
        cmd_id = str(cmd.get("cmd_id", ""))

        if op == "RELEASE":
            sessions_kv.pop(sid, None)
            last_pil_by_sid.pop(sid, None)
            ack_q.put(
                {
                    "cmd_id": cmd_id,
                    "rank": rank,
                    "status": "ok",
                    "peak_reserved_mib": round(_update_peak(), 2),
                    "worker_oom_events": worker_oom_events,
                }
            )
            continue

        if op != "RUN_TURN":
            continue

        turn = cmd["turn"]
        plan = str(turn.get("modality_plan", "ar_only"))
        prompt = str(turn.get("prompt", ""))
        use_prev = bool(cmd.get("use_prev_image", turn.get("use_prev_image", False)))
        img_paths = list(cmd.get("image_paths", turn.get("image_paths") or []))
        # Preserve original scheduled enqueue timestamp across in-worker OOM retries (never pause clocks).
        enq_s = float(cmd.get("enqueue_s", time.perf_counter()))
        t_start = time.perf_counter()

        had_existing_ctx = sid in sessions_kv
        ctx_snap = _snapshot_kv_ctx(sessions_kv[sid]) if had_existing_ctx else None

        for worker_attempt in range(max_worker_oom_retries + 1):
            try:
                # Stock `vllm_omni` BagelPipeline + stock `NaiveCache` + CPU PIL loopback (zero MorphServe hooks).
                ctx = sessions_kv.setdefault(sid, _new_ctx())
                for rel_p in img_paths:
                    _update_image(
                        ctx,
                        _load_pil(rel_p),
                        update_vae=(plan in ("dit_edit", "dit_t2i", "cot_then_dit")),
                        update_vit=True,
                    )
                if use_prev and sid in last_pil_by_sid:
                    _update_image(
                        ctx,
                        last_pil_by_sid[sid],
                        update_vae=(plan in ("dit_edit", "dit_t2i", "cot_then_dit")),
                        update_vit=True,
                    )

                if plan == "ar_only":
                    max_toks = max(1, int(turn.get("max_ar_tokens", 32)))
                    txt, n_tok, ttft_ms, tpots = _run_ar_decode(ctx, prompt, max_toks, enq_s)
                    ack_q.put(
                        {
                            "cmd_id": cmd_id,
                            "rank": rank,
                            "status": "ok",
                            "plan": plan,
                            "text": txt,
                            "tokens": n_tok,
                            "ttft_ms": ttft_ms,
                            "tpots_ms": tpots,
                            "wall_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                            "peak_reserved_mib": round(_update_peak(), 2),
                            "worker_oom_retries": worker_attempt,
                            "worker_oom_events": worker_oom_events,
                        }
                    )
                else:
                    cot_txt = ""
                    cot_toks = 0
                    cot_ttft_ms: float | None = None
                    cot_tpots: list[float] = []
                    dit_clock_start = enq_s
                    if plan == "cot_then_dit":
                        # Execute AR `<think>` phase with real token-level TTFT/TPOT before DiT generation.
                        max_toks = max(1, int(turn.get("max_ar_tokens", 48)))
                        cot_txt, cot_toks, cot_ttft_ms, cot_tpots = _run_ar_decode(ctx, prompt, max_toks, enq_s)
                        dit_clock_start = time.perf_counter()

                    # Stock `deepcopy` CFG text/img branches (no CoW, no shared-prefix CFG, no VMM)
                    cfg_text_ctx = None
                    cfg_img_ctx = None
                    try:
                        cfg_text_ctx = deepcopy(ctx) if int(ctx["kv_lens"][0]) > 0 else None
                        if plan != "cot_then_dit":
                            _update_text(ctx, prompt)
                        cfg_img_ctx = _new_ctx()
                        _update_text(cfg_img_ctx, prompt)
                        h = int(turn.get("height", 512))
                        w = int(turn.get("width", 512))
                        steps = max(1, int(turn.get("dit_steps", 20)))
                        seed = int(turn.get("seed", 52))
                        sampling = OmniDiffusionSamplingParams(
                            height=h,
                            width=w,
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
                        sampling.past_key_values = ctx["past_key_values"]
                        sampling.kv_metadata = {"ropes": ctx["ropes"], "image_shape": [h, w]}
                        if cfg_text_ctx is not None:
                            sampling.cfg_text_past_key_values = cfg_text_ctx["past_key_values"]
                            sampling.cfg_text_kv_metadata = {"ropes": cfg_text_ctx["ropes"], "image_shape": [h, w]}
                        sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
                        sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [h, w]}
                        with torch.inference_mode():
                            out = pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling)
                        torch.cuda.synchronize(device)
                        pil_out = out.output["payload"]["image"]
                        last_pil_by_sid[sid] = pil_out
                    finally:
                        cfg_text_ctx = None
                        cfg_img_ctx = None
                    t_end = time.perf_counter()
                    ack_payload: dict[str, Any] = {
                        "cmd_id": cmd_id,
                        "rank": rank,
                        "status": "ok",
                        "plan": plan,
                        "dit_ms": round((t_end - dit_clock_start) * 1000.0, 2),
                        "wall_ms": round((t_end - t_start) * 1000.0, 2),
                        "peak_reserved_mib": round(_update_peak(), 2),
                        "worker_oom_retries": worker_attempt,
                        "worker_oom_events": worker_oom_events,
                    }
                    if plan == "cot_then_dit":
                        ack_payload.update(
                            {
                                "text": cot_txt,
                                "tokens": cot_toks,
                                "ttft_ms": cot_ttft_ms,
                                "tpots_ms": cot_tpots,
                            }
                        )
                    ack_q.put(ack_payload)
                break
            except BaseException as exc:
                is_oom = _is_oom_exc(exc)
                err_msg = f"{type(exc).__name__}: {exc}"[:300]
                try:
                    if exc.__traceback__ is not None:
                        traceback.clear_frames(exc.__traceback__)
                except Exception:
                    pass
                if is_oom:
                    worker_oom_events += 1
                    if worker_attempt < max_worker_oom_retries:
                        # Roll back partial KV mutations with zero GPU allocation, clear traceback frames,
                        # flush cache, and retry symmetrically (up to 2 in-worker cleanup retries).
                        if had_existing_ctx and ctx_snap is not None and sid in sessions_kv:
                            _restore_kv_ctx_snapshot(sessions_kv[sid], ctx_snap)
                        else:
                            sessions_kv.pop(sid, None)
                        gc.collect()
                        torch.cuda.empty_cache()
                        continue
                status = "oom" if is_oom else "error"
                sessions_kv.pop(sid, None)
                last_pil_by_sid.pop(sid, None)
                gc.collect()
                torch.cuda.empty_cache()
                ack_q.put(
                    {
                        "cmd_id": cmd_id,
                        "rank": rank,
                        "status": status,
                        "error": err_msg,
                        "peak_reserved_mib": round(_update_peak(), 2),
                        "worker_oom_retries": worker_attempt,
                        "worker_oom_events": worker_oom_events,
                    }
                )
                break


def _build_canonical_outcome(
    lib: Any,
    policy_json: bytes | dict[str, Any],
    sess: InterleavedSession,
    *,
    status: str,
    e2e_ms: float,
    think_time_ms: float,
    completed_offset_s: float,
    ar_ttfts_ms: list[float],
    ar_tpots_ms: list[float],
    ar_turn_tpots_ms: list[list[float]],
    ar_turn_has_image: list[bool],
    ar_turn_num_images: list[int],
    ar_turn_image_res: list[int],
    dit_turns_ms: list[float],
    dit_turn_heights: list[int],
    dit_turn_steps: list[int],
    turn_records: list[dict[str, Any]],
    oom_retries: int = 0,
    error: str = "",
) -> dict[str, Any]:
    pol_obj = policy_json if isinstance(policy_json, dict) else json.loads(policy_json.decode("utf-8"))
    slo_eval = control_rpc(
        "ctrl.evaluate_session_slos",
        {
            "policy": pol_obj,
            "req": {
                "ar_ttfts_ms": ar_ttfts_ms,
                "ar_tpots_ms": ar_tpots_ms,
                "ar_turn_tpots_ms": ar_turn_tpots_ms,
                "dit_turns_ms": dit_turns_ms,
                "dit_turn_heights": dit_turn_heights,
                "dit_turn_steps": dit_turn_steps,
                "ar_turn_has_image": ar_turn_has_image,
                "ar_turn_num_images": ar_turn_num_images,
                "ar_turn_image_res": ar_turn_image_res,
                "turn_records": turn_records,
            },
        },
        lib=lib,
    )
    ok = status == "ok"
    out = SessionOutcome(
        session_id=sess.session_id,
        quadrant=sess.quadrant,
        status=status,
        e2e_ms=round(e2e_ms, 2),
        ar_ttfts_ms=ar_ttfts_ms,
        ar_tpots_ms=ar_tpots_ms,
        dit_turns_ms=[round(x, 2) for x in dit_turns_ms],
        dit_turn_heights=dit_turn_heights,
        dit_turn_steps=dit_turn_steps,
        ar_slo_met=bool(slo_eval["ar_slo_met"]) if ok else False,
        dit_slo_met=bool(slo_eval["dit_slo_met"]) if ok else False,
        joint_slo_met=bool(slo_eval["joint_slo_met"]) if ok else False,
        oom_retries=int(oom_retries),
        error=error,
        arrival_offset_s=float(sess.arrival_offset_s),
        phase_label=str(getattr(sess, "phase_label", "") or ""),
        think_time_ms=round(think_time_ms, 2),
        active_jct_ms=round(max(0.0, e2e_ms - think_time_ms), 2),
        ar_turn_tpots_ms=ar_turn_tpots_ms,
        ar_slo_p95_tpot_met=bool(slo_eval["ar_slo_p95_tpot_met"]) if ok else False,
        ar_slo_mean_tpot_met=bool(slo_eval["ar_slo_mean_tpot_met"]) if ok else False,
        ar_slo_strict_max_tpot_met=bool(slo_eval["ar_slo_strict_max_tpot_met"]) if ok else False,
        turn_records=slo_eval.get("turn_records", turn_records),
        planned_turns=len(sess.turns),
        planned_ar_turns=sum(1 for t in sess.turns if t.modality_plan in ("ar_only", "cot_then_dit")),
        planned_dit_turns=sum(1 for t in sess.turns if t.modality_plan != "ar_only"),
        completed_offset_s=round(completed_offset_s, 3),
        ar_turn_has_image=ar_turn_has_image,
        ar_turn_num_images=ar_turn_num_images,
        ar_turn_image_res=ar_turn_image_res,
    )
    return asdict(out)


def _compute_turn_image_metadata(
    sess_turns: list[Any],
    turn_idx: int,
    *,
    last_generated_res: int,
    bench_root: Path,
    img_res_cache: dict[str, int],
) -> tuple[bool, list[str], bool, int, int]:
    """Compute `(use_prev_image, eff_img_paths, has_img, num_imgs, image_res)` matching `cluster_engine.py`."""
    turn = sess_turns[turn_idx]
    plan = str(turn.modality_plan)
    is_edit_followup = (plan == "dit_edit") and (turn_idx > 0)
    has_prior_dit = any(str(t.modality_plan) != "ar_only" for t in sess_turns[:turn_idx])
    turn_use_prev = (turn_idx > 0) and (bool(turn.use_prev_image) or (plan == "dit_edit" and has_prior_dit))
    eff_prep_paths = [] if (is_edit_followup and turn_use_prev) else list(turn.image_paths)
    eff_turn_paths = list(turn.image_paths) if plan in ("ar_only", "cot_then_dit") else eff_prep_paths
    n_imgs = len(eff_turn_paths) + (1 if turn_use_prev else 0)
    has_img = n_imgs > 0
    img_res = 0
    if has_img:
        fallback_res = max(int(turn.height), int(turn.width), 512)
        cands: list[int] = []
        if turn_use_prev:
            cands.append(last_generated_res if last_generated_res > 0 else fallback_res)
        for rp in eff_turn_paths:
            cands.append(_probe_image_max_edge(rp, bench_root, img_res_cache, fallback=fallback_res))
        img_res = max(cands) if cands else fallback_res
    return turn_use_prev, eff_prep_paths, has_img, n_imgs, img_res


def _run_mock_suite(
    suite: WorkloadSuite,
    *,
    lib: Any,
    policy_json: bytes,
    bench_root: Path,
    num_gpus: int,
    think_range: tuple[float, float],
    think_dist: str,
    think_median_s: float,
    think_sigma: float,
) -> tuple[list[dict[str, Any]], float, float]:
    """Deterministic CPU-only mock stock vLLM-Omni DP runner for unit tests and dry validation."""
    gpu_busy_until_ms = [0.0 for _ in range(num_gpus)]
    outcomes: list[dict[str, Any]] = []
    img_res_cache: dict[str, int] = {}

    for sess in sorted(suite.sessions, key=lambda s: float(s.arrival_offset_s)):
        rank = min(range(num_gpus), key=lambda g: (gpu_busy_until_ms[g], g))
        cur_ms = float(sess.arrival_offset_s) * 1000.0
        ar_ttfts: list[float] = []
        ar_tpots: list[float] = []
        ar_turn_tpots: list[list[float]] = []
        ar_has_img: list[bool] = []
        ar_num_imgs: list[int] = []
        ar_img_res: list[int] = []
        dit_turns: list[float] = []
        dit_heights: list[int] = []
        dit_steps: list[int] = []
        turn_records: list[dict[str, Any]] = []
        think_ms = 0.0
        sess_start_ms = cur_ms
        last_generated_res = 0

        for ti, turn in enumerate(sess.turns):
            if ti > 0:
                tk_ms = (
                    _sample_think_s(
                        sess.session_id,
                        ti,
                        think_range[0],
                        think_range[1],
                        think_dist,
                        think_median_s,
                        think_sigma,
                    )
                    * 1000.0
                )
                think_ms += tk_ms
                cur_ms += tk_ms
            start_exec_ms = max(cur_ms, gpu_busy_until_ms[rank])
            queue_ms = start_exec_ms - cur_ms
            _, _, has_img, n_imgs, img_res = _compute_turn_image_metadata(
                sess.turns,
                ti,
                last_generated_res=last_generated_res,
                bench_root=bench_root,
                img_res_cache=img_res_cache,
            )
            if turn.modality_plan == "ar_only":
                n_tok = max(1, int(turn.max_ar_tokens))
                step_ms = 51.0
                prefill_ms = 85.0 if has_img else 25.0
                ttft = round(queue_ms + prefill_ms + step_ms, 2)
                exec_ms = prefill_ms + n_tok * step_ms
                t_tpots = [step_ms] * max(0, n_tok - 1)
                ar_ttfts.append(ttft)
                ar_tpots.extend(t_tpots)
                ar_turn_tpots.append(t_tpots)
                ar_has_img.append(has_img)
                ar_num_imgs.append(n_imgs)
                ar_img_res.append(img_res)
                turn_records.append(
                    {
                        "turn_idx": ti,
                        "modality_plan": turn.modality_plan,
                        "status": "ok",
                        "ar_ttft_ms": ttft,
                        "ar_tpot_p95_ms": step_ms if t_tpots else 0.0,
                        "ar_tpot_mean_ms": step_ms if t_tpots else 0.0,
                        "ar_tpot_strict_max_ms": step_ms if t_tpots else 0.0,
                        "dit_ms": None,
                        "height": 0,
                        "has_image": has_img,
                        "num_images": n_imgs,
                        "image_res": img_res,
                        "queue_ms": round(queue_ms, 2),
                    }
                )
            elif turn.modality_plan == "cot_then_dit":
                n_tok = max(1, int(turn.max_ar_tokens))
                step_ms = 51.0
                prefill_ms = 85.0 if has_img else 25.0
                ttft = round(queue_ms + prefill_ms + step_ms, 2)
                ar_exec_ms = prefill_ms + n_tok * step_ms
                t_tpots = [step_ms] * max(0, n_tok - 1)
                ar_ttfts.append(ttft)
                ar_tpots.extend(t_tpots)
                ar_turn_tpots.append(t_tpots)
                ar_has_img.append(has_img)
                ar_num_imgs.append(n_imgs)
                ar_img_res.append(img_res)

                h = int(turn.height)
                st_n = int(turn.dit_steps)
                dit_exec_ms = 9200.0 if max(h, int(turn.width)) >= 1024 else 4500.0
                dit_ms = round(dit_exec_ms, 2)
                exec_ms = ar_exec_ms + dit_exec_ms
                dit_turns.append(dit_ms)
                dit_heights.append(h)
                dit_steps.append(st_n)
                last_generated_res = max(h, int(turn.width))
                turn_records.append(
                    {
                        "turn_idx": ti,
                        "modality_plan": turn.modality_plan,
                        "status": "ok",
                        "ar_ttft_ms": ttft,
                        "ar_tpot_p95_ms": step_ms if t_tpots else 0.0,
                        "ar_tpot_mean_ms": step_ms if t_tpots else 0.0,
                        "ar_tpot_strict_max_ms": step_ms if t_tpots else 0.0,
                        "dit_ms": dit_ms,
                        "height": h,
                        "dit_steps": st_n,
                        "has_image": has_img,
                        "num_images": n_imgs,
                        "image_res": img_res,
                        "queue_ms": round(queue_ms, 2),
                    }
                )
            else:
                h = int(turn.height)
                st_n = int(turn.dit_steps)
                exec_ms = 9200.0 if max(h, int(turn.width)) >= 1024 else 4500.0
                dit_ms = round(queue_ms + exec_ms, 2)
                dit_turns.append(dit_ms)
                dit_heights.append(h)
                dit_steps.append(st_n)
                last_generated_res = max(h, int(turn.width))
                turn_records.append(
                    {
                        "turn_idx": ti,
                        "modality_plan": turn.modality_plan,
                        "status": "ok",
                        "ar_ttft_ms": None,
                        "ar_tpot_p95_ms": None,
                        "ar_tpot_mean_ms": None,
                        "dit_ms": dit_ms,
                        "height": h,
                        "dit_steps": st_n,
                        "has_image": has_img,
                        "num_images": n_imgs,
                        "image_res": img_res,
                        "queue_ms": round(queue_ms, 2),
                    }
                )
            gpu_busy_until_ms[rank] = start_exec_ms + exec_ms
            cur_ms = start_exec_ms + exec_ms

        outcomes.append(
            _build_canonical_outcome(
                lib,
                policy_json,
                sess,
                status="ok",
                e2e_ms=cur_ms - sess_start_ms,
                think_time_ms=think_ms,
                completed_offset_s=cur_ms / 1000.0,
                ar_ttfts_ms=ar_ttfts,
                ar_tpots_ms=ar_tpots,
                ar_turn_tpots_ms=ar_turn_tpots,
                ar_turn_has_image=ar_has_img,
                ar_turn_num_images=ar_num_imgs,
                ar_turn_image_res=ar_img_res,
                dit_turns_ms=dit_turns,
                dit_turn_heights=dit_heights,
                dit_turn_steps=dit_steps,
                turn_records=turn_records,
            )
        )
    wall_s = max(0.001, (max(gpu_busy_until_ms) if gpu_busy_until_ms else 1.0) / 1000.0)
    return outcomes, wall_s, 31200.0


def run_vllm_omni_baseline(
    *,
    suite_path: Path,
    model_dir: Path,
    bench_root: Path,
    output_path: Path | None = None,
    num_gpus: int = 8,
    offered_qps: float = 0.6,
    backend: str = "vllm_omni_pipeline",
    think_range: tuple[float, float] = DEFAULT_THINK_RANGE_S,
    think_dist: str = DEFAULT_THINK_DIST,
    think_median_s: float = DEFAULT_THINK_MEDIAN_S,
    think_sigma: float = DEFAULT_THINK_SIGMA,
    arrival_duration_s: float = DEFAULT_ARRIVAL_DURATION_S,
    warmup_s: float = DEFAULT_WARMUP_S,
    steady_s: float = DEFAULT_STEADY_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    min_sessions: int = DEFAULT_MIN_SESSIONS,
    min_steady_sessions: int = 0,
    seed: int = 2026,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute or dry-run vanilla stock `vLLM-Omni` across `num_gpus` GPUs on an Interleaved-Bench v2 suite."""
    del seed  # Think-time uses deterministic C++ MD5 hash `(session_id, turn_idx)` matching MorphServeClusterEngine.
    suite = WorkloadSuite.load_json(suite_path)
    scaled_suite = _build_aligned_suite(
        suite,
        bench_root=bench_root,
        offered_qps=offered_qps,
        arrival_duration_s=arrival_duration_s,
        warmup_s=warmup_s,
        steady_s=steady_s,
        cooldown_s=cooldown_s,
        min_sessions=min_sessions,
        min_steady_sessions=min_steady_sessions,
    )
    eff_steady_s = effective_steady_window_s(scaled_suite)
    policy = EnginePolicyConfig.from_preset(
        "monolithic_dp",
        num_gpus=num_gpus,
        inter_turn_think_s_range=think_range,
        think_time_dist=think_dist,
        think_time_median_s=float(think_median_s),
        think_time_sigma=float(think_sigma),
        ar_tpot_slo_mode="turn_p95",
        steady_window_mode="time",
        warmup_window_s=float(scaled_suite.warmup_s),
        steady_window_s=float(eff_steady_s),
        cooldown_s=float(scaled_suite.cooldown_s),
    )
    eff_backend = "mock" if backend == "mock" else "vllm_omni_pipeline"
    policy_name = f"vanilla_vllm_omni_{eff_backend}"

    if dry_run:
        plan = {
            "status": "dry_run_ok",
            "policy_name": policy_name,
            "backend": eff_backend,
            "num_gpus": int(num_gpus),
            "suite_name": scaled_suite.name,
            "suite_path": str(suite_path),
            "model_dir": str(model_dir),
            "bench_root": str(bench_root),
            "offered_qps": float(offered_qps),
            "think_range_s": list(think_range),
            "think_dist": str(think_dist),
            "think_median_s": float(think_median_s),
            "think_sigma": float(think_sigma),
            "num_sessions": len(scaled_suite.sessions),
            "total_turns": sum(len(s.turns) for s in scaled_suite.sessions),
            "arrival_span_s": round(
                max((float(s.arrival_offset_s) for s in scaled_suite.sessions), default=0.0), 3
            ),
            "morphserve_hooks_enabled": False,
            "symmetric_vit_fix_enabled": True,
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        return plan

    lib = get_core_lib()
    policy_dict = policy.to_dict()
    policy_dict["policy_name"] = policy_name
    policy_dict["gpu_queue_mode"] = "fcfs"
    policy_json = policy_dict

    peak_by_rank = [0.0 for _ in range(num_gpus)]
    oom_events_by_rank = [0 for _ in range(num_gpus)]

    if eff_backend == "mock":
        outcomes, wall_s, peak_mib = _run_mock_suite(
            scaled_suite,
            lib=lib,
            policy_json=policy_json,
            bench_root=bench_root,
            num_gpus=num_gpus,
            think_range=think_range,
            think_dist=think_dist,
            think_median_s=think_median_s,
            think_sigma=think_sigma,
        )
        peak_by_rank = [float(peak_mib) for _ in range(num_gpus)]
    else:
        ctx_mp = mp.get_context("spawn")
        cmd_qs = [ctx_mp.Queue() for _ in range(num_gpus)]
        ack_q = ctx_mp.Queue()
        procs = [
            ctx_mp.Process(
                target=_stock_vllm_omni_worker_main,
                args=(r, str(model_dir), str(bench_root), eff_backend, cmd_qs[r], ack_q),
                daemon=True,
            )
            for r in range(num_gpus)
        ]
        for p in procs:
            p.start()

        peak_mib = 0.0
        for _ in range(num_gpus):
            msg = ack_q.get(timeout=600.0)
            if msg.get("status") != "ok":
                for q_c in cmd_qs:
                    q_c.put(None)
                raise RuntimeError(f"vanilla vLLM-Omni worker {msg.get('rank')} failed init: {msg.get('error')}")
            rk = int(msg.get("rank", 0))
            pk = float(msg.get("peak_reserved_mib", 0.0))
            peak_mib = max(peak_mib, pk)
            if 0 <= rk < num_gpus:
                peak_by_rank[rk] = max(peak_by_rank[rk], pk)

        pending_waiters: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        waiter_lock = threading.Lock()
        stop_router = threading.Event()

        def _ack_pump() -> None:
            nonlocal peak_mib
            while not stop_router.is_set():
                try:
                    ack = ack_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                rk = int(ack.get("rank", 0))
                pk = float(ack.get("peak_reserved_mib", 0.0))
                peak_mib = max(peak_mib, pk)
                if 0 <= rk < num_gpus:
                    peak_by_rank[rk] = max(peak_by_rank[rk], pk)
                    if "worker_oom_events" in ack:
                        oom_events_by_rank[rk] = max(oom_events_by_rank[rk], int(ack["worker_oom_events"]))
                cid = str(ack.get("cmd_id", ""))
                with waiter_lock:
                    entry = pending_waiters.pop(cid, None)
                if entry is not None:
                    ev, box = entry
                    box.update(ack)
                    ev.set()

        pump_t = threading.Thread(target=_ack_pump, daemon=True)
        pump_t.start()

        inflight_by_rank = [0 for _ in range(num_gpus)]
        rank_lock = threading.Lock()
        img_res_cache: dict[str, int] = {}
        img_cache_lock = threading.Lock()
        cmd_seq = 0
        run_t0 = time.perf_counter()

        def _send_and_wait(rank: int, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal cmd_seq
            with waiter_lock:
                cmd_seq += 1
                cid = f"vo_{cmd_seq}"
                ev = threading.Event()
                box: dict[str, Any] = {}
                pending_waiters[cid] = (ev, box)
            cmd_qs[rank].put(dict(payload, cmd_id=cid))
            ev.wait()
            return box

        def _pick_least_loaded_rank(exclude_rank: int | None = None) -> int:
            with rank_lock:
                cands = [g for g in range(num_gpus) if g != exclude_rank] if (exclude_rank is not None and num_gpus > 1) else list(range(num_gpus))
                chosen = min(cands, key=lambda g: (inflight_by_rank[g], g))
                inflight_by_rank[chosen] += 1
                return chosen

        def _run_one_session(sess: InterleavedSession) -> dict[str, Any]:
            # True scheduled arrival clock (zero coordinated omission).
            scheduled_t0 = run_t0 + float(sess.arrival_offset_s)
            delay = scheduled_t0 - time.perf_counter()
            if delay > 0.0:
                time.sleep(delay)

            rank = _pick_least_loaded_rank()
            ctx_sid = sess.session_id
            oom_retries = 0
            max_coord_oom_retries = 1
            last_generated_res = 0
            prev_turn_end_s = scheduled_t0

            ar_ttfts: list[float] = []
            ar_tpots: list[float] = []
            ar_turn_tpots: list[list[float]] = []
            ar_has_img: list[bool] = []
            ar_num_imgs: list[int] = []
            ar_img_res: list[int] = []
            dit_turns: list[float] = []
            dit_heights: list[int] = []
            dit_steps: list[int] = []
            turn_records: list[dict[str, Any]] = []
            think_ms = 0.0
            status = "ok"
            err_txt = ""
            try:
                for ti, turn in enumerate(sess.turns):
                    if ti == 0:
                        turn_enqueue_s = scheduled_t0
                    else:
                        tk_s = _sample_think_s(
                            sess.session_id,
                            ti,
                            think_range[0],
                            think_range[1],
                            think_dist,
                            think_median_s,
                            think_sigma,
                        )
                        turn_enqueue_s = prev_turn_end_s + max(0.0, tk_s)
                        if tk_s > 0.0:
                            sleep_d = turn_enqueue_s - time.perf_counter()
                            if sleep_d > 0.0:
                                time.sleep(sleep_d)
                            think_ms += tk_s * 1000.0

                    with img_cache_lock:
                        turn_use_prev, eff_prep_paths, has_img, n_imgs, img_res = _compute_turn_image_metadata(
                            sess.turns,
                            ti,
                            last_generated_res=last_generated_res,
                            bench_root=bench_root,
                            img_res_cache=img_res_cache,
                        )

                    while True:
                        ack = _send_and_wait(
                            rank,
                            {
                                "op": "RUN_TURN",
                                "session_id": ctx_sid,
                                "enqueue_s": turn_enqueue_s,
                                "use_prev_image": turn_use_prev,
                                "image_paths": eff_prep_paths,
                                "turn": asdict(turn),
                            },
                        )
                        if (
                            ack.get("status") == "oom"
                            and ti == 0
                            and oom_retries < max_coord_oom_retries
                        ):
                            # Symmetric Turn-0 coordinator OOM retry without resetting arrival clocks.
                            _send_and_wait(rank, {"op": "RELEASE", "session_id": ctx_sid})
                            failed_rank = rank
                            with rank_lock:
                                inflight_by_rank[failed_rank] = max(0, inflight_by_rank[failed_rank] - 1)
                            time.sleep(0.05)
                            rank = _pick_least_loaded_rank(exclude_rank=failed_rank)
                            oom_retries += 1
                            ctx_sid = f"{sess.session_id}__r{oom_retries}"
                            continue
                        break

                    prev_turn_end_s = time.perf_counter()
                    if ack.get("status") != "ok":
                        status = str(ack.get("status", "error"))
                        err_txt = str(ack.get("error", ""))
                        turn_records.append(
                            {
                                "turn_idx": ti,
                                "modality_plan": turn.modality_plan,
                                "status": status,
                                "has_image": has_img,
                                "num_images": n_imgs,
                                "image_res": img_res,
                            }
                        )
                        break
                    if turn.modality_plan == "ar_only":
                        ttft_v = float(ack.get("ttft_ms", 0.0))
                        tpots_v = [float(x) for x in (ack.get("tpots_ms") or [])]
                        ar_ttfts.append(ttft_v)
                        ar_tpots.extend(tpots_v)
                        ar_turn_tpots.append(tpots_v)
                        ar_has_img.append(has_img)
                        ar_num_imgs.append(n_imgs)
                        ar_img_res.append(img_res)
                        turn_records.append(
                            {
                                "turn_idx": ti,
                                "modality_plan": turn.modality_plan,
                                "status": "ok",
                                "ar_ttft_ms": round(ttft_v, 2),
                                "ar_tpot_p95_ms": round(_percentile(tpots_v, 95.0), 2) if tpots_v else None,
                                "ar_tpot_mean_ms": (
                                    round(sum(tpots_v) / float(len(tpots_v)), 2) if tpots_v else None
                                ),
                                "ar_tpot_strict_max_ms": round(max(tpots_v), 2) if tpots_v else None,
                                "dit_ms": None,
                                "height": 0,
                                "has_image": has_img,
                                "num_images": n_imgs,
                                "image_res": img_res,
                            }
                        )
                    elif turn.modality_plan == "cot_then_dit":
                        ttft_v = float(ack.get("ttft_ms", 0.0))
                        tpots_v = [float(x) for x in (ack.get("tpots_ms") or [])]
                        ar_ttfts.append(ttft_v)
                        ar_tpots.extend(tpots_v)
                        ar_turn_tpots.append(tpots_v)
                        ar_has_img.append(has_img)
                        ar_num_imgs.append(n_imgs)
                        ar_img_res.append(img_res)

                        dit_v = float(ack.get("dit_ms", 0.0))
                        h = int(turn.height)
                        st_n = int(turn.dit_steps)
                        dit_turns.append(dit_v)
                        dit_heights.append(h)
                        dit_steps.append(st_n)
                        last_generated_res = max(h, int(turn.width))
                        turn_records.append(
                            {
                                "turn_idx": ti,
                                "modality_plan": turn.modality_plan,
                                "status": "ok",
                                "ar_ttft_ms": round(ttft_v, 2),
                                "ar_tpot_p95_ms": round(_percentile(tpots_v, 95.0), 2) if tpots_v else None,
                                "ar_tpot_mean_ms": (
                                    round(sum(tpots_v) / float(len(tpots_v)), 2) if tpots_v else None
                                ),
                                "ar_tpot_strict_max_ms": round(max(tpots_v), 2) if tpots_v else None,
                                "dit_ms": round(dit_v, 2),
                                "height": h,
                                "dit_steps": st_n,
                                "has_image": has_img,
                                "num_images": n_imgs,
                                "image_res": img_res,
                            }
                        )
                    else:
                        dit_v = float(ack.get("dit_ms", 0.0))
                        h = int(turn.height)
                        st_n = int(turn.dit_steps)
                        dit_turns.append(dit_v)
                        dit_heights.append(h)
                        dit_steps.append(st_n)
                        last_generated_res = max(h, int(turn.width))
                        turn_records.append(
                            {
                                "turn_idx": ti,
                                "modality_plan": turn.modality_plan,
                                "status": "ok",
                                "ar_ttft_ms": None,
                                "dit_ms": round(dit_v, 2),
                                "height": h,
                                "dit_steps": st_n,
                                "has_image": has_img,
                                "num_images": n_imgs,
                                "image_res": img_res,
                            }
                        )
            finally:
                _send_and_wait(rank, {"op": "RELEASE", "session_id": ctx_sid})
                with rank_lock:
                    inflight_by_rank[rank] = max(0, inflight_by_rank[rank] - 1)

            sess_t1 = time.perf_counter()
            return _build_canonical_outcome(
                lib,
                policy_json,
                sess,
                status=status,
                e2e_ms=max(0.0, (sess_t1 - scheduled_t0) * 1000.0),
                think_time_ms=think_ms,
                completed_offset_s=max(0.0, sess_t1 - run_t0),
                ar_ttfts_ms=ar_ttfts,
                ar_tpots_ms=ar_tpots,
                ar_turn_tpots_ms=ar_turn_tpots,
                ar_turn_has_image=ar_has_img,
                ar_turn_num_images=ar_num_imgs,
                ar_turn_image_res=ar_img_res,
                dit_turns_ms=dit_turns,
                dit_turn_heights=dit_heights,
                dit_turn_steps=dit_steps,
                turn_records=turn_records,
                oom_retries=oom_retries,
                error=err_txt,
            )

        try:
            # Unbounded concurrent session dispatch (one worker per session) eliminates coordinated omission.
            max_workers = max(len(scaled_suite.sessions), num_gpus * 4, 16)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_run_one_session, s) for s in scaled_suite.sessions]
                outcomes = [f.result() for f in futs]
            wall_s = max(0.001, time.perf_counter() - run_t0)
        finally:
            stop_router.set()
            for q_c in cmd_qs:
                q_c.put(None)
            for p in procs:
                p.join(timeout=30.0)
                if p.is_alive():
                    p.terminate()

    # Aggregate via the exact 7-argument C++17 MorphControlEngine canonical report aggregator.
    worker_stats = [
        {
            "rank": r,
            "peak_reserved_mib": float(peak_by_rank[r]),
            "peak_pytorch_reserved_mib": float(peak_by_rank[r]),
            "vmm_physical_pool_mib": 0.0,
            "oom_count": int(oom_events_by_rank[r])
            if eff_backend != "mock"
            else (sum(1 for o in outcomes if o.get("status") == "oom") if r == 0 else 0),
        }
        for r in range(num_gpus)
    ]
    agg = control_rpc(
        "ctrl.aggregate_report",
        {
            "policy": policy_dict,
            "suite_name": str(scaled_suite.name),
            "offered_qps": float(offered_qps),
            "wall_seconds": float(wall_s),
            "host_shmem_delta_gib": 0.0,
            "outcomes": outcomes,
            "worker_stats": worker_stats,
        },
        lib=lib,
    )
    agg["backend"] = eff_backend
    agg["morphserve_hooks_enabled"] = False
    agg["symmetric_vit_fix_enabled"] = True
    agg["think_range_s"] = list(think_range)
    agg["think_dist"] = str(think_dist)
    agg["think_median_s"] = float(think_median_s)
    agg["think_sigma"] = float(think_sigma)
    agg["status"] = "ok"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    return agg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Vanilla upstream vLLM-Omni 8-GPU end-to-end Interleaved-Bench v2 driver")
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--offered-qps", type=float, default=0.6)
    ap.add_argument(
        "--backend",
        choices=("vllm_omni_pipeline", "vllm_omni_omni", "mock"),
        default="vllm_omni_pipeline",
    )
    ap.add_argument("--think-min-s", type=float, default=DEFAULT_THINK_RANGE_S[0])
    ap.add_argument("--think-max-s", type=float, default=DEFAULT_THINK_RANGE_S[1])
    ap.add_argument("--think-dist", choices=("uniform", "lognormal", "constant"), default=DEFAULT_THINK_DIST)
    ap.add_argument("--think-median-s", type=float, default=DEFAULT_THINK_MEDIAN_S)
    ap.add_argument("--think-sigma", type=float, default=DEFAULT_THINK_SIGMA)
    ap.add_argument("--arrival-duration-s", type=float, default=DEFAULT_ARRIVAL_DURATION_S)
    ap.add_argument("--warmup-s", type=float, default=DEFAULT_WARMUP_S)
    ap.add_argument("--steady-s", type=float, default=DEFAULT_STEADY_S)
    ap.add_argument("--cooldown-s", type=float, default=DEFAULT_COOLDOWN_S)
    ap.add_argument("--min-sessions", type=int, default=DEFAULT_MIN_SESSIONS)
    ap.add_argument("--min-steady-sessions", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    rep = run_vllm_omni_baseline(
        suite_path=args.suite,
        model_dir=args.model_dir,
        bench_root=args.bench_root,
        output_path=args.output,
        num_gpus=args.num_gpus,
        offered_qps=args.offered_qps,
        backend=args.backend,
        think_range=(args.think_min_s, args.think_max_s),
        think_dist=args.think_dist,
        think_median_s=args.think_median_s,
        think_sigma=args.think_sigma,
        arrival_duration_s=args.arrival_duration_s,
        warmup_s=args.warmup_s,
        steady_s=args.steady_s,
        cooldown_s=args.cooldown_s,
        min_sessions=args.min_sessions,
        min_steady_sessions=args.min_steady_sessions,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print(
        json.dumps(
            {
                "status": rep.get("status"),
                "policy_name": rep.get("policy_name"),
                "num_gpus": rep.get("num_gpus"),
                "offered_qps": rep.get("offered_qps"),
                "completed_sessions": rep.get("completed_sessions"),
                "oom_sessions": rep.get("oom_sessions"),
                "steady_turn_slo_attainment_pct": rep.get("steady_turn_slo_attainment_pct"),
                "steady_turn_goodput_tps": rep.get("steady_turn_goodput_tps"),
                "joint_slo_attainment_pct": rep.get("joint_slo_attainment_pct"),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
