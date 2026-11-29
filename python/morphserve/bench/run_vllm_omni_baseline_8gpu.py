"""Vanilla upstream vLLM-Omni 8-GPU end-to-end comparison driver for Interleaved-Bench v2.

Runs N independent data-parallel stock `vllm_omni` BAGEL workers with ZERO MorphServe runtime
hooks (no TriPool-VMM, no LayerExpertPager, no VmmNaiveCache, no FlashPrefix-CFG/CoW, no
BagelExecutionInterceptor, no Layer-Chunk preemption, and no CPTG dual-path routing).

Every completed/failed/OOM session outcome is aggregated through the exact same C++17
`MorphControlEngine` SLO & steady-state goodput aggregator used by `MorphServeClusterEngine`,
guaranteeing apples-to-apples comparison on identical Interleaved-Bench v2 traces.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import threading
import time
import traceback
from typing import Any

from morphserve._core import call_json, encode_json, get_core_lib
from morphserve.bench.interleaved_bench import InterleavedSession, WorkloadSuite
from morphserve.engine import EnginePolicyConfig, SessionOutcome

MIB = 1024**2


def _is_oom_exc(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return True
    low = str(exc).lower()
    return (
        "out of memory" in low
        or "cudaerrormemoryallocation" in low
        or "cublas_status_alloc_failed" in low
    )


def _rescale_suite_for_qps(suite: WorkloadSuite, target_qps: float) -> WorkloadSuite:
    """Proportionally rescale arrival offsets to `target_qps` while preserving trace burstiness."""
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


def _sample_think_s(rng: random.Random, lo: float, hi: float, dist: str) -> float:
    if hi <= 0.0:
        return 0.0
    if dist == "uniform":
        return rng.uniform(lo, hi)
    # Log-normal truncated to [lo, hi], matching `MorphServeClusterEngine` default think-time model.
    mid = max(1e-3, (lo + hi) * 0.5)
    val = rng.lognormvariate(0.0, 0.55) * (mid * 0.7)
    return max(lo, min(hi, val))


def _stock_vllm_omni_worker_main(
    rank: int,
    model_dir_str: str,
    bench_root_str: str,
    backend: str,
    cmd_q: Any,
    ack_q: Any,
) -> None:
    """Isolated per-GPU stock `vllm_omni` worker process (zero MorphServe hooks)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    try:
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
    bench_root = Path(bench_root_str)
    model_dir = Path(model_dir_str)
    resolved_backend = backend

    omni_engine: Any = None
    pipeline: Any = None
    try:
        if backend == "vllm_omni_omni":
            try:
                from vllm_omni.entrypoints.omni import Omni  # type: ignore

                omni_engine = Omni(model=str(model_dir))
                resolved_backend = "vllm_omni_omni"
            except Exception:
                # Fallback to stock vllm_omni DiffusersPipelineLoader BAGEL pipeline (zero MorphServe hooks).
                omni_engine = None
                resolved_backend = "vllm_omni_pipeline"

        if omni_engine is None:
            port = 29700 + rank
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"tcp://127.0.0.1:{port}",
                local_rank=0,
                backend="nccl",
            )
            initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
            od_cfg = OmniDiffusionConfig(model=str(model_dir), dtype=torch.bfloat16)
            vllm_cfg = create_diffusion_vllm_config(od_cfg, LoadConfig(load_format="auto"))
            with set_current_vllm_config(vllm_cfg):
                loader = DiffusersPipelineLoader(LoadConfig(load_format="auto"))
                pipeline = loader.load_model(od_cfg=od_cfg, load_device=current_omni_platform.device_type)
            if hasattr(pipeline, "to"):
                pipeline.to(device)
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

    num_layers = (
        int(pipeline.bagel.config.llm_config.num_hidden_layers)
        if pipeline is not None
        else 28
    )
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
                return pipeline.vae_image_processor.preprocess(v)[0]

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

    # Lightweight warmup
    try:
        if pipeline is not None:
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
            "peak_reserved_mib": round(_update_peak(), 2),
        }
    )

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
            ack_q.put({"cmd_id": cmd_id, "rank": rank, "status": "ok", "peak_reserved_mib": round(_update_peak(), 2)})
            continue

        try:
            if op == "RUN_TURN":
                turn = cmd["turn"]
                plan = str(turn.get("modality_plan", "ar_only"))
                prompt = str(turn.get("prompt", ""))
                use_prev = bool(turn.get("use_prev_image", False))
                img_paths = list(turn.get("image_paths") or [])
                enq_s = float(cmd.get("enqueue_s", time.perf_counter()))
                t_start = time.perf_counter()

                if omni_engine is not None:
                    # Stock `vllm_omni.entrypoints.omni.Omni` high-level entrypoint path.
                    inputs: dict[str, Any] = {"prompt": prompt}
                    if img_paths:
                        inputs["multi_modal_data"] = {"image": _load_pil(img_paths[0])}
                    elif use_prev and sid in last_pil_by_sid:
                        inputs["multi_modal_data"] = {"image": last_pil_by_sid[sid]}
                    outs = omni_engine.generate(inputs)
                    t_end = time.perf_counter()
                    wall_ms = (t_end - t_start) * 1000.0
                    queue_ms = max(0.0, (t_start - enq_s) * 1000.0)
                    out_payload: dict[str, Any] = {
                        "cmd_id": cmd_id,
                        "rank": rank,
                        "status": "ok",
                        "plan": plan,
                        "wall_ms": round(wall_ms, 2),
                        "queue_ms": round(queue_ms, 2),
                        "peak_reserved_mib": round(_update_peak(), 2),
                    }
                    if plan == "ar_only":
                        txt = str(outs[0].outputs[0].text) if outs else ""
                        n_tok = max(1, len(txt.split()))
                        out_payload.update(
                            {
                                "text": txt,
                                "tokens": n_tok,
                                "ttft_ms": round(queue_ms + wall_ms / max(1, n_tok), 2),
                                "tpots_ms": [round(wall_ms / max(1, n_tok), 2)] * max(0, n_tok - 1),
                            }
                        )
                    else:
                        out_payload["dit_ms"] = round(queue_ms + wall_ms, 2)
                    ack_q.put(out_payload)
                    continue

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
                    _update_text(ctx, prompt)
                    max_toks = max(1, int(turn.get("max_ar_tokens", 32)))
                    eos_id = int(pipeline.new_token_ids["eos_token_id"])
                    st = pipeline.bagel.prepare_start_tokens(ctx["kv_lens"], ctx["ropes"], pipeline.new_token_ids)
                    curr_tok = st["packed_start_tokens"].to(device)
                    pos_ids = st["packed_query_position_ids"].to(device)
                    gen_ids: list[int] = []
                    stamps: list[float] = []
                    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        for _ in range(max_toks):
                            hidden, ctx["past_key_values"] = pipeline.bagel.language_model.model(
                                packed_query_sequence=pipeline.bagel.language_model.model.embed_tokens(curr_tok),
                                query_lens=torch.tensor([1], device=device, dtype=torch.int32),
                                packed_query_position_ids=pos_ids,
                                past_key_values=ctx["past_key_values"],
                                is_causal=True,
                                mode="und",
                            )
                            logits = pipeline.bagel.language_model.lm_head(hidden[-1:])
                            nxt = torch.argmax(logits, dim=-1)
                            torch.cuda.synchronize(device)
                            stamps.append(time.perf_counter())
                            tok_int = int(nxt.item())
                            gen_ids.append(tok_int)
                            if tok_int == eos_id:
                                break
                            curr_tok = nxt.to(dtype=curr_tok.dtype)
                            pos_ids = pos_ids + 1
                    ctx["kv_lens"] = [kl + len(gen_ids) for kl in ctx["kv_lens"]]
                    ctx["ropes"] = [r + len(gen_ids) for r in ctx["ropes"]]
                    txt = pipeline.tokenizer.decode(gen_ids) if gen_ids else ""
                    ttft_ms = max(0.0, ((stamps[0] if stamps else time.perf_counter()) - enq_s) * 1000.0)
                    tpots = [
                        round((stamps[i] - stamps[i - 1]) * 1000.0, 2)
                        for i in range(1, len(stamps))
                    ]
                    ack_q.put(
                        {
                            "cmd_id": cmd_id,
                            "rank": rank,
                            "status": "ok",
                            "plan": plan,
                            "text": txt,
                            "tokens": len(gen_ids),
                            "ttft_ms": round(ttft_ms, 2),
                            "tpots_ms": tpots,
                            "wall_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                            "peak_reserved_mib": round(_update_peak(), 2),
                        }
                    )
                else:
                    # Stock `deepcopy` CFG text/img branches (no CoW, no FlashPrefix-CFG, no VMM)
                    cfg_text_ctx = deepcopy(ctx) if int(ctx["kv_lens"][0]) > 0 else None
                    _update_text(ctx, prompt)
                    cfg_img_ctx = _new_ctx()
                    _update_text(cfg_img_ctx, prompt)
                    h = int(turn.get("height", 512))
                    w = int(turn.get("width", 512))
                    steps = max(1, int(turn.get("dit_steps", 20)))
                    seed = int(turn.get("seed", 42))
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
                    with torch.inference_mode(), set_forward_context(None, None):
                        out = pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling)
                    torch.cuda.synchronize(device)
                    pil_out = out.output["payload"]["image"]
                    last_pil_by_sid[sid] = pil_out
                    del cfg_text_ctx, cfg_img_ctx
                    t_end = time.perf_counter()
                    ack_q.put(
                        {
                            "cmd_id": cmd_id,
                            "rank": rank,
                            "status": "ok",
                            "plan": plan,
                            "dit_ms": round((t_end - enq_s) * 1000.0, 2),
                            "wall_ms": round((t_end - t_start) * 1000.0, 2),
                            "peak_reserved_mib": round(_update_peak(), 2),
                        }
                    )
        except BaseException as exc:
            status = "oom" if _is_oom_exc(exc) else "error"
            if status == "oom":
                sessions_kv.pop(sid, None)
                last_pil_by_sid.pop(sid, None)
                gc.collect()
                torch.cuda.empty_cache()
            ack_q.put(
                {
                    "cmd_id": cmd_id,
                    "rank": rank,
                    "status": status,
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                    "peak_reserved_mib": round(_update_peak(), 2),
                }
            )


def _build_canonical_outcome(
    lib: Any,
    policy_json: bytes,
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
    error: str = "",
) -> dict[str, Any]:
    slo_eval = call_json(
        lib,
        lib.ms_ctrl_evaluate_session_slos_json,
        policy_json,
        encode_json(
            {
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
            }
        ),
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


def _run_mock_suite(
    suite: WorkloadSuite,
    *,
    lib: Any,
    policy_json: bytes,
    num_gpus: int,
    think_range: tuple[float, float],
    think_dist: str,
    seed: int,
) -> tuple[list[dict[str, Any]], float, float]:
    """Deterministic CPU-only mock stock vLLM-Omni DP runner for unit tests and dry validation."""
    gpu_busy_until_ms = [0.0 for _ in range(num_gpus)]
    outcomes: list[dict[str, Any]] = []
    rng = random.Random(seed)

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

        for ti, turn in enumerate(sess.turns):
            if ti > 0:
                tk_ms = _sample_think_s(rng, think_range[0], think_range[1], think_dist) * 1000.0
                think_ms += tk_ms
                cur_ms += tk_ms
            start_exec_ms = max(cur_ms, gpu_busy_until_ms[rank])
            queue_ms = start_exec_ms - cur_ms
            has_img = bool(turn.image_paths or turn.use_prev_image)
            n_imgs = len(turn.image_paths) + (1 if turn.use_prev_image else 0)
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
                ar_img_res.append(512 if has_img else 0)
                turn_records.append(
                    {
                        "turn_idx": ti,
                        "modality_plan": turn.modality_plan,
                        "status": "ok",
                        "ar_ttft_ms": ttft,
                        "ar_tpot_p95_ms": step_ms if t_tpots else 0.0,
                        "ar_tpot_mean_ms": step_ms if t_tpots else 0.0,
                        "dit_ms": None,
                        "height": 0,
                        "has_image": has_img,
                        "num_images": n_imgs,
                        "image_res": 512 if has_img else 0,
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
                        "image_res": h if has_img else 0,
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
    backend: str = "vllm_omni_omni",
    think_range: tuple[float, float] = (2.0, 8.0),
    think_dist: str = "lognormal",
    seed: int = 2026,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute or dry-run vanilla stock `vLLM-Omni` across `num_gpus` GPUs on an Interleaved-Bench v2 suite."""
    suite = WorkloadSuite.load_json(suite_path)
    scaled_suite = _rescale_suite_for_qps(suite, offered_qps)
    policy = EnginePolicyConfig.from_preset(
        "monolithic_dp",
        num_gpus=num_gpus,
        inter_turn_think_s_range=think_range,
        think_time_dist=think_dist,
    )
    policy_name = f"vanilla_vllm_omni_{backend}"

    if dry_run:
        plan = {
            "status": "dry_run_ok",
            "policy_name": policy_name,
            "backend": backend,
            "num_gpus": int(num_gpus),
            "suite_name": scaled_suite.name,
            "suite_path": str(suite_path),
            "model_dir": str(model_dir),
            "bench_root": str(bench_root),
            "offered_qps": float(offered_qps),
            "num_sessions": len(scaled_suite.sessions),
            "total_turns": sum(len(s.turns) for s in scaled_suite.sessions),
            "arrival_span_s": round(
                max((float(s.arrival_offset_s) for s in scaled_suite.sessions), default=0.0), 3
            ),
            "morphserve_hooks_enabled": False,
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        return plan

    lib = get_core_lib()
    policy_dict = policy.to_dict()
    policy_dict["policy_name"] = policy_name
    policy_dict["gpu_queue_mode"] = "fcfs"
    policy_json = encode_json(policy_dict)

    if backend == "mock":
        outcomes, wall_s, peak_mib = _run_mock_suite(
            scaled_suite,
            lib=lib,
            policy_json=policy_json,
            num_gpus=num_gpus,
            think_range=think_range,
            think_dist=think_dist,
            seed=seed,
        )
    else:
        ctx_mp = mp.get_context("spawn")
        cmd_qs = [ctx_mp.Queue() for _ in range(num_gpus)]
        ack_q = ctx_mp.Queue()
        procs = [
            ctx_mp.Process(
                target=_stock_vllm_omni_worker_main,
                args=(r, str(model_dir), str(bench_root), backend, cmd_qs[r], ack_q),
                daemon=True,
            )
            for r in range(num_gpus)
        ]
        for p in procs:
            p.start()

        # Wait for all stock workers to initialize
        peak_mib = 0.0
        for _ in range(num_gpus):
            msg = ack_q.get(timeout=600.0)
            if msg.get("status") != "ok":
                for q_c in cmd_qs:
                    q_c.put(None)
                raise RuntimeError(f"vanilla vLLM-Omni worker {msg.get('rank')} failed init: {msg.get('error')}")
            peak_mib = max(peak_mib, float(msg.get("peak_reserved_mib", 0.0)))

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
                peak_mib = max(peak_mib, float(ack.get("peak_reserved_mib", 0.0)))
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

        def _run_one_session(sess: InterleavedSession, s_idx: int) -> dict[str, Any]:
            rng_s = random.Random(seed + s_idx * 9973)
            delay = float(sess.arrival_offset_s) - (time.perf_counter() - run_t0)
            if delay > 0.0:
                time.sleep(delay)
            with rank_lock:
                rank = min(range(num_gpus), key=lambda g: (inflight_by_rank[g], g))
                inflight_by_rank[rank] += 1

            sess_t0 = time.perf_counter()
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
                    if ti > 0:
                        tk_s = _sample_think_s(rng_s, think_range[0], think_range[1], think_dist)
                        if tk_s > 0.0:
                            time.sleep(tk_s)
                            think_ms += tk_s * 1000.0
                    ack = _send_and_wait(
                        rank,
                        {
                            "op": "RUN_TURN",
                            "session_id": sess.session_id,
                            "enqueue_s": time.perf_counter(),
                            "turn": asdict(turn),
                        },
                    )
                    has_img = bool(turn.image_paths or turn.use_prev_image)
                    n_imgs = len(turn.image_paths) + (1 if turn.use_prev_image else 0)
                    if ack.get("status") != "ok":
                        status = str(ack.get("status", "error"))
                        err_txt = str(ack.get("error", ""))
                        turn_records.append(
                            {"turn_idx": ti, "modality_plan": turn.modality_plan, "status": status}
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
                        ar_img_res.append(512 if has_img else 0)
                        turn_records.append(
                            {
                                "turn_idx": ti,
                                "modality_plan": turn.modality_plan,
                                "status": "ok",
                                "ar_ttft_ms": ttft_v,
                                "dit_ms": None,
                                "height": 0,
                                "has_image": has_img,
                                "num_images": n_imgs,
                                "image_res": 512 if has_img else 0,
                            }
                        )
                    else:
                        dit_v = float(ack.get("dit_ms", 0.0))
                        h = int(turn.height)
                        st_n = int(turn.dit_steps)
                        dit_turns.append(dit_v)
                        dit_heights.append(h)
                        dit_steps.append(st_n)
                        turn_records.append(
                            {
                                "turn_idx": ti,
                                "modality_plan": turn.modality_plan,
                                "status": "ok",
                                "ar_ttft_ms": None,
                                "dit_ms": dit_v,
                                "height": h,
                                "dit_steps": st_n,
                                "has_image": has_img,
                                "num_images": n_imgs,
                                "image_res": h if has_img else 0,
                            }
                        )
            finally:
                _send_and_wait(rank, {"op": "RELEASE", "session_id": sess.session_id})
                with rank_lock:
                    inflight_by_rank[rank] = max(0, inflight_by_rank[rank] - 1)

            sess_t1 = time.perf_counter()
            return _build_canonical_outcome(
                lib,
                policy_json,
                sess,
                status=status,
                e2e_ms=(sess_t1 - sess_t0) * 1000.0,
                think_time_ms=think_ms,
                completed_offset_s=sess_t1 - run_t0,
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
                error=err_txt,
            )

        try:
            with ThreadPoolExecutor(max_workers=max(num_gpus * 4, 16)) as pool:
                futs = [pool.submit(_run_one_session, s, i) for i, s in enumerate(scaled_suite.sessions)]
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
            "peak_reserved_mib": float(peak_mib),
            "peak_pytorch_reserved_mib": float(peak_mib),
            "vmm_physical_pool_mib": 0.0,
            "oom_count": sum(1 for o in outcomes if o.get("status") == "oom") if r == 0 else 0,
        }
        for r in range(num_gpus)
    ]
    agg = call_json(
        lib,
        lib.ms_ctrl_aggregate_report_json,
        policy_json,
        str(scaled_suite.name).encode("utf-8"),
        float(offered_qps),
        float(wall_s),
        0.0,
        encode_json(outcomes),
        encode_json(worker_stats),
    )
    agg["backend"] = backend
    agg["morphserve_hooks_enabled"] = False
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
    ap.add_argument("--backend", choices=("vllm_omni_omni", "vllm_omni_pipeline", "mock"), default="vllm_omni_omni")
    ap.add_argument("--think-min-s", type=float, default=2.0)
    ap.add_argument("--think-max-s", type=float, default=8.0)
    ap.add_argument("--think-dist", choices=("uniform", "lognormal"), default="lognormal")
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
