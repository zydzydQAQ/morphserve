#!/usr/bin/env python3
"""Vanilla upstream vLLM-Omni 8-GPU DP comparison driver sharing `eval/metrics.py` & `eval/workloads.py`.

Runs stock `vllm_omni` BAGEL workers with zero Crossfade hooks (only the symmetric
upstream ViT `nhwpqc` patchify & `post_layernorm` bugfix), real `NaiveCache` KV state,
CUDA-Event measured per-token TTFT/TPOT, and real `bagel.generate_image(...)` denoising.
"""

from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

from crossfade.models.vllm_quarantine import load_bagel_pipeline, make_sampling_params, resolve_bagel_types
from crossfade.protocol import SessionResult, SessionSpec, TurnMetrics
from crossfade.telemetry import GpuNvmlPoller, is_oom_exception
from eval.metrics import OperatorSloProfile, aggregate_run_report
from eval.workloads import WorkloadSuite, build_time_window_suite, deterministic_think_s


def apply_symmetric_vllm_omni_vit_fix(pipeline: Any) -> None:
    """Symmetric upstream `vllm-omni 0.30.0` ViT patchify & `post_layernorm` bugfix."""
    from crossfade.models.vllm_quarantine import patch_bagel_vit

    patch_bagel_vit(pipeline)


def _dp_worker(
    rank: int,
    model_dir: str,
    bench_root: str,
    sessions: list[SessionSpec],
    result_q: Any,
    think_range: tuple[float, float],
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import numpy as np
    from PIL import Image
    import torch

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    poller = GpuNvmlPoller(device=0, rank=rank)
    poller.start()
    pipe = load_bagel_pipeline(Path(model_dir), device_index=0)
    num_layers = int(pipe.bagel.config.llm_config.num_hidden_layers)
    naive_cache_cls = resolve_bagel_types().naive_cache_cls
    bench_path = Path(bench_root)

    def _new_ctx() -> dict[str, Any]:
        return {"kv_lens": [0], "ropes": [0], "past_key_values": naive_cache_cls(num_layers)}

    def _load_pil(rel_path: str) -> Any:
        p = Path(rel_path) if os.path.isabs(rel_path) else (bench_path / rel_path)
        with Image.open(p) as raw:
            im = raw.convert("RGB")
            im.load()
        return im

    def _update_text(ctx: dict[str, Any], prompt: str) -> None:
        inp, nl, nr = pipe.bagel.prepare_prompts(
            curr_kvlens=ctx["kv_lens"],
            curr_rope=ctx["ropes"],
            prompts=[prompt],
            tokenizer=pipe.tokenizer,
            new_token_ids=pipe.new_token_ids,
        )
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ctx["past_key_values"] = pipe.bagel.forward_cache_update_text(ctx["past_key_values"], **inp)
        ctx["kv_lens"], ctx["ropes"] = nl, nr

    def _update_image(ctx: dict[str, Any], pil_img: Any, *, update_vae: bool, update_vit: bool) -> None:
        if update_vae:
            vi, nl, nr = pipe.bagel.prepare_vae_images(
                curr_kvlens=ctx["kv_lens"],
                curr_rope=ctx["ropes"],
                images=[pil_img],
                transforms=lambda v: (
                    torch.from_numpy(np.array(v.convert("RGB"), copy=True)).float() / 127.5 - 1.0
                ).permute(2, 0, 1),
                new_token_ids=pipe.new_token_ids,
            )
            vi = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in vi.items()}
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ctx["past_key_values"] = pipe.bagel.forward_cache_update_vae(pipe.vae, ctx["past_key_values"], **vi)
            ctx["kv_lens"], ctx["ropes"] = nl, nr
        if update_vit:
            vti, nlv, nrv = pipe.bagel.prepare_vit_images(
                curr_kvlens=ctx["kv_lens"],
                curr_rope=ctx["ropes"],
                images=[pil_img],
                transforms=lambda v: pipe.image_processor(images=v, return_tensors="pt").pixel_values[0],
                new_token_ids=pipe.new_token_ids,
            )
            vti = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in vti.items()
                if k not in ("packed_indexes", "packed_key_value_indexes", "key_values_lens")
            }
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ctx["past_key_values"] = pipe.bagel.forward_cache_update_vit(ctx["past_key_values"], **vti)
            ctx["kv_lens"], ctx["ropes"] = nlv, nrv

    def _run_ar_decode(ctx: dict[str, Any], prompt: str, max_toks: int, t_start_s: float) -> tuple[str, float, list[float]]:
        _update_text(ctx, prompt)
        st = {
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in pipe.bagel.prepare_start_tokens(ctx["kv_lens"], ctx["ropes"], pipe.new_token_ids).items()
        }
        stream = torch.cuda.current_stream(device)
        tok_events: list[Any] = []
        hook = pipe.bagel.language_model.lm_head.register_forward_hook(
            lambda _m, _i, _o: (ev := torch.cuda.Event(enable_timing=True), ev.record(stream), tok_events.append(ev)) and None
        )
        ev_after = torch.cuda.Event(enable_timing=True)
        try:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                tok_ids = pipe.bagel.generate_text(
                    past_key_values=ctx["past_key_values"],
                    max_length=max(1, int(max_toks)),
                    do_sample=False,
                    temperature=0.0,
                    end_token_id=int(pipe.new_token_ids["eos_token_id"]),
                    **st,
                )
            ev_after.record(stream)
        finally:
            hook.remove()
        stream.synchronize()
        total_ms = max(0.0, (time.perf_counter() - t_start_s) * 1000.0)
        gen_ids = (
            [int(x) for x in (tok_ids[:, 0] if tok_ids.ndim >= 2 else tok_ids.reshape(-1)).detach().cpu().tolist()]
            if torch.is_tensor(tok_ids)
            else [int(x) for x in tok_ids]
        )
        k0 = getattr(ctx["past_key_values"], "key_cache", [None])[0]
        if torch.is_tensor(k0):
            actual_len = int(k0.shape[0])
            ctx["ropes"] = [int(ctx["ropes"][0]) + max(0, actual_len - int(ctx["kv_lens"][0]))]
            ctx["kv_lens"] = [actual_len]
        else:
            ctx["kv_lens"] = [kl + len(gen_ids) for kl in ctx["kv_lens"]]
            ctx["ropes"] = [r + len(gen_ids) for r in ctx["ropes"]]
        txt = pipe.tokenizer.decode(gen_ids) if gen_ids else ""
        if tok_events:
            ttft_ms = max(0.0, total_ms - max(0.0, float(tok_events[0].elapsed_time(ev_after))))
            tpots = [
                round(max(0.0, float(tok_events[i - 1].elapsed_time(tok_events[i]))), 2)
                for i in range(1, len(tok_events))
            ]
        else:
            ttft_ms, tpots = total_ms, []
        return txt, round(ttft_ms, 2), tpots

    def _run_dit_step(ctx: dict[str, Any], prompt: str, height: int, width: int, steps: int, seed: int) -> Any:
        _update_text(ctx, prompt)
        sampling = make_sampling_params(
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
        sampling.past_key_values = ctx["past_key_values"]
        sampling.kv_metadata = {"ropes": ctx["ropes"], "image_shape": [height, width]}
        with torch.inference_mode():
            prep = pipe._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True)
            gp, img_shape = prep["gen_params"], prep["image_shape"]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                latents, *_ = pipe.bagel.generate_image(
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
                    scheduler=pipe.scheduler,
                    scheduler_kwargs=pipe.scheduler_kwargs,
                )
                pil_out = pipe._decode_image_from_latent(pipe.bagel, pipe.vae, latents[0], img_shape)
        torch.cuda.current_stream(device).synchronize()
        return pil_out[0] if (isinstance(pil_out, (list, tuple)) and pil_out) else pil_out

    outcomes: list[SessionResult] = []
    t_base = time.perf_counter()

    for sess in sessions:
        delay = float(sess.arrival_offset_s) - (time.perf_counter() - t_base)
        if delay > 0.0:
            time.sleep(delay)
        t0 = time.perf_counter()
        res = SessionResult(sess.session_id, sess.quadrant, "ok", 0.0, arrival_offset_s=sess.arrival_offset_s)
        ctx = _new_ctx()
        last_pil: Any = None
        try:
            for idx, turn in enumerate(sess.turns):
                if idx > 0 and think_range[1] > 0.0:
                    th_s = deterministic_think_s(sess.session_id, idx, think_range[0], think_range[1])
                    time.sleep(th_s)
                    res.think_time_ms += th_s * 1000.0
                t_turn = time.perf_counter()
                need_dit = turn.modality_plan in ("cot_then_dit", "dit_edit", "dit_t2i")
                tm = TurnMetrics(
                    turn.turn_idx,
                    turn.modality_plan,
                    height=turn.height,
                    dit_steps=turn.dit_steps,
                    has_image=bool(turn.image_paths or (turn.use_prev_image and last_pil is not None)),
                )
                if turn.use_prev_image and last_pil is not None:
                    _update_image(ctx, last_pil, update_vae=need_dit, update_vit=True)
                for ip in turn.image_paths:
                    _update_image(ctx, _load_pil(str(ip)), update_vae=need_dit, update_vit=True)
                if turn.modality_plan in ("ar_only", "cot_then_dit"):
                    out_txt, ttft_ms, tpots_ms = _run_ar_decode(ctx, turn.prompt, turn.max_ar_tokens, t_turn)
                    tm.ar_ttft_ms = ttft_ms
                    tm.ar_tpots_ms = tpots_ms
                    res.ar_texts.append(out_txt)
                if need_dit:
                    t_d = time.perf_counter()
                    last_pil = _run_dit_step(ctx, turn.prompt, turn.height, turn.width, turn.dit_steps, turn.seed)
                    tm.dit_ms = round((time.perf_counter() - t_d) * 1000.0, 2)
                res.turns.append(tm)
        except Exception as exc:
            res.status = "oom" if is_oom_exception(exc) else "error"
            res.error = f"{type(exc).__name__}: {exc}"
            if res.status == "oom":
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            del ctx
        res.e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        res.completed_offset_s = round(time.perf_counter() - t_base, 4)
        outcomes.append(res)

    poller.stop()
    snap = poller.snapshot()
    result_q.put({
        "rank": rank,
        "outcomes": outcomes,
        "worker_stat": {
            "rank": rank,
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
            "peak_nvml_mib": snap["peak_used_mib"],
            "vmm_pool_mib": 0.0,
        },
    })


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Vanilla upstream vLLM-Omni DP baseline runner")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, default=Path("."))
    ap.add_argument("--suite-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--qps", type=float, default=0.40)
    args = ap.parse_args(argv)

    os.environ["HF_HUB_OFFLINE"] = "1"
    raw = WorkloadSuite.load_json(args.suite_json)
    suite = build_time_window_suite(raw, args.qps)

    shards: list[list[SessionSpec]] = [[] for _ in range(args.num_gpus)]
    for i, sess in enumerate(suite.sessions):
        shards[i % args.num_gpus].append(sess)

    ctx = mp.get_context("spawn")
    res_q = ctx.Queue()
    t0 = time.perf_counter()
    procs = [
        ctx.Process(
            target=_dp_worker, args=(r, str(args.model_dir), str(args.bench_root), shards[r], res_q, (2.0, 25.0))
        )
        for r in range(args.num_gpus)
    ]
    for p in procs:
        p.start()
    parts = [res_q.get() for _ in range(args.num_gpus)]
    for p in procs:
        p.join()
    wall_s = time.perf_counter() - t0

    all_outcomes = [o for pt in parts for o in pt["outcomes"]]
    rep = aggregate_run_report(
        all_outcomes,
        policy_name="vllm_omni_dp",
        suite_name=suite.name,
        num_gpus=args.num_gpus,
        offered_qps=suite.base_qps,
        meta={"wall_seconds": wall_s, "worker_stats": [pt["worker_stat"] for pt in parts]},
        profile=OperatorSloProfile(),
        warmup_s=suite.warmup_s,
        steady_s=suite.steady_s,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = rep.save_json(args.out_dir / f"vllm_omni_dp_qps{args.qps:.2f}.json")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
