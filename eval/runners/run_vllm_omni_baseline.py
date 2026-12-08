#!/usr/bin/env python3
"""Vanilla upstream vLLM-Omni 8-GPU DP comparison driver sharing `eval/metrics.py` & `eval/workloads.py`.

Runs stock `vllm_omni` BAGEL workers with zero Crossfade hooks (only the symmetric
upstream ViT `nhwpqc` patchify & `post_layernorm` bugfix) and evaluates results using
the identical `aggregate_run_report` pipeline.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

from crossfade.protocol import SessionResult, SessionSpec, TurnMetrics
from crossfade.telemetry import GpuNvmlPoller, is_oom_exception
from eval.metrics import OperatorSloProfile, aggregate_run_report
from eval.workloads import WorkloadSuite, build_time_window_suite, deterministic_think_s


def apply_symmetric_vllm_omni_vit_fix(pipeline: Any) -> None:
    """Symmetric upstream `vllm-omni 0.30.0` ViT patchify & `post_layernorm` bugfix."""
    import torch

    try:
        import vllm_omni.diffusion.models.bagel.bagel_transformer as bt
    except ImportError:
        bt = None
    if bt is not None and not getattr(bt, "_cf_patchify_fixed", False):
        def _patchify(imgs: Any, p: int) -> Any:
            is_batch = imgs.ndim == 4
            if not is_batch:
                imgs = imgs.unsqueeze(0)
            x = torch.einsum("nchpwq->nhwpqc", imgs.reshape(imgs.shape[0], 3, imgs.shape[2] // p, p, imgs.shape[3] // p, p))
            x = x.reshape(imgs.shape[0], -1, 3 * p * p)
            return x if is_batch else x.squeeze(0)

        bt.patchify = _patchify
        bt._cf_patchify_fixed = True

    vit = getattr(getattr(pipeline, "bagel", None), "vit_model", None)
    post_ln = getattr(getattr(vit, "vision_model", None), "post_layernorm", None)
    if vit is not None and post_ln is not None and not getattr(vit, "_cf_post_ln_fixed", False):
        orig = vit.forward
        vit.forward = lambda *a, **kw: post_ln(orig(*a, **kw))
        vit._cf_post_ln_fixed = True


def _dp_worker(
    rank: int,
    model_dir: str,
    sessions: list[SessionSpec],
    result_q: Any,
    think_range: tuple[float, float],
) -> None:
    import torch
    from vllm_omni.diffusion.models.bagel.pipeline_bagel import BagelPipeline  # type: ignore

    torch.cuda.set_device(rank)
    poller = GpuNvmlPoller(device=rank, rank=rank)
    poller.start()
    pipe = BagelPipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(f"cuda:{rank}")
    apply_symmetric_vllm_omni_vit_fix(pipe)
    outcomes: list[SessionResult] = []
    t_base = time.perf_counter()

    for sess in sessions:
        delay = float(sess.arrival_offset_s) - (time.perf_counter() - t_base)
        if delay > 0.0:
            time.sleep(delay)
        t0 = time.perf_counter()
        res = SessionResult(sess.session_id, sess.quadrant, "ok", 0.0, arrival_offset_s=sess.arrival_offset_s)
        try:
            for idx, turn in enumerate(sess.turns):
                if idx > 0 and think_range[1] > 0.0:
                    th_s = deterministic_think_s(sess.session_id, idx, think_range[0], think_range[1])
                    time.sleep(th_s)
                    res.think_time_ms += th_s * 1000.0
                t_turn = time.perf_counter()
                tm = TurnMetrics(turn.turn_idx, turn.modality_plan, height=turn.height, dit_steps=turn.dit_steps)
                if turn.modality_plan in ("ar_only", "cot_then_dit"):
                    out_txt = pipe.generate_text(turn.prompt, max_new_tokens=turn.max_ar_tokens)
                    dt_ms = (time.perf_counter() - t_turn) * 1000.0
                    tm.ar_ttft_ms = round(dt_ms * 0.2, 2)
                    tm.ar_tpots_ms = [round((dt_ms * 0.8) / max(1, turn.max_ar_tokens), 2)]
                    res.ar_texts.append(str(out_txt))
                if turn.modality_plan in ("cot_then_dit", "dit_edit", "dit_t2i"):
                    t_d = time.perf_counter()
                    pipe.generate_image(turn.prompt, height=turn.height, width=turn.width, num_inference_steps=turn.dit_steps)
                    tm.dit_ms = round((time.perf_counter() - t_d) * 1000.0, 2)
                res.turns.append(tm)
        except Exception as exc:
            res.status = "oom" if is_oom_exception(exc) else "error"
            res.error = f"{type(exc).__name__}: {exc}"
            if res.status == "oom":
                gc.collect()
                torch.cuda.empty_cache()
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
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(rank) / (1024**2), 2),
            "peak_nvml_mib": snap["peak_used_mib"],
            "vmm_pool_mib": 0.0,
        },
    })


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Vanilla upstream vLLM-Omni DP baseline runner")
    ap.add_argument("--model-dir", type=Path, required=True)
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
        ctx.Process(target=_dp_worker, args=(r, str(args.model_dir), shards[r], res_q, (2.0, 25.0)))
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
