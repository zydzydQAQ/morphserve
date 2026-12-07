"""Vanilla upstream vLLM-Omni 8-GPU end-to-end comparison driver for Interleaved-Bench v2.

Runs N independent data-parallel stock `vllm_omni` BAGEL workers with ZERO MorphServe runtime
hooks, applying only the symmetric upstream `vllm-omni 0.30.0` ViT `nhwpqc` patchify & `post_layernorm`
fix, and aggregates outcomes through the exact same C++17 `MorphControlEngine` aggregator.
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
from morphserve.bench.harness import effective_steady_window_s, resolve_sources_dir, write_json_report
from morphserve.bench.interleaved_bench import (
    InterleavedSession,
    WorkloadSuite,
    load_burstgpt_interarrivals,
    load_gentd26_interarrivals,
)
from morphserve.engine import EnginePolicyConfig, SessionOutcome
from morphserve.engine.workload import build_time_window_suite, compute_arrival_cv
from morphserve.models.base import _GpuNvmlPoller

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
        "out of memory" in low or "cudaerrormemoryallocation" in low
        or "cublas_status_alloc_failed" in low or ("torch_call_dispatcher" in low and "aten::new_empty" in low)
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
    return xs[lo] * (1.0 - (pos - lo)) + xs[hi] * (pos - lo)


def _rescale_suite_for_qps(suite: WorkloadSuite, target_qps: float) -> WorkloadSuite:
    cloned = deepcopy(suite)
    if target_qps <= 0.0:
        return cloned
    scale = (float(cloned.base_qps) if float(cloned.base_qps) > 0.0 else 0.6) / float(target_qps)
    for sess in cloned.sessions:
        sess.arrival_offset_s = round(float(sess.arrival_offset_s) * scale, 6)
    cloned.base_qps = float(target_qps)
    for attr in ("warmup_s", "steady_s", "cooldown_s", "arrival_duration_s"):
        setattr(cloned, attr, round(float(getattr(cloned, attr)) * scale, 4))
    return cloned


def _probe_image_max_edge(rel_path: str, bench_root: Path, cache: dict[str, int], fallback: int = 512) -> int:
    if rel_path in cache:
        return cache[rel_path]
    p = bench_root / rel_path if not os.path.isabs(rel_path) else Path(rel_path)
    try:
        from PIL import Image

        with Image.open(p) as im:
            res = max(int(im.size[0]), int(im.size[1]), 1)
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
    ctx["kv_lens"], ctx["ropes"] = list(kv_lens_s), list(ropes_s)
    pkv = ctx.get("past_key_values")
    if pkv is None:
        return
    kc, vc = getattr(pkv, "key_cache", None), getattr(pkv, "value_cache", None)
    for container in (kc, vc):
        if isinstance(container, dict):
            for li in list(container.keys()):
                prev_len, t = int(layer_lens.get(int(li), 0)), container.get(li)
                if t is not None and hasattr(t, "shape") and int(t.shape[0]) > prev_len:
                    container[li] = t[:prev_len] if prev_len > 0 else None
        elif isinstance(container, list):
            for li in range(len(container)):
                prev_len, t = int(layer_lens.get(li, 0)), container[li]
                if t is not None and hasattr(t, "shape") and int(t.shape[0]) > prev_len:
                    container[li] = t[:prev_len] if prev_len > 0 else None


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
    arrival_seed: int = 2026,
) -> WorkloadSuite:
    try:
        src_dir = resolve_sources_dir(bench_root)
        b_csv, g_csv = src_dir / "burstgpt_1_sample.csv", src_dir / "gentd26_lora_request_trace.csv"
        if b_csv.is_file() and g_csv.is_file():
            return build_time_window_suite(
                raw_suite, float(offered_qps), load_burstgpt_interarrivals(b_csv), load_gentd26_interarrivals(g_csv),
                arrival_duration_s=float(arrival_duration_s), min_sessions=int(min_sessions),
                min_steady_sessions=int(min_steady_sessions), warmup_s=float(warmup_s),
                steady_s=float(steady_s), cooldown_s=float(cooldown_s), arrival_seed=int(arrival_seed),
            )
    except Exception:
        pass
    return _rescale_suite_for_qps(raw_suite, offered_qps)


def _sample_think_s(
    session_id: str, turn_idx: int, lo: float, hi: float,
    dist: str = DEFAULT_THINK_DIST, median_s: float = DEFAULT_THINK_MEDIAN_S, sigma: float = DEFAULT_THINK_SIGMA,
) -> float:
    if hi <= lo:
        return max(0.0, float(lo))
    try:
        return float(control_rpc(
            "ctrl.deterministic_think_dist_s",
            {"session_id": str(session_id), "turn_idx": int(turn_idx), "lo_s": float(lo), "hi_s": float(hi),
             "dist": str(dist), "median_s": float(median_s), "sigma": float(sigma)},
        )["think_s"])
    except Exception:
        eff_lo, eff_hi, key = max(0.0, float(lo)), max(max(0.0, float(lo)), float(hi)), f"{session_id}:{int(turn_idx)}"
        if dist == "constant":
            return max(eff_lo, min(eff_hi, max(0.0, float(median_s))))
        if dist == "uniform":
            h = int.from_bytes(hashlib.md5(key.encode("utf-8")).digest()[:4], "little")
            return eff_lo + (float(h % 10000) / 10000.0) * (eff_hi - eff_lo)
        h1 = int.from_bytes(hashlib.md5(f"{key}:a".encode("utf-8")).digest()[:4], "little")
        h2 = int.from_bytes(hashlib.md5(f"{key}:b".encode("utf-8")).digest()[:4], "little")
        u1 = max(1e-6, min(1.0 - 1e-6, float(h1) / 4294967296.0))
        u2 = max(1e-6, min(1.0 - 1e-6, float(h2) / 4294967296.0))
        val = max(1e-6, float(median_s)) * math.exp(max(0.0, float(sigma)) * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2))
        return max(eff_lo, min(eff_hi, val))


def _apply_symmetric_vllm_omni_vit_fix(pipeline: Any) -> None:
    """Apply symmetric upstream `vllm-omni 0.30.0` ViT `nhwpqc` patchify & `post_layernorm` fix."""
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
            x = torch.einsum("nchpwq->nhwpqc", imgs.reshape(imgs.shape[0], 3, imgs.shape[2] // p, p, imgs.shape[3] // p, p))
            x = x.reshape(imgs.shape[0], -1, 3 * p * p)
            return x if is_batch else x.squeeze(0)

        bt.patchify = _bagel_patchify_pqc
        bt._morphserve_patchify_pqc_patched = True

    vit_model = getattr(getattr(pipeline, "bagel", None), "vit_model", None)
    post_ln = getattr(getattr(vit_model, "vision_model", None), "post_layernorm", None)
    if vit_model is not None and post_ln is not None and not getattr(vit_model, "_morphserve_post_ln_patched", False):
        orig_fwd = vit_model.forward
        vit_model.forward = lambda *a, **kw: post_ln(orig_fwd(*a, **kw))
        vit_model._morphserve_post_ln_patched = True


class _PriorityWorkerInbox:
    """Drains priority `release_q` strictly before `cmd_q` with immediate condition wakeup."""

    def __init__(self, cmd_q: Any, release_q: Any | None = None) -> None:
        self._cmd_q = cmd_q
        self._release_q = release_q
        self._cv = threading.Condition()
        self._releases: list[dict[str, Any]] = []
        self._cmds: list[dict[str, Any] | None] = []
        if release_q is not None:
            threading.Thread(target=self._pump_release, daemon=True).start()
            threading.Thread(target=self._pump_cmd, daemon=True).start()

    def _pump_release(self) -> None:
        while True:
            item = self._release_q.get()
            with self._cv:
                if item is None:
                    self._cv.notify_all()
                    return
                self._releases.append(item)
                self._cv.notify()

    def _pump_cmd(self) -> None:
        while True:
            item = self._cmd_q.get()
            with self._cv:
                self._cmds.append(item)
                self._cv.notify()
                if item is None or (isinstance(item, dict) and item.get("op") == "SHUTDOWN"):
                    return

    def drain_releases_nowait(self) -> list[dict[str, Any]]:
        if self._release_q is None:
            return []
        with self._cv:
            out = list(self._releases)
            self._releases.clear()
            return out

    def get_next(self) -> tuple[list[dict[str, Any]], bool, dict[str, Any] | None]:
        if self._release_q is None:
            return [], True, self._cmd_q.get()
        with self._cv:
            while not self._releases and not self._cmds:
                self._cv.wait()
            rels = list(self._releases)
            self._releases.clear()
            if not self._cmds:
                return rels, False, None
            cmd = self._cmds.pop(0)
            return rels, True, cmd


def _stock_vllm_omni_worker_main(
    rank: int,
    model_dir_str: str,
    bench_root_str: str,
    backend: str,
    cmd_q: Any,
    ack_q: Any,
    release_q: Any | None = None,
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
        from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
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
    bench_root, model_dir = Path(bench_root_str), Path(model_dir_str)
    try:
        od_cfg = OmniDiffusionConfig(
            model=str(model_dir), model_class_name="BagelPipeline", dtype=torch.bfloat16,
            num_gpus=1, distributed_executor_backend="uni", trust_remote_code=True, enforce_eager=True,
        )
        vllm_cfg = create_diffusion_vllm_config(device, od_cfg)
        current_omni_platform.init_diffusion_worker_vllm_config(vllm_cfg)
        loader = DiffusersPipelineLoader(LoadConfig(), od_cfg)
        with set_forward_context(vllm_config=vllm_cfg, omni_diffusion_config=od_cfg), set_current_vllm_config(vllm_cfg):
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0,
                distributed_init_method=f"file:///tmp/vllm-omni-stock-r{rank}-{os.getpid()}-{time.time_ns()}",
            )
            current_omni_platform.set_device(device)
            pc = od_cfg.parallel_config
            initialize_model_parallel(
                data_parallel_size=pc.data_parallel_size, cfg_parallel_size=pc.cfg_parallel_size,
                sequence_parallel_size=pc.sequence_parallel_size, ulysses_degree=pc.ulysses_degree,
                ring_degree=pc.ring_degree, allgather_degree=pc.allgather_degree,
                tensor_parallel_size=pc.tensor_parallel_size, pipeline_parallel_size=pc.pipeline_parallel_size,
                fully_shard_degree=pc.hsdp_shard_size if pc.use_hsdp else 1,
                enable_expert_parallel=pc.enable_expert_parallel, use_hsdp=pc.use_hsdp,
            )
            pipeline = loader.load_model(load_device="cuda:0")
        _apply_symmetric_vllm_omni_vit_fix(pipeline)
        pipeline.eval()
        pipeline.device = device
    except Exception as exc:
        ack_q.put({"op": "READY", "rank": rank, "status": "error", "error": f"init_failed: {exc}\n{traceback.format_exc()[-600:]}"})
        return

    num_layers = int(pipeline.bagel.config.llm_config.num_hidden_layers)
    sessions_kv: dict[str, dict[str, Any]] = {}
    last_pil_by_sid: dict[str, Any] = {}
    peak_reserved_mib = 0.0

    def _update_peak() -> float:
        nonlocal peak_reserved_mib
        peak_reserved_mib = max(peak_reserved_mib, float(torch.cuda.max_memory_reserved(device)) / float(MIB))
        return peak_reserved_mib

    def _new_ctx() -> dict[str, Any]:
        return {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}

    def _load_pil(rel_path: str) -> Any:
        with Image.open(bench_root / rel_path if not os.path.isabs(rel_path) else Path(rel_path)) as raw:
            im = raw.convert("RGB")
            im.load()
        return im

    def _update_text(ctx: dict[str, Any], prompt: str) -> None:
        inp, nl, nr = pipeline.bagel.prepare_prompts(
            curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], prompts=[prompt],
            tokenizer=pipeline.tokenizer, new_token_ids=pipeline.new_token_ids,
        )
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ctx["past_key_values"] = pipeline.bagel.forward_cache_update_text(ctx["past_key_values"], **inp)
        ctx["kv_lens"], ctx["ropes"] = nl, nr

    def _update_image(ctx: dict[str, Any], pil_img: Any, *, update_vae: bool, update_vit: bool) -> None:
        if update_vae:
            vi, nl, nr = pipeline.bagel.prepare_vae_images(
                curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], images=[pil_img],
                transforms=lambda v: (torch.from_numpy(np.array(v.convert("RGB"), copy=True)).float() / 127.5 - 1.0).permute(2, 0, 1),
                new_token_ids=pipeline.new_token_ids,
            )
            vi = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in vi.items()}
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ctx["past_key_values"] = pipeline.bagel.forward_cache_update_vae(pipeline.vae, ctx["past_key_values"], **vi)
            ctx["kv_lens"], ctx["ropes"] = nl, nr
        if update_vit:
            vti, nlv, nrv = pipeline.bagel.prepare_vit_images(
                curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], images=[pil_img],
                transforms=lambda v: pipeline.image_processor(images=v, return_tensors="pt").pixel_values[0],
                new_token_ids=pipeline.new_token_ids,
            )
            vti = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in vti.items() if k not in ("packed_indexes", "packed_key_value_indexes", "key_values_lens")}
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ctx["past_key_values"] = pipeline.bagel.forward_cache_update_vit(ctx["past_key_values"], **vti)
            ctx["kv_lens"], ctx["ropes"] = nlv, nrv

    def _run_ar_decode(ctx: dict[str, Any], prompt: str, max_toks: int, enq_s: float) -> tuple[str, int, float, list[float]]:
        _update_text(ctx, prompt)
        st = {
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in pipeline.bagel.prepare_start_tokens(ctx["kv_lens"], ctx["ropes"], pipeline.new_token_ids).items()
        }
        stream = torch.cuda.current_stream(device)
        tok_events: list[Any] = []
        hook = pipeline.bagel.language_model.lm_head.register_forward_hook(
            lambda _m, _i, _o: (ev := torch.cuda.Event(enable_timing=True), ev.record(stream), tok_events.append(ev)) and None
        )
        ev_after = torch.cuda.Event(enable_timing=True)
        try:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                tok_ids = pipeline.bagel.generate_text(
                    past_key_values=ctx["past_key_values"], max_length=max(1, int(max_toks)),
                    do_sample=False, temperature=0.0, end_token_id=int(pipeline.new_token_ids["eos_token_id"]), **st,
                )
            ev_after.record(stream)
        finally:
            hook.remove()
        stream.synchronize()
        total_ms = max(0.0, (time.perf_counter() - enq_s) * 1000.0)
        gen_ids = (
            [int(x) for x in (tok_ids[:, 0] if tok_ids.ndim >= 2 else tok_ids.reshape(-1)).detach().cpu().tolist()]
            if torch.is_tensor(tok_ids) else [int(x) for x in tok_ids]
        )
        k0 = getattr(ctx["past_key_values"], "key_cache", [None])[0]
        if torch.is_tensor(k0):
            actual_len = int(k0.shape[0])
            ctx["ropes"] = [int(ctx["ropes"][0]) + max(0, actual_len - int(ctx["kv_lens"][0]))]
            ctx["kv_lens"] = [actual_len]
        else:
            ctx["kv_lens"] = [kl + len(gen_ids) for kl in ctx["kv_lens"]]
            ctx["ropes"] = [r + len(gen_ids) for r in ctx["ropes"]]
        txt = pipeline.tokenizer.decode(gen_ids) if gen_ids else ""
        if tok_events:
            ttft_ms = max(0.0, total_ms - max(0.0, float(tok_events[0].elapsed_time(ev_after))))
            tpots = [round(max(0.0, float(tok_events[i - 1].elapsed_time(tok_events[i]))), 2) for i in range(1, len(tok_events))]
        else:
            ttft_ms, tpots = total_ms, []
        return txt, len(gen_ids), round(ttft_ms, 2), tpots

    nvml_poller: _GpuNvmlPoller | None = None
    try:
        _update_text(_new_ctx(), "Warmup.")
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    except Exception:
        pass
    try:
        nvml_poller = _GpuNvmlPoller(device, rank=rank, interval_s=0.075)
        nvml_poller.start()
        nvml_poller.reset()
    except Exception:
        nvml_poller = None
    ack_q.put({"op": "READY", "rank": rank, "status": "ok", "resolved_backend": "vllm_omni_pipeline",
               "requested_backend": backend, "peak_reserved_mib": round(_update_peak(), 2)})

    worker_oom_events = 0
    inbox = _PriorityWorkerInbox(cmd_q, release_q)

    def _handle_release_cmd(rcmd: dict[str, Any]) -> None:
        rsid, rcid = str(rcmd.get("session_id", "")), str(rcmd.get("cmd_id", ""))
        sessions_kv.pop(rsid, None)
        last_pil_by_sid.pop(rsid, None)
        ack_q.put({"cmd_id": rcid, "rank": rank, "status": "ok", "peak_reserved_mib": round(_update_peak(), 2), "worker_oom_events": worker_oom_events})

    def _drain_priority_releases() -> int:
        rels = inbox.drain_releases_nowait()
        for rcmd in rels:
            _handle_release_cmd(rcmd)
        return len(rels)

    try:
        while True:
            pending_rels, has_cmd, cmd = inbox.get_next()
            for rcmd in pending_rels:
                _handle_release_cmd(rcmd)
            if not has_cmd:
                continue
            if cmd is None or cmd.get("op") == "SHUTDOWN":
                break
            op, sid, cmd_id = str(cmd.get("op", "")), str(cmd.get("session_id", "")), str(cmd.get("cmd_id", ""))
            if op == "RELEASE":
                _handle_release_cmd(cmd)
                continue
            if op == "GET_STATS":
                stats_ack: dict[str, Any] = {
                    "cmd_id": cmd_id, "rank": rank, "status": "ok",
                    "peak_reserved_mib": round(_update_peak(), 2), "worker_oom_events": worker_oom_events,
                }
                if nvml_poller is not None:
                    try:
                        nvml_poller.sample_once()
                        snap = nvml_poller.snapshot_extended()
                        stats_ack.update({
                            "peak_nvml_used_mib": round(float(snap["peak_used_mib"]), 2),
                            "nvml_sm_util_mean_pct": round(float(snap["sm_util_mean_pct"]), 2),
                            "nvml_sm_util_samples": int(snap["sm_util_samples"]),
                            "nvml_mem_util_mean_pct": round(float(snap["mem_util_mean_pct"]), 2),
                            "nvml_mem_util_samples": int(snap["mem_util_samples"]),
                            "effective_hbm_util_mean_pct": round(float(snap["hbm_util_mean_pct"]), 2),
                            "effective_hbm_util_samples": int(snap["hbm_util_samples"]),
                            **nvml_poller.compute_apps_summary(),
                        })
                    except Exception:
                        pass
                ack_q.put(stats_ack)
                continue
            if op != "RUN_TURN":
                continue

            _drain_priority_releases()
            turn = cmd["turn"]
            plan, prompt = str(turn.get("modality_plan", "ar_only")), str(turn.get("prompt", ""))
            use_prev = bool(cmd.get("use_prev_image", turn.get("use_prev_image", False)))
            img_paths = list(cmd.get("image_paths", turn.get("image_paths") or []))
            enq_s, t_start = float(cmd.get("enqueue_s", time.perf_counter())), time.perf_counter()
            had_ctx = sid in sessions_kv
            ctx_snap = _snapshot_kv_ctx(sessions_kv[sid]) if had_ctx else None

            for attempt in range(3):
                try:
                    ctx = sessions_kv.setdefault(sid, _new_ctx())
                    want_vae = plan in ("dit_edit", "dit_t2i", "cot_then_dit")
                    for rel_p in img_paths:
                        _update_image(ctx, _load_pil(rel_p), update_vae=want_vae, update_vit=True)
                    if use_prev and sid in last_pil_by_sid:
                        _update_image(ctx, last_pil_by_sid[sid], update_vae=want_vae, update_vit=True)

                    if plan == "ar_only":
                        txt, n_tok, ttft_ms, tpots = _run_ar_decode(ctx, prompt, max(1, int(turn.get("max_ar_tokens", 32))), enq_s)
                        ack_q.put({
                            "cmd_id": cmd_id, "rank": rank, "status": "ok", "plan": plan, "text": txt, "tokens": n_tok,
                            "ttft_ms": ttft_ms, "tpots_ms": tpots, "wall_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                            "peak_reserved_mib": round(_update_peak(), 2), "worker_oom_retries": attempt, "worker_oom_events": worker_oom_events,
                        })
                    else:
                        cot_extra: dict[str, Any] = {}
                        dit_clock_start = enq_s
                        if plan == "cot_then_dit":
                            txt, n_tok, ttft_ms, tpots = _run_ar_decode(ctx, prompt, max(1, int(turn.get("max_ar_tokens", 48))), enq_s)
                            cot_extra = {"text": txt, "tokens": n_tok, "ttft_ms": ttft_ms, "tpots_ms": tpots}
                            dit_clock_start = time.perf_counter()
                        cfg_text_ctx = cfg_img_ctx = None
                        try:
                            cfg_text_ctx = deepcopy(ctx) if int(ctx["kv_lens"][0]) > 0 else None
                            if plan != "cot_then_dit":
                                _update_text(ctx, prompt)
                            cfg_img_ctx = _new_ctx()
                            _update_text(cfg_img_ctx, prompt)
                            h, w = int(turn.get("height", 512)), int(turn.get("width", 512))
                            sampling = OmniDiffusionSamplingParams(
                                height=h, width=w, num_inference_steps=max(1, int(turn.get("dit_steps", 20))), seed=int(turn.get("seed", 52)),
                                extra_args={"cfg_text_scale": 4.0, "cfg_img_scale": 1.5, "cfg_interval": [0.4, 1.0],
                                            "cfg_renorm_type": "global", "cfg_renorm_min": 0.0, "timestep_shift": 3.0},
                            )
                            sampling.past_key_values, sampling.kv_metadata = ctx["past_key_values"], {"ropes": ctx["ropes"], "image_shape": [h, w]}
                            if cfg_text_ctx is not None:
                                sampling.cfg_text_past_key_values = cfg_text_ctx["past_key_values"]
                                sampling.cfg_text_kv_metadata = {"ropes": cfg_text_ctx["ropes"], "image_shape": [h, w]}
                            sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
                            sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [h, w]}
                            with torch.inference_mode():
                                out = pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling)
                            torch.cuda.synchronize(device)
                            last_pil_by_sid[sid] = out.output["payload"]["image"]
                        finally:
                            cfg_text_ctx = cfg_img_ctx = None
                        t_end = time.perf_counter()
                        ack_q.put({
                            "cmd_id": cmd_id, "rank": rank, "status": "ok", "plan": plan,
                            "dit_ms": round((t_end - dit_clock_start) * 1000.0, 2),
                            "wall_ms": round((t_end - t_start) * 1000.0, 2),
                            "peak_reserved_mib": round(_update_peak(), 2), "worker_oom_retries": attempt,
                            "worker_oom_events": worker_oom_events, **cot_extra,
                        })
                    break
                except BaseException as exc:
                    is_oom = _is_oom_exc(exc)
                    err_msg = f"{type(exc).__name__}: {exc}"[:300]
                    if exc.__traceback__ is not None:
                        try:
                            traceback.clear_frames(exc.__traceback__)
                        except Exception:
                            pass
                    if is_oom:
                        worker_oom_events += 1
                        if attempt < 2:
                            if had_ctx and ctx_snap is not None and sid in sessions_kv:
                                _restore_kv_ctx_snapshot(sessions_kv[sid], ctx_snap)
                            else:
                                sessions_kv.pop(sid, None)
                            _drain_priority_releases()
                            gc.collect()
                            torch.cuda.empty_cache()
                            continue
                    sessions_kv.pop(sid, None)
                    last_pil_by_sid.pop(sid, None)
                    _drain_priority_releases()
                    gc.collect()
                    torch.cuda.empty_cache()
                    ack_q.put({
                        "cmd_id": cmd_id, "rank": rank, "status": "oom" if is_oom else "error", "error": err_msg,
                        "peak_reserved_mib": round(_update_peak(), 2), "worker_oom_retries": attempt, "worker_oom_events": worker_oom_events,
                    })
                    break
    finally:
        if nvml_poller is not None:
            try:
                nvml_poller.stop()
            except Exception:
                pass


class _SessionStats:
    """Shared per-session turn/metric accumulator for both live workers and deterministic mock runs."""

    def __init__(self) -> None:
        self.ar_ttfts: list[float] = []
        self.ar_tpots: list[float] = []
        self.ar_turn_tpots: list[list[float]] = []
        self.ar_has_img: list[bool] = []
        self.ar_num_imgs: list[int] = []
        self.ar_img_res: list[int] = []
        self.dit_turns: list[float] = []
        self.dit_heights: list[int] = []
        self.dit_steps: list[int] = []
        self.turn_records: list[dict[str, Any]] = []
        self.last_generated_res: int = 0

    def record_ok_turn(
        self,
        ti: int,
        turn: Any,
        *,
        has_img: bool,
        n_imgs: int,
        img_res: int,
        ar_ttft_ms: float | None = None,
        ar_tpots: list[float] | None = None,
        dit_ms: float | None = None,
        queue_ms: float | None = None,
    ) -> None:
        plan = str(turn.modality_plan)
        rec: dict[str, Any] = {
            "turn_idx": ti, "modality_plan": plan, "status": "ok",
            "has_image": has_img, "num_images": n_imgs, "image_res": img_res,
        }
        if queue_ms is not None:
            rec["queue_ms"] = round(queue_ms, 2)
        if plan in ("ar_only", "cot_then_dit"):
            ttft_v, tp = float(ar_ttft_ms or 0.0), [float(x) for x in (ar_tpots or ())]
            self.ar_ttfts.append(ttft_v)
            self.ar_tpots.extend(tp)
            self.ar_turn_tpots.append(tp)
            self.ar_has_img.append(has_img)
            self.ar_num_imgs.append(n_imgs)
            self.ar_img_res.append(img_res)
            rec.update({
                "ar_ttft_ms": round(ttft_v, 2),
                "ar_tpot_p95_ms": round(_percentile(tp, 95.0), 2) if tp else (0.0 if queue_ms is not None else None),
                "ar_tpot_mean_ms": round(sum(tp) / float(len(tp)), 2) if tp else (0.0 if queue_ms is not None else None),
                "ar_tpot_strict_max_ms": round(max(tp), 2) if tp else (0.0 if queue_ms is not None else None),
            })
        else:
            rec["ar_ttft_ms"] = None
            if queue_ms is not None:
                rec["ar_tpot_p95_ms"] = rec["ar_tpot_mean_ms"] = None

        if plan == "ar_only":
            rec["dit_ms"], rec["height"] = None, 0
        else:
            dv, h, st_n = float(dit_ms or 0.0), int(turn.height), int(turn.dit_steps)
            self.dit_turns.append(dv)
            self.dit_heights.append(h)
            self.dit_steps.append(st_n)
            self.last_generated_res = max(h, int(turn.width))
            rec.update({"dit_ms": round(dv, 2), "height": h, "dit_steps": st_n})
        self.turn_records.append(rec)

    def build_outcome(
        self, lib: Any, policy_obj: dict[str, Any], sess: InterleavedSession, *,
        status: str, e2e_ms: float, think_ms: float, completed_offset_s: float, oom_retries: int = 0, error: str = "",
    ) -> dict[str, Any]:
        slo = control_rpc(
            "ctrl.evaluate_session_slos",
            {
                "policy": policy_obj,
                "req": {
                    "ar_ttfts_ms": self.ar_ttfts, "ar_tpots_ms": self.ar_tpots, "ar_turn_tpots_ms": self.ar_turn_tpots,
                    "dit_turns_ms": self.dit_turns, "dit_turn_heights": self.dit_heights, "dit_turn_steps": self.dit_steps,
                    "ar_turn_has_image": self.ar_has_img, "ar_turn_num_images": self.ar_num_imgs,
                    "ar_turn_image_res": self.ar_img_res, "turn_records": self.turn_records,
                },
            },
            lib=lib,
        )
        ok = status == "ok"
        return asdict(SessionOutcome(
            session_id=sess.session_id, quadrant=sess.quadrant, status=status, e2e_ms=round(e2e_ms, 2),
            ar_ttfts_ms=self.ar_ttfts, ar_tpots_ms=self.ar_tpots, dit_turns_ms=[round(x, 2) for x in self.dit_turns],
            dit_turn_heights=self.dit_heights, dit_turn_steps=self.dit_steps,
            ar_slo_met=bool(slo["ar_slo_met"]) if ok else False, dit_slo_met=bool(slo["dit_slo_met"]) if ok else False,
            joint_slo_met=bool(slo["joint_slo_met"]) if ok else False, oom_retries=int(oom_retries), error=error,
            arrival_offset_s=float(sess.arrival_offset_s), phase_label=str(getattr(sess, "phase_label", "") or ""),
            think_time_ms=round(think_ms, 2), active_jct_ms=round(max(0.0, e2e_ms - think_ms), 2),
            ar_turn_tpots_ms=self.ar_turn_tpots,
            ar_slo_p95_tpot_met=bool(slo["ar_slo_p95_tpot_met"]) if ok else False,
            ar_slo_mean_tpot_met=bool(slo["ar_slo_mean_tpot_met"]) if ok else False,
            ar_slo_strict_max_tpot_met=bool(slo["ar_slo_strict_max_tpot_met"]) if ok else False,
            turn_records=slo.get("turn_records", self.turn_records),
            planned_turns=len(sess.turns),
            planned_ar_turns=sum(t.modality_plan in ("ar_only", "cot_then_dit") for t in sess.turns),
            planned_dit_turns=sum(t.modality_plan != "ar_only" for t in sess.turns),
            completed_offset_s=round(completed_offset_s, 3),
            ar_turn_has_image=self.ar_has_img, ar_turn_num_images=self.ar_num_imgs, ar_turn_image_res=self.ar_img_res,
        ))


def _compute_turn_image_metadata(
    sess_turns: list[Any], turn_idx: int, *, last_generated_res: int, bench_root: Path, img_res_cache: dict[str, int]
) -> tuple[bool, list[str], bool, int, int]:
    turn = sess_turns[turn_idx]
    plan = str(turn.modality_plan)
    has_prior_dit = any(str(t.modality_plan) != "ar_only" for t in sess_turns[:turn_idx])
    turn_use_prev = (turn_idx > 0) and (bool(turn.use_prev_image) or (plan == "dit_edit" and has_prior_dit))
    eff_prep = [] if (plan == "dit_edit" and turn_idx > 0 and turn_use_prev) else list(turn.image_paths)
    eff_turn = list(turn.image_paths) if plan in ("ar_only", "cot_then_dit") else eff_prep
    n_imgs = len(eff_turn) + (1 if turn_use_prev else 0)
    img_res = 0
    if n_imgs > 0:
        fb = max(int(turn.height), int(turn.width), 512)
        cands = ([last_generated_res if last_generated_res > 0 else fb] if turn_use_prev else []) + [
            _probe_image_max_edge(rp, bench_root, img_res_cache, fallback=fb) for rp in eff_turn
        ]
        img_res = max(cands) if cands else fb
    return turn_use_prev, eff_prep, n_imgs > 0, n_imgs, img_res


def _run_mock_suite(
    suite: WorkloadSuite, *, lib: Any, policy_obj: dict[str, Any], bench_root: Path, num_gpus: int,
    think_range: tuple[float, float], think_dist: str, think_median_s: float, think_sigma: float,
) -> tuple[list[dict[str, Any]], float, float]:
    gpu_busy_ms = [0.0 for _ in range(num_gpus)]
    outcomes: list[dict[str, Any]] = []
    img_res_cache: dict[str, int] = {}
    for sess in sorted(suite.sessions, key=lambda s: float(s.arrival_offset_s)):
        rank = min(range(num_gpus), key=lambda g: (gpu_busy_ms[g], g))
        cur_ms = sess_start_ms = float(sess.arrival_offset_s) * 1000.0
        st, think_ms = _SessionStats(), 0.0
        for ti, turn in enumerate(sess.turns):
            if ti > 0:
                tk_ms = _sample_think_s(sess.session_id, ti, think_range[0], think_range[1], think_dist, think_median_s, think_sigma) * 1000.0
                think_ms += tk_ms
                cur_ms += tk_ms
            start_ms = max(cur_ms, gpu_busy_ms[rank])
            queue_ms = start_ms - cur_ms
            _, _, has_img, n_imgs, img_res = _compute_turn_image_metadata(
                sess.turns, ti, last_generated_res=st.last_generated_res, bench_root=bench_root, img_res_cache=img_res_cache
            )
            step_ms, prefill_ms = 51.0, (85.0 if has_img else 25.0)
            dit_exec = 9200.0 if max(int(turn.height), int(turn.width)) >= 1024 else 4500.0
            if turn.modality_plan == "ar_only":
                n_tok = max(1, int(turn.max_ar_tokens))
                exec_ms = prefill_ms + n_tok * step_ms
                st.record_ok_turn(ti, turn, has_img=has_img, n_imgs=n_imgs, img_res=img_res,
                                  ar_ttft_ms=round(queue_ms + prefill_ms + step_ms, 2),
                                  ar_tpots=[step_ms] * max(0, n_tok - 1), queue_ms=queue_ms)
            elif turn.modality_plan == "cot_then_dit":
                n_tok = max(1, int(turn.max_ar_tokens))
                exec_ms = prefill_ms + n_tok * step_ms + dit_exec
                st.record_ok_turn(ti, turn, has_img=has_img, n_imgs=n_imgs, img_res=img_res,
                                  ar_ttft_ms=round(queue_ms + prefill_ms + step_ms, 2),
                                  ar_tpots=[step_ms] * max(0, n_tok - 1), dit_ms=round(dit_exec, 2), queue_ms=queue_ms)
            else:
                exec_ms = dit_exec
                st.record_ok_turn(ti, turn, has_img=has_img, n_imgs=n_imgs, img_res=img_res,
                                  dit_ms=round(queue_ms + exec_ms, 2), queue_ms=queue_ms)
            gpu_busy_ms[rank] = cur_ms = start_ms + exec_ms
        outcomes.append(st.build_outcome(lib, policy_obj, sess, status="ok", e2e_ms=cur_ms - sess_start_ms,
                                         think_ms=think_ms, completed_offset_s=cur_ms / 1000.0))
    return outcomes, max(0.001, (max(gpu_busy_ms) if gpu_busy_ms else 1.0) / 1000.0), 31200.0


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
    scaled_suite = _build_aligned_suite(
        WorkloadSuite.load_json(suite_path), bench_root=bench_root, offered_qps=offered_qps,
        arrival_duration_s=arrival_duration_s, warmup_s=warmup_s, steady_s=steady_s, cooldown_s=cooldown_s,
        min_sessions=min_sessions, min_steady_sessions=min_steady_sessions, arrival_seed=seed,
    )
    eff_steady_s = effective_steady_window_s(scaled_suite)
    policy = EnginePolicyConfig.from_preset(
        "monolithic_dp", num_gpus=num_gpus, inter_turn_think_s_range=think_range, think_time_dist=think_dist,
        think_time_median_s=float(think_median_s), think_time_sigma=float(think_sigma),
        ar_tpot_slo_mode="turn_p95", steady_window_mode="time", warmup_window_s=float(scaled_suite.warmup_s),
        steady_window_s=float(eff_steady_s), cooldown_s=float(scaled_suite.cooldown_s),
    )
    eff_backend = "mock" if backend == "mock" else "vllm_omni_pipeline"
    policy_name = f"vanilla_vllm_omni_{eff_backend}"

    if dry_run:
        plan = {
            "status": "dry_run_ok", "policy_name": policy_name, "backend": eff_backend, "num_gpus": int(num_gpus),
            "suite_name": scaled_suite.name, "suite_path": str(suite_path), "model_dir": str(model_dir),
            "bench_root": str(bench_root), "offered_qps": float(offered_qps), "think_range_s": list(think_range),
            "think_dist": str(think_dist), "think_median_s": float(think_median_s), "think_sigma": float(think_sigma),
            "num_sessions": len(scaled_suite.sessions), "total_turns": sum(len(s.turns) for s in scaled_suite.sessions),
            "arrival_span_s": round(max((float(s.arrival_offset_s) for s in scaled_suite.sessions), default=0.0), 3),
            "morphserve_hooks_enabled": False, "symmetric_vit_fix_enabled": True,
        }
        if output_path is not None:
            write_json_report(output_path, plan)
        return plan

    lib = get_core_lib()
    policy_dict = {**policy.to_dict(), "policy_name": policy_name, "gpu_queue_mode": "fcfs"}
    peak_by_rank, oom_by_rank = [0.0] * num_gpus, [0] * num_gpus
    raw_worker_stats: list[dict[str, Any]] = []

    if eff_backend == "mock":
        outcomes, wall_s, peak_mib = _run_mock_suite(
            scaled_suite, lib=lib, policy_obj=policy_dict, bench_root=bench_root, num_gpus=num_gpus,
            think_range=think_range, think_dist=think_dist, think_median_s=think_median_s, think_sigma=think_sigma,
        )
        peak_by_rank = [float(peak_mib)] * num_gpus
    else:
        ctx_mp = mp.get_context("spawn")
        cmd_qs = [ctx_mp.Queue() for _ in range(num_gpus)]
        release_qs = [ctx_mp.Queue() for _ in range(num_gpus)]
        ack_q = ctx_mp.Queue()
        procs = [
            ctx_mp.Process(
                target=_stock_vllm_omni_worker_main,
                args=(r, str(model_dir), str(bench_root), eff_backend, cmd_qs[r], ack_q, release_qs[r]),
                daemon=True,
            )
            for r in range(num_gpus)
        ]
        for p in procs:
            p.start()
        raw_to = os.environ.get("MORPHSERVE_WORKER_INIT_TIMEOUT_S", "").strip()
        try:
            init_timeout_s = max(60.0, float(raw_to)) if raw_to else 900.0
        except ValueError:
            init_timeout_s = 900.0
        try:
            for _ in range(num_gpus):
                msg = ack_q.get(timeout=init_timeout_s)
                if msg.get("status") != "ok":
                    raise RuntimeError(f"vanilla vLLM-Omni worker {msg.get('rank')} failed init: {msg.get('error')}")
                rk = int(msg.get("rank", 0))
                if 0 <= rk < num_gpus:
                    peak_by_rank[rk] = max(peak_by_rank[rk], float(msg.get("peak_reserved_mib", 0.0)))
        except BaseException:
            for q_c in cmd_qs:
                try:
                    q_c.put(None)
                except Exception:
                    pass
            for q_r in release_qs:
                try:
                    q_r.put(None)
                except Exception:
                    pass
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=2.0)
            raise

        pending: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        waiter_lock, rank_lock, img_lock = threading.Lock(), threading.Lock(), threading.Lock()
        stop_router = threading.Event()
        inflight, img_res_cache, cmd_seq = [0] * num_gpus, {}, 0

        def _ack_pump() -> None:
            while not stop_router.is_set():
                try:
                    ack = ack_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                rk = int(ack.get("rank", 0))
                if 0 <= rk < num_gpus:
                    peak_by_rank[rk] = max(peak_by_rank[rk], float(ack.get("peak_reserved_mib", 0.0)))
                    if "worker_oom_events" in ack:
                        oom_by_rank[rk] = max(oom_by_rank[rk], int(ack["worker_oom_events"]))
                with waiter_lock:
                    entry = pending.pop(str(ack.get("cmd_id", "")), None)
                if entry is not None:
                    entry[1].update(ack)
                    entry[0].set()

        threading.Thread(target=_ack_pump, daemon=True).start()
        run_t0 = time.perf_counter()

        def _send_and_wait(rank: int, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal cmd_seq
            with waiter_lock:
                cmd_seq += 1
                cid, ev, box = f"vo_{cmd_seq}", threading.Event(), {}
                pending[cid] = (ev, box)
            target_q = release_qs[rank] if payload.get("op") == "RELEASE" else cmd_qs[rank]
            target_q.put(dict(payload, cmd_id=cid))
            ev.wait()
            return box

        def _pick_rank(exclude: int | None = None) -> int:
            with rank_lock:
                cands = [g for g in range(num_gpus) if g != exclude] if (exclude is not None and num_gpus > 1) else list(range(num_gpus))
                chosen = min(cands, key=lambda g: (inflight[g], g))
                inflight[chosen] += 1
                return chosen

        def _run_one_session(sess: InterleavedSession) -> dict[str, Any]:
            scheduled_t0 = run_t0 + float(sess.arrival_offset_s)
            if (delay := scheduled_t0 - time.perf_counter()) > 0.0:
                time.sleep(delay)
            rank, ctx_sid, oom_retries = _pick_rank(), sess.session_id, 0
            st, think_ms, status, err_txt, prev_end = _SessionStats(), 0.0, "ok", "", scheduled_t0
            try:
                for ti, turn in enumerate(sess.turns):
                    if ti == 0:
                        enq_s = scheduled_t0
                    else:
                        tk_s = _sample_think_s(sess.session_id, ti, think_range[0], think_range[1], think_dist, think_median_s, think_sigma)
                        enq_s = prev_end + max(0.0, tk_s)
                        if tk_s > 0.0:
                            if (sd := enq_s - time.perf_counter()) > 0.0:
                                time.sleep(sd)
                            think_ms += tk_s * 1000.0
                    with img_lock:
                        use_prev, eff_prep, has_img, n_imgs, img_res = _compute_turn_image_metadata(
                            sess.turns, ti, last_generated_res=st.last_generated_res, bench_root=bench_root, img_res_cache=img_res_cache
                        )
                    while True:
                        ack = _send_and_wait(rank, {
                            "op": "RUN_TURN", "session_id": ctx_sid, "enqueue_s": enq_s,
                            "use_prev_image": use_prev, "image_paths": eff_prep, "turn": asdict(turn),
                        })
                        if ack.get("status") == "oom" and ti == 0 and oom_retries < 1:
                            _send_and_wait(rank, {"op": "RELEASE", "session_id": ctx_sid})
                            failed = rank
                            with rank_lock:
                                inflight[failed] = max(0, inflight[failed] - 1)
                            time.sleep(0.05)
                            rank = _pick_rank(exclude=failed)
                            oom_retries += 1
                            ctx_sid = f"{sess.session_id}__r{oom_retries}"
                            continue
                        break
                    prev_end = time.perf_counter()
                    if ack.get("status") != "ok":
                        status, err_txt = str(ack.get("status", "error")), str(ack.get("error", ""))
                        st.turn_records.append({
                            "turn_idx": ti, "modality_plan": turn.modality_plan, "status": status,
                            "has_image": has_img, "num_images": n_imgs, "image_res": img_res,
                        })
                        break
                    st.record_ok_turn(
                        ti, turn, has_img=has_img, n_imgs=n_imgs, img_res=img_res,
                        ar_ttft_ms=float(ack.get("ttft_ms", 0.0)) if turn.modality_plan in ("ar_only", "cot_then_dit") else None,
                        ar_tpots=list(ack.get("tpots_ms") or []),
                        dit_ms=float(ack.get("dit_ms", 0.0)) if turn.modality_plan != "ar_only" else None,
                    )
            finally:
                _send_and_wait(rank, {"op": "RELEASE", "session_id": ctx_sid})
                with rank_lock:
                    inflight[rank] = max(0, inflight[rank] - 1)
            t1 = time.perf_counter()
            return st.build_outcome(
                lib, policy_dict, sess, status=status, e2e_ms=max(0.0, (t1 - scheduled_t0) * 1000.0),
                think_ms=think_ms, completed_offset_s=max(0.0, t1 - run_t0), oom_retries=oom_retries, error=err_txt,
            )

        try:
            with ThreadPoolExecutor(max_workers=max(len(scaled_suite.sessions), num_gpus * 4, 16)) as pool:
                outcomes = [f.result() for f in [pool.submit(_run_one_session, s) for s in scaled_suite.sessions]]
            wall_s = max(0.001, time.perf_counter() - run_t0)
            for r in range(num_gpus):
                try:
                    raw_worker_stats.append(_send_and_wait(r, {"op": "GET_STATS"}))
                except Exception:
                    raw_worker_stats.append({"rank": r})
        finally:
            stop_router.set()
            for q_c in cmd_qs:
                q_c.put(None)
            for q_r in release_qs:
                q_r.put(None)
            for p in procs:
                p.join(timeout=30.0)
                if p.is_alive():
                    p.terminate()

    util_keys = (
        ("nvml_sm_util_mean_pct", "nvml_sm_util_samples"),
        ("nvml_mem_util_mean_pct", "nvml_mem_util_samples"),
        ("effective_hbm_util_mean_pct", "effective_hbm_util_samples"),
    )
    util_samples: dict[str, list[float]] = {k: [] for k, _ in util_keys}
    nvml_apps_by_rank: dict[str, Any] = {}
    peak_nvml_by_rank: dict[str, float] = {}
    max_stray_pids, max_stray_mib = 0, 0.0
    worker_stats: list[dict[str, Any]] = []
    for r in range(num_gpus):
        st_d: dict[str, Any] = {
            "rank": r, "peak_reserved_mib": float(peak_by_rank[r]), "peak_pytorch_reserved_mib": float(peak_by_rank[r]),
            "vmm_physical_pool_mib": 0.0,
            "oom_count": int(oom_by_rank[r]) if eff_backend != "mock" else (sum(o.get("status") == "oom" for o in outcomes) if r == 0 else 0),
        }
        if r < len(raw_worker_stats) and isinstance(raw_worker_stats[r], dict):
            raw_r = raw_worker_stats[r]
            if isinstance(raw_r.get("peak_nvml_used_mib"), (int, float)):
                pk_nvml = round(float(raw_r["peak_nvml_used_mib"]), 2)
                st_d["peak_nvml_used_mib"] = pk_nvml
                peak_nvml_by_rank[str(r)] = pk_nvml
            if "nvml_compute_apps" in raw_r:
                sc = int(raw_r.get("nvml_stray_pid_count", 0) or 0)
                sm = round(float(raw_r.get("nvml_stray_used_mib", 0.0) or 0.0), 2)
                max_stray_pids, max_stray_mib = max(max_stray_pids, sc), max(max_stray_mib, sm)
                nvml_apps_by_rank[str(r)] = {
                    "worker_pid": int(raw_r.get("worker_pid", 0) or 0),
                    "device": str(raw_r.get("nvml_device_selector", "")),
                    "pid_match_mode": str(raw_r.get("nvml_pid_match_mode", "")),
                    "apps": list(raw_r.get("nvml_compute_apps") or ()),
                    "stray_pid_count": sc, "stray_used_mib": sm,
                }
            for mean_k, cnt_k in util_keys:
                val = raw_r.get(mean_k)
                if isinstance(val, (int, float)) and int(raw_r.get(cnt_k, 1 if float(val) > 0.0 else 0)) > 0:
                    fval = round(float(val), 2)
                    st_d[mean_k] = fval
                    util_samples[mean_k].append(fval)
        worker_stats.append(st_d)

    cluster_utils = {k: (round(sum(vs) / float(len(vs)), 2) if vs else None) for k, vs in util_samples.items()}
    agg = control_rpc(
        "ctrl.aggregate_report",
        {"policy": policy_dict, "suite_name": str(scaled_suite.name), "offered_qps": float(offered_qps),
         "wall_seconds": float(wall_s), "host_shmem_delta_gib": 0.0, "outcomes": outcomes, "worker_stats": worker_stats},
        lib=lib,
    )
    for k, v in cluster_utils.items():
        if k not in agg or (agg.get(k) is None and v is not None):
            agg[k] = v
    if nvml_apps_by_rank:
        agg.update(
            nvml_compute_apps_by_rank=nvml_apps_by_rank,
            nvml_max_stray_pid_count=max_stray_pids,
            nvml_max_stray_used_mib=round(max_stray_mib, 2),
        )
    if peak_nvml_by_rank:
        agg["peak_nvml_by_rank_mib"] = peak_nvml_by_rank
    all_offsets = [float(s.arrival_offset_s) for s in scaled_suite.sessions]
    ws_s = max(0.0, float(agg.get("steady_window_start_s", scaled_suite.warmup_s)))
    we_s = float(agg.get("steady_window_end_s", ws_s + effective_steady_window_s(scaled_suite)))
    steady_offsets = [t for t in all_offsets if (ws_s - 1e-9) <= t <= (we_s + 1e-9)] if we_s > ws_s + 1e-6 else list(all_offsets)
    agg.update({
        "backend": eff_backend, "morphserve_hooks_enabled": False, "symmetric_vit_fix_enabled": True,
        "think_range_s": list(think_range), "think_dist": str(think_dist),
        "think_median_s": float(think_median_s), "think_sigma": float(think_sigma),
        "actual_arrival_cv": round(compute_arrival_cv(all_offsets), 4),
        "steady_arrival_cv": round(compute_arrival_cv(steady_offsets), 4),
        "status": "ok",
    })
    if output_path is not None:
        write_json_report(output_path, agg)
    return agg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Vanilla upstream vLLM-Omni 8-GPU end-to-end Interleaved-Bench v2 driver")
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--offered-qps", type=float, default=0.6)
    ap.add_argument("--backend", choices=("vllm_omni_pipeline", "vllm_omni_omni", "mock"), default="vllm_omni_pipeline")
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
        suite_path=args.suite, model_dir=args.model_dir, bench_root=args.bench_root, output_path=args.output,
        num_gpus=args.num_gpus, offered_qps=args.offered_qps, backend=args.backend,
        think_range=(args.think_min_s, args.think_max_s), think_dist=args.think_dist,
        think_median_s=args.think_median_s, think_sigma=args.think_sigma,
        arrival_duration_s=args.arrival_duration_s, warmup_s=args.warmup_s, steady_s=args.steady_s,
        cooldown_s=args.cooldown_s, min_sessions=args.min_sessions, min_steady_sessions=args.min_steady_sessions,
        seed=args.seed, dry_run=args.dry_run,
    )
    print(json.dumps({k: rep.get(k) for k in (
        "status", "policy_name", "num_gpus", "offered_qps", "completed_sessions", "oom_sessions",
        "steady_turn_slo_attainment_pct", "steady_turn_goodput_tps", "joint_slo_attainment_pct",
    )}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
