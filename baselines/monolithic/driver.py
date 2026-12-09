"""Faithful standalone monolithic architectural baselines (Decisions 6 & 8).

Implements 4 strictly isolated baselines with ZERO Crossfade optimizations:
- `mono_dp`: vanilla N×1-GPU data-parallel colocation, stock `NaiveCache`, strict FCFS, non-preemptive.
- `mono_kvswap`: `mono_dp` + pure PyTorch pinned-CPU KV swap (`CpuKvSwapManager`: proactive think-time
  offload + watermark/pre-OOM LRU eviction, `torch.cuda.empty_cache()`, ZERO `cuMemMap`/VMM).
- `naive_offload`: `diffusers`-style synchronous CPU weight offloading (private CPU copy per worker,
  synchronous `.to(device)` before DiT and `.to("cpu")` + `empty_cache()` after DiT, zero NUMA/VMM).
- `graceful_adm`: `mono_dp` + pre-admission HBM headroom check rejecting arriving sessions cleanly
  (`status="rejected"`) instead of crashing with CUDA OOM.
"""

from __future__ import annotations

import asyncio
import gc
import os
from pathlib import Path
import queue
import time
import traceback
from typing import Any, Callable

from crossfade.protocol import SessionResult, SessionSpec, TurnMetrics
from crossfade.telemetry import GpuNvmlPoller, is_oom_exception
from eval.metrics import OperatorSloProfile, RunReport
from eval.workloads import WorkloadSuite

from ..common.cluster_harness import (
    MIB,
    BaselineRpcPool,
    BaselineRunConfig,
    apply_pytorch_memory_quota,
    build_baseline_report,
    make_think_time_fn,
    query_gpu_free_bytes,
)
from ..common.kv_cpu_swap import CpuKvSwapManager
from ..common.vanilla_models import (
    NaivePyTorchCpuOffloader,
    VanillaBagelExecutor,
    VanillaInternVluExecutor,
    VanillaSessionCtx,
    load_vanilla_bagel,
    load_vanilla_internvlu,
)


def _monolithic_worker_main(rank: int, cmd_q: Any, ack_q: Any, kw: dict[str, Any]) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    mode = str(kw["mode"])
    model_family = str(kw["model_family"])
    model_dir = Path(kw["model_dir"])
    bench_root = Path(kw["bench_root"])
    vendor_dir = Path(kw["vendor_dir"]) if kw.get("vendor_dir") else None
    quota_mib = kw.get("gpu_memory_quota_mib")
    pipeline_factory: Callable[[int], Any] | None = kw.get("pipeline_factory")
    watermark_mib = float(kw.get("watermark_free_mib", 4096.0))

    poller: GpuNvmlPoller | None = None
    try:
        try:
            import torch
        except ImportError:
            torch = None  # type: ignore[assignment]

        has_cuda = bool(torch is not None and torch.cuda.is_available() and model_family != "synthetic")
        dev_idx = 0
        device: Any = torch.device(f"cuda:{dev_idx}") if has_cuda else (torch.device("cpu") if torch is not None else "cpu")
        if has_cuda:
            torch.cuda.set_device(device)
        reserve_mib = 512.0 if model_family == "internvl_u" else 1280.0
        quota_bytes = apply_pytorch_memory_quota(dev_idx, quota_mib, reserve_mib=reserve_mib) if has_cuda else 0

        if pipeline_factory is not None:
            pipe = pipeline_factory(rank)
        elif model_family == "internvl_u":
            pipe = load_vanilla_internvlu(
                model_dir,
                vendor_dir=vendor_dir,
                device_index=dev_idx,
                load_vlm_on_gpu=True,
                load_dit_on_gpu=(mode != "naive_offload"),
                load_vae_on_gpu=True,
            )
        else:
            pipe = load_vanilla_bagel(model_dir, device_index=dev_idx)

        executor: Any = (
            VanillaInternVluExecutor(pipe, device=device)
            if model_family == "internvl_u"
            else VanillaBagelExecutor(pipe, bench_root=bench_root, device=device)
        )

        # Pure PyTorch synchronous CPU offloader for `naive_offload`.
        dit_offloader: NaivePyTorchCpuOffloader | None = None
        vlm_offloader: NaivePyTorchCpuOffloader | None = None
        if mode == "naive_offload" and executor.is_real:
            if model_family == "internvl_u":
                dit_offloader = NaivePyTorchCpuOffloader([getattr(pipe, "generation_decoder", None)], device=device)
                if quota_mib is not None and float(quota_mib) <= 16384.0:
                    vlm_offloader = NaivePyTorchCpuOffloader([getattr(pipe, "vlm", None)], device=device)
            else:
                llm = getattr(getattr(pipe, "bagel", None), "language_model", None)
                layers = list(getattr(getattr(llm, "model", llm), "layers", None) or ())
                dit_offloader = NaivePyTorchCpuOffloader(
                    layers, device=device, param_filter=lambda n: "moe_gen" in n
                )

        swapper = CpuKvSwapManager(
            device=device,
            enabled=(mode == "mono_kvswap" and model_family != "internvl_u"),
            watermark_free_mib=watermark_mib,
        )

        sessions: dict[str, VanillaSessionCtx] = {}

        def _get_sess(cid: str) -> VanillaSessionCtx:
            s = sessions.get(cid)
            if s is None:
                s = executor.new_session()
                sessions[cid] = s
                swapper.register(cid, s)
            return s

        if has_cuda:
            poller = GpuNvmlPoller(device=dev_idx, rank=rank)
            poller.start()
            torch.cuda.reset_peak_memory_stats(device)

        ack_q.put({
            "op": "READY",
            "rank": rank,
            "free_bytes": query_gpu_free_bytes(dev_idx, quota_bytes=quota_bytes),
            "offload_bytes": (dit_offloader.total_bytes if dit_offloader else 0)
            + (vlm_offloader.total_bytes if vlm_offloader else 0),
        })

        while True:
            msg = cmd_q.get()
            if msg is None:
                continue
            op = str(msg.get("op", ""))
            cid = str(msg.get("cmd_id", ""))
            if op == "SHUTDOWN":
                break
            if op == "RELEASE_CTX":
                ctx_id = str(msg.get("ctx_id", ""))
                sessions.pop(ctx_id, None)
                swapper.unregister(ctx_id)
                if msg.get("expect_ack", False):
                    ack_q.put({"cmd_id": cid, "rank": rank, "status": "ok"})
                continue
            if op == "MARK_THINKING":
                ctx_id = str(msg.get("ctx_id", ""))
                swapper.swap_out(ctx_id)
                continue
            if op == "CHECK_ADMISSION":
                req_bytes = int(msg.get("required_bytes", 1536 * MIB))
                free_b = query_gpu_free_bytes(dev_idx, quota_bytes=quota_bytes)
                ack_q.put({
                    "cmd_id": cid,
                    "rank": rank,
                    "status": "ok",
                    "admitted": bool(free_b >= req_bytes),
                    "free_bytes": free_b,
                })
                continue
            if op == "GET_STATS":
                nv = poller.snapshot() if poller is not None else {"peak_used_mib": 0.0}
                peak_pt = round(torch.cuda.max_memory_reserved(device) / MIB, 2) if has_cuda else 0.0
                ack_q.put({
                    "cmd_id": cid,
                    "rank": rank,
                    "status": "ok",
                    "peak_reserved_mib": peak_pt,
                    "peak_nvml_mib": float(nv["peak_used_mib"]),
                    "vmm_pool_mib": 0.0,
                    "cpu_kv_swap_outs": swapper.swap_out_count,
                    "cpu_kv_swap_ins": swapper.swap_in_count,
                    "naive_offload_swaps": dit_offloader.swap_in_calls if dit_offloader else 0,
                    "naive_offload_host_mib": round(
                        ((dit_offloader.total_bytes if dit_offloader else 0)
                         + (vlm_offloader.total_bytes if vlm_offloader else 0)) / MIB,
                        2,
                    ),
                })
                continue

            ctx_id = str(msg.get("ctx_id", ""))
            if op == "RUN_AR":
                try:
                    sess = _get_sess(ctx_id)
                    swapper.pin(ctx_id)
                    try:
                        swapper.check_watermark_and_reclaim(exclude_ctx_id=ctx_id, quota_bytes=quota_bytes)
                        swapper.swap_in(ctx_id)
                        h2d_ms = 0.0
                        if vlm_offloader is not None:
                            if dit_offloader is not None:
                                dit_offloader.swap_out_sync()
                            h2d_ms = vlm_offloader.swap_in_sync()
                        res = executor.run_ar(
                            sess,
                            prompt=str(msg.get("prompt", "")),
                            image_paths=tuple(msg.get("image_paths") or ()),
                            use_prev_image=bool(msg.get("use_prev_image", False)),
                            max_tokens=int(msg.get("max_ar_tokens", 48)),
                            prepare_for_dit=bool(msg.get("prepare_for_dit", False))
                            if model_family == "internvl_u"
                            else False,
                        )
                        if h2d_ms > 0.0:
                            res["h2d_weight_ms"] = h2d_ms
                        if vlm_offloader is not None:
                            vlm_offloader.swap_out_sync()
                    finally:
                        swapper.unpin(ctx_id)
                    res["free_bytes"] = query_gpu_free_bytes(dev_idx, quota_bytes=quota_bytes)
                    ack_q.put({"cmd_id": cid, "rank": rank, **res})
                except Exception as exc:
                    if is_oom_exception(exc):
                        swapper.reclaim_lru(2048 * MIB, exclude_ctx_id=ctx_id)
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
                    ack_q.put({
                        "cmd_id": cid,
                        "rank": rank,
                        "status": "oom" if is_oom_exception(exc) else "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                continue

            if op == "RUN_DIT":
                try:
                    sess = _get_sess(ctx_id)
                    swapper.pin(ctx_id)
                    try:
                        swapper.check_watermark_and_reclaim(exclude_ctx_id=ctx_id, quota_bytes=quota_bytes)
                        swapper.swap_in(ctx_id)
                        h2d_ms = 0.0
                        if model_family == "internvl_u" and vlm_offloader is not None and not sess.bridge_inputs:
                            if dit_offloader is not None:
                                dit_offloader.swap_out_sync()
                            h2d_ms += vlm_offloader.swap_in_sync()
                            pil_in = executor._load_pil(
                                sess,
                                tuple(msg.get("image_paths") or ()),
                                bool(msg.get("use_prev_image", False)),
                            )
                            executor.prepare_bridge(
                                sess,
                                str(msg.get("prompt", "")),
                                pil_img=pil_in,
                                height=int(msg.get("height", 512)),
                                width=int(msg.get("width", 512)),
                            )
                            vlm_offloader.swap_out_sync()
                        if dit_offloader is not None:
                            if vlm_offloader is not None:
                                vlm_offloader.swap_out_sync()
                            h2d_ms += dit_offloader.swap_in_sync()
                        res = executor.run_dit(
                            sess,
                            prompt=str(msg.get("prompt", "")),
                            height=int(msg.get("height", 512)),
                            width=int(msg.get("width", 512)),
                            dit_steps=int(msg.get("dit_steps", 20)),
                            seed=int(msg.get("seed", 42)),
                            image_paths=tuple(msg.get("image_paths") or ()),
                            use_prev_image=bool(msg.get("use_prev_image", False)),
                        )
                        if h2d_ms > 0.0:
                            res["h2d_weight_ms"] = h2d_ms
                        if dit_offloader is not None:
                            dit_offloader.swap_out_sync()
                        if msg.get("release_after_dit"):
                            sessions.pop(ctx_id, None)
                            swapper.unregister(ctx_id)
                    finally:
                        swapper.unpin(ctx_id)
                    res["free_bytes"] = query_gpu_free_bytes(dev_idx, quota_bytes=quota_bytes)
                    ack_q.put({"cmd_id": cid, "rank": rank, **res})
                except Exception as exc:
                    if dit_offloader is not None:
                        dit_offloader.swap_out_sync()
                    if is_oom_exception(exc):
                        swapper.reclaim_lru(2048 * MIB, exclude_ctx_id=ctx_id)
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
                    ack_q.put({
                        "cmd_id": cid,
                        "rank": rank,
                        "status": "oom" if is_oom_exception(exc) else "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                continue

            ack_q.put({"cmd_id": cid, "rank": rank, "status": "error", "error": f"unknown op={op}"})
    except Exception as exc:
        ack_q.put({
            "op": "FATAL",
            "rank": rank,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1200:],
        })
    finally:
        if poller is not None:
            poller.stop()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


async def _run_monolithic_async(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    pool: BaselineRpcPool,
    *,
    mode: str,
) -> tuple[list[SessionResult], dict[str, Any]]:
    n = cfg.num_gpus
    # Strict per-GPU FCFS locks (standard asyncio.Lock).
    gpu_locks = [asyncio.Lock() for _ in range(n)]
    active_sessions = [0] * n
    rr_cursor = [0]
    think_fn = make_think_time_fn(cfg)
    max_concurrent_per_gpu = int(cfg.extra.get("graceful_max_sessions_per_gpu", 3))
    adm_min_free_bytes = int(float(cfg.extra.get("graceful_min_free_mib", 2048.0)) * MIB)
    rejected_total = [0]

    def _pick_least_loaded_gpu() -> int:
        cur = rr_cursor[0]
        best = min(range(n), key=lambda g: (active_sessions[g], 1 if gpu_locks[g].locked() else 0, (g - cur) % n))
        rr_cursor[0] = (best + 1) % n
        return best

    t_base = time.perf_counter()

    async def _run_session(sess: SessionSpec) -> SessionResult:
        if sess.arrival_offset_s > 0.0:
            delay = float(sess.arrival_offset_s) - (time.perf_counter() - t_base)
            if delay > 0.0:
                await asyncio.sleep(delay)

        t_s0 = time.perf_counter()
        res = SessionResult(
            session_id=sess.session_id,
            quadrant=sess.quadrant,
            status="ok",
            e2e_ms=0.0,
            arrival_offset_s=float(sess.arrival_offset_s),
            phase_label=sess.phase_label,
        )
        gpu = _pick_least_loaded_gpu()

        # Graceful-Adm: reject arriving session cleanly if GPU HBM / concurrency cap would OOM.
        # Reserve the concurrency slot synchronously before awaiting CHECK_ADMISSION to avoid TOCTOU races.
        if mode == "graceful_adm":
            if active_sessions[gpu] >= max_concurrent_per_gpu:
                rejected_total[0] += 1
                res.status = "rejected"
                res.error = "graceful_admission_concurrency_limit"
                res.completed_offset_s = round(time.perf_counter() - t_base, 4)
                return res
            active_sessions[gpu] += 1
            chk = await pool.rpc(gpu, {"op": "CHECK_ADMISSION", "required_bytes": adm_min_free_bytes})
            if not chk.get("admitted", False):
                active_sessions[gpu] = max(0, active_sessions[gpu] - 1)
                rejected_total[0] += 1
                res.status = "rejected"
                res.error = f"graceful_admission_hbm_limit(free={chk.get('free_bytes', 0)})"
                res.completed_offset_s = round(time.perf_counter() - t_base, 4)
                return res
        else:
            active_sessions[gpu] += 1
        ctx_id = f"{sess.session_id}_g{gpu}"
        try:
            for idx, turn in enumerate(sess.turns):
                if idx > 0 and think_fn is not None:
                    th_s = max(0.0, float(think_fn(sess.session_id, idx)))
                    if th_s > 0.0:
                        if mode == "mono_kvswap":
                            pool.send_nowait(gpu, {"op": "MARK_THINKING", "ctx_id": ctx_id})
                        t_th0 = time.perf_counter()
                        await asyncio.sleep(th_s)
                        res.think_time_ms += (time.perf_counter() - t_th0) * 1000.0

                plan = turn.modality_plan
                tm = TurnMetrics(
                    turn_idx=turn.turn_idx,
                    modality_plan=plan,
                    height=turn.height,
                    dit_steps=turn.dit_steps,
                    has_image=bool(turn.image_paths or turn.use_prev_image),
                    num_images=len(turn.image_paths) + (1 if turn.use_prev_image else 0),
                )
                is_last = idx == len(sess.turns) - 1

                if plan in ("ar_only", "cot_then_dit"):
                    t_q0 = time.perf_counter()
                    async with gpu_locks[gpu]:
                        ar_q_ms = max(0.0, (time.perf_counter() - t_q0) * 1000.0)
                        tm.queue_ms += ar_q_ms
                        ar_res = await pool.rpc(
                            gpu,
                            {
                                "op": "RUN_AR",
                                "ctx_id": ctx_id,
                                "prompt": turn.prompt,
                                "image_paths": list(turn.image_paths),
                                "use_prev_image": turn.use_prev_image,
                                "max_ar_tokens": turn.max_ar_tokens,
                                "prepare_for_dit": (plan == "cot_then_dit"),
                            },
                        )
                    if ar_res.get("status") != "ok":
                        res.status = "oom" if ar_res.get("status") == "oom" else "error"
                        res.error = str(ar_res.get("error", "ar_failed"))
                        tm.status = res.status
                        res.turns.append(tm)
                        break
                    tm.ar_ttft_ms = round(ar_q_ms + float(ar_res.get("ttft_ms", 0.0)), 2)
                    tm.ar_tpots_ms = [float(x) for x in (ar_res.get("tpots_ms") or ())]
                    tm.kv_bytes = int(ar_res.get("kv_bytes", 0))
                    tm.h2d_weight_ms += float(ar_res.get("h2d_weight_ms", 0.0))
                    if ar_res.get("text"):
                        res.ar_texts.append(str(ar_res["text"]))

                if plan in ("cot_then_dit", "dit_edit", "dit_t2i"):
                    tm.image_res = max(turn.height, turn.width)
                    t_q0 = time.perf_counter()
                    async with gpu_locks[gpu]:
                        dit_q_ms = max(0.0, (time.perf_counter() - t_q0) * 1000.0)
                        tm.queue_ms += dit_q_ms
                        dit_res = await pool.rpc(
                            gpu,
                            {
                                "op": "RUN_DIT",
                                "ctx_id": ctx_id,
                                "prompt": turn.prompt,
                                "height": turn.height,
                                "width": turn.width,
                                "dit_steps": turn.dit_steps,
                                "seed": int(getattr(turn, "seed", 42 + turn.turn_idx)),
                                "image_paths": list(turn.image_paths),
                                "use_prev_image": turn.use_prev_image,
                                "release_after_dit": is_last,
                            },
                        )
                    if dit_res.get("status") != "ok":
                        res.status = "oom" if dit_res.get("status") == "oom" else "error"
                        res.error = str(dit_res.get("error", "dit_failed"))
                        tm.status = res.status
                        res.turns.append(tm)
                        break
                    tm.dit_ms = round(dit_q_ms + float(dit_res.get("dit_ms", 0.0)), 2)
                    tm.vae_ms = float(dit_res.get("vae_ms", 0.0))
                    tm.h2d_weight_ms += float(dit_res.get("h2d_weight_ms", 0.0))
                    tm.kv_bytes = int(dit_res.get("kv_bytes", tm.kv_bytes))

                res.turns.append(tm)
        finally:
            active_sessions[gpu] = max(0, active_sessions[gpu] - 1)
            pool.send_nowait(gpu, {"op": "RELEASE_CTX", "ctx_id": ctx_id, "expect_ack": False})

        res.e2e_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
        res.active_jct_ms = round(max(0.0, res.e2e_ms - res.think_time_ms), 2)
        res.completed_offset_s = round(time.perf_counter() - t_base, 4)
        return res

    outcomes = list(await asyncio.gather(*(_run_session(s) for s in suite.sessions)))
    wall_s = max(1e-6, time.perf_counter() - t_base)
    w_stats = list(await asyncio.gather(*(pool.rpc(g, {"op": "GET_STATS"}) for g in range(n))))
    extra_meta = {
        "wall_seconds": round(wall_s, 3),
        "host_shmem_delta_gib": pool.host_shmem_delta_gib,
        "rejected_sessions": rejected_total[0],
        "cpu_kv_swap_outs_total": sum(int(w.get("cpu_kv_swap_outs", 0)) for w in w_stats),
        "cpu_kv_swap_ins_total": sum(int(w.get("cpu_kv_swap_ins", 0)) for w in w_stats),
        "naive_offload_host_total_gib": round(
            sum(float(w.get("naive_offload_host_mib", 0.0)) for w in w_stats) / 1024.0, 3
        ),
        "worker_stats": w_stats,
    }
    return outcomes, extra_meta


def run_monolithic_baseline(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    *,
    mode: str,
    in_memory: bool = False,
    pipeline_factory: Callable[[int], Any] | None = None,
    profile: OperatorSloProfile | None = None,
    multinode_hub: Any | None = None,
) -> RunReport:
    """Execute `mono_dp`, `mono_kvswap`, `naive_offload`, or `graceful_adm` cleanly."""
    if mode not in ("mono_dp", "mono_kvswap", "naive_offload", "graceful_adm"):
        raise ValueError(f"unsupported monolithic mode={mode!r}")

    w_kwargs = {
        "mode": mode,
        "model_family": cfg.model_family,
        "model_dir": cfg.model_dir,
        "bench_root": cfg.bench_root,
        "vendor_dir": cfg.vendor_dir,
        "gpu_memory_quota_mib": cfg.gpu_memory_quota_mib,
        "pipeline_factory": pipeline_factory,
        "watermark_free_mib": float(cfg.extra.get("watermark_free_mib", 4096.0)),
    }
    sim = bool(in_memory or cfg.model_family == "synthetic")
    if multinode_hub is not None:
        from ..common.multinode_pool import DistributedBaselineRpcPool

        pool: Any = DistributedBaselineRpcPool(
            multinode_hub, worker_kind="monolithic", worker_kwargs=w_kwargs, in_memory=sim
        )
    else:
        pool = BaselineRpcPool(
            cfg.num_gpus,
            worker_fn=_monolithic_worker_main,
            worker_kwargs=w_kwargs,
            in_memory=sim,
        )
    pool.start()
    try:
        outcomes, meta = asyncio.run(_run_monolithic_async(cfg, suite, pool, mode=mode))
    finally:
        pool.shutdown()

    return build_baseline_report(
        outcomes,
        cfg=cfg,
        suite=suite,
        wall_s=float(meta["wall_seconds"]),
        worker_stats=meta["worker_stats"],
        extra_meta=meta,
        profile=profile,
    )
