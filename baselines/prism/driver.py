"""Faithful OSDI '26 Prism serving baseline driver (Decision 4).

Combines:
1. Unmodified upstream `ovg-project/kvcached` 2 MiB CUDA VMM KV ballooning (`KvcachedBalloonPool`)
   that dynamically maps/unmaps 2 MiB physical GPU pages between KV caches and PyTorch/VAE/DiT.
2. Faithful Prism global **KVPR (KV-Pressure Ratio) placement**:
       KVPR(g) = (active_kv_bytes[g] + est_req_kv) / max(1, avail_kv_bytes[g])
   selecting the GPU minimizing KVPR on session admission.
3. Strict FCFS per-GPU execution lock and non-preemptive DiT denoising (no sub-step preemption,
   no Crossfade ExpertPager, no Crossfade dual-path router).
"""

from __future__ import annotations

import asyncio
import gc
import os
from pathlib import Path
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
from ..common.vanilla_models import (
    VanillaBagelExecutor,
    VanillaInternVluExecutor,
    VanillaSessionCtx,
    load_vanilla_bagel,
    load_vanilla_internvlu,
)
from .kvcached_store import KvcachedBalloonPool, KvcachedNaiveCache

_EST_SESSION_KV_BYTES = 256 * MIB


def _prism_worker_main(rank: int, cmd_q: Any, ack_q: Any, kw: dict[str, Any]) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    model_family = str(kw["model_family"])
    model_dir = Path(kw["model_dir"])
    bench_root = Path(kw["bench_root"])
    vendor_dir = Path(kw["vendor_dir"]) if kw.get("vendor_dir") else None
    quota_mib = kw.get("gpu_memory_quota_mib")
    pipeline_factory: Callable[[int], Any] | None = kw.get("pipeline_factory")
    simulated_vmm = bool(kw.get("simulated_vmm", False))
    watermark_mib = float(kw.get("watermark_free_mib", 4096.0))

    poller: GpuNvmlPoller | None = None
    kv_pool: KvcachedBalloonPool | None = None
    try:
        try:
            import torch
        except ImportError:
            torch = None  # type: ignore[assignment]

        has_cuda = bool(torch is not None and torch.cuda.is_available() and model_family != "synthetic" and not simulated_vmm)
        dev_idx = 0
        device: Any = torch.device(f"cuda:{dev_idx}") if has_cuda else (torch.device("cpu") if torch is not None else "cpu")
        if has_cuda:
            torch.cuda.set_device(device)

        # Under constrained GPU quota, split PyTorch cap and kvcached physical budget cleanly
        # so total (PyTorch + kvcached 2 MiB VMM + CUDA driver reserve) stays within quota.
        reserve_mib = 512.0 if model_family == "internvl_u" else 1408.0
        kvcached_budget_mib: float | None = None
        pt_quota_mib = quota_mib
        if quota_mib is not None and float(quota_mib) > 0.0:
            if model_family == "internvl_u":
                kvcached_budget_mib = 1024.0
            else:
                kvcached_budget_mib = 2048.0
            pt_quota_mib = max(2048.0, float(quota_mib) - kvcached_budget_mib)

        quota_bytes = apply_pytorch_memory_quota(dev_idx, pt_quota_mib, reserve_mib=reserve_mib) if has_cuda else 0

        if pipeline_factory is not None:
            pipe = pipeline_factory(rank)
        elif model_family == "internvl_u":
            pipe = load_vanilla_internvlu(model_dir, vendor_dir=vendor_dir, device_index=dev_idx)
        else:
            pipe = load_vanilla_bagel(model_dir, device_index=dev_idx)

        kv_pool = KvcachedBalloonPool(
            device_index=dev_idx,
            rank=rank,
            max_va_gib=float(kw.get("kvcached_va_gib", 16.0)),
            slot_va_mib=int(kw.get("kvcached_slot_va_mib", 2048)),
            budget_limit_mib=kvcached_budget_mib,
            simulated=not has_cuda,
        )

        if model_family == "internvl_u":
            executor: Any = VanillaInternVluExecutor(pipe, device=device)
        else:
            executor = VanillaBagelExecutor(pipe, bench_root=bench_root, device=device)

        sessions: dict[str, VanillaSessionCtx] = {}
        kv_caches: dict[str, KvcachedNaiveCache] = {}

        def _get_sess(cid: str) -> VanillaSessionCtx:
            s = sessions.get(cid)
            if s is None:
                if model_family != "internvl_u":
                    cache = kv_pool.create_cache(cid, executor.num_layers)
                    kv_caches[cid] = cache
                    s = VanillaSessionCtx(past_key_values=cache)
                else:
                    s = executor.new_session()
                sessions[cid] = s
            return s

        if has_cuda:
            poller = GpuNvmlPoller(device=dev_idx, rank=rank)
            poller.start()
            torch.cuda.reset_peak_memory_stats(device)

        ack_q.put({
            "op": "READY",
            "rank": rank,
            "free_bytes": query_gpu_free_bytes(dev_idx, quota_bytes=quota_bytes),
            "kvcached_simulated": kv_pool.simulated,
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
                c = kv_caches.pop(ctx_id, None)
                if kv_pool is not None:
                    kv_pool.release_session(ctx_id, c)
                if msg.get("expect_ack", False):
                    ack_q.put({"cmd_id": cid, "rank": rank, "status": "ok"})
                continue
            if op == "BALLOON_OUT":
                ctx_id = str(msg.get("ctx_id", ""))
                if kv_pool is not None:
                    kv_pool.balloon_out(ctx_id, kv_caches.get(ctx_id))
                continue
            if op == "GET_STATS":
                nv = poller.snapshot() if poller is not None else {"peak_used_mib": 0.0}
                peak_pt = round(torch.cuda.max_memory_reserved(device) / MIB, 2) if has_cuda else 0.0
                ks = kv_pool.stats() if kv_pool is not None else {}
                ack_q.put({
                    "cmd_id": cid,
                    "rank": rank,
                    "status": "ok",
                    "peak_reserved_mib": peak_pt,
                    "peak_nvml_mib": float(nv["peak_used_mib"]),
                    "vmm_pool_mib": float(ks.get("kvcached_peak_mapped_mib", 0.0)),
                    **ks,
                })
                continue

            ctx_id = str(msg.get("ctx_id", ""))
            if op in ("RUN_AR", "RUN_DIT"):
                try:
                    sess = _get_sess(ctx_id)
                    kv_pool.pin(ctx_id)
                    try:
                        free_now = query_gpu_free_bytes(dev_idx, quota_bytes=quota_bytes)
                        kv_pool.check_pressure_and_deflate(
                            free_bytes=free_now,
                            watermark_bytes=int(watermark_mib * MIB),
                            exclude_ctx_id=ctx_id,
                        )
                        if ctx_id in kv_caches:
                            if has_cuda and kv_pool._slabs.get(ctx_id) is not None and kv_pool._slabs[ctx_id].ballooned_out:
                                torch.cuda.empty_cache()
                            kv_caches[ctx_id].balloon_in()

                        if op == "RUN_AR":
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
                        else:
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

                        # Commit updated KV into kvcached 2 MiB VMM pages & drop PyTorch temporaries.
                        if ctx_id in kv_caches:
                            if op == "RUN_DIT" and msg.get("release_after_dit"):
                                sessions.pop(ctx_id, None)
                                c = kv_caches.pop(ctx_id, None)
                                kv_pool.release_session(ctx_id, c)
                                if has_cuda:
                                    torch.cuda.empty_cache()
                            else:
                                # Flush idle PyTorch activation blocks before kvcached maps 2 MiB physical pages.
                                if has_cuda:
                                    torch.cuda.empty_cache()
                                committed_b = kv_caches[ctx_id].commit_to_vmm()
                                res["kv_bytes"] = max(int(res.get("kv_bytes", 0)), committed_b)
                                if has_cuda:
                                    torch.cuda.empty_cache()
                        elif op == "RUN_DIT" and msg.get("release_after_dit"):
                            sessions.pop(ctx_id, None)
                            if has_cuda:
                                torch.cuda.empty_cache()
                    finally:
                        kv_pool.unpin(ctx_id)

                    res["free_bytes"] = query_gpu_free_bytes(dev_idx, quota_bytes=quota_bytes)
                    res["active_kv_bytes"] = kv_pool.mapped_bytes
                    ack_q.put({"cmd_id": cid, "rank": rank, **res})
                except Exception as exc:
                    if is_oom_exception(exc) and kv_pool is not None:
                        kv_pool._reclaim_lru_pages(512, exclude_ctx_id=ctx_id)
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
        if kv_pool is not None:
            kv_pool.shutdown()
        if poller is not None:
            poller.stop()
        gc.collect()


async def _run_prism_async(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    pool: BaselineRpcPool,
) -> tuple[list[SessionResult], dict[str, Any]]:
    n = cfg.num_gpus
    gpu_locks = [asyncio.Lock() for _ in range(n)]
    active_sessions = [0] * n
    active_kv_bytes = [0] * n
    avail_kv_bytes = [max(MIB, int(pool.ready_info.get(g, {}).get("free_bytes", 16 * 1024 * MIB))) for g in range(n)]
    rr = [0]
    think_fn = make_think_time_fn(cfg)

    def _pick_kvpr_gpu() -> int:
        """Faithful OSDI '26 Prism global KVPR placement: minimize total assigned KV demand / avail HBM."""
        cur = rr[0]

        def _score(g: int) -> tuple[float, int, int, int]:
            demand_b = max(active_kv_bytes[g], active_sessions[g] * _EST_SESSION_KV_BYTES) + _EST_SESSION_KV_BYTES
            kvpr = float(demand_b) / float(max(MIB, avail_kv_bytes[g]))
            return (round(kvpr, 4), 1 if gpu_locks[g].locked() else 0, active_sessions[g], (g - cur) % n)

        best = min(range(n), key=_score)
        rr[0] = (best + 1) % n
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
        gpu = _pick_kvpr_gpu()
        active_sessions[gpu] += 1
        ctx_id = f"{sess.session_id}_prism_g{gpu}"

        try:
            for idx, turn in enumerate(sess.turns):
                if idx > 0 and think_fn is not None:
                    th_s = max(0.0, float(think_fn(sess.session_id, idx)))
                    if th_s > 0.0:
                        # Local kvcached balloon deflation during idle user think time.
                        pool.send_nowait(gpu, {"op": "BALLOON_OUT", "ctx_id": ctx_id})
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
                        res.error = str(ar_res.get("error", "prism_ar_failed"))
                        tm.status = res.status
                        res.turns.append(tm)
                        break
                    tm.ar_ttft_ms = round(ar_q_ms + float(ar_res.get("ttft_ms", 0.0)), 2)
                    tm.ar_tpots_ms = [float(x) for x in (ar_res.get("tpots_ms") or ())]
                    tm.kv_bytes = int(ar_res.get("kv_bytes", 0))
                    active_kv_bytes[gpu] = int(ar_res.get("active_kv_bytes", active_kv_bytes[gpu]))
                    avail_kv_bytes[gpu] = max(MIB, int(ar_res.get("free_bytes", avail_kv_bytes[gpu])))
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
                        res.error = str(dit_res.get("error", "prism_dit_failed"))
                        tm.status = res.status
                        res.turns.append(tm)
                        break
                    tm.dit_ms = round(dit_q_ms + float(dit_res.get("dit_ms", 0.0)), 2)
                    tm.vae_ms = float(dit_res.get("vae_ms", 0.0))
                    tm.kv_bytes = int(dit_res.get("kv_bytes", tm.kv_bytes))
                    active_kv_bytes[gpu] = int(dit_res.get("active_kv_bytes", active_kv_bytes[gpu]))
                    avail_kv_bytes[gpu] = max(MIB, int(dit_res.get("free_bytes", avail_kv_bytes[gpu])))

                res.turns.append(tm)
        finally:
            active_sessions[gpu] = max(0, active_sessions[gpu] - 1)
            if active_sessions[gpu] == 0:
                active_kv_bytes[gpu] = 0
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
        "kvcached_map_ops_total": sum(int(w.get("kvcached_map_ops", 0)) for w in w_stats),
        "kvcached_unmap_ops_total": sum(int(w.get("kvcached_unmap_ops", 0)) for w in w_stats),
        "kvcached_balloon_outs_total": sum(int(w.get("kvcached_balloon_outs", 0)) for w in w_stats),
        "kvcached_balloon_ins_total": sum(int(w.get("kvcached_balloon_ins", 0)) for w in w_stats),
        "kvcached_peak_mapped_mib_max": max((float(w.get("kvcached_peak_mapped_mib", 0.0)) for w in w_stats), default=0.0),
        "worker_stats": w_stats,
    }
    return outcomes, extra_meta


def run_prism_baseline(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    *,
    in_memory: bool = False,
    pipeline_factory: Callable[[int], Any] | None = None,
    profile: OperatorSloProfile | None = None,
    multinode_hub: Any | None = None,
) -> RunReport:
    """Execute faithful Prism (`ovg-project/kvcached` 2 MiB VMM + KVPR placement)."""
    sim = bool(in_memory or cfg.model_family == "synthetic")
    w_kwargs = {
        "model_family": cfg.model_family,
        "model_dir": cfg.model_dir,
        "bench_root": cfg.bench_root,
        "vendor_dir": cfg.vendor_dir,
        "gpu_memory_quota_mib": cfg.gpu_memory_quota_mib,
        "pipeline_factory": pipeline_factory,
        "simulated_vmm": sim,
        "watermark_free_mib": float(cfg.extra.get("watermark_free_mib", 4096.0)),
        "kvcached_va_gib": float(cfg.extra.get("kvcached_va_gib", 16.0)),
        "kvcached_slot_va_mib": int(cfg.extra.get("kvcached_slot_va_mib", 2048)),
    }
    if multinode_hub is not None:
        from ..common.multinode_pool import DistributedBaselineRpcPool

        pool: Any = DistributedBaselineRpcPool(
            multinode_hub, worker_kind="prism", worker_kwargs=w_kwargs, in_memory=sim
        )
    else:
        pool = BaselineRpcPool(
            cfg.num_gpus,
            worker_fn=_prism_worker_main,
            worker_kwargs=w_kwargs,
            in_memory=sim,
        )
    try:
        pool.start()
        outcomes, meta = asyncio.run(_run_prism_async(cfg, suite, pool))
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
