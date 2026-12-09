"""Faithful OSDI '26 TetriServe serving baseline driver (Decision 5).

Combines unmodified upstream `DiT-Serving/TetriServe` (`DynStepScheduler` with
`dyn_slo_schedule_global_dp`) with faithful mixed AR + DiT step-boundary execution:
- DiT turns enter `TetriServeGlobalPlanner` (`DynStepScheduler`) with exact Table 1
  `dit_turn_slo_ms` deadlines.
- Interactive AR turns are enqueued onto a GPU's urgent queue and serviced at DiT
  **step boundaries** (`on_step_boundary` after each full denoising step, NEVER sub-step
  layer-chunk preemption and NEVER Crossfade's `PreemptionController`/`EdfScheduler`).
- Stock PyTorch `NaiveCache` KV state (ZERO `TriPoolVmm`, ZERO `kvcached`, ZERO `ExpertPager`).
"""

from __future__ import annotations

import asyncio
import gc
import multiprocessing as mp
import os
from pathlib import Path
import queue
import threading
import time
import traceback
from typing import Any, Callable

from crossfade.protocol import SessionResult, SessionSpec, TurnMetrics
from crossfade.telemetry import GpuNvmlPoller, is_oom_exception
from eval.metrics import OperatorSloProfile, RunReport
from eval.workloads import WorkloadSuite

from ..common.cluster_harness import (
    MIB,
    BaselineRunConfig,
    apply_pytorch_memory_quota,
    build_baseline_report,
    make_think_time_fn,
    query_gpu_free_bytes,
    resolve_cuda_visible_slot,
)
from ..common.vanilla_models import (
    VanillaBagelExecutor,
    VanillaInternVluExecutor,
    VanillaSessionCtx,
    load_vanilla_bagel,
    load_vanilla_internvlu,
)
from .scheduler_bridge import TetriServeGlobalPlanner


def _tetriserve_worker_main(rank: int, cmd_q: Any, urgent_ar_q: Any, ack_q: Any, kw: dict[str, Any]) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    model_family = str(kw["model_family"])
    model_dir = Path(kw["model_dir"])
    bench_root = Path(kw["bench_root"])
    vendor_dir = Path(kw["vendor_dir"]) if kw.get("vendor_dir") else None
    quota_mib = kw.get("gpu_memory_quota_mib")
    pipeline_factory: Callable[[int], Any] | None = kw.get("pipeline_factory")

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
            pipe = load_vanilla_internvlu(model_dir, vendor_dir=vendor_dir, device_index=dev_idx)
        else:
            pipe = load_vanilla_bagel(model_dir, device_index=dev_idx)

        executor: Any = (
            VanillaInternVluExecutor(pipe, device=device)
            if model_family == "internvl_u"
            else VanillaBagelExecutor(pipe, bench_root=bench_root, device=device)
        )
        sessions: dict[str, VanillaSessionCtx] = {}
        step_preemptions = [0]
        ar_pause_ms_total = [0.0]

        def _get_sess(cid: str) -> VanillaSessionCtx:
            s = sessions.get(cid)
            if s is None:
                s = executor.new_session()
                sessions[cid] = s
            return s

        def _exec_ar_msg(ar_msg: dict[str, Any], *, from_step_boundary: bool) -> None:
            ar_cid = str(ar_msg.get("cmd_id", ""))
            ar_ctx = str(ar_msg.get("ctx_id", ""))
            t_p0 = time.perf_counter()
            try:
                sess = _get_sess(ar_ctx)
                res = executor.run_ar(
                    sess,
                    prompt=str(ar_msg.get("prompt", "")),
                    image_paths=tuple(ar_msg.get("image_paths") or ()),
                    use_prev_image=bool(ar_msg.get("use_prev_image", False)),
                    max_tokens=int(ar_msg.get("max_ar_tokens", 48)),
                    prepare_for_dit=bool(ar_msg.get("prepare_for_dit", False))
                    if model_family == "internvl_u"
                    else False,
                    enq_s=float(ar_msg["enq_s"]) if ar_msg.get("enq_s") is not None else None,
                )
                if from_step_boundary:
                    step_preemptions[0] += 1
                    ar_pause_ms_total[0] += (time.perf_counter() - t_p0) * 1000.0
                    res["preempted_at_step_boundary"] = True
                ack_q.put({"cmd_id": ar_cid, "rank": rank, **res})
            except Exception as exc:
                if is_oom_exception(exc):
                    gc.collect()
                    if has_cuda:
                        torch.cuda.empty_cache()
                ack_q.put({
                    "cmd_id": ar_cid,
                    "rank": rank,
                    "status": "oom" if is_oom_exception(exc) else "error",
                    "error": f"{type(exc).__name__}: {exc}",
                })

        def _drain_urgent_ar(*, from_step_boundary: bool) -> int:
            drained = 0
            while True:
                try:
                    ar_msg = urgent_ar_q.get_nowait()
                except queue.Empty:
                    break
                if ar_msg is None:
                    continue
                _exec_ar_msg(ar_msg, from_step_boundary=from_step_boundary)
                drained += 1
            return drained

        if has_cuda:
            poller = GpuNvmlPoller(device=dev_idx, rank=rank)
            poller.start()
            torch.cuda.reset_peak_memory_stats(device)

        ack_q.put({
            "op": "READY",
            "rank": rank,
            "free_bytes": query_gpu_free_bytes(dev_idx, quota_bytes=quota_bytes),
        })

        while True:
            # Always prioritize urgent AR turns before starting the next DiT command.
            _drain_urgent_ar(from_step_boundary=False)
            try:
                msg = cmd_q.get(timeout=0.01)
            except queue.Empty:
                continue
            if msg is None:
                continue
            op = str(msg.get("op", ""))
            cid = str(msg.get("cmd_id", ""))
            if op == "SHUTDOWN":
                break
            if op == "RELEASE_CTX":
                sessions.pop(str(msg.get("ctx_id", "")), None)
                if msg.get("expect_ack", False):
                    ack_q.put({"cmd_id": cid, "rank": rank, "status": "ok"})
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
                    "step_boundary_ar_yields": step_preemptions[0],
                    "step_boundary_ar_pause_ms": round(ar_pause_ms_total[0], 2),
                })
                continue
            if op == "RUN_AR":
                _exec_ar_msg(msg, from_step_boundary=False)
                continue
            if op == "RUN_DIT":
                ctx_id = str(msg.get("ctx_id", ""))
                try:
                    sess = _get_sess(ctx_id)

                    def _on_step_boundary(_step_idx: int) -> None:
                        _drain_urgent_ar(from_step_boundary=True)

                    res = executor.run_dit(
                        sess,
                        prompt=str(msg.get("prompt", "")),
                        height=int(msg.get("height", 512)),
                        width=int(msg.get("width", 512)),
                        dit_steps=int(msg.get("dit_steps", 20)),
                        seed=int(msg.get("seed", 42)),
                        image_paths=tuple(msg.get("image_paths") or ()),
                        use_prev_image=bool(msg.get("use_prev_image", False)),
                        on_step_boundary=_on_step_boundary,
                    )
                    if msg.get("release_after_dit"):
                        sessions.pop(ctx_id, None)
                    ack_q.put({"cmd_id": cid, "rank": rank, **res})
                except Exception as exc:
                    if is_oom_exception(exc):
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


class _TetriServeRpcPool:
    """Dual-queue (normal cmd + step-boundary urgent AR) worker pool for TetriServe."""

    def __init__(
        self,
        num_workers: int,
        *,
        worker_kwargs: dict[str, Any],
        in_memory: bool = False,
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self._kw = dict(worker_kwargs)
        self._in_memory = bool(in_memory)
        self._cmd_qs: dict[int, Any] = {}
        self._ar_qs: dict[int, Any] = {}
        self._ack_q: Any = None
        self._procs: dict[int, Any] = {}
        self._threads: dict[int, threading.Thread] = {}
        self._ack_thread: threading.Thread | None = None
        self._stop_ev = threading.Event()
        self._fut_lock = threading.Lock()
        self._pending: dict[str, tuple[int, asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]] = {}
        self._faulted: dict[int, str] = {}
        self._seq = 0
        self.ready_info: dict[int, dict[str, Any]] = {}

    def start(self, *, ready_timeout_s: float = 900.0) -> None:
        if self._in_memory:
            self._ack_q = queue.Queue()
            for r in range(self.num_workers):
                cq: queue.Queue[dict[str, Any]] = queue.Queue()
                aq: queue.Queue[dict[str, Any]] = queue.Queue()
                self._cmd_qs[r] = cq
                self._ar_qs[r] = aq
                th = threading.Thread(
                    target=_tetriserve_worker_main, args=(r, cq, aq, self._ack_q, self._kw), name=f"ts-mem-r{r}", daemon=True
                )
                th.start()
                self._threads[r] = th
        else:
            ctx = mp.get_context("spawn")
            self._ack_q = ctx.Queue()
            parent_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            for r in range(self.num_workers):
                cq = ctx.Queue()
                aq = ctx.Queue()
                self._cmd_qs[r] = cq
                self._ar_qs[r] = aq
                prev_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
                try:
                    os.environ["CUDA_VISIBLE_DEVICES"] = (
                        resolve_cuda_visible_slot(parent_vis, r) if parent_vis else str(r)
                    )
                    p = ctx.Process(
                        target=_tetriserve_worker_main, args=(r, cq, aq, self._ack_q, self._kw), name=f"ts-gpu-r{r}"
                    )
                    p.start()
                    self._procs[r] = p
                finally:
                    if prev_vis is None:
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = prev_vis

        deadline = time.monotonic() + float(ready_timeout_s)
        while len(self.ready_info) < self.num_workers:
            msg = self._ack_q.get(timeout=max(0.1, deadline - time.monotonic()))
            if msg.get("op") == "FATAL":
                raise RuntimeError(f"TetriServe worker rank={msg.get('rank')} fatal: {msg.get('error')}\n{msg.get('traceback', '')}")
            if msg.get("op") == "READY":
                self.ready_info[int(msg["rank"])] = msg

        def _pump() -> None:
            while not self._stop_ev.is_set():
                try:
                    msg = self._ack_q.get(timeout=0.05)
                except queue.Empty:
                    if not self._in_memory:
                        dead = [r for r, p in self._procs.items() if p.exitcode not in (None, 0)]
                        if dead:
                            self._mark_fault(dead, f"TetriServe worker exited on ranks {dead}")
                            break
                    continue
                if msg.get("op") == "FATAL":
                    self._mark_fault([int(msg.get("rank", -1))], str(msg.get("error", "fatal")))
                    continue
                cid = msg.get("cmd_id")
                if cid is None:
                    continue
                with self._fut_lock:
                    ent = self._pending.pop(str(cid), None)
                if ent is not None and not ent[1].is_closed():
                    ent[1].call_soon_threadsafe(lambda f=ent[2], m=msg: None if f.done() else f.set_result(m))

        self._ack_thread = threading.Thread(target=_pump, name="ts-ack-pump", daemon=True)
        self._ack_thread.start()

    def _mark_fault(self, ranks: list[int], reason: str) -> None:
        dead = {int(r) for r in ranks}
        victims: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]] = []
        with self._fut_lock:
            for r in dead:
                self._faulted[r] = reason
            for k, (rk, lp, fut) in list(self._pending.items()):
                if rk in dead:
                    self._pending.pop(k, None)
                    victims.append((lp, fut))
        err = {"status": "error", "error": reason}
        for lp, fut in victims:
            if not lp.is_closed():
                lp.call_soon_threadsafe(lambda f=fut, m=err: None if f.done() else f.set_result(m))

    def send_nowait(self, rank: int, payload: dict[str, Any]) -> None:
        self._cmd_qs[int(rank)].put(payload)

    async def rpc(
        self, rank: int, payload: dict[str, Any], *, urgent_ar: bool = False, timeout_s: float = 600.0
    ) -> dict[str, Any]:
        with self._fut_lock:
            if int(rank) in self._faulted:
                return {"status": "error", "error": self._faulted[int(rank)]}
        self._seq += 1
        cid = f"ts_{self._seq}"
        payload = {**payload, "cmd_id": cid}
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        with self._fut_lock:
            self._pending[cid] = (int(rank), loop, fut)
        try:
            q_target = self._ar_qs[int(rank)] if urgent_ar else self._cmd_qs[int(rank)]
            q_target.put(payload)
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError:
            with self._fut_lock:
                self._pending.pop(cid, None)
            return {"status": "error", "error": f"TetriServe RPC timeout on rank {rank}"}
        except BaseException:
            with self._fut_lock:
                self._pending.pop(cid, None)
            raise

    def shutdown(self) -> None:
        self._stop_ev.set()
        for cq in self._cmd_qs.values():
            try:
                cq.put({"op": "SHUTDOWN"})
            except Exception:
                pass
        for th in self._threads.values():
            th.join(timeout=5.0)
        for p in self._procs.values():
            p.join(timeout=15.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        if self._ack_thread is not None:
            self._ack_thread.join(timeout=2.0)


async def _run_tetriserve_async(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    pool: _TetriServeRpcPool,
    planner: TetriServeGlobalPlanner,
    *,
    profile: OperatorSloProfile,
) -> tuple[list[SessionResult], dict[str, Any]]:
    n = cfg.num_gpus
    free_dit_ranks: set[int] = set(range(n))
    active_sessions = [0] * n
    rr = [0]
    think_fn = make_think_time_fn(cfg)
    model_fam = "internvl_u" if cfg.model_family == "internvl_u" else "bagel"

    # Pending DiT turns awaiting upstream DynStepScheduler global DP placement.
    pending_dit: dict[int, tuple[asyncio.Future[tuple[int, ...]], int | None]] = {}
    sched_event = asyncio.Event()
    done_all = False

    def _pick_session_gpu() -> int:
        cur = rr[0]
        best = min(range(n), key=lambda g: (active_sessions[g], 0 if g in free_dit_ranks else 1, (g - cur) % n))
        rr[0] = (best + 1) % n
        return best

    async def _scheduler_loop() -> None:
        while not done_all or pending_dit:
            if pending_dit and free_dit_ranks:
                blocks = planner.plan_blocks(sorted(free_dit_ranks))
                dispatched_any = False
                for blk in blocks:
                    entry = pending_dit.pop(blk.req_id, None)
                    if entry is None:
                        continue
                    fut, _pref = entry
                    for r in blk.parallel_ranks:
                        free_dit_ranks.discard(r)
                    if not fut.done():
                        fut.set_result(blk.parallel_ranks)
                    dispatched_any = True
                if dispatched_any:
                    continue
            sched_event.clear()
            if done_all and not pending_dit:
                break
            try:
                await asyncio.wait_for(sched_event.wait(), timeout=0.02)
            except asyncio.TimeoutError:
                pass

    sched_task = asyncio.create_task(_scheduler_loop())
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
        # Turn-0 T2I sessions let DynStepScheduler pick the initial GPU; AR-starting sessions pin least-loaded GPU.
        home_gpu: int | None = None
        if sess.turns and sess.turns[0].modality_plan in ("ar_only", "cot_then_dit"):
            home_gpu = _pick_session_gpu()
            active_sessions[home_gpu] += 1

        ctx_id = f"{sess.session_id}_ts"
        try:
            for idx, turn in enumerate(sess.turns):
                if idx > 0 and think_fn is not None:
                    th_s = max(0.0, float(think_fn(sess.session_id, idx)))
                    if th_s > 0.0:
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
                    if home_gpu is None:
                        home_gpu = _pick_session_gpu()
                        active_sessions[home_gpu] += 1
                    t_q0 = time.perf_counter()
                    # Urgent AR queue preempts running DiT cleanly at the next DiT step boundary.
                    ar_res = await pool.rpc(
                        home_gpu,
                        {
                            "op": "RUN_AR",
                            "ctx_id": ctx_id,
                            "prompt": turn.prompt,
                            "image_paths": list(turn.image_paths),
                            "use_prev_image": turn.use_prev_image,
                            "max_ar_tokens": turn.max_ar_tokens,
                            "prepare_for_dit": (plan == "cot_then_dit"),
                            "enq_s": t_q0,
                        },
                        urgent_ar=True,
                    )
                    if ar_res.get("status") != "ok":
                        res.status = "oom" if ar_res.get("status") == "oom" else "error"
                        res.error = str(ar_res.get("error", "tetriserve_ar_failed"))
                        tm.status = res.status
                        res.turns.append(tm)
                        break
                    tm.ar_ttft_ms = float(ar_res.get("ttft_ms", 0.0))
                    tm.ar_tpots_ms = [float(x) for x in (ar_res.get("tpots_ms") or ())]
                    tm.kv_bytes = int(ar_res.get("kv_bytes", 0))
                    if ar_res.get("text"):
                        res.ar_texts.append(str(ar_res["text"]))

                if plan in ("cot_then_dit", "dit_edit", "dit_t2i"):
                    tm.image_res = max(turn.height, turn.width)
                    dit_slo_s = (
                        profile.dit_turn_slo_ms(
                            height=max(turn.height, turn.width),
                            steps=turn.dit_steps,
                            model_family=model_fam,
                            k=cfg.dit_k,
                        )
                        / 1000.0
                    )
                    t_q0 = time.perf_counter()
                    req_id = planner.submit_dit(
                        prompt=turn.prompt,
                        height=turn.height,
                        width=turn.width,
                        num_inference_steps=turn.dit_steps,
                        latency_threshold_s=dit_slo_s,
                        preferred_rank=home_gpu,
                    )
                    loop = asyncio.get_running_loop()
                    grant_fut: asyncio.Future[tuple[int, ...]] = loop.create_future()
                    pending_dit[req_id] = (grant_fut, home_gpu)
                    sched_event.set()
                    assigned_ranks = await grant_fut
                    dit_q_ms = max(0.0, (time.perf_counter() - t_q0) * 1000.0)
                    tm.queue_ms += dit_q_ms

                    # Session's KV state resides on `home_gpu` if established, else adopts DynStepScheduler rank.
                    exec_gpu = home_gpu if home_gpu is not None else int(assigned_ranks[0])
                    if home_gpu is None:
                        home_gpu = exec_gpu
                        active_sessions[home_gpu] += 1

                    try:
                        dit_res = await pool.rpc(
                            exec_gpu,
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
                            urgent_ar=False,
                        )
                    finally:
                        planner.mark_finished(req_id)
                        for r in assigned_ranks:
                            free_dit_ranks.add(r)
                        sched_event.set()

                    if dit_res.get("status") != "ok":
                        res.status = "oom" if dit_res.get("status") == "oom" else "error"
                        res.error = str(dit_res.get("error", "tetriserve_dit_failed"))
                        tm.status = res.status
                        res.turns.append(tm)
                        break
                    tm.dit_ms = round(
                        max(dit_q_ms + float(dit_res.get("dit_ms", 0.0)), (time.perf_counter() - t_q0) * 1000.0), 2
                    )
                    tm.vae_ms = float(dit_res.get("vae_ms", 0.0))
                    tm.kv_bytes = int(dit_res.get("kv_bytes", tm.kv_bytes))

                res.turns.append(tm)
        finally:
            if home_gpu is not None:
                active_sessions[home_gpu] = max(0, active_sessions[home_gpu] - 1)
                pool.send_nowait(home_gpu, {"op": "RELEASE_CTX", "ctx_id": ctx_id, "expect_ack": False})

        res.e2e_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
        res.active_jct_ms = round(max(0.0, res.e2e_ms - res.think_time_ms), 2)
        res.completed_offset_s = round(time.perf_counter() - t_base, 4)
        return res

    outcomes = list(await asyncio.gather(*(_run_session(s) for s in suite.sessions)))
    done_all = True
    sched_event.set()
    await sched_task

    wall_s = max(1e-6, time.perf_counter() - t_base)
    w_stats = list(await asyncio.gather(*(pool.rpc(g, {"op": "GET_STATS"}) for g in range(n))))
    extra_meta = {
        "wall_seconds": round(wall_s, 3),
        **planner.stats(),
        "step_boundary_ar_yields_total": sum(int(w.get("step_boundary_ar_yields", 0)) for w in w_stats),
        "step_boundary_ar_pause_ms_total": round(
            sum(float(w.get("step_boundary_ar_pause_ms", 0.0)) for w in w_stats), 2
        ),
        "worker_stats": w_stats,
    }
    return outcomes, extra_meta


def run_tetriserve_baseline(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    *,
    in_memory: bool = False,
    pipeline_factory: Callable[[int], Any] | None = None,
    profile: OperatorSloProfile | None = None,
    multinode_hub: Any | None = None,
) -> RunReport:
    """Execute faithful TetriServe (`DynStepScheduler` global DP + step-boundary AR pausing)."""
    prof = profile or OperatorSloProfile()
    scaling_path = cfg.extra.get("e2e_scaling_efficiency_path")
    planner = TetriServeGlobalPlanner(
        num_gpus=cfg.num_gpus,
        model_family=cfg.model_family,
        scaling_efficiency_path=scaling_path,
        schedule_logic=str(cfg.extra.get("schedule_logic", "dyn_slo_schedule_global_dp")),
    )
    w_kwargs = {
        "model_family": cfg.model_family,
        "model_dir": cfg.model_dir,
        "bench_root": cfg.bench_root,
        "vendor_dir": cfg.vendor_dir,
        "gpu_memory_quota_mib": cfg.gpu_memory_quota_mib,
        "pipeline_factory": pipeline_factory,
    }
    sim = bool(in_memory or cfg.model_family == "synthetic")
    if multinode_hub is not None:
        from ..common.multinode_pool import DistributedBaselineRpcPool

        pool: Any = DistributedBaselineRpcPool(
            multinode_hub,
            worker_kind="tetriserve",
            worker_kwargs=w_kwargs,
            dual_queue=True,
            in_memory=sim,
        )
    else:
        pool = _TetriServeRpcPool(
            cfg.num_gpus,
            worker_kwargs=w_kwargs,
            in_memory=sim,
        )
    pool.start()
    try:
        outcomes, meta = asyncio.run(_run_tetriserve_async(cfg, suite, pool, planner, profile=prof))
    finally:
        pool.shutdown()
        planner.close()

    return build_baseline_report(
        outcomes,
        cfg=cfg,
        suite=suite,
        wall_s=float(meta["wall_seconds"]),
        worker_stats=meta["worker_stats"],
        extra_meta=meta,
        profile=prof,
    )
