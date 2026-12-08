"""Neutral multi-GPU worker fleet & async session harness for isolated baselines.

Strictly independent of `crossfade.orchestrator`, `crossfade.fleet`, `crossfade.runtime.*`,
and `crossfade.models.*`: uses standard Python `asyncio.Lock` (strict FCFS), `multiprocessing`
(`spawn`), and `crossfade.protocol` / `crossfade.telemetry` / `eval.metrics` only.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import gc
import multiprocessing as mp
import os
from pathlib import Path
import queue
import threading
import time
import traceback
from typing import Any

from crossfade.protocol import SessionResult, SessionSpec, TurnMetrics
from crossfade.telemetry import GpuNvmlPoller, is_oom_exception, read_shmem_kib
from eval.metrics import OperatorSloProfile, RunReport, aggregate_run_report
from eval.workloads import WorkloadSuite, deterministic_think_s

MIB = 1024 * 1024


@dataclass(frozen=True)
class BaselineRunConfig:
    """Plain configuration struct shared across isolated baseline drivers."""

    policy_name: str
    model_family: str = "bagel"  # "bagel" | "internvl_u" | "synthetic"
    num_gpus: int = 8
    gpus_per_node: int = 8
    model_dir: str = "."
    bench_root: str = "."
    vendor_dir: str | None = None
    gpu_memory_quota_mib: float | None = None
    max_oom_retries: int = 1
    think_range_s: tuple[float, float] = (2.0, 25.0)
    think_dist: str = "lognormal"
    think_median_s: float = 6.0
    think_sigma: float = 0.75
    ar_k: float = 2.0
    dit_k: float = 3.0
    extra: dict[str, Any] = field(default_factory=dict)


def resolve_cuda_visible_slot(parent_vis: str, slot: int) -> str:
    entries = [tok.strip() for tok in str(parent_vis or "").strip().split(",") if tok.strip()]
    idx = max(0, int(slot))
    if 0 <= idx < len(entries):
        return entries[idx]
    return entries[0] if len(entries) == 1 else str(idx)


def apply_pytorch_memory_quota(device_index: int, quota_mib: float | None, *, reserve_mib: float = 1280.0) -> int:
    """Enforce a constrained GPU memory quota via PyTorch's native per-process memory fraction."""
    if quota_mib is None or float(quota_mib) <= 0.0:
        return 0
    try:
        import torch

        if not torch.cuda.is_available():
            return int(float(quota_mib) * MIB)
        total_b = int(torch.cuda.get_device_properties(device_index).total_memory)
        cap_b = max(int(512 * MIB), int((float(quota_mib) - float(reserve_mib)) * MIB))
        frac = max(0.05, min(1.0, float(cap_b) / float(max(1, total_b))))
        torch.cuda.set_per_process_memory_fraction(frac, device=device_index)
        return cap_b
    except Exception:
        return int(float(quota_mib) * MIB)


def query_gpu_free_bytes(device_index: int, *, quota_bytes: int = 0) -> int:
    """Query live GPU HBM free bytes respecting an optional PyTorch quota cap."""
    try:
        import torch

        if not torch.cuda.is_available():
            return quota_bytes if quota_bytes > 0 else 16 * 1024 * MIB
        if quota_bytes > 0:
            alloc = int(torch.cuda.memory_allocated(device_index))
            return max(0, quota_bytes - alloc)
        free_b, _ = torch.cuda.mem_get_info(device_index)
        return int(free_b)
    except Exception:
        return quota_bytes if quota_bytes > 0 else 16 * 1024 * MIB


def make_think_time_fn(cfg: BaselineRunConfig) -> Callable[[str, int], float] | None:
    lo, hi = cfg.think_range_s
    if hi <= 0.0:
        return None
    return lambda sid, tidx: deterministic_think_s(
        sid, tidx, lo, hi, dist=cfg.think_dist, median_s=cfg.think_median_s, sigma=cfg.think_sigma
    )


class BaselineRpcPool:
    """Spawns N isolated worker processes (or in-memory threads) and routes async RPCs."""

    def __init__(
        self,
        num_workers: int,
        *,
        worker_fn: Callable[[int, Any, Any, dict[str, Any]], None],
        worker_kwargs: dict[str, Any],
        in_memory: bool = False,
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self._worker_fn = worker_fn
        self._worker_kwargs = dict(worker_kwargs)
        self._in_memory = bool(in_memory)

        self._cmd_qs: dict[int, Any] = {}
        self._ack_q: Any = None
        self._procs: dict[int, Any] = {}
        self._threads: dict[int, threading.Thread] = {}
        self._ack_thread: threading.Thread | None = None
        self._stop_ev = threading.Event()
        self._fut_lock = threading.Lock()
        self._pending: dict[str, tuple[int, asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]] = {}
        self._faulted: dict[int, str] = {}
        self._seq = 0
        self._shmem_before_kib = read_shmem_kib()
        self.ready_info: dict[int, dict[str, Any]] = {}
        self.host_shmem_delta_gib: float = 0.0

    def next_cmd_id(self) -> str:
        self._seq += 1
        return f"bl_{self._seq}"

    def start(self, *, ready_timeout_s: float = 900.0) -> dict[int, dict[str, Any]]:
        if self._in_memory:
            self._ack_q = queue.Queue()
            for r in range(self.num_workers):
                cq: queue.Queue[dict[str, Any]] = queue.Queue()
                self._cmd_qs[r] = cq
                th = threading.Thread(
                    target=self._worker_fn,
                    args=(r, cq, self._ack_q, self._worker_kwargs),
                    name=f"bl-mem-r{r}",
                    daemon=True,
                )
                th.start()
                self._threads[r] = th
        else:
            ctx = mp.get_context("spawn")
            self._ack_q = ctx.Queue()
            parent_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            for r in range(self.num_workers):
                cq = ctx.Queue()
                self._cmd_qs[r] = cq
                prev_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
                try:
                    if parent_vis:
                        os.environ["CUDA_VISIBLE_DEVICES"] = resolve_cuda_visible_slot(parent_vis, r)
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = str(r)
                    p = ctx.Process(
                        target=self._worker_fn,
                        args=(r, cq, self._ack_q, self._worker_kwargs),
                        name=f"bl-gpu-r{r}",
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
            rem = max(0.1, deadline - time.monotonic())
            msg = self._ack_q.get(timeout=rem)
            op = msg.get("op")
            if op == "FATAL":
                raise RuntimeError(
                    f"baseline worker rank={msg.get('rank')} fatal: {msg.get('error')}\n{msg.get('traceback', '')}"
                )
            if op == "READY":
                self.ready_info[int(msg["rank"])] = msg

        def _pump() -> None:
            while not self._stop_ev.is_set():
                try:
                    msg = self._ack_q.get(timeout=0.05)
                except queue.Empty:
                    if not self._in_memory:
                        dead = [r for r, p in self._procs.items() if p.exitcode not in (None, 0)]
                        if dead:
                            self._mark_fault(dead, f"baseline worker exited unexpectedly on ranks {dead}")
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

        self._ack_thread = threading.Thread(target=_pump, name="bl-ack-pump", daemon=True)
        self._ack_thread.start()
        self.host_shmem_delta_gib = round(
            max(0.0, (read_shmem_kib() - self._shmem_before_kib) / float(1024**2)), 3
        )
        return self.ready_info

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

    async def rpc(self, rank: int, payload: dict[str, Any], *, timeout_s: float = 600.0) -> dict[str, Any]:
        with self._fut_lock:
            if int(rank) in self._faulted:
                return {"status": "error", "error": self._faulted[int(rank)]}
        cid = str(payload.get("cmd_id") or self.next_cmd_id())
        payload = {**payload, "cmd_id": cid}
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        with self._fut_lock:
            self._pending[cid] = (int(rank), loop, fut)
        try:
            self._cmd_qs[int(rank)].put(payload)
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError:
            with self._fut_lock:
                self._pending.pop(cid, None)
            return {"status": "error", "error": f"RPC timeout on rank {rank} op={payload.get('op')}"}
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
        self._procs.clear()
        self._threads.clear()
        self._cmd_qs.clear()


def build_baseline_report(
    outcomes: Sequence[SessionResult],
    *,
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    wall_s: float,
    worker_stats: Sequence[dict[str, Any]],
    extra_meta: dict[str, Any] | None = None,
    profile: OperatorSloProfile | None = None,
) -> RunReport:
    meta: dict[str, Any] = {
        "wall_seconds": round(max(1e-6, float(wall_s)), 3),
        "worker_stats": list(worker_stats),
        "work_steals_total": 0,
        "sample_errors": [o.error for o in outcomes if o.error][:5],
        **(extra_meta or {}),
    }
    return aggregate_run_report(
        outcomes,
        policy_name=cfg.policy_name,
        suite_name=suite.name,
        num_gpus=cfg.num_gpus,
        offered_qps=suite.base_qps,
        meta=meta,
        profile=profile or OperatorSloProfile(),
        model_family="internvl_u" if cfg.model_family == "internvl_u" else "bagel",
        ar_k=cfg.ar_k,
        dit_k=cfg.dit_k,
        warmup_s=suite.warmup_s,
        steady_s=suite.steady_s,
    )


def format_worker_exception(exc: BaseException) -> dict[str, Any]:
    return {
        "status": "oom" if is_oom_exception(exc) else "error",
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc()[-800:],
    }
