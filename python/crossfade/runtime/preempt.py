"""Deep `PreemptionController` driving C++17 `EdfScheduler` (`cf_edf_*`) for sub-step AR-during-DiT preemption.

Implements Algorithm 1 (adaptive k-layer chunking + EDF microbatching) with 5 safety guards:
1. Mid-step HBM headroom gate before admitting AR waves.
2. Bounded AR microbatch width (`max_ar_batch_size`).
3. Single-step decode ceiling per yield slice (all GPU work runs on the main GPU thread).
4. Clean KV rollback if an AR microbatch hits OOM.
5. `DitSloBudgetTracker`: protects active DiT SLO slack from excessive AR preemption.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any

from .._ffi import control_lib
from ..config import PreemptConfig
from ..telemetry import is_oom_exception


def _normalize_resolution_bucket(resolution_bucket: int | tuple[int, int]) -> int:
    if isinstance(resolution_bucket, tuple):
        edge = max(int(resolution_bucket[0]), int(resolution_bucket[1]))
    else:
        edge = int(resolution_bucket)
    if edge <= 0:
        return 0
    return 1024 if edge >= 1024 else 512


@dataclass
class ArDecodeTask:
    """One interactive autoregressive decode request managed by `PreemptionController`."""

    req_id: str
    ctx_id: str
    max_tokens: int
    tpot_slo_ms: float
    step_fn: Callable[[], tuple[int, bool]] | None = None  # returns (token_id, finished)
    rollback_fn: Callable[[], None] | None = None
    prepare_fn: Callable[[], dict[str, Any]] | None = None
    finalize_fn: Callable[[list[int]], dict[str, Any]] | None = None
    batch_key: Any = None
    batch_handle: Any = None
    batch_step_fn: Callable[[list[Any]], list[tuple[int, bool]]] | None = None
    max_batch_width: int = 1
    arrival_s: float = field(default_factory=time.perf_counter)
    last_step_s: float = 0.0
    generated_tokens: list[int] = field(default_factory=list)
    token_timestamps_s: list[float] = field(default_factory=list)
    final_result: dict[str, Any] = field(default_factory=dict)
    prepared: bool = False
    finished: bool = False
    error: str = ""
    done_event: threading.Event = field(default_factory=threading.Event)

    def next_deadline_s(self) -> float:
        base = self.last_step_s if self.last_step_s > 0.0 else self.arrival_s
        return base + (self.tpot_slo_ms / 1000.0)

    def ttft_ms(self) -> float:
        return round(max(0.0, (self.token_timestamps_s[0] - self.arrival_s) * 1000.0), 2) if self.token_timestamps_s else 0.0

    def tpots_ms(self) -> list[float]:
        return [
            round((self.token_timestamps_s[i] - self.token_timestamps_s[i - 1]) * 1000.0, 2)
            for i in range(1, len(self.token_timestamps_s))
        ]


class DitSloBudgetTracker:
    """Guard 5: tracks remaining DiT SLO slack so AR preemption does not breach an intact DiT SLO."""

    def __init__(
        self,
        *,
        guard_enabled: bool = True,
        dit_slo_intact: bool = True,
        dit_slo_slack_ms: float = 0.0,
        est_dit_ms: float = 0.0,
        total_dit_steps: int = 0,
        start_ms: float | None = None,
        clock: Callable[[], float] | None = None,
        est_wave_ms: float = 1600.0,
        resolution_bucket: int | tuple[int, int] = 512,
    ) -> None:
        self._clock: Callable[[], float] = clock or time.perf_counter
        self.guard_enabled = bool(guard_enabled)
        self.dit_slo_intact = bool(guard_enabled) and bool(dit_slo_intact)
        self.dit_slo_slack_ms = max(0.0, float(dit_slo_slack_ms)) if self.dit_slo_intact else 0.0
        self.est_dit_ms = max(0.0, float(est_dit_ms))
        self.total_dit_steps = max(0, int(total_dit_steps))
        self.start_ms = float(start_ms) if start_ms is not None else (self._clock() * 1000.0)
        self.est_wave_ms = float(est_wave_ms)
        self.resolution_bucket = _normalize_resolution_bucket(resolution_bucket)

    def remaining_wall_ms(
        self,
        *,
        step_times_ms: Sequence[float] = (),
        ar_compute_total_ms: float = 0.0,
        now_s: float | None = None,
    ) -> float:
        if self.total_dit_steps > 0 and step_times_ms:
            done = len(step_times_ms)
            rem_steps = max(0, self.total_dit_steps - done)
            if rem_steps == 0:
                return 0.0
            avg_step = sum(max(0.0, float(x)) for x in step_times_ms) / float(done)
            if avg_step > 0.0:
                return max(0.0, float(rem_steps) * avg_step)
        if self.est_dit_ms <= 0.0:
            return 0.0
        now_ms = (self._clock() if now_s is None else float(now_s)) * 1000.0
        dit_elapsed = max(0.0, (now_ms - self.start_ms) - float(ar_compute_total_ms))
        return max(0.0, self.est_dit_ms - dit_elapsed)

    def remaining_guarded_slack_ms(
        self,
        *,
        ar_compute_total_ms: float = 0.0,
        active_tasks: Sequence[ArDecodeTask] = (),
        ema_ar_step_ms: float = 51.0,
    ) -> float:
        rem_toks = max((max(0, int(t.max_tokens) - len(t.generated_tokens)) for t in active_tasks), default=0)
        return self.dit_slo_slack_ms - float(ar_compute_total_ms) - float(rem_toks) * float(ema_ar_step_ms)

    def can_preempt_step(
        self,
        *,
        ar_compute_total_ms: float = 0.0,
        predicted_ar_step_ms: float = 51.0,
        min_margin_ms: float = 100.0,
    ) -> bool:
        """Return True if servicing one more AR decode step keeps the active DiT turn within its SLO slack."""
        if not self.dit_slo_intact:
            return True
        if self.dit_slo_slack_ms <= 0.0:
            return False
        return (self.dit_slo_slack_ms - float(ar_compute_total_ms)) >= (float(predicted_ar_step_ms) + float(min_margin_ms))

    def can_preempt_wave(self, *, preempt_yield_ms: float = 0.0) -> bool:
        return (not self.dit_slo_intact) or (self.dit_slo_slack_ms - float(preempt_yield_ms)) >= self.est_wave_ms


class PreemptionController:
    """Unified sub-step preemption controller for BAGEL (28 layers) and InternVL-U (20 blocks)."""

    def __init__(
        self,
        config: PreemptConfig,
        *,
        num_layers: int = 28,
        init_layer_ms: float = 10.5,
        init_ar_step_ms: float = 51.0,
        headroom_ok_fn: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.num_layers = max(1, int(num_layers))
        self._headroom_ok_fn = headroom_ok_fn
        self._lib = control_lib()
        self._edf = self._lib.cf_edf_create(
            self.num_layers,
            float(config.tpot_slo_ms),
            float(config.guard_ms),
            float(init_layer_ms),
            float(init_ar_step_ms),
            max(1, int(config.max_ar_batch_size)),
        )
        if not self._edf:
            raise RuntimeError("cf_edf_create returned null")

        self._lock = threading.Lock()
        self._active_tasks: list[ArDecodeTask] = []
        self._last_layer_t = 0.0
        self._in_ar_yield = False
        self._dit_budget: DitSloBudgetTracker | None = None
        self._session_ar_ms = 0.0
        self._ema_layer_by_bucket: dict[int, float] = {512: float(init_layer_ms), 1024: max(float(init_layer_ms), 37.0)}
        self._cur_bucket = 512
        self._pending_cuda_events: list[tuple[Any, Any]] = []
        self.yields_total = 0
        self.yield_time_ms_total = 0.0
        self.ar_steps_executed = 0

    @property
    def in_ar_yield(self) -> bool:
        return self._in_ar_yield

    def close(self) -> None:
        h, self._edf = self._edf, None
        if h:
            self._lib.cf_edf_destroy(h)

    def __del__(self) -> None:
        self.close()

    def set_resolution_bucket(self, resolution: int | tuple[int, int]) -> None:
        """Select resolution-bucketed layer latency EMA (`512` vs `1024`) to prevent cross-resolution drift."""
        bucket = _normalize_resolution_bucket(resolution)
        if bucket == 0 or bucket == self._cur_bucket:
            return
        cur_l, _ = self.get_emas()
        self._ema_layer_by_bucket[self._cur_bucket] = cur_l
        self._cur_bucket = bucket
        seed = self._ema_layer_by_bucket.get(bucket, 37.0 if bucket >= 1024 else 10.5)
        self.record_layer_ms(seed)

    def record_layer_cuda_events(self, ev_start: Any, ev_end: Any) -> None:
        """Queue non-blocking CUDA timing events and drain any already-completed events into the EMA."""
        self._pending_cuda_events.append((ev_start, ev_end))
        self._drain_completed_cuda_events()

    def _drain_completed_cuda_events(self) -> None:
        if not self._pending_cuda_events:
            return
        remaining: list[tuple[Any, Any]] = []
        for ev0, ev1 in self._pending_cuda_events:
            try:
                if ev1.query():
                    dt = float(ev0.elapsed_time(ev1))
                    if math.isfinite(dt) and dt > 0.0:
                        self.record_layer_ms(dt)
                else:
                    remaining.append((ev0, ev1))
            except Exception:
                pass
        self._pending_cuda_events = remaining

    @contextmanager
    def dit_session(
        self,
        *,
        dit_budget: DitSloBudgetTracker | None = None,
        hw_key: tuple[int, int] | None = None,
    ) -> Iterator["PreemptionController"]:
        """Scope one DiT execution with optional Guard-5 `DitSloBudgetTracker` and resolution bucket."""
        prev_budget = self._dit_budget
        prev_ar_ms = self._session_ar_ms
        if hw_key is not None:
            self.set_resolution_bucket(hw_key)
        self._dit_budget = dit_budget
        self._session_ar_ms = 0.0
        self._last_layer_t = time.perf_counter()
        try:
            yield self
        finally:
            self._drain_completed_cuda_events()
            self._dit_budget = prev_budget
            self._session_ar_ms = prev_ar_ms

    def submit_ar(self, task: ArDecodeTask) -> None:
        """Enqueue an interactive AR task to be serviced during DiT layer yields."""
        with self._lock:
            self._active_tasks.append(task)

    def pending_ar_count(self) -> int:
        with self._lock:
            return len(self._active_tasks)

    def adaptive_chunk_layers(self, active_batch_width: int = 1) -> int:
        return int(self._lib.cf_edf_adaptive_chunk_layers(self._edf, -1.0, max(1, int(active_batch_width))))

    def record_layer_ms(self, dt_ms: float) -> float:
        ema = float(self._lib.cf_edf_record_layer(self._edf, float(dt_ms)))
        self._ema_layer_by_bucket[self._cur_bucket] = ema
        return ema

    def select_due_indices(self, now_s: float, tasks: Sequence[ArDecodeTask], *, force_all: bool = False) -> list[int]:
        n = len(tasks)
        if n == 0:
            return []
        dls = (ctypes.c_double * n)(*(t.next_deadline_s() for t in tasks))
        due = (ctypes.c_size_t * n)()
        deferred = (ctypes.c_size_t * n)()
        n_due = ctypes.c_size_t(0)
        n_def = ctypes.c_size_t(0)
        self._lib.cf_edf_select_microbatch(
            self._edf,
            float(now_s),
            dls,
            n,
            1 if force_all else 0,
            due,
            ctypes.byref(n_due),
            deferred,
            ctypes.byref(n_def),
        )
        return [int(due[i]) for i in range(int(n_due.value))]

    def should_yield(self, now_s: float, next_unit_ms: float) -> bool:
        if not self.config.enabled:
            return False
        with self._lock:
            if not self._active_tasks:
                return False
            earliest = min(t.next_deadline_s() for t in self._active_tasks)
            width = min(self.config.max_ar_batch_size, len(self._active_tasks))
        return int(self._lib.cf_edf_should_yield(self._edf, float(now_s), float(earliest), float(next_unit_ms), width)) != 0

    def maybe_yield(self, layer_idx: int, *, step_boundary: bool = False) -> int:
        """Yield hook invoked after DiT layer `layer_idx` (or at `scheduler.step()`)."""
        if self._in_ar_yield:
            return 0
        self._drain_completed_cuda_events()
        now_s = time.perf_counter()
        if self._last_layer_t > 0.0 and not step_boundary and not self._pending_cuda_events:
            self.record_layer_ms((now_s - self._last_layer_t) * 1000.0)
        self._last_layer_t = now_s

        if not self.config.enabled:
            return 0
        if self.config.mode == "step_preemptive" and not step_boundary:
            return 0
        # Guard 1: never admit mid-step AR when HBM headroom is exhausted.
        if self._headroom_ok_fn is not None and not self._headroom_ok_fn():
            return 0

        with self._lock:
            n_active = len(self._active_tasks)
        if n_active == 0:
            return 0

        ema_l, ema_ar = self.get_emas()
        # Guard 5: protect intact DiT SLO slack from excessive AR preemption.
        if self._dit_budget is not None and not self._dit_budget.can_preempt_step(
            ar_compute_total_ms=self._session_ar_ms,
            predicted_ar_step_ms=ema_ar,
        ):
            return 0

        if not step_boundary:
            chunk = self.adaptive_chunk_layers(min(self.config.max_ar_batch_size, n_active))
            if (int(layer_idx) + 1) % max(1, chunk) != 0:
                return 0
            if not self.should_yield(now_s, ema_l):
                return 0

        return self.service_ar_slice(force_all=step_boundary)

    def service_ar_slice(self, *, force_all: bool = False) -> int:
        """Execute one EDF-selected microbatch of AR decode steps, returning steps executed."""
        t0 = time.perf_counter()
        with self._lock:
            snapshot = list(self._active_tasks)
        if not snapshot:
            return 0

        due_idxs = self.select_due_indices(t0, snapshot, force_all=force_all)
        if not due_idxs:
            return 0
        # Guard 2: bound AR microbatch width.
        due_tasks = [snapshot[i] for i in due_idxs[: self.config.max_ar_batch_size]]
        prepared_due = [t for t in due_tasks if t.prepared or t.prepare_fn is None]
        unprepared_due = [t for t in due_tasks if (not t.prepared and t.prepare_fn is not None)]
        steps_done = 0
        decode_steps_done = 0
        decode_dt_ms = 0.0
        completed: list[ArDecodeTask] = []

        def _finish_or_fail(task: ArDecodeTask, tok_id: int, is_done: bool, ts: float, bw: int) -> None:
            task.generated_tokens.append(int(tok_id))
            task.token_timestamps_s.append(ts)
            task.last_step_s = ts
            task.max_batch_width = max(task.max_batch_width, int(bw))
            if is_done or len(task.generated_tokens) >= task.max_tokens:
                if task.finalize_fn is not None:
                    task.final_result = dict(task.finalize_fn(task.generated_tokens))
                task.final_result.setdefault("batch_width", task.max_batch_width)
                task.finished = True
                completed.append(task)

        def _handle_task_exc(task: ArDecodeTask, exc: Exception) -> None:
            # Guard 4: clean KV rollback on OOM so session can retry or fail cleanly.
            if is_oom_exception(exc) and task.rollback_fn is not None:
                try:
                    task.rollback_fn()
                except Exception:
                    pass
            task.error = f"{type(exc).__name__}: {exc}"
            task.finished = True
            completed.append(task)

        # Guard 3: strictly 1 decode step per task per yield slice (all GPU work runs on main thread).
        # Phase 1: run coalesced decode microbatch for already-prepared tasks FIRST (never stalled by prefill).
        self._in_ar_yield = True
        try:
            if prepared_due:
                t_dec0 = time.perf_counter()
                grouped: dict[int, list[ArDecodeTask]] = {}
                singles: list[ArDecodeTask] = []
                for task in prepared_due:
                    if task.batch_key is not None and task.batch_step_fn is not None and task.batch_handle is not None:
                        grouped.setdefault(id(task.batch_key), []).append(task)
                    else:
                        singles.append(task)
                for grp in grouped.values():
                    if len(grp) >= 2:
                        step_fn = grp[0].batch_step_fn
                        assert step_fn is not None
                        try:
                            results = step_fn([t.batch_handle for t in grp])
                            ts = time.perf_counter()
                            bw = len(grp)
                            for task, (tok_id, is_done) in zip(grp, results):
                                steps_done += 1
                                decode_steps_done += 1
                                try:
                                    _finish_or_fail(task, tok_id, is_done, ts, bw)
                                except Exception as exc:
                                    _handle_task_exc(task, exc)
                        except Exception as exc:
                            for task in grp:
                                _handle_task_exc(task, exc)
                    else:
                        singles.extend(grp)
                for task in singles:
                    try:
                        assert task.step_fn is not None
                        tok_id, is_done = task.step_fn()
                        ts = time.perf_counter()
                        steps_done += 1
                        decode_steps_done += 1
                        _finish_or_fail(task, tok_id, is_done, ts, 1)
                    except Exception as exc:
                        _handle_task_exc(task, exc)
                decode_dt_ms = (time.perf_counter() - t_dec0) * 1000.0

            # Phase 2: prepare at most 1 newly arrived task per yield slice (or all when draining idle ARs)
            # so ViT/prefill bursts never stall active decode tasks or poison decode EMA.
            has_live_prepared = any(not t.finished for t in prepared_due)
            prep_limit = len(unprepared_due) if (force_all and not has_live_prepared) else min(1, len(unprepared_due))
            for task in unprepared_due[:prep_limit]:
                try:
                    assert task.prepare_fn is not None
                    it = task.prepare_fn()
                    task.step_fn = it["step_fn"]
                    if task.rollback_fn is None:
                        task.rollback_fn = it.get("rollback_fn")
                    if task.finalize_fn is None:
                        task.finalize_fn = it.get("finalize_fn")
                    task.batch_key = it.get("batch_key")
                    task.batch_handle = it.get("batch_handle")
                    task.batch_step_fn = it.get("batch_step_fn")
                    task.prepared = True
                    assert task.step_fn is not None
                    t_s0 = time.perf_counter()
                    tok_id, is_done = task.step_fn()
                    ts = time.perf_counter()
                    steps_done += 1
                    if decode_steps_done == 0:
                        decode_steps_done += 1
                        decode_dt_ms += (ts - t_s0) * 1000.0
                    _finish_or_fail(task, tok_id, is_done, ts, 1)
                except Exception as exc:
                    _handle_task_exc(task, exc)
        finally:
            self._in_ar_yield = False

        dt_ms = (time.perf_counter() - t0) * 1000.0
        if steps_done > 0:
            if decode_steps_done > 0:
                self._lib.cf_edf_record_ar_batch(self._edf, float(decode_dt_ms), decode_steps_done)
            self.yields_total += 1
            self.yield_time_ms_total += dt_ms
            self._session_ar_ms += dt_ms
            self.ar_steps_executed += steps_done

        if completed:
            with self._lock:
                for task in completed:
                    if task in self._active_tasks:
                        self._active_tasks.remove(task)
                    task.done_event.set()
        self._last_layer_t = time.perf_counter()
        return steps_done

    def drain_all_ar(self) -> int:
        """Drain all queued AR tasks to completion when no DiT is active."""
        total = 0
        while self.pending_ar_count() > 0:
            n = self.service_ar_slice(force_all=True)
            if n == 0:
                break
            total += n
        return total

    def get_emas(self) -> tuple[float, float]:
        ema_l = ctypes.c_double(0.0)
        ema_ar = ctypes.c_double(0.0)
        self._lib.cf_edf_get_emas(self._edf, ctypes.byref(ema_l), ctypes.byref(ema_ar))
        return float(ema_l.value), float(ema_ar.value)
