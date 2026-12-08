"""Deep `PreemptionController` driving C++17 `EdfScheduler` (`cf_edf_*`) for sub-step AR-during-DiT preemption.

Implements Algorithm 1 (adaptive k-layer chunking + EDF microbatching) with 4 default safety guards:
1. Mid-step HBM headroom gate before admitting AR waves.
2. Bounded AR microbatch width (`max_ar_batch_size`).
3. Single-step decode ceiling per yield slice.
4. Clean KV rollback if an AR microbatch hits OOM.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import ctypes
from dataclasses import dataclass, field
import threading
import time
from typing import Any

from .._ffi import control_lib
from ..config import PreemptConfig
from ..telemetry import is_oom_exception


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


class PreemptionController:
    """Unified sub-step preemption controller for BAGEL (28 layers) and InternVL-U (20 blocks)."""

    def __init__(
        self,
        config: PreemptConfig,
        *,
        num_layers: int = 28,
        init_layer_ms: float = 10.5,
        init_ar_step_ms: float = 40.0,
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
        self.yields_total = 0
        self.yield_time_ms_total = 0.0
        self.ar_steps_executed = 0

    def close(self) -> None:
        h, self._edf = self._edf, None
        if h:
            self._lib.cf_edf_destroy(h)

    def __del__(self) -> None:
        self.close()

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
        return float(self._lib.cf_edf_record_layer(self._edf, float(dt_ms)))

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
        now_s = time.perf_counter()
        if self._last_layer_t > 0.0 and not step_boundary:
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

        if not step_boundary:
            chunk = self.adaptive_chunk_layers(min(self.config.max_ar_batch_size, n_active))
            if (int(layer_idx) + 1) % max(1, chunk) != 0:
                return 0
            ema_l, _ = self.get_emas()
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
        steps_done = 0
        completed: list[ArDecodeTask] = []

        # Guard 3: strictly 1 decode step per task per yield slice (all GPU work runs on main thread).
        for task in due_tasks:
            try:
                if not task.prepared and task.prepare_fn is not None:
                    it = task.prepare_fn()
                    task.step_fn = it["step_fn"]
                    if task.rollback_fn is None:
                        task.rollback_fn = it.get("rollback_fn")
                    if task.finalize_fn is None:
                        task.finalize_fn = it.get("finalize_fn")
                    task.prepared = True
                assert task.step_fn is not None
                tok_id, is_done = task.step_fn()
                ts = time.perf_counter()
                task.generated_tokens.append(int(tok_id))
                task.token_timestamps_s.append(ts)
                task.last_step_s = ts
                steps_done += 1
                if is_done or len(task.generated_tokens) >= task.max_tokens:
                    if task.finalize_fn is not None:
                        task.final_result = dict(task.finalize_fn(task.generated_tokens))
                    task.finished = True
                    completed.append(task)
            except Exception as exc:
                # Guard 4: clean KV rollback on OOM so session can retry or fail cleanly.
                if is_oom_exception(exc) and task.rollback_fn is not None:
                    try:
                        task.rollback_fn()
                    except Exception:
                        pass
                task.error = f"{type(exc).__name__}: {exc}"
                task.finished = True
                completed.append(task)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        if steps_done > 0:
            self._lib.cf_edf_record_ar_batch(self._edf, float(dt_ms), steps_done)
            self.yields_total += 1
            self.yield_time_ms_total += dt_ms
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
