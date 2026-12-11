"""Deep `PreemptionController` driving C++17 `_control.EdfScheduler` for zero-knob sub-step AR-during-DiT preemption."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any

from . import control_ext
from .config import PreemptConfig
from .telemetry import is_oom_exception

SEG_LAYER = 0
SEG_ATTN = 1
SEG_MLP = 2


def _seg_kind(seg: int) -> Any:
    c = control_ext()
    if seg == SEG_ATTN:
        return c.SegmentKind.ATTN
    if seg == SEG_MLP:
        return c.SegmentKind.MLP
    return c.SegmentKind.LAYER


def _hw_to_query_tokens(hw_key: int | tuple[int, int] | None) -> int:
    if hw_key is None:
        return 1
    if isinstance(hw_key, tuple):
        h, w = max(1, int(hw_key[0])), max(1, int(hw_key[1]))
    else:
        h = w = max(1, int(hw_key))
    return max(1, max(1, h // 16) * max(1, w // 16))


@dataclass
class ArDecodeTask:
    """One interactive autoregressive request managed by `PreemptionController`."""

    req_id: str
    ctx_id: str
    max_tokens: int
    tpot_slo_ms: float
    ttft_slo_ms: float = 250.0
    n_in_tokens: int = 1
    step_fn: Callable[[], tuple[int, bool]] | None = None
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
        if not self.prepared and self.prepare_fn is not None:
            return self.arrival_s + (self.ttft_slo_ms / 1000.0)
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
    """Unified zero-knob sub-step preemption controller for BAGEL (layer + sublayer) and InternVL-U (block)."""

    def __init__(
        self,
        config: PreemptConfig,
        *,
        headroom_ok_fn: Callable[[], bool] | None = None,
        hbm_batch_cap_fn: Callable[[], int] | None = None,
        has_sublayer_boundaries: bool = False,
    ) -> None:
        self.config = config
        self._headroom_ok_fn = headroom_ok_fn
        self._hbm_batch_cap_fn = hbm_batch_cap_fn
        self._has_sublayer_boundaries = bool(has_sublayer_boundaries)
        hard_cap = int(config.max_ar_batch_size) if config.max_ar_batch_size is not None else 0
        self._edf = control_ext().EdfScheduler(float(config.tpot_slo_ms), hard_cap)

        self._lock = threading.Lock()
        self._active_tasks: list[ArDecodeTask] = []
        self._last_boundary_t = 0.0
        self._saw_post_attn_in_layer = False
        self._cuda_timing_active = False
        self._active_n_tokens = 1
        self._in_ar_yield = False
        self._pending_cuda_events: deque[tuple[int, Any, Any, int]] = deque()
        self.yields_total = 0
        self.yield_time_ms_total = 0.0

    @property
    def in_ar_yield(self) -> bool:
        return self._in_ar_yield

    @property
    def has_sublayer_boundaries(self) -> bool:
        return self._has_sublayer_boundaries

    def set_sublayer_boundaries(self, enabled: bool) -> None:
        self._has_sublayer_boundaries = bool(enabled)

    def close(self) -> None:
        return None

    def _effective_hbm_batch_cap(self) -> int:
        if self._hbm_batch_cap_fn is None:
            return 0
        try:
            return max(1, int(self._hbm_batch_cap_fn()))
        except Exception:
            return 0

    def record_segment_ms(self, seg_kind: int, dt_ms: float, n_tokens: int = 0) -> float:
        n = int(n_tokens) if int(n_tokens) > 0 else self._active_n_tokens
        return float(self._edf.record_segment_sample(_seg_kind(seg_kind), float(dt_ms), max(1, n)))

    def predicted_segment_ms(self, seg_kind: int, n_tokens: int = 0) -> float:
        n = int(n_tokens) if int(n_tokens) > 0 else self._active_n_tokens
        return float(self._edf.predicted_segment_ms(_seg_kind(seg_kind), max(1, n)))

    def record_ar_batch_ms(self, dt_ms: float, batch_width: int) -> float:
        return float(self._edf.record_ar_batch_sample(float(dt_ms), max(1, int(batch_width))))

    def predicted_ar_step_ms(self, batch_width: int = 1) -> float:
        return float(self._edf.predicted_ar_step_ms(max(1, int(batch_width))))

    def record_prefill_ms(self, dt_ms: float, n_in_tokens: int = 1) -> float:
        return float(self._edf.record_prefill_sample(float(dt_ms), max(1, int(n_in_tokens))))

    def guard_ms(self, seg_kind: int = SEG_LAYER) -> float:
        return float(self._edf.guard_ms(_seg_kind(seg_kind)))

    def analytical_max_batch(
        self, *, override_tpot_slo_ms: float = -1.0, hbm_batch_cap: int | None = None
    ) -> int:
        cap = self._effective_hbm_batch_cap() if hbm_batch_cap is None else max(0, int(hbm_batch_cap))
        return int(self._edf.analytical_max_batch(float(override_tpot_slo_ms), cap))

    def diagnostics(self) -> dict[str, Any]:
        return dict(self._edf.diagnostics().as_dict())

    def record_segment_cuda_events(
        self, seg_kind: int, ev_start: Any, ev_end: Any, *, n_tokens: int = 0
    ) -> None:
        eff_n = int(n_tokens) if int(n_tokens) > 0 else self._active_n_tokens
        self._cuda_timing_active = True
        self._pending_cuda_events.append((int(seg_kind), ev_start, ev_end, max(1, eff_n)))
        self._drain_completed_cuda_events()

    def _drain_completed_cuda_events(self) -> None:
        while self._pending_cuda_events:
            seg_kind, ev0, ev1, n_tok = self._pending_cuda_events[0]
            try:
                if not ev1.query():
                    break
                self._pending_cuda_events.popleft()
                dt = float(ev0.elapsed_time(ev1))
                if math.isfinite(dt) and dt >= 0.0:
                    self.record_segment_ms(seg_kind, dt, n_tok)
            except Exception:
                self._pending_cuda_events.popleft()

    @contextmanager
    def dit_session(
        self,
        *,
        hw_key: tuple[int, int] | None = None,
        n_tokens: int = 0,
    ) -> Iterator["PreemptionController"]:
        prev_n = self._active_n_tokens
        prev_cuda_timing = self._cuda_timing_active
        if int(n_tokens) > 0:
            self._active_n_tokens = int(n_tokens)
        elif hw_key is not None:
            self._active_n_tokens = _hw_to_query_tokens(hw_key)
        self._last_boundary_t = time.perf_counter()
        self._saw_post_attn_in_layer = False
        self._cuda_timing_active = False
        try:
            yield self
        finally:
            self._drain_completed_cuda_events()
            self._active_n_tokens = prev_n
            self._cuda_timing_active = prev_cuda_timing

    def submit_ar(self, task: ArDecodeTask) -> None:
        with self._lock:
            self._active_tasks.append(task)

    def pending_ar_count(self) -> int:
        with self._lock:
            return len(self._active_tasks)

    def select_due_indices(
        self, now_s: float, tasks: Sequence[ArDecodeTask], *, hbm_batch_cap: int | None = None
    ) -> list[int]:
        if not tasks:
            return []
        cap = self._effective_hbm_batch_cap() if hbm_batch_cap is None else max(0, int(hbm_batch_cap))
        due, _deferred = self._edf.select_microbatch(
            float(now_s),
            [float(t.next_deadline_s()) for t in tasks],
            [float(t.tpot_slo_ms) for t in tasks],
            cap,
        )
        return [int(i) for i in due]

    def should_yield(
        self, now_s: float, *, next_seg_kind: int = SEG_LAYER, n_tokens: int = 0
    ) -> bool:
        if not self.config.enabled:
            return False
        eff_n = int(n_tokens) if int(n_tokens) > 0 else self._active_n_tokens
        with self._lock:
            if not self._active_tasks:
                return False
            prepared = [t for t in self._active_tasks if t.prepared or t.prepare_fn is None]
            unprepared = [t for t in self._active_tasks if (not t.prepared and t.prepare_fn is not None)]
        sk = _seg_kind(next_seg_kind)
        if prepared:
            earliest_dec = min(t.next_deadline_s() for t in prepared)
            width = min(self.analytical_max_batch(), len(prepared))
            if self._edf.should_yield(float(now_s), float(earliest_dec), sk, max(1, eff_n), width):
                return True
        if unprepared:
            urgent_pre = min(unprepared, key=lambda t: t.next_deadline_s())
            if self._edf.should_yield_for_prefill(
                float(now_s),
                float(urgent_pre.next_deadline_s()),
                sk,
                max(1, eff_n),
                max(1, int(urgent_pre.n_in_tokens)),
            ):
                return True
        return False

    def maybe_yield(
        self,
        *,
        step_boundary: bool = False,
        boundary: str = "post_layer",
        n_tokens: int = 0,
    ) -> int:
        if self._in_ar_yield:
            return 0
        self._drain_completed_cuda_events()
        eff_n = int(n_tokens) if int(n_tokens) > 0 else self._active_n_tokens
        if int(n_tokens) > 0:
            self._active_n_tokens = int(n_tokens)

        now_s = time.perf_counter()
        if self._last_boundary_t > 0.0 and not step_boundary and not self._cuda_timing_active:
            dt_ms = max(0.0, (now_s - self._last_boundary_t) * 1000.0)
            if boundary == "post_attn":
                self.record_segment_ms(SEG_ATTN, dt_ms, eff_n)
            elif self._saw_post_attn_in_layer:
                self.record_segment_ms(SEG_MLP, dt_ms, eff_n)
            else:
                self.record_segment_ms(SEG_LAYER, dt_ms, eff_n)
        if boundary == "post_attn":
            self._saw_post_attn_in_layer = True
        elif boundary == "post_layer" or step_boundary:
            self._saw_post_attn_in_layer = False
        self._last_boundary_t = now_s

        if not self.config.enabled:
            return 0
        if self.config.mode == "step_preemptive" and not step_boundary:
            return 0
        if self._headroom_ok_fn is not None and not self._headroom_ok_fn():
            return 0

        with self._lock:
            has_active = bool(self._active_tasks)
        if not has_active:
            return 0

        if not step_boundary:
            next_seg = (
                SEG_MLP
                if boundary == "post_attn"
                else (SEG_ATTN if self._has_sublayer_boundaries else SEG_LAYER)
            )
            if not self.should_yield(now_s, next_seg_kind=next_seg, n_tokens=eff_n):
                return 0

        return self.service_ar_slice()

    def service_ar_slice(self) -> int:
        t0 = time.perf_counter()
        with self._lock:
            snapshot = list(self._active_tasks)
        if not snapshot:
            return 0

        prepared = [t for t in snapshot if t.prepared or t.prepare_fn is None]
        unprepared = sorted(
            (t for t in snapshot if (not t.prepared and t.prepare_fn is not None)),
            key=lambda t: t.next_deadline_s(),
        )
        hbm_cap = self._effective_hbm_batch_cap()
        due_prepared = (
            [prepared[i] for i in self.select_due_indices(t0, prepared, hbm_batch_cap=hbm_cap)] if prepared else []
        )

        steps_done = 0
        decode_steps_done = 0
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
            if is_oom_exception(exc) and task.rollback_fn is not None:
                try:
                    task.rollback_fn()
                except Exception:
                    pass
            task.error = f"{type(exc).__name__}: {exc}"
            task.finished = True
            completed.append(task)

        self._in_ar_yield = True
        try:
            if due_prepared:
                t_dec0 = time.perf_counter()
                grouped: dict[int, list[ArDecodeTask]] = {}
                singles: list[ArDecodeTask] = []
                for task in due_prepared:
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
                if decode_steps_done > 0:
                    self.record_ar_batch_ms(decode_dt_ms, decode_steps_done)

            live_decodes = [t for t in prepared if not t.finished]
            for task in unprepared:
                now_p = time.perf_counter()
                earliest_dec_dl = min((t.next_deadline_s() for t in live_decodes), default=math.inf)
                if not self._edf.should_admit_prefill(
                    float(now_p),
                    float(task.next_deadline_s()),
                    max(1, int(task.n_in_tokens)),
                    float(earliest_dec_dl),
                    len(live_decodes),
                ):
                    continue
                try:
                    assert task.prepare_fn is not None
                    t_pre0 = time.perf_counter()
                    it = task.prepare_fn()
                    self.record_prefill_ms((time.perf_counter() - t_pre0) * 1000.0, max(1, int(task.n_in_tokens)))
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
                        self.record_ar_batch_ms((ts - t_s0) * 1000.0, 1)
                    _finish_or_fail(task, tok_id, is_done, ts, 1)
                    if not task.finished:
                        live_decodes.append(task)
                except Exception as exc:
                    _handle_task_exc(task, exc)
        finally:
            self._in_ar_yield = False

        dt_ms = (time.perf_counter() - t0) * 1000.0
        if steps_done > 0:
            self.yields_total += 1
            self.yield_time_ms_total += dt_ms

        if completed:
            with self._lock:
                for task in completed:
                    if task in self._active_tasks:
                        self._active_tasks.remove(task)
                    task.done_event.set()
        self._last_boundary_t = time.perf_counter()
        return steps_done

    def drain_all_ar(self) -> int:
        total = 0
        while True:
            before = self.pending_ar_count()
            if before <= 0:
                break
            n = self.service_ar_slice()
            total += n
            if n == 0 and self.pending_ar_count() >= before:
                break
        return total
