"""Deep `PreemptionController` driving C++17 `EdfScheduler` (`cf_edf_*`) for zero-knob sub-step AR-during-DiT preemption.

One principle, two rules, one feasibility theorem:
- Principle: yield only at arithmetic-invariant DiT boundaries (layer exit and post-attention / pre-MLP).
- Rule 1 (latest safe boundary): yield iff `now + hat_t_seg + hat_t_ar(B_act) + t_grd >= min_j d_j`.
- Rule 2 (deadline-precedence coalescing): coalesce follower j iff `d_j < now + hat_t_ar(|S|) + D_ar^lead`
  without breaking a solo-feasible leader or exceeding analytical `B_max`.
- Online estimation: RFC 6298 (alpha=1/8, beta=1/4, K=4) with first-sample initialization and token-normalized
  DiT segment / prefill rates; zero hand-tuned priors or guard constants.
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

from .._ffi import CfEdfDiagnosticsC, control_lib
from ..config import PreemptConfig
from ..telemetry import is_oom_exception

SEG_LAYER = 0
SEG_ATTN = 1
SEG_MLP = 2
MAX_KERNEL_BATCH_CAP = 16


def _hw_to_query_tokens(hw_key: int | tuple[int, int] | None) -> int:
    """Convert spatial `(H, W)` resolution to latent-grid token count for token-normalized DiT timing."""
    if hw_key is None:
        return 1
    if isinstance(hw_key, tuple):
        h, w = max(1, int(hw_key[0])), max(1, int(hw_key[1]))
    else:
        edge = max(1, int(hw_key))
        h = w = edge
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
        num_layers: int = 28,
        headroom_ok_fn: Callable[[], bool] | None = None,
        hbm_batch_cap_fn: Callable[[], int] | None = None,
        has_sublayer_boundaries: bool = False,
    ) -> None:
        self.config = config
        self.num_layers = max(1, int(num_layers))
        self._headroom_ok_fn = headroom_ok_fn
        self._hbm_batch_cap_fn = hbm_batch_cap_fn
        self._has_sublayer_boundaries = bool(has_sublayer_boundaries)
        self._lib = control_lib()
        hard_cap = int(config.max_ar_batch_size) if config.max_ar_batch_size is not None else 0
        self._edf = self._lib.cf_edf_create(self.num_layers, float(config.tpot_slo_ms), hard_cap)
        if not self._edf:
            raise RuntimeError("cf_edf_create returned null")

        self._lock = threading.Lock()
        self._active_tasks: list[ArDecodeTask] = []
        self._last_boundary_t = 0.0
        self._saw_post_attn_in_layer = False
        self._active_n_tokens = 1
        self._in_ar_yield = False
        self._pending_cuda_events: list[tuple[int, Any, Any, int]] = []
        self.yields_total = 0
        self.yield_time_ms_total = 0.0
        self.ar_steps_executed = 0

    @property
    def in_ar_yield(self) -> bool:
        return self._in_ar_yield

    @property
    def has_sublayer_boundaries(self) -> bool:
        return self._has_sublayer_boundaries

    def set_sublayer_boundaries(self, enabled: bool) -> None:
        self._has_sublayer_boundaries = bool(enabled)

    def close(self) -> None:
        h, self._edf = self._edf, None
        if h:
            self._lib.cf_edf_destroy(h)

    def __del__(self) -> None:
        self.close()

    def _effective_hbm_batch_cap(self) -> int:
        if self._hbm_batch_cap_fn is None:
            return 0
        try:
            return max(1, int(self._hbm_batch_cap_fn()))
        except Exception:
            return 0

    def record_segment_ms(self, seg_kind: int, dt_ms: float, n_tokens: int = 0) -> float:
        n = int(n_tokens) if int(n_tokens) > 0 else self._active_n_tokens
        return float(self._lib.cf_edf_record_segment(self._edf, int(seg_kind), float(dt_ms), max(1, n)))

    def predicted_segment_ms(self, seg_kind: int, n_tokens: int = 0) -> float:
        n = int(n_tokens) if int(n_tokens) > 0 else self._active_n_tokens
        return float(self._lib.cf_edf_predicted_segment_ms(self._edf, int(seg_kind), max(1, n)))

    def record_ar_batch_ms(self, dt_ms: float, batch_width: int) -> float:
        return float(self._lib.cf_edf_record_ar_batch(self._edf, float(dt_ms), max(1, int(batch_width))))

    def predicted_ar_step_ms(self, batch_width: int = 1) -> float:
        return float(self._lib.cf_edf_predicted_ar_step_ms(self._edf, max(1, int(batch_width))))

    def record_prefill_ms(self, dt_ms: float, n_in_tokens: int = 1) -> float:
        return float(self._lib.cf_edf_record_prefill(self._edf, float(dt_ms), max(1, int(n_in_tokens))))

    def predicted_prefill_ms(self, n_in_tokens: int = 1) -> float:
        return float(self._lib.cf_edf_predicted_prefill_ms(self._edf, max(1, int(n_in_tokens))))

    def guard_ms(self, seg_kind: int = SEG_LAYER) -> float:
        return float(self._lib.cf_edf_guard_ms(self._edf, int(seg_kind)))

    def prefill_guard_ms(self) -> float:
        return float(self._lib.cf_edf_prefill_guard_ms(self._edf))

    def analytical_max_batch(
        self, *, override_tpot_slo_ms: float = -1.0, hbm_batch_cap: int | None = None
    ) -> int:
        cap = self._effective_hbm_batch_cap() if hbm_batch_cap is None else max(0, int(hbm_batch_cap))
        return int(self._lib.cf_edf_analytical_max_batch(self._edf, float(override_tpot_slo_ms), cap))

    def diagnostics(self) -> dict[str, Any]:
        c_diag = CfEdfDiagnosticsC()
        self._lib.cf_edf_get_diagnostics(self._edf, ctypes.byref(c_diag))
        return {
            "seg_c_ms_per_tok": [float(c_diag.seg_c_ms_per_tok[i]) for i in range(3)],
            "seg_sigma_ms": [float(c_diag.seg_sigma_ms[i]) for i in range(3)],
            "seg_init": [bool(c_diag.seg_init[i]) for i in range(3)],
            "ar_a_ms": float(c_diag.ar_a_ms),
            "ar_b_ms": float(c_diag.ar_b_ms),
            "ar_sigma_ms": float(c_diag.ar_sigma_ms),
            "ar_a_init": bool(c_diag.ar_a_init),
            "ar_b_init": bool(c_diag.ar_b_init),
            "pre_c_ms_per_tok": float(c_diag.pre_c_ms_per_tok),
            "pre_sigma_ms": float(c_diag.pre_sigma_ms),
            "pre_init": bool(c_diag.pre_init),
            "guard_layer_ms": float(c_diag.guard_layer_ms),
            "guard_attn_ms": float(c_diag.guard_attn_ms),
            "guard_mlp_ms": float(c_diag.guard_mlp_ms),
            "guard_prefill_ms": float(c_diag.guard_prefill_ms),
        }

    def record_segment_cuda_events(
        self, seg_kind: int, ev_start: Any, ev_end: Any, *, n_tokens: int = 0
    ) -> None:
        """Queue non-blocking CUDA timing events for `seg_kind` and drain already-completed events."""
        eff_n = int(n_tokens) if int(n_tokens) > 0 else self._active_n_tokens
        self._pending_cuda_events.append((int(seg_kind), ev_start, ev_end, max(1, eff_n)))
        self._drain_completed_cuda_events()

    def _drain_completed_cuda_events(self) -> None:
        if not self._pending_cuda_events:
            return
        remaining: list[tuple[int, Any, Any, int]] = []
        for seg_kind, ev0, ev1, n_tok in self._pending_cuda_events:
            try:
                if ev1.query():
                    dt = float(ev0.elapsed_time(ev1))
                    if math.isfinite(dt) and dt >= 0.0:
                        self.record_segment_ms(seg_kind, dt, n_tok)
                else:
                    remaining.append((seg_kind, ev0, ev1, n_tok))
            except Exception:
                pass
        self._pending_cuda_events = remaining

    @contextmanager
    def dit_session(
        self,
        *,
        hw_key: tuple[int, int] | None = None,
        n_tokens: int = 0,
    ) -> Iterator["PreemptionController"]:
        """Scope one DiT execution, setting token-normalized query count without resolution buckets."""
        prev_n = self._active_n_tokens
        if int(n_tokens) > 0:
            self._active_n_tokens = int(n_tokens)
        elif hw_key is not None:
            self._active_n_tokens = _hw_to_query_tokens(hw_key)
        self._last_boundary_t = time.perf_counter()
        self._saw_post_attn_in_layer = False
        try:
            yield self
        finally:
            self._drain_completed_cuda_events()
            self._active_n_tokens = prev_n

    def submit_ar(self, task: ArDecodeTask) -> None:
        """Enqueue an interactive AR task to be serviced during DiT yields."""
        with self._lock:
            self._active_tasks.append(task)

    def pending_ar_count(self) -> int:
        with self._lock:
            return len(self._active_tasks)

    def select_due_indices(
        self, now_s: float, tasks: Sequence[ArDecodeTask], *, hbm_batch_cap: int | None = None
    ) -> list[int]:
        n = len(tasks)
        if n == 0:
            return []
        dls = (ctypes.c_double * n)(*(t.next_deadline_s() for t in tasks))
        slos = (ctypes.c_double * n)(*(float(t.tpot_slo_ms) for t in tasks))
        due = (ctypes.c_size_t * n)()
        deferred = (ctypes.c_size_t * n)()
        n_due = ctypes.c_size_t(0)
        n_def = ctypes.c_size_t(0)
        cap = self._effective_hbm_batch_cap() if hbm_batch_cap is None else max(0, int(hbm_batch_cap))
        self._lib.cf_edf_select_microbatch(
            self._edf,
            float(now_s),
            dls,
            slos,
            n,
            cap,
            due,
            ctypes.byref(n_due),
            deferred,
            ctypes.byref(n_def),
        )
        return [int(due[i]) for i in range(int(n_due.value))]

    def should_yield(
        self, now_s: float, *, next_seg_kind: int = SEG_LAYER, n_tokens: int = 0
    ) -> bool:
        """Rule 1 (latest safe boundary) across both active decode tasks and pending prefills."""
        if not self.config.enabled:
            return False
        eff_n = int(n_tokens) if int(n_tokens) > 0 else self._active_n_tokens
        with self._lock:
            if not self._active_tasks:
                return False
            prepared = [t for t in self._active_tasks if t.prepared or t.prepare_fn is None]
            unprepared = [t for t in self._active_tasks if (not t.prepared and t.prepare_fn is not None)]
        if prepared:
            earliest_dec = min(t.next_deadline_s() for t in prepared)
            max_b = self.analytical_max_batch()
            width = min(max_b, len(prepared))
            if (
                int(
                    self._lib.cf_edf_should_yield(
                        self._edf, float(now_s), float(earliest_dec), int(next_seg_kind), max(1, eff_n), width
                    )
                )
                != 0
            ):
                return True
        if unprepared:
            urgent_pre = min(unprepared, key=lambda t: t.next_deadline_s())
            if (
                int(
                    self._lib.cf_edf_should_yield_prefill(
                        self._edf,
                        float(now_s),
                        float(urgent_pre.next_deadline_s()),
                        int(next_seg_kind),
                        max(1, eff_n),
                        max(1, int(urgent_pre.n_in_tokens)),
                    )
                )
                != 0
            ):
                return True
        return False

    def maybe_yield(
        self,
        layer_idx: int,
        *,
        step_boundary: bool = False,
        boundary: str = "post_layer",
        n_tokens: int = 0,
    ) -> int:
        """Yield check at every arithmetic-invariant DiT boundary (`post_attn`, `post_layer`, or `step_boundary`)."""
        del layer_idx
        if self._in_ar_yield:
            return 0
        self._drain_completed_cuda_events()
        eff_n = int(n_tokens) if int(n_tokens) > 0 else self._active_n_tokens
        if int(n_tokens) > 0:
            self._active_n_tokens = int(n_tokens)

        now_s = time.perf_counter()
        if self._last_boundary_t > 0.0 and not step_boundary and not self._pending_cuda_events:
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
        # Guard: never admit mid-step AR when HBM headroom is exhausted.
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
        """Execute one deadline-precedence AR microbatch + EDF-admitted prefills, returning steps executed."""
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
        due_prepared: list[ArDecodeTask] = []
        if prepared:
            due_idxs = self.select_due_indices(t0, prepared, hbm_batch_cap=hbm_cap)
            due_prepared = [prepared[i] for i in due_idxs]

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
            # Clean KV rollback on OOM so session can retry or fail cleanly.
            if is_oom_exception(exc) and task.rollback_fn is not None:
                try:
                    task.rollback_fn()
                except Exception:
                    pass
            task.error = f"{type(exc).__name__}: {exc}"
            task.finished = True
            completed.append(task)

        # Strictly 1 decode step per task per yield slice (all GPU work runs on the main GPU thread).
        # Phase 1: run deadline-precedence coalesced decode microbatch for prepared tasks.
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

            # Phase 2: EDF prefill admission (no per-yield constant cap; zero prefill contamination of decode EMA).
            live_decodes = [t for t in prepared if not t.finished]
            for task in unprepared:
                now_p = time.perf_counter()
                earliest_dec_dl = min((t.next_deadline_s() for t in live_decodes), default=math.inf)
                admit = (
                    int(
                        self._lib.cf_edf_should_admit_prefill(
                            self._edf,
                            float(now_p),
                            float(task.next_deadline_s()),
                            max(1, int(task.n_in_tokens)),
                            float(earliest_dec_dl),
                            len(live_decodes),
                        )
                    )
                    != 0
                )
                if not admit:
                    continue
                try:
                    assert task.prepare_fn is not None
                    t_pre0 = time.perf_counter()
                    it = task.prepare_fn()
                    pre_dt_ms = (time.perf_counter() - t_pre0) * 1000.0
                    self.record_prefill_ms(pre_dt_ms, max(1, int(task.n_in_tokens)))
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
                    step0_dt_ms = (ts - t_s0) * 1000.0
                    steps_done += 1
                    if decode_steps_done == 0:
                        self.record_ar_batch_ms(step0_dt_ms, 1)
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
            self.ar_steps_executed += steps_done

        if completed:
            with self._lock:
                for task in completed:
                    if task in self._active_tasks:
                        self._active_tasks.remove(task)
                    task.done_event.set()
        self._last_boundary_t = time.perf_counter()
        return steps_done

    def drain_all_ar(self) -> int:
        """Drain all queued AR tasks to completion when no DiT is active."""
        total = 0
        while self.pending_ar_count() > 0:
            n = self.service_ar_slice()
            if n == 0:
                break
            total += n
        return total
