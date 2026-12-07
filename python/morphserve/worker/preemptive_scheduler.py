"""MorphServe Module 4: Deterministic Layer-Chunk & Step-Preemptive Unified AR+DiT Scheduler."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager, nullcontext
import ctypes
from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable

from morphserve._core import get_core_lib

from .bagel_interceptor import BagelExecutionInterceptor, _sync_cuda_if_present


def _record_cuda_timing_event(device: Any) -> Any | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    if device is not None and (
        (isinstance(device, int) and device < 0)
        or (not isinstance(device, int) and not (str(device).startswith("cuda") or getattr(device, "type", None) == "cuda"))
    ):
        return None
    ev = torch.cuda.Event(enable_timing=True)
    ev.record(torch.cuda.current_stream(device))
    return ev


@dataclass
class ArDecodeTask:
    """One interactive autoregressive text decoding request managed by the unified scheduler."""

    req_id: str
    kv_cache: Any
    curr_tokens: Any
    pos_ids: Any
    max_tokens: int
    end_token_id: int | None
    tpot_slo_ms: float
    arrival_time_s: float = 0.0
    generated_token_ids: list[int] = field(default_factory=list)
    token_timestamps_s: list[float] = field(default_factory=list)
    last_step_time_s: float = 0.0
    finished: bool = False
    max_batch_width: int = 1
    dit_stall_charge_ms: float = 0.0
    _curr_tok_int: int | None = field(default=None, repr=False)
    _prefill_cuda_events: tuple[Any, Any, float] | None = field(default=None, repr=False)

    def resolved_dit_stall_charge_ms(self) -> float:
        total = float(self.dit_stall_charge_ms)
        ev_info = self._prefill_cuda_events
        if ev_info is not None:
            ev0, ev1, wall_ms = ev_info
            try:
                if callable(getattr(ev1, "query", None)) and not ev1.query():
                    ev1.synchronize()
                gpu_ms = max(0.0, float(ev0.elapsed_time(ev1)))
                if gpu_ms > wall_ms:
                    total += gpu_ms - wall_ms
                    self.dit_stall_charge_ms = total
            except Exception:
                pass
            finally:
                self._prefill_cuda_events = None
        return total

    def next_deadline_s(self) -> float:
        base = self.last_step_time_s if self.last_step_time_s > 0.0 else self.arrival_time_s
        return base + (self.tpot_slo_ms / 1000.0)

    def inter_token_latencies_ms(self) -> list[float]:
        return [(self.token_timestamps_s[i] - self.token_timestamps_s[i - 1]) * 1000.0 for i in range(1, len(self.token_timestamps_s))]

    def ttft_ms(self) -> float:
        return max(0.0, (self.token_timestamps_s[0] - self.arrival_time_s) * 1000.0) if self.token_timestamps_s else 0.0


def _peek_cache_seq_len(cache: Any) -> int:
    if cache is None:
        return 0
    if callable(getattr(cache, "peek_seq_len", None)):
        return int(cache.peek_seq_len(0))
    kc = getattr(cache, "key_cache", None)
    if kc is None:
        return 0
    k0 = dict.get(kc, 0) if isinstance(kc, dict) else kc[0]
    return int(k0.shape[0]) if k0 is not None else 0


def _rollback_cache_seq_len(cache: Any, target_seq_len: int) -> None:
    if cache is None:
        return
    if callable(getattr(cache, "truncate", None)):
        cache.truncate(target_seq_len)
        return
    target = max(0, int(target_seq_len))
    for lidx in range(int(getattr(cache, "num_layers", 0))):
        for slot_map in (cache.key_cache, cache.value_cache):
            cur = dict.get(slot_map, lidx) if isinstance(slot_map, dict) else slot_map[lidx]
            if target == 0:
                slot_map[lidx] = None
            elif cur is not None and int(cur.shape[0]) > target:
                slot_map[lidx] = cur[:target]


def _is_oom_err(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return True
    low = str(exc).lower()
    return any(tok in low for tok in ("out of memory", "out of vmm memory", "cudaerrormemoryallocation")) or (
        "torch_call_dispatcher" in low and "aten::new_empty" in low
    )


class UnifiedPreemptiveScheduler:
    """Single-process AR+DiT EDF scheduler (`non_preemptive`, `step_preemptive`, `step_preemptive_whole_turn`, `layer_chunk`) backed by C++ `PreemptEdfController`."""

    def __init__(
        self,
        pipeline: Any,
        mode: str = "layer_chunk",
        tpot_slo_ms: float = 101.4,
        guard_ms: float = 12.0,
        init_layer_ms: float = 10.5,
        init_ar_step_ms: float = 51.0,
        max_ar_tokens_per_yield: int = 1,
        max_microbatch_cap: int = 8,
        pager: Any | None = None,
        external_arrival_poll: Callable[[float], list[ArDecodeTask]] | None = None,
        on_task_complete: Callable[[ArDecodeTask], None] | None = None,
        step_executor: Callable[[ArDecodeTask], None] | None = None,
        on_oom_reclaim: Callable[[list[ArDecodeTask]], int] | None = None,
        on_dit_step_done: Callable[[], None] | None = None,
    ) -> None:
        if mode not in ("non_preemptive", "step_preemptive", "step_preemptive_whole_turn", "layer_chunk"):
            raise ValueError(f"unsupported scheduler mode: {mode}")
        self.pipeline, self.bagel = pipeline, pipeline.bagel
        self.lm_model, self.lm_head = pipeline.bagel.language_model.model, pipeline.bagel.language_model.lm_head
        self.mode, self.max_ar_tokens_per_yield = mode, int(max_ar_tokens_per_yield)
        self.pager, self.external_arrival_poll, self.on_task_complete = pager, external_arrival_poll, on_task_complete
        self._step_executor, self.on_oom_reclaim = step_executor, on_oom_reclaim
        self.on_dit_step_done = on_dit_step_done
        self.has_pending_external_ar: Callable[[], bool] | None = None
        self.has_deferred_heavy_ar: Callable[[], bool] | None = None
        self.rem_dit_slack_fn: Callable[[], float | None] | None = None
        self._next_sub_unit_ms_override: float | None = None
        self._poll_has_live_ar: bool = False
        self._last_finish_admitted: int = 0

        self._tpot_slo_ms, self._guard_ms, self._max_microbatch_cap = float(tpot_slo_ms), float(guard_ms), max(1, int(max_microbatch_cap))
        self.active_ar_tasks: deque[ArDecodeTask] = deque()
        self.completed_ar_tasks: list[ArDecodeTask] = []
        self._pending_arrivals: list[tuple[float, ArDecodeTask]] = []
        self._run_t0_s = self._last_sync_s = self._queued_gpu_ms = 0.0
        self._layers_since_sync: float = 0.0
        self._pace_pending_layers = self._pace_layers_accum = self._ar_yield_depth = 0
        self._last_sync_is_true_sync = True
        self._pace_anchor_event = self._pace_pending_event = None
        self._step0_h2d_streaming = self._layer_calibrated = False
        self._primary_branches, self._last_num_branches = 1, None
        self._ema_layer_ms_by_branches: dict[int, float] = {}
        self._cfg_layer_samples = self._nocfg_layer_samples = 0

        self._lib = get_core_lib()
        self._edf_handle = int(
            self._lib.ms_edf_create(
                ctypes.c_int(max(1, len(self.lm_model.layers))),
                ctypes.c_double(self._tpot_slo_ms),
                ctypes.c_double(self._guard_ms),
                ctypes.c_double(float(init_layer_ms)),
                ctypes.c_double(float(init_ar_step_ms)),
                ctypes.c_int(self._max_microbatch_cap),
            )
            or 0
        )

        self.yield_count = self.ar_steps_executed = self.batched_ar_yields = self.max_microbatch_size = 0
        self.burst_ar_steps_executed = self.sublayer_yield_checks = 0
        self.ar_compute_total_ms = 0.0
        self.ar_batch_width_step_counts: dict[int, int] = {}
        self.layer_times_ms: list[float] = []
        self.step_times_ms: list[float] = []
        self.last_effective_chunk_layers: int = self.compute_adaptive_chunk_layers()

    def __del__(self) -> None:
        h = getattr(self, "_edf_handle", 0)
        if h:
            self._edf_handle = 0
            try:
                self._lib.ms_edf_destroy(ctypes.c_void_p(h))
            except Exception:
                pass

    def _get_cpp_emas(self) -> tuple[float, float]:
        ema_l, ema_ar = ctypes.c_double(0.0), ctypes.c_double(0.0)
        if self._edf_handle:
            self._lib.ms_edf_get_emas(ctypes.c_void_p(self._edf_handle), ctypes.byref(ema_l), ctypes.byref(ema_ar))
        return float(ema_l.value), float(ema_ar.value)

    def _write_cpp_state(self, *, ema_layer_ms: float | None = None, ema_ar_step_ms: float | None = None) -> None:
        if not self._edf_handle:
            return
        cur_l, cur_ar = self._get_cpp_emas()
        self._lib.ms_edf_set_state(
            ctypes.c_void_p(self._edf_handle),
            ctypes.c_double(self._tpot_slo_ms),
            ctypes.c_double(self._guard_ms),
            ctypes.c_double(cur_l if ema_layer_ms is None else float(ema_layer_ms)),
            ctypes.c_double(cur_ar if ema_ar_step_ms is None else float(ema_ar_step_ms)),
            ctypes.c_int(self._max_microbatch_cap),
        )

    @property
    def tpot_slo_ms(self) -> float:
        return self._tpot_slo_ms

    @tpot_slo_ms.setter
    def tpot_slo_ms(self, value: float) -> None:
        self._tpot_slo_ms = float(value)
        self._write_cpp_state()

    @property
    def guard_ms(self) -> float:
        return self._guard_ms

    @guard_ms.setter
    def guard_ms(self, value: float) -> None:
        self._guard_ms = float(value)
        self._write_cpp_state()

    @property
    def max_microbatch_cap(self) -> int:
        return self._max_microbatch_cap

    @max_microbatch_cap.setter
    def max_microbatch_cap(self, value: int) -> None:
        self._max_microbatch_cap = max(1, int(value))
        self._write_cpp_state()

    @property
    def ema_layer_ms(self) -> float:
        return self._get_cpp_emas()[0]

    @ema_layer_ms.setter
    def ema_layer_ms(self, value: float) -> None:
        self._write_cpp_state(ema_layer_ms=float(value))

    @property
    def ema_ar_step_ms(self) -> float:
        return self._get_cpp_emas()[1]

    @ema_ar_step_ms.setter
    def ema_ar_step_ms(self, value: float) -> None:
        self._write_cpp_state(ema_ar_step_ms=float(value))

    @property
    def layer_calibrated(self) -> bool:
        return self._layer_calibrated

    @property
    def in_ar_yield(self) -> bool:
        return self._ar_yield_depth > 0

    @property
    def ema_layer_ms_nocfg(self) -> float | None:
        return float(self._ema_layer_ms_by_branches[1]) if (self._primary_branches >= 2 and 1 in self._ema_layer_ms_by_branches) else None

    @property
    def interceptor(self) -> BagelExecutionInterceptor:
        return BagelExecutionInterceptor.for_pipeline(self.pipeline)

    @contextmanager
    def ar_yield_guard(self):
        self._ar_yield_depth += 1
        try:
            yield self
        finally:
            self._ar_yield_depth = max(0, self._ar_yield_depth - 1)

    def _reset_pacing(self, *, record_anchor: bool = False) -> None:
        self._pace_anchor_event = _record_cuda_timing_event(getattr(self.pipeline, "device", None)) if record_anchor else None
        self._pace_pending_event = None
        self._pace_pending_layers = self._pace_layers_accum = 0

    def _mark_sync_checkpoint(self, now_s: float, *, true_sync: bool = True) -> None:
        self._last_sync_s = now_s
        self._queued_gpu_ms = 0.0
        self._layers_since_sync = 0.0
        self._last_sync_is_true_sync = true_sync

    def reset_telemetry(self, *, preserve_layer_calibration: bool = False) -> None:
        self.yield_count = self.ar_steps_executed = self.batched_ar_yields = self.max_microbatch_size = 0
        self.burst_ar_steps_executed = self.sublayer_yield_checks = 0
        self.ar_compute_total_ms = 0.0
        self.ar_batch_width_step_counts, self.step_times_ms = {}, []
        self._primary_branches, self._last_num_branches = 1, None
        self._next_sub_unit_ms_override = None
        self._cfg_layer_samples = self._nocfg_layer_samples = 0
        if not preserve_layer_calibration:
            self.layer_times_ms, self._layer_calibrated, self._ema_layer_ms_by_branches = [], False, {}
        self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        self.active_ar_tasks.clear()
        self.completed_ar_tasks.clear()
        self._pending_arrivals.clear()
        self._layers_since_sync, self._last_sync_is_true_sync = 0.0, True
        self._reset_pacing(record_anchor=False)

    def _active_layer_ema_ms(self, num_branches: int) -> float:
        nb = max(1, int(num_branches))
        if nb >= self._primary_branches:
            return float(self.ema_layer_ms)
        if nb in self._ema_layer_ms_by_branches:
            return float(self._ema_layer_ms_by_branches[nb])
        return max(1.0, float(self.ema_layer_ms) * float(nb) / float(max(1, self._primary_branches)))

    def _record_layer_obs(self, obs_ms: float, num_branches: int) -> None:
        if not (1.0 <= obs_ms <= 250.0):
            return
        nb = max(1, int(num_branches))
        if nb >= self._primary_branches:
            self._primary_branches = nb
            self._lib.ms_edf_record_layer(ctypes.c_void_p(self._edf_handle), ctypes.c_double(obs_ms))
            self._ema_layer_ms_by_branches[nb] = float(self.ema_layer_ms)
            self._cfg_layer_samples += 1
            self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        else:
            prev = self._ema_layer_ms_by_branches.get(nb)
            self._ema_layer_ms_by_branches[nb] = obs_ms if prev is None else (0.7 * prev + 0.3 * obs_ms)
            self._nocfg_layer_samples += 1

    def begin_session_clock(self) -> float:
        now = time.perf_counter()
        self._run_t0_s = now
        self._mark_sync_checkpoint(now, true_sync=True)
        self._primary_branches, self._last_num_branches = 1, None
        self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
        streaming = False
        if self.pager is not None and getattr(self.pager, "vmm", None) is not None:
            res_alpha = getattr(self.pager, "resident_alpha", None)
            if callable(res_alpha):
                streaming = float(res_alpha()) < 0.70
            elif callable(getattr(self.pager.vmm, "expert_resident_count", None)):
                streaming = (int(self.pager.vmm.expert_resident_count(self.pager.expert_id)) / float(max(1, int(self.pager.num_layers)))) < 0.70
        self._step0_h2d_streaming = streaming
        self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        return now

    def schedule_ar_arrival(self, offset_ms: float, task: ArDecodeTask) -> None:
        self._pending_arrivals.append((float(offset_ms) / 1000.0, task))
        self._pending_arrivals.sort(key=lambda pair: pair[0])

    def admit_due_arrivals(self, now_s: float) -> int:
        admitted = 0
        while self._pending_arrivals and (self._run_t0_s + self._pending_arrivals[0][0]) <= now_s:
            rel_s, task = self._pending_arrivals.pop(0)
            task.arrival_time_s = task.last_step_time_s = self._run_t0_s + rel_s
            self.active_ar_tasks.append(task)
            admitted += 1
        if self.external_arrival_poll is not None and not self.in_ar_yield:
            for task in self.external_arrival_poll(now_s):
                if task.arrival_time_s <= 0.0:
                    task.arrival_time_s = now_s
                if task.last_step_time_s <= 0.0:
                    task.last_step_time_s = task.arrival_time_s
                self.active_ar_tasks.append(task)
                admitted += 1
        return admitted

    def compute_adaptive_chunk_layers(
        self,
        tpot_slo_ms: float | None = None,
        active_batch_width: int | None = None,
    ) -> int:
        ovr = -1.0 if tpot_slo_ms is None else float(tpot_slo_ms)
        width = max(1, int(active_batch_width)) if active_batch_width is not None else max(1, len(self.active_ar_tasks))
        if hasattr(self._lib, "ms_edf_adaptive_chunk_layers_for_width"):
            return int(self._lib.ms_edf_adaptive_chunk_layers_for_width(ctypes.c_void_p(self._edf_handle), ctypes.c_double(ovr), ctypes.c_int(width)))
        return int(self._lib.ms_edf_adaptive_chunk_layers(ctypes.c_void_p(self._edf_handle), ctypes.c_double(ovr)))

    def _should_yield_now(self, now_s: float, next_unit_ms: float) -> bool:
        self.admit_due_arrivals(now_s)
        if not self.active_ar_tasks:
            return False
        earliest = min(t.next_deadline_s() for t in self.active_ar_tasks)
        active_w = max(1, min(self._max_microbatch_cap, len(self.active_ar_tasks)))
        if hasattr(self._lib, "ms_edf_should_yield_for_width"):
            return bool(
                self._lib.ms_edf_should_yield_for_width(
                    ctypes.c_void_p(self._edf_handle), ctypes.c_double(now_s), ctypes.c_double(earliest), ctypes.c_double(next_unit_ms), ctypes.c_int(active_w)
                )
            )
        return bool(
            self._lib.ms_edf_should_yield(
                ctypes.c_void_p(self._edf_handle), ctypes.c_double(now_s), ctypes.c_double(earliest), ctypes.c_double(next_unit_ms)
            )
        )

    def _finalize_task_if_done(self, task: ArDecodeTask) -> None:
        if task.finished:
            if callable(getattr(task.kv_cache, "set_fast_ar_mode", None)):
                task.kv_cache.set_fast_ar_mode(False)
            elif callable(getattr(task.kv_cache, "invalidate_fast_ar", None)):
                task.kv_cache.invalidate_fast_ar()
            self.completed_ar_tasks.append(task)
            if self.on_task_complete is not None:
                self.on_task_complete(task)
        else:
            self.active_ar_tasks.append(task)

    def _record_ar_batch_stats(
        self,
        live_tasks: list[ArDecodeTask],
        batch_ms: float | None,
        *,
        edf_batch_ms: float | None = None,
        record_edf: bool = True,
    ) -> int:
        n_served = len(live_tasks)
        for t in live_tasks:
            if n_served > t.max_batch_width:
                t.max_batch_width = n_served
        if n_served > 1:
            self.batched_ar_yields += 1
        self.max_microbatch_size = max(self.max_microbatch_size, n_served)
        self.ar_batch_width_step_counts[n_served] = self.ar_batch_width_step_counts.get(n_served, 0) + 1
        self.ar_steps_executed += n_served
        if batch_ms is not None:
            per_task_ms = float(batch_ms) / float(max(1, n_served))
            for t in live_tasks:
                t.dit_stall_charge_ms += per_task_ms
            self.ar_compute_total_ms += batch_ms
            if record_edf:
                edf_ms = float(batch_ms if edf_batch_ms is None else edf_batch_ms)
                if hasattr(self._lib, "ms_edf_record_ar_batch_width"):
                    self._lib.ms_edf_record_ar_batch_width(
                        ctypes.c_void_p(self._edf_handle), ctypes.c_double(edf_ms), ctypes.c_int(n_served)
                    )
                else:
                    self._lib.ms_edf_record_ar_batch(ctypes.c_void_p(self._edf_handle), ctypes.c_double(edf_ms))
                self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        return n_served

    def _execute_packed_ar_tasks(self, live_tasks: list[ArDecodeTask], sync_gpu: bool = True) -> int:
        if not live_tasks:
            return 0
        ic = BagelExecutionInterceptor.for_pipeline(self.pipeline)
        if self.pager is not None:
            ic.bind_pager(self.pager)
        has_first_or_prefill = any(
            (len(t.generated_token_ids) == 0) or (t._prefill_cuda_events is not None)
            for t in live_tasks
        )
        cur_tok_vals = [
            t._curr_tok_int if t._curr_tok_int is not None else (int(t.curr_tokens.reshape(-1)[0].item()) if hasattr(t.curr_tokens, "reshape") else int(t.curr_tokens))
            for t in live_tasks
        ]
        prev_lens = [_peek_cache_seq_len(t.kv_cache) for t in live_tasks]
        dev = getattr(self.pipeline, "device", None)
        t0 = time.perf_counter()
        with self.ar_yield_guard():
            def _call_batch():
                return ic.forward_ar_step_batch([t.curr_tokens for t in live_tasks], [t.pos_ids for t in live_tasks], [t.kv_cache for t in live_tasks])

            ev_s0 = _record_cuda_timing_event(dev)
            try:
                next_tokens, updated_caches = _call_batch()
            except BaseException as exc:
                for t, plen in zip(live_tasks, prev_lens):
                    _rollback_cache_seq_len(t.kv_cache, plen)
                if _is_oom_err(exc) and self.on_oom_reclaim is not None and self.on_oom_reclaim(live_tasks) > 0:
                    for t in live_tasks:
                        if callable(getattr(t.kv_cache, "set_fast_ar_mode", None)):
                            t.kv_cache.set_fast_ar_mode(True, reserve_tokens=max(16, t.max_tokens + 4))
                    t0 = time.perf_counter()
                    ev_s0 = _record_cuda_timing_event(dev)
                    try:
                        next_tokens, updated_caches = _call_batch()
                    except BaseException:
                        for t, plen in zip(live_tasks, prev_lens):
                            _rollback_cache_seq_len(t.kv_cache, plen)
                        raise
                else:
                    raise
            ev_s1 = _record_cuda_timing_event(dev) if ev_s0 is not None else None

            raw_iter = next_tokens.detach().cpu().tolist() if hasattr(next_tokens, "detach") else list(next_tokens)
            next_ids = [int(x) for x in raw_iter]
            if sync_gpu and not bool(getattr(next_tokens, "is_cuda", False)):
                _sync_cuda_if_present(dev)
            now_s = time.perf_counter()
            wall_step_ms = max(0.0, (now_s - t0) * 1000.0)
            gpu_step_ms: float | None = None
            step_ms = wall_step_ms
            if ev_s0 is not None and ev_s1 is not None:
                try:
                    if callable(getattr(ev_s1, "query", None)) and not ev_s1.query():
                        ev_s1.synchronize()
                    raw_gpu_ms = max(0.0, float(ev_s0.elapsed_time(ev_s1)))
                    if raw_gpu_ms > 0.0:
                        gpu_step_ms = raw_gpu_ms
                        step_ms = max(raw_gpu_ms, min(wall_step_ms, raw_gpu_ms + 5.0))
                except Exception:
                    pass
            overlapped_async_prefill = has_first_or_prefill or (
                gpu_step_ms is not None and (wall_step_ms - gpu_step_ms) > 15.0
            )
            for idx, task in enumerate(live_tasks):
                nxt_id = next_ids[idx]
                task.generated_token_ids.append(cur_tok_vals[idx])
                task.kv_cache = updated_caches[idx]
                task.curr_tokens = next_tokens[idx : idx + 1] if hasattr(next_tokens, "ndim") else nxt_id
                task._curr_tok_int = nxt_id
                task.pos_ids = task.pos_ids + 1
                task.token_timestamps_s.append(now_s)
                task.last_step_time_s = now_s
                if len(task.generated_token_ids) >= task.max_tokens or (task.end_token_id is not None and nxt_id == int(task.end_token_id)):
                    task.finished = True
                if task._prefill_cuda_events is not None:
                    task.resolved_dit_stall_charge_ms()
            return self._record_ar_batch_stats(
                live_tasks,
                step_ms,
                edf_batch_ms=wall_step_ms,
                record_edf=(not overlapped_async_prefill),
            )

    def _run_ar_microbatch(self, tasks: list[ArDecodeTask]) -> int:
        live = [t for t in tasks if not t.finished]
        if not live:
            return 0
        if self._step_executor is not None:
            for t in live:
                self._step_executor(t)
            return self._record_ar_batch_stats(live, None)
        cap = max(1, self._max_microbatch_cap)
        return sum(self._execute_packed_ar_tasks(live[off : off + cap], sync_gpu=True) for off in range(0, len(live), cap))

    def _finish_batch(self, batch: list[ArDecodeTask], *, count_yield: bool) -> int:
        served = self._run_ar_microbatch(batch)
        for task in batch:
            self._finalize_task_if_done(task)
        self._last_finish_admitted = self.admit_due_arrivals(time.perf_counter())
        if count_yield and served > 0:
            self.yield_count += 1
        return served

    def service_one_step_round(self) -> int:
        self.admit_due_arrivals(time.perf_counter())
        if not self.active_ar_tasks:
            return 0
        batch = [self.active_ar_tasks.popleft() for _ in range(len(self.active_ar_tasks))]
        return self._finish_batch(batch, count_yield=True)

    def service_whole_turn_round(self) -> int:
        """Drain all waiting/active AR decode turn(s) to completion at a DiT step boundary."""
        self.admit_due_arrivals(time.perf_counter())
        if not self.active_ar_tasks:
            return 0
        total_served = 0
        yielded = False
        while self.active_ar_tasks:
            batch = [self.active_ar_tasks.popleft() for _ in range(len(self.active_ar_tasks))]
            served = self._finish_batch(batch, count_yield=(not yielded))
            if served > 0:
                yielded = True
                total_served += served
            else:
                break
        return total_served

    def service_due_ar_tasks(self, force_all_urgent: bool = False, *, count_yield: bool = True) -> int:
        now_s = time.perf_counter()
        self.admit_due_arrivals(now_s)
        if not self.active_ar_tasks:
            return 0
        snap = list(self.active_ar_tasks)
        self.active_ar_tasks.clear()
        n = len(snap)
        dls = (ctypes.c_double * n)(*(t.next_deadline_s() for t in snap))
        due_idx, def_idx = (ctypes.c_size_t * n)(), (ctypes.c_size_t * n)()
        due_cnt, def_cnt = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self._lib.ms_edf_select_microbatch(
            ctypes.c_void_p(self._edf_handle),
            ctypes.c_double(now_s),
            dls,
            ctypes.c_size_t(n),
            1 if force_all_urgent else 0,
            due_idx,
            ctypes.byref(due_cnt),
            def_idx,
            ctypes.byref(def_cnt),
        )
        for i in range(int(def_cnt.value)):
            self.active_ar_tasks.append(snap[int(def_idx[i])])
        return self._finish_batch([snap[int(due_idx[i])] for i in range(int(due_cnt.value))], count_yield=count_yield)

    def _compute_burst_step_budget(self) -> int:
        """Compute extra back-to-back AR decode steps when DiT slack or heavy-prefill drain permits."""
        active = getattr(self, "active_ar_tasks", None)
        if not active:
            return 0
        max_rem_toks = max(
            (max(0, int(t.max_tokens) - len(t.generated_token_ids)) for t in active),
            default=0,
        )
        if max_rem_toks <= 0:
            return 0
        rem_dit_slack: float | None = None
        rem_fn = getattr(self, "rem_dit_slack_fn", None)
        if callable(rem_fn):
            try:
                rem_dit_slack = rem_fn()
            except Exception:
                rem_dit_slack = None
        heavy_fn = getattr(self, "has_deferred_heavy_ar", None)
        heavy_waiting = bool(callable(heavy_fn) and heavy_fn())

        # Zone 1: Sufficient DiT SLO cushion (>= 1.2 s) -> by conservation of GPU work, AR finishes before DiT
        # anyway, so burst-draining active AR cuts TPOT from ~85-102 ms to ~53 ms and eliminates stream-sync ping-pongs.
        if rem_dit_slack is not None and rem_dit_slack >= 1200.0:
            return min(24, max_rem_toks)
        # Zone 3: Enclosing DiT is already past its SLO (<= -0.5 s) -> avoid layer-by-layer stream-sync tax.
        if rem_dit_slack is not None and rem_dit_slack <= -500.0:
            return min(24, max_rem_toks)
        # Zone 2 (-0.5 s < slack < 1.2 s) + Heavy ViT prefill queued behind a short remaining active AR tail:
        # fast-drain active AR to EOS so the heavy prefill enters immediately with zero mid-decode TPOT spike.
        if heavy_waiting and max_rem_toks <= 12:
            return max_rem_toks
        return 0

    def _service_due_with_recheck(self, next_unit_ms: float) -> None:
        self._last_finish_admitted = 0
        self.service_due_ar_tasks(force_all_urgent=False)
        if self.active_ar_tasks:
            recheck_now = time.perf_counter()
            min_slack_ms = min((t.next_deadline_s() - recheck_now) * 1000.0 for t in self.active_ar_tasks)
            if (self._last_finish_admitted > 0 or min_slack_ms < 0.85 * self.tpot_slo_ms) and self._should_yield_now(
                recheck_now, next_unit_ms=next_unit_ms
            ):
                self.service_due_ar_tasks(force_all_urgent=False)
        heavy_fn = getattr(self, "has_deferred_heavy_ar", None)
        had_heavy_waiting = bool(callable(heavy_fn) and heavy_fn())
        extra_budget = self._compute_burst_step_budget()
        if extra_budget > 0:
            prev_sub_override = getattr(self, "_next_sub_unit_ms_override", None)
            try:
                for step_i in range(extra_budget):
                    if not self.active_ar_tasks:
                        break
                    cur_budget = self._compute_burst_step_budget()
                    if cur_budget <= 0:
                        break
                    # While at least one more AR burst step follows immediately, no DiT unit executes between
                    # these two AR tokens, so arriving light ARs can safely join `[B, D]` without `next_unit_ms` stall.
                    if cur_budget >= 2 and (step_i + 1) < extra_budget:
                        self._next_sub_unit_ms_override = 0.0
                    else:
                        self._next_sub_unit_ms_override = prev_sub_override
                    has_yc = hasattr(self, "yield_count")
                    prev_yc = int(self.yield_count) if has_yc else 0
                    served = self.service_due_ar_tasks(force_all_urgent=True)
                    if has_yc:
                        self.yield_count = prev_yc
                    if served <= 0:
                        break
                    self.burst_ar_steps_executed = int(getattr(self, "burst_ar_steps_executed", 0)) + 1
            finally:
                self._next_sub_unit_ms_override = prev_sub_override
            now_heavy_waiting = had_heavy_waiting or bool(callable(heavy_fn) and heavy_fn())
            if not self.active_ar_tasks and callable(heavy_fn) and heavy_fn():
                # Active AR just drained to EOS: immediately admit the waiting heavy ViT prefill cleanly.
                self.admit_due_arrivals(time.perf_counter())
            if now_heavy_waiting and self.active_ar_tasks and any(len(t.generated_token_ids) == 0 for t in self.active_ar_tasks):
                # Give newly admitted post-drain heavy AR its first token & fresh TPOT window before resuming DiT.
                has_yc = hasattr(self, "yield_count")
                prev_yc = int(self.yield_count) if has_yc else 0
                self.service_due_ar_tasks(force_all_urgent=False)
                if has_yc:
                    self.yield_count = prev_yc
        self._mark_sync_checkpoint(time.perf_counter(), true_sync=True)

    def should_split_sublayer(self, *, num_branches: int | None = None) -> bool:
        """Return True when heavy multi-branch layers (e.g. ~40 ms 1024^2 CFG) should expose Attn/MLP residual yields."""
        if getattr(self, "mode", "layer_chunk") != "layer_chunk":
            return False
        eff_b = max(1, int(num_branches)) if num_branches is not None else int(getattr(self, "_primary_branches", 3))
        cur_ema = self._active_layer_ema_ms(eff_b)
        if cur_ema < 22.0 and not bool(getattr(self, "_step0_h2d_streaming", False)):
            return False
        if getattr(self, "active_ar_tasks", None) or getattr(self, "_pending_arrivals", None):
            return True
        pend_fn = getattr(self, "has_pending_external_ar", None)
        if callable(pend_fn):
            try:
                return bool(pend_fn())
            except Exception:
                return False
        return False

    def on_gen_sublayer_complete(
        self,
        layer_idx: int,
        num_layers: int,
        t_sub_start_s: float,
        *,
        sub_fraction: float,
        next_fraction: float,
        num_branches: int | None = None,
    ) -> None:
        del layer_idx, num_layers, t_sub_start_s
        dev = getattr(getattr(self, "pipeline", None), "device", None)
        eff_b = max(1, int(num_branches)) if num_branches is not None else int(getattr(self, "_primary_branches", 3))
        self._primary_branches = max(int(getattr(self, "_primary_branches", 1)), eff_b)
        if getattr(self, "_last_num_branches", None) is not None and eff_b != self._last_num_branches:
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
            self._layers_since_sync, self._last_sync_is_true_sync = 0.0, False
        self._last_num_branches = eff_b

        cur_ema = self._active_layer_ema_ms(eff_b)
        base_ms = max(cur_ema, 24.0) if bool(getattr(self, "_step0_h2d_streaming", False)) else cur_ema
        done_ms = max(1.0, float(sub_fraction) * base_ms)
        next_ms = max(1.0, float(next_fraction) * base_ms)
        self._queued_gpu_ms += done_ms
        self._layers_since_sync += float(sub_fraction)
        self.sublayer_yield_checks = int(getattr(self, "sublayer_yield_checks", 0)) + 1

        prev_override = getattr(self, "_next_sub_unit_ms_override", None)
        self._next_sub_unit_ms_override = next_ms
        try:
            proj_now = max(time.perf_counter(), self._last_sync_s + self._queued_gpu_ms / 1000.0)
            should_yield = self._should_yield_now(proj_now, next_unit_ms=next_ms)
            if should_yield:
                _sync_cuda_if_present(dev)
                real_now = time.perf_counter()
                if self._last_sync_is_true_sync and self._layers_since_sync >= 0.95 and not bool(getattr(self, "_step0_h2d_streaming", False)) and self._last_sync_s > 0.0:
                    self._record_layer_obs((real_now - self._last_sync_s) * 1000.0 / float(self._layers_since_sync), eff_b)
                self._mark_sync_checkpoint(real_now, true_sync=True)
                self._reset_pacing(record_anchor=False)
                self.admit_due_arrivals(real_now)
                if self.active_ar_tasks:
                    self._service_due_with_recheck(next_ms)
                self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
        finally:
            self._next_sub_unit_ms_override = prev_override

    def drain_remaining_ar_tasks(self) -> None:
        while self._pending_arrivals or self.active_ar_tasks:
            now_s = time.perf_counter()
            self.admit_due_arrivals(now_s)
            if not self.active_ar_tasks and self._pending_arrivals:
                rel_s, task = self._pending_arrivals.pop(0)
                task.arrival_time_s = task.last_step_time_s = max(now_s, self._run_t0_s + rel_s)
                self.active_ar_tasks.append(task)
            if self.active_ar_tasks:
                batch = list(self.active_ar_tasks)
                self.active_ar_tasks.clear()
                self._finish_batch(batch, count_yield=False)

    def _record_elapsed_layers_if_true_sync(self, now_s: float, branches: int) -> None:
        if self._last_sync_is_true_sync and self._layers_since_sync >= 0.95 and not self._step0_h2d_streaming and self._last_sync_s > 0.0:
            self._record_layer_obs((now_s - self._last_sync_s) * 1000.0 / float(self._layers_since_sync), branches)

    def on_gen_layer_complete(self, layer_idx: int, num_layers: int, t_layer_start_s: float, *, num_branches: int | None = None) -> None:
        dev = getattr(self.pipeline, "device", None)
        eff_b = max(1, int(num_branches)) if num_branches is not None else self._primary_branches
        self._primary_branches = max(self._primary_branches, eff_b)
        if self._last_num_branches is not None and eff_b != self._last_num_branches:
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
            self._layers_since_sync, self._last_sync_is_true_sync = 0, False
        self._last_num_branches = eff_b

        if (
            not self._layer_calibrated
            and not self._step0_h2d_streaming
            and eff_b >= self._primary_branches
            and len(self.layer_times_ms) < num_layers
            and not self.active_ar_tasks
            and not self._pending_arrivals
        ):
            _sync_cuda_if_present(dev)
            now_s = time.perf_counter()
            dt_l = (now_s - t_layer_start_s) * 1000.0
            self.layer_times_ms.append(dt_l)
            self._record_layer_obs(dt_l, eff_b)
            if len(self.layer_times_ms) >= num_layers:
                self._layer_calibrated = True
            self._mark_sync_checkpoint(now_s, true_sync=True)
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
            return

        cur_ema = self._active_layer_ema_ms(eff_b)
        eff_ms = max(cur_ema, 24.0) if self._step0_h2d_streaming else cur_ema
        self._queued_gpu_ms += eff_ms
        self._layers_since_sync += 1
        self._pace_layers_accum += 1
        should_yield = self._should_yield_now(max(time.perf_counter(), self._last_sync_s + self._queued_gpu_ms / 1000.0), next_unit_ms=eff_ms)

        if not should_yield and self.mode == "layer_chunk" and not self.active_ar_tasks:
            pace_chunk = max(1, min(4, int(round(38.0 / max(1.0, cur_ema)))))
            if self._pace_layers_accum >= pace_chunk:
                ev_cur = _record_cuda_timing_event(dev)
                if ev_cur is not None:
                    if self._pace_pending_event is not None:
                        self._pace_pending_event.synchronize()
                        if not self._step0_h2d_streaming and self._pace_anchor_event is not None and self._pace_pending_layers > 0:
                            try:
                                obs_l = float(self._pace_anchor_event.elapsed_time(self._pace_pending_event)) / float(self._pace_pending_layers)
                            except Exception:
                                obs_l = 0.0
                            self._record_layer_obs(obs_l, eff_b)
                        self._pace_anchor_event, self._pace_pending_event = self._pace_pending_event, ev_cur
                        self._pace_pending_layers, self._pace_layers_accum = self._pace_layers_accum, 0
                        now_p = time.perf_counter()
                        self._last_sync_s = now_p
                        self._queued_gpu_ms = float(self._pace_pending_layers) * eff_ms
                        self._layers_since_sync, self._last_sync_is_true_sync = self._pace_pending_layers, False
                        should_yield = self._should_yield_now(now_p + self._queued_gpu_ms / 1000.0, next_unit_ms=eff_ms)
                    else:
                        if self._pace_anchor_event is None:
                            self._pace_anchor_event = ev_cur
                        self._pace_pending_event, self._pace_pending_layers, self._pace_layers_accum = ev_cur, self._pace_layers_accum, 0

        if should_yield:
            _sync_cuda_if_present(dev)
            real_now = time.perf_counter()
            self._record_elapsed_layers_if_true_sync(real_now, eff_b)
            self._mark_sync_checkpoint(real_now, true_sync=True)
            self._reset_pacing(record_anchor=False)
            self.admit_due_arrivals(real_now)
            if self.active_ar_tasks:
                self._service_due_with_recheck(eff_ms)
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))

    def on_dit_step_complete(self, step_start_s: float, ar_compute_before_ms: float) -> None:
        dev = getattr(self.pipeline, "device", None)
        step_b = self._last_num_branches if self._last_num_branches is not None else self._primary_branches
        if self.mode in ("step_preemptive", "step_preemptive_whole_turn", "layer_chunk"):
            self.admit_due_arrivals(time.perf_counter())
            if not (self.active_ar_tasks or self._pending_arrivals or self._step0_h2d_streaming or len(self.step_times_ms) < 2):
                now_s = time.perf_counter()
                self._step0_h2d_streaming = False
                if self.mode != "layer_chunk":
                    self._mark_sync_checkpoint(now_s, true_sync=False)
                self.step_times_ms.append((now_s - step_start_s) * 1000.0 - (self.ar_compute_total_ms - ar_compute_before_ms))
                if self.on_dit_step_done is not None:
                    self.on_dit_step_done()
                return

        _sync_cuda_if_present(dev)
        now_s = time.perf_counter()
        self._record_elapsed_layers_if_true_sync(now_s, step_b)
        self._mark_sync_checkpoint(now_s, true_sync=True)
        self._reset_pacing(record_anchor=False)
        self._step0_h2d_streaming = False
        self.step_times_ms.append((now_s - step_start_s) * 1000.0 - (self.ar_compute_total_ms - ar_compute_before_ms))

        if self.mode in ("step_preemptive", "step_preemptive_whole_turn", "layer_chunk"):
            self.admit_due_arrivals(now_s)
            if self.active_ar_tasks:
                if self.mode == "step_preemptive":
                    self.service_one_step_round()
                    self._mark_sync_checkpoint(time.perf_counter(), true_sync=True)
                elif self.mode == "step_preemptive_whole_turn":
                    self.service_whole_turn_round()
                    self._mark_sync_checkpoint(time.perf_counter(), true_sync=True)
                elif self._should_yield_now(now_s, next_unit_ms=1.6 * self._active_layer_ema_ms(step_b)):
                    self._service_due_with_recheck(1.6 * self._active_layer_ema_ms(step_b))
        if self.on_dit_step_done is not None:
            self.on_dit_step_done()
            if self._last_sync_is_true_sync:
                self._last_sync_s = time.perf_counter()
        self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))

    @contextmanager
    def run_session(self):
        ic = BagelExecutionInterceptor.for_pipeline(self.pipeline)
        if self.pager is not None:
            ic.bind_pager(self.pager)
        with ic.generation_session(scheduler=self):
            yield self


class PreemptionSession:
    """Context manager owning mid-DiT AR polling, yield guards, completion ACKs, and drain/abort choreography."""

    def __init__(
        self,
        scheduler: UnifiedPreemptiveScheduler | None,
        *,
        poll_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        admit_cmd: Callable[[dict[str, Any], float], tuple[ArDecodeTask, Any]] | None = None,
        on_complete: Callable[[ArDecodeTask, Any], None] | None = None,
        on_abort: Callable[[Any, BaseException | None], None] | None = None,
        on_abort_deferred: Callable[[dict[str, Any]], None] | None = None,
        on_abort_cmd: Callable[[dict[str, Any], BaseException | None], None] | None = None,
        on_oom_reclaim: Callable[[list[ArDecodeTask]], int] | None = None,
        on_dit_step_done: Callable[[], None] | None = None,
        is_heavy_cmd: Callable[[dict[str, Any]], bool] | None = None,
        can_poll_cmds: Callable[[], bool] | None = None,
        can_admit_cmd: Callable[[dict[str, Any]], bool] | None = None,
        enforce_admit_gate_on_drain: bool = False,
        should_defer_admit_oom: Callable[[dict[str, Any], BaseException], bool] | None = None,
        drain_context_factory: Callable[[], Any] | None = None,
        init_layer_ms: float | None = None,
        preserve_layer_calibration: bool = False,
        init_ar_step_ms: float | None = None,
        rem_dit_slack_fn: Callable[[], float | None] | None = None,
        has_pending_cmds: Callable[[], bool] | None = None,
    ) -> None:
        self.scheduler = scheduler
        self._poll_cmds, self._admit_cmd, self._on_complete = poll_cmds, admit_cmd, on_complete
        self._on_abort, self._on_abort_deferred, self._on_abort_cmd = on_abort, on_abort_deferred, on_abort_cmd
        self._on_oom_reclaim = on_oom_reclaim
        self._on_dit_step_done = on_dit_step_done
        self._is_heavy_cmd = is_heavy_cmd or (
            lambda cmd: bool((not cmd.get("_prefilled")) and (cmd.get("image_paths") or cmd.get("use_prev_image")))
        )
        self._can_poll_cmds, self._can_admit_cmd = can_poll_cmds, can_admit_cmd
        self._enforce_admit_gate_on_drain = bool(enforce_admit_gate_on_drain)
        self._should_defer_admit_oom, self._drain_context_factory = should_defer_admit_oom, drain_context_factory
        self._init_layer_ms, self._preserve_layer_calibration, self._init_ar_step_ms = init_layer_ms, bool(preserve_layer_calibration), init_ar_step_ms
        self._rem_dit_slack_fn = rem_dit_slack_fn
        self._has_pending_cmds = has_pending_cmds

        self._inflight: dict[int, Any] = {}
        self._deferred_cmds: list[dict[str, Any]] = []
        self._deferred_since_s: dict[int, float] = {}
        self.rejected_cmds: list[dict[str, Any]] = []
        self._draining = False
        self._prev_oom_reclaim: Any = None
        self._prev_dit_step_done: Any = None
        self._prev_has_pending_ext: Any = None
        self._prev_has_deferred_heavy: Any = None
        self._prev_rem_dit_slack_fn: Any = None

    @property
    def calibrated_layer_ms(self) -> float | None:
        if self.scheduler is not None and (self.scheduler.layer_calibrated or self.scheduler._cfg_layer_samples >= 4):
            return float(self.scheduler.ema_layer_ms)
        return None

    @property
    def yield_count(self) -> int:
        return int(self.scheduler.yield_count) if self.scheduler is not None else 0

    def _has_pending_external_ar(self) -> bool:
        if self._deferred_cmds:
            return True
        if callable(self._has_pending_cmds):
            try:
                return bool(self._has_pending_cmds())
            except Exception:
                return False
        owner = getattr(self._poll_cmds, "__self__", None)
        pre_q = getattr(owner, "ar_preempt_q", None) if owner is not None else None
        if pre_q is not None and callable(getattr(pre_q, "empty", None)):
            try:
                return not bool(pre_q.empty())
            except Exception:
                return False
        return False

    def _has_deferred_heavy_ar(self) -> bool:
        return any(bool(self._is_heavy_cmd(m)) for m in self._deferred_cmds)

    def _emit_cmd_abort(self, cmd: dict[str, Any], exc: BaseException | None) -> None:
        if self._on_abort_cmd is not None:
            self._on_abort_cmd(cmd, exc)
        elif self._on_abort_deferred is not None:
            self._on_abort_deferred(cmd)

    def _poll_external(self, now_s: float) -> list[ArDecodeTask]:
        if self.scheduler is None or self._admit_cmd is None:
            return []
        allow_poll_new = self._poll_cmds is not None and (
            (not self._draining and (self._can_poll_cmds is None or self._can_poll_cmds())) or (self._draining and self._can_poll_cmds is None)
        )
        if not allow_poll_new and not self._deferred_cmds:
            return []
        incoming: list[dict[str, Any]] = []
        if self._deferred_cmds:
            incoming.extend(self._deferred_cmds)
            self._deferred_cmds.clear()
        if allow_poll_new and self._poll_cmds is not None:
            incoming.extend(self._poll_cmds())
        if not incoming:
            return []

        existing_active = list(self.scheduler.active_ar_tasks)
        live_tasks: list[ArDecodeTask] = list(existing_active)
        has_live_ar = bool(live_tasks)
        min_dl_s = min((t.next_deadline_s() for t in live_tasks), default=0.0)
        ema_ar_ms = max(1.0, float(self.scheduler.ema_ar_step_ms))
        guard_ms = float(self.scheduler.guard_ms)
        last_b = getattr(self.scheduler, "_last_num_branches", None)
        sub_override = getattr(self.scheduler, "_next_sub_unit_ms_override", None)
        if self._draining:
            ema_lay_ms = 0.0
        elif sub_override is not None:
            ema_lay_ms = max(0.0, float(sub_override))
        elif last_b is not None and callable(getattr(self.scheduler, "_active_layer_ema_ms", None)):
            ema_lay_ms = max(0.0, float(self.scheduler._active_layer_ema_ms(last_b)))
        else:
            ema_lay_ms = max(0.0, float(getattr(self.scheduler, "ema_layer_ms", 0.0)))
        # Guard (3): require remaining active-AR slack to cover the next DiT layer, AR decode step,
        # jitter guard, and light prefill (~12 ms) without capping at `0.90 * tpot_slo_ms` (which
        # previously allowed mid-layer prefills during ~40 ms/L 1024^2 DiT to violate 101.4 ms TPOT).
        post_decode_thresh_ms = ema_ar_ms + guard_ms + 12.0
        tight_thresh_ms = post_decode_thresh_ms + ema_lay_ms

        def _parse_budget_ms(m: dict[str, Any], default_ms: float) -> float:
            raw_b = m.get("_slo_budget_ms", default_ms)
            if raw_b in (None, "") or isinstance(raw_b, bool):
                return default_ms
            try:
                parsed = float(raw_b)
                return max(0.0, parsed) if math.isfinite(parsed) else default_ms
            except (TypeError, ValueError):
                return default_ms

        def _heavy_cap_ms(m: dict[str, Any]) -> float:
            return min(2500.0, 0.45 * _parse_budget_ms(m, 6000.0))

        def _light_cap_ms(m: dict[str, Any]) -> float:
            budget_ms = _parse_budget_ms(m, 1500.0)
            return min(1500.0, max(100.0, 0.45 * budget_ms)) if budget_ms > 0.0 else 1500.0

        def _heavy_defer_since(m: dict[str, Any]) -> float | None:
            ts = m.get("_heavy_defer_since_s")
            if ts is not None and not isinstance(ts, bool):
                try:
                    parsed = float(ts)
                    if math.isfinite(parsed):
                        return parsed
                except (TypeError, ValueError):
                    pass
            return self._deferred_since_s.get(id(m))

        heavy_exceeded_list = [
            m
            for m in incoming
            if self._is_heavy_cmd(m)
            and (ts := _heavy_defer_since(m)) is not None
            and (max(0.0, (now_s - ts) * 1000.0) >= _heavy_cap_ms(m))
        ]
        heavy_exceeded_ids = {id(m) for m in heavy_exceeded_list}
        heavy_aged = [
            m
            for m in incoming
            if self._is_heavy_cmd(m)
            and (
                ((ts := _heavy_defer_since(m)) is not None and (now_s - ts) >= 0.40)
                or id(m) in heavy_exceeded_ids
            )
        ]
        aged_heavy_ids = {id(m) for m in heavy_aged}
        if aged_heavy_ids and not has_live_ar:
            heavy_aged_sorted = sorted(
                heavy_aged,
                key=lambda m: (
                    0 if id(m) in heavy_exceeded_ids else 1,
                    float(ts) if (ts := _heavy_defer_since(m)) is not None else now_s,
                ),
            )
            incoming = heavy_aged_sorted + [m for m in incoming if id(m) not in aged_heavy_ids]
        elif heavy_exceeded_list and has_live_ar:
            heavy_exceeded_sorted = sorted(
                heavy_exceeded_list,
                key=lambda m: float(ts) if (ts := _heavy_defer_since(m)) is not None else now_s,
            )
            incoming = heavy_exceeded_sorted + [m for m in incoming if id(m) not in heavy_exceeded_ids]

        tasks: list[ArDecodeTask] = []
        had_existing_active = bool(existing_active)
        admitted_while_active = 0
        admitted_idle_lights = 0
        admitted_heavy = False
        poll_entry_s = time.perf_counter()
        self.scheduler._poll_has_live_ar = has_live_ar
        try:
            for ar_msg in incoming:
                self.scheduler._poll_has_live_ar = has_live_ar
                if (not self._draining or self._enforce_admit_gate_on_drain) and self._can_admit_cmd is not None and (not self._can_admit_cmd(ar_msg)):
                    self._deferred_since_s.pop(id(ar_msg), None)
                    ar_msg.pop("_heavy_defer_since_s", None)
                    aged_heavy_ids.discard(id(ar_msg))
                    self.rejected_cmds.append(ar_msg)
                    continue
                is_heavy = bool(self._is_heavy_cmd(ar_msg))
                cur_now = (now_s + max(0.0, time.perf_counter() - poll_entry_s)) if tasks else now_s
                if has_live_ar:
                    active_slack_ms = ((min_dl_s - cur_now) * 1000.0) if live_tasks else float("inf")
                    tight_active_slack = bool(live_tasks) and (active_slack_ms < tight_thresh_ms)
                    heavy_since = _heavy_defer_since(ar_msg) if is_heavy else None
                    heavy_wait_ms = max(0.0, (cur_now - float(heavy_since)) * 1000.0) if heavy_since is not None else 0.0
                    heavy_wait_exceeded = is_heavy and (heavy_since is not None) and (heavy_wait_ms >= _heavy_cap_ms(ar_msg))
                    light_since = self._deferred_since_s.get(id(ar_msg)) if not is_heavy else None
                    light_wait_ms = max(0.0, (cur_now - float(light_since)) * 1000.0) if light_since is not None else 0.0
                    # Bounded starvation escape for light ARs deferred under heavy layers (e.g. 1024^2):
                    # only trigger at post-decode fresh slack so active AR never absorbs a prefill right before decode.
                    post_decode_slack = (not live_tasks) or (active_slack_ms >= post_decode_thresh_ms)
                    light_wait_exceeded = (
                        (not is_heavy)
                        and (light_since is not None)
                        and (light_wait_ms >= _light_cap_ms(ar_msg))
                        and post_decode_slack
                    )
                    defer_heavy = is_heavy and (bool(tasks) or (not heavy_wait_exceeded))
                    idle_burst_cap_hit = (not had_existing_active) and (not is_heavy) and (
                        admitted_idle_lights >= 4 or (cur_now - now_s) >= 0.120
                    )
                    if (
                        defer_heavy
                        or admitted_heavy
                        or (tight_active_slack and not heavy_wait_exceeded and not light_wait_exceeded)
                        or admitted_while_active >= 1
                        or idle_burst_cap_hit
                        or (bool(aged_heavy_ids) and not is_heavy)
                    ):
                        if is_heavy and _heavy_defer_since(ar_msg) is None:
                            ar_msg["_heavy_defer_since_s"] = now_s
                        self._deferred_since_s.setdefault(id(ar_msg), now_s)
                        self._deferred_cmds.append(ar_msg)
                        continue
                self._deferred_since_s.pop(id(ar_msg), None)
                ar_msg.pop("_heavy_defer_since_s", None)
                t_admit0 = time.perf_counter()
                try:
                    with self.scheduler.ar_yield_guard():
                        task, handle = self._admit_cmd(ar_msg, cur_now)
                except BaseException as exc:
                    recovered = False
                    if self._on_oom_reclaim is not None and _is_oom_err(exc):
                        try:
                            reclaimed = int(self._on_oom_reclaim(list(self.scheduler.active_ar_tasks)))
                        except Exception:
                            reclaimed = 0
                        if reclaimed > 0:
                            try:
                                with self.scheduler.ar_yield_guard():
                                    task, handle = self._admit_cmd(ar_msg, now_s + max(0.0, time.perf_counter() - poll_entry_s))
                                recovered = True
                            except BaseException as retry_exc:
                                exc = retry_exc
                    if not recovered:
                        aged_heavy_ids.discard(id(ar_msg))
                        if self._should_defer_admit_oom is not None and _is_oom_err(exc) and self._should_defer_admit_oom(ar_msg, exc):
                            self._deferred_since_s.pop(id(ar_msg), None)
                            ar_msg.pop("_heavy_defer_since_s", None)
                            self.rejected_cmds.append(ar_msg)
                        else:
                            self._emit_cmd_abort(ar_msg, exc)
                        continue
                admit_ms = max(0.0, (time.perf_counter() - t_admit0) * 1000.0)
                if task.dit_stall_charge_ms <= 0.0 and task._prefill_cuda_events is None:
                    task.dit_stall_charge_ms += admit_ms
                self._inflight[id(task)] = handle
                tasks.append(task)
                if is_heavy:
                    admitted_heavy = True
                    aged_heavy_ids.discard(id(ar_msg))
                elif not had_existing_active:
                    admitted_idle_lights += 1
                if had_existing_active:
                    admitted_while_active += 1
                has_live_ar = True
        finally:
            self.scheduler._poll_has_live_ar = False
        return tasks

    def flush_completed(self) -> None:
        if self.scheduler is None:
            return
        while self.scheduler.completed_ar_tasks:
            task = self.scheduler.completed_ar_tasks.pop(0)
            handle = self._inflight.pop(id(task), None)
            if handle is not None and self._on_complete is not None:
                self._on_complete(task, handle)

    def drain(self, *, stop_polling_after: bool = False) -> None:
        if self.scheduler is None:
            return
        self.flush_completed()
        ctx_factory, prev_draining = (self._drain_context_factory or nullcontext), self._draining
        self._draining = True
        try:
            while self._deferred_cmds or self.scheduler.active_ar_tasks:
                if self._deferred_cmds and not self.scheduler.active_ar_tasks:
                    self.scheduler.admit_due_arrivals(time.perf_counter())
                    if not self.scheduler.active_ar_tasks:
                        break
                with ctx_factory():
                    self.scheduler.drain_remaining_ar_tasks()
                self.flush_completed()
        finally:
            self._draining = prev_draining
        if stop_polling_after:
            self.scheduler.external_arrival_poll = None

    def abort_all(self, exc: BaseException | None = None) -> None:
        if self._inflight:
            handles = list(self._inflight.values())
            self._inflight.clear()
            if self._on_abort is not None:
                for handle in handles:
                    self._on_abort(handle, exc)
        deferred = list(self._deferred_cmds)
        self._deferred_cmds.clear()
        self._deferred_since_s.clear()
        for cmd in deferred:
            cmd.pop("_heavy_defer_since_s", None)
            self._emit_cmd_abort(cmd, exc)
        if self.scheduler is not None:
            self.scheduler.active_ar_tasks.clear()
            self.scheduler.completed_ar_tasks.clear()

    def __enter__(self) -> "PreemptionSession":
        if self.scheduler is not None:
            self.scheduler.reset_telemetry(preserve_layer_calibration=self._preserve_layer_calibration)
            if self._init_layer_ms is not None:
                self.scheduler.ema_layer_ms = float(self._init_layer_ms)
            if self._init_ar_step_ms is not None:
                self.scheduler.ema_ar_step_ms = float(self._init_ar_step_ms)
            self.scheduler.last_effective_chunk_layers = self.scheduler.compute_adaptive_chunk_layers()
            self.scheduler.external_arrival_poll = self._poll_external if self._admit_cmd is not None else None
            self.scheduler.on_task_complete = (lambda _t: self.flush_completed()) if self._on_complete is not None else None
            self._prev_oom_reclaim = getattr(self.scheduler, "on_oom_reclaim", None)
            if self._on_oom_reclaim is not None:
                self.scheduler.on_oom_reclaim = self._on_oom_reclaim
            self._prev_dit_step_done = getattr(self.scheduler, "on_dit_step_done", None)
            if self._on_dit_step_done is not None:
                self.scheduler.on_dit_step_done = self._on_dit_step_done
            self._prev_has_pending_ext = getattr(self.scheduler, "has_pending_external_ar", None)
            self.scheduler.has_pending_external_ar = self._has_pending_external_ar if self._admit_cmd is not None else None
            self._prev_has_deferred_heavy = getattr(self.scheduler, "has_deferred_heavy_ar", None)
            self.scheduler.has_deferred_heavy_ar = self._has_deferred_heavy_ar if self._admit_cmd is not None else None
            self._prev_rem_dit_slack_fn = getattr(self.scheduler, "rem_dit_slack_fn", None)
            if self._rem_dit_slack_fn is not None:
                self.scheduler.rem_dit_slack_fn = self._rem_dit_slack_fn
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.scheduler is None:
            return
        # `ADOPT-7`: Never kill innocent un-admitted `_deferred_cmds` on enclosing DiT OOM;
        # move them to `rejected_cmds` so `WorkerRuntime` re-queues them cleanly after HBM frees.
        if exc_val is not None and _is_oom_err(exc_val) and self._deferred_cmds:
            for deferred_cmd in self._deferred_cmds:
                self._deferred_since_s.pop(id(deferred_cmd), None)
                deferred_cmd.pop("_heavy_defer_since_s", None)
                self.rejected_cmds.append(deferred_cmd)
            self._deferred_cmds.clear()
        try:
            if self._inflight or self._deferred_cmds or self.scheduler.active_ar_tasks or self.scheduler.completed_ar_tasks:
                if exc_val is not None and _is_oom_err(exc_val):
                    try:
                        import gc
                        import traceback

                        if exc_val.__traceback__ is not None:
                            traceback.clear_frames(exc_val.__traceback__)
                        gc.collect()
                    except Exception:
                        pass
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                try:
                    self.drain(stop_polling_after=True)
                except Exception as ar_exc:
                    self.abort_all(ar_exc)
        finally:
            if self._inflight or self._deferred_cmds:
                self.abort_all(exc_val)
            self.scheduler.external_arrival_poll = None
            self.scheduler.on_task_complete = None
            if hasattr(self.scheduler, "on_oom_reclaim"):
                self.scheduler.on_oom_reclaim = self._prev_oom_reclaim
            if hasattr(self.scheduler, "on_dit_step_done"):
                self.scheduler.on_dit_step_done = self._prev_dit_step_done
            if hasattr(self.scheduler, "has_pending_external_ar"):
                self.scheduler.has_pending_external_ar = self._prev_has_pending_ext
            if hasattr(self.scheduler, "has_deferred_heavy_ar"):
                self.scheduler.has_deferred_heavy_ar = self._prev_has_deferred_heavy
            if hasattr(self.scheduler, "rem_dit_slack_fn"):
                self.scheduler.rem_dit_slack_fn = self._prev_rem_dit_slack_fn
