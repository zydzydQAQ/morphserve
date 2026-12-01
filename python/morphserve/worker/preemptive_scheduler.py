"""MorphServe Module 4: Deterministic Layer-Chunk & Step-Preemptive Unified AR+DiT Scheduler."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager, nullcontext
import ctypes
from dataclasses import dataclass, field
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
    if device is not None:
        if isinstance(device, int):
            if device < 0:
                return None
        elif not (str(device).startswith("cuda") or getattr(device, "type", None) == "cuda"):
            return None
    ev = torch.cuda.Event(enable_timing=True)
    ev.record(torch.cuda.current_stream(device))
    return ev


@dataclass
class ArDecodeTask:
    """One interactive autoregressive text decoding request managed by the unified scheduler."""

    req_id: str
    kv_cache: Any
    curr_tokens: Any  # LongTensor [1]
    pos_ids: Any  # LongTensor [1]
    max_tokens: int
    end_token_id: int | None
    tpot_slo_ms: float
    arrival_time_s: float = 0.0
    generated_token_ids: list[int] = field(default_factory=list)
    token_timestamps_s: list[float] = field(default_factory=list)
    last_step_time_s: float = 0.0
    finished: bool = False
    max_batch_width: int = 1
    _curr_tok_int: int | None = field(default=None, repr=False)

    def next_deadline_s(self) -> float:
        base = self.last_step_time_s if self.last_step_time_s > 0.0 else self.arrival_time_s
        return base + (self.tpot_slo_ms / 1000.0)

    def inter_token_latencies_ms(self) -> list[float]:
        if len(self.token_timestamps_s) < 2:
            return []
        return [
            (self.token_timestamps_s[i] - self.token_timestamps_s[i - 1]) * 1000.0
            for i in range(1, len(self.token_timestamps_s))
        ]

    def ttft_ms(self) -> float:
        if not self.token_timestamps_s:
            return 0.0
        return max(0.0, (self.token_timestamps_s[0] - self.arrival_time_s) * 1000.0)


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
    num_layers = int(getattr(cache, "num_layers", 0))
    for lidx in range(num_layers):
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
    return (
        "out of memory" in low
        or "out of vmm memory" in low
        or "cudaerrormemoryallocation" in low
        or ("torch_call_dispatcher" in low and "aten::new_empty" in low)
    )


class UnifiedPreemptiveScheduler:
    """Single-process AR+DiT EDF scheduler (`non_preemptive`, `step_preemptive`, `layer_chunk`).

    C++17 `PreemptEdfController` (`_edf_handle`) is the sole authoritative owner of EMA latencies,
    SLO/guard configuration, adaptive `layer_chunk` bounds, and slack-coalesced microbatch selection.
    """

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
    ) -> None:
        if mode not in ("non_preemptive", "step_preemptive", "layer_chunk"):
            raise ValueError(f"unsupported scheduler mode: {mode}")
        self.pipeline = pipeline
        self.bagel = pipeline.bagel
        self.lm_model = pipeline.bagel.language_model.model
        self.lm_head = pipeline.bagel.language_model.lm_head
        self.mode = mode
        self.max_ar_tokens_per_yield = int(max_ar_tokens_per_yield)
        self.pager = pager
        self.external_arrival_poll = external_arrival_poll
        self.on_task_complete = on_task_complete
        self._step_executor = step_executor
        self.on_oom_reclaim = on_oom_reclaim

        # Config mirror used strictly on property setter writes into C++ `PreemptEdfController`.
        self._tpot_slo_ms = float(tpot_slo_ms)
        self._guard_ms = float(guard_ms)
        self._max_microbatch_cap = max(1, int(max_microbatch_cap))

        self.active_ar_tasks: deque[ArDecodeTask] = deque()
        self.completed_ar_tasks: list[ArDecodeTask] = []
        self._pending_arrivals: list[tuple[float, ArDecodeTask]] = []
        self._run_t0_s: float = 0.0
        self._last_sync_s: float = 0.0
        self._queued_gpu_ms: float = 0.0
        self._layers_since_sync: int = 0
        self._last_sync_is_true_sync: bool = True
        self._pace_anchor_event: Any | None = None
        self._pace_pending_event: Any | None = None
        self._pace_pending_layers: int = 0
        self._pace_layers_accum: int = 0
        self._step0_h2d_streaming: bool = False
        self._layer_calibrated: bool = False
        self._ar_yield_depth: int = 0
        # Split per-layer DiT EMA by CFG branch count (`num_branches`: e.g. 2/3 during CFG vs 1 during
        # non-CFG tail steps under `cfg_interval=[0.4, 1.0]`) so fast non-CFG tail steps never pollute
        # CFG-active `ema_layer_ms` or Eq. (3) adaptive chunk sizing `k`.
        self._primary_branches: int = 1
        self._last_num_branches: int | None = None
        self._ema_layer_ms_by_branches: dict[int, float] = {}
        self._cfg_layer_samples: int = 0
        self._nocfg_layer_samples: int = 0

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

        # Telemetry
        self.yield_count: int = 0
        self.ar_steps_executed: int = 0
        self.ar_compute_total_ms: float = 0.0
        self.batched_ar_yields: int = 0
        self.max_microbatch_size: int = 0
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
        ema_l = ctypes.c_double(0.0)
        ema_ar = ctypes.c_double(0.0)
        if self._edf_handle:
            self._lib.ms_edf_get_emas(
                ctypes.c_void_p(self._edf_handle),
                ctypes.byref(ema_l),
                ctypes.byref(ema_ar),
            )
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

    @contextmanager
    def ar_yield_guard(self):
        """Re-entrant guard marking that execution is servicing preempted AR work (suppresses DiT hooks)."""
        self._ar_yield_depth += 1
        try:
            yield self
        finally:
            self._ar_yield_depth = max(0, self._ar_yield_depth - 1)

    def _reset_pacing(self, *, record_anchor: bool = False) -> None:
        self._pace_anchor_event = (
            _record_cuda_timing_event(getattr(self.pipeline, "device", None)) if record_anchor else None
        )
        self._pace_pending_event = None
        self._pace_pending_layers = 0
        self._pace_layers_accum = 0

    def reset_telemetry(self, *, preserve_layer_calibration: bool = False) -> None:
        self.yield_count = 0
        self.ar_steps_executed = 0
        self.ar_compute_total_ms = 0.0
        self.batched_ar_yields = 0
        self.max_microbatch_size = 0
        self.ar_batch_width_step_counts = {}
        self._primary_branches = 1
        self._last_num_branches = None
        self._cfg_layer_samples = 0
        self._nocfg_layer_samples = 0
        if not preserve_layer_calibration:
            self.layer_times_ms = []
            self._layer_calibrated = False
            self._ema_layer_ms_by_branches = {}
        self.step_times_ms = []
        self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        self.active_ar_tasks.clear()
        self.completed_ar_tasks.clear()
        self._pending_arrivals.clear()
        self._layers_since_sync = 0
        self._last_sync_is_true_sync = True
        self._reset_pacing(record_anchor=False)

    @property
    def ema_layer_ms_nocfg(self) -> float | None:
        if self._primary_branches >= 2 and 1 in self._ema_layer_ms_by_branches:
            return float(self._ema_layer_ms_by_branches[1])
        return None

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
            if nb > self._primary_branches:
                self._primary_branches = nb
            self._lib.ms_edf_record_layer(ctypes.c_void_p(self._edf_handle), ctypes.c_double(obs_ms))
            self._ema_layer_ms_by_branches[nb] = float(self.ema_layer_ms)
            self._cfg_layer_samples += 1
            self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        else:
            prev = self._ema_layer_ms_by_branches.get(nb)
            self._ema_layer_ms_by_branches[nb] = obs_ms if prev is None else (0.7 * prev + 0.3 * obs_ms)
            self._nocfg_layer_samples += 1

    @property
    def interceptor(self) -> BagelExecutionInterceptor:
        return BagelExecutionInterceptor.for_pipeline(self.pipeline)

    def begin_session_clock(self) -> float:
        now = time.perf_counter()
        self._run_t0_s = now
        self._last_sync_s = now
        self._queued_gpu_ms = 0.0
        self._layers_since_sync = 0
        self._last_sync_is_true_sync = True
        self._primary_branches = 1
        self._last_num_branches = None
        self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
        streaming = False
        if self.pager is not None and getattr(self.pager, "vmm", None) is not None:
            res_alpha_fn = getattr(self.pager, "resident_alpha", None)
            if callable(res_alpha_fn):
                # Minor tail evictions (alpha >= 0.70, e.g. 1-8 layers restoring asynchronously after
                # Scoped VAE) are completely hidden behind Step 0's resident prefix layers; only
                # enable conservative 24 ms H2D pacing when a deep cold prefix (< 70% resident) exists.
                streaming = float(res_alpha_fn()) < 0.70
            elif callable(getattr(self.pager.vmm, "expert_resident_count", None)):
                n_lyrs = max(1, int(self.pager.num_layers))
                streaming = (int(self.pager.vmm.expert_resident_count(self.pager.expert_id)) / float(n_lyrs)) < 0.70
        self._step0_h2d_streaming = streaming
        self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        return now

    def schedule_ar_arrival(self, offset_ms: float, task: ArDecodeTask) -> None:
        """Register an AR decode task to arrive `offset_ms` after the mixed run starts."""
        self._pending_arrivals.append((float(offset_ms) / 1000.0, task))
        self._pending_arrivals.sort(key=lambda pair: pair[0])

    def admit_due_arrivals(self, now_s: float) -> int:
        """Admit scheduled and externally polled AR arrivals due at or before `now_s`; return count admitted."""
        admitted = 0
        while self._pending_arrivals and (self._run_t0_s + self._pending_arrivals[0][0]) <= now_s:
            rel_s, task = self._pending_arrivals.pop(0)
            task.arrival_time_s = self._run_t0_s + rel_s
            task.last_step_time_s = task.arrival_time_s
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

    def _earliest_deadline_s(self) -> float | None:
        if not self.active_ar_tasks:
            return None
        return min(t.next_deadline_s() for t in self.active_ar_tasks)

    def compute_adaptive_chunk_layers(self, tpot_slo_ms: float | None = None) -> int:
        """Analytical layer-chunk bound `k >= 1` evaluated directly by C++ `PreemptEdfController`."""
        ovr = -1.0 if tpot_slo_ms is None else float(tpot_slo_ms)
        return int(self._lib.ms_edf_adaptive_chunk_layers(ctypes.c_void_p(self._edf_handle), ctypes.c_double(ovr)))

    def _should_yield_now(self, now_s: float, next_unit_ms: float) -> bool:
        self.admit_due_arrivals(now_s)
        if not self.active_ar_tasks:
            return False
        earliest = self._earliest_deadline_s()
        assert earliest is not None
        return bool(
            self._lib.ms_edf_should_yield(
                ctypes.c_void_p(self._edf_handle),
                ctypes.c_double(now_s),
                ctypes.c_double(earliest),
                ctypes.c_double(next_unit_ms),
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

    def _execute_packed_ar_tasks(self, live_tasks: list[ArDecodeTask], sync_gpu: bool = True) -> int:
        if not live_tasks:
            return 0
        interceptor = BagelExecutionInterceptor.for_pipeline(self.pipeline)
        if self.pager is not None:
            interceptor.bind_pager(self.pager)

        cur_tok_vals = [
            task._curr_tok_int
            if task._curr_tok_int is not None
            else (
                int(task.curr_tokens.reshape(-1)[0].item())
                if hasattr(task.curr_tokens, "reshape")
                else int(task.curr_tokens)
            )
            for task in live_tasks
        ]
        prev_lens = [_peek_cache_seq_len(task.kv_cache) for task in live_tasks]

        t0 = time.perf_counter()
        with self.ar_yield_guard():
            try:
                next_tokens, updated_caches = interceptor.forward_ar_step_batch(
                    [t.curr_tokens for t in live_tasks],
                    [t.pos_ids for t in live_tasks],
                    [t.kv_cache for t in live_tasks],
                )
            except BaseException as exc:
                for task, plen in zip(live_tasks, prev_lens):
                    _rollback_cache_seq_len(task.kv_cache, plen)
                if _is_oom_err(exc) and self.on_oom_reclaim is not None and self.on_oom_reclaim(live_tasks) > 0:
                    for task in live_tasks:
                        if callable(getattr(task.kv_cache, "set_fast_ar_mode", None)):
                            task.kv_cache.set_fast_ar_mode(True, reserve_tokens=max(16, task.max_tokens + 4))
                    try:
                        next_tokens, updated_caches = interceptor.forward_ar_step_batch(
                            [t.curr_tokens for t in live_tasks],
                            [t.pos_ids for t in live_tasks],
                            [t.kv_cache for t in live_tasks],
                        )
                    except BaseException:
                        for task, plen in zip(live_tasks, prev_lens):
                            _rollback_cache_seq_len(task.kv_cache, plen)
                        raise
                else:
                    raise

            # Single compact D2H copy of [B] int64 token IDs also synchronizes stream completion cleanly.
            raw_tok_iter = next_tokens.detach().cpu().tolist() if hasattr(next_tokens, "detach") else list(next_tokens)
            next_ids = [int(x) for x in raw_tok_iter]
            if sync_gpu and not bool(getattr(next_tokens, "is_cuda", False)):
                _sync_cuda_if_present(getattr(self.pipeline, "device", None))
            now_s = time.perf_counter()
            batch_ms = (now_s - t0) * 1000.0

            for idx, task in enumerate(live_tasks):
                nxt_id = next_ids[idx]
                task.generated_token_ids.append(cur_tok_vals[idx])
                task.kv_cache = updated_caches[idx]
                task.curr_tokens = next_tokens[idx : idx + 1] if hasattr(next_tokens, "ndim") else nxt_id
                task._curr_tok_int = nxt_id
                task.pos_ids = task.pos_ids + 1
                task.token_timestamps_s.append(now_s)
                task.last_step_time_s = now_s
                reached_len = len(task.generated_token_ids) >= task.max_tokens
                hit_eos = task.end_token_id is not None and nxt_id == int(task.end_token_id)
                if reached_len or hit_eos:
                    task.finished = True

            n_served = len(live_tasks)
            for task in live_tasks:
                if n_served > task.max_batch_width:
                    task.max_batch_width = n_served
            if n_served > 1:
                self.batched_ar_yields += 1
            self.max_microbatch_size = max(self.max_microbatch_size, n_served)
            self.ar_batch_width_step_counts[n_served] = self.ar_batch_width_step_counts.get(n_served, 0) + 1
            self.ar_steps_executed += n_served
            self.ar_compute_total_ms += batch_ms
            self._lib.ms_edf_record_ar_batch(ctypes.c_void_p(self._edf_handle), ctypes.c_double(batch_ms))
            self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
            return n_served

    def _run_ar_microbatch(self, tasks: list[ArDecodeTask]) -> int:
        """Advance a microbatch of active AR tasks in `[B, D]` packed GEMM yield windows."""
        live = [t for t in tasks if not t.finished]
        if not live:
            return 0
        if self._step_executor is not None:
            n_served = len(live)
            for t in live:
                if n_served > t.max_batch_width:
                    t.max_batch_width = n_served
                self._step_executor(t)
            if n_served > 1:
                self.batched_ar_yields += 1
            self.max_microbatch_size = max(self.max_microbatch_size, n_served)
            self.ar_batch_width_step_counts[n_served] = self.ar_batch_width_step_counts.get(n_served, 0) + 1
            self.ar_steps_executed += n_served
            return n_served
        cap = max(1, self._max_microbatch_cap)
        served_total = 0
        for off in range(0, len(live), cap):
            served_total += self._execute_packed_ar_tasks(live[off : off + cap], sync_gpu=True)
        return served_total

    def service_one_step_round(self) -> int:
        """Serve one AR decode token across all active tasks at a DiT step boundary."""
        self.admit_due_arrivals(time.perf_counter())
        batch_len = len(self.active_ar_tasks)
        if batch_len == 0:
            return 0
        batch: list[ArDecodeTask] = []
        for _ in range(batch_len):
            if not self.active_ar_tasks:
                break
            batch.append(self.active_ar_tasks.popleft())
        served = self._run_ar_microbatch(batch)
        for task in batch:
            self._finalize_task_if_done(task)
        self.admit_due_arrivals(time.perf_counter())
        if served > 0:
            self.yield_count += 1
        return served

    def service_due_ar_tasks(self, force_all_urgent: bool = False) -> int:
        """Execute urgent AR decode steps (EDF order, `[B, D]` microbatched) via C++ `PreemptEdfController`."""
        now_s = time.perf_counter()
        self.admit_due_arrivals(now_s)
        if not self.active_ar_tasks:
            return 0
        tasks_snapshot = list(self.active_ar_tasks)
        self.active_ar_tasks.clear()
        n = len(tasks_snapshot)
        dls = (ctypes.c_double * n)(*(t.next_deadline_s() for t in tasks_snapshot))
        due_idx = (ctypes.c_size_t * n)()
        def_idx = (ctypes.c_size_t * n)()
        due_cnt = ctypes.c_size_t(0)
        def_cnt = ctypes.c_size_t(0)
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
        due = [tasks_snapshot[int(due_idx[i])] for i in range(int(due_cnt.value))]
        for i in range(int(def_cnt.value)):
            self.active_ar_tasks.append(tasks_snapshot[int(def_idx[i])])

        served = self._run_ar_microbatch(due)
        for task in due:
            self._finalize_task_if_done(task)
        self.admit_due_arrivals(time.perf_counter())
        if served > 0:
            self.yield_count += 1
        return served

    def drain_remaining_ar_tasks(self) -> None:
        """Finish any remaining or not-yet-arrived AR tasks after DiT completes via `[B, D]` packed GEMMs."""
        while self._pending_arrivals or self.active_ar_tasks:
            now_s = time.perf_counter()
            self.admit_due_arrivals(now_s)
            if not self.active_ar_tasks and self._pending_arrivals:
                rel_s, task = self._pending_arrivals.pop(0)
                task.arrival_time_s = max(now_s, self._run_t0_s + rel_s)
                task.last_step_time_s = task.arrival_time_s
                self.active_ar_tasks.append(task)
            if self.active_ar_tasks:
                batch = list(self.active_ar_tasks)
                self.active_ar_tasks.clear()
                self._run_ar_microbatch(batch)
                for task in batch:
                    self._finalize_task_if_done(task)
                self.admit_due_arrivals(time.perf_counter())

    def on_gen_layer_complete(
        self,
        layer_idx: int,
        num_layers: int,
        t_layer_start_s: float,
        *,
        num_branches: int | None = None,
    ) -> None:
        """Invoked by `BagelExecutionInterceptor` after each `mode='gen'` decoder block."""
        dev = getattr(self.pipeline, "device", None)
        eff_branches = max(1, int(num_branches)) if num_branches is not None else self._primary_branches
        if eff_branches > self._primary_branches:
            self._primary_branches = eff_branches
        if self._last_num_branches is not None and eff_branches != self._last_num_branches:
            # Never straddle a CFG -> non-CFG branch transition inside a single CUDA-event or sync timing span.
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
            self._layers_since_sync = 0
            self._last_sync_is_true_sync = False
        self._last_num_branches = eff_branches

        if (
            not self._layer_calibrated
            and not self._step0_h2d_streaming
            and eff_branches >= self._primary_branches
            and len(self.layer_times_ms) < num_layers
            and not self.active_ar_tasks
            and not self._pending_arrivals
        ):
            _sync_cuda_if_present(dev)
            now_s = time.perf_counter()
            dt_l = (now_s - t_layer_start_s) * 1000.0
            self.layer_times_ms.append(dt_l)
            self._record_layer_obs(dt_l, eff_branches)
            if len(self.layer_times_ms) >= num_layers:
                self._layer_calibrated = True
            self._last_sync_s = now_s
            self._queued_gpu_ms = 0.0
            self._layers_since_sync = 0
            self._last_sync_is_true_sync = True
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
            return

        cur_ema_layer_ms = self._active_layer_ema_ms(eff_branches)
        eff_layer_ms = max(cur_ema_layer_ms, 24.0) if self._step0_h2d_streaming else cur_ema_layer_ms
        self._queued_gpu_ms += eff_layer_ms
        self._layers_since_sync += 1
        self._pace_layers_accum += 1
        est_gpu_s = max(time.perf_counter(), self._last_sync_s + self._queued_gpu_ms / 1000.0)
        should_yield = self._should_yield_now(est_gpu_s, next_unit_ms=eff_layer_ms)

        # Bubble-free 1-chunk CUDA Event pacing in `layer_chunk` mode: keep at most 1 chunk (~38 ms)
        # ahead in the GPU stream while waiting on the previous chunk's completion event so uncontended
        # DiT steps never run 10+ seconds ahead of CPU arrival polling (bounds AR TTFT < 100 ms with 0 GPU bubble).
        if not should_yield and self.mode == "layer_chunk" and not self.active_ar_tasks:
            pace_chunk = max(1, min(4, int(round(38.0 / max(1.0, cur_ema_layer_ms)))))
            if self._pace_layers_accum >= pace_chunk:
                ev_cur = _record_cuda_timing_event(dev)
                if ev_cur is not None:
                    if self._pace_pending_event is not None:
                        self._pace_pending_event.synchronize()
                        if (
                            not self._step0_h2d_streaming
                            and self._pace_anchor_event is not None
                            and self._pace_pending_layers > 0
                        ):
                            try:
                                obs_l = float(
                                    self._pace_anchor_event.elapsed_time(self._pace_pending_event)
                                ) / float(self._pace_pending_layers)
                            except Exception:
                                obs_l = 0.0
                            self._record_layer_obs(obs_l, eff_branches)
                        self._pace_anchor_event = self._pace_pending_event
                        self._pace_pending_event = ev_cur
                        self._pace_pending_layers = self._pace_layers_accum
                        self._pace_layers_accum = 0
                        now_p = time.perf_counter()
                        self._last_sync_s = now_p
                        self._queued_gpu_ms = float(self._pace_pending_layers) * eff_layer_ms
                        self._layers_since_sync = self._pace_pending_layers
                        self._last_sync_is_true_sync = False
                        should_yield = self._should_yield_now(
                            now_p + self._queued_gpu_ms / 1000.0,
                            next_unit_ms=eff_layer_ms,
                        )
                    else:
                        if self._pace_anchor_event is None:
                            self._pace_anchor_event = ev_cur
                        self._pace_pending_event = ev_cur
                        self._pace_pending_layers = self._pace_layers_accum
                        self._pace_layers_accum = 0

        if should_yield:
            _sync_cuda_if_present(dev)
            real_now = time.perf_counter()
            if (
                self._last_sync_is_true_sync
                and self._layers_since_sync > 0
                and not self._step0_h2d_streaming
                and self._last_sync_s > 0.0
            ):
                obs_layer_ms = (real_now - self._last_sync_s) * 1000.0 / float(self._layers_since_sync)
                self._record_layer_obs(obs_layer_ms, eff_branches)
            self._last_sync_s = real_now
            self._queued_gpu_ms = 0.0
            self._layers_since_sync = 0
            self._last_sync_is_true_sync = True
            self._reset_pacing(record_anchor=False)
            self.admit_due_arrivals(real_now)
            if self.active_ar_tasks:
                self.service_due_ar_tasks(force_all_urgent=False)
                # Bounded 1x immediate post-admit re-check: if a new AR arrival just finished text prefill
                # during `service_due_ar_tasks` and tightened earliest deadline below 1 DiT layer (strictly
                # below 0.85*tpot_slo_ms so freshly-stepped 1024^2 tasks don't trigger redundant double-steps),
                # pack and service it once before resuming DiT.
                if self.active_ar_tasks:
                    recheck_now = time.perf_counter()
                    min_slack_ms = min((t.next_deadline_s() - recheck_now) * 1000.0 for t in self.active_ar_tasks)
                    if min_slack_ms < 0.85 * self.tpot_slo_ms and self._should_yield_now(
                        recheck_now, next_unit_ms=eff_layer_ms
                    ):
                        self.service_due_ar_tasks(force_all_urgent=False)
                self._last_sync_s = time.perf_counter()
                self._queued_gpu_ms = 0.0
                self._layers_since_sync = 0
                self._last_sync_is_true_sync = True
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))

    def on_dit_step_complete(self, step_start_s: float, ar_compute_before_ms: float) -> None:
        """Invoked by `BagelExecutionInterceptor` after each `bagel.forward` denoising step."""
        dev = getattr(self.pipeline, "device", None)
        step_branches = self._last_num_branches if self._last_num_branches is not None else self._primary_branches
        if self.mode in ("step_preemptive", "layer_chunk"):
            self.admit_due_arrivals(time.perf_counter())
            need_sync = bool(
                self.active_ar_tasks
                or self._pending_arrivals
                or self._step0_h2d_streaming
                or len(self.step_times_ms) < 2
            )
            if not need_sync:
                now_s = time.perf_counter()
                self._step0_h2d_streaming = False
                if self.mode != "layer_chunk":
                    self._last_sync_s = now_s
                    self._queued_gpu_ms = 0.0
                    self._layers_since_sync = 0
                    self._last_sync_is_true_sync = False
                pure_step_ms = (now_s - step_start_s) * 1000.0 - (self.ar_compute_total_ms - ar_compute_before_ms)
                self.step_times_ms.append(pure_step_ms)
                return

        _sync_cuda_if_present(dev)
        now_s = time.perf_counter()
        if (
            self._last_sync_is_true_sync
            and self._layers_since_sync > 0
            and not self._step0_h2d_streaming
            and self._last_sync_s > 0.0
        ):
            obs_layer_ms = (now_s - self._last_sync_s) * 1000.0 / float(self._layers_since_sync)
            self._record_layer_obs(obs_layer_ms, step_branches)
        self._last_sync_s = now_s
        self._queued_gpu_ms = 0.0
        self._layers_since_sync = 0
        self._last_sync_is_true_sync = True
        self._reset_pacing(record_anchor=False)
        self._step0_h2d_streaming = False
        pure_step_ms = (now_s - step_start_s) * 1000.0 - (self.ar_compute_total_ms - ar_compute_before_ms)
        self.step_times_ms.append(pure_step_ms)

        if self.mode in ("step_preemptive", "layer_chunk"):
            self.admit_due_arrivals(now_s)
            if self.active_ar_tasks:
                if self.mode == "step_preemptive":
                    self.service_one_step_round()
                    self._last_sync_s = time.perf_counter()
                    self._queued_gpu_ms = 0.0
                    self._layers_since_sync = 0
                    self._last_sync_is_true_sync = True
                elif self._should_yield_now(now_s, next_unit_ms=1.6 * self._active_layer_ema_ms(step_branches)):
                    self.service_due_ar_tasks(force_all_urgent=False)
                    if self.active_ar_tasks:
                        recheck_now = time.perf_counter()
                        min_slack_ms = min((t.next_deadline_s() - recheck_now) * 1000.0 for t in self.active_ar_tasks)
                        if min_slack_ms < 0.85 * self.tpot_slo_ms and self._should_yield_now(
                            recheck_now, next_unit_ms=1.6 * self._active_layer_ema_ms(step_branches)
                        ):
                            self.service_due_ar_tasks(force_all_urgent=False)
                    self._last_sync_s = time.perf_counter()
                    self._queued_gpu_ms = 0.0
                    self._layers_since_sync = 0
                    self._last_sync_is_true_sync = True
        self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))

    @contextmanager
    def run_session(self):
        interceptor = BagelExecutionInterceptor.for_pipeline(self.pipeline)
        if self.pager is not None:
            interceptor.bind_pager(self.pager)
        with interceptor.generation_session(scheduler=self):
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
        is_heavy_cmd: Callable[[dict[str, Any]], bool] | None = None,
        can_poll_cmds: Callable[[], bool] | None = None,
        can_admit_cmd: Callable[[dict[str, Any]], bool] | None = None,
        enforce_admit_gate_on_drain: bool = False,
        should_defer_admit_oom: Callable[[dict[str, Any], BaseException], bool] | None = None,
        drain_context_factory: Callable[[], Any] | None = None,
        init_layer_ms: float | None = None,
        preserve_layer_calibration: bool = False,
        init_ar_step_ms: float | None = None,
    ) -> None:
        self.scheduler = scheduler
        self._poll_cmds = poll_cmds
        self._admit_cmd = admit_cmd
        self._on_complete = on_complete
        self._on_abort = on_abort
        self._on_abort_deferred = on_abort_deferred
        self._on_abort_cmd = on_abort_cmd
        self._on_oom_reclaim = on_oom_reclaim
        self._is_heavy_cmd = is_heavy_cmd or (lambda cmd: bool(cmd.get("image_paths") or cmd.get("use_prev_image")))
        self._can_poll_cmds = can_poll_cmds
        self._can_admit_cmd = can_admit_cmd
        self._enforce_admit_gate_on_drain = bool(enforce_admit_gate_on_drain)
        self._should_defer_admit_oom = should_defer_admit_oom
        self._drain_context_factory = drain_context_factory
        self._init_layer_ms = init_layer_ms
        self._preserve_layer_calibration = bool(preserve_layer_calibration)
        self._init_ar_step_ms = init_ar_step_ms

        self._inflight: dict[int, Any] = {}
        self._deferred_cmds: list[dict[str, Any]] = []
        self._deferred_since_s: dict[int, float] = {}
        self.rejected_cmds: list[dict[str, Any]] = []
        self._draining: bool = False
        self._prev_oom_reclaim: Any = None

    @property
    def calibrated_layer_ms(self) -> float | None:
        if self.scheduler is not None and (
            self.scheduler.layer_calibrated or self.scheduler._cfg_layer_samples >= 4
        ):
            return float(self.scheduler.ema_layer_ms)
        return None

    @property
    def yield_count(self) -> int:
        return int(self.scheduler.yield_count) if self.scheduler is not None else 0

    def _emit_cmd_abort(self, cmd: dict[str, Any], exc: BaseException | None) -> None:
        if self._on_abort_cmd is not None:
            self._on_abort_cmd(cmd, exc)
        elif self._on_abort_deferred is not None:
            self._on_abort_deferred(cmd)

    def _poll_external(self, now_s: float) -> list[ArDecodeTask]:
        if self.scheduler is None or self._admit_cmd is None:
            return []
        allow_poll_new = (
            self._poll_cmds is not None
            and (
                (not self._draining and (self._can_poll_cmds is None or self._can_poll_cmds()))
                or (self._draining and self._can_poll_cmds is None)
            )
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
        has_live_ar = bool(existing_active)
        min_dl_s = min((t.next_deadline_s() for t in existing_active), default=0.0)
        tight_thresh_ms = min(
            float(self.scheduler.ema_ar_step_ms) + float(self.scheduler.guard_ms) + 28.0,
            0.90 * float(self.scheduler.tpot_slo_ms),
        )
        # Writer-starvation-free barrier for heavy AR turns (image VQA / swapped KV): if a deferred
        # heavy command has waited >= 400 ms while light AR turns keep arriving, stop letting new
        # light ARs bypass it so the current active batch finishes cleanly (preserving 100% TPOT)
        # and the waiting heavy AR enters immediately instead of starving until DiT drain().
        heavy_waiting_aged = any(
            self._is_heavy_cmd(m) and ((now_s - self._deferred_since_s.get(id(m), now_s)) >= 0.40)
            for m in incoming
        )
        if heavy_waiting_aged and not has_live_ar:
            aged_heavy = [
                m
                for m in incoming
                if self._is_heavy_cmd(m) and ((now_s - self._deferred_since_s.get(id(m), now_s)) >= 0.40)
            ]
            aged_ids = {id(m) for m in aged_heavy}
            incoming = aged_heavy + [m for m in incoming if id(m) not in aged_ids]

        tasks: list[ArDecodeTask] = []
        admitted_while_active = 0
        for idx, ar_msg in enumerate(incoming):
            if (
                (not self._draining or self._enforce_admit_gate_on_drain)
                and self._can_admit_cmd is not None
                and (not self._can_admit_cmd(ar_msg))
            ):
                # Leave command un-acked so WorkerRuntime re-queues it immediately after EXEC_DIT ACKs,
                # preserving the enclosing DiT turn's SLO / strict VMM headroom without aborting the AR turn.
                self._deferred_since_s.pop(id(ar_msg), None)
                self.rejected_cmds.append(ar_msg)
                continue
            is_heavy = bool(self._is_heavy_cmd(ar_msg))
            cur_now = time.perf_counter() if admitted_while_active > 0 else now_s
            if has_live_ar:
                if existing_active:
                    earliest_slack_ms = (min_dl_s - cur_now) * 1000.0
                    tight_active_slack = earliest_slack_ms < tight_thresh_ms
                else:
                    tight_active_slack = False
                # Never stall an active AR stream's TPOT clock with a heavy ViT/swap prefill,
                # >1 light prefill per yield boundary, a tight active deadline, or by bypassing
                # an aged waiting heavy AR turn.
                if (
                    is_heavy
                    or tight_active_slack
                    or admitted_while_active >= 1
                    or (heavy_waiting_aged and (not is_heavy))
                ):
                    self._deferred_since_s.setdefault(id(ar_msg), cur_now)
                    self._deferred_cmds.append(ar_msg)
                    continue
            self._deferred_since_s.pop(id(ar_msg), None)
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
                                task, handle = self._admit_cmd(ar_msg, time.perf_counter())
                            recovered = True
                        except BaseException as retry_exc:
                            exc = retry_exc
                if not recovered:
                    if (
                        self._should_defer_admit_oom is not None
                        and _is_oom_err(exc)
                        and self._should_defer_admit_oom(ar_msg, exc)
                    ):
                        # Defense-in-depth: defer un-admitted AR command (0 tokens emitted) to
                        # `rejected_cmds` so `WorkerRuntime` re-queues it right after `EXEC_DIT`
                        # unpins `moe_gen` and the enclosing DiT KV instead of killing the session.
                        self._deferred_since_s.pop(id(ar_msg), None)
                        self.rejected_cmds.append(ar_msg)
                        continue
                    # Isolate admission failure strictly to this single AR command so the enclosing
                    # DiT turn and all sibling polled commands (`incoming[idx+1:]`) are never orphaned.
                    self._emit_cmd_abort(ar_msg, exc)
                    continue
            self._inflight[id(task)] = handle
            tasks.append(task)
            if has_live_ar:
                admitted_while_active += 1
            has_live_ar = True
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
        """Drain all active and deferred mid-DiT AR tasks cleanly and emit completion callbacks."""
        if self.scheduler is None:
            return
        self.flush_completed()
        ctx_factory = self._drain_context_factory or nullcontext
        prev_draining = self._draining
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
        """Abort any uncompleted inflight or deferred AR commands cleanly."""
        if self._inflight:
            handles = list(self._inflight.values())
            self._inflight.clear()
            if self._on_abort is not None:
                for handle in handles:
                    self._on_abort(handle, exc)
        if self._deferred_cmds:
            deferred = list(self._deferred_cmds)
            self._deferred_cmds.clear()
            self._deferred_since_s.clear()
            for cmd in deferred:
                self._emit_cmd_abort(cmd, exc)
        else:
            self._deferred_since_s.clear()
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
            self._prev_oom_reclaim = self.scheduler.on_oom_reclaim
            if self._on_oom_reclaim is not None:
                self.scheduler.on_oom_reclaim = self._on_oom_reclaim
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.scheduler is None:
            return
        try:
            if (
                self._inflight
                or self._deferred_cmds
                or self.scheduler.active_ar_tasks
                or self.scheduler.completed_ar_tasks
            ):
                try:
                    self.drain(stop_polling_after=True)
                except Exception as ar_exc:
                    self.abort_all(ar_exc)
        finally:
            if self._inflight or self._deferred_cmds:
                self.abort_all(exc_val)
            self.scheduler.external_arrival_poll = None
            self.scheduler.on_task_complete = None
            self.scheduler.on_oom_reclaim = self._prev_oom_reclaim
