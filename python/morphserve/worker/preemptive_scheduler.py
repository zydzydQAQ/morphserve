"""MorphServe Module 4: Deterministic Layer-Chunk & Step-Preemptive Unified AR+DiT Controller."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager, nullcontext
import ctypes
from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Iterator, Protocol, Sequence, runtime_checkable

from morphserve._core import get_core_lib

from .bagel_interceptor import BagelExecutionInterceptor, _sync_cuda_if_present


def _is_cuda_timing_device(device: Any) -> bool:
    try:
        import torch
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False
    if device is None:
        return True
    if isinstance(device, int):
        return device >= 0
    if getattr(device, "type", None) == "cuda":
        return True
    return isinstance(device, str) and device.startswith("cuda")


def _record_cuda_timing_event(device: Any) -> Any | None:
    if not _is_cuda_timing_device(device):
        return None
    import torch

    ev = torch.cuda.Event(enable_timing=True)
    ev.record(torch.cuda.current_stream(device))
    return ev


def _normalize_resolution_bucket(resolution_bucket: int | tuple[int, int] | list[int] | None) -> int:
    if resolution_bucket is None or isinstance(resolution_bucket, bool):
        return 0
    if isinstance(resolution_bucket, (tuple, list)):
        return max((max(0, int(x)) for x in resolution_bucket), default=0)
    return max(0, int(resolution_bucket))


def _parse_budget_ms(cmd: dict[str, Any], default_ms: float) -> float:
    raw_b = cmd.get("_slo_budget_ms", default_ms)
    if raw_b in (None, "") or isinstance(raw_b, bool):
        return default_ms
    try:
        parsed = float(raw_b)
        return max(0.0, parsed) if math.isfinite(parsed) else default_ms
    except (TypeError, ValueError):
        return default_ms


@dataclass
class ArDecodeTask:
    """One interactive autoregressive text decoding request managed by the preemption controller."""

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
        return [
            (self.token_timestamps_s[i] - self.token_timestamps_s[i - 1]) * 1000.0
            for i in range(1, len(self.token_timestamps_s))
        ]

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


try:
    from morphserve.vmm.oom import is_oom_exception as _vmm_is_oom_exception
except ImportError:
    _vmm_is_oom_exception = None  # type: ignore[assignment]


def _is_oom_err(exc: BaseException) -> bool:
    if _vmm_is_oom_exception is not None:
        try:
            if _vmm_is_oom_exception(exc):
                return True
        except Exception:
            pass
    if isinstance(exc, MemoryError) or type(exc).__name__ in ("OutOfMemoryError", "VmmOutOfMemoryError"):
        return True
    low = str(exc).lower()
    return any(
        tok in low
        for tok in (
            "out of memory",
            "out of vmm memory",
            "cudaerrormemoryallocation",
            "cuda_error_out_of_memory",
            "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed",
        )
    ) or ("torch_call_dispatcher" in low and "aten::new_empty" in low)


# ==================== 1. EDF Kernel Seam (C++ RAII & Pure-Python Parity Mirror) ====================


@runtime_checkable
class EdfKernel(Protocol):
    """Pluggable EDF decision kernel backing `PreemptionController` (C++ RAII or pure-Python mirror)."""

    def get_emas(self) -> tuple[float, float]: ...

    def set_state(
        self,
        *,
        tpot_slo_ms: float,
        guard_ms: float,
        ema_layer_ms: float,
        ema_ar_step_ms: float,
        max_microbatch_cap: int,
    ) -> None: ...

    def record_layer(self, obs_ms: float) -> float: ...

    def record_ar_batch(self, batch_ms: float, batch_width: int = 1) -> float: ...

    def predicted_ar_step_ms(self, batch_width: int = 1) -> float: ...

    def adaptive_chunk_layers(self, override_tpot_slo_ms: float = -1.0, active_batch_width: int = 1) -> int: ...

    def should_yield(
        self,
        now_s: float,
        earliest_deadline_s: float,
        next_unit_ms: float,
        active_batch_width: int = 1,
    ) -> bool: ...

    def select_microbatch(
        self,
        now_s: float,
        deadlines_s: Sequence[float],
        *,
        force_all_urgent: bool = False,
    ) -> tuple[list[int], list[int]]: ...

    def close(self) -> None: ...


class CppEdfKernel:
    """RAII wrapper around C++17 `PreemptEdfController` (`ms_edf_*` C API)."""

    def __init__(
        self,
        num_layers: int,
        tpot_slo_ms: float = 101.4,
        guard_ms: float = 12.0,
        init_layer_ms: float = 10.5,
        init_ar_step_ms: float = 51.0,
        max_microbatch_cap: int = 8,
        *,
        lib: Any | None = None,
    ) -> None:
        self._lib = lib if lib is not None else get_core_lib()
        self._handle: int = int(
            self._lib.ms_edf_create(
                ctypes.c_int(max(1, int(num_layers))),
                ctypes.c_double(float(tpot_slo_ms)),
                ctypes.c_double(float(guard_ms)),
                ctypes.c_double(float(init_layer_ms)),
                ctypes.c_double(float(init_ar_step_ms)),
                ctypes.c_int(max(1, int(max_microbatch_cap))),
            )
            or 0
        )
        self._has_width_chunk = hasattr(self._lib, "ms_edf_adaptive_chunk_layers_for_width")
        self._has_width_yield = hasattr(self._lib, "ms_edf_should_yield_for_width")
        self._has_width_record = hasattr(self._lib, "ms_edf_record_ar_batch_width")
        self._has_pred_ar = hasattr(self._lib, "ms_edf_predicted_ar_step_ms")

    @property
    def lib(self) -> Any:
        return self._lib

    @property
    def handle(self) -> int:
        return self._handle

    def close(self) -> None:
        h = self._handle
        if h:
            self._handle = 0
            try:
                self._lib.ms_edf_destroy(ctypes.c_void_p(h))
            except Exception:
                pass

    def __del__(self) -> None:
        if getattr(self, "_handle", 0):
            self.close()

    def get_emas(self) -> tuple[float, float]:
        ema_l, ema_ar = ctypes.c_double(0.0), ctypes.c_double(0.0)
        if self._handle:
            self._lib.ms_edf_get_emas(ctypes.c_void_p(self._handle), ctypes.byref(ema_l), ctypes.byref(ema_ar))
        return float(ema_l.value), float(ema_ar.value)

    def set_state(
        self,
        *,
        tpot_slo_ms: float,
        guard_ms: float,
        ema_layer_ms: float,
        ema_ar_step_ms: float,
        max_microbatch_cap: int,
    ) -> None:
        if not self._handle:
            return
        self._lib.ms_edf_set_state(
            ctypes.c_void_p(self._handle),
            ctypes.c_double(float(tpot_slo_ms)),
            ctypes.c_double(float(guard_ms)),
            ctypes.c_double(float(ema_layer_ms)),
            ctypes.c_double(float(ema_ar_step_ms)),
            ctypes.c_int(max(1, int(max_microbatch_cap))),
        )

    def record_layer(self, obs_ms: float) -> float:
        if not self._handle:
            return 0.0
        return float(self._lib.ms_edf_record_layer(ctypes.c_void_p(self._handle), ctypes.c_double(float(obs_ms))))

    def record_ar_batch(self, batch_ms: float, batch_width: int = 1) -> float:
        if not self._handle:
            return 0.0
        if self._has_width_record:
            return float(
                self._lib.ms_edf_record_ar_batch_width(
                    ctypes.c_void_p(self._handle), ctypes.c_double(float(batch_ms)), ctypes.c_int(int(batch_width))
                )
            )
        return float(self._lib.ms_edf_record_ar_batch(ctypes.c_void_p(self._handle), ctypes.c_double(float(batch_ms))))

    def predicted_ar_step_ms(self, batch_width: int = 1) -> float:
        if not self._handle:
            return 0.0
        if self._has_pred_ar:
            return float(
                self._lib.ms_edf_predicted_ar_step_ms(ctypes.c_void_p(self._handle), ctypes.c_int(int(batch_width)))
            )
        return self.get_emas()[1] + 3.5 * float(max(0, int(batch_width) - 1))

    def adaptive_chunk_layers(self, override_tpot_slo_ms: float = -1.0, active_batch_width: int = 1) -> int:
        if not self._handle:
            return 1
        ovr = float(override_tpot_slo_ms)
        width = max(1, int(active_batch_width))
        if self._has_width_chunk:
            return int(
                self._lib.ms_edf_adaptive_chunk_layers_for_width(
                    ctypes.c_void_p(self._handle), ctypes.c_double(ovr), ctypes.c_int(width)
                )
            )
        return int(self._lib.ms_edf_adaptive_chunk_layers(ctypes.c_void_p(self._handle), ctypes.c_double(ovr)))

    def should_yield(
        self,
        now_s: float,
        earliest_deadline_s: float,
        next_unit_ms: float,
        active_batch_width: int = 1,
    ) -> bool:
        if not self._handle:
            return False
        if self._has_width_yield:
            return bool(
                self._lib.ms_edf_should_yield_for_width(
                    ctypes.c_void_p(self._handle),
                    ctypes.c_double(float(now_s)),
                    ctypes.c_double(float(earliest_deadline_s)),
                    ctypes.c_double(float(next_unit_ms)),
                    ctypes.c_int(max(1, int(active_batch_width))),
                )
            )
        return bool(
            self._lib.ms_edf_should_yield(
                ctypes.c_void_p(self._handle),
                ctypes.c_double(float(now_s)),
                ctypes.c_double(float(earliest_deadline_s)),
                ctypes.c_double(float(next_unit_ms)),
            )
        )

    def select_microbatch(
        self,
        now_s: float,
        deadlines_s: Sequence[float],
        *,
        force_all_urgent: bool = False,
    ) -> tuple[list[int], list[int]]:
        n = len(deadlines_s)
        if n == 0 or not self._handle:
            return [], []
        dls = (ctypes.c_double * n)(*(float(d) for d in deadlines_s))
        due_idx, def_idx = (ctypes.c_size_t * n)(), (ctypes.c_size_t * n)()
        due_cnt, def_cnt = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self._lib.ms_edf_select_microbatch(
            ctypes.c_void_p(self._handle),
            ctypes.c_double(float(now_s)),
            dls,
            ctypes.c_size_t(n),
            1 if force_all_urgent else 0,
            due_idx,
            ctypes.byref(due_cnt),
            def_idx,
            ctypes.byref(def_cnt),
        )
        return (
            [int(due_idx[i]) for i in range(int(due_cnt.value))],
            [int(def_idx[i]) for i in range(int(def_cnt.value))],
        )


class PythonEdfKernel:
    """Exact pure-Python mirror of `src/morphserve/control/preempt_edf.cpp` for zero-`.so` tests."""

    __slots__ = (
        "_num_layers",
        "_tpot_slo_ms",
        "_guard_ms",
        "_ema_layer_ms",
        "_ema_ar_base_ms",
        "_ema_ar_per_extra_ms",
        "_max_microbatch_cap",
    )

    def __init__(
        self,
        num_layers: int = 28,
        tpot_slo_ms: float = 101.4,
        guard_ms: float = 12.0,
        init_layer_ms: float = 10.5,
        init_ar_step_ms: float = 51.0,
        max_microbatch_cap: int = 8,
    ) -> None:
        self._num_layers = max(1, int(num_layers))
        self._tpot_slo_ms = float(tpot_slo_ms)
        self._guard_ms = float(guard_ms)
        self._ema_layer_ms = float(init_layer_ms)
        self._ema_ar_base_ms = float(init_ar_step_ms)
        self._ema_ar_per_extra_ms = 3.5
        self._max_microbatch_cap = max(1, int(max_microbatch_cap))

    def get_emas(self) -> tuple[float, float]:
        return self._ema_layer_ms, self._ema_ar_base_ms

    def set_state(
        self,
        *,
        tpot_slo_ms: float,
        guard_ms: float,
        ema_layer_ms: float,
        ema_ar_step_ms: float,
        max_microbatch_cap: int,
    ) -> None:
        self._tpot_slo_ms = float(tpot_slo_ms)
        self._guard_ms = float(guard_ms)
        self._ema_layer_ms = float(ema_layer_ms)
        self._ema_ar_base_ms = float(ema_ar_step_ms)
        self._max_microbatch_cap = max(1, int(max_microbatch_cap))

    def predicted_ar_step_ms(self, batch_width: int = 1) -> float:
        extra = max(0, int(batch_width) - 1)
        return self._ema_ar_base_ms + self._ema_ar_per_extra_ms * float(extra)

    def adaptive_chunk_layers(self, override_tpot_slo_ms: float = -1.0, active_batch_width: int = 1) -> int:
        slo = float(override_tpot_slo_ms) if float(override_tpot_slo_ms) > 0.0 else self._tpot_slo_ms
        budget_ms = max(0.0, slo - self.predicted_ar_step_ms(active_batch_width) - self._guard_ms)
        if self._ema_layer_ms <= 0.0:
            return 1
        k = int(math.floor(budget_ms / self._ema_layer_ms))
        return max(1, min(self._num_layers, k))

    def coalesce_window_ms(self, cand_batch_width: int) -> float:
        width = max(1, int(cand_batch_width))
        k_eff = max(1, self.adaptive_chunk_layers(-1.0, width))
        return self.predicted_ar_step_ms(width) + float(k_eff) * self._ema_layer_ms + self._guard_ms

    def record_layer(self, obs_ms: float) -> float:
        self._ema_layer_ms = 0.7 * self._ema_layer_ms + 0.3 * float(obs_ms)
        return self._ema_layer_ms

    def record_ar_batch(self, batch_ms: float, batch_width: int = 1) -> float:
        bw = int(batch_width)
        val = float(batch_ms)
        if bw <= 1:
            self._ema_ar_base_ms = 0.5 * self._ema_ar_base_ms + 0.5 * val
            return self._ema_ar_base_ms
        extra = float(bw - 1)
        prev_per_extra = self._ema_ar_per_extra_ms
        per_extra_obs = min(25.0, max(0.0, (val - self._ema_ar_base_ms) / extra))
        self._ema_ar_per_extra_ms = 0.7 * self._ema_ar_per_extra_ms + 0.3 * per_extra_obs
        implied_base = max(0.5, val - prev_per_extra * extra)
        self._ema_ar_base_ms = 0.85 * self._ema_ar_base_ms + 0.15 * implied_base
        return self.predicted_ar_step_ms(bw)

    def should_yield(
        self,
        now_s: float,
        earliest_deadline_s: float,
        next_unit_ms: float,
        active_batch_width: int = 1,
    ) -> bool:
        predicted_finish_ms = (
            (float(now_s) - float(earliest_deadline_s)) * 1000.0
            + float(next_unit_ms)
            + self.predicted_ar_step_ms(active_batch_width)
            + self._guard_ms
        )
        return predicted_finish_ms >= 0.0

    def select_microbatch(
        self,
        now_s: float,
        deadlines_s: Sequence[float],
        *,
        force_all_urgent: bool = False,
    ) -> tuple[list[int], list[int]]:
        n = len(deadlines_s)
        if n == 0:
            return [], []
        dls = [float(d) for d in deadlines_s]
        ordered = sorted(range(n), key=lambda idx: dls[idx])
        max_serve = max(1, self._max_microbatch_cap)
        earliest_slack_ms = (dls[ordered[0]] - float(now_s)) * 1000.0
        earliest_feasible_solo = earliest_slack_ms >= self.predicted_ar_step_ms(1)
        due: list[int] = []
        deferred: list[int] = []
        for rank_idx, orig_idx in enumerate(ordered):
            slack_ms = (dls[orig_idx] - float(now_s)) * 1000.0
            if force_all_urgent or rank_idx == 0:
                due.append(orig_idx)
                continue
            if len(due) >= max_serve:
                deferred.append(orig_idx)
                continue
            cand_width = len(due) + 1
            pred_cand_ms = self.predicted_ar_step_ms(cand_width)
            w_coal_ms = self.coalesce_window_ms(cand_width)
            breaks_leader = earliest_feasible_solo and (pred_cand_ms > earliest_slack_ms)
            if slack_ms <= w_coal_ms and not breaks_leader:
                due.append(orig_idx)
            else:
                deferred.append(orig_idx)
        return due, deferred

    def close(self) -> None:
        return None


# ==================== 2. Deep DiT-SLO Budget Tracker (Guard-5 + Live Slack + InternVL-U Waves) ====================


class DitSloBudgetTracker:
    """In-process owner of Guard-5 DiT-SLO protection, signed live slack (3-zone burst),
    remaining DiT wall estimation, and InternVL-U wave eligibility."""

    __slots__ = (
        "guard_enabled",
        "dit_slo_intact",
        "dit_slo_slack_ms",
        "live_dit_slack_init_ms",
        "est_dit_ms",
        "total_dit_steps",
        "start_ms",
        "est_wave_ms",
        "generous_aged_slack_ms",
        "resolution_bucket",
        "_clock",
    )

    def __init__(
        self,
        *,
        guard_enabled: bool = False,
        dit_slo_intact: bool = False,
        dit_slo_slack_ms: float = 0.0,
        live_dit_slack_init_ms: float | None = None,
        est_dit_ms: float = 0.0,
        total_dit_steps: int = 0,
        start_ms: float | None = None,
        clock: Callable[[], float] | None = None,
        est_wave_ms: float = 1600.0,
        generous_aged_slack_ms: float | None = None,
        resolution_bucket: int = 0,
    ) -> None:
        self._clock: Callable[[], float] = clock or time.perf_counter
        self.guard_enabled = bool(guard_enabled)
        self.dit_slo_intact = bool(dit_slo_intact)
        self.dit_slo_slack_ms = max(0.0, float(dit_slo_slack_ms)) if self.dit_slo_intact else 0.0
        self.live_dit_slack_init_ms = (
            float(live_dit_slack_init_ms)
            if live_dit_slack_init_ms is not None
            else (self.dit_slo_slack_ms if self.dit_slo_intact else None)
        )
        self.est_dit_ms = max(0.0, float(est_dit_ms))
        self.total_dit_steps = max(0, int(total_dit_steps))
        self.start_ms = float(start_ms) if start_ms is not None else (self._clock() * 1000.0)
        self.est_wave_ms = float(est_wave_ms)
        self.generous_aged_slack_ms = (
            float(generous_aged_slack_ms) if generous_aged_slack_ms is not None else (self.est_wave_ms + 2400.0)
        )
        self.resolution_bucket = _normalize_resolution_bucket(resolution_bucket)

    @classmethod
    def from_dit_cmd(
        cls,
        cmd: dict[str, Any],
        *,
        guard_enabled: bool,
        hw_key: tuple[int, int] = (512, 512),
        clock: Callable[[], float] | None = None,
        est_wave_ms: float = 1600.0,
        generous_aged_slack_ms: float | None = None,
    ) -> "DitSloBudgetTracker":
        dit_slo_intact = bool(guard_enabled) and bool(cmd.get("dit_slo_intact", False))
        dit_slo_slack_ms = max(0.0, float(cmd.get("dit_slo_slack_ms", 0.0))) if dit_slo_intact else 0.0
        raw_live = cmd.get("live_dit_slack_ms")
        live_init: float | None = None
        if raw_live is not None and not isinstance(raw_live, bool):
            try:
                parsed_live = float(raw_live)
                if math.isfinite(parsed_live):
                    live_init = parsed_live
            except (TypeError, ValueError):
                live_init = None
        elif dit_slo_intact:
            live_init = dit_slo_slack_ms

        raw_est = cmd.get("est_dit_ms")
        parsed_est = 0.0
        if raw_est not in (None, "") and not isinstance(raw_est, bool):
            try:
                val = float(raw_est)
                if math.isfinite(val):
                    parsed_est = val
            except (TypeError, ValueError):
                parsed_est = 0.0

        total_steps = max(0, int(cmd.get("dit_steps", 0) or 0))
        if parsed_est > 0.0:
            est_dit_ms = parsed_est
        elif max(int(hw_key[0]), int(hw_key[1])) >= 1024:
            est_dit_ms = 19000.0
        elif total_steps > 0:
            est_dit_ms = max(0.0, float(total_steps) * 245.0)
        else:
            est_dit_ms = 0.0

        return cls(
            guard_enabled=guard_enabled,
            dit_slo_intact=dit_slo_intact,
            dit_slo_slack_ms=dit_slo_slack_ms,
            live_dit_slack_init_ms=live_init,
            est_dit_ms=est_dit_ms,
            total_dit_steps=total_steps,
            clock=clock,
            est_wave_ms=est_wave_ms,
            generous_aged_slack_ms=generous_aged_slack_ms,
            resolution_bucket=max(int(hw_key[0]), int(hw_key[1])),
        )

    def remaining_wall_ms(
        self,
        *,
        step_times_ms: Sequence[float] = (),
        ar_compute_total_ms: float = 0.0,
        now_s: float | None = None,
        has_controller: bool = True,
    ) -> float:
        if has_controller and self.total_dit_steps > 0 and step_times_ms:
            done = len(step_times_ms)
            rem_steps = max(0, self.total_dit_steps - done)
            if rem_steps == 0:
                return 0.0
            avg_step_ms = sum(max(0.0, float(x)) for x in step_times_ms) / float(done)
            if avg_step_ms > 0.0:
                return max(0.0, float(rem_steps) * avg_step_ms)
            if self.est_dit_ms > 0.0:
                return max(0.0, float(rem_steps) * (self.est_dit_ms / float(self.total_dit_steps)))
        if self.est_dit_ms <= 0.0:
            return 0.0
        now_ms = (self._clock() if now_s is None else float(now_s)) * 1000.0
        dit_elapsed_ms = max(0.0, (now_ms - self.start_ms) - float(ar_compute_total_ms))
        rem_ms = self.est_dit_ms - dit_elapsed_ms
        if self.total_dit_steps > 0:
            per_step_est = self.est_dit_ms / float(self.total_dit_steps)
            unstarted_floor = float(max(0, self.total_dit_steps - 1)) * per_step_est if has_controller else 0.0
            if rem_ms <= 0.0:
                return max(5001.0, float(max(1, self.total_dit_steps - 1)) * max(per_step_est, dit_elapsed_ms))
            return max(rem_ms, unstarted_floor)
        return max(0.0, rem_ms)

    def remaining_guarded_slack_ms(
        self,
        *,
        ar_compute_total_ms: float = 0.0,
        active_tasks: Sequence[ArDecodeTask] = (),
        ema_ar_step_ms: float = 51.0,
    ) -> float:
        rem_toks = max((max(0, int(t.max_tokens) - len(t.generated_token_ids)) for t in active_tasks), default=0)
        return self.dit_slo_slack_ms - float(ar_compute_total_ms) - float(rem_toks) * float(ema_ar_step_ms)

    def live_remaining_slack_ms(
        self,
        *,
        ar_compute_total_ms: float = 0.0,
        active_tasks: Sequence[ArDecodeTask] = (),
        ema_ar_step_ms: float = 51.0,
    ) -> float | None:
        if self.live_dit_slack_init_ms is None:
            return None
        rem_toks = max((max(0, int(t.max_tokens) - len(t.generated_token_ids)) for t in active_tasks), default=0)
        return float(self.live_dit_slack_init_ms) - float(ar_compute_total_ms) - float(rem_toks) * float(ema_ar_step_ms)

    def can_poll(
        self,
        *,
        step_times_ms: Sequence[float] = (),
        ar_compute_total_ms: float = 0.0,
        active_tasks: Sequence[ArDecodeTask] = (),
        ema_ar_step_ms: float = 51.0,
        now_s: float | None = None,
        has_controller: bool = True,
    ) -> bool:
        if not self.dit_slo_intact:
            return True
        if (
            self.remaining_guarded_slack_ms(
                ar_compute_total_ms=ar_compute_total_ms,
                active_tasks=active_tasks,
                ema_ar_step_ms=ema_ar_step_ms,
            )
            >= 900.0
        ):
            return True
        return (
            self.remaining_wall_ms(
                step_times_ms=step_times_ms,
                ar_compute_total_ms=ar_compute_total_ms,
                now_s=now_s,
                has_controller=has_controller,
            )
            > 125.0
        )

    def can_admit_for_dit_slo(
        self,
        cmd: dict[str, Any],
        *,
        is_heavy: bool,
        step_times_ms: Sequence[float] = (),
        ar_compute_total_ms: float = 0.0,
        active_tasks: Sequence[ArDecodeTask] = (),
        ema_ar_step_ms: float = 51.0,
        now_s: float | None = None,
        has_controller: bool = True,
    ) -> bool:
        if not self.dit_slo_intact:
            return True
        req_toks = max(1, int(cmd.get("max_ar_tokens", 32)))
        prefill_ms = 140.0 if is_heavy else 45.0
        ema_ar = float(ema_ar_step_ms)
        if active_tasks:
            rem_act = max(max(0, int(t.max_tokens) - len(t.generated_token_ids)) for t in active_tasks)
            est_ms = prefill_ms + min(req_toks, rem_act) * 14.0 + max(0, req_toks - rem_act) * ema_ar
        else:
            est_ms = prefill_ms + req_toks * ema_ar
        intact = bool(cmd.get("_slo_intact", True))
        rem_slack = self.remaining_guarded_slack_ms(
            ar_compute_total_ms=ar_compute_total_ms,
            active_tasks=active_tasks,
            ema_ar_step_ms=ema_ar,
        )
        if rem_slack >= est_ms + (800.0 if intact else 2000.0):
            return True
        ar_budget_ms = _parse_budget_ms(cmd, 6000.0)
        max_defer_ms = min(3500.0, 0.50 * ar_budget_ms) if intact else min(5000.0, 0.80 * ar_budget_ms)
        return (
            self.remaining_wall_ms(
                step_times_ms=step_times_ms,
                ar_compute_total_ms=ar_compute_total_ms,
                now_s=now_s,
                has_controller=has_controller,
            )
            > max_defer_ms
        )

    def can_preempt_wave(self, *, preempt_yield_ms: float = 0.0) -> bool:
        return (not self.dit_slo_intact) or (self.dit_slo_slack_ms - float(preempt_yield_ms)) >= self.est_wave_ms

    def wave_eligible(
        self,
        wave: Sequence[dict[str, Any]],
        *,
        now_s: float,
        preempt_yield_ms: float = 0.0,
        rem_slack_ms: float | None = None,
        enqueue_time_fn: Callable[[dict[str, Any], float], float] | None = None,
    ) -> bool:
        if not self.dit_slo_intact:
            return True
        eff_rem = (
            float(rem_slack_ms) if rem_slack_ms is not None else (self.dit_slo_slack_ms - float(preempt_yield_ms))
        )
        if eff_rem < self.est_wave_ms:
            return False
        has_intact = False
        for c in wave:
            if "_slo_budget_ms" not in c:
                return True
            if enqueue_time_fn is not None:
                recv_s = float(enqueue_time_fn(c, now_s))
            else:
                raw_enq = c.get("_enqueue_time_s")
                if raw_enq is not None and not isinstance(raw_enq, bool):
                    try:
                        parsed = float(raw_enq)
                        recv_s = parsed if math.isfinite(parsed) else now_s
                    except (TypeError, ValueError):
                        recv_s = now_s
                else:
                    recv_s = now_s
            if float(c.get("_slo_budget_ms", 0.0)) - max(0.0, (now_s - recv_s) * 1000.0) >= 0.0:
                return True
            if bool(c.get("_slo_intact", False)):
                has_intact = True
        return bool(has_intact and eff_rem >= self.generous_aged_slack_ms)


# ==================== 3. Session Policy & Typed Admitter Protocol ====================


@dataclass(frozen=True, slots=True)
class SessionPolicy:
    """Immutable configuration governing mid-DiT preemption admission, Guard-3/5, and drain behavior."""

    dit_budget: DitSloBudgetTracker | None = None
    enforce_admit_gate_on_drain: bool = False
    allow_poll_on_drain: bool | None = None
    init_layer_ms: float | None = None
    preserve_layer_calibration: bool = False
    resolution_bucket: int | tuple[int, int] | None = None
    init_ar_step_ms: float | None = None
    drain_context_factory: Callable[[], Any] | None = None
    heavy_defer_cap_ms: float = 2500.0
    heavy_defer_budget_frac: float = 0.45
    heavy_aged_threshold_s: float = 0.40
    light_defer_cap_ms: float = 1500.0
    light_defer_min_cap_ms: float = 100.0
    light_defer_budget_frac: float = 0.45
    idle_light_burst_cap: int = 4
    idle_light_burst_window_s: float = 0.120
    light_prefill_margin_ms: float = 12.0
    release_cache_fn: Callable[[], Any] | None = None


@runtime_checkable
class ArTurnAdmitter(Protocol):
    """Typed boundary for polling, classifying, admitting, completing, and aborting mid-DiT AR commands."""

    def poll_commands(self) -> list[dict[str, Any]]: ...

    def has_pending_commands(self) -> bool: ...

    def is_heavy(self, cmd: dict[str, Any], *, has_live_ar: bool) -> bool: ...

    def can_poll(self) -> bool: ...

    def can_admit(self, cmd: dict[str, Any], *, has_live_ar: bool) -> bool: ...

    def admit(self, cmd: dict[str, Any], now_s: float, *, has_live_ar: bool) -> tuple[ArDecodeTask, Any]: ...

    def on_complete(self, task: ArDecodeTask, handle: Any) -> None: ...

    def on_abort_handle(self, handle: Any, exc: BaseException | None) -> None: ...

    def on_abort_cmd(self, cmd: dict[str, Any], exc: BaseException | None) -> None: ...

    def on_oom_reclaim(self, active_tasks: list[ArDecodeTask]) -> int: ...

    def should_defer_admit_oom(self, cmd: dict[str, Any], exc: BaseException) -> bool: ...

    def on_dit_step_done(self) -> None: ...


class BaseArTurnAdmitter:
    """Safe default `ArTurnAdmitter` implementation so concrete adapters/fakes only override needed hooks."""

    def poll_commands(self) -> list[dict[str, Any]]:
        return []

    def has_pending_commands(self) -> bool:
        return False

    def is_heavy(self, cmd: dict[str, Any], *, has_live_ar: bool) -> bool:
        del has_live_ar
        return bool((not cmd.get("_prefilled")) and (cmd.get("image_paths") or cmd.get("use_prev_image")))

    def can_poll(self) -> bool:
        return True

    def can_admit(self, cmd: dict[str, Any], *, has_live_ar: bool) -> bool:
        del cmd, has_live_ar
        return True

    def admit(self, cmd: dict[str, Any], now_s: float, *, has_live_ar: bool) -> tuple[ArDecodeTask, Any]:
        del cmd, now_s, has_live_ar
        raise NotImplementedError("BaseArTurnAdmitter.admit must be implemented by concrete admitter")

    def on_complete(self, task: ArDecodeTask, handle: Any) -> None:
        del task, handle

    def on_abort_handle(self, handle: Any, exc: BaseException | None) -> None:
        del handle, exc

    def on_abort_cmd(self, cmd: dict[str, Any], exc: BaseException | None) -> None:
        del cmd, exc

    def on_oom_reclaim(self, active_tasks: list[ArDecodeTask]) -> int:
        del active_tasks
        return 0

    def should_defer_admit_oom(self, cmd: dict[str, Any], exc: BaseException) -> bool:
        del cmd, exc
        return False

    def on_dit_step_done(self) -> None:
        return None

    def release_cache_on_oom(self) -> bool:
        """Optional OOM cache-release hook routed via Layer-4 `HbmBudgetCoordinator`; return True if handled."""
        return False


@dataclass(slots=True)
class _DeferredCmdEntry:
    cmd: dict[str, Any]
    first_seen_s: float
    is_heavy_initial: bool


class _LegacyCallbackAdmitter(BaseArTurnAdmitter):
    """Phase 2A compatibility bridge translating legacy `PreemptionSession` callback kwargs to `ArTurnAdmitter`."""

    def __init__(
        self,
        *,
        controller: Any,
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
        should_defer_admit_oom: Callable[[dict[str, Any], BaseException], bool] | None = None,
        has_pending_cmds: Callable[[], bool] | None = None,
    ) -> None:
        self._controller = controller
        self._poll_cmds = poll_cmds
        self._admit_cmd = admit_cmd
        self._on_complete = on_complete
        self._on_abort = on_abort
        self._on_abort_deferred = on_abort_deferred
        self._on_abort_cmd = on_abort_cmd
        self._on_oom_reclaim = on_oom_reclaim
        self._on_dit_step_done = on_dit_step_done
        self._is_heavy_cmd = is_heavy_cmd or (
            lambda cmd: bool((not cmd.get("_prefilled")) and (cmd.get("image_paths") or cmd.get("use_prev_image")))
        )
        self._can_poll_cmds = can_poll_cmds
        self._can_admit_cmd = can_admit_cmd
        self._should_defer_admit_oom = should_defer_admit_oom
        self._has_pending_cmds = has_pending_cmds

    @contextmanager
    def _mirror_live_ar(self, has_live_ar: bool) -> Iterator[None]:
        ctrl = self._controller
        if ctrl is None:
            yield
            return
        prev = bool(getattr(ctrl, "_poll_has_live_ar", False))
        ctrl._poll_has_live_ar = bool(has_live_ar)
        try:
            yield
        finally:
            ctrl._poll_has_live_ar = prev

    def poll_commands(self) -> list[dict[str, Any]]:
        return list(self._poll_cmds()) if self._poll_cmds is not None else []

    def has_pending_commands(self) -> bool:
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

    def is_heavy(self, cmd: dict[str, Any], *, has_live_ar: bool) -> bool:
        with self._mirror_live_ar(has_live_ar):
            return bool(self._is_heavy_cmd(cmd))

    def can_poll(self) -> bool:
        return True if self._can_poll_cmds is None else bool(self._can_poll_cmds())

    def can_admit(self, cmd: dict[str, Any], *, has_live_ar: bool) -> bool:
        if self._can_admit_cmd is None:
            return True
        with self._mirror_live_ar(has_live_ar):
            return bool(self._can_admit_cmd(cmd))

    def admit(self, cmd: dict[str, Any], now_s: float, *, has_live_ar: bool) -> tuple[ArDecodeTask, Any]:
        assert self._admit_cmd is not None
        with self._mirror_live_ar(has_live_ar):
            return self._admit_cmd(cmd, now_s)

    def on_complete(self, task: ArDecodeTask, handle: Any) -> None:
        if self._on_complete is not None:
            self._on_complete(task, handle)

    def on_abort_handle(self, handle: Any, exc: BaseException | None) -> None:
        if self._on_abort is not None:
            self._on_abort(handle, exc)

    def on_abort_cmd(self, cmd: dict[str, Any], exc: BaseException | None) -> None:
        if self._on_abort_cmd is not None:
            self._on_abort_cmd(cmd, exc)
        elif self._on_abort_deferred is not None:
            self._on_abort_deferred(cmd)

    def on_oom_reclaim(self, active_tasks: list[ArDecodeTask]) -> int:
        if self._on_oom_reclaim is None:
            return 0
        return int(self._on_oom_reclaim(active_tasks))

    def should_defer_admit_oom(self, cmd: dict[str, Any], exc: BaseException) -> bool:
        if self._should_defer_admit_oom is None:
            return False
        return bool(self._should_defer_admit_oom(cmd, exc))

    def on_dit_step_done(self) -> None:
        if self._on_dit_step_done is not None:
            self._on_dit_step_done()


# ==================== 4. Deep PreemptionController (+ UnifiedPreemptiveScheduler Compat) ====================


class PreemptionController:
    """Single-process AR+DiT EDF preemption controller (`non_preemptive`, `step_preemptive`,
    `step_preemptive_whole_turn`, `layer_chunk`) with explicit dependency injection."""

    def __init__(
        self,
        *,
        num_layers: int = 28,
        device: Any = None,
        mode: str = "layer_chunk",
        tpot_slo_ms: float = 101.4,
        guard_ms: float = 12.0,
        init_layer_ms: float = 10.5,
        init_ar_step_ms: float = 51.0,
        max_ar_tokens_per_yield: int = 1,
        max_microbatch_cap: int = 8,
        edf_kernel: EdfKernel | None = None,
        ar_step_executor: Callable[[ArDecodeTask], None] | None = None,
        pager: Any | None = None,
        pipeline: Any | None = None,
        clock: Callable[[], float] | None = None,
        cuda_event_factory: Callable[[Any], Any | None] | None = None,
        cuda_sync: Callable[[Any], None] | None = None,
    ) -> None:
        if mode not in ("non_preemptive", "step_preemptive", "step_preemptive_whole_turn", "layer_chunk"):
            raise ValueError(f"unsupported scheduler mode: {mode}")

        self._num_layers = max(1, int(num_layers))
        self.pipeline = pipeline
        self.bagel = getattr(pipeline, "bagel", None) if pipeline is not None else None
        lm_outer = getattr(self.bagel, "language_model", None) if self.bagel is not None else None
        self.lm_model = getattr(lm_outer, "model", None) if lm_outer is not None else None
        self.lm_head = getattr(lm_outer, "lm_head", None) if lm_outer is not None else None
        self.device = device if device is not None else (getattr(pipeline, "device", None) if pipeline is not None else None)

        self.mode = mode
        self.max_ar_tokens_per_yield = int(max_ar_tokens_per_yield)
        self.pager = pager
        self._step_executor = ar_step_executor
        self._clock: Callable[[], float] = clock or time.perf_counter
        self._cuda_event_factory = cuda_event_factory
        self._cuda_sync = cuda_sync

        self._active_session: PreemptionSession | None = None
        # Legacy fallback callbacks (active ONLY when no `PreemptionSession` is attached or session omits hook).
        self._legacy_external_arrival_poll: Callable[[float], list[ArDecodeTask]] | None = None
        self._legacy_on_task_complete: Callable[[ArDecodeTask], None] | None = None
        self._legacy_on_oom_reclaim: Callable[[list[ArDecodeTask]], int] | None = None
        self._legacy_on_dit_step_done: Callable[[], None] | None = None
        self._legacy_has_pending_external_ar: Callable[[], bool] | None = None
        self._legacy_has_deferred_heavy_ar: Callable[[], bool] | None = None
        self._legacy_rem_dit_slack_fn: Callable[[], float | None] | None = None
        # Phase 2A compatibility flag mirrored strictly by `_LegacyCallbackAdmitter` for untouched `bagel_adapter.py`.
        self._poll_has_live_ar: bool = False

        self._tpot_slo_ms = float(tpot_slo_ms)
        self._guard_ms = float(guard_ms)
        self._max_microbatch_cap = max(1, int(max_microbatch_cap))
        self._edf: EdfKernel = (
            edf_kernel
            if edf_kernel is not None
            else CppEdfKernel(
                self._num_layers,
                self._tpot_slo_ms,
                self._guard_ms,
                float(init_layer_ms),
                float(init_ar_step_ms),
                self._max_microbatch_cap,
            )
        )

        self.active_ar_tasks: deque[ArDecodeTask] = deque()
        self.completed_ar_tasks: list[ArDecodeTask] = []
        self._pending_arrivals: list[tuple[float, ArDecodeTask]] = []
        self._run_t0_s: float = 0.0
        self._last_sync_s: float = 0.0
        self._queued_gpu_ms: float = 0.0
        self._layers_since_sync: float = 0.0
        self._pace_pending_layers: int = 0
        self._pace_layers_accum: int = 0
        self._ar_yield_depth: int = 0
        self._last_sync_is_true_sync: bool = True
        self._pace_anchor_event: Any = None
        self._pace_pending_event: Any = None
        self._step0_h2d_streaming: bool = False
        self._layer_calibrated: bool = False
        self._active_resolution_bucket: int = 0
        self._layer_calibrated_by_bucket: dict[int, bool] = {}
        self._primary_branches: int = 1
        self._last_num_branches: int | None = None
        self._ema_layer_ms_by_branches: dict[Any, float] = {}
        self._cfg_layer_samples: int = 0
        self._nocfg_layer_samples: int = 0
        self._last_finish_admitted: int = 0
        self._ar_ev_pair: tuple[Any, Any] | None = None
        self._pace_ev_pool: list[Any] | None = None
        self._pace_ev_cursor: int = 0
        self._step_ev_pool: list[tuple[Any, Any]] | None = None
        self._step_ev_cursor: int = 0
        self._active_step_ev: tuple[int, Any, Any] | None = None
        self._pending_step_events: deque[tuple[int, int, Any, Any, float]] = deque()

        self.yield_count: int = 0
        self.ar_steps_executed: int = 0
        self.batched_ar_yields: int = 0
        self.max_microbatch_size: int = 0
        self.burst_ar_steps_executed: int = 0
        self.sublayer_yield_checks: int = 0
        self.ar_compute_total_ms: float = 0.0
        self.ar_batch_width_step_counts: dict[int, int] = {}
        self.layer_times_ms: list[float] = []
        self.step_times_ms: list[float] = []
        self.last_effective_chunk_layers: int = self.compute_adaptive_chunk_layers()

    def close(self) -> None:
        self._edf.close()

    def __del__(self) -> None:
        edf = getattr(self, "_edf", None)
        if edf is not None:
            try:
                edf.close()
            except Exception:
                pass

    # ---- Session Attachment (Replaces 7 Hot-Swapped Callback Fields) ----

    @property
    def active_session(self) -> "PreemptionSession | None":
        return self._active_session

    def attach_session(self, session: "PreemptionSession") -> None:
        self._active_session = session

    def detach_session(self, session: "PreemptionSession") -> None:
        if self._active_session is session:
            self._active_session = None

    # ---- Phase 2A Compat Properties (No 7-Callback Hot-Swap Storage) ----

    @property
    def _lib(self) -> Any:
        return getattr(self._edf, "lib", None)

    @property
    def _edf_handle(self) -> int:
        return int(getattr(self._edf, "handle", 0))

    @property
    def external_arrival_poll(self) -> Callable[[float], list[ArDecodeTask]] | None:
        sess = self._active_session
        if sess is not None:
            return sess._poll_external if (sess._has_admitter and sess._poll_enabled) else None
        return self._legacy_external_arrival_poll

    @external_arrival_poll.setter
    def external_arrival_poll(self, fn: Callable[[float], list[ArDecodeTask]] | None) -> None:
        if fn is None and self._active_session is not None:
            self._active_session.stop_polling()
            return
        self._legacy_external_arrival_poll = fn

    @property
    def on_task_complete(self) -> Callable[[ArDecodeTask], None] | None:
        sess = self._active_session
        if sess is not None:
            return sess._on_controller_task_complete if sess._has_complete_hook else None
        return self._legacy_on_task_complete

    @on_task_complete.setter
    def on_task_complete(self, fn: Callable[[ArDecodeTask], None] | None) -> None:
        self._legacy_on_task_complete = fn

    @property
    def on_oom_reclaim(self) -> Callable[[list[ArDecodeTask]], int] | None:
        sess = self._active_session
        if sess is not None and sess._has_oom_reclaim_hook:
            return sess.on_oom_reclaim
        return self._legacy_on_oom_reclaim

    @on_oom_reclaim.setter
    def on_oom_reclaim(self, fn: Callable[[list[ArDecodeTask]], int] | None) -> None:
        self._legacy_on_oom_reclaim = fn

    @property
    def on_dit_step_done(self) -> Callable[[], None] | None:
        sess = self._active_session
        if sess is not None and sess._has_dit_step_done_hook:
            return sess.on_dit_step_done
        return self._legacy_on_dit_step_done

    @on_dit_step_done.setter
    def on_dit_step_done(self, fn: Callable[[], None] | None) -> None:
        self._legacy_on_dit_step_done = fn

    @property
    def rem_dit_slack_fn(self) -> Callable[[], float | None] | None:
        sess = self._active_session
        if sess is not None and sess.has_live_dit_slack:
            return sess.live_rem_dit_slack_ms
        return self._legacy_rem_dit_slack_fn

    @rem_dit_slack_fn.setter
    def rem_dit_slack_fn(self, fn: Callable[[], float | None] | None) -> None:
        self._legacy_rem_dit_slack_fn = fn

    @property
    def has_pending_external_ar(self) -> Callable[[], bool] | None:
        sess = self._active_session
        if sess is not None and sess._has_admitter:
            return sess.has_pending_external_ar
        return self._legacy_has_pending_external_ar

    @has_pending_external_ar.setter
    def has_pending_external_ar(self, fn: Callable[[], bool] | None) -> None:
        self._legacy_has_pending_external_ar = fn

    @property
    def has_deferred_heavy_ar(self) -> Callable[[], bool] | None:
        sess = self._active_session
        if sess is not None and sess._has_admitter:
            return sess.has_deferred_heavy_ar
        return self._legacy_has_deferred_heavy_ar

    @has_deferred_heavy_ar.setter
    def has_deferred_heavy_ar(self, fn: Callable[[], bool] | None) -> None:
        self._legacy_has_deferred_heavy_ar = fn

    # ---- EDF Kernel State Accessors ----

    def _write_edf_state(self, *, ema_layer_ms: float | None = None, ema_ar_step_ms: float | None = None) -> None:
        cur_l, cur_ar = self._edf.get_emas()
        self._edf.set_state(
            tpot_slo_ms=self._tpot_slo_ms,
            guard_ms=self._guard_ms,
            ema_layer_ms=cur_l if ema_layer_ms is None else float(ema_layer_ms),
            ema_ar_step_ms=cur_ar if ema_ar_step_ms is None else float(ema_ar_step_ms),
            max_microbatch_cap=self._max_microbatch_cap,
        )

    @property
    def tpot_slo_ms(self) -> float:
        return self._tpot_slo_ms

    @tpot_slo_ms.setter
    def tpot_slo_ms(self, value: float) -> None:
        self._tpot_slo_ms = float(value)
        self._write_edf_state()

    @property
    def guard_ms(self) -> float:
        return self._guard_ms

    @guard_ms.setter
    def guard_ms(self, value: float) -> None:
        self._guard_ms = float(value)
        self._write_edf_state()

    @property
    def max_microbatch_cap(self) -> int:
        return self._max_microbatch_cap

    @max_microbatch_cap.setter
    def max_microbatch_cap(self, value: int) -> None:
        self._max_microbatch_cap = max(1, int(value))
        self._write_edf_state()

    @property
    def ema_layer_ms(self) -> float:
        return self._edf.get_emas()[0]

    @ema_layer_ms.setter
    def ema_layer_ms(self, value: float) -> None:
        self._write_edf_state(ema_layer_ms=float(value))

    @property
    def ema_ar_step_ms(self) -> float:
        return self._edf.get_emas()[1]

    @ema_ar_step_ms.setter
    def ema_ar_step_ms(self, value: float) -> None:
        self._write_edf_state(ema_ar_step_ms=float(value))

    @property
    def layer_calibrated(self) -> bool:
        return self._layer_calibrated

    @property
    def in_ar_yield(self) -> bool:
        return self._ar_yield_depth > 0

    def _bucket_ema_get(self, num_branches: int, *, res_bucket: int | None = None) -> float | None:
        rk = self._active_resolution_bucket if res_bucket is None else int(res_bucket)
        nb = max(1, int(num_branches))
        val = self._ema_layer_ms_by_branches.get((rk, nb))
        if val is not None:
            return float(val)
        if rk == 0 and nb in self._ema_layer_ms_by_branches:
            return float(self._ema_layer_ms_by_branches[nb])
        return None

    def _bucket_ema_entries(self, res_bucket: int | None = None) -> dict[int, float]:
        rk = self._active_resolution_bucket if res_bucket is None else int(res_bucket)
        out: dict[int, float] = {}
        for k, v in self._ema_layer_ms_by_branches.items():
            if isinstance(k, tuple) and len(k) == 2 and int(k[0]) == rk:
                out[int(k[1])] = float(v)
            elif rk == 0 and isinstance(k, int):
                out.setdefault(int(k), float(v))
        return out

    def _clear_bucket_emas(self, res_bucket: int | None = None, *, clear_all: bool = False) -> None:
        if clear_all:
            self._ema_layer_ms_by_branches.clear()
            self._layer_calibrated_by_bucket.clear()
            return
        rk = self._active_resolution_bucket if res_bucket is None else int(res_bucket)
        drop = [
            k
            for k in self._ema_layer_ms_by_branches
            if (isinstance(k, tuple) and len(k) == 2 and int(k[0]) == rk)
            or (rk == 0 and isinstance(k, int))
        ]
        for k in drop:
            self._ema_layer_ms_by_branches.pop(k, None)
        self._layer_calibrated_by_bucket.pop(rk, None)

    @property
    def ema_layer_ms_nocfg(self) -> float | None:
        if self._primary_branches >= 2:
            val = self._bucket_ema_get(1)
            if val is not None:
                return val
        return None

    @property
    def interceptor(self) -> BagelExecutionInterceptor:
        if self.pipeline is None:
            raise RuntimeError("PreemptionController.interceptor requires a pipeline")
        return BagelExecutionInterceptor.for_pipeline(self.pipeline)

    @contextmanager
    def ar_yield_guard(self) -> Iterator["PreemptionController"]:
        self._ar_yield_depth += 1
        try:
            yield self
        finally:
            self._ar_yield_depth = max(0, self._ar_yield_depth - 1)

    def _record_timing_event(self) -> Any | None:
        factory = self._cuda_event_factory or _record_cuda_timing_event
        return factory(self.device)

    def _get_reusable_ar_events(self) -> tuple[Any, Any] | None:
        if self._cuda_event_factory is not None:
            return None
        if self._ar_ev_pair is None:
            if not _is_cuda_timing_device(self.device):
                return None
            import torch

            self._ar_ev_pair = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
        return self._ar_ev_pair

    def _record_pacing_event(self) -> Any | None:
        if self._cuda_event_factory is not None:
            return self._cuda_event_factory(self.device)
        if self._pace_ev_pool is None:
            if not _is_cuda_timing_device(self.device):
                return None
            import torch

            self._pace_ev_pool = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        import torch

        ev = self._pace_ev_pool[self._pace_ev_cursor % len(self._pace_ev_pool)]
        self._pace_ev_cursor = (self._pace_ev_cursor + 1) % len(self._pace_ev_pool)
        ev.record(torch.cuda.current_stream(self.device))
        return ev

    def _ensure_step_ev_pool(self) -> list[tuple[Any, Any]] | None:
        if self._cuda_event_factory is not None:
            return None
        if self._step_ev_pool is None:
            if not _is_cuda_timing_device(self.device):
                return None
            import torch

            self._step_ev_pool = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in range(4)
            ]
        return self._step_ev_pool

    def resolve_pending_step_times(self, *, synchronize: bool = False) -> int:
        """Harvest completed GPU timing events into `self.step_times_ms`."""
        resolved = 0
        while self._pending_step_events:
            _slot_idx, step_idx, ev_s, ev_e, ar_delta_ms = self._pending_step_events[0]
            if not synchronize and callable(getattr(ev_e, "query", None)):
                try:
                    if not ev_e.query():
                        break
                except Exception:
                    self._pending_step_events.popleft()
                    continue
            self._pending_step_events.popleft()
            try:
                if synchronize and callable(getattr(ev_e, "synchronize", None)):
                    if not callable(getattr(ev_e, "query", None)) or not ev_e.query():
                        ev_e.synchronize()
                gpu_ms = max(0.0, float(ev_s.elapsed_time(ev_e)) - float(ar_delta_ms))
                if 0 <= step_idx < len(self.step_times_ms):
                    self.step_times_ms[step_idx] = gpu_ms
                resolved += 1
            except Exception:
                pass
        return resolved

    def on_dit_step_start(self) -> None:
        """Record a pre-allocated start timing event before a DiT denoising step begins."""
        self.resolve_pending_step_times(synchronize=False)
        pool = self._ensure_step_ev_pool()
        if pool is not None:
            import torch

            slot_idx = self._step_ev_cursor % len(pool)
            self._step_ev_cursor = (slot_idx + 1) % len(pool)
            while any(item[0] == slot_idx for item in self._pending_step_events):
                self.resolve_pending_step_times(synchronize=True)
            ev_s, ev_e = pool[slot_idx]
            ev_s.record(torch.cuda.current_stream(self.device))
            self._active_step_ev = (slot_idx, ev_s, ev_e)
            return
        if self._cuda_event_factory is not None:
            ev_s = self._cuda_event_factory(self.device)
            self._active_step_ev = (-1, ev_s, None) if ev_s is not None else None
        else:
            self._active_step_ev = None

    def _sync_device(self) -> None:
        sync_fn = self._cuda_sync or _sync_cuda_if_present
        sync_fn(self.device)

    def _reset_pacing(self, *, record_anchor: bool = False) -> None:
        self._pace_anchor_event = self._record_pacing_event() if record_anchor else None
        self._pace_pending_event = None
        self._pace_pending_layers = 0
        self._pace_layers_accum = 0

    def _mark_sync_checkpoint(self, now_s: float, *, true_sync: bool = True) -> None:
        self._last_sync_s = now_s
        self._queued_gpu_ms = 0.0
        self._layers_since_sync = 0.0
        self._last_sync_is_true_sync = true_sync

    def reset_telemetry(
        self,
        *,
        preserve_layer_calibration: bool = False,
        resolution_bucket: int | tuple[int, int] | None = None,
        init_layer_ms: float | None = None,
    ) -> None:
        self.yield_count = 0
        self.ar_steps_executed = 0
        self.batched_ar_yields = 0
        self.max_microbatch_size = 0
        self.burst_ar_steps_executed = 0
        self.sublayer_yield_checks = 0
        self.ar_compute_total_ms = 0.0
        self.ar_batch_width_step_counts = {}
        self.step_times_ms = []
        self._active_step_ev = None
        self._pending_step_events.clear()
        self._primary_branches = 1
        self._last_num_branches = None
        self._cfg_layer_samples = 0
        self._nocfg_layer_samples = 0

        if resolution_bucket is not None:
            self._active_resolution_bucket = _normalize_resolution_bucket(resolution_bucket)
        rk = self._active_resolution_bucket

        if not preserve_layer_calibration:
            self.layer_times_ms = []
            self._layer_calibrated = False
            if resolution_bucket is None:
                self._clear_bucket_emas(clear_all=True)
            else:
                self._clear_bucket_emas(res_bucket=rk, clear_all=False)
            if init_layer_ms is not None:
                self.ema_layer_ms = float(init_layer_ms)
        else:
            entries = self._bucket_ema_entries(rk)
            cached_primary = entries[max(entries)] if entries else None
            if init_layer_ms is not None:
                init_val = float(init_layer_ms)
                if cached_primary is not None and abs(init_val - cached_primary) > 0.15 * max(1.0, cached_primary):
                    self._clear_bucket_emas(res_bucket=rk, clear_all=False)
                    self.layer_times_ms = []
                    self._layer_calibrated = False
                    self.ema_layer_ms = init_val
                else:
                    self.ema_layer_ms = init_val
                    if resolution_bucket is not None:
                        self._layer_calibrated = bool(self._layer_calibrated_by_bucket.get(rk, bool(entries)))
            elif resolution_bucket is not None:
                if cached_primary is not None:
                    self.ema_layer_ms = cached_primary
                    self._layer_calibrated = bool(self._layer_calibrated_by_bucket.get(rk, True))
                else:
                    self.layer_times_ms = []
                    self._layer_calibrated = False

        self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        self.active_ar_tasks.clear()
        self.completed_ar_tasks.clear()
        self._pending_arrivals.clear()
        self._layers_since_sync = 0.0
        self._last_sync_is_true_sync = True
        self._reset_pacing(record_anchor=False)

    def _active_layer_ema_ms(self, num_branches: int) -> float:
        nb = max(1, int(num_branches))
        if nb >= self._primary_branches:
            return float(self.ema_layer_ms)
        val = self._bucket_ema_get(nb)
        if val is not None:
            return val
        return max(1.0, float(self.ema_layer_ms) * float(nb) / float(max(1, self._primary_branches)))

    def current_unit_ema_ms(self) -> float:
        if self._last_num_branches is not None:
            return self._active_layer_ema_ms(self._last_num_branches)
        return float(self.ema_layer_ms)

    def _record_layer_obs(self, obs_ms: float, num_branches: int) -> None:
        if not (1.0 <= obs_ms <= 250.0):
            return
        nb = max(1, int(num_branches))
        rk = self._active_resolution_bucket
        if nb >= self._primary_branches:
            self._primary_branches = nb
            ema_now = self._edf.record_layer(obs_ms)
            self._ema_layer_ms_by_branches[(rk, nb)] = float(ema_now)
            self._cfg_layer_samples += 1
            self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        else:
            prev = self._bucket_ema_get(nb, res_bucket=rk)
            self._ema_layer_ms_by_branches[(rk, nb)] = obs_ms if prev is None else (0.7 * prev + 0.3 * obs_ms)
            self._nocfg_layer_samples += 1

    def begin_session_clock(self, *, resolution_bucket: int | tuple[int, int] | None = None) -> float:
        if resolution_bucket is not None:
            self._active_resolution_bucket = _normalize_resolution_bucket(resolution_bucket)
            entries = self._bucket_ema_entries(self._active_resolution_bucket)
            if entries:
                self.ema_layer_ms = entries[max(entries)]
                self._layer_calibrated = bool(
                    self._layer_calibrated_by_bucket.get(self._active_resolution_bucket, True)
                )
            else:
                self._layer_calibrated = False
                self.layer_times_ms = []
        now = self._clock()
        self._run_t0_s = now
        self._mark_sync_checkpoint(now, true_sync=True)
        self._primary_branches = 1
        self._last_num_branches = None
        self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
        streaming = False
        if self.pager is not None and getattr(self.pager, "vmm", None) is not None:
            res_alpha = getattr(self.pager, "resident_alpha", None)
            if callable(res_alpha):
                streaming = float(res_alpha()) < 0.70
            elif callable(getattr(self.pager.vmm, "expert_resident_count", None)):
                streaming = (
                    int(self.pager.vmm.expert_resident_count(self.pager.expert_id))
                    / float(max(1, int(self.pager.num_layers)))
                ) < 0.70
        self._step0_h2d_streaming = streaming
        self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        return now

    def schedule_ar_arrival(self, offset_ms: float, task: ArDecodeTask) -> None:
        self._pending_arrivals.append((float(offset_ms) / 1000.0, task))
        self._pending_arrivals.sort(key=lambda pair: pair[0])

    def admit_due_arrivals(
        self,
        now_s: float,
        *,
        admit_next_unit_ms: float | None = None,
        draining: bool = False,
    ) -> int:
        admitted = 0
        while self._pending_arrivals and (self._run_t0_s + self._pending_arrivals[0][0]) <= now_s:
            rel_s, task = self._pending_arrivals.pop(0)
            task.arrival_time_s = task.last_step_time_s = self._run_t0_s + rel_s
            self.active_ar_tasks.append(task)
            admitted += 1
        if not self.in_ar_yield:
            sess = self._active_session
            polled: list[ArDecodeTask] | None = None
            if sess is not None:
                if sess._has_admitter and (sess._poll_enabled or bool(sess._deferred) or draining):
                    polled = sess.poll_arrivals(now_s, next_unit_ms=admit_next_unit_ms)
            elif self._legacy_external_arrival_poll is not None:
                polled = self._legacy_external_arrival_poll(now_s)
            if polled:
                for task in polled:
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
        return self._edf.adaptive_chunk_layers(ovr, width)

    def _should_yield_now(
        self,
        now_s: float,
        next_unit_ms: float,
        *,
        admit_next_unit_ms: float | None = None,
    ) -> bool:
        self.admit_due_arrivals(now_s, admit_next_unit_ms=admit_next_unit_ms)
        if not self.active_ar_tasks:
            return False
        earliest = min(t.next_deadline_s() for t in self.active_ar_tasks)
        active_w = max(1, min(self._max_microbatch_cap, len(self.active_ar_tasks)))
        return self._edf.should_yield(now_s, earliest, next_unit_ms, active_w)

    def _finalize_task_if_done(self, task: ArDecodeTask) -> None:
        if task.finished:
            if callable(getattr(task.kv_cache, "set_fast_ar_mode", None)):
                task.kv_cache.set_fast_ar_mode(False)
            elif callable(getattr(task.kv_cache, "invalidate_fast_ar", None)):
                task.kv_cache.invalidate_fast_ar()
            self.completed_ar_tasks.append(task)
            sess = self._active_session
            if sess is not None:
                if sess._has_complete_hook:
                    sess.on_task_completed(task)
            elif self._legacy_on_task_complete is not None:
                self._legacy_on_task_complete(task)
        else:
            self.active_ar_tasks.append(task)

    def _reclaim_on_oom(self, live_tasks: list[ArDecodeTask]) -> int:
        sess = self._active_session
        if sess is not None and sess._has_oom_reclaim_hook:
            return int(sess.on_oom_reclaim(live_tasks))
        if self._legacy_on_oom_reclaim is not None:
            return int(self._legacy_on_oom_reclaim(live_tasks))
        return 0

    def _fire_dit_step_done(self) -> bool:
        sess = self._active_session
        if sess is not None and sess._has_dit_step_done_hook:
            sess.on_dit_step_done()
            return True
        if self._legacy_on_dit_step_done is not None:
            self._legacy_on_dit_step_done()
            return True
        return False

    def _has_deferred_heavy_ar(self) -> bool:
        sess = self._active_session
        if sess is not None and sess._has_admitter:
            return sess.has_deferred_heavy_ar()
        if self._legacy_has_deferred_heavy_ar is not None:
            return bool(self._legacy_has_deferred_heavy_ar())
        return False

    def _live_rem_dit_slack_ms(self) -> float | None:
        sess = self._active_session
        if sess is not None and sess.has_live_dit_slack:
            return sess.live_rem_dit_slack_ms()
        if self._legacy_rem_dit_slack_fn is not None:
            try:
                return self._legacy_rem_dit_slack_fn()
            except Exception:
                return None
        return None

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
                self._edf.record_ar_batch(edf_ms, n_served)
                self.last_effective_chunk_layers = self.compute_adaptive_chunk_layers()
        return n_served

    def _execute_packed_ar_tasks(self, live_tasks: list[ArDecodeTask], sync_gpu: bool = True) -> int:
        if not live_tasks:
            return 0
        if self.pipeline is None:
            raise RuntimeError("PreemptionController requires `ar_step_executor` or `pipeline` to execute AR tasks")
        ic = BagelExecutionInterceptor.for_pipeline(self.pipeline)
        if self.pager is not None:
            ic.bind_pager(self.pager)
        has_first_or_prefill = any(
            (len(t.generated_token_ids) == 0) or (t._prefill_cuda_events is not None) for t in live_tasks
        )
        cur_tok_vals = [
            t._curr_tok_int
            if t._curr_tok_int is not None
            else (int(t.curr_tokens.reshape(-1)[0].item()) if hasattr(t.curr_tokens, "reshape") else int(t.curr_tokens))
            for t in live_tasks
        ]
        prev_lens = [_peek_cache_seq_len(t.kv_cache) for t in live_tasks]
        t0 = self._clock()
        with self.ar_yield_guard():

            def _call_batch():
                return ic.forward_ar_step_batch(
                    [t.curr_tokens for t in live_tasks],
                    [t.pos_ids for t in live_tasks],
                    [t.kv_cache for t in live_tasks],
                )

            reusable_pair = self._get_reusable_ar_events()
            stream = None
            if reusable_pair is not None:
                import torch

                stream = torch.cuda.current_stream(self.device)
                ev_s0, ev_s1 = reusable_pair
                ev_s0.record(stream)
            else:
                ev_s0 = self._record_timing_event()
                ev_s1 = None
            try:
                next_tokens, updated_caches = _call_batch()
            except BaseException as exc:
                for t, plen in zip(live_tasks, prev_lens):
                    _rollback_cache_seq_len(t.kv_cache, plen)
                if _is_oom_err(exc) and self._reclaim_on_oom(live_tasks) > 0:
                    for t in live_tasks:
                        if callable(getattr(t.kv_cache, "set_fast_ar_mode", None)):
                            try:
                                t.kv_cache.set_fast_ar_mode(True, reserve_tokens=max(16, t.max_tokens + 4))
                            except Exception as fast_exc:
                                if not _is_oom_err(fast_exc):
                                    raise
                                if callable(getattr(t.kv_cache, "invalidate_fast_ar", None)):
                                    t.kv_cache.invalidate_fast_ar()
                    t0 = self._clock()
                    if reusable_pair is not None:
                        ev_s0.record(stream)
                    else:
                        ev_s0 = self._record_timing_event()
                    try:
                        next_tokens, updated_caches = _call_batch()
                    except BaseException:
                        for t, plen in zip(live_tasks, prev_lens):
                            _rollback_cache_seq_len(t.kv_cache, plen)
                        raise
                else:
                    raise
            if reusable_pair is not None:
                ev_s1.record(stream)
            else:
                ev_s1 = self._record_timing_event() if ev_s0 is not None else None

            raw_iter = next_tokens.detach().cpu().tolist() if hasattr(next_tokens, "detach") else list(next_tokens)
            next_ids = [int(x) for x in raw_iter]
            if sync_gpu and not bool(getattr(next_tokens, "is_cuda", False)):
                self._sync_device()
            now_s = self._clock()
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
                if len(task.generated_token_ids) >= task.max_tokens or (
                    task.end_token_id is not None and nxt_id == int(task.end_token_id)
                ):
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

    def _finish_batch(
        self,
        batch: list[ArDecodeTask],
        *,
        count_yield: bool,
        admit_next_unit_ms: float | None = None,
    ) -> int:
        served = self._run_ar_microbatch(batch)
        for task in batch:
            self._finalize_task_if_done(task)
        self._last_finish_admitted = self.admit_due_arrivals(self._clock(), admit_next_unit_ms=admit_next_unit_ms)
        if count_yield and served > 0:
            self.yield_count += 1
        return served

    def service_one_step_round(self) -> int:
        self.admit_due_arrivals(self._clock())
        if not self.active_ar_tasks:
            return 0
        batch = [self.active_ar_tasks.popleft() for _ in range(len(self.active_ar_tasks))]
        return self._finish_batch(batch, count_yield=True)

    def service_whole_turn_round(self) -> int:
        """Drain all waiting/active AR decode turn(s) to completion at a DiT step boundary."""
        self.admit_due_arrivals(self._clock())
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

    def service_due_ar_tasks(
        self,
        force_all_urgent: bool = False,
        *,
        count_yield: bool = True,
        admit_next_unit_ms: float | None = None,
    ) -> int:
        now_s = self._clock()
        self.admit_due_arrivals(now_s, admit_next_unit_ms=admit_next_unit_ms)
        if not self.active_ar_tasks:
            return 0
        snap = list(self.active_ar_tasks)
        self.active_ar_tasks.clear()
        due_idx, def_idx = self._edf.select_microbatch(
            now_s,
            [t.next_deadline_s() for t in snap],
            force_all_urgent=force_all_urgent,
        )
        for idx in def_idx:
            self.active_ar_tasks.append(snap[idx])
        return self._finish_batch(
            [snap[idx] for idx in due_idx],
            count_yield=count_yield,
            admit_next_unit_ms=admit_next_unit_ms,
        )

    def _compute_burst_step_budget(self) -> int:
        """Compute extra back-to-back AR decode steps when DiT slack or heavy-prefill drain permits."""
        if not self.active_ar_tasks:
            return 0
        max_rem_toks = max(
            (max(0, int(t.max_tokens) - len(t.generated_token_ids)) for t in self.active_ar_tasks),
            default=0,
        )
        if max_rem_toks <= 0:
            return 0
        rem_dit_slack = self._live_rem_dit_slack_ms()
        heavy_waiting = self._has_deferred_heavy_ar()

        # Zone 1: Sufficient DiT SLO cushion (>= 1.2 s) -> burst-drain active AR (cap 24) to eliminate sync ping-pongs.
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

    def _service_due_with_recheck(
        self,
        next_unit_ms: float,
        *,
        admit_next_unit_ms: float | None = None,
    ) -> None:
        self._last_finish_admitted = 0
        self.service_due_ar_tasks(force_all_urgent=False, admit_next_unit_ms=admit_next_unit_ms)
        if self.active_ar_tasks:
            recheck_now = self._clock()
            min_slack_ms = min((t.next_deadline_s() - recheck_now) * 1000.0 for t in self.active_ar_tasks)
            if (self._last_finish_admitted > 0 or min_slack_ms < 0.85 * self._tpot_slo_ms) and self._should_yield_now(
                recheck_now, next_unit_ms=next_unit_ms, admit_next_unit_ms=admit_next_unit_ms
            ):
                self.service_due_ar_tasks(force_all_urgent=False, admit_next_unit_ms=admit_next_unit_ms)
        had_heavy_waiting = self._has_deferred_heavy_ar()
        extra_budget = self._compute_burst_step_budget()
        if extra_budget > 0:
            for step_i in range(extra_budget):
                if not self.active_ar_tasks:
                    break
                cur_budget = self._compute_burst_step_budget()
                if cur_budget <= 0:
                    break
                # While at least one more AR burst step follows immediately, no DiT unit executes between
                # these two AR tokens, so arriving light ARs can safely join `[B, D]` without `next_unit_ms` stall.
                step_admit_ms = 0.0 if (cur_budget >= 2 and (step_i + 1) < extra_budget) else admit_next_unit_ms
                served = self.service_due_ar_tasks(
                    force_all_urgent=True,
                    count_yield=False,
                    admit_next_unit_ms=step_admit_ms,
                )
                if served <= 0:
                    break
                self.burst_ar_steps_executed += 1
            now_heavy_waiting = had_heavy_waiting or self._has_deferred_heavy_ar()
            if not self.active_ar_tasks and self._has_deferred_heavy_ar():
                # Active AR just drained to EOS: immediately admit the waiting heavy ViT prefill cleanly.
                self.admit_due_arrivals(self._clock(), admit_next_unit_ms=admit_next_unit_ms)
            if now_heavy_waiting and self.active_ar_tasks and any(
                len(t.generated_token_ids) == 0 for t in self.active_ar_tasks
            ):
                # Give newly admitted post-drain heavy AR its first token & fresh TPOT window before resuming DiT.
                self.service_due_ar_tasks(
                    force_all_urgent=False,
                    count_yield=False,
                    admit_next_unit_ms=admit_next_unit_ms,
                )
        self._mark_sync_checkpoint(self._clock(), true_sync=True)

    def should_split_sublayer(self, *, num_branches: int | None = None) -> bool:
        """Return True when heavy multi-branch layers (e.g. ~40 ms 1024^2 CFG) should expose Attn/MLP residual yields."""
        if self.mode != "layer_chunk":
            return False
        eff_b = max(1, int(num_branches)) if num_branches is not None else self._primary_branches
        cur_ema = self._active_layer_ema_ms(eff_b)
        if cur_ema < 22.0 and not self._step0_h2d_streaming:
            return False
        if self.active_ar_tasks or self._pending_arrivals:
            return True
        sess = self._active_session
        if sess is not None and sess._has_admitter:
            return sess.has_pending_external_ar()
        if self._legacy_has_pending_external_ar is not None:
            try:
                return bool(self._legacy_has_pending_external_ar())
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
        eff_b = max(1, int(num_branches)) if num_branches is not None else self._primary_branches
        self._primary_branches = max(self._primary_branches, eff_b)
        if self._last_num_branches is not None and eff_b != self._last_num_branches:
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
            self._layers_since_sync = 0.0
            self._last_sync_is_true_sync = False
        self._last_num_branches = eff_b

        cur_ema = self._active_layer_ema_ms(eff_b)
        base_ms = max(cur_ema, 24.0) if self._step0_h2d_streaming else cur_ema
        done_ms = max(1.0, float(sub_fraction) * base_ms)
        next_ms = max(1.0, float(next_fraction) * base_ms)
        self._queued_gpu_ms += done_ms
        self._layers_since_sync += float(sub_fraction)
        self.sublayer_yield_checks += 1

        proj_now = max(self._clock(), self._last_sync_s + self._queued_gpu_ms / 1000.0)
        should_yield = self._should_yield_now(proj_now, next_unit_ms=next_ms, admit_next_unit_ms=next_ms)
        if should_yield:
            self._sync_device()
            real_now = self._clock()
            self._record_elapsed_layers_if_true_sync(real_now, eff_b)
            self._mark_sync_checkpoint(real_now, true_sync=True)
            self._reset_pacing(record_anchor=False)
            self.admit_due_arrivals(real_now, admit_next_unit_ms=next_ms)
            if self.active_ar_tasks:
                self._service_due_with_recheck(next_ms, admit_next_unit_ms=next_ms)
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))

    def drain_remaining_ar_tasks(self) -> None:
        while self._pending_arrivals or self.active_ar_tasks:
            now_s = self._clock()
            self.admit_due_arrivals(now_s, draining=True)
            if not self.active_ar_tasks and self._pending_arrivals:
                rel_s, task = self._pending_arrivals.pop(0)
                task.arrival_time_s = task.last_step_time_s = max(now_s, self._run_t0_s + rel_s)
                self.active_ar_tasks.append(task)
            if self.active_ar_tasks:
                batch = list(self.active_ar_tasks)
                self.active_ar_tasks.clear()
                self._finish_batch(batch, count_yield=False)

    def _record_elapsed_layers_if_true_sync(self, now_s: float, branches: int) -> None:
        if (
            self._last_sync_is_true_sync
            and self._layers_since_sync >= 0.95
            and not self._step0_h2d_streaming
            and self._last_sync_s > 0.0
        ):
            self._record_layer_obs((now_s - self._last_sync_s) * 1000.0 / float(self._layers_since_sync), branches)

    def on_gen_layer_complete(
        self,
        layer_idx: int,
        num_layers: int,
        t_layer_start_s: float,
        *,
        num_branches: int | None = None,
    ) -> None:
        del layer_idx
        eff_b = max(1, int(num_branches)) if num_branches is not None else self._primary_branches
        self._primary_branches = max(self._primary_branches, eff_b)
        if self._last_num_branches is not None and eff_b != self._last_num_branches:
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
            self._layers_since_sync = 0.0
            self._last_sync_is_true_sync = False
        self._last_num_branches = eff_b

        if (
            not self._layer_calibrated
            and not self._step0_h2d_streaming
            and eff_b >= self._primary_branches
            and len(self.layer_times_ms) < num_layers
            and not self.active_ar_tasks
            and not self._pending_arrivals
        ):
            self._sync_device()
            now_s = self._clock()
            dt_l = max(0.0, (now_s - t_layer_start_s) * 1000.0)
            self.layer_times_ms.append(dt_l)
            self._record_layer_obs(dt_l, eff_b)
            if len(self.layer_times_ms) >= num_layers:
                self._layer_calibrated = True
                self._layer_calibrated_by_bucket[self._active_resolution_bucket] = True
            self._mark_sync_checkpoint(now_s, true_sync=True)
            # Never blind Step-0 calibration to incoming external AR arrivals: admit after clean timing capture.
            self.admit_due_arrivals(now_s)
            if self.active_ar_tasks:
                cur_ema = self._active_layer_ema_ms(eff_b)
                eff_ms = max(cur_ema, 24.0) if self._step0_h2d_streaming else cur_ema
                post_admit_now = self._clock()
                earliest = min(t.next_deadline_s() for t in self.active_ar_tasks)
                active_w = max(1, min(self._max_microbatch_cap, len(self.active_ar_tasks)))
                if self._edf.should_yield(post_admit_now, earliest, eff_ms, active_w):
                    self._reset_pacing(record_anchor=False)
                    self._service_due_with_recheck(eff_ms)
                else:
                    self._mark_sync_checkpoint(post_admit_now, true_sync=True)
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))
            return

        cur_ema = self._active_layer_ema_ms(eff_b)
        eff_ms = max(cur_ema, 24.0) if self._step0_h2d_streaming else cur_ema
        self._queued_gpu_ms += eff_ms
        self._layers_since_sync += 1.0
        self._pace_layers_accum += 1
        should_yield = self._should_yield_now(
            max(self._clock(), self._last_sync_s + self._queued_gpu_ms / 1000.0),
            next_unit_ms=eff_ms,
        )

        if not should_yield and self.mode == "layer_chunk" and not self.active_ar_tasks:
            pace_chunk = max(1, min(4, int(round(38.0 / max(1.0, cur_ema)))))
            if self._pace_layers_accum >= pace_chunk:
                ev_cur = self._record_pacing_event()
                if ev_cur is not None:
                    if self._pace_pending_event is not None:
                        self._pace_pending_event.synchronize()
                        if (
                            not self._step0_h2d_streaming
                            and self._pace_anchor_event is not None
                            and self._pace_pending_layers > 0
                        ):
                            try:
                                obs_l = float(self._pace_anchor_event.elapsed_time(self._pace_pending_event)) / float(
                                    self._pace_pending_layers
                                )
                            except Exception:
                                obs_l = 0.0
                            self._record_layer_obs(obs_l, eff_b)
                        self._pace_anchor_event = self._pace_pending_event
                        self._pace_pending_event = ev_cur
                        self._pace_pending_layers = self._pace_layers_accum
                        self._pace_layers_accum = 0
                        now_p = self._clock()
                        self._last_sync_s = now_p
                        self._queued_gpu_ms = float(self._pace_pending_layers) * eff_ms
                        self._layers_since_sync = float(self._pace_pending_layers)
                        self._last_sync_is_true_sync = False
                        should_yield = self._should_yield_now(
                            now_p + self._queued_gpu_ms / 1000.0,
                            next_unit_ms=eff_ms,
                        )
                    else:
                        if self._pace_anchor_event is None:
                            self._pace_anchor_event = ev_cur
                        self._pace_pending_event = ev_cur
                        self._pace_pending_layers = self._pace_layers_accum
                        self._pace_layers_accum = 0

        if should_yield:
            self._sync_device()
            real_now = self._clock()
            self._record_elapsed_layers_if_true_sync(real_now, eff_b)
            self._mark_sync_checkpoint(real_now, true_sync=True)
            self._reset_pacing(record_anchor=False)
            self.admit_due_arrivals(real_now)
            if self.active_ar_tasks:
                self._service_due_with_recheck(eff_ms)
            self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))

    def on_dit_step_complete(self, step_start_s: float, ar_compute_before_ms: float) -> None:
        step_b = self._last_num_branches if self._last_num_branches is not None else self._primary_branches
        active_ev = self._active_step_ev
        self._active_step_ev = None
        ar_delta_ms = float(self.ar_compute_total_ms - ar_compute_before_ms)

        if self.mode in ("step_preemptive", "step_preemptive_whole_turn", "layer_chunk"):
            self.admit_due_arrivals(self._clock())
            if not (
                self.active_ar_tasks
                or self._pending_arrivals
                or self._step0_h2d_streaming
                or len(self.step_times_ms) < 2
            ):
                now_s = self._clock()
                self._step0_h2d_streaming = False
                if self.mode != "layer_chunk":
                    self._mark_sync_checkpoint(now_s, true_sync=False)
                self.resolve_pending_step_times(synchronize=False)
                wall_step_ms = max(0.0, (now_s - step_start_s) * 1000.0 - ar_delta_ms)
                recorded_async = False
                if active_ev is not None:
                    slot_idx, ev_s, ev_e = active_ev
                    if ev_e is not None:
                        try:
                            import torch

                            ev_e.record(torch.cuda.current_stream(self.device))
                        except Exception:
                            ev_e = None
                    elif self._cuda_event_factory is not None:
                        ev_e = self._cuda_event_factory(self.device)
                    if ev_e is not None:
                        step_idx = len(self.step_times_ms)
                        ready = False
                        if callable(getattr(ev_e, "query", None)):
                            try:
                                ready = bool(ev_e.query())
                            except Exception:
                                ready = False
                        if ready:
                            try:
                                gpu_ms = max(0.0, float(ev_s.elapsed_time(ev_e)) - ar_delta_ms)
                                self.step_times_ms.append(gpu_ms)
                                recorded_async = True
                            except Exception:
                                recorded_async = False
                        else:
                            # Step still executing on GPU: hold previous real GPU duration provisionally
                            # (never ~1 ms CPU kernel-enqueue time) and replace once `ev_e` completes.
                            est_ms = self.step_times_ms[-1] if self.step_times_ms else wall_step_ms
                            self.step_times_ms.append(est_ms)
                            self._pending_step_events.append((slot_idx, step_idx, ev_s, ev_e, ar_delta_ms))
                            recorded_async = True
                if not recorded_async:
                    self.step_times_ms.append(wall_step_ms)
                self._fire_dit_step_done()
                return

        ev_s = ev_e = None
        if active_ev is not None:
            _slot_idx, ev_s, ev_e = active_ev
            if ev_e is not None:
                try:
                    import torch

                    ev_e.record(torch.cuda.current_stream(self.device))
                except Exception:
                    ev_e = None
            elif self._cuda_event_factory is not None:
                ev_e = self._cuda_event_factory(self.device)
        self._sync_device()
        now_s = self._clock()
        self._record_elapsed_layers_if_true_sync(now_s, step_b)
        self._mark_sync_checkpoint(now_s, true_sync=True)
        self._reset_pacing(record_anchor=False)
        self._step0_h2d_streaming = False
        self.resolve_pending_step_times(synchronize=True)
        step_ms = (now_s - step_start_s) * 1000.0 - ar_delta_ms
        if ev_s is not None and ev_e is not None:
            try:
                step_ms = max(0.0, float(ev_s.elapsed_time(ev_e)) - ar_delta_ms)
            except Exception:
                pass
        self.step_times_ms.append(step_ms)

        if self.mode in ("step_preemptive", "step_preemptive_whole_turn", "layer_chunk"):
            self.admit_due_arrivals(now_s)
            if self.active_ar_tasks:
                if self.mode == "step_preemptive":
                    self.service_one_step_round()
                    self._mark_sync_checkpoint(self._clock(), true_sync=True)
                elif self.mode == "step_preemptive_whole_turn":
                    self.service_whole_turn_round()
                    self._mark_sync_checkpoint(self._clock(), true_sync=True)
                elif self._should_yield_now(now_s, next_unit_ms=1.6 * self._active_layer_ema_ms(step_b)):
                    self._service_due_with_recheck(1.6 * self._active_layer_ema_ms(step_b))
        if self._fire_dit_step_done() and self._last_sync_is_true_sync:
            self._last_sync_s = self._clock()
        self._reset_pacing(record_anchor=(self.mode == "layer_chunk"))

    @contextmanager
    def run_session(self) -> Iterator["PreemptionController"]:
        ic = self.interceptor
        if self.pager is not None:
            ic.bind_pager(self.pager)
        with ic.generation_session(scheduler=self):
            yield self


class UnifiedPreemptiveScheduler(PreemptionController):
    """Backward-compatible positional-`pipeline` subclass of `PreemptionController`."""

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
        *,
        edf_kernel: EdfKernel | None = None,
        clock: Callable[[], float] | None = None,
        cuda_event_factory: Callable[[Any], Any | None] | None = None,
        cuda_sync: Callable[[Any], None] | None = None,
    ) -> None:
        lm_model = pipeline.bagel.language_model.model
        super().__init__(
            num_layers=max(1, len(lm_model.layers)),
            device=getattr(pipeline, "device", None),
            mode=mode,
            tpot_slo_ms=tpot_slo_ms,
            guard_ms=guard_ms,
            init_layer_ms=init_layer_ms,
            init_ar_step_ms=init_ar_step_ms,
            max_ar_tokens_per_yield=max_ar_tokens_per_yield,
            max_microbatch_cap=max_microbatch_cap,
            edf_kernel=edf_kernel,
            ar_step_executor=step_executor,
            pager=pager,
            pipeline=pipeline,
            clock=clock,
            cuda_event_factory=cuda_event_factory,
            cuda_sync=cuda_sync,
        )
        self._legacy_external_arrival_poll = external_arrival_poll
        self._legacy_on_task_complete = on_task_complete
        self._legacy_on_oom_reclaim = on_oom_reclaim
        self._legacy_on_dit_step_done = on_dit_step_done


# ==================== 5. PreemptionSession (Zero Dict Mutation + Single Attachment Seam) ====================


class _DeferredCmdListView:
    """Phase 2A compatibility view over `PreemptionSession._deferred` for untouched legacy tests."""

    __slots__ = ("_session",)

    def __init__(self, session: "PreemptionSession") -> None:
        self._session = session

    def __len__(self) -> int:
        return len(self._session._deferred)

    def __bool__(self) -> bool:
        return bool(self._session._deferred)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for entry in self._session._deferred:
            yield entry.cmd

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            return [e.cmd for e in self._session._deferred[index]]
        return self._session._deferred[index].cmd

    def append(self, cmd: dict[str, Any]) -> None:
        now_s = self._session._clock()
        self._session._deferred.append(_DeferredCmdEntry(cmd=cmd, first_seen_s=now_s, is_heavy_initial=False))

    def clear(self) -> None:
        self._session._deferred.clear()

    def __eq__(self, other: object) -> bool:
        if isinstance(other, list):
            return [e.cmd for e in self._session._deferred] == other
        return NotImplemented


class PreemptionSession:
    """Context manager owning mid-DiT AR polling, deferral policy, completion ACKs, and drain/abort choreography."""

    def __init__(
        self,
        controller: PreemptionController | None,
        *,
        admitter: ArTurnAdmitter | None = None,
        policy: SessionPolicy | None = None,
        # Legacy Phase 2A kwargs bridged via `_LegacyCallbackAdmitter` (zero caller breakage during 2A):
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
        resolution_bucket: int | tuple[int, int] | None = None,
        init_ar_step_ms: float | None = None,
        rem_dit_slack_fn: Callable[[], float | None] | None = None,
        has_pending_cmds: Callable[[], bool] | None = None,
        release_cache_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.controller = controller
        self.scheduler = controller  # backward-compat alias
        self._clock: Callable[[], float] = (
            controller._clock if isinstance(controller, PreemptionController) else time.perf_counter
        )
        self._policy = (
            policy
            if policy is not None
            else SessionPolicy(
                enforce_admit_gate_on_drain=bool(enforce_admit_gate_on_drain),
                drain_context_factory=drain_context_factory,
                init_layer_ms=init_layer_ms,
                preserve_layer_calibration=bool(preserve_layer_calibration),
                resolution_bucket=resolution_bucket,
                init_ar_step_ms=init_ar_step_ms,
                release_cache_fn=release_cache_fn,
            )
        )
        self._release_cache_fn: Callable[[], Any] | None = (
            release_cache_fn if release_cache_fn is not None else self._policy.release_cache_fn
        )
        self._legacy_rem_dit_slack_fn = rem_dit_slack_fn

        if admitter is not None:
            self._admitter: ArTurnAdmitter = admitter
            self._has_admitter = True
            self._has_poll_source = True
            self._has_complete_hook = True
            self._has_oom_reclaim_hook = True
            self._has_dit_step_done_hook = True
            self._is_legacy_admitter = False
            self._is_heavy_cmd: Any = lambda cmd: self._admitter.is_heavy(
                cmd, has_live_ar=bool(self.controller is not None and self.controller.active_ar_tasks)
            )
            self._can_poll_cmds: Any = self.can_poll
            self._can_admit_cmd: Any = self.can_admit
            self._on_complete: Any = self._admitter.on_complete
            default_poll_on_drain = not (
                self._policy.enforce_admit_gate_on_drain
                or (self._policy.dit_budget is not None and self._policy.dit_budget.dit_slo_intact)
            )
        else:
            legacy = _LegacyCallbackAdmitter(
                controller=controller,
                poll_cmds=poll_cmds,
                admit_cmd=admit_cmd,
                on_complete=on_complete,
                on_abort=on_abort,
                on_abort_deferred=on_abort_deferred,
                on_abort_cmd=on_abort_cmd,
                on_oom_reclaim=on_oom_reclaim,
                on_dit_step_done=on_dit_step_done,
                is_heavy_cmd=is_heavy_cmd,
                can_poll_cmds=can_poll_cmds,
                can_admit_cmd=can_admit_cmd,
                should_defer_admit_oom=should_defer_admit_oom,
                has_pending_cmds=has_pending_cmds,
            )
            self._admitter = legacy
            self._has_admitter = admit_cmd is not None
            self._has_poll_source = poll_cmds is not None
            self._has_complete_hook = on_complete is not None
            self._has_oom_reclaim_hook = on_oom_reclaim is not None
            self._has_dit_step_done_hook = on_dit_step_done is not None
            self._is_legacy_admitter = True
            # Phase 2A compat attributes inspected by untouched `test_models_adapters.py`:
            self._is_heavy_cmd = legacy._is_heavy_cmd
            self._can_poll_cmds = can_poll_cmds
            self._can_admit_cmd = can_admit_cmd
            self._on_complete = on_complete
            default_poll_on_drain = (can_poll_cmds is None) and not (
                self._policy.enforce_admit_gate_on_drain
                or (self._policy.dit_budget is not None and self._policy.dit_budget.dit_slo_intact)
            )

        self._allow_poll_on_drain = (
            bool(self._policy.allow_poll_on_drain)
            if self._policy.allow_poll_on_drain is not None
            else default_poll_on_drain
        )

        self._inflight: dict[int, Any] = {}
        self._deferred: list[_DeferredCmdEntry] = []
        self.rejected_cmds: list[dict[str, Any]] = []
        self._draining: bool = False
        self._poll_enabled: bool = True
        self._legacy_stub_saved: dict[str, Any] | None = None

    @property
    def policy(self) -> SessionPolicy:
        return self._policy

    @property
    def admitter(self) -> ArTurnAdmitter:
        return self._admitter

    @property
    def _deferred_cmds(self) -> _DeferredCmdListView:
        return _DeferredCmdListView(self)

    @property
    def deferred_cmd_ids(self) -> list[str]:
        return [str(e.cmd.get("cmd_id", "")) for e in self._deferred]

    def deferred_since_s(self, cmd_id: str) -> float | None:
        target = str(cmd_id)
        for entry in self._deferred:
            if str(entry.cmd.get("cmd_id", "")) == target:
                return entry.first_seen_s
        return None

    @property
    def calibrated_layer_ms(self) -> float | None:
        if self.controller is not None and (self.controller.layer_calibrated or self.controller._cfg_layer_samples >= 4):
            return float(self.controller.ema_layer_ms)
        return None

    @property
    def yield_count(self) -> int:
        return int(self.controller.yield_count) if self.controller is not None else 0

    @property
    def has_live_dit_slack(self) -> bool:
        if self._policy.dit_budget is not None and self._policy.dit_budget.live_dit_slack_init_ms is not None:
            return True
        return self._legacy_rem_dit_slack_fn is not None

    def stop_polling(self) -> None:
        self._poll_enabled = False

    def live_rem_dit_slack_ms(self) -> float | None:
        budget = self._policy.dit_budget
        if budget is not None and budget.live_dit_slack_init_ms is not None:
            if self.controller is None:
                return budget.live_dit_slack_init_ms
            return budget.live_remaining_slack_ms(
                ar_compute_total_ms=float(getattr(self.controller, "ar_compute_total_ms", 0.0)),
                active_tasks=self.controller.active_ar_tasks,
                ema_ar_step_ms=float(self.controller.ema_ar_step_ms),
            )
        if self._legacy_rem_dit_slack_fn is not None:
            try:
                return self._legacy_rem_dit_slack_fn()
            except Exception:
                return None
        return None

    def can_poll(self) -> bool:
        if not self._admitter.can_poll():
            return False
        budget = self._policy.dit_budget
        if budget is not None and budget.dit_slo_intact:
            ctrl = self.controller
            if isinstance(ctrl, PreemptionController):
                ctrl.resolve_pending_step_times(synchronize=False)
            return budget.can_poll(
                step_times_ms=(ctrl.step_times_ms if ctrl is not None else ()),
                ar_compute_total_ms=(float(ctrl.ar_compute_total_ms) if ctrl is not None else 0.0),
                active_tasks=(ctrl.active_ar_tasks if ctrl is not None else ()),
                ema_ar_step_ms=(float(ctrl.ema_ar_step_ms) if ctrl is not None else 51.0),
                has_controller=(ctrl is not None),
            )
        return True

    def can_admit(self, cmd: dict[str, Any], *, has_live_ar: bool = False) -> bool:
        # Strict admitter gate (e.g. VMM headroom) ALWAYS runs FIRST and UNCONDITIONALLY!
        if not self._admitter.can_admit(cmd, has_live_ar=has_live_ar):
            return False
        budget = self._policy.dit_budget
        if budget is not None and budget.dit_slo_intact:
            ctrl = self.controller
            if isinstance(ctrl, PreemptionController):
                ctrl.resolve_pending_step_times(synchronize=False)
            is_heavy = bool(self._admitter.is_heavy(cmd, has_live_ar=has_live_ar))
            return budget.can_admit_for_dit_slo(
                cmd,
                is_heavy=is_heavy,
                step_times_ms=(ctrl.step_times_ms if ctrl is not None else ()),
                ar_compute_total_ms=(float(ctrl.ar_compute_total_ms) if ctrl is not None else 0.0),
                active_tasks=(ctrl.active_ar_tasks if ctrl is not None else ()),
                ema_ar_step_ms=(float(ctrl.ema_ar_step_ms) if ctrl is not None else 51.0),
                has_controller=(ctrl is not None),
            )
        return True

    def has_pending_external_ar(self) -> bool:
        if self._deferred:
            return True
        return bool(self._admitter.has_pending_commands())

    def has_deferred_heavy_ar(self) -> bool:
        if not self._deferred:
            return False
        has_live = bool(self.controller is not None and self.controller.active_ar_tasks)
        return any(bool(self._admitter.is_heavy(entry.cmd, has_live_ar=has_live)) for entry in self._deferred)

    def on_task_completed(self, task: ArDecodeTask) -> None:
        del task
        self.flush_completed()

    def _on_controller_task_complete(self, _task: ArDecodeTask) -> None:
        self.flush_completed()

    def on_oom_reclaim(self, active_tasks: list[ArDecodeTask]) -> int:
        return int(self._admitter.on_oom_reclaim(active_tasks))

    def on_dit_step_done(self) -> None:
        self._admitter.on_dit_step_done()

    def _heavy_cap_ms(self, cmd: dict[str, Any]) -> float:
        return min(
            self._policy.heavy_defer_cap_ms,
            self._policy.heavy_defer_budget_frac * _parse_budget_ms(cmd, 6000.0),
        )

    def _light_cap_ms(self, cmd: dict[str, Any]) -> float:
        budget_ms = _parse_budget_ms(cmd, 1500.0)
        if budget_ms <= 0.0:
            return self._policy.light_defer_cap_ms
        return min(
            self._policy.light_defer_cap_ms,
            max(self._policy.light_defer_min_cap_ms, self._policy.light_defer_budget_frac * budget_ms),
        )

    def poll_arrivals(self, now_s: float, *, next_unit_ms: float | None = None) -> list[ArDecodeTask]:
        if self.controller is None or not self._has_admitter:
            return []
        allow_poll_new = (
            self._has_poll_source
            and self._poll_enabled
            and ((not self._draining and self.can_poll()) or (self._draining and self._allow_poll_on_drain))
        )
        if not allow_poll_new and not self._deferred:
            return []

        incoming: list[tuple[dict[str, Any], float | None]] = []
        if self._deferred:
            incoming.extend((e.cmd, e.first_seen_s) for e in self._deferred)
            self._deferred.clear()
        if allow_poll_new:
            for raw_cmd in self._admitter.poll_commands():
                incoming.append((raw_cmd, None))
        if not incoming:
            return []

        existing_active = list(self.controller.active_ar_tasks)
        live_tasks: list[ArDecodeTask] = list(existing_active)
        has_live_ar = bool(live_tasks)
        min_dl_s = min((t.next_deadline_s() for t in live_tasks), default=0.0)
        ema_ar_ms = max(1.0, float(self.controller.ema_ar_step_ms))
        guard_ms = float(self.controller.guard_ms)
        if self._draining:
            ema_lay_ms = 0.0
        elif next_unit_ms is not None:
            ema_lay_ms = max(0.0, float(next_unit_ms))
        elif isinstance(self.controller, PreemptionController):
            ema_lay_ms = max(0.0, self.controller.current_unit_ema_ms())
        else:
            last_b = getattr(self.controller, "_last_num_branches", None)
            if last_b is not None and callable(getattr(self.controller, "_active_layer_ema_ms", None)):
                ema_lay_ms = max(0.0, float(self.controller._active_layer_ema_ms(last_b)))
            else:
                ema_lay_ms = max(0.0, float(getattr(self.controller, "ema_layer_ms", 0.0)))

        # Guard (3): require remaining active-AR slack to cover the next DiT unit, AR decode step,
        # jitter guard, and light prefill (~12 ms) without capping at `0.90 * tpot_slo_ms`.
        post_decode_thresh_ms = ema_ar_ms + guard_ms + self._policy.light_prefill_margin_ms
        tight_thresh_ms = post_decode_thresh_ms + ema_lay_ms

        heavy_exceeded_list: list[tuple[dict[str, Any], float | None]] = [
            (cmd, ts)
            for cmd, ts in incoming
            if ts is not None
            and self._admitter.is_heavy(cmd, has_live_ar=has_live_ar)
            and max(0.0, (now_s - ts) * 1000.0) >= self._heavy_cap_ms(cmd)
        ]
        heavy_exceeded_ids = {id(cmd) for cmd, _ in heavy_exceeded_list}
        heavy_aged: list[tuple[dict[str, Any], float | None]] = [
            (cmd, ts)
            for cmd, ts in incoming
            if ts is not None
            and self._admitter.is_heavy(cmd, has_live_ar=has_live_ar)
            and ((now_s - ts) >= self._policy.heavy_aged_threshold_s or id(cmd) in heavy_exceeded_ids)
        ]
        aged_heavy_ids = {id(cmd) for cmd, _ in heavy_aged}
        if aged_heavy_ids and not has_live_ar:
            heavy_aged_sorted = sorted(
                heavy_aged,
                key=lambda item: (0 if id(item[0]) in heavy_exceeded_ids else 1, float(item[1]) if item[1] is not None else now_s),
            )
            incoming = heavy_aged_sorted + [item for item in incoming if id(item[0]) not in aged_heavy_ids]
        elif heavy_exceeded_list and has_live_ar:
            heavy_exceeded_sorted = sorted(
                heavy_exceeded_list,
                key=lambda item: float(item[1]) if item[1] is not None else now_s,
            )
            incoming = heavy_exceeded_sorted + [item for item in incoming if id(item[0]) not in heavy_exceeded_ids]

        tasks: list[ArDecodeTask] = []
        had_existing_active = bool(existing_active)
        admitted_while_active = 0
        admitted_idle_lights = 0
        admitted_heavy = False
        poll_entry_s = self._clock()

        for ar_msg, first_seen_s in incoming:
            if (not self._draining or self._policy.enforce_admit_gate_on_drain) and not self.can_admit(
                ar_msg, has_live_ar=has_live_ar
            ):
                aged_heavy_ids.discard(id(ar_msg))
                self.rejected_cmds.append(ar_msg)
                continue
            is_heavy = bool(self._admitter.is_heavy(ar_msg, has_live_ar=has_live_ar))
            cur_now = (now_s + max(0.0, self._clock() - poll_entry_s)) if tasks else now_s
            if has_live_ar:
                active_slack_ms = ((min_dl_s - cur_now) * 1000.0) if live_tasks else float("inf")
                tight_active_slack = bool(live_tasks) and (active_slack_ms < tight_thresh_ms)
                heavy_wait_ms = max(0.0, (cur_now - first_seen_s) * 1000.0) if (is_heavy and first_seen_s is not None) else 0.0
                heavy_wait_exceeded = is_heavy and (first_seen_s is not None) and (heavy_wait_ms >= self._heavy_cap_ms(ar_msg))
                light_wait_ms = (
                    max(0.0, (cur_now - first_seen_s) * 1000.0) if ((not is_heavy) and first_seen_s is not None) else 0.0
                )
                # Bounded starvation escape for light ARs deferred under heavy layers (e.g. 1024^2):
                # only trigger at post-decode fresh slack so active AR never absorbs a prefill right before decode.
                post_decode_slack = (not live_tasks) or (active_slack_ms >= post_decode_thresh_ms)
                light_wait_exceeded = (
                    (not is_heavy)
                    and (first_seen_s is not None)
                    and (light_wait_ms >= self._light_cap_ms(ar_msg))
                    and post_decode_slack
                )
                defer_heavy = is_heavy and (bool(tasks) or (not heavy_wait_exceeded))
                idle_burst_cap_hit = (
                    (not had_existing_active)
                    and (not is_heavy)
                    and (
                        admitted_idle_lights >= self._policy.idle_light_burst_cap
                        or (cur_now - now_s) >= self._policy.idle_light_burst_window_s
                    )
                )
                if (
                    defer_heavy
                    or admitted_heavy
                    or (tight_active_slack and not heavy_wait_exceeded and not light_wait_exceeded)
                    or admitted_while_active >= 1
                    or idle_burst_cap_hit
                    or (bool(aged_heavy_ids) and not is_heavy)
                ):
                    recorded_since = first_seen_s if first_seen_s is not None else now_s
                    self._deferred.append(
                        _DeferredCmdEntry(cmd=ar_msg, first_seen_s=recorded_since, is_heavy_initial=is_heavy)
                    )
                    continue

            t_admit0 = self._clock()
            try:
                with self.controller.ar_yield_guard():
                    task, handle = self._admitter.admit(ar_msg, cur_now, has_live_ar=has_live_ar)
            except BaseException as exc:
                recovered = False
                if self._has_oom_reclaim_hook and _is_oom_err(exc):
                    try:
                        reclaimed = int(self._admitter.on_oom_reclaim(list(self.controller.active_ar_tasks)))
                    except Exception:
                        reclaimed = 0
                    if reclaimed > 0:
                        try:
                            with self.controller.ar_yield_guard():
                                task, handle = self._admitter.admit(
                                    ar_msg,
                                    now_s + max(0.0, self._clock() - poll_entry_s),
                                    has_live_ar=has_live_ar,
                                )
                            recovered = True
                        except BaseException as retry_exc:
                            exc = retry_exc
                if not recovered:
                    aged_heavy_ids.discard(id(ar_msg))
                    if _is_oom_err(exc) and self._admitter.should_defer_admit_oom(ar_msg, exc):
                        self.rejected_cmds.append(ar_msg)
                    else:
                        self._admitter.on_abort_cmd(ar_msg, exc)
                    continue

            admit_ms = max(0.0, (self._clock() - t_admit0) * 1000.0)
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

        return tasks

    def _poll_external(self, now_s: float) -> list[ArDecodeTask]:
        return self.poll_arrivals(now_s)

    def flush_completed(self) -> None:
        if self.controller is None:
            return
        while self.controller.completed_ar_tasks:
            task = self.controller.completed_ar_tasks.pop(0)
            handle = self._inflight.pop(id(task), None)
            if handle is not None and self._has_complete_hook:
                self._admitter.on_complete(task, handle)

    def drain(self, *, stop_polling_after: bool = False) -> None:
        if self.controller is None:
            return
        if isinstance(self.controller, PreemptionController):
            self.controller.resolve_pending_step_times(synchronize=False)
        self.flush_completed()
        ctx_factory = self._policy.drain_context_factory or nullcontext
        prev_draining = self._draining
        self._draining = True
        try:
            while self._deferred or self.controller.active_ar_tasks:
                if self._deferred and not self.controller.active_ar_tasks:
                    if isinstance(self.controller, PreemptionController):
                        self.controller.admit_due_arrivals(self._clock(), draining=True)
                    elif callable(getattr(self.controller, "admit_due_arrivals", None)):
                        self.controller.admit_due_arrivals(self._clock())
                    if not self.controller.active_ar_tasks:
                        break
                with ctx_factory():
                    self.controller.drain_remaining_ar_tasks()
                self.flush_completed()
        finally:
            self._draining = prev_draining
        if stop_polling_after:
            self.stop_polling()
            if not isinstance(self.controller, PreemptionController) and hasattr(
                self.controller, "external_arrival_poll"
            ):
                self.controller.external_arrival_poll = None

    def abort_all(self, exc: BaseException | None = None) -> None:
        if self._inflight:
            handles = list(self._inflight.values())
            self._inflight.clear()
            for handle in handles:
                self._admitter.on_abort_handle(handle, exc)
        deferred = list(self._deferred)
        self._deferred.clear()
        for entry in deferred:
            self._admitter.on_abort_cmd(entry.cmd, exc)
        if self.controller is not None:
            self.controller.active_ar_tasks.clear()
            self.controller.completed_ar_tasks.clear()

    def __enter__(self) -> "PreemptionSession":
        ctrl = self.controller
        if ctrl is not None:
            self._poll_enabled = True
            if isinstance(ctrl, PreemptionController):
                eff_res_bucket = self._policy.resolution_bucket
                if eff_res_bucket is None and self._policy.dit_budget is not None:
                    tb = int(getattr(self._policy.dit_budget, "resolution_bucket", 0) or 0)
                    if tb > 0:
                        eff_res_bucket = tb
                ctrl.reset_telemetry(
                    preserve_layer_calibration=self._policy.preserve_layer_calibration,
                    resolution_bucket=eff_res_bucket,
                    init_layer_ms=self._policy.init_layer_ms,
                )
            else:
                ctrl.reset_telemetry(preserve_layer_calibration=self._policy.preserve_layer_calibration)
                if self._policy.init_layer_ms is not None:
                    ctrl.ema_layer_ms = float(self._policy.init_layer_ms)
            if self._policy.init_ar_step_ms is not None:
                ctrl.ema_ar_step_ms = float(self._policy.init_ar_step_ms)
            ctrl.last_effective_chunk_layers = ctrl.compute_adaptive_chunk_layers()
            if isinstance(ctrl, PreemptionController):
                ctrl.attach_session(self)
            else:
                # Legacy SimpleNamespace stub fallback for untouched Phase 2A tests
                self._legacy_stub_saved = {
                    "external_arrival_poll": getattr(ctrl, "external_arrival_poll", None),
                    "on_task_complete": getattr(ctrl, "on_task_complete", None),
                    "on_oom_reclaim": getattr(ctrl, "on_oom_reclaim", None),
                    "on_dit_step_done": getattr(ctrl, "on_dit_step_done", None),
                    "has_pending_external_ar": getattr(ctrl, "has_pending_external_ar", None),
                    "has_deferred_heavy_ar": getattr(ctrl, "has_deferred_heavy_ar", None),
                    "rem_dit_slack_fn": getattr(ctrl, "rem_dit_slack_fn", None),
                }
                ctrl.external_arrival_poll = self._poll_external if self._has_admitter else None
                ctrl.on_task_complete = self._on_controller_task_complete if self._has_complete_hook else None
                if self._has_oom_reclaim_hook and hasattr(ctrl, "on_oom_reclaim"):
                    ctrl.on_oom_reclaim = self.on_oom_reclaim
                if self._has_dit_step_done_hook and hasattr(ctrl, "on_dit_step_done"):
                    ctrl.on_dit_step_done = self.on_dit_step_done
                if hasattr(ctrl, "has_pending_external_ar"):
                    ctrl.has_pending_external_ar = self.has_pending_external_ar if self._has_admitter else None
                if hasattr(ctrl, "has_deferred_heavy_ar"):
                    ctrl.has_deferred_heavy_ar = self.has_deferred_heavy_ar if self._has_admitter else None
                if self.has_live_dit_slack and hasattr(ctrl, "rem_dit_slack_fn"):
                    ctrl.rem_dit_slack_fn = self.live_rem_dit_slack_ms
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_tb
        ctrl = self.controller
        if ctrl is None:
            return
        # `ADOPT-7`: Never kill innocent un-admitted `_deferred` cmds on enclosing DiT OOM;
        # move them to `rejected_cmds` so `WorkerRuntime` re-queues them cleanly after HBM frees.
        if exc_val is not None and _is_oom_err(exc_val) and self._deferred:
            for entry in self._deferred:
                self.rejected_cmds.append(entry.cmd)
            self._deferred.clear()
        try:
            if self._inflight or self._deferred or ctrl.active_ar_tasks or ctrl.completed_ar_tasks:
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
                        handled_cache = False
                        if callable(self._release_cache_fn):
                            self._release_cache_fn()
                            handled_cache = True
                        else:
                            admitter_rel = getattr(self._admitter, "release_cache_on_oom", None)
                            if callable(admitter_rel):
                                handled_cache = bool(admitter_rel())
                        if not handled_cache:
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
            if self._inflight or self._deferred:
                self.abort_all(exc_val)
            if isinstance(ctrl, PreemptionController):
                ctrl.detach_session(self)
            elif self._legacy_stub_saved is not None:
                ctrl.external_arrival_poll = None
                ctrl.on_task_complete = None
                for attr in (
                    "on_oom_reclaim",
                    "on_dit_step_done",
                    "has_pending_external_ar",
                    "has_deferred_heavy_ar",
                    "rem_dit_slack_fn",
                ):
                    if hasattr(ctrl, attr):
                        setattr(ctrl, attr, self._legacy_stub_saved[attr])
                self._legacy_stub_saved = None


__all__ = [
    "ArDecodeTask",
    "ArTurnAdmitter",
    "BaseArTurnAdmitter",
    "CppEdfKernel",
    "DitSloBudgetTracker",
    "EdfKernel",
    "PreemptionController",
    "PreemptionSession",
    "PythonEdfKernel",
    "SessionPolicy",
    "UnifiedPreemptiveScheduler",
]
