"""Pure-Python unit tests for Guard (3) layer-aware slack protection in `PreemptionSession` & `UnifiedPreemptiveScheduler`."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from typing import Any

import pytest

from morphserve.worker.preemptive_scheduler import (
    ArDecodeTask,
    PreemptionSession,
    UnifiedPreemptiveScheduler,
)


class _PurePythonStubScheduler:
    """Minimal pure-Python stand-in for `UnifiedPreemptiveScheduler` (zero C++ `.so` or `torch` required)."""

    def __init__(
        self,
        *,
        tpot_slo_ms: float = 101.4,
        guard_ms: float = 22.0,
        ema_layer_ms: float = 10.5,
        ema_ar_step_ms: float = 51.0,
    ) -> None:
        self.tpot_slo_ms = float(tpot_slo_ms)
        self.guard_ms = float(guard_ms)
        self.ema_layer_ms = float(ema_layer_ms)
        self.ema_ar_step_ms = float(ema_ar_step_ms)
        self.active_ar_tasks: deque[ArDecodeTask] = deque()
        self.completed_ar_tasks: list[ArDecodeTask] = []
        self.external_arrival_poll: Any = None
        self.on_task_complete: Any = None
        self.on_oom_reclaim: Any = None
        self.on_dit_step_done: Any = None
        self._poll_has_live_ar: bool = False
        self._ar_yield_depth: int = 0
        self._primary_branches: int = 1
        self._last_num_branches: int | None = None
        self._ema_layer_ms_by_branches: dict[int, float] = {}
        self._cfg_layer_samples: int = 0
        self.layer_calibrated: bool = False
        self.yield_count: int = 0
        self.last_effective_chunk_layers: int = 1

    @property
    def in_ar_yield(self) -> bool:
        return self._ar_yield_depth > 0

    @contextmanager
    def ar_yield_guard(self):
        self._ar_yield_depth += 1
        try:
            yield self
        finally:
            self._ar_yield_depth = max(0, self._ar_yield_depth - 1)

    def _active_layer_ema_ms(self, num_branches: int) -> float:
        nb = max(1, int(num_branches))
        if nb >= self._primary_branches:
            return float(self.ema_layer_ms)
        if nb in self._ema_layer_ms_by_branches:
            return float(self._ema_layer_ms_by_branches[nb])
        return max(1.0, float(self.ema_layer_ms) * float(nb) / float(max(1, self._primary_branches)))

    def reset_telemetry(self, *, preserve_layer_calibration: bool = False) -> None:
        self.yield_count = 0
        self.active_ar_tasks.clear()
        self.completed_ar_tasks.clear()
        if not preserve_layer_calibration:
            self._ema_layer_ms_by_branches = {}

    def compute_adaptive_chunk_layers(self) -> int:
        return 1

    def admit_due_arrivals(self, now_s: float) -> int:
        admitted = 0
        if self.external_arrival_poll is not None and not self.in_ar_yield:
            for task in self.external_arrival_poll(now_s):
                if task.arrival_time_s <= 0.0:
                    task.arrival_time_s = now_s
                if task.last_step_time_s <= 0.0:
                    task.last_step_time_s = task.arrival_time_s
                self.active_ar_tasks.append(task)
                admitted += 1
        return admitted

    def drain_remaining_ar_tasks(self) -> None:
        while self.active_ar_tasks:
            task = self.active_ar_tasks.popleft()
            task.finished = True
            self.completed_ar_tasks.append(task)
            if self.on_task_complete is not None:
                self.on_task_complete(task)
            self.admit_due_arrivals(task.last_step_time_s)


def _mk_task(req_id: str, last_step_s: float, tpot_slo_ms: float = 101.4, max_tokens: int = 32) -> ArDecodeTask:
    return ArDecodeTask(
        req_id=req_id,
        kv_cache=None,
        curr_tokens=None,
        pos_ids=None,
        max_tokens=max_tokens,
        end_token_id=None,
        tpot_slo_ms=tpot_slo_ms,
        arrival_time_s=last_step_s,
        last_step_time_s=last_step_s,
    )


def test_guard3_512px_allows_post_decode_admit_and_blocks_mid_layer_tight_slack() -> None:
    """At 512^2 (10.5 ms/L), Guard (3) defers mid-layer light prefills (slack=90.9 < 95.5 ms)
    but admits immediately right after an active decode step (slack=101.4 >= 95.5 ms)."""
    sched = _PurePythonStubScheduler(tpot_slo_ms=101.4, guard_ms=22.0, ema_layer_ms=10.5, ema_ar_step_ms=51.0)
    inbox: list[dict[str, Any]] = []
    admitted: list[str] = []

    def _poll() -> list[dict[str, Any]]:
        out = list(inbox)
        inbox.clear()
        return out

    def _admit(cmd: dict[str, Any], now_s: float) -> tuple[ArDecodeTask, str]:
        cid = str(cmd["cmd_id"])
        admitted.append(cid)
        return _mk_task(cid, now_s, tpot_slo_ms=sched.tpot_slo_ms), cid

    with PreemptionSession(sched, poll_cmds=_poll, admit_cmd=_admit) as ps:  # type: ignore[arg-type]
        t0 = 100.0
        active = _mk_task("a0", t0, tpot_slo_ms=101.4)
        sched.active_ar_tasks.append(active)

        # Mid-layer after 1 x 512^2 layer (10.5 ms elapsed -> 90.9 ms slack < 95.5 ms): MUST defer.
        inbox.append({"cmd_id": "l_mid", "max_ar_tokens": 16, "_slo_budget_ms": 250.0})
        sched.admit_due_arrivals(t0 + 0.0105)
        assert admitted == []
        assert [c["cmd_id"] for c in ps._deferred_cmds] == ["l_mid"]

        # Right after active AR decodes (slack resets to 101.4 ms >= 95.5 ms): MUST admit immediately!
        active.last_step_time_s = t0 + 0.075
        sched.admit_due_arrivals(t0 + 0.075)
        assert admitted == ["l_mid"]
        assert ps._deferred_cmds == []
        sched.active_ar_tasks.clear()


def test_guard3_1024px_blocks_mid_layer_and_fresh_post_decode_to_protect_tpot() -> None:
    """At 1024^2 (40 ms/L), Guard (3) threshold is 51 + 40 + 22 + 12 = 125 ms (> 101.4 ms):
    fresh light prefills at slack=92 ms (old 91.26 ms bug!) and slack=101.4 ms MUST defer,
    while relaxed k_ar=2.5 (126.75 ms) and non-CFG tail steps (12 ms/L) admit cleanly."""
    sched = _PurePythonStubScheduler(tpot_slo_ms=101.4, guard_ms=22.0, ema_layer_ms=40.0, ema_ar_step_ms=51.0)
    inbox: list[dict[str, Any]] = []
    admitted: list[str] = []

    def _poll() -> list[dict[str, Any]]:
        out = list(inbox)
        inbox.clear()
        return out

    def _admit(cmd: dict[str, Any], now_s: float) -> tuple[ArDecodeTask, str]:
        cid = str(cmd["cmd_id"])
        admitted.append(cid)
        return _mk_task(cid, now_s, tpot_slo_ms=sched.tpot_slo_ms), cid

    with PreemptionSession(sched, poll_cmds=_poll, admit_cmd=_admit) as ps:  # type: ignore[arg-type]
        t0 = 200.0
        active = _mk_task("a0", t0, tpot_slo_ms=101.4)
        sched.active_ar_tasks.append(active)

        # Regression for old `0.90 * 101.4 = 91.26 ms` clamp: slack=92.0 ms MUST defer at 40 ms/L!
        inbox.append({"cmd_id": "l_92ms", "max_ar_tokens": 16, "_slo_budget_ms": 250.0})
        sched.admit_due_arrivals(t0 + 0.0094)
        assert admitted == []
        assert [c["cmd_id"] for c in ps._deferred_cmds] == ["l_92ms"]

        # Even fresh post-decode slack=101.4 ms (< 125.0 ms) defers fresh arrival at 1024^2.
        ps._deferred_cmds.clear()
        ps._deferred_since_s.clear()
        inbox.append({"cmd_id": "l_fresh_1024", "max_ar_tokens": 16, "_slo_budget_ms": 250.0})
        sched.admit_due_arrivals(t0)
        assert admitted == []
        assert [c["cmd_id"] for c in ps._deferred_cmds] == ["l_fresh_1024"]

        # Relaxed SLO (k_ar=2.5 -> tpot_slo=126.75 ms >= 125.0 ms): fresh post-decode admits!
        ps._deferred_cmds.clear()
        ps._deferred_since_s.clear()
        sched.tpot_slo_ms = 126.75
        active.tpot_slo_ms = 126.75
        active.last_step_time_s = t0 + 1.0
        inbox.append({"cmd_id": "l_relaxed", "max_ar_tokens": 16, "_slo_budget_ms": 250.0})
        sched.admit_due_arrivals(t0 + 1.0)
        assert admitted == ["l_relaxed"]

        # Non-CFG tail step (branch=1 at 12 ms/L after CFG=3 at 40 ms/L) restores 97 ms threshold < 101.4 ms!
        sched.tpot_slo_ms = 101.4
        sched.active_ar_tasks.clear()
        active2 = _mk_task("a1", t0 + 2.0, tpot_slo_ms=101.4)
        sched.active_ar_tasks.append(active2)
        sched._primary_branches = 3
        sched._last_num_branches = 1
        sched._ema_layer_ms_by_branches = {3: 40.0, 1: 12.0}
        inbox.append({"cmd_id": "l_nocfg", "max_ar_tokens": 16, "_slo_budget_ms": 250.0})
        sched.admit_due_arrivals(t0 + 2.0)
        assert admitted == ["l_relaxed", "l_nocfg"]
        sched.active_ar_tasks.clear()


def test_guard3_1024px_light_starvation_escape_and_drain_safety() -> None:
    """Deferred light ARs at 1024^2 do not starve behind multi-second VQA turns:
    - Wait cap triggers ONLY at post-decode slack (>= 85 ms), never mid-layer (61.4 ms);
    - Aged heavy AR still prevents light bypass;
    - Drain zeroes `ema_lay_ms` so deferred lights complete cleanly at DiT end."""
    sched = _PurePythonStubScheduler(tpot_slo_ms=101.4, guard_ms=22.0, ema_layer_ms=40.0, ema_ar_step_ms=51.0)
    inbox: list[dict[str, Any]] = []
    admitted: list[str] = []
    completed: list[str] = []

    def _poll() -> list[dict[str, Any]]:
        out = list(inbox)
        inbox.clear()
        return out

    def _admit(cmd: dict[str, Any], now_s: float) -> tuple[ArDecodeTask, str]:
        cid = str(cmd["cmd_id"])
        admitted.append(cid)
        return _mk_task(cid, now_s, tpot_slo_ms=sched.tpot_slo_ms, max_tokens=2), cid

    with PreemptionSession(
        sched,
        poll_cmds=_poll,
        admit_cmd=_admit,
        on_complete=lambda _t, h: completed.append(h),
    ) as ps:  # type: ignore[arg-type]
        t0 = 300.0
        active = _mk_task("vqa_long", t0, tpot_slo_ms=101.4, max_tokens=110)
        sched.active_ar_tasks.append(active)

        # Text-only light AR (budget=250 ms -> light_cap=112.5 ms) arrives at t0.
        l_txt = {"cmd_id": "l_txt", "max_ar_tokens": 16, "_slo_budget_ms": 250.0}
        inbox.append(l_txt)
        sched.admit_due_arrivals(t0)
        assert admitted == []

        # At +90 ms (< 112.5 ms cap), even with full post-decode slack: still deferred.
        active.last_step_time_s = t0 + 0.090
        sched.admit_due_arrivals(t0 + 0.090)
        assert admitted == []

        # At +140 ms (>= 112.5 ms cap) BUT mid-layer (40 ms elapsed -> 61.4 ms slack < 85 ms): MUST STILL DEFER!
        active.last_step_time_s = t0 + 0.100
        sched.admit_due_arrivals(t0 + 0.140)
        assert admitted == []
        assert [c["cmd_id"] for c in ps._deferred_cmds] == ["l_txt"]

        # At +190 ms (>= 112.5 ms cap) right after decode (slack=101.4 ms >= 85 ms): starvation escape admits!
        active.last_step_time_s = t0 + 0.190
        sched.admit_due_arrivals(t0 + 0.190)
        assert admitted == ["l_txt"]
        assert ps._deferred_cmds == []

        # Aged heavy AR barrier: light AR past its cap MUST NOT bypass an aged heavy (>= 400 ms wait).
        sched.active_ar_tasks.clear()
        active2 = _mk_task("vqa_long_2", t0 + 1.0, tpot_slo_ms=101.4, max_tokens=110)
        sched.active_ar_tasks.append(active2)
        h_aged = {"cmd_id": "h_aged", "image_paths": ["a.png"], "_slo_budget_ms": 6000.0, "_heavy_defer_since_s": t0 + 0.4}
        l_aged = {"cmd_id": "l_aged", "max_ar_tokens": 16, "_slo_budget_ms": 250.0}
        ps._deferred_since_s[id(l_aged)] = t0 + 0.5
        inbox.extend([l_aged, h_aged])
        sched.admit_due_arrivals(t0 + 1.0)
        assert "l_aged" not in admitted
        assert [c["cmd_id"] for c in ps._deferred_cmds] == ["l_aged", "h_aged"]

        # Drain zeroes `ema_lay_ms` and finishes active + deferred commands cleanly at DiT exit.
        # (Note: `l_txt` was explicitly removed above by `sched.active_ar_tasks.clear()`.)
        ps.drain(stop_polling_after=True)
        assert "h_aged" in admitted and "l_aged" in admitted
        assert set(completed) >= {"h_aged", "l_aged"}


def test_service_due_with_recheck_protects_active_ar_after_post_step_admit() -> None:
    """When `_finish_batch` admits a new task at post-decode leaving slack unable to survive the next
    40 ms 1024^2 layer (even if `min_slack_ms >= 0.85 * tpot_slo_ms`), `_service_due_with_recheck` runs
    exactly one protective recheck; when nothing was admitted, it does NOT double-decode."""
    sched = UnifiedPreemptiveScheduler.__new__(UnifiedPreemptiveScheduler)
    sched._tpot_slo_ms = 101.4
    sched.active_ar_tasks = deque()
    sched._last_finish_admitted = 0
    sched._last_sync_s = 0.0
    sched._queued_gpu_ms = 0.0
    sched._layers_since_sync = 0
    sched._last_sync_is_true_sync = True

    service_calls: list[int] = []
    admit_on_first = {"n": 1}

    def _fake_service(force_all_urgent: bool = False) -> int:
        del force_all_urgent
        service_calls.append(1)
        if len(service_calls) == 1:
            sched._last_finish_admitted = admit_on_first["n"]
            # Simulate a 10 ms prefill leaving 91.4 ms slack (>= 0.85 * 101.4 = 86.19 ms!).
            import time

            now = time.perf_counter()
            sched.active_ar_tasks.clear()
            sched.active_ar_tasks.append(_mk_task("a0", now - 0.010, tpot_slo_ms=101.4))
        else:
            sched._last_finish_admitted = 0
        return 1

    sched.service_due_ar_tasks = _fake_service  # type: ignore[method-assign]
    # Simulate 1024^2 (`next_unit_ms=40.0`): `-91.4 + 40 + 54.5 + 22 = +25.1 >= 0` -> True!
    sched._should_yield_now = lambda _now, next_unit_ms: next_unit_ms >= 30.0  # type: ignore[method-assign]

    # Case 1: Post-step admission (`_last_finish_admitted=1`) at 1024^2 -> runs 1 protective recheck!
    sched._service_due_with_recheck(next_unit_ms=40.0)
    assert len(service_calls) == 2

    # Case 2: Post-step admission (`_last_finish_admitted=1`) at 512^2 (`_should_yield_now=False`) -> NO extra step!
    service_calls.clear()
    sched._service_due_with_recheck(next_unit_ms=10.5)
    assert len(service_calls) == 1

    # Case 3: No post-step admission (`_last_finish_admitted=0`) at 1024^2 with 91.4 ms slack -> NO double-decode!
    service_calls.clear()
    admit_on_first["n"] = 0
    sched._service_due_with_recheck(next_unit_ms=40.0)
    assert len(service_calls) == 1
