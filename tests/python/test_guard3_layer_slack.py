"""Pure-Python unit tests for Guard (3) layer-aware slack protection in `PreemptionSession` & `PreemptionController`."""

from __future__ import annotations

from typing import Any

import pytest

from morphserve.worker.preemptive_scheduler import (
    ArDecodeTask,
    BaseArTurnAdmitter,
    PreemptionController,
    PreemptionSession,
    PythonEdfKernel,
    SessionPolicy,
)


class _FakeClock:
    def __init__(self, start_s: float = 100.0) -> None:
        self.now_s = float(start_s)

    def __call__(self) -> float:
        return self.now_s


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


class _Guard3Admitter(BaseArTurnAdmitter):
    def __init__(self, ctrl: PreemptionController, *, default_max_tokens: int = 32) -> None:
        self.ctrl = ctrl
        self.default_max_tokens = int(default_max_tokens)
        self.inbox: list[dict[str, Any]] = []
        self.admitted: list[str] = []
        self.completed: list[str] = []

    def poll_commands(self) -> list[dict[str, Any]]:
        out = list(self.inbox)
        self.inbox.clear()
        return out

    def has_pending_commands(self) -> bool:
        return bool(self.inbox)

    def admit(self, cmd: dict[str, Any], now_s: float, *, has_live_ar: bool) -> tuple[ArDecodeTask, str]:
        del has_live_ar
        cid = str(cmd["cmd_id"])
        self.admitted.append(cid)
        return _mk_task(cid, now_s, tpot_slo_ms=self.ctrl.tpot_slo_ms, max_tokens=self.default_max_tokens), cid

    def on_complete(self, task: ArDecodeTask, handle: Any) -> None:
        del task
        self.completed.append(str(handle))


def _make_controller(
    *,
    tpot_slo_ms: float = 101.4,
    guard_ms: float = 22.0,
    ema_layer_ms: float = 10.5,
    ema_ar_step_ms: float = 51.0,
    clock: _FakeClock | None = None,
    ar_step_executor: Any = None,
) -> PreemptionController:
    return PreemptionController(
        num_layers=28,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=tpot_slo_ms,
        guard_ms=guard_ms,
        init_layer_ms=ema_layer_ms,
        init_ar_step_ms=ema_ar_step_ms,
        edf_kernel=PythonEdfKernel(28, tpot_slo_ms, guard_ms, ema_layer_ms, ema_ar_step_ms, 8),
        ar_step_executor=ar_step_executor,
        clock=clock,
    )


def test_guard3_512px_allows_post_decode_admit_and_blocks_mid_layer_tight_slack() -> None:
    """At 512^2 (10.5 ms/L), Guard (3) defers mid-layer light prefills (slack=90.9 < 95.5 ms)
    but admits immediately right after an active decode step (slack=101.4 >= 95.5 ms)."""
    clock = _FakeClock(100.0)
    ctrl = _make_controller(tpot_slo_ms=101.4, guard_ms=22.0, ema_layer_ms=10.5, ema_ar_step_ms=51.0, clock=clock)
    admitter = _Guard3Admitter(ctrl)

    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy()) as ps:
        t0 = 100.0
        active = _mk_task("a0", t0, tpot_slo_ms=101.4)
        ctrl.active_ar_tasks.append(active)

        # Mid-layer after 1 x 512^2 layer (10.5 ms elapsed -> 90.9 ms slack < 95.5 ms): MUST defer.
        admitter.inbox.append({"cmd_id": "l_mid", "max_ar_tokens": 16, "_slo_budget_ms": 250.0})
        clock.now_s = t0 + 0.0105
        ctrl.admit_due_arrivals(clock.now_s)
        assert admitter.admitted == []
        assert ps.deferred_cmd_ids == ["l_mid"]
        assert ps.deferred_since_s("l_mid") == pytest.approx(t0 + 0.0105)

        # Right after active AR decodes (slack resets to 101.4 ms >= 95.5 ms): MUST admit immediately!
        active.last_step_time_s = t0 + 0.075
        clock.now_s = t0 + 0.075
        ctrl.admit_due_arrivals(clock.now_s)
        assert admitter.admitted == ["l_mid"]
        assert ps.deferred_cmd_ids == []
        ctrl.active_ar_tasks.clear()


def test_guard3_1024px_blocks_mid_layer_and_fresh_post_decode_to_protect_tpot() -> None:
    """At 1024^2 (40 ms/L), Guard (3) threshold is 51 + 40 + 22 + 12 = 125 ms (> 101.4 ms):
    fresh light prefills at slack=92 ms (old 91.26 ms bug!) and slack=101.4 ms MUST defer,
    while relaxed k_ar=2.5 (126.75 ms) and non-CFG tail steps (12 ms/L) admit cleanly."""
    clock = _FakeClock(200.0)
    ctrl = _make_controller(tpot_slo_ms=101.4, guard_ms=22.0, ema_layer_ms=40.0, ema_ar_step_ms=51.0, clock=clock)
    admitter = _Guard3Admitter(ctrl)

    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy()) as ps:
        t0 = 200.0
        active = _mk_task("a0", t0, tpot_slo_ms=101.4)
        ctrl.active_ar_tasks.append(active)

        # Regression for old `0.90 * 101.4 = 91.26 ms` clamp: slack=92.0 ms MUST defer at 40 ms/L!
        admitter.inbox.append({"cmd_id": "l_92ms", "max_ar_tokens": 16, "_slo_budget_ms": 250.0})
        clock.now_s = t0 + 0.0094
        ctrl.admit_due_arrivals(clock.now_s)
        assert admitter.admitted == []
        assert ps.deferred_cmd_ids == ["l_92ms"]

        # Even fresh post-decode slack=101.4 ms (< 125.0 ms) defers fresh arrival at 1024^2.
        ps._deferred.clear()
        admitter.inbox.append({"cmd_id": "l_fresh_1024", "max_ar_tokens": 16, "_slo_budget_ms": 250.0})
        clock.now_s = t0
        ctrl.admit_due_arrivals(clock.now_s)
        assert admitter.admitted == []
        assert ps.deferred_cmd_ids == ["l_fresh_1024"]

        # Relaxed SLO (k_ar=2.5 -> tpot_slo=126.75 ms >= 125.0 ms): fresh post-decode admits!
        ps._deferred.clear()
        ctrl.tpot_slo_ms = 126.75
        active.tpot_slo_ms = 126.75
        active.last_step_time_s = t0 + 1.0
        admitter.inbox.append({"cmd_id": "l_relaxed", "max_ar_tokens": 16, "_slo_budget_ms": 250.0})
        clock.now_s = t0 + 1.0
        ctrl.admit_due_arrivals(clock.now_s)
        assert admitter.admitted == ["l_relaxed"]

        # Non-CFG tail step (branch=1 at 12 ms/L after CFG=3 at 40 ms/L) restores 97 ms threshold < 101.4 ms!
        ctrl.tpot_slo_ms = 101.4
        ctrl.active_ar_tasks.clear()
        active2 = _mk_task("a1", t0 + 2.0, tpot_slo_ms=101.4)
        ctrl.active_ar_tasks.append(active2)
        ctrl._primary_branches = 3
        ctrl._last_num_branches = 1
        ctrl._ema_layer_ms_by_branches = {3: 40.0, 1: 12.0}
        admitter.inbox.append({"cmd_id": "l_nocfg", "max_ar_tokens": 16, "_slo_budget_ms": 250.0})
        clock.now_s = t0 + 2.0
        ctrl.admit_due_arrivals(clock.now_s)
        assert admitter.admitted == ["l_relaxed", "l_nocfg"]
        ctrl.active_ar_tasks.clear()


def test_guard3_1024px_light_starvation_escape_and_drain_safety() -> None:
    """Deferred light ARs at 1024^2 do not starve behind multi-second VQA turns:
    - Wait cap triggers ONLY at post-decode slack (>= 85 ms), never mid-layer (61.4 ms);
    - Aged heavy AR still prevents light bypass;
    - Drain zeroes `ema_lay_ms` so deferred lights complete cleanly at DiT end."""
    clock = _FakeClock(300.0)

    def _finish_step(task: ArDecodeTask) -> None:
        task.generated_token_ids.append(1)
        task.last_step_time_s = clock()
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    ctrl = _make_controller(
        tpot_slo_ms=101.4,
        guard_ms=22.0,
        ema_layer_ms=40.0,
        ema_ar_step_ms=51.0,
        clock=clock,
        ar_step_executor=_finish_step,
    )
    admitter = _Guard3Admitter(ctrl, default_max_tokens=2)

    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy()) as ps:
        t0 = 300.0
        active = _mk_task("vqa_long", t0, tpot_slo_ms=101.4, max_tokens=110)
        ctrl.active_ar_tasks.append(active)

        # Text-only light AR (budget=250 ms -> light_cap=112.5 ms) arrives at t0.
        l_txt = {"cmd_id": "l_txt", "max_ar_tokens": 16, "_slo_budget_ms": 250.0}
        admitter.inbox.append(l_txt)
        clock.now_s = t0
        ctrl.admit_due_arrivals(clock.now_s)
        assert admitter.admitted == []

        # At +90 ms (< 112.5 ms cap), even with full post-decode slack: still deferred.
        active.last_step_time_s = t0 + 0.090
        clock.now_s = t0 + 0.090
        ctrl.admit_due_arrivals(clock.now_s)
        assert admitter.admitted == []

        # At +140 ms (>= 112.5 ms cap) BUT mid-layer (40 ms elapsed -> 61.4 ms slack < 85 ms): MUST STILL DEFER!
        active.last_step_time_s = t0 + 0.100
        clock.now_s = t0 + 0.140
        ctrl.admit_due_arrivals(clock.now_s)
        assert admitter.admitted == []
        assert ps.deferred_cmd_ids == ["l_txt"]

        # At +190 ms (>= 112.5 ms cap) right after decode (slack=101.4 ms >= 85 ms): starvation escape admits!
        active.last_step_time_s = t0 + 0.190
        clock.now_s = t0 + 0.190
        ctrl.admit_due_arrivals(clock.now_s)
        assert admitter.admitted == ["l_txt"]
        assert ps.deferred_cmd_ids == []

        # Aged heavy AR barrier: light AR past its cap MUST NOT bypass an aged heavy (>= 400 ms wait).
        ctrl.active_ar_tasks.clear()
        active2 = _mk_task("vqa_long_2", t0 + 0.4, tpot_slo_ms=101.4, max_tokens=2)
        ctrl.active_ar_tasks.append(active2)
        h_aged = {"cmd_id": "h_aged", "image_paths": ["a.png"], "_slo_budget_ms": 6000.0}
        l_aged = {"cmd_id": "l_aged", "max_ar_tokens": 16, "_slo_budget_ms": 250.0}
        # Defer h_aged at t0 + 0.4, then defer l_aged at t0 + 0.5 through real polls (zero private dict injection!).
        admitter.inbox.append(h_aged)
        clock.now_s = t0 + 0.4
        ctrl.admit_due_arrivals(clock.now_s)
        assert ps.deferred_since_s("h_aged") == pytest.approx(t0 + 0.4)
        assert "_heavy_defer_since_s" not in h_aged

        active2.last_step_time_s = t0 + 0.5
        admitter.inbox.append(l_aged)
        clock.now_s = t0 + 0.5
        ctrl.admit_due_arrivals(clock.now_s)
        assert ps.deferred_since_s("l_aged") == pytest.approx(t0 + 0.5)

        # At t0 + 1.0: h_aged has waited 0.6s >= 0.40s -> blocks l_aged even though l_aged waited 0.5s >= 112.5 ms!
        active2.last_step_time_s = t0 + 1.0
        clock.now_s = t0 + 1.0
        ctrl.admit_due_arrivals(clock.now_s)
        assert "l_aged" not in admitter.admitted
        assert set(ps.deferred_cmd_ids) == {"h_aged", "l_aged"}

        # Drain zeroes `ema_lay_ms` and finishes active + deferred commands cleanly at DiT exit.
        ps.drain(stop_polling_after=True)
        assert "h_aged" in admitter.admitted and "l_aged" in admitter.admitted
        assert set(admitter.completed) >= {"h_aged", "l_aged"}


def test_service_due_with_recheck_protects_active_ar_after_post_step_admit() -> None:
    """When `_finish_batch` admits a new task at post-decode leaving slack unable to survive the next
    40 ms 1024^2 layer (even if `min_slack_ms >= 0.85 * tpot_slo_ms`), `_service_due_with_recheck` runs
    exactly one protective recheck; when nothing was admitted, it does NOT double-decode."""
    clock = _FakeClock(500.0)
    service_calls: list[str] = []
    admit_after_first = {"enabled": True}

    def _exec_step(task: ArDecodeTask) -> None:
        service_calls.append(task.req_id)
        task.generated_token_ids.append(len(task.generated_token_ids) + 1)
        # First decode completes at clock=500.0, then a 10 ms sibling admit advances clock to 500.010,
        # leaving 91.4 ms slack (>= 0.85 * 101.4 = 86.19 ms) which still fails 40 ms 1024^2 EDF (-91.4+40+54.5+22=+25.1>=0)!
        task.last_step_time_s = clock()

    ctrl = _make_controller(
        tpot_slo_ms=101.4,
        guard_ms=22.0,
        ema_layer_ms=40.0,
        ema_ar_step_ms=51.0,
        clock=clock,
        ar_step_executor=_exec_step,
    )

    class _PostStepAdmitter(BaseArTurnAdmitter):
        def __init__(self) -> None:
            self.injected = False

        def poll_commands(self) -> list[dict[str, Any]]:
            if admit_after_first["enabled"] and len(service_calls) == 1 and not self.injected:
                self.injected = True
                return [{"cmd_id": "newcomer", "ctx_id": "c_new", "max_ar_tokens": 4}]
            return []

        def admit(self, cmd: dict[str, Any], now_s: float, *, has_live_ar: bool) -> tuple[ArDecodeTask, str]:
            del has_live_ar
            # Simulate a 10 ms prefill stall on clock while admitting newcomer.
            clock.now_s += 0.010
            return _mk_task(str(cmd["cmd_id"]), now_s, tpot_slo_ms=101.4, max_tokens=4), str(cmd["cmd_id"])

    # Case 1: Post-step admission (`_last_finish_admitted=1`) at 1024^2 (`next_unit_ms=40.0`) -> 1 protective recheck!
    admitter1 = _PostStepAdmitter()
    with PreemptionSession(ctrl, admitter=admitter1, policy=SessionPolicy(init_layer_ms=0.0)):
        ctrl.active_ar_tasks.append(_mk_task("a0", clock() - 0.050, tpot_slo_ms=101.4, max_tokens=8))
        ctrl._service_due_with_recheck(next_unit_ms=40.0, admit_next_unit_ms=0.0)
        assert service_calls.count("a0") == 2
        ctrl.active_ar_tasks.clear()

    # Case 2: Post-step admission at 512^2 (`next_unit_ms=10.5`: `-91.4 + 10.5 + 54.5 + 22 = -4.4 < 0`) -> NO extra step!
    service_calls.clear()
    clock.now_s = 600.0
    admitter2 = _PostStepAdmitter()
    with PreemptionSession(ctrl, admitter=admitter2, policy=SessionPolicy(init_layer_ms=0.0)):
        ctrl.active_ar_tasks.append(_mk_task("a0", clock() - 0.050, tpot_slo_ms=101.4, max_tokens=8))
        ctrl._service_due_with_recheck(next_unit_ms=10.5, admit_next_unit_ms=0.0)
        assert service_calls == ["a0"]
        ctrl.active_ar_tasks.clear()

    # Case 3: No post-step admission (`_last_finish_admitted=0`) at 1024^2 with 101.4 ms slack -> NO double-decode!
    service_calls.clear()
    admit_after_first["enabled"] = False
    clock.now_s = 700.0
    admitter3 = _PostStepAdmitter()
    with PreemptionSession(ctrl, admitter=admitter3, policy=SessionPolicy()):
        ctrl.active_ar_tasks.append(_mk_task("a0", clock() - 0.050, tpot_slo_ms=101.4, max_tokens=8))
        ctrl._service_due_with_recheck(next_unit_ms=40.0)
        assert service_calls == ["a0"]
        ctrl.active_ar_tasks.clear()
