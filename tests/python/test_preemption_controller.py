"""Seam 4 TDD suite: `PreemptionController`, `EdfKernel`, `DitSloBudgetTracker`, `ArTurnAdmitter`,
`SessionPolicy`, `PreemptionSession`, and folded `BagelExecutionInterceptor.cfg_branch_preempt_scope`."""

from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import weakref

import pytest

from morphserve.vmm import VmmOutOfMemoryError
from morphserve.worker import (
    ArDecodeTask,
    ArTurnAdmitter,
    BagelExecutionInterceptor,
    BaseArTurnAdmitter,
    CppEdfKernel,
    DitSloBudgetTracker,
    EdfKernel,
    PreemptionController,
    PreemptionSession,
    PythonEdfKernel,
    QuantumBoundaryInfo,
    SessionPolicy,
    split_merged_naive_cache,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeClock:
    def __init__(self, start_s: float = 100.0) -> None:
        self.now_s = float(start_s)

    def __call__(self) -> float:
        return self.now_s

    def advance_ms(self, delta_ms: float) -> float:
        self.now_s += float(delta_ms) / 1000.0
        return self.now_s


def _mk_task(
    req_id: str,
    now_s: float,
    *,
    max_tokens: int = 8,
    tpot_slo_ms: float = 101.4,
) -> ArDecodeTask:
    return ArDecodeTask(
        req_id=req_id,
        kv_cache=None,
        curr_tokens=None,
        pos_ids=None,
        max_tokens=max_tokens,
        end_token_id=None,
        tpot_slo_ms=tpot_slo_ms,
        arrival_time_s=now_s,
        last_step_time_s=now_s,
    )


class _RecordingAdmitter(BaseArTurnAdmitter):
    """Deterministic `ArTurnAdmitter` test double capturing explicit `has_live_ar` flags."""

    def __init__(
        self,
        *,
        tpot_slo_ms: float = 101.4,
        clock: _FakeClock | None = None,
        admit_cost_ms: float = 0.0,
        reject_ids: set[str] | None = None,
        oom_ids: set[str] | None = None,
        defer_oom: bool = False,
        poll_open: bool = True,
        tiny_swapped_ctx_ids: set[str] | None = None,
    ) -> None:
        self.inbox: list[dict[str, Any]] = []
        self.tpot_slo_ms = float(tpot_slo_ms)
        self.clock = clock
        self.admit_cost_ms = float(admit_cost_ms)
        self.reject_ids: set[str] = set(reject_ids or ())
        self.oom_ids: set[str] = set(oom_ids or ())
        self.defer_oom = bool(defer_oom)
        self.poll_open = bool(poll_open)
        self.tiny_swapped_ctx_ids: set[str] = set(tiny_swapped_ctx_ids or ())

        self.admitted: list[tuple[str, float, bool]] = []
        self.is_heavy_calls: list[tuple[str, bool]] = []
        self.can_admit_calls: list[tuple[str, bool]] = []
        self.completed: list[str] = []
        self.aborted_handles: list[tuple[Any, BaseException | None]] = []
        self.aborted_cmds: list[tuple[str, BaseException | None]] = []
        self.dit_step_done_count = 0

    def poll_commands(self) -> list[dict[str, Any]]:
        out = list(self.inbox)
        self.inbox.clear()
        return out

    def has_pending_commands(self) -> bool:
        return bool(self.inbox)

    def can_poll(self) -> bool:
        return self.poll_open

    def is_heavy(self, cmd: dict[str, Any], *, has_live_ar: bool) -> bool:
        cid = str(cmd.get("cmd_id", ""))
        self.is_heavy_calls.append((cid, bool(has_live_ar)))
        if str(cmd.get("ctx_id", "")) in self.tiny_swapped_ctx_ids:
            return bool(has_live_ar)
        return super().is_heavy(cmd, has_live_ar=has_live_ar)

    def can_admit(self, cmd: dict[str, Any], *, has_live_ar: bool) -> bool:
        cid = str(cmd.get("cmd_id", ""))
        self.can_admit_calls.append((cid, bool(has_live_ar)))
        return cid not in self.reject_ids

    def admit(self, cmd: dict[str, Any], now_s: float, *, has_live_ar: bool) -> tuple[ArDecodeTask, str]:
        cid = str(cmd["cmd_id"])
        if self.clock is not None and self.admit_cost_ms > 0.0:
            self.clock.advance_ms(self.admit_cost_ms)
        if cid in self.oom_ids:
            raise VmmOutOfMemoryError(f"injected admit OOM for {cid}")
        self.admitted.append((cid, float(now_s), bool(has_live_ar)))
        task = _mk_task(
            cid,
            now_s,
            max_tokens=int(cmd.get("max_ar_tokens", 4)),
            tpot_slo_ms=float(cmd.get("tpot_slo_ms", self.tpot_slo_ms)),
        )
        return task, cid

    def on_complete(self, task: ArDecodeTask, handle: Any) -> None:
        del task
        self.completed.append(str(handle))

    def on_abort_handle(self, handle: Any, exc: BaseException | None) -> None:
        self.aborted_handles.append((handle, exc))

    def on_abort_cmd(self, cmd: dict[str, Any], exc: BaseException | None) -> None:
        self.aborted_cmds.append((str(cmd.get("cmd_id", "")), exc))

    def should_defer_admit_oom(self, cmd: dict[str, Any], exc: BaseException) -> bool:
        del cmd
        return self.defer_oom and isinstance(exc, VmmOutOfMemoryError)

    def on_dit_step_done(self) -> None:
        self.dit_step_done_count += 1


# ==================== 1. CppEdfKernel <-> PythonEdfKernel Numerical Parity ====================


def test_python_edf_kernel_numerical_parity_with_cpp_edf_kernel() -> None:
    """`PythonEdfKernel` must match C++ `PreemptEdfController` (`CppEdfKernel`) identically across all ops."""
    cpp = CppEdfKernel(
        num_layers=28,
        tpot_slo_ms=101.4,
        guard_ms=22.0,
        init_layer_ms=10.5,
        init_ar_step_ms=51.0,
        max_microbatch_cap=4,
    )
    py = PythonEdfKernel(
        num_layers=28,
        tpot_slo_ms=101.4,
        guard_ms=22.0,
        init_layer_ms=10.5,
        init_ar_step_ms=51.0,
        max_microbatch_cap=4,
    )
    assert isinstance(cpp, EdfKernel)
    assert isinstance(py, EdfKernel)
    try:
        assert py.get_emas() == pytest.approx(cpp.get_emas(), abs=1e-9)
        for bw in (1, 2, 3, 4):
            assert py.predicted_ar_step_ms(bw) == pytest.approx(cpp.predicted_ar_step_ms(bw), abs=1e-9)
            for slo_ovr in (-1.0, 60.0, 101.4, 126.75, 400.0):
                assert py.adaptive_chunk_layers(slo_ovr, bw) == cpp.adaptive_chunk_layers(slo_ovr, bw)

        # Layer EMA updates
        for obs in (12.4, 9.8, 41.2, 38.7, 10.1):
            assert py.record_layer(obs) == pytest.approx(cpp.record_layer(obs), abs=1e-9)
            assert py.get_emas() == pytest.approx(cpp.get_emas(), abs=1e-9)

        # AR batch width EMA updates (B=1, B=2, B=4)
        for ms, w in ((54.0, 1), (61.5, 2), (76.0, 4), (49.2, 1), (59.0, 2)):
            assert py.record_ar_batch(ms, w) == pytest.approx(cpp.record_ar_batch(ms, w), abs=1e-9)
            assert py.get_emas() == pytest.approx(cpp.get_emas(), abs=1e-9)
            for bw in (1, 2, 4):
                assert py.predicted_ar_step_ms(bw) == pytest.approx(cpp.predicted_ar_step_ms(bw), abs=1e-9)

        # Explicit set_state sync
        cpp.set_state(tpot_slo_ms=101.4, guard_ms=22.0, ema_layer_ms=10.5, ema_ar_step_ms=51.0, max_microbatch_cap=3)
        py.set_state(tpot_slo_ms=101.4, guard_ms=22.0, ema_layer_ms=10.5, ema_ar_step_ms=51.0, max_microbatch_cap=3)
        assert py.get_emas() == pytest.approx(cpp.get_emas(), abs=1e-9)

        # should_yield parity across boundary points
        now_s = 10.0
        for dl_off_ms in (-5.0, 20.0, 75.0, 83.4, 83.6, 95.0, 120.0):
            for next_u in (10.5, 14.0, 26.0, 40.0):
                for bw in (1, 2, 3):
                    assert py.should_yield(now_s, now_s + dl_off_ms / 1000.0, next_u, bw) is cpp.should_yield(
                        now_s, now_s + dl_off_ms / 1000.0, next_u, bw
                    )

        # select_microbatch parity across coalescing, leader protection, cap, and force_all_urgent
        cases = (
            [10.080, 10.096],
            [10.080, 10.098],
            [10.052, 10.060, 10.070],  # leader barely feasible solo (52 ms >= 51 ms), breaks_leader for B=2 (54.5 > 52)
            [10.090, 10.070, 10.085, 10.088, 10.500],  # unsorted + cap=3 + far slack task
            [10.080, 10.080, 10.080, 10.080],  # tie stability + cap=3
        )
        for dls in cases:
            for force in (False, True):
                assert py.select_microbatch(now_s, dls, force_all_urgent=force) == cpp.select_microbatch(
                    now_s, dls, force_all_urgent=force
                )
    finally:
        cpp.close()
        py.close()


# ==================== 2. PreemptionController Pure-Python DI & Single Session Seam ====================


def test_preemption_controller_zero_so_di_session_lifecycle_and_explicit_next_unit() -> None:
    """`PreemptionController` works purely in Python with injected `PythonEdfKernel` + `clock`,
    manages one `active_session` slot (no 7-callback hot-swap), and threads `admit_next_unit_ms` explicitly."""
    clock = _FakeClock(50.0)
    sync_calls: list[Any] = []
    step_log: list[str] = []

    def _exec_step(task: ArDecodeTask) -> None:
        step_log.append(task.req_id)
        task.generated_token_ids.append(len(task.generated_token_ids) + 1)
        task.last_step_time_s = clock()
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    ctrl = PreemptionController(
        num_layers=28,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=101.4,
        guard_ms=22.0,
        init_layer_ms=40.0,
        init_ar_step_ms=51.0,
        edf_kernel=PythonEdfKernel(28, 101.4, 22.0, 40.0, 51.0, 8),
        ar_step_executor=_exec_step,
        clock=clock,
        cuda_sync=sync_calls.append,
    )
    assert ctrl.active_session is None
    assert not hasattr(ctrl, "_next_sub_unit_ms_override")

    admitter = _RecordingAdmitter(tpot_slo_ms=101.4, clock=clock)
    assert isinstance(admitter, ArTurnAdmitter)

    sess = PreemptionSession(
        ctrl,
        admitter=admitter,
        policy=SessionPolicy(init_layer_ms=40.0, init_ar_step_ms=51.0),
    )
    with sess:
        assert ctrl.active_session is sess
        ctrl.begin_session_clock()
        ctrl.active_ar_tasks.append(_mk_task("lead", clock(), max_tokens=16, tpot_slo_ms=101.4))

        # Post-Attn sub-unit (`next_unit_ms = 26.0` -> thresh = 51+22+12+26 = 111.0 > 101.4): defers!
        admitter.inbox.append({"cmd_id": "light_sub", "ctx_id": "c_sub", "max_ar_tokens": 4})
        ctrl.admit_due_arrivals(clock(), admit_next_unit_ms=26.0)
        assert admitter.admitted == []
        assert sess.deferred_since_s("light_sub") == pytest.approx(50.0)
        assert sess.has_pending_external_ar() is True

        # Post-MLP sub-unit (`next_unit_ms = 14.0` -> thresh = 51+22+12+14 = 99.0 <= 101.4): admits!
        ctrl.admit_due_arrivals(clock(), admit_next_unit_ms=14.0)
        assert [cid for cid, _, _ in admitter.admitted] == ["light_sub"]
        assert admitter.admitted[0][2] is True  # explicit has_live_ar=True passed!
        assert sess.deferred_since_s("light_sub") is None

        # DiT step completion fires admitter.on_dit_step_done() through attached session.
        ctrl.on_dit_step_complete(clock(), 0.0)
        assert admitter.dit_step_done_count == 1
        ctrl.active_ar_tasks.clear()

    assert ctrl.active_session is None


# ==================== 3. PreemptionSession Zero Dict Mutation, Explicit has_live_ar & ADOPT-7 ====================


def test_preemption_session_never_mutates_caller_cmds_and_tracks_private_deferral_state() -> None:
    """Deferred timestamps live privately in `_DeferredCmdEntry` (never writing `_heavy_defer_since_s`
    into caller command dicts), and `has_live_ar` flips mid-wave explicitly."""
    clock = _FakeClock(10.0)
    ctrl = PreemptionController(
        num_layers=28,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=101.4,
        guard_ms=22.0,
        init_layer_ms=10.5,
        init_ar_step_ms=51.0,
        edf_kernel=PythonEdfKernel(28, 101.4, 22.0, 10.5, 51.0, 8),
        ar_step_executor=lambda t: (t.generated_token_ids.append(1), setattr(t, "finished", True)) and None,
        clock=clock,
    )
    admitter = _RecordingAdmitter(
        tpot_slo_ms=101.4,
        clock=clock,
        admit_cost_ms=30.0,
        tiny_swapped_ctx_ids={"tiny_swapped"},
    )

    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy()) as sess:
        ctrl.begin_session_clock()
        # Same-wave: light text arrives with tiny swapped AR -> t0 gets has_live_ar=False, t1 gets has_live_ar=True
        # so t1 is classified heavy mid-wave and deferred WITHOUT mutating either dict!
        c_light = {"cmd_id": "t0", "ctx_id": "hot_text", "max_ar_tokens": 2}
        c_tiny_sw = {"cmd_id": "t1", "ctx_id": "tiny_swapped", "max_ar_tokens": 2}
        c_heavy = {"cmd_id": "h0", "ctx_id": "img_ctx", "image_paths": ["a.png"], "_slo_budget_ms": 6000.0}
        snap_light, snap_tiny, snap_heavy = deepcopy(c_light), deepcopy(c_tiny_sw), deepcopy(c_heavy)

        admitter.inbox.extend([c_light, c_tiny_sw, c_heavy])
        ctrl.admit_due_arrivals(clock())

        assert [cid for cid, _, _ in admitter.admitted] == ["t0"]
        assert admitter.admitted[0][2] is False
        assert ("t1", True) in admitter.is_heavy_calls
        assert sess.has_deferred_heavy_ar() is True
        # Private deferral timestamps recorded at poll-entry clock (10.0), NOT after 30 ms sibling admit cost!
        assert sess.deferred_since_s("t1") == pytest.approx(10.0)
        assert sess.deferred_since_s("h0") == pytest.approx(10.0)
        # ZERO caller dict mutation!
        assert c_light == snap_light
        assert c_tiny_sw == snap_tiny
        assert c_heavy == snap_heavy
        assert "_heavy_defer_since_s" not in c_heavy
        assert "_heavy_defer_since_s" not in c_tiny_sw

        # At +2.40 s (< 2500 ms cap): h0 stays deferred; at +2.55 s (>= 2500 ms cap): t1/h0 wait-exceeded admits!
        ctrl.admit_due_arrivals(12.40)
        assert len(admitter.admitted) == 1
        ctrl.admit_due_arrivals(12.55)
        assert len(admitter.admitted) == 2
        assert c_heavy == snap_heavy
        assert c_tiny_sw == snap_tiny
        ctrl.active_ar_tasks.clear()
        sess.abort_all()


def test_preemption_session_adopt7_clears_dit_oom_frames_before_drain_and_preserves_deferred() -> None:
    """On enclosing DiT OOM, `PreemptionSession.__exit__` moves un-admitted deferred cmds to `rejected_cmds`
    (never aborting them) and clears exception traceback frames BEFORE calling `drain()`."""
    clock = _FakeClock(10.0)
    dit_act_ref: list[Any] = []
    freed_before_drain: list[bool] = []

    class _DitFrameAct:
        pass

    def _exec_step(task: ArDecodeTask) -> None:
        freed_before_drain.append(bool(dit_act_ref and dit_act_ref[0]() is None))
        task.generated_token_ids.append(1)
        task.finished = True

    ctrl = PreemptionController(
        num_layers=4,
        device="cpu",
        mode="layer_chunk",
        edf_kernel=PythonEdfKernel(4, 101.4, 22.0, 10.5, 51.0, 8),
        ar_step_executor=_exec_step,
        clock=clock,
    )
    admitter = _RecordingAdmitter(clock=clock)
    sess = PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy())

    def _raise_dit_oom() -> None:
        local_dit_act = _DitFrameAct()
        dit_act_ref.append(weakref.ref(local_dit_act))
        raise MemoryError("CUDA out of memory. Tried to allocate 512.00 MiB.")

    c_live = {"cmd_id": "live_1", "ctx_id": "c1", "max_ar_tokens": 1}
    c_def = {"cmd_id": "def_heavy", "ctx_id": "c2", "image_paths": ["x.png"], "max_ar_tokens": 1}
    with pytest.raises(MemoryError):
        with sess:
            admitter.inbox.extend([c_live, c_def])
            ctrl.admit_due_arrivals(clock())
            assert sess.deferred_since_s("def_heavy") == pytest.approx(10.0)
            _raise_dit_oom()

    assert freed_before_drain == [True]
    assert admitter.completed == ["live_1"]
    assert admitter.aborted_cmds == []
    assert [c["cmd_id"] for c in sess.rejected_cmds] == ["def_heavy"]
    assert "_heavy_defer_since_s" not in c_def


# ==================== 4. DitSloBudgetTracker (Guard-5, 3-Zone Burst, InternVL-U Waves) ====================


def test_dit_slo_budget_tracker_guard5_live_slack_and_internvlu_waves() -> None:
    """`DitSloBudgetTracker` owns Guard-5 thresholds, overrun floor, signed live slack (3-zone burst),
    and InternVL-U wave eligibility without duplicating formulas across adapters."""
    clock = _FakeClock(100.0)
    tracker = DitSloBudgetTracker.from_dit_cmd(
        {"dit_slo_intact": True, "dit_slo_slack_ms": 500.0, "est_dit_ms": 19000.0, "dit_steps": 20},
        guard_enabled=True,
        hw_key=(1024, 1024),
        clock=clock,
    )
    assert tracker.dit_slo_intact is True
    assert tracker.can_poll() is True
    assert tracker.can_admit_for_dit_slo(
        {"max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 2800.0},
        is_heavy=False,
    ) is True

    # Late in 1024px DiT (17/20 steps @ 950 ms -> rem = 2850 ms):
    steps_17 = [950.0] * 17
    assert tracker.remaining_wall_ms(step_times_ms=steps_17) == pytest.approx(2850.0)
    assert tracker.can_admit_for_dit_slo(
        {"max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 2800.0},
        is_heavy=False,
        step_times_ms=steps_17,
    ) is True  # max_defer = 1400 < 2850
    assert tracker.can_admit_for_dit_slo(
        {"max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 6000.0},
        is_heavy=False,
        step_times_ms=steps_17,
    ) is False  # max_defer = 3000 >= 2850

    # Final step completed (20/20 -> rem = 0 <= 125): polling closes!
    assert tracker.can_poll(step_times_ms=[950.0] * 20) is False

    # Step-0 overrun (est_dit_ms=50, elapsed=60 ms, 20 steps remaining) -> floor > 5000 ms!
    tr_over = DitSloBudgetTracker.from_dit_cmd(
        {"dit_slo_intact": True, "dit_slo_slack_ms": 500.0, "est_dit_ms": 50.0, "dit_steps": 20},
        guard_enabled=True,
        hw_key=(1024, 1024),
        clock=clock,
    )
    clock.advance_ms(60.0)
    assert tr_over.remaining_wall_ms() >= 5001.0
    assert tr_over.can_admit_for_dit_slo(
        {"max_ar_tokens": 32, "_slo_intact": False, "_slo_budget_ms": 6000.0},
        is_heavy=False,
    ) is True

    # Guard=OFF with signed live_dit_slack_ms drives 3-zone burst through PreemptionSession!
    tr_off = DitSloBudgetTracker.from_dit_cmd(
        {"dit_steps": 20, "live_dit_slack_ms": -12500.0},
        guard_enabled=False,
        hw_key=(1024, 1024),
        clock=clock,
    )
    assert tr_off.dit_slo_intact is False
    assert tr_off.live_remaining_slack_ms(ar_compute_total_ms=250.0) == pytest.approx(-12750.0)

    # InternVL-U wave eligibility (est_wave_ms=2400 -> generous_aged=4800)
    tr_iv = DitSloBudgetTracker.from_dit_cmd(
        {"dit_slo_intact": True, "dit_slo_slack_ms": 5000.0},
        guard_enabled=True,
        clock=clock,
        est_wave_ms=2400.0,
    )
    assert tr_iv.can_preempt_wave(preempt_yield_ms=0.0) is True
    assert tr_iv.can_preempt_wave(preempt_yield_ms=2700.0) is False
    # Feasible wave (within budget) eligible at rem=2500 >= 2400
    assert tr_iv.wave_eligible(
        [{"_slo_budget_ms": 500.0, "_enqueue_time_s": clock() - 0.1, "_slo_intact": True}],
        now_s=clock(),
        preempt_yield_ms=2500.0,
    ) is True
    # Aged intact wave (past budget) requires rem >= 4800
    assert tr_iv.wave_eligible(
        [{"_slo_budget_ms": 500.0, "_enqueue_time_s": clock() - 1.0, "_slo_intact": True}],
        now_s=clock(),
        preempt_yield_ms=100.0,
    ) is True  # rem = 4900 >= 4800
    assert tr_iv.wave_eligible(
        [{"_slo_budget_ms": 500.0, "_enqueue_time_s": clock() - 1.0, "_slo_intact": True}],
        now_s=clock(),
        preempt_yield_ms=300.0,
    ) is False  # rem = 4700 < 4800
    # Aged non-intact wave rejected even with generous slack
    assert tr_iv.wave_eligible(
        [{"_slo_budget_ms": 500.0, "_enqueue_time_s": clock() - 1.0, "_slo_intact": False}],
        now_s=clock(),
        preempt_yield_ms=0.0,
    ) is False


def test_admitter_gate_precedes_dit_slo_budget_unconditionally() -> None:
    """Strict admitter gate (e.g. VMM headroom) must reject BEFORE `DitSloBudgetTracker` allows admission."""
    clock = _FakeClock(10.0)
    ctrl = PreemptionController(
        num_layers=8,
        device="cpu",
        mode="layer_chunk",
        edf_kernel=PythonEdfKernel(8, 101.4, 22.0, 40.0, 51.0, 8),
        clock=clock,
    )
    admitter = _RecordingAdmitter(clock=clock, reject_ids={"ar_vmm"})
    tracker = DitSloBudgetTracker.from_dit_cmd(
        {"dit_slo_intact": True, "dit_slo_slack_ms": 500.0, "est_dit_ms": 19000.0, "dit_steps": 20},
        guard_enabled=True,
        hw_key=(1024, 1024),
        clock=clock,
    )
    with PreemptionSession(
        ctrl,
        admitter=admitter,
        policy=SessionPolicy(dit_budget=tracker, enforce_admit_gate_on_drain=True),
    ) as sess:
        assert sess.can_admit({"cmd_id": "ar_vmm", "max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 250.0}) is False
        assert sess.can_admit({"cmd_id": "ar_ok", "max_ar_tokens": 32, "_slo_intact": True, "_slo_budget_ms": 250.0}) is True


# ==================== 5. Folded CFG-Branch Preemption & Zero-Copy Cache Split ====================


def test_split_merged_naive_cache_and_cfg_branch_preempt_scope_equivalence() -> None:
    """`split_merged_naive_cache` and `BagelExecutionInterceptor.cfg_branch_preempt_scope` match grouped
    3-way CFG execution bit-for-bit across `grouped_layer`, `cfg_branch`, and `cfg_branch_sublayer`."""
    torch = pytest.importorskip("torch")

    # 1. `split_merged_naive_cache` handles None, nb=1, unequal/zero branch lengths, and SharedPrefixCache layout.
    assert split_merged_naive_cache(None, num_branches=3, num_layers=2) == [None, None, None]
    merged = SimpleNamespace(
        key_cache={0: torch.arange(6 * 4, dtype=torch.float32).reshape(6, 1, 4), 1: torch.arange(6 * 4, dtype=torch.float32).reshape(6, 1, 4)},
        value_cache={0: torch.arange(6 * 4, dtype=torch.float32).reshape(6, 1, 4) + 100.0, 1: torch.arange(6 * 4, dtype=torch.float32).reshape(6, 1, 4) + 100.0},
        key_values_lens=[4, 0, 2],
    )
    parts = split_merged_naive_cache(merged, num_branches=3, num_layers=2)
    assert len(parts) == 3
    assert parts[0].key_values_lens == [4] and tuple(parts[0].key_cache[0].shape) == (4, 1, 4)
    assert parts[1].key_values_lens == [0] and parts[1].key_cache[0] is None
    assert parts[2].key_values_lens == [2] and tuple(parts[2].key_cache[0].shape) == (2, 1, 4)
    assert torch.equal(parts[2].key_cache[0], merged.key_cache[0][4:6])

    # SharedPrefixCache-like layout
    k_pref = torch.ones((3, 1, 4), dtype=torch.float32)
    v_pref = torch.full((3, 1, 4), 2.0, dtype=torch.float32)
    sp = SimpleNamespace(
        shared_prefix_k={0: k_pref},
        shared_prefix_v={0: v_pref},
        shared_branch_ids=(0, 2),
        branch_suffix_k={0: {0: torch.full((2, 1, 4), 3.0)}, 1: {0: torch.full((1, 1, 4), 4.0)}, 2: {0: None}},
        branch_suffix_v={0: {0: torch.full((2, 1, 4), 5.0)}, 1: {0: torch.full((1, 1, 4), 6.0)}, 2: {0: None}},
    )
    sp_parts = split_merged_naive_cache(sp, num_branches=3, num_layers=1)
    assert sp_parts[0].key_values_lens == [5]
    assert sp_parts[1].key_values_lens == [1]
    assert sp_parts[2].key_values_lens == [3]

    # 2. Bit-exact `cfg_branch_preempt_scope` across grouped_layer, cfg_branch, and cfg_branch_sublayer.
    class _FakeSelfAttn:
        def __call__(self, *, packed_query_sequence: Any, query_lens: Any, past_key_values: Any, **_: Any) -> tuple[Any, Any]:
            # Per-branch independent scaling using branch's KV mean so cache splitting is verified too!
            if past_key_values is None:
                return packed_query_sequence * 0.5, past_key_values
            ql = [int(x) for x in query_lens.tolist()]
            outs = []
            off = 0
            kv_lens = list(getattr(past_key_values, "key_values_lens", [0] * len(ql)))
            k0 = past_key_values.key_cache[0]
            k_off = 0
            for bi, ln in enumerate(ql):
                seg = packed_query_sequence[off : off + ln]
                off += ln
                kln = int(kv_lens[bi])
                if kln > 0 and k0 is not None:
                    bias = k0[k_off : k_off + kln].mean() * 0.01
                    k_off += kln
                else:
                    bias = 0.0
                outs.append(seg * 0.5 + bias)
            return torch.cat(outs, dim=0), past_key_values

    class _FakeMoTLayer:
        def __init__(self) -> None:
            self.self_attn = _FakeSelfAttn()

        def input_layernorm(self, h: Any, _ti: Any, _vi: Any) -> Any:
            return h + 0.25

        def post_attention_layernorm(self, h: Any, _ti: Any, _vi: Any) -> Any:
            return h * 1.5

        def mlp(self, x: Any) -> Any:
            return x + 0.1

        def mlp_moe_gen(self, x: Any) -> Any:
            return x - 0.3

        def __call__(
            self,
            *,
            hidden_states: Any,
            query_lens: Any,
            packed_query_position_embeddings: Any,
            past_key_values: Any,
            update_past_key_values: bool,
            is_causal: bool,
            mode: str = "gen",
            packed_vae_token_indexes: Any = None,
            packed_text_indexes: Any = None,
            **_: Any,
        ) -> tuple[Any, Any]:
            normed = self.input_layernorm(hidden_states, packed_text_indexes, packed_vae_token_indexes)
            attn_out, pkv = self.self_attn(
                packed_query_sequence=normed,
                query_lens=query_lens,
                packed_query_position_embeddings=packed_query_position_embeddings,
                past_key_values=past_key_values,
                update_past_key_values=update_past_key_values,
                is_causal=is_causal,
                mode=mode,
            )
            h1 = hidden_states + attn_out
            pn = self.post_attention_layernorm(h1, packed_text_indexes, packed_vae_token_indexes)
            out = torch.zeros_like(h1)
            out[packed_text_indexes] = self.mlp(pn[packed_text_indexes])
            out[packed_vae_token_indexes] = self.mlp_moe_gen(pn[packed_vae_token_indexes])
            return h1 + out, pkv

    lm = SimpleNamespace(
        use_moe=True,
        layers=[_FakeMoTLayer(), _FakeMoTLayer()],
        norm=lambda x, _ti, _vi: x * 2.0,
        forward=lambda **kw: SimpleNamespace(packed_query_sequence=kw["packed_query_sequence"], past_key_values=kw.get("past_key_values")),
    )
    pipe = SimpleNamespace(
        device="cpu",
        bagel=SimpleNamespace(language_model=SimpleNamespace(model=lm, lm_head=lambda x: x), forward=lambda *a, **k: None),
    )
    ic = BagelExecutionInterceptor.for_pipeline(pipe)

    # 3 CFG branches, each 6 tokens (2 text + 4 vae) -> 18 tokens total
    x0 = torch.linspace(-1.0, 1.0, steps=18 * 4, dtype=torch.float32).reshape(18, 4)
    qlens = torch.tensor([6, 6, 6], dtype=torch.long)
    txt_idx = torch.tensor([0, 1, 6, 7, 12, 13], dtype=torch.long)
    vae_idx = torch.tensor([2, 3, 4, 5, 8, 9, 10, 11, 14, 15, 16, 17], dtype=torch.long)
    call_args = dict(
        packed_query_sequence=x0,
        query_lens=qlens,
        past_key_values=merged,
        update_past_key_values=False,
        is_causal=False,
        mode="gen",
        packed_vae_token_indexes=vae_idx,
        packed_text_indexes=txt_idx,
    )

    outputs: dict[str, Any] = {}
    boundaries: dict[str, list[QuantumBoundaryInfo]] = {}
    step_done: dict[str, list[int]] = {}
    for gran in ("grouped_layer", "cfg_branch", "cfg_branch_sublayer"):
        b_log: list[QuantumBoundaryInfo] = []
        s_log: list[int] = []
        with ic.cfg_branch_preempt_scope(b_log.append, granularity=gran, on_step_complete=s_log.append):
            out = lm.forward(**call_args)
        outputs[gran] = out.packed_query_sequence
        boundaries[gran] = b_log
        step_done[gran] = s_log

    assert len(boundaries["grouped_layer"]) == 2
    assert len(boundaries["cfg_branch"]) == 6
    assert len(boundaries["cfg_branch_sublayer"]) == 12
    assert boundaries["cfg_branch"][0].branch_name == "main"
    assert boundaries["cfg_branch"][-1].is_step_end is True
    assert [b.sub_block for b in boundaries["cfg_branch_sublayer"][:2]] == ["attn", "mlp"]
    assert boundaries["cfg_branch_sublayer"][-1].next_sub_block == "step_end"
    assert step_done == {"grouped_layer": [0], "cfg_branch": [0], "cfg_branch_sublayer": [0]}

    assert torch.allclose(outputs["grouped_layer"], outputs["cfg_branch"], atol=1e-6)
    assert torch.allclose(outputs["grouped_layer"], outputs["cfg_branch_sublayer"], atol=1e-6)
    assert ic._cfg_branch_granularity is None
    ic.uninstall()


# ==================== 6. Relocated Bench Probe Driver & Deleted Worker Module ====================


def test_worker_cg_cfg_branch_preempt_deleted_and_bench_driver_torch_free() -> None:
    """`worker/cg_cfg_branch_preempt.py` is deleted and `bench/cg_preempt_probe_driver.py`
    has zero top-level `torch` imports."""
    assert not (REPO_ROOT / "python" / "morphserve" / "worker" / "cg_cfg_branch_preempt.py").exists()

    driver_path = REPO_ROOT / "python" / "morphserve" / "bench" / "cg_preempt_probe_driver.py"
    assert driver_path.is_file()
    tree = ast.parse(driver_path.read_text(encoding="utf-8"), filename=str(driver_path))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (alias.name == "torch" or alias.name.startswith("torch.")), "top-level torch import forbidden"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not (mod == "torch" or mod.startswith("torch.")), "top-level torch import forbidden"

    from morphserve.bench.cg_preempt_probe_driver import (
        CgArTask,
        CgPreemptionDriver,
        GranularityFeasibility,
        evaluate_cfg_branch_feasibility_matrix,
        hook_bagel_cfg_branch_preemption,
        summarize_samples_ms,
    )

    assert CgArTask is not None and CgPreemptionDriver is not None and GranularityFeasibility is not None
    assert callable(hook_bagel_cfg_branch_preemption)
    stats = summarize_samples_ms([10.0, 20.0, 30.0])
    assert stats["num_samples"] == 3 and stats["p50_ms"] == pytest.approx(20.0)

    mat = evaluate_cfg_branch_feasibility_matrix(
        t0_cg_b1_ms=14.31,
        t0_cg_b2_ms=14.90,
        t_grouped_layer_ms=41.0,
        t_cfg_branch_ms=13.5,
        t_sublayer_max_ms=8.9,
    )
    assert mat["by_granularity"]["grouped_layer"]["strict_2x_cg_b1"]["feasible"] is False
    assert mat["by_granularity"]["cfg_branch_sublayer"]["strict_2x_cg_b1"]["feasible"] is True


def test_preemption_session_oom_exit_routes_cache_release_via_coordinator_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`PreemptionSession.__exit__` on OOM must invoke `release_cache_fn` or
    `admitter.release_cache_on_oom()` strictly after `gc.collect()` and before `drain()`,
    without calling bare `torch.cuda.empty_cache()` when a coordinator hook is provided."""
    import gc
    from morphserve.vmm import FakeGpuDeviceProbe, HbmBudgetCoordinator

    clock = _FakeClock()
    events: list[str] = []

    class _OomHookAdmitter(_RecordingAdmitter):
        def release_cache_on_oom(self) -> bool:
            events.append("admitter_release_cache")
            return True

    def _step_exec(task: ArDecodeTask) -> None:
        events.append("drain_step")
        task.generated_token_ids.append(7)
        task.finished = True

    orig_gc_collect = gc.collect

    def _tracked_gc_collect(*args: Any, **kwargs: Any) -> int:
        events.append("gc_collect")
        return orig_gc_collect(*args, **kwargs)

    monkeypatch.setattr(gc, "collect", _tracked_gc_collect)

    # Guard against bare torch.cuda.empty_cache() when hook is provided
    try:
        import torch

        bare_calls: list[int] = []
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: bare_calls.append(1))
    except ImportError:
        bare_calls = []

    # Case 1: explicit `release_cache_fn` routed to `HbmBudgetCoordinator.release_torch_cache`
    probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=10_000.0, allocated_mib=10_000.0, reserved_mib=11_000.0, is_cuda=True)
    coord = HbmBudgetCoordinator(probe=probe)
    ctrl1 = PreemptionController(num_layers=4, mode="layer_chunk", ar_step_executor=_step_exec, clock=clock)
    adm1 = _RecordingAdmitter(clock=clock)
    adm1.inbox.append({"cmd_id": "r1", "ctx_id": "c1", "max_ar_tokens": 1})
    ps1 = PreemptionSession(
        ctrl1,
        admitter=adm1,
        release_cache_fn=lambda: (
            events.append("coordinator_release_cache"),
            coord.release_torch_cache("preempt_session_oom", allow_inside_pool=True),
        ),
    )
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        with ps1:
            ctrl1.admit_due_arrivals(clock())
            assert len(ctrl1.active_ar_tasks) == 1
            raise RuntimeError("CUDA out of memory")

    assert "gc_collect" in events and "coordinator_release_cache" in events and "drain_step" in events
    assert events.index("gc_collect") < events.index("coordinator_release_cache") < events.index("drain_step")
    assert probe.empty_cache_calls == 1
    assert coord.allocator.empty_cache_calls_by_reason.get("preempt_session_oom") == 1
    assert bare_calls == []

    # Case 2: `BaseArTurnAdmitter.release_cache_on_oom()` hook
    events.clear()
    ctrl2 = PreemptionController(num_layers=4, mode="layer_chunk", ar_step_executor=_step_exec, clock=clock)
    adm2 = _OomHookAdmitter(clock=clock)
    adm2.inbox.append({"cmd_id": "r2", "ctx_id": "c2", "max_ar_tokens": 1})
    ps2 = PreemptionSession(ctrl2, admitter=adm2)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        with ps2:
            ctrl2.admit_due_arrivals(clock())
            raise RuntimeError("CUDA out of memory")

    assert events.index("gc_collect") < events.index("admitter_release_cache") < events.index("drain_step")
    assert bare_calls == []


def test_step0_calibration_admits_due_ar_arrivals_without_contaminating_layer_times() -> None:
    """Step-0 calibration must admit & service due external AR arrivals on every layer without
    contaminating calibrated `layer_times_ms` with yield duration."""
    clock = _FakeClock(100.0)
    served: list[str] = []

    def _step_exec(task: ArDecodeTask) -> None:
        served.append(task.req_id)
        # Simulate a 50 ms AR decode step during the Step-0 yield!
        clock.advance_ms(50.0)
        task.generated_token_ids.append(1)
        task.last_step_time_s = clock()
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    ctrl = PreemptionController(
        num_layers=4,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=101.4,
        guard_ms=12.0,
        init_layer_ms=10.5,
        init_ar_step_ms=51.0,
        edf_kernel=PythonEdfKernel(4, 101.4, 12.0, 10.5, 51.0, 8),
        ar_step_executor=_step_exec,
        clock=clock,
    )
    admitter = _RecordingAdmitter(tpot_slo_ms=60.0, clock=clock)
    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy(preserve_layer_calibration=False)):
        ctrl.begin_session_clock()
        assert ctrl.layer_calibrated is False

        # Layer 0: no arrivals yet (10 ms layer)
        t0 = clock()
        clock.advance_ms(10.0)
        ctrl.on_gen_layer_complete(0, 4, t0, num_branches=3)
        assert ctrl.layer_times_ms == pytest.approx([10.0])

        # Layer 1: external AR arrives during Layer 1 with tight deadline -> MUST be admitted & yielded in Step 0!
        admitter.inbox.append({"cmd_id": "step0_ar", "ctx_id": "c0", "max_ar_tokens": 1, "tpot_slo_ms": 60.0})
        t1 = clock()
        clock.advance_ms(11.0)
        ctrl.on_gen_layer_complete(1, 4, t1, num_branches=3)
        assert [cid for cid, _, _ in admitter.admitted] == ["step0_ar"]
        assert served == ["step0_ar"]
        assert admitter.completed == ["step0_ar"]
        # Layer 1 timing must remain exact 11.0 ms (uncontaminated by the 50 ms AR decode yield)!
        assert ctrl.layer_times_ms == pytest.approx([10.0, 11.0])

        # Layer 2 & 3 finish calibration cleanly with uncontaminated durations.
        t2 = clock()
        clock.advance_ms(10.5)
        ctrl.on_gen_layer_complete(2, 4, t2, num_branches=3)
        t3 = clock()
        clock.advance_ms(10.5)
        ctrl.on_gen_layer_complete(3, 4, t3, num_branches=3)
        assert ctrl.layer_calibrated is True
        assert ctrl.layer_times_ms == pytest.approx([10.0, 11.0, 10.5, 10.5])


def test_cross_resolution_ema_isolation_512_vs_1024() -> None:
    """512px and 1024px layer EMAs must stay isolated across sessions (explicit buckets & fallback prior change)."""
    clock = _FakeClock(200.0)
    ctrl = PreemptionController(
        num_layers=28,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=101.4,
        guard_ms=12.0,
        init_layer_ms=10.5,
        init_ar_step_ms=51.0,
        edf_kernel=PythonEdfKernel(28, 101.4, 12.0, 10.5, 51.0, 8),
        clock=clock,
    )

    # 1. Calibrate 512px bucket (CFG=10.5 ms, non-CFG=3.5 ms)
    with PreemptionSession(
        ctrl,
        policy=SessionPolicy(init_layer_ms=10.5, preserve_layer_calibration=False, resolution_bucket=512),
    ):
        for _ in range(10):
            ctrl._record_layer_obs(10.5, num_branches=3)
            ctrl._record_layer_obs(3.5, num_branches=1)
        assert ctrl._active_layer_ema_ms(3) == pytest.approx(10.5, abs=0.2)
        assert ctrl._active_layer_ema_ms(1) == pytest.approx(3.5, abs=0.2)

    # 2. Calibrate 1024px bucket (CFG=40.0 ms, non-CFG=13.5 ms) — must NOT overwrite 512px bucket!
    with PreemptionSession(
        ctrl,
        policy=SessionPolicy(init_layer_ms=40.0, preserve_layer_calibration=False, resolution_bucket=1024),
    ):
        for _ in range(10):
            ctrl._record_layer_obs(40.0, num_branches=3)
            ctrl._record_layer_obs(13.5, num_branches=1)
        assert ctrl._active_layer_ema_ms(3) == pytest.approx(40.0, abs=0.2)
        assert ctrl._active_layer_ema_ms(1) == pytest.approx(13.5, abs=0.2)

    # 3. Return to 512px with `preserve_layer_calibration=True` -> restores 512px (10.5 / 3.5), zero 1024px bleed!
    with PreemptionSession(
        ctrl,
        policy=SessionPolicy(init_layer_ms=10.5, preserve_layer_calibration=True, resolution_bucket=512),
    ):
        ctrl._primary_branches = 3
        assert ctrl._active_layer_ema_ms(3) == pytest.approx(10.5, abs=0.2)
        assert ctrl._active_layer_ema_ms(1) == pytest.approx(3.5, abs=0.2)

    # 4. Return to 1024px with `preserve_layer_calibration=True` -> restores 1024px (40.0 / 13.5), zero 512px bleed!
    with PreemptionSession(
        ctrl,
        policy=SessionPolicy(init_layer_ms=40.0, preserve_layer_calibration=True, resolution_bucket=1024),
    ):
        ctrl._primary_branches = 3
        assert ctrl._active_layer_ema_ms(3) == pytest.approx(40.0, abs=0.2)
        assert ctrl._active_layer_ema_ms(1) == pytest.approx(13.5, abs=0.2)

    # 5. Legacy caller omitting `resolution_bucket` (bucket 0) switching 40 ms -> 10.5 ms with `preserve_layer_calibration=True`:
    ctrl_legacy = PreemptionController(
        num_layers=28,
        device="cpu",
        mode="layer_chunk",
        init_layer_ms=40.0,
        edf_kernel=PythonEdfKernel(28, 101.4, 12.0, 40.0, 51.0, 8),
        clock=clock,
    )
    for _ in range(8):
        ctrl_legacy._record_layer_obs(40.0, num_branches=3)
        ctrl_legacy._record_layer_obs(13.5, num_branches=1)
    ctrl_legacy.reset_telemetry(preserve_layer_calibration=True, init_layer_ms=10.5)
    ctrl_legacy._primary_branches = 3
    assert ctrl_legacy.ema_layer_ms == pytest.approx(10.5)
    # Stale 13.5 ms 1024px non-CFG entry must be cleared, NOT returned for 512px!
    assert ctrl_legacy._active_layer_ema_ms(1) == pytest.approx(3.5)


def test_async_dit_step_times_uses_cuda_events_not_enqueue_wall_time() -> None:
    """Async fast-path `on_dit_step_complete` must NOT corrupt `step_times_ms` with ~1 ms CPU enqueue time."""
    clock = _FakeClock(300.0)

    class _AsyncStepEv:
        def __init__(self, *, elapsed_ms: float = 0.0, ready: bool = False) -> None:
            self.elapsed_ms = elapsed_ms
            self.ready = ready

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.ready = True

        def elapsed_time(self, _other: Any) -> float:
            return self.elapsed_ms

    ev_s2 = _AsyncStepEv(elapsed_ms=942.5, ready=True)
    ev_e2 = _AsyncStepEv(ready=False)
    ev_s3 = _AsyncStepEv(elapsed_ms=938.0, ready=True)
    ev_e3 = _AsyncStepEv(ready=True)
    ev_iter = iter([ev_s2, ev_e2, ev_s3, ev_e3])

    ctrl = PreemptionController(
        num_layers=4,
        device="cpu",
        mode="layer_chunk",
        edf_kernel=PythonEdfKernel(4, 101.4, 12.0, 10.5, 51.0, 8),
        clock=clock,
        cuda_event_factory=lambda _dev: next(ev_iter, None),
    )
    ctrl.step_times_ms.extend([950.0, 945.0])  # First 2 steps already synced

    # Step 2 async launch takes only 1.2 ms on CPU while GPU event `ev_e2` is still in flight.
    ctrl.on_dit_step_start()
    t_s2 = clock()
    clock.advance_ms(1.2)
    ctrl.on_dit_step_complete(step_start_s=t_s2, ar_compute_before_ms=0.0)
    assert len(ctrl.step_times_ms) == 3
    # Provisional estimate holds prior GPU step duration (~945 ms), NEVER 1.2 ms CPU enqueue time!
    assert ctrl.step_times_ms[2] == pytest.approx(945.0)

    # Once GPU completes Step 2, Step 3 start harvests exact 942.5 ms for Step 2!
    ev_e2.ready = True
    ctrl.on_dit_step_start()
    assert ctrl.step_times_ms[2] == pytest.approx(942.5)
    t_s3 = clock()
    clock.advance_ms(1.0)
    ctrl.on_dit_step_complete(step_start_s=t_s3, ar_compute_before_ms=0.0)
    assert ctrl.step_times_ms[3] == pytest.approx(938.0)


def test_execute_packed_ar_oom_retry_falls_back_when_set_fast_ar_mode_ooms() -> None:
    """`VmmOutOfMemoryError` inside `set_fast_ar_mode` during OOM retry must fall back to slow-path append."""
    from morphserve.worker.preemptive_scheduler import _is_oom_err

    assert _is_oom_err(RuntimeError("CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate")) is True
    assert _is_oom_err(RuntimeError("CUDNN_STATUS_ALLOC_FAILED")) is True

    class _FlakyFastArCache:
        def __init__(self) -> None:
            self.num_layers = 1
            self.key_cache = {0: None}
            self.value_cache = {0: None}
            self.fast_ar_calls = 0
            self.invalidated = 0

        def set_fast_ar_mode(self, enabled: bool, reserve_tokens: int = 128) -> None:
            del reserve_tokens
            if enabled:
                self.fast_ar_calls += 1
                raise VmmOutOfMemoryError("TriPool OOM reserving fast AR slab")

        def invalidate_fast_ar(self) -> None:
            self.invalidated += 1

    lm_model = SimpleNamespace(layers=[SimpleNamespace()], forward=lambda **kw: None)
    pipe = SimpleNamespace(
        device="cpu",
        bagel=SimpleNamespace(language_model=SimpleNamespace(model=lm_model, lm_head=lambda x: x), forward=lambda *a, **k: None),
    )
    ic = BagelExecutionInterceptor.for_pipeline(pipe)
    attempts = [0]

    def _oom_once(toks: Any, pos: Any, caches: Any) -> tuple[list[int], list[Any]]:
        attempts[0] += 1
        if attempts[0] == 1:
            raise VmmOutOfMemoryError("initial batch OOM")
        return [11 for _ in toks], list(caches)

    orig_fwd = ic.forward_ar_step_batch
    ic.forward_ar_step_batch = _oom_once  # type: ignore[method-assign]
    try:
        ctrl = PreemptionController(
            num_layers=1,
            device="cpu",
            mode="layer_chunk",
            edf_kernel=PythonEdfKernel(1, 101.4, 12.0, 10.5, 51.0, 8),
            pipeline=pipe,
            cuda_event_factory=lambda _dev: None,
        )
        ctrl.on_oom_reclaim = lambda _tasks: 1
        cache = _FlakyFastArCache()
        task = ArDecodeTask(
            req_id="ar_retry",
            kv_cache=cache,
            curr_tokens=5,
            pos_ids=0,
            max_tokens=3,
            end_token_id=None,
            tpot_slo_ms=101.4,
            generated_token_ids=[1],
        )
        served = ctrl._execute_packed_ar_tasks([task], sync_gpu=False)
        assert served == 1
        assert attempts[0] == 2
        assert cache.fast_ar_calls == 1
        assert cache.invalidated == 1
        assert task.generated_token_ids == [1, 5]
    finally:
        ic.forward_ar_step_batch = orig_fwd  # type: ignore[method-assign]
        ic.uninstall()


def test_preemption_session_drain_flushes_deferred_after_stop_polling() -> None:
    """Calling `drain()` after `stop_polling()` must flush already-`_deferred` commands without polling new ones."""
    clock = _FakeClock(400.0)

    def _step_exec(task: ArDecodeTask) -> None:
        task.generated_token_ids.append(1)
        task.last_step_time_s = clock()
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    ctrl = PreemptionController(
        num_layers=4,
        device="cpu",
        mode="layer_chunk",
        edf_kernel=PythonEdfKernel(4, 101.4, 12.0, 10.5, 51.0, 8),
        ar_step_executor=_step_exec,
        clock=clock,
    )
    admitter = _RecordingAdmitter(clock=clock)
    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy()) as sess:
        ctrl.begin_session_clock()
        admitter.inbox.extend(
            [
                {"cmd_id": "live_0", "ctx_id": "c0", "max_ar_tokens": 1},
                {"cmd_id": "def_heavy", "ctx_id": "c1", "image_paths": ["x.png"], "max_ar_tokens": 1},
            ]
        )
        ctrl.admit_due_arrivals(clock())
        assert [cid for cid, _, _ in admitter.admitted] == ["live_0"]
        assert sess.deferred_cmd_ids == ["def_heavy"]

        # Stop polling for NEW arrivals, enqueue a late command, and drain!
        sess.stop_polling()
        admitter.inbox.append({"cmd_id": "late_unpolled", "ctx_id": "c2", "max_ar_tokens": 1})
        sess.drain(stop_polling_after=True)

        assert [cid for cid, _, _ in admitter.admitted] == ["live_0", "def_heavy"]
        assert admitter.completed == ["live_0", "def_heavy"]
        assert sess.deferred_cmd_ids == []
        # Late command arriving after `stop_polling()` was NEVER polled!
        assert [c["cmd_id"] for c in admitter.inbox] == ["late_unpolled"]


