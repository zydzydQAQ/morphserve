"""Interface tests for zero-knob `PreemptionController` backed by C++17 RFC 6298 `EdfScheduler`."""

from __future__ import annotations

import time
import pytest

from crossfade.config import PreemptConfig
from crossfade.runtime.preempt import SEG_ATTN, SEG_LAYER, SEG_MLP, ArDecodeTask, PreemptionController


def test_first_sample_init_token_norm_and_rfc6298_guard_convergence() -> None:
    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4))
    try:
        # Zero hardcoded priors before first observation.
        diag0 = ctrl.diagnostics()
        assert not diag0["seg_init"][SEG_LAYER]
        assert not diag0["ar_a_init"]
        assert ctrl.guard_ms(SEG_LAYER) == 0.0
        assert ctrl.predicted_segment_ms(SEG_LAYER, 1024) == 0.0

        # First sample initializes directly; unseen 640^2 / 768^2 / 1024^2 scale linearly with tokens.
        assert ctrl.record_segment_ms(SEG_LAYER, 10.0, 1024) == pytest.approx(10.0)
        assert ctrl.predicted_segment_ms(SEG_LAYER, 1600) == pytest.approx(15.625)  # 640^2
        assert ctrl.predicted_segment_ms(SEG_LAYER, 2304) == pytest.approx(22.5)    # 768^2
        assert ctrl.predicted_segment_ms(SEG_LAYER, 4096) == pytest.approx(40.0)    # 1024^2

        # Separate Attn / MLP sublayer coefficients.
        assert ctrl.record_segment_ms(SEG_ATTN, 3.5, 1024) == pytest.approx(3.5)
        assert ctrl.record_segment_ms(SEG_MLP, 6.5, 1024) == pytest.approx(6.5)
        assert ctrl.predicted_segment_ms(SEG_MLP, 4096) == pytest.approx(26.0)

        # Jitter drives RFC 6298 guard (K=4, beta=1/4) up automatically; clean samples decay it back down.
        for i in range(12):
            ctrl.record_segment_ms(SEG_LAYER, 12.0 if i % 2 == 0 else 8.0, 1024)
        noisy_guard = ctrl.guard_ms(SEG_LAYER)
        assert noisy_guard > 4.0
        for _ in range(32):
            ctrl.record_segment_ms(SEG_LAYER, 10.0, 1024)
        calm_guard = ctrl.guard_ms(SEG_LAYER)
        assert calm_guard < noisy_guard * 0.25
    finally:
        ctrl.close()


def test_deadline_precedence_coalescing_phase_lock_leader_safety_and_analytical_bmax() -> None:
    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4))
    try:
        ctrl.record_ar_batch_ms(50.0, 1)
        ctrl.record_ar_batch_ms(62.0, 4)  # a=50, b=4 -> B_slo = 1 + floor(51.4 / 4) = 13
        assert ctrl.analytical_max_batch() == 13
        assert ctrl.analytical_max_batch(hbm_batch_cap=6) == 6
        assert ctrl.analytical_max_batch(override_tpot_slo_ms=500.0) == 16  # BI-Triton kernel cap

        # Anti-phase same-SLO tasks across [0, D_ar] all coalesce into the leader's batch (full phase lock).
        now_s = 100.0
        t_lead = ArDecodeTask("r0", "c0", max_tokens=4, tpot_slo_ms=101.4, prepared=True, last_step_s=now_s - 0.0414)
        t_anti = ArDecodeTask("r1", "c1", max_tokens=4, tpot_slo_ms=101.4, prepared=True, last_step_s=now_s - 0.005)
        t_loose = ArDecodeTask("r2", "c2", max_tokens=4, tpot_slo_ms=300.0, prepared=True, last_step_s=now_s)
        due = ctrl.select_due_indices(now_s, [t_lead, t_anti, t_loose])
        assert due == [0, 1]

        # Leader-safety invariant: solo-feasible leader (51 ms slack >= 50 ms) rejects follower pushing batch to 54 ms.
        t_tight = ArDecodeTask("rt", "ct", max_tokens=4, tpot_slo_ms=101.4, prepared=True, last_step_s=now_s - 0.0504)
        due_tight = ctrl.select_due_indices(now_s, [t_tight, t_anti])
        assert due_tight == [0]

        # Hard batch cap = 1 cleanly disables coalescing (-Coalesce ablation).
        no_coal = PreemptionController(
            PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4, max_ar_batch_size=1)
        )
        try:
            no_coal.record_ar_batch_ms(50.0, 1)
            assert no_coal.analytical_max_batch() == 1
            assert no_coal.select_due_indices(now_s, [t_lead, t_anti]) == [0]
        finally:
            no_coal.close()
    finally:
        ctrl.close()


def test_latest_safe_boundary_yield_at_post_attn_and_post_layer() -> None:
    ctrl = PreemptionController(
        PreemptConfig(mode="layer_chunk", tpot_slo_ms=90.0),
        has_sublayer_boundaries=True,
    )
    try:
        # 1024^2: Attn=14 ms, MLP=26 ms, Layer=40 ms, AR=50 ms.
        ctrl.record_segment_ms(SEG_LAYER, 40.0, 4096)
        ctrl.record_segment_ms(SEG_ATTN, 14.0, 4096)
        ctrl.record_segment_ms(SEG_MLP, 26.0, 4096)
        ctrl.record_ar_batch_ms(50.0, 1)

        now_s = 200.0
        # Remaining slack = 70 ms:
        # - At post_layer (next=Attn 14 ms): 14 + 50 = 64 < 70 -> do NOT yield yet (safe to run Attn).
        # - At post_attn  (next=MLP 26 ms):  26 + 50 = 76 >= 70 -> YIELD right before MLP!
        task = ArDecodeTask(
            "r0", "c0", max_tokens=2, tpot_slo_ms=90.0, prepared=True, last_step_s=now_s - 0.020
        )
        ctrl.submit_ar(task)
        assert not ctrl.should_yield(now_s, next_seg_kind=SEG_ATTN, n_tokens=4096)
        assert ctrl.should_yield(now_s, next_seg_kind=SEG_MLP, n_tokens=4096)
    finally:
        ctrl.close()


def test_edf_prefill_admission_and_zero_decode_ema_contamination() -> None:
    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4, ttft_slo_ms=250.0))
    try:
        ctrl.record_ar_batch_ms(40.0, 1)
        ctrl.record_prefill_ms(20.0, 100)  # 0.2 ms/tok

        key = object()
        batch_calls: list[int] = []

        def _batch_step(handles: list[dict[str, int]]) -> list[tuple[int, bool]]:
            batch_calls.append(len(handles))
            out: list[tuple[int, bool]] = []
            for h in handles:
                h["n"] += 1
                out.append((200 + h["n"], h["n"] >= 3))
            return out

        now_s = time.perf_counter()
        h1, h2 = {"n": 0}, {"n": 0}
        t1 = ArDecodeTask(
            req_id="b1", ctx_id="c1", max_tokens=3, tpot_slo_ms=101.4,
            step_fn=lambda: _batch_step([h1])[0],
            batch_key=key, batch_handle=h1, batch_step_fn=_batch_step,
            prepared=True, last_step_s=now_s - 0.06,
        )
        t2 = ArDecodeTask(
            req_id="b2", ctx_id="c2", max_tokens=3, tpot_slo_ms=101.4,
            step_fn=lambda: _batch_step([h2])[0],
            batch_key=key, batch_handle=h2, batch_step_fn=_batch_step,
            prepared=True, last_step_s=now_s - 0.01,
        )

        # Short text prefill (100 tok -> 20 ms <= ~61 ms decode laxity): admitted!
        short_pre = ArDecodeTask(
            req_id="p_short", ctx_id="cs", max_tokens=2, tpot_slo_ms=101.4,
            ttft_slo_ms=250.0, n_in_tokens=100,
            prepare_fn=lambda: {"step_fn": lambda: (901, False)},
            arrival_s=now_s,
        )
        # Heavy ViT prefill (2000 tok -> 400 ms >> decode laxity, far TTFT deadline): deferred!
        heavy_pre = ArDecodeTask(
            req_id="p_heavy", ctx_id="ch", max_tokens=2, tpot_slo_ms=101.4,
            ttft_slo_ms=2800.0, n_in_tokens=2000,
            prepare_fn=lambda: {"step_fn": lambda: (902, True)},
            arrival_s=now_s,
        )
        for t in (t1, t2, short_pre, heavy_pre):
            ctrl.submit_ar(t)

        n_serviced = ctrl.service_ar_slice()
        assert n_serviced == 3  # b1 + b2 coalesced + p_short admitted; p_heavy deferred
        assert batch_calls == [2]
        assert short_pre.prepared
        assert not heavy_pre.prepared

        # Now make p_heavy's TTFT deadline earliest overall -> EDF admits it immediately.
        heavy_pre.arrival_s = time.perf_counter() - 5.0
        ctrl.service_ar_slice()
        assert heavy_pre.prepared and heavy_pre.finished

        # Prefill time must NOT poison decode AR step latency estimate.
        assert ctrl.predicted_ar_step_ms(1) < 42.0
    finally:
        ctrl.close()


def test_preemption_guards_headroom_oom_rollback_and_modes() -> None:
    allow_headroom = [False]
    ctrl = PreemptionController(
        PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0),
        headroom_ok_fn=lambda: allow_headroom[0],
    )
    try:
        rolled_back = [False]

        def _oom_step() -> tuple[int, bool]:
            raise RuntimeError("CUDA out of memory during AR step")

        task = ArDecodeTask(
            req_id="r_oom", ctx_id="c_oom", max_tokens=4, tpot_slo_ms=50.0,
            step_fn=_oom_step, rollback_fn=lambda: rolled_back.__setitem__(0, True),
            prepared=True, arrival_s=time.perf_counter() - 0.1,
        )
        ctrl.submit_ar(task)

        assert ctrl.maybe_yield(step_boundary=True) == 0
        assert not task.finished

        allow_headroom[0] = True
        ctrl.maybe_yield(step_boundary=True)
        assert task.finished and rolled_back[0]
        assert "out of memory" in task.error.lower()
    finally:
        ctrl.close()

    for mode in ("non_preemptive", "step_preemptive"):
        c2 = PreemptionController(PreemptConfig(mode=mode, tpot_slo_ms=20.0))
        try:
            t = ArDecodeTask(
                req_id="r1", ctx_id="c1", max_tokens=1, tpot_slo_ms=20.0,
                step_fn=lambda: (42, True), prepared=True, arrival_s=time.perf_counter() - 0.1,
            )
            c2.submit_ar(t)
            assert c2.maybe_yield(step_boundary=False) == 0
            serviced = c2.maybe_yield(step_boundary=True)
            if mode == "non_preemptive":
                assert serviced == 0
            else:
                assert serviced == 1 and t.finished
        finally:
            c2.close()


def test_cuda_event_no_double_record_fifo_deque_and_drain_all_ar_resilience() -> None:
    """Verify Q8 fixes: CUDA events never double-record with CPU fallback; drain_all_ar survives failing tasks."""
    class _FakeCudaEvent:
        def __init__(self, ready: bool, elapsed: float) -> None:
            self.ready = ready
            self.elapsed = elapsed

        def query(self) -> bool:
            return self.ready

        def elapsed_time(self, other: "_FakeCudaEvent") -> float:
            return float(other.elapsed)

    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4))
    try:
        with ctrl.dit_session(hw_key=(512, 512)):
            # Ready event pair drains immediately, setting _cuda_timing_active so CPU fallback does NOT double-record.
            ev_s0, ev_e0 = _FakeCudaEvent(True, 0.0), _FakeCudaEvent(True, 12.5)
            ctrl.record_segment_cuda_events(SEG_LAYER, ev_s0, ev_e0, n_tokens=1024)
            time.sleep(0.03)  # 30 ms CPU wall-clock would corrupt 12.5 ms if double-recorded!
            ctrl.maybe_yield(step_boundary=False, boundary="post_layer", n_tokens=1024)
            assert ctrl.predicted_segment_ms(SEG_LAYER, 1024) == pytest.approx(12.5)

            # FIFO head-drain stops at first unfinished event, leaving subsequent pairs queued in order.
            ev_unfin = _FakeCudaEvent(False, 20.0)
            ev_later = _FakeCudaEvent(True, 15.0)
            ctrl.record_segment_cuda_events(SEG_LAYER, ev_s0, ev_unfin, n_tokens=1024)
            ctrl.record_segment_cuda_events(SEG_LAYER, ev_s0, ev_later, n_tokens=1024)
            assert len(ctrl._pending_cuda_events) == 2
            ev_unfin.ready = True
            ctrl.maybe_yield(step_boundary=False, boundary="post_layer", n_tokens=1024)
            assert len(ctrl._pending_cuda_events) == 0

        # drain_all_ar resilience: failing task in slice 1 must not strand healthy queued task in slice 2.
        def _bad_prepare() -> dict[str, object]:
            raise RuntimeError("transient prepare failure")

        ok_steps = [0]

        def _ok_step() -> tuple[int, bool]:
            ok_steps[0] += 1
            return 500 + ok_steps[0], ok_steps[0] >= 2

        bad_t = ArDecodeTask("bad", "cb", max_tokens=2, tpot_slo_ms=50.0, prepare_fn=_bad_prepare, arrival_s=0.0)
        good_t = ArDecodeTask("good", "cg", max_tokens=2, tpot_slo_ms=50.0, step_fn=_ok_step, prepared=True, arrival_s=1.0)
        ctrl.submit_ar(bad_t)
        ctrl.submit_ar(good_t)
        ctrl.drain_all_ar()
        assert bad_t.finished and "transient prepare failure" in bad_t.error
        assert good_t.finished and good_t.error == "" and ok_steps[0] == 2
    finally:
        ctrl.close()
