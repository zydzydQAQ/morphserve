"""Interface tests for `PreemptionController` backed by C++17 `EdfScheduler`."""

from __future__ import annotations

import time
import pytest

from crossfade.config import PreemptConfig
from crossfade.runtime.preempt import ArDecodeTask, PreemptionController


def test_preemption_controller_yields_services_ar_and_updates_emas() -> None:
    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0, guard_ms=4.0, max_ar_batch_size=4), num_layers=28)
    try:
        steps = [0]

        def _step() -> tuple[int, bool]:
            steps[0] += 1
            return 100 + steps[0], steps[0] >= 3

        task = ArDecodeTask(
            req_id="r0", ctx_id="c0", max_tokens=3, tpot_slo_ms=50.0, step_fn=_step, arrival_s=time.perf_counter() - 0.1
        )
        ctrl.submit_ar(task)
        assert ctrl.pending_ar_count() == 1

        # Simulate layer execution triggering yields until AR task finishes.
        for li in range(28):
            ctrl.maybe_yield(li, step_boundary=False)
            if task.finished:
                break
        if not task.finished:
            ctrl.drain_all_ar()

        assert task.finished
        assert task.generated_tokens == [101, 102, 103]
        assert ctrl.ar_steps_executed == 3
        assert ctrl.yields_total >= 1
        ema_l, ema_ar = ctrl.get_emas()
        assert ema_l > 0.0 and ema_ar > 0.0
    finally:
        ctrl.close()


def test_preemption_guards_headroom_and_oom_rollback() -> None:
    allow_headroom = [False]
    ctrl = PreemptionController(
        PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0),
        num_layers=8,
        headroom_ok_fn=lambda: allow_headroom[0],
    )
    try:
        rolled_back = [False]

        def _oom_step() -> tuple[int, bool]:
            raise RuntimeError("CUDA out of memory during AR step")

        task = ArDecodeTask(
            req_id="r_oom",
            ctx_id="c_oom",
            max_tokens=4,
            tpot_slo_ms=50.0,
            step_fn=_oom_step,
            rollback_fn=lambda: rolled_back.__setitem__(0, True),
            arrival_s=time.perf_counter() - 0.1,
        )
        ctrl.submit_ar(task)

        # Guard 1 blocks yield while headroom is unavailable.
        assert ctrl.maybe_yield(7, step_boundary=True) == 0
        assert not task.finished

        # Enable headroom -> Guard 4 catches OOM and rolls back KV cleanly.
        allow_headroom[0] = True
        ctrl.maybe_yield(7, step_boundary=True)
        assert task.finished
        assert rolled_back[0]
        assert "out of memory" in task.error.lower()
    finally:
        ctrl.close()


@pytest.mark.parametrize("mode", ["non_preemptive", "step_preemptive"])
def test_non_preemptive_and_step_preemptive_modes(mode: str) -> None:
    ctrl = PreemptionController(PreemptConfig(mode=mode, tpot_slo_ms=20.0), num_layers=8)
    try:
        task = ArDecodeTask(
            req_id="r1", ctx_id="c1", max_tokens=1, tpot_slo_ms=20.0,
            step_fn=lambda: (42, True), arrival_s=time.perf_counter() - 0.1,
        )
        ctrl.submit_ar(task)
        assert ctrl.maybe_yield(3, step_boundary=False) == 0
        step_serviced = ctrl.maybe_yield(7, step_boundary=True)
        if mode == "non_preemptive":
            assert step_serviced == 0
        else:
            assert step_serviced == 1
            assert task.finished
    finally:
        ctrl.close()


def test_hierarchical_quantum_selection_and_resolution_buckets() -> None:
    # CUDA-Graph AR regime (14.2 ms B=1, 2 ms guard):
    # - 512^2 (10.2 ms/layer) fits kLayer at both 50 ms SLA and strict 28.4 ms 2x CG.
    # - 1024^2 (40.6 ms/layer, 14.2 ms CFG-branch, 9.3 ms sublayer) refines to cfg_branch (50 ms)
    #   and sublayer (28.4 ms 2x CG), matching live A100 measurements.
    ctrl = PreemptionController(
        PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0, guard_ms=2.0),
        num_layers=28,
        init_layer_ms=10.2,
        init_ar_step_ms=14.2,
    )
    try:
        assert ctrl.select_quantum_tier(override_tpot_slo_ms=50.0, layer_ms=10.2, cfg_branch_ms=3.7, sublayer_ms=2.6) == "layer"
        assert ctrl.select_quantum_tier(override_tpot_slo_ms=28.4, layer_ms=10.2, cfg_branch_ms=3.7, sublayer_ms=2.6) == "layer"
        assert ctrl.select_quantum_tier(override_tpot_slo_ms=50.0, layer_ms=40.6, cfg_branch_ms=14.2, sublayer_ms=9.3) == "cfg_branch"
        assert ctrl.select_quantum_tier(override_tpot_slo_ms=28.4, layer_ms=40.6, cfg_branch_ms=14.2, sublayer_ms=9.3) == "sublayer"

        task = ArDecodeTask(
            req_id="r_res", ctx_id="c_res", max_tokens=2, tpot_slo_ms=50.0,
            step_fn=lambda: (7, False), arrival_s=time.perf_counter() - 0.1,
        )
        ctrl.submit_ar(task)
        with ctrl.dit_session(hw_key=(1024, 1024)):
            assert ctrl.maybe_yield(27, step_boundary=True) == 1
        assert len(task.generated_tokens) == 1
    finally:
        ctrl.close()


def test_preemption_coalesces_prepared_microbatch_and_isolates_prefill_ema() -> None:
    ctrl = PreemptionController(
        PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4, guard_ms=12.0, max_ar_batch_size=4),
        num_layers=28,
        init_ar_step_ms=51.0,
    )
    try:
        key = object()
        batch_calls: list[int] = []

        def _batch_step(handles: list[dict[str, int]]) -> list[tuple[int, bool]]:
            batch_calls.append(len(handles))
            out: list[tuple[int, bool]] = []
            for h in handles:
                h["n"] += 1
                out.append((200 + h["n"], h["n"] >= 2))
            return out

        h1, h2 = {"n": 0}, {"n": 0}
        t1 = ArDecodeTask(
            req_id="b1", ctx_id="c1", max_tokens=2, tpot_slo_ms=101.4,
            step_fn=lambda: _batch_step([h1])[0],
            batch_key=key, batch_handle=h1, batch_step_fn=_batch_step,
            prepared=True, arrival_s=time.perf_counter() - 0.1,
        )
        t2 = ArDecodeTask(
            req_id="b2", ctx_id="c2", max_tokens=2, tpot_slo_ms=101.4,
            step_fn=lambda: _batch_step([h2])[0],
            batch_key=key, batch_handle=h2, batch_step_fn=_batch_step,
            prepared=True, arrival_s=time.perf_counter() - 0.1,
        )

        def _slow_prepare() -> dict[str, object]:
            time.sleep(0.06)
            return {"step_fn": lambda: (999, True)}

        t3 = ArDecodeTask(
            req_id="p3", ctx_id="c3", max_tokens=1, tpot_slo_ms=101.4,
            prepare_fn=_slow_prepare, arrival_s=time.perf_counter() - 0.1,
        )
        ctrl.submit_ar(t1)
        ctrl.submit_ar(t2)
        ctrl.submit_ar(t3)

        n_serviced = ctrl.service_ar_slice(force_all=True)
        assert n_serviced == 3
        assert batch_calls == [2]
        assert t3.finished
        _, ema_ar = ctrl.get_emas()
        assert ema_ar < 52.0
    finally:
        ctrl.close()
