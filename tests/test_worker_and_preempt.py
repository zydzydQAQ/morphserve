"""Interface tests for `ModelWorker`, `SyntheticBackend`, and zero-knob `PreemptionController` (`_control.EdfScheduler`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import threading
import time

import pytest
import torch
import torch.nn as nn

from bench.metrics import aggregate_run_report
from bench.workloads import build_synthetic_interleaved_suite
from crossfade import vmm_ext
from crossfade.bagel import BagelBackend
from crossfade.config import ClusterConfig, PreemptConfig, TopologySpec, VmmConfig
from crossfade.fleet import InMemoryFleet
from crossfade.orchestrator import CrossfadeOrchestrator
from crossfade.preempt import SEG_ATTN, SEG_LAYER, SEG_MLP, ArDecodeTask, PreemptionController
from crossfade.protocol import CHANNEL_PREEMPT, CHANNEL_XFER
from crossfade.vmm import PeerTransport
from crossfade.worker import ModelWorker, SyntheticBackend


def test_full_stack_synthetic_sessions_with_vmm_and_mem_bus() -> None:
    cfg = ClusterConfig(
        name="crossfade_e2e",
        num_gpus=2,
        gpus_per_node=2,
        model_family="synthetic",
        routing_mode="dual_path",
        initial_alphas=((0, 0.0), (1, 1.0)),
        vmm=VmmConfig(super_pool_mib=32, fine_kv_pool_mib=16, super_handle_mib=2, allow_overflow=True),
        preempt=PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0),
    )
    fleet = InMemoryFleet(cfg, use_mem_bus=True)
    orch = CrossfadeOrchestrator(cfg, fleet, topology=TopologySpec.a100_default(2, 2))
    orch.start()
    try:
        suite = build_synthetic_interleaved_suite(num_sessions=8, offered_qps=4.0, dit_steps=3, max_ar_tokens=4)
        outcomes, meta = asyncio.run(orch.run_sessions(suite.sessions, respect_arrivals=False))
        assert len(outcomes) == 8 and all(o.status == "ok" for o in outcomes)
        rep = aggregate_run_report(
            outcomes, policy_name=cfg.name, suite_name=suite.name, num_gpus=2, offered_qps=4.0, meta=meta, model_family="synthetic"
        )
        assert rep.completed_sessions == 8 and rep.survival_rate_pct == 100.0
    finally:
        orch.shutdown()


def test_worker_idle_preemptive_ar_wakes_without_poll_delay() -> None:
    cfg = ClusterConfig(
        name="wake_ar_test",
        num_gpus=1,
        gpus_per_node=1,
        model_family="synthetic",
        vmm=VmmConfig(use_vmm=False, use_expert_pager=False),
        preempt=PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0),
    )
    backend = SyntheticBackend(rank=0, config=cfg, num_layers=4, layer_sleep_s=0.0)
    done_ev = threading.Event()
    ack_box: list[dict[str, object]] = []

    def _on_ack(msg: dict[str, object]) -> None:
        ack_box.append(msg)
        done_ev.set()

    worker = ModelWorker(rank=0, config=cfg, backend=backend, transport=None, ack_sink=_on_ack)
    th = threading.Thread(target=worker.serve_forever, daemon=True)
    th.start()
    try:
        time.sleep(0.03)
        latencies_ms: list[float] = []
        for idx in range(3):
            done_ev.clear()
            t0 = time.perf_counter()
            worker.enqueue({
                "channel": CHANNEL_PREEMPT,
                "op": "RUN_AR",
                "cmd_id": f"wake_{idx}",
                "ctx_id": f"ctx_wake_{idx}",
                "prompt": "instant wake",
                "max_ar_tokens": 1,
                "preemptive": True,
            })
            assert done_ev.wait(timeout=5.0)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.025)
        assert len(ack_box) == 3 and all(a["status"] == "ok" for a in ack_box)
        assert sorted(latencies_ms)[1] < 12.0
    finally:
        worker.enqueue({"channel": "main", "op": "SHUTDOWN"})
        th.join(timeout=5.0)
        worker.close()


def test_worker_streaming_7op_transfer_resident_and_swapped() -> None:
    class _FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp_moe_gen = nn.Linear(8, 8)

    class _FakePipe:
        def __init__(self) -> None:
            self.bagel = type(
                "B", (), {"language_model": type("LM", (), {"layers": nn.ModuleList([_FakeLayer() for _ in range(2)])})()}
            )()
            self.vae = None

    cfg = ClusterConfig(
        name="stream_test",
        num_gpus=2,
        gpus_per_node=2,
        model_family="synthetic",
        vmm=VmmConfig(super_pool_mib=16, fine_kv_pool_mib=16, super_handle_mib=8, use_expert_pager=False, allow_overflow=False),
        preempt=PreemptConfig(mode="non_preemptive"),
    )
    bus = vmm_ext().InMemoryPeerBus(2)
    acks: dict[str, dict[str, object]] = {}
    ack_cv = threading.Condition()

    def _on_ack(msg: dict[str, object]) -> None:
        with ack_cv:
            acks[str(msg.get("cmd_id", ""))] = msg
            ack_cv.notify_all()

    def _wait_ack(cid: str) -> dict[str, object]:
        with ack_cv:
            while cid not in acks:
                assert ack_cv.wait(timeout=10.0), f"timeout waiting for {cid}"
            return acks.pop(cid)

    tr0 = PeerTransport.from_mem_bus(bus, 0)
    tr1 = PeerTransport.from_mem_bus(bus, 1)
    b0 = BagelBackend(rank=0, config=cfg, model_dir=Path("."), bench_root=Path("."), pipeline=_FakePipe())
    b1 = BagelBackend(rank=1, config=cfg, model_dir=Path("."), bench_root=Path("."), pipeline=_FakePipe())
    w0 = ModelWorker(rank=0, config=cfg, backend=b0, transport=tr0, ack_sink=_on_ack)
    w1 = ModelWorker(rank=1, config=cfg, backend=b1, transport=tr1, ack_sink=_on_ack)
    t0 = threading.Thread(target=w0.serve_forever, daemon=True)
    t1 = threading.Thread(target=w1.serve_forever, daemon=True)
    t0.start()
    t1.start()
    try:
        sess0 = b0._get_session("s_src")
        k0 = torch.randn(4, 2, 16, dtype=torch.float32)
        v0 = torch.randn(4, 2, 16, dtype=torch.float32)
        sess0.cache.append_layer(0, k0, v0)
        sess0.cache.append_layer(1, k0 * 0.25, v0 * 0.5)
        sess0.kv_lens, sess0.ropes = [4], [4]
        assert sess0.cache.swap_out() > 0 and sess0.cache.is_swapped

        w0.enqueue({"channel": CHANNEL_XFER, "op": "PIN_STREAM_CTX", "cmd_id": "c1", "ctx_id": "s_src"})
        pin_ack = _wait_ack("c1")
        assert pin_ack["status"] == "ok"
        assert sess0.cache.is_swapped
        assert w0.budget.is_direct_swapped_pinned("s_src")

        w1.enqueue({"channel": CHANNEL_XFER, "op": "PREP_STREAM_RECV", "cmd_id": "c2", "new_ctx_id": "s_dst", "meta": pin_ack["meta"]})
        prep_ack = _wait_ack("c2")
        assert prep_ack["status"] == "ok"

        w0.enqueue({"channel": CHANNEL_XFER, "op": "STREAM_SEND_NCCL", "cmd_id": "c3", "stream_id": pin_ack["stream_id"], "dst_rank": 1, "chunk_bytes": 512})
        w1.enqueue({"channel": CHANNEL_XFER, "op": "STREAM_RECV_NCCL", "cmd_id": "c4", "recv_id": prep_ack["recv_id"], "src_rank": 0, "chunk_bytes": 512})
        assert _wait_ack("c3")["status"] == "ok" and _wait_ack("c4")["status"] == "ok"

        w1.enqueue({"channel": CHANNEL_XFER, "op": "COMMIT_STREAM_RECV", "cmd_id": "c5", "recv_id": prep_ack["recv_id"]})
        assert _wait_ack("c5")["status"] == "ok"
        w0.enqueue({"channel": CHANNEL_XFER, "op": "UNPIN_STREAM_CTX", "cmd_id": "c6", "ctx_id": "s_src", "stream_id": None, "release_ctx": True})
        assert _wait_ack("c6")["status"] == "ok" and not w0.budget.is_pinned("s_src")

        dst_sess = b1._get_session("s_dst")
        assert torch.equal(dst_sess.cache.key_cache[0], k0)
        assert torch.equal(dst_sess.cache.value_cache[1], v0 * 0.5)
        assert dst_sess.kv_lens == [4]
    finally:
        w0.enqueue({"channel": "main", "op": "SHUTDOWN"})
        w1.enqueue({"channel": "main", "op": "SHUTDOWN"})
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        w0.close()
        w1.close()
        tr0.close()
        tr1.close()


def test_worker_preemptive_ar_executes_on_main_thread_and_pins_ctx() -> None:
    cfg = ClusterConfig(
        name="preempt_thread_test",
        num_gpus=1,
        gpus_per_node=1,
        model_family="synthetic",
        vmm=VmmConfig(use_vmm=False, use_expert_pager=False),
        preempt=PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0),
    )
    seen_threads: dict[str, int] = {}
    pinned_during_step: list[bool] = []
    ack_box: list[dict[str, object]] = []
    done_ev = threading.Event()

    backend = SyntheticBackend(rank=0, config=cfg, num_layers=4, layer_sleep_s=0.0)
    orig_begin = backend.begin_ar_decode
    worker_ref: list[ModelWorker] = []

    def _wrapped_begin(**kwargs: object) -> dict[str, object]:
        seen_threads["prepare"] = threading.get_ident()
        it = orig_begin(**kwargs)  # type: ignore[arg-type]
        orig_step = it["step_fn"]
        orig_fin = it["finalize_fn"]

        def _step() -> tuple[int, bool]:
            seen_threads["step"] = threading.get_ident()
            pinned_during_step.append(worker_ref[0].budget.is_pinned(str(kwargs["ctx_id"])))
            return orig_step()

        def _fin(toks: list[int]) -> dict[str, object]:
            seen_threads["finalize"] = threading.get_ident()
            return orig_fin(toks)

        return {"step_fn": _step, "rollback_fn": it.get("rollback_fn"), "finalize_fn": _fin}

    backend.begin_ar_decode = _wrapped_begin  # type: ignore[method-assign]

    def _on_ack(msg: dict[str, object]) -> None:
        ack_box.append(msg)
        done_ev.set()

    worker = ModelWorker(rank=0, config=cfg, backend=backend, transport=None, ack_sink=_on_ack)
    worker_ref.append(worker)
    main_tid_box: list[int] = []

    def _run_main() -> None:
        main_tid_box.append(threading.get_ident())
        worker.serve_forever()

    th = threading.Thread(target=_run_main, daemon=True)
    th.start()
    try:
        worker.enqueue({
            "channel": CHANNEL_PREEMPT,
            "op": "RUN_AR",
            "cmd_id": "pre_1",
            "ctx_id": "ctx_pre",
            "prompt": "hello preempt",
            "max_ar_tokens": 3,
            "preemptive": True,
        })
        assert done_ev.wait(timeout=10.0)
        assert ack_box and ack_box[0]["status"] == "ok"
        main_tid = main_tid_box[0]
        assert seen_threads == {"prepare": main_tid, "step": main_tid, "finalize": main_tid}
        assert pinned_during_step and all(pinned_during_step)
        assert not worker.budget.is_pinned("ctx_pre")
    finally:
        worker.enqueue({"channel": "main", "op": "SHUTDOWN"})
        th.join(timeout=5.0)
        worker.close()


def test_first_sample_init_token_norm_and_rfc6298_guard_convergence() -> None:
    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4))
    diag0 = ctrl.diagnostics()
    assert not diag0["seg_init"][SEG_LAYER] and not diag0["ar_a_init"]
    assert ctrl.guard_ms(SEG_LAYER) == 0.0 and ctrl.predicted_segment_ms(SEG_LAYER, 1024) == 0.0

    assert ctrl.record_segment_ms(SEG_LAYER, 10.0, 1024) == pytest.approx(10.0)
    assert ctrl.predicted_segment_ms(SEG_LAYER, 1600) == pytest.approx(15.625)
    assert ctrl.predicted_segment_ms(SEG_LAYER, 2304) == pytest.approx(22.5)
    assert ctrl.predicted_segment_ms(SEG_LAYER, 4096) == pytest.approx(40.0)

    assert ctrl.record_segment_ms(SEG_ATTN, 3.5, 1024) == pytest.approx(3.5)
    assert ctrl.record_segment_ms(SEG_MLP, 6.5, 1024) == pytest.approx(6.5)
    assert ctrl.predicted_segment_ms(SEG_MLP, 4096) == pytest.approx(26.0)

    for i in range(12):
        ctrl.record_segment_ms(SEG_LAYER, 12.0 if i % 2 == 0 else 8.0, 1024)
    noisy_guard = ctrl.guard_ms(SEG_LAYER)
    assert noisy_guard > 4.0
    for _ in range(32):
        ctrl.record_segment_ms(SEG_LAYER, 10.0, 1024)
    assert ctrl.guard_ms(SEG_LAYER) < noisy_guard * 0.25


def test_deadline_precedence_coalescing_phase_lock_leader_safety_and_analytical_bmax() -> None:
    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4))
    ctrl.record_ar_batch_ms(50.0, 1)
    ctrl.record_ar_batch_ms(62.0, 4)
    assert ctrl.analytical_max_batch() == 13
    assert ctrl.analytical_max_batch(hbm_batch_cap=6) == 6
    assert ctrl.analytical_max_batch(override_tpot_slo_ms=500.0) == 16

    now_s = 100.0
    t_lead = ArDecodeTask("r0", "c0", max_tokens=4, tpot_slo_ms=101.4, prepared=True, last_step_s=now_s - 0.0414)
    t_anti = ArDecodeTask("r1", "c1", max_tokens=4, tpot_slo_ms=101.4, prepared=True, last_step_s=now_s - 0.005)
    t_loose = ArDecodeTask("r2", "c2", max_tokens=4, tpot_slo_ms=300.0, prepared=True, last_step_s=now_s)
    assert ctrl.select_due_indices(now_s, [t_lead, t_anti, t_loose]) == [0, 1]

    t_tight = ArDecodeTask("rt", "ct", max_tokens=4, tpot_slo_ms=101.4, prepared=True, last_step_s=now_s - 0.0504)
    assert ctrl.select_due_indices(now_s, [t_tight, t_anti]) == [0]

    no_coal = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4, max_ar_batch_size=1))
    no_coal.record_ar_batch_ms(50.0, 1)
    assert no_coal.analytical_max_batch() == 1
    assert no_coal.select_due_indices(now_s, [t_lead, t_anti]) == [0]


def test_latest_safe_boundary_yield_at_post_attn_and_post_layer() -> None:
    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=90.0), has_sublayer_boundaries=True)
    ctrl.record_segment_ms(SEG_LAYER, 40.0, 4096)
    ctrl.record_segment_ms(SEG_ATTN, 14.0, 4096)
    ctrl.record_segment_ms(SEG_MLP, 26.0, 4096)
    ctrl.record_ar_batch_ms(50.0, 1)

    now_s = 200.0
    task = ArDecodeTask("r0", "c0", max_tokens=2, tpot_slo_ms=90.0, prepared=True, last_step_s=now_s - 0.020)
    ctrl.submit_ar(task)
    assert not ctrl.should_yield(now_s, next_seg_kind=SEG_ATTN, n_tokens=4096)
    assert ctrl.should_yield(now_s, next_seg_kind=SEG_MLP, n_tokens=4096)


def test_edf_prefill_admission_and_zero_decode_ema_contamination() -> None:
    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4, ttft_slo_ms=250.0))
    ctrl.record_ar_batch_ms(40.0, 1)
    ctrl.record_prefill_ms(20.0, 100)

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
        step_fn=lambda: _batch_step([h1])[0], batch_key=key, batch_handle=h1, batch_step_fn=_batch_step,
        prepared=True, last_step_s=now_s - 0.06,
    )
    t2 = ArDecodeTask(
        req_id="b2", ctx_id="c2", max_tokens=3, tpot_slo_ms=101.4,
        step_fn=lambda: _batch_step([h2])[0], batch_key=key, batch_handle=h2, batch_step_fn=_batch_step,
        prepared=True, last_step_s=now_s - 0.01,
    )
    short_pre = ArDecodeTask(
        req_id="p_short", ctx_id="cs", max_tokens=2, tpot_slo_ms=101.4, ttft_slo_ms=250.0, n_in_tokens=100,
        prepare_fn=lambda: {"step_fn": lambda: (901, False)}, arrival_s=now_s,
    )
    heavy_pre = ArDecodeTask(
        req_id="p_heavy", ctx_id="ch", max_tokens=2, tpot_slo_ms=101.4, ttft_slo_ms=2800.0, n_in_tokens=2000,
        prepare_fn=lambda: {"step_fn": lambda: (902, True)}, arrival_s=now_s,
    )
    for t in (t1, t2, short_pre, heavy_pre):
        ctrl.submit_ar(t)

    assert ctrl.service_ar_slice() == 3
    assert batch_calls == [2] and short_pre.prepared and not heavy_pre.prepared

    heavy_pre.arrival_s = time.perf_counter() - 5.0
    ctrl.service_ar_slice()
    assert heavy_pre.prepared and heavy_pre.finished
    assert ctrl.predicted_ar_step_ms(1) < 42.0


def test_preemption_guards_headroom_oom_rollback_and_cuda_event_resilience() -> None:
    allow_headroom = [False]
    ctrl = PreemptionController(
        PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0), headroom_ok_fn=lambda: allow_headroom[0]
    )
    rolled_back = [False]

    def _oom_step() -> tuple[int, bool]:
        raise RuntimeError("CUDA out of memory during AR step")

    task = ArDecodeTask(
        req_id="r_oom", ctx_id="c_oom", max_tokens=4, tpot_slo_ms=50.0,
        step_fn=_oom_step, rollback_fn=lambda: rolled_back.__setitem__(0, True),
        prepared=True, arrival_s=time.perf_counter() - 0.1,
    )
    ctrl.submit_ar(task)
    assert ctrl.maybe_yield(step_boundary=True) == 0 and not task.finished
    allow_headroom[0] = True
    ctrl.maybe_yield(step_boundary=True)
    assert task.finished and rolled_back[0] and "out of memory" in task.error.lower()

    for mode in ("non_preemptive", "step_preemptive"):
        c2 = PreemptionController(PreemptConfig(mode=mode, tpot_slo_ms=20.0))
        t = ArDecodeTask(
            req_id="r1", ctx_id="c1", max_tokens=1, tpot_slo_ms=20.0,
            step_fn=lambda: (42, True), prepared=True, arrival_s=time.perf_counter() - 0.1,
        )
        c2.submit_ar(t)
        assert c2.maybe_yield(step_boundary=False) == 0
        serviced = c2.maybe_yield(step_boundary=True)
        assert (serviced == 0) if mode == "non_preemptive" else (serviced == 1 and t.finished)

    class _FakeCudaEvent:
        def __init__(self, ready: bool, elapsed: float) -> None:
            self.ready, self.elapsed = ready, elapsed

        def query(self) -> bool:
            return self.ready

        def elapsed_time(self, other: "_FakeCudaEvent") -> float:
            return float(other.elapsed)

    c3 = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4))
    with c3.dit_session(hw_key=(512, 512)):
        ev_s0, ev_e0 = _FakeCudaEvent(True, 0.0), _FakeCudaEvent(True, 12.5)
        c3.record_segment_cuda_events(SEG_LAYER, ev_s0, ev_e0, n_tokens=1024)
        time.sleep(0.03)
        c3.maybe_yield(step_boundary=False, boundary="post_layer", n_tokens=1024)
        assert c3.predicted_segment_ms(SEG_LAYER, 1024) == pytest.approx(12.5)

        ev_unfin = _FakeCudaEvent(False, 20.0)
        ev_later = _FakeCudaEvent(True, 15.0)
        c3.record_segment_cuda_events(SEG_LAYER, ev_s0, ev_unfin, n_tokens=1024)
        c3.record_segment_cuda_events(SEG_LAYER, ev_s0, ev_later, n_tokens=1024)
        assert len(c3._pending_cuda_events) == 2
        ev_unfin.ready = True
        c3.maybe_yield(step_boundary=False, boundary="post_layer", n_tokens=1024)
        assert len(c3._pending_cuda_events) == 0

    ok_steps = [0]

    def _ok_step() -> tuple[int, bool]:
        ok_steps[0] += 1
        return 500 + ok_steps[0], ok_steps[0] >= 2

    bad_t = ArDecodeTask("bad", "cb", max_tokens=2, tpot_slo_ms=50.0, prepare_fn=lambda: (_ for _ in ()).throw(RuntimeError("transient prepare failure")), arrival_s=0.0)
    good_t = ArDecodeTask("good", "cg", max_tokens=2, tpot_slo_ms=50.0, step_fn=_ok_step, prepared=True, arrival_s=1.0)
    c3.submit_ar(bad_t)
    c3.submit_ar(good_t)
    c3.drain_all_ar()
    assert bad_t.finished and "transient prepare failure" in bad_t.error
    assert good_t.finished and good_t.error == "" and ok_steps[0] == 2
