"""End-to-end interface tests for `ModelWorker` + `SyntheticBackend` + `InMemoryFleet` + `CrossfadeOrchestrator`."""

from __future__ import annotations

import asyncio

from crossfade.config import ClusterConfig, PreemptConfig, TopologySpec, VmmConfig
from crossfade.fleet import InMemoryFleet
from crossfade.orchestrator import CrossfadeOrchestrator
from crossfade.protocol import SessionSpec, TurnSpec
from eval.metrics import aggregate_run_report
from eval.workloads import build_synthetic_interleaved_suite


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
        assert len(outcomes) == 8
        assert all(o.status == "ok" for o in outcomes)
        rep = aggregate_run_report(
            outcomes, policy_name=cfg.name, suite_name=suite.name, num_gpus=2, offered_qps=4.0, meta=meta, model_family="synthetic"
        )
        assert rep.completed_sessions == 8
        assert rep.survival_rate_pct == 100.0
    finally:
        orch.shutdown()


def test_worker_idle_preemptive_ar_wakes_without_poll_delay() -> None:
    """Verify Q10: idle `ModelWorker` wakes immediately via `WAKE_AR` sentinel (no 20 ms poll stall)."""
    import threading
    import time
    from crossfade.models.synthetic import SyntheticBackend
    from crossfade.protocol import CHANNEL_PREEMPT
    from crossfade.runtime.worker import ModelWorker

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
        # Let main loop settle into `_main_q.get(timeout=0.02)` idle sleep before submitting preemptive AR.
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
        # Median idle wakeup must be well below the 20 ms fallback queue poll interval.
        assert sorted(latencies_ms)[1] < 12.0
    finally:
        worker.enqueue({"channel": "main", "op": "SHUTDOWN"})
        th.join(timeout=5.0)
        worker.close()


def test_worker_streaming_7op_transfer_resident_and_swapped() -> None:
    from pathlib import Path
    import queue
    import threading
    import torch
    import torch.nn as nn

    from crossfade._ffi import runtime_lib
    from crossfade.models.bagel import BagelBackend
    from crossfade.protocol import CHANNEL_XFER
    from crossfade.runtime.vmm import PeerTransport
    from crossfade.runtime.worker import ModelWorker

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
        model_family="synthetic",  # keeps VMM simulated so test works with or without GPU
        vmm=VmmConfig(super_pool_mib=16, fine_kv_pool_mib=16, super_handle_mib=8, use_expert_pager=False, allow_overflow=False),
        preempt=PreemptConfig(mode="non_preemptive"),
    )
    lib = runtime_lib()
    bus = lib.cf_mem_bus_create(2)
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

    tr0 = PeerTransport(lib.cf_mem_bus_endpoint(bus, 0), rank=0, world_size=2, kind="inmem", mem_bus_handle=bus)
    tr1 = PeerTransport(lib.cf_mem_bus_endpoint(bus, 1), rank=1, world_size=2, kind="inmem", mem_bus_handle=bus)
    b0 = BagelBackend(rank=0, config=cfg, model_dir=Path("."), bench_root=Path("."), pipeline=_FakePipe())
    b1 = BagelBackend(rank=1, config=cfg, model_dir=Path("."), bench_root=Path("."), pipeline=_FakePipe())
    w0 = ModelWorker(rank=0, config=cfg, backend=b0, transport=tr0, ack_sink=_on_ack)
    w1 = ModelWorker(rank=1, config=cfg, backend=b1, transport=tr1, ack_sink=_on_ack)
    t0 = threading.Thread(target=w0.serve_forever, daemon=True)
    t1 = threading.Thread(target=w1.serve_forever, daemon=True)
    t0.start()
    t1.start()
    try:
        # Seed source context KV on rank 0, swap it out to host RAM, then stream directly without swap-in!
        sess0 = b0._get_session("s_src")
        k0 = torch.randn(4, 2, 16, dtype=torch.float32)
        v0 = torch.randn(4, 2, 16, dtype=torch.float32)
        sess0.cache.append_layer(0, k0, v0)
        sess0.cache.append_layer(1, k0 * 0.25, v0 * 0.5)
        sess0.kv_lens, sess0.ropes = [4], [4]
        assert sess0.cache.swap_out() > 0
        assert sess0.cache.is_swapped

        w0.enqueue({"channel": CHANNEL_XFER, "op": "PIN_STREAM_CTX", "cmd_id": "c1", "ctx_id": "s_src"})
        pin_ack = _wait_ack("c1")
        assert pin_ack["status"] == "ok"
        assert sess0.cache.is_swapped  # Direct swapped stream must NOT force H2D swap-in!
        assert w0.budget.is_direct_swapped_pinned("s_src")

        w1.enqueue({"channel": CHANNEL_XFER, "op": "PREP_STREAM_RECV", "cmd_id": "c2", "new_ctx_id": "s_dst", "meta": pin_ack["meta"]})
        prep_ack = _wait_ack("c2")
        assert prep_ack["status"] == "ok"

        w0.enqueue({"channel": CHANNEL_XFER, "op": "STREAM_SEND_NCCL", "cmd_id": "c3", "stream_id": pin_ack["stream_id"], "dst_rank": 1, "chunk_bytes": 512})
        w1.enqueue({"channel": CHANNEL_XFER, "op": "STREAM_RECV_NCCL", "cmd_id": "c4", "recv_id": prep_ack["recv_id"], "src_rank": 0, "chunk_bytes": 512})
        assert _wait_ack("c3")["status"] == "ok"
        assert _wait_ack("c4")["status"] == "ok"

        w1.enqueue({"channel": CHANNEL_XFER, "op": "COMMIT_STREAM_RECV", "cmd_id": "c5", "recv_id": prep_ack["recv_id"]})
        assert _wait_ack("c5")["status"] == "ok"
        w0.enqueue({"channel": CHANNEL_XFER, "op": "UNPIN_STREAM_CTX", "cmd_id": "c6", "ctx_id": "s_src", "stream_id": None, "release_ctx": True})
        assert _wait_ack("c6")["status"] == "ok"
        assert not w0.budget.is_pinned("s_src")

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
        lib.cf_mem_bus_destroy(bus)


def test_worker_preemptive_ar_executes_on_main_thread_and_pins_ctx() -> None:
    import threading
    from crossfade.models.synthetic import SyntheticBackend
    from crossfade.protocol import CHANNEL_PREEMPT
    from crossfade.runtime.worker import ModelWorker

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
