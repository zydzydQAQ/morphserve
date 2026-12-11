"""Interface tests for `ControlRouter`, `GpuLock`, `StateShipper`, `CrossfadeOrchestrator`, and Fleets."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from typing import Any

from crossfade._ffi import CfRouteRequestC
from crossfade.config import CPTG_ARCH_IDS, GIB, MIB, MODEL_FAMILY_IDS, ClusterConfig, TopologySpec
from crossfade.fleet import InMemoryFleet, MultiNodeTcpFleet, MultinodeHub, run_worker_daemon
from crossfade.orchestrator import ControlRouter, CrossfadeOrchestrator, GpuLock
from crossfade.protocol import SessionSpec, TurnSpec


class _ScriptedWorker:
    """Minimal public-contract fake worker obeying the 3-channel wire protocol."""

    def __init__(self, rank: int, cfg: ClusterConfig, transport: Any, ack_sink: Any, *, oom_once_on_rank: int = -1) -> None:
        self.rank = rank
        self.cfg = cfg
        self.transport = transport
        self.ack_sink = ack_sink
        self.oom_once_on_rank = oom_once_on_rank
        self.oom_triggered = False
        self.alpha = cfg.initial_alphas_map.get(rank, 1.0)
        self.kv_free = 8 * GIB
        self.seq = 0
        self.inbox: queue.Queue[dict[str, Any]] = queue.Queue()
        self.contexts: dict[str, int] = {}
        self.packed: dict[str, bytes] = {}
        self.recv_bufs: dict[str, bytearray] = {}
        self.ops_seen: list[str] = []

    def warmup_and_snapshot(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "resident_alpha": self.alpha,
            "kv_free_bytes": self.kv_free,
            "pt_free_bytes": self.kv_free,
            "supports_stream_transfer": False,
            "gen_expert_bytes": 512 * MIB,
            "num_dit_layers": 8,
            "min_ar_kv_bytes": 2 * MIB,
        }

    def enqueue(self, msg: dict[str, Any]) -> None:
        self.inbox.put(msg)

    def close(self) -> None:
        pass

    def serve_forever(self) -> None:
        while True:
            msg = self.inbox.get()
            op = msg.get("op", "")
            self.ops_seen.append(op)
            if op == "SHUTDOWN":
                break
            cid = msg.get("cmd_id", "")
            self.seq += 1
            if op == "RUN_AR":
                if self.rank == self.oom_once_on_rank and not self.oom_triggered:
                    self.oom_triggered = True
                    self.ack_sink({"cmd_id": cid, "status": "oom", "error": "injected_oom"})
                    continue
                ctx = msg["ctx_id"]
                self.contexts[ctx] = 16 * MIB
                self.ack_sink({
                    "cmd_id": cid, "status": "ok", "ttft_ms": 15.0, "tpots_ms": [12.0, 14.0],
                    "kv_bytes": 16 * MIB, "bridge_bytes": 1 * MIB, "text": f"reply_r{self.rank}",
                    "resident_alpha": self.alpha, "kv_free_bytes": self.kv_free, "telemetry_seq": self.seq,
                })
            elif op == "RUN_DIT":
                missing_frac = max(0.0, 1.0 - self.alpha)
                self.alpha = 1.0
                time.sleep(0.005)
                self.ack_sink({
                    "cmd_id": cid, "status": "ok", "dit_ms": 25.0, "h2d_weight_ms": 2.0,
                    "map_ms": round(8.0 * missing_frac, 3), "missing_frac": round(missing_frac, 4),
                    "vae_ms": 3.0, "kv_bytes": self.contexts.get(msg["ctx_id"], 16 * MIB),
                    "image_path": msg.get("save_image_path", ""),
                    "resident_alpha": self.alpha, "kv_free_bytes": self.kv_free, "telemetry_seq": self.seq,
                })
            elif op == "PACK_CTX":
                pid = f"p_{self.seq}"
                self.packed[pid] = b"x" * 1024
                self.ack_sink({"cmd_id": cid, "status": "ok", "packed_id": pid, "meta": {"total_bytes": 1024, "logical_bytes": 16 * MIB}})
            elif op == "ALLOC_RECV_BUF":
                rid = f"r_{self.seq}"
                self.recv_bufs[rid] = bytearray(int(msg["nbytes"]))
                self.ack_sink({"cmd_id": cid, "status": "ok", "recv_id": rid})
            elif op == "SEND_NCCL":
                self.packed.pop(msg["packed_id"], None)
                self.ack_sink({"cmd_id": cid, "status": "ok", "ship_ms": 1.2})
            elif op == "RECV_NCCL":
                self.ack_sink({"cmd_id": cid, "status": "ok", "ship_ms": 1.2})
            elif op == "UNPACK_CTX":
                self.recv_bufs.pop(msg["recv_id"], None)
                self.contexts[msg["new_ctx_id"]] = int(msg["meta"].get("logical_bytes", 16 * MIB))
                self.ack_sink({"cmd_id": cid, "status": "ok", "kv_free_bytes": self.kv_free, "telemetry_seq": self.seq})
            elif op == "GET_STATS":
                self.ack_sink({"cmd_id": cid, "status": "ok", "rank": self.rank, "peak_reserved_mib": 1200.0, "peak_nvml_mib": 1400.0, "vmm_pool_mib": 256.0})
            elif op in ("RELEASE_CTX", "MARK_THINKING"):
                self.contexts.pop(msg.get("ctx_id", ""), None)
                if msg.get("expect_ack", True):
                    self.ack_sink({"cmd_id": cid, "status": "ok"})
            else:
                self.ack_sink({"cmd_id": cid, "status": "ok"})


def test_gpu_lock_delegates_memory_bypass_to_cpp_queue() -> None:
    async def _run() -> list[str]:
        lock = GpuLock(0, mode="memory_slack", free_mem_fn=lambda _g: 512 * MIB)
        order: list[str] = []
        await lock.acquire(est_exec_ms=10.0)

        async def _waiter(label: str, mem: int) -> None:
            await lock.acquire(est_mem_bytes=mem, est_exec_ms=50.0, slo_deadline_ms=time.perf_counter() * 1000.0 + 5000.0)
            order.append(label)
            lock.release()

        t_big = asyncio.create_task(_waiter("big_2gib", 2 * GIB))
        await asyncio.sleep(0.01)
        t_small = asyncio.create_task(_waiter("small_128m", 128 * MIB))
        await asyncio.sleep(0.01)
        lock.release()
        await asyncio.gather(t_big, t_small)
        st = lock.stats()
        lock.close()
        assert st["memory_bypasses_total"] >= 1
        return order

    assert asyncio.run(_run()) == ["small_128m", "big_2gib"]


def test_gpu_lock_moore_hodgson_buckets_and_orchestrator_slo_wiring() -> None:
    """Verify textbook Moore-Hodgson eviction, intact-session bucket priority, and real deadline/AR-EMA wiring."""
    async def _run_mh() -> list[str]:
        lock = GpuLock(0, mode="memory_slack", free_mem_fn=lambda _g: 8 * GIB)
        order: list[str] = []
        await lock.acquire(est_exec_ms=10.0)
        base_ms = time.perf_counter() * 1000.0

        async def _waiter(label: str, exec_ms: float, dl_off_ms: float, intact: bool = True) -> None:
            await lock.acquire(
                est_mem_bytes=128 * MIB,
                est_exec_ms=exec_ms,
                slo_deadline_ms=base_ms + dl_off_ms,
                op_priority=1,
                session_slo_intact=intact,
            )
            order.append(label)
            lock.release()

        # Long earliest-deadline job (150 ms, dl +160) conflicts with two short jobs (70 ms each, dl +170/+180).
        # Moore-Hodgson evicts `long_150` and runs `short_a` -> `short_b` -> `long_150`.
        t1 = asyncio.create_task(_waiter("long_150", 150.0, 160.0, True))
        t2 = asyncio.create_task(_waiter("short_a", 70.0, 170.0, True))
        t3 = asyncio.create_task(_waiter("short_b", 70.0, 180.0, True))
        t4 = asyncio.create_task(_waiter("broken_sess", 20.0, 100.0, False))
        await asyncio.sleep(0.01)
        lock.release()
        await asyncio.gather(t1, t2, t3, t4)
        lock.close()
        return order

    mh_order = asyncio.run(_run_mh())
    assert mh_order[:2] == ["short_a", "short_b"]
    assert mh_order.index("short_b") < mh_order.index("broken_sess")

    # Verify CrossfadeOrchestrator passes positive slo_deadline_ms, updates session_slo_intact, and learns AR rate.
    cfg = ClusterConfig(
        name="slo_wire_test",
        num_gpus=1,
        gpus_per_node=1,
        model_family="synthetic",
        dit_slo_multiplier=3.0,
    )
    fleet = InMemoryFleet(cfg, worker_factory=lambda r, c, t, s: _ScriptedWorker(r, c, t, s))
    orch = CrossfadeOrchestrator(cfg, fleet)
    seen_acquires: list[dict[str, Any]] = []
    orch.start()
    try:
        orig_acq = orch._gpu_locks[0].acquire

        async def _spy_acquire(**kw: Any) -> int:
            seen_acquires.append(dict(kw))
            return await orig_acq(**kw)

        orch._gpu_locks[0].acquire = _spy_acquire  # type: ignore[method-assign]
        # Turn 0 has tiny ar_ttft_slo_ms=1.0 ms (scripted worker returns 15.0 ms) -> breaks session_slo_intact!
        sess = SessionSpec(
            session_id="s_wire",
            quadrant="interleaved_co_creation",
            turns=(
                TurnSpec(0, "ar_only", "hello", max_ar_tokens=3, ar_ttft_slo_ms=1.0),
                TurnSpec(1, "dit_t2i", "draw", height=512, width=512, dit_steps=4, dit_slo_ms=5000.0),
            ),
        )
        res = asyncio.run(orch.execute_session(sess))
        assert res.status == "ok"
        assert len(seen_acquires) >= 2
        assert seen_acquires[0]["slo_deadline_ms"] > 0.0
        assert seen_acquires[0]["session_slo_intact"] is True
        assert seen_acquires[1]["slo_deadline_ms"] > 0.0
        assert seen_acquires[1]["session_slo_intact"] is False
        assert orch._ar_est_init and orch._ar_ms_per_tok > 0.0
    finally:
        orch.shutdown()


def test_control_router_path_a_ship_vs_cross_node_suppression() -> None:
    topo = TopologySpec.a100_default(num_gpus=16, gpus_per_node=8)
    cfg = ClusterConfig(num_gpus=16, gpus_per_node=8, routing_mode="dual_path")
    router = ControlRouter(topo, cfg)
    try:
        router.init_workers([0.0] + [1.0] * 15, [8 * GIB] * 16)
        small_req = CfRouteRequestC(
            src_gpu=0, arch=CPTG_ARCH_IDS["tight_mot"], model_family=MODEL_FAMILY_IDS["bagel"],
            kv_bytes=16 * MIB, bridge_bytes=0, gen_expert_bytes=12446 * MIB,
            dit_step1_ms=287.0, dit_total_steps=20, num_layers=28, resolution=1024, est_dit_ms=5000.0,
        )
        dec = router.plan_transition(small_req, gpu_busy=[0] * 16)
        assert dec.path == "state_ship"
        assert dec.dst_gpu in (1, 2, 3)
    finally:
        router.close()


def test_orchestrator_in_memory_ships_and_recovers_oom() -> None:
    cfg = ClusterConfig(
        name="crossfade_test",
        num_gpus=2,
        gpus_per_node=2,
        model_family="synthetic",
        routing_mode="dual_path",
        initial_alphas=((0, 0.0), (1, 1.0)),
    )
    workers: dict[int, _ScriptedWorker] = {}

    def _factory(rank: int, c: ClusterConfig, tr: Any, ack: Any) -> _ScriptedWorker:
        w = _ScriptedWorker(rank, c, tr, ack, oom_once_on_rank=0)
        workers[rank] = w
        return w

    fleet = InMemoryFleet(cfg, worker_factory=_factory, use_mem_bus=False)
    orch = CrossfadeOrchestrator(cfg, fleet, topology=TopologySpec.a100_default(2, 2))
    orch.start()
    try:
        sessions = [
            SessionSpec(
                session_id="s0",
                quadrant="interleaved_co_creation",
                turns=(
                    TurnSpec(0, "cot_then_dit", "mountain lake", height=512, width=512, dit_steps=4, max_ar_tokens=4),
                    TurnSpec(1, "ar_only", "describe the lake", max_ar_tokens=4, use_prev_image=True),
                ),
            ),
            SessionSpec(
                session_id="s1",
                quadrant="multiturn_edit",
                turns=(
                    TurnSpec(0, "dit_t2i", "red lantern", height=512, width=512, dit_steps=4),
                ),
            ),
        ]
        outcomes, meta = asyncio.run(orch.run_sessions(sessions, respect_arrivals=False))
        assert all(o.status == "ok" for o in outcomes)
        assert sum(o.oom_retries for o in outcomes) <= 1
        assert meta["wall_seconds"] > 0.0
    finally:
        orch.shutdown()


def test_multinode_tcp_fleet_two_nodes_loopback() -> None:
    cfg = ClusterConfig(name="mn_test", num_gpus=4, gpus_per_node=2, model_family="synthetic", routing_mode="dual_path")

    def _factory(rank: int, c: ClusterConfig, tr: Any, ack: Any) -> _ScriptedWorker:
        return _ScriptedWorker(rank, c, tr, ack)

    hub = MultinodeHub(
        num_nodes=2,
        gpus_per_node=2,
        bind_host="127.0.0.1",
        port=0,
        advertise_host="127.0.0.1",
        backend="inproc_tcp",
        connect_timeout_s=15.0,
        worker_factory=_factory,
    )
    daemon_res: dict[str, Any] = {}

    def _run_remote() -> None:
        daemon_res.update(
            run_worker_daemon(
                master_addr="127.0.0.1",
                port=hub.bound_port,
                node_rank=1,
                num_nodes=2,
                gpus_per_node=2,
                advertise_host="127.0.0.1",
                connect_timeout_s=15.0,
                worker_factory=_factory,
            )
        )

    th = threading.Thread(target=_run_remote, daemon=True)
    th.start()
    try:
        fleet = MultiNodeTcpFleet(cfg, hub=hub, topology=TopologySpec.a100_default(4, 2))
        orch = CrossfadeOrchestrator(cfg, fleet, topology=TopologySpec.a100_default(4, 2))
        orch.start()
        try:
            sessions = [
                SessionSpec(f"mn_{i}", "interleaved_co_creation", turns=(TurnSpec(0, "cot_then_dit", "skyline", dit_steps=2),))
                for i in range(4)
            ]
            outcomes, _meta = asyncio.run(orch.run_sessions(sessions, respect_arrivals=False))
            assert len(outcomes) == 4
            assert all(o.status == "ok" for o in outcomes)
        finally:
            orch.shutdown()
    finally:
        hub.close()
        th.join(timeout=10.0)
    assert daemon_res.get("status") == "ok"
    assert daemon_res.get("fleets_served") == 1


def test_orchestrator_stateless_t2i_skips_empty_ship_and_work_steal_releases_reservations() -> None:
    cfg = ClusterConfig(
        name="ws_accounting_test",
        num_gpus=2,
        gpus_per_node=2,
        model_family="synthetic",
        routing_mode="dual_path",
        enable_work_stealing=True,
        initial_alphas=((0, 0.0), (1, 1.0)),
    )
    workers: dict[int, _ScriptedWorker] = {}

    def _factory(rank: int, c: ClusterConfig, tr: Any, ack: Any) -> _ScriptedWorker:
        w = _ScriptedWorker(rank, c, tr, ack)
        workers[rank] = w
        return w

    fleet = InMemoryFleet(cfg, worker_factory=_factory, use_mem_bus=False)
    orch = CrossfadeOrchestrator(cfg, fleet, topology=TopologySpec.a100_default(2, 2))
    orch.start()
    try:
        # 1. Stateless Turn-0 dit_t2i placed on cold GPU 0 should relocate to GPU 1
        # without invoking PACK_CTX on a nonexistent context.
        s_t2i = SessionSpec(
            session_id="t2i_only",
            quadrant="t2i",
            turns=(TurnSpec(0, "dit_t2i", "sunrise", height=512, width=512, dit_steps=2),),
        )
        outcomes, _meta = asyncio.run(orch.run_sessions([s_t2i], respect_arrivals=False))
        assert outcomes[0].status == "ok"
        assert outcomes[0].turns[0].image_res == 512
        assert "PACK_CTX" not in workers[0].ops_seen
        assert "PACK_CTX" not in workers[1].ops_seen

        # 2. Simulate late-binding work-stealing (GPU 0 -> GPU 1) and verify
        # queue_wait_ms on BOTH GPUs returns to 0 and locks are not leaked.
        async def _run_work_steal_case() -> None:
            orig_acquire = orch._gpu_locks[0].acquire

            async def _fake_steal_acquire(*args: Any, **kwargs: Any) -> int:
                if kwargs.get("steal_meta"):
                    est_ms = float(kwargs.get("est_exec_ms", 0.0))
                    assert orch._gpu_locks[1].claim_immediately(est_ms)
                    orch.router.reassign_dit(0, 1, est_ms)
                    return 1
                return await orig_acquire(*args, **kwargs)

            orch._gpu_locks[0].acquire = _fake_steal_acquire  # type: ignore[method-assign]
            try:
                # Force both GPUs warm so Path B stays on GPU 0 initially, then gets stolen to GPU 1.
                orch.router.update_worker(0, expert_alpha=1.0)
                orch.router.update_worker(1, expert_alpha=1.0)
                sess = SessionSpec(
                    session_id="ws_sess",
                    quadrant="interleaved",
                    turns=(TurnSpec(0, "cot_then_dit", "steal me", height=512, width=512, dit_steps=2),),
                )
                res = await orch.execute_session(sess)
                assert res.status == "ok"
                assert res.path_a_ships == 1
            finally:
                orch._gpu_locks[0].acquire = orig_acquire  # type: ignore[method-assign]

        asyncio.run(_run_work_steal_case())
        assert not orch._gpu_locks[0].locked()
        assert not orch._gpu_locks[1].locked()
        assert orch.router.get_worker(0).queue_wait_ms == 0.0
        assert orch.router.get_worker(1).queue_wait_ms == 0.0
    finally:
        orch.shutdown()


def test_orchestrator_work_steal_ship_exception_does_not_release_src_lock() -> None:
    cfg = ClusterConfig(
        name="ws_exc_test",
        num_gpus=2,
        gpus_per_node=2,
        model_family="synthetic",
        routing_mode="dual_path",
        enable_work_stealing=True,
        initial_alphas=((0, 1.0), (1, 1.0)),
    )
    fleet = InMemoryFleet(cfg, worker_factory=lambda r, c, t, a: _ScriptedWorker(r, c, t, a), use_mem_bus=False)
    orch = CrossfadeOrchestrator(cfg, fleet, topology=TopologySpec.a100_default(2, 2))
    orch.start()
    try:
        async def _run_exc_case() -> None:
            orig_acquire = orch._gpu_locks[0].acquire
            orig_rpc = orch._rpc

            async def _fake_steal_acquire(*args: Any, **kwargs: Any) -> int:
                if kwargs.get("steal_meta"):
                    est_ms = float(kwargs.get("est_exec_ms", 0.0))
                    assert orch._gpu_locks[1].claim_immediately(est_ms)
                    orch.router.reassign_dit(0, 1, est_ms)
                    return 1
                return await orig_acquire(*args, **kwargs)

            async def _boom_on_pack(rank: int, payload: dict[str, Any], *, timeout_s: float = 600.0) -> dict[str, Any]:
                if payload.get("op") == "PACK_CTX":
                    raise RuntimeError("injected pack transport error")
                return await orig_rpc(rank, payload, timeout_s=timeout_s)

            orch._gpu_locks[0].acquire = _fake_steal_acquire  # type: ignore[method-assign]
            orch._rpc = _boom_on_pack  # type: ignore[method-assign]
            assert orch._shipper is not None
            orch._shipper._rpc = _boom_on_pack  # type: ignore[method-assign]
            try:
                sess = SessionSpec(
                    session_id="ws_exc",
                    quadrant="interleaved",
                    turns=(TurnSpec(0, "cot_then_dit", "boom", height=512, width=512, dit_steps=2),),
                )
                try:
                    await orch.execute_session(sess)
                    assert False, "expected RuntimeError"
                except RuntimeError as exc:
                    assert "injected pack transport error" in str(exc)
            finally:
                orch._gpu_locks[0].acquire = orig_acquire  # type: ignore[method-assign]
                orch._rpc = orig_rpc  # type: ignore[method-assign]
                orch._shipper._rpc = orig_rpc  # type: ignore[method-assign]

        asyncio.run(_run_exc_case())
        assert not orch._gpu_locks[0].locked()
        assert not orch._gpu_locks[1].locked()
        assert orch.router.get_worker(0).queue_wait_ms == 0.0
        assert orch.router.get_worker(1).queue_wait_ms == 0.0
    finally:
        orch.shutdown()


def test_paired_nccl_oom_dict_does_not_deadlock_peer() -> None:
    """When one NCCL peer returns status='oom' (normal dict, not exception), peer settles with bounded timeout."""
    from crossfade.orchestrator import StateShipper

    faults: list[tuple[list[int], str]] = []

    async def _fake_rpc(rank: int, payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("op") == "STREAM_RECV_NCCL":
            return {"status": "oom", "error": "injected_oom"}
        await asyncio.sleep(30.0)
        return {"status": "ok"}

    shipper = StateShipper(
        rpc=_fake_rpc,
        gpu_locks=[],
        xfer_locks=[],
        staging_sems=[],
        topology=TopologySpec.a100_default(2, 2),
        supports_stream_fn=lambda _a, _b: True,
        next_cmd_id=lambda: "c1",
        cptg_arch="tight_mot",
        on_fault=lambda ranks, reason: faults.append((list(ranks), str(reason))),
        peer_settle_timeout_s=0.1,
    )
    settled = {"send": True, "recv": True}
    s_res, r_res = asyncio.run(
        shipper._paired_nccl(0, 1, "STREAM_SEND_NCCL", {}, "STREAM_RECV_NCCL", {}, settled)
    )
    assert r_res["status"] == "oom"
    assert s_res["status"] == "error"
    assert settled["recv"] is True
    assert settled["send"] is False
    assert faults and faults[0][0] == [0]


def test_t3_zero_knob_contention_map_and_token_norm_dit_estimator() -> None:
    """Verify T3 zero-knob routing: live P2P contention, RFC 6298 map/DiT token-norm, and snapshot metadata."""
    # 1. Live inter-node P2P contention flips Path A -> Path B and reverses cleanly on end_p2p.
    topo = TopologySpec.a100_default(num_gpus=16, gpus_per_node=8)
    cfg = ClusterConfig(num_gpus=16, gpus_per_node=8, routing_mode="dual_path")
    router = ControlRouter(topo, cfg)
    try:
        router.init_workers([0.0] + [1.0] * 15, [8 * GIB] * 16)
        for g in range(1, 16):
            if g != 8:
                router.reserve_queue(g, 4500.0)
        mid_req = CfRouteRequestC(
            src_gpu=0, arch=CPTG_ARCH_IDS["tight_mot"], model_family=MODEL_FAMILY_IDS["bagel"],
            kv_bytes=512 * MIB, bridge_bytes=0, gen_expert_bytes=12446 * MIB,
            dit_step1_ms=287.0, dit_total_steps=20, num_layers=28, resolution=1024, est_dit_ms=0.0,
        )
        dec_free = router.plan_transition(mid_req, gpu_busy=[0] * 16)
        assert dec_free.path == "state_ship" and dec_free.dst_gpu == 8
        router.release_kv(8, dec_free.reserved_kv_bytes)

        router.begin_p2p(1, 9)
        dec_busy = router.plan_transition(mid_req, gpu_busy=[0] * 16)
        assert dec_busy.path == "in_place_morph" and dec_busy.dst_gpu == 0
        router.end_p2p(1, 9)

        assert router.estimated_full_map_ms() == 0.0
        router.record_map(5.5, 0.5)
        assert abs(router.estimated_full_map_ms() - 11.0) < 1e-6
    finally:
        router.close()

    # 1b. `use_live_contention=False` ablation ignores active P2P contention (keeps Path A).
    nc_cfg = ClusterConfig(num_gpus=16, gpus_per_node=8, routing_mode="dual_path", use_live_contention=False)
    nc_router = ControlRouter(topo, nc_cfg)
    try:
        nc_router.init_workers([0.0] + [1.0] * 15, [8 * GIB] * 16)
        for g in range(1, 16):
            if g != 8:
                nc_router.reserve_queue(g, 4500.0)
        nc_router.begin_p2p(1, 9)
        dec_nc = nc_router.plan_transition(mid_req, gpu_busy=[0] * 16)
        assert dec_nc.path == "state_ship" and dec_nc.dst_gpu == 8
        nc_router.end_p2p(1, 9)
    finally:
        nc_router.close()

    # 2. Orchestrator loads structural metadata from worker snapshots, learns token-normalized DiT rate
    #    across unseen 768^2 / 1024^2 resolutions, and propagates cuMemMap & AR TDM samples.
    ocfg = ClusterConfig(
        name="t3_online_test",
        num_gpus=1,
        gpus_per_node=1,
        model_family="synthetic",
        routing_mode="local_only",
        initial_alphas=((0, 0.0),),
    )
    fleet = InMemoryFleet(ocfg, worker_factory=lambda r, c, t, s: _ScriptedWorker(r, c, t, s))
    orch = CrossfadeOrchestrator(ocfg, fleet)
    orch.start()
    try:
        assert orch._gen_expert_bytes == 512 * MIB
        assert orch._num_dit_layers == 8
        assert orch._min_ar_kv_bytes == 2 * MIB
        # Before any DiT turn, estimate is 0.0 (zero hardcoded prior).
        assert orch._est_dit_ms(TurnSpec(0, "dit_t2i", "p", height=512, width=512, dit_steps=4)) == (0.0, 0.0)

        sess = SessionSpec(
            session_id="t3_learn",
            quadrant="interleaved_co_creation",
            turns=(
                TurnSpec(0, "cot_then_dit", "forest", height=512, width=512, dit_steps=4, max_ar_tokens=3),
            ),
        )
        res = asyncio.run(orch.execute_session(sess))
        assert res.status == "ok"
        # Pure DiT time = 25 - 2 - 3 = 20 ms over 4 steps -> 5.0 ms/step at 512^2 (1024 tokens).
        step512, _ = orch._est_dit_ms(TurnSpec(0, "dit_t2i", "p", height=512, width=512, dit_steps=4))
        step768, _ = orch._est_dit_ms(TurnSpec(0, "dit_t2i", "p", height=768, width=768, dit_steps=4))
        step1024, _ = orch._est_dit_ms(TurnSpec(0, "dit_t2i", "p", height=1024, width=1024, dit_steps=4))
        assert abs(step512 - 5.0) < 1e-6
        assert abs(step768 - 11.25) < 1e-6
        assert abs(step1024 - 20.0) < 1e-6
        # Cold GPU 0 morphed with missing_frac=1.0, map_ms=8.0 -> router learned 8.0 ms.
        assert abs(orch.router.estimated_full_map_ms() - 8.0) < 1e-6
        # AR turn mean TPOT (12, 14 -> 13.0 ms) initialized TDM ar_a_ms.
        assert orch._ar_step_a_init and abs(orch._ar_step_a_ms - 13.0) < 1e-6
    finally:
        orch.shutdown()
