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
                self.alpha = 1.0
                time.sleep(0.005)
                self.ack_sink({
                    "cmd_id": cid, "status": "ok", "dit_ms": 25.0, "h2d_weight_ms": 2.0,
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


def test_control_router_path_a_ship_vs_cross_node_suppression() -> None:
    topo = TopologySpec.a100_default(num_gpus=16, gpus_per_node=8)
    cfg = ClusterConfig(num_gpus=16, gpus_per_node=8, routing_mode="dual_path")
    router = ControlRouter(topo, cfg)
    try:
        router.init_workers(["hybrid"] * 16, [0.0] + [1.0] * 15, [8 * GIB] * 16)
        small_req = CfRouteRequestC(
            src_gpu=0, arch=CPTG_ARCH_IDS["tight_mot"], model_family=MODEL_FAMILY_IDS["bagel"],
            kv_bytes=16 * MIB, bridge_bytes=0, gen_expert_bytes=12446 * MIB,
            dit_step1_ms=287.0, dit_total_steps=20, resolution=1024, est_dit_ms=5000.0,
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
