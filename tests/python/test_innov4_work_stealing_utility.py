"""Unit tests for Innovation 4: State-Cost-Aware Late-Binding Work-Stealing & Session-Utility Scheduler."""

from __future__ import annotations

import asyncio

import pytest

from morphserve.engine.cluster_engine import (
    ClusterWorkStealPool,
    MemorySlackGpuLock,
    MorphServeClusterEngine,
)
from morphserve.engine.config import EnginePolicyConfig
from morphserve.router.topology import ClusterTopologyProfile, PcieHalfGroup

MIB = 1024**2
GIB = 1024**3


def _make_2node_4gpu_topo() -> ClusterTopologyProfile:
    """2 nodes x 2 GPUs/node (GPUs 0,1 on node 0 intra-half; GPUs 2,3 on node 1 intra-half)."""
    bw = [
        [900.0, 18.0, 3.0, 3.0],
        [18.0, 900.0, 3.0, 3.0],
        [3.0, 3.0, 900.0, 18.0],
        [3.0, 3.0, 18.0, 900.0],
    ]
    return ClusterTopologyProfile(
        num_gpus=4,
        gpu_names=["A100"] * 4,
        half_groups=[
            PcieHalfGroup(group_id=0, numa_node=0, gpu_ids=(0, 1), aggregate_h2d_gbps=10.35, solo_h2d_gbps=8.75),
            PcieHalfGroup(group_id=1, numa_node=1, gpu_ids=(2, 3), aggregate_h2d_gbps=10.35, solo_h2d_gbps=8.75),
        ],
        p2p_bw_gbps=bw,
        intra_half_p2p_cap_gbps=18.0,
        cross_half_p2p_cap_gbps=12.0,
        inter_node_p2p_cap_gbps=3.0,
        gpus_per_node=2,
        intra_node_handoff_ms=2.0,
        inter_node_handoff_ms=12.0,
    )


def _make_locks_and_pool(
    topo: ClusterTopologyProfile,
    *,
    mode: str = "session_utility",
    free_mem_by_gpu: dict[int, int] | None = None,
    morph_ms_by_gpu: dict[int, float] | None = None,
    can_steal_to_gpu=None,
    hysteresis_ms: float = 300.0,
) -> tuple[list[MemorySlackGpuLock], ClusterWorkStealPool]:
    free_map = free_mem_by_gpu or {g: 24 * GIB for g in range(topo.num_gpus)}
    morph_map = morph_ms_by_gpu or {g: 0.0 for g in range(topo.num_gpus)}
    locks: list[MemorySlackGpuLock] = []
    for g in range(topo.num_gpus):
        locks.append(
            MemorySlackGpuLock(
                g,
                mode=mode,
                free_mem_provider=lambda gid: free_map[gid],
                peer_locks_provider=lambda _l=locks: _l,
                use_cpp=False,
            )
        )
    pool = ClusterWorkStealPool(
        locks,
        topo,
        free_mem_provider=lambda gid: free_map[gid],
        morph_cost_provider=lambda gid, _s: morph_map[gid],
        can_steal_to_gpu=can_steal_to_gpu,
        max_inter_node_state_bytes=128 * MIB,
        hysteresis_ms=hysteresis_ms,
        enabled=True,
    )
    for lk in locks:
        lk.set_on_idle_cb(pool.on_gpu_idle)
    return locks, pool


def test_internvlu_compact_bridge_steals_aggressively_and_atomically():
    async def _run():
        topo = _make_2node_4gpu_topo()
        locks, pool = _make_locks_and_pool(topo)

        # GPU 0 is busy for 2000 ms; GPU 1 is busy for 100 ms.
        await locks[0].acquire(est_exec_ms=2000.0)
        await locks[1].acquire(est_exec_ms=100.0)

        # Waiter queues on GPU 0 with compact 0.44 MiB InternVL-U bridge (`stealable=True`).
        waiter_task = asyncio.create_task(
            locks[0].acquire_with_steal(
                est_mem_bytes=2 * GIB,
                est_exec_ms=3000.0,
                state_bytes=int(0.44 * MIB),
                src_gpu=0,
                stealable=True,
            )
        )
        await asyncio.sleep(0)
        assert locks[0].has_waiters()

        # GPU 1 finishes -> triggers `on_gpu_idle(1)` -> steals waiter atomically!
        locks[1].release()
        granted = await waiter_task
        assert granted == 1
        assert pool.work_steals_total == 1
        assert locks[1].locked() is True
        assert locks[0].has_waiters() is False

        # Releasing GPU 0 must NOT double-grant or fail; releasing GPU 1 frees it cleanly.
        locks[0].release()
        locks[1].release()
        assert not locks[0].locked() and not locks[1].locked()

    asyncio.run(_run())


def test_bagel_large_kv_stays_put_under_short_wait_and_respects_inter_node_cap():
    async def _run():
        topo = _make_2node_4gpu_topo()
        # GPU 1 is cold (morph = 900 ms); GPU 2 is on node 1 (inter-node).
        locks, pool = _make_locks_and_pool(topo, morph_ms_by_gpu={0: 0.0, 1: 900.0, 2: 0.0, 3: 0.0})

        # Short 700 ms wait on GPU 0 with 1.5 GiB BAGEL KV:
        #   t_ship(0->1) ≈ 85 ms + t_morph(1)=900 ms + hyst=300 ms = 1285 ms > 700 ms -> NO steal!
        await locks[0].acquire(est_exec_ms=700.0)
        await locks[1].acquire(est_exec_ms=50.0)
        await locks[2].acquire(est_exec_ms=50.0)

        w1 = asyncio.create_task(
            locks[0].acquire_with_steal(
                est_mem_bytes=4 * GIB,
                est_exec_ms=4000.0,
                state_bytes=int(1.5 * GIB),
                src_gpu=0,
                stealable=True,
            )
        )
        await asyncio.sleep(0)

        locks[1].release()  # Too expensive vs 700 ms wait -> stays put!
        assert pool.work_steals_total == 0
        assert not locks[1].locked()

        # Even if GPU 0 wait grows to 20,000 ms, inter-node GPU 2 MUST reject 1.5 GiB (> 128 MiB cap)!
        locks[0].update_holder_exec_ms(20000.0)
        locks[2].release()
        assert pool.work_steals_total == 0
        assert not locks[2].locked()

        # Now intra-node GPU 1 becomes idle again when GPU 0 wait is 20,000 ms -> DOES steal!
        await locks[1].acquire(est_exec_ms=10.0)
        locks[1].release()
        granted = await w1
        assert granted == 1
        assert pool.work_steals_total == 1

        locks[0].release()
        locks[1].release()

    asyncio.run(_run())


def test_cross_node_compact_bridge_steals_and_guards_prevent_oom_or_vlm_thrash():
    async def _run():
        topo = _make_2node_4gpu_topo()
        # GPU 1 has only 1 GiB free (OOM guard blocks 4 GiB DiT); GPU 2 is VLM-hot (role guard blocks);
        # GPU 3 (node 1, inter-node) is Decoder-hot with 24 GiB free -> steals 0.44 MiB bridge!
        locks, pool = _make_locks_and_pool(
            topo,
            free_mem_by_gpu={0: 24 * GIB, 1: 1 * GIB, 2: 24 * GIB, 3: 24 * GIB},
            can_steal_to_gpu=lambda gid, _s: gid != 2,
        )
        await locks[0].acquire(est_exec_ms=5000.0)
        await locks[1].acquire(est_exec_ms=50.0)
        await locks[2].acquire(est_exec_ms=50.0)
        await locks[3].acquire(est_exec_ms=50.0)

        w = asyncio.create_task(
            locks[0].acquire_with_steal(
                est_mem_bytes=4 * GIB,
                est_exec_ms=3000.0,
                state_bytes=int(0.44 * MIB),
                src_gpu=0,
                stealable=True,
            )
        )
        await asyncio.sleep(0)

        locks[1].release()  # Blocked by 0-OOM guard (1 GiB < 4 GiB)
        assert pool.work_steals_total == 0
        locks[2].release()  # Blocked by VLM-hot role guard
        assert pool.work_steals_total == 0
        locks[3].release()  # Inter-node 0.44 MiB <= 128 MiB -> STEALS!
        granted = await w
        assert granted == 3
        assert pool.work_steals_total == 1

        locks[0].release()
        locks[3].release()

    asyncio.run(_run())


def test_cancel_after_steal_releases_dst_gpu_without_lock_leak():
    async def _run():
        topo = _make_2node_4gpu_topo()
        locks, pool = _make_locks_and_pool(topo)
        await locks[0].acquire(est_exec_ms=5000.0)
        await locks[1].acquire(est_exec_ms=50.0)

        w = asyncio.create_task(
            locks[0].acquire_with_steal(
                est_mem_bytes=1 * GIB,
                est_exec_ms=2000.0,
                state_bytes=int(0.44 * MIB),
                src_gpu=0,
                stealable=True,
            )
        )
        await asyncio.sleep(0)
        # GPU 1 steals `w` (resolving `fut` to 1 and locking `locks[1]`), then `w` is cancelled before resuming!
        locks[1].release()
        assert locks[1].locked() is True
        w.cancel()
        with pytest.raises(asyncio.CancelledError):
            await w
        # `locks[1]` MUST be released cleanly (no lock leak!), while `locks[0]` remains held by its holder.
        assert locks[1].locked() is False
        assert locks[0].locked() is True
        locks[0].release()

    asyncio.run(_run())


def test_session_utility_protects_multiturn_1024px_without_regressing_memory_slack():
    async def _run_order(mode: str) -> list[str]:
        topo = _make_2node_4gpu_topo()
        locks, _ = _make_locks_and_pool(topo, mode=mode)
        lk = locks[0]
        await lk.acquire(est_exec_ms=500.0)

        order: list[str] = []
        now_ms = asyncio.get_running_loop().time()  # only relative deadlines matter
        del now_ms
        import time

        t0 = time.perf_counter() * 1000.0

        async def _wait(tag: str, exec_ms: float, dl_offset_ms: float, turns: int, sunk_ms: float) -> None:
            await lk.acquire(
                est_mem_bytes=2 * GIB,
                est_exec_ms=exec_ms,
                slo_deadline_ms=t0 + dl_offset_ms,
                op_priority=1,
                session_slo_intact=True,
                completed_turns=turns,
                sunk_compute_ms=sunk_ms,
            )
            order.append(tag)
            lk.release()

        # Bucket-0 overload: both individually feasible, NOT jointly EDF-feasible (3500 + 18000 > 20000).
        t_short = asyncio.create_task(_wait("turn0_512", 3500.0, 6000.0, 0, 0.0))
        t_deep = asyncio.create_task(_wait("turn3_1024", 18000.0, 20000.0, 3, 30000.0))
        await asyncio.sleep(0)
        lk.release()
        await asyncio.gather(t_short, t_deep)
        return order

    assert asyncio.run(_run_order("memory_slack")) == ["turn0_512", "turn3_1024"]
    assert asyncio.run(_run_order("session_utility")) == ["turn3_1024", "turn0_512"]
    assert asyncio.run(_run_order("fcfs")) == ["turn0_512", "turn3_1024"]


def test_c3_fairness_gate_blocks_work_stealing_on_frozen_baselines(monkeypatch):
    monkeypatch.delenv("MORPHSERVE_ENABLE_WORK_STEALING", raising=False)
    p_ms = EnginePolicyConfig(policy_name="morphserve", routing_mode="dual_path", num_gpus=8)
    assert MorphServeClusterEngine._work_stealing_enabled(p_ms) is True

    for mode in ("sticky_least_loaded", "twostage_shm", "static_nccl_fission"):
        p_base = EnginePolicyConfig(policy_name=mode, routing_mode=mode, num_gpus=8)
        assert MorphServeClusterEngine._work_stealing_enabled(p_base) is False

    monkeypatch.setenv("MORPHSERVE_ENABLE_WORK_STEALING", "0")
    assert MorphServeClusterEngine._work_stealing_enabled(p_ms) is False


def test_nccl_transfer_guard_dst_lock_held_releases_on_pack_error_and_avoids_abba_deadlock():
    """Regression: work-stolen `_nccl_transfer_guard(..., dst_lock_held=True)` must never leak `dst_gpu`
    lock on `PACK_CTX` failure/exception, and must never AB-BA deadlock across `_gpu_locks` or `staging_sem`.
    """

    def _make_stub_engine(*, pack_behavior, wire_bytes: int = 1024 * 1024, model_family: str = "internvl_u", pin_behavior=None):
        eng = object.__new__(MorphServeClusterEngine)
        eng.policy = EnginePolicyConfig(policy_name="morphserve", model_family=model_family, routing_mode="dual_path", num_gpus=2)
        eng._nccl_stream_threshold_bytes = 64 * MIB
        eng._nccl_stream_chunk_bytes = 64 * MIB
        eng._gpu_locks = [
            MemorySlackGpuLock(0, mode="session_utility", use_cpp=False),
            MemorySlackGpuLock(1, mode="session_utility", use_cpp=False),
        ]
        eng._xfer_locks = [asyncio.Lock(), asyncio.Lock()]
        eng._dst_staging_sems = [asyncio.Semaphore(1), asyncio.Semaphore(1)]
        eng._compact_staging_sems = [asyncio.Semaphore(16), asyncio.Semaphore(16)]
        eng._inflight_ar_on_gpu = {0: 0, 1: 0}
        eng._ar_drained_events = [asyncio.Event(), asyncio.Event()]
        eng._ar_drained_events[0].set()
        eng._ar_drained_events[1].set()
        eng._active_dit_count = {0: 0, 1: 0}
        eng._active_dit_slo_critical = {0: 0, 1: 0}
        eng._bg_release_tasks = {}

        async def _fake_await_bg(_gpu: int, _cid: str) -> None:
            return None

        def _fake_sched_bg(_gpu: int, _cid: str) -> None:
            return None

        async def _fake_rpc(rank: int, cmd: dict):
            await asyncio.sleep(0)
            op = cmd["op"]
            if op in ("PIN_STREAM_CTX", "ENSURE_CTX_RESIDENT") and pin_behavior is not None:
                return await pin_behavior(rank, cmd)
            if op == "PACK_CTX":
                return await pack_behavior(rank, cmd)
            if op == "ALLOC_RECV_BUF":
                return {"status": "ok", "recv_id": f"r_{rank}_{cmd['nbytes']}"}
            if op in ("SEND_NCCL", "RECV_NCCL"):
                return {"status": "ok", "ship_ms": 0.5}
            if op == "UNPACK_CTX":
                return {"status": "ok", "kv_free_bytes": 16 * GIB, "telemetry_seq": 1}
            if op in ("DROP_PACKED_CTX", "DROP_RECV_BUF"):
                return {"status": "ok"}
            raise AssertionError(f"unexpected op {op}")

        eng._await_bg_release_ctx = _fake_await_bg  # type: ignore[method-assign]
        eng._schedule_bg_release_ctx = _fake_sched_bg  # type: ignore[method-assign]
        eng._rpc = _fake_rpc  # type: ignore[method-assign]
        eng._wire_bytes = wire_bytes  # type: ignore[attr-defined]
        return eng

    async def _run():
        # 1A. PACK_CTX returning non-ok ("oom") MUST release pre-held `dst_gpu` lock (no lock leak!).
        async def _pack_oom(_rank: int, _cmd: dict):
            return {"status": "oom", "error": "pack_oom"}

        eng_oom = _make_stub_engine(pack_behavior=_pack_oom)
        await eng_oom._gpu_locks[1].acquire(est_exec_ms=100.0)
        async with eng_oom._nccl_transfer_guard(
            0, 1, "c0", "c1", False, src_lock_held=False, dst_lock_held=True, est_state_bytes=1024
        ) as res:
            assert res["status"] == "oom"
        assert not eng_oom._gpu_locks[0].locked()
        assert not eng_oom._gpu_locks[1].locked()

        # 1B. PACK_CTX raising an exception MUST also release pre-held `dst_gpu` lock!
        async def _pack_boom(_rank: int, _cmd: dict):
            raise RuntimeError("rpc_boom")

        eng_err = _make_stub_engine(pack_behavior=_pack_boom)
        await eng_err._gpu_locks[1].acquire(est_exec_ms=100.0)
        with pytest.raises(RuntimeError, match="rpc_boom"):
            async with eng_err._nccl_transfer_guard(
                0, 1, "c0", "c1", False, src_lock_held=False, dst_lock_held=True, est_state_bytes=1024
            ):
                pass
        assert not eng_err._gpu_locks[0].locked()
        assert not eng_err._gpu_locks[1].locked()

        # 2. AB-BA Deadlock #1: concurrent work-stolen cross-ships `0 -> 1` (holds lock 1) and `1 -> 0` (holds lock 0).
        async def _pack_ok(_rank: int, cmd: dict):
            return {"status": "ok", "packed_id": f"p_{cmd['ctx_id']}", "meta": {"total_bytes": 1024, "logical_bytes": 1024}}

        eng_cross = _make_stub_engine(pack_behavior=_pack_ok)
        await eng_cross._gpu_locks[1].acquire(est_exec_ms=100.0)
        await eng_cross._gpu_locks[0].acquire(est_exec_ms=100.0)

        async def _ship(src: int, dst: int, cid: str) -> str:
            async with eng_cross._nccl_transfer_guard(
                src, dst, cid, f"{cid}_dst", False, src_lock_held=False, dst_lock_held=True, est_state_bytes=1024
            ) as out:
                return str(out["status"])

        st_a, st_b = await asyncio.wait_for(asyncio.gather(_ship(0, 1, "a"), _ship(1, 0, "b")), timeout=2.0)
        assert (st_a, st_b) == ("ok", "ok")
        assert not eng_cross._gpu_locks[0].locked()
        assert not eng_cross._gpu_locks[1].locked()

        # 3. AB-BA Deadlock #2: Task 1 holds `staging_sem[1]` waiting for `_gpu_locks[1]` while stolen
        #    Task 2 holds `_gpu_locks[1]` (`dst_lock_held=True`) and enters `_nccl_transfer_guard(0 -> 1)`!
        wire_big = 40 * MIB  # > 32 MiB => uses `_dst_staging_sems[1]` (capacity 1)

        async def _pack_big(_rank: int, cmd: dict):
            return {"status": "ok", "packed_id": f"p_{cmd['ctx_id']}", "meta": {"total_bytes": wire_big, "logical_bytes": wire_big}}

        eng_sem = _make_stub_engine(pack_behavior=_pack_big, wire_bytes=wire_big)
        await eng_sem._dst_staging_sems[1].acquire()
        await eng_sem._gpu_locks[1].acquire(est_exec_ms=100.0)

        async def _holder_of_sem() -> None:
            # Simulates a non-stolen transfer that acquired `staging_sem[1]` and needs `_gpu_locks[1]` to unpack & release sem.
            await eng_sem._gpu_locks[1].acquire(est_exec_ms=50.0)
            try:
                await asyncio.sleep(0)
            finally:
                eng_sem._dst_staging_sems[1].release()
                eng_sem._gpu_locks[1].release()

        async def _stolen_ship() -> str:
            async with eng_sem._nccl_transfer_guard(
                0, 1, "c_big", "c_big_dst", False, src_lock_held=False, dst_lock_held=True, est_state_bytes=wire_big
            ) as out:
                return str(out["status"])

        _, st_stolen = await asyncio.wait_for(asyncio.gather(_holder_of_sem(), _stolen_ship()), timeout=2.0)
        assert st_stolen == "ok"
        assert not eng_sem._gpu_locks[0].locked()
        assert not eng_sem._gpu_locks[1].locked()
        assert not eng_sem._dst_staging_sems[1].locked()

        # 4. Chunked-stream fallback to pack mode after `needs_recompute` MUST NOT double-release `dst_gpu`!
        async def _pin_recompute(_rank: int, cmd: dict):
            return {"status": "needs_recompute"}

        eng_chk = _make_stub_engine(pack_behavior=_pack_ok, model_family="bagel", pin_behavior=_pin_recompute)
        eng_chk._rank_supports_stream_transfer = {0: True, 1: True}
        await eng_chk._gpu_locks[1].acquire(est_exec_ms=100.0)
        async with eng_chk._nccl_transfer_guard(
            0, 1, "c_chk", "c_chk_dst", False, src_lock_held=False, dst_lock_held=True, est_state_bytes=128 * MIB
        ) as chk_res:
            assert chk_res["status"] == "ok"
        assert not eng_chk._gpu_locks[0].locked()
        assert not eng_chk._gpu_locks[1].locked()

    asyncio.run(_run())
