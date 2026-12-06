"""Pure-Python unit tests for resolution-aware low-load AR routing (`active_dit_height`)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from morphserve.engine.cluster_engine import MorphServeClusterEngine
from morphserve.router.cost_router import DualPathMorphRouter


def test_cost_router_select_initial_gpu_serializes_active_dit_height() -> None:
    """`DualPathMorphRouter.select_initial_gpu` omits empty/None `active_dit_height` and serializes non-empty maps."""
    router = DualPathMorphRouter.__new__(DualPathMorphRouter)
    captured: list[tuple[str, dict[str, Any], Any, Any]] = []

    def _fake_op_with_workers(op: str, payload: dict[str, Any], workers: Any = None, gpu_busy: Any = None) -> dict[str, Any]:
        captured.append((op, dict(payload), workers, gpu_busy))
        return {"gpu_id": 1}

    router._op_with_workers = _fake_op_with_workers  # type: ignore[method-assign]

    # 1. Omitted `active_dit_height` (None default): key is omitted for backward compatibility.
    gpu = router.select_initial_gpu(
        num_gpus=2,
        routing_mode="dual_path",
        preemption_mode="layer_chunk",
        static_und_ranks=[],
        modality_plan="ar_only",
        gpu_busy={0: True, 1: True},
        active_dit_ranks={0: 1, 1: 1},
        active_preemptions={0: 0, 1: 0},
    )
    assert gpu == 1
    assert captured[-1][0] == "select_initial_gpu"
    assert "active_dit_height" not in captured[-1][1]

    # 2. Empty dict `active_dit_height={}`: also omitted.
    router.select_initial_gpu(
        num_gpus=2,
        routing_mode="dual_path",
        preemption_mode="layer_chunk",
        static_und_ranks=[],
        modality_plan="ar_only",
        gpu_busy={0: True, 1: True},
        active_dit_ranks={0: 1, 1: 1},
        active_preemptions={0: 0, 1: 0},
        active_dit_height={},
    )
    assert "active_dit_height" not in captured[-1][1]

    # 3. Populated `active_dit_height`: serialized with string GPU-ID keys and integer heights.
    router.select_initial_gpu(
        num_gpus=3,
        routing_mode="dual_path",
        preemption_mode="layer_chunk",
        static_und_ranks=[],
        modality_plan="cot_then_dit",
        gpu_busy={0: True, 1: True, 2: True},
        active_dit_ranks={0: 1, 1: 1, 2: 0},
        active_preemptions={0: 0, 1: 0, 2: 0},
        active_dit_slo_critical={0: 0, 1: 0, 2: 0},
        active_dit_height={0: 1024, 1: 512},
    )
    assert captured[-1][1]["active_dit_height"] == {"0": 1024, "1": 512}
    assert captured[-1][1]["active_dit_ranks"] == {"0": 1, "1": 1, "2": 0}


def _make_stub_engine(num_gpus: int = 3) -> tuple[MorphServeClusterEngine, Any, list[dict[str, Any]], list[tuple[int, int, float]]]:
    eng = MorphServeClusterEngine.__new__(MorphServeClusterEngine)
    pol = SimpleNamespace(
        num_gpus=num_gpus,
        routing_mode="dual_path",
        preemption_mode="layer_chunk",
        static_und_ranks=[],
        cptg_architecture="tight_mot",
        gpu_queue_mode="fcfs",
        enable_dit_slo_preempt_guard=True,
    )
    eng.policy = pol
    eng._gpu_locks = [SimpleNamespace(locked=lambda: False) for _ in range(num_gpus)]
    eng._reset_rank_runtime_state(num_gpus)

    select_calls: list[dict[str, Any]] = []
    active_dit_calls: list[tuple[int, int, float]] = []

    def _spy_select_initial_gpu(**kwargs: Any) -> int:
        select_calls.append(
            {
                **kwargs,
                "active_dit_ranks": dict(kwargs.get("active_dit_ranks") or {}),
                "active_dit_height": dict(kwargs.get("active_dit_height") or {}),
            }
        )
        return 0

    def _spy_set_active_dit(gpu: int, height: int, rem_ms: float) -> None:
        active_dit_calls.append((int(gpu), int(height), float(rem_ms)))

    eng.router = SimpleNamespace(
        select_initial_gpu=_spy_select_initial_gpu,
        set_active_dit=_spy_set_active_dit,
    )
    return eng, pol, select_calls, active_dit_calls


def test_cluster_engine_active_dit_heights_lifecycle_and_pick_initial_gpu() -> None:
    """`_exec_dit_on_locked_gpu` tracks per-GPU DiT heights and `_pick_initial_gpu` forwards `active_dit_height`."""

    async def _run() -> None:
        eng, pol, select_calls, active_dit_calls = _make_stub_engine(num_gpus=3)
        started_0 = asyncio.Event()
        started_1 = asyncio.Event()
        release_0 = asyncio.Event()
        release_1 = asyncio.Event()

        async def _fake_rpc(gpu: int, cmd: dict[str, Any]) -> dict[str, Any]:
            assert cmd["op"] == "EXEC_DIT"
            if gpu == 0:
                started_0.set()
                await release_0.wait()
            elif gpu == 1:
                started_1.set()
                await release_1.wait()
            return {"status": "ok"}

        eng._rpc = _fake_rpc  # type: ignore[assignment]

        turn_1024 = SimpleNamespace(prompt="hi-res", height=1024, width=1024, dit_steps=20)
        turn_512 = SimpleNamespace(prompt="std-res", height=512, width=512, dit_steps=20)

        t0 = asyncio.create_task(
            eng._exec_dit_on_locked_gpu(
                0, "ctx0", turn_1024, 0, save_tmp=None, ephemeral_gen_ctx=False, needs_return_ship=False, est_dit_ms=20000.0
            )
        )
        t1 = asyncio.create_task(
            eng._exec_dit_on_locked_gpu(
                1, "ctx1", turn_512, 0, save_tmp=None, ephemeral_gen_ctx=False, needs_return_ship=False, est_dit_ms=5500.0
            )
        )
        await asyncio.gather(started_0.wait(), started_1.wait())

        # Both DiTs active: GPU 0 -> 1024, GPU 1 -> 512, GPU 2 -> idle (not in active_dit_height).
        assert eng._active_dit_ranks == {0: 1, 1: 1, 2: 0}
        assert eng._active_dit_heights == {0: [1024], 1: [512], 2: []}
        eng._pick_initial_gpu(pol, "ar_only")
        assert select_calls[-1]["active_dit_ranks"] == {0: 1, 1: 1, 2: 0}
        assert select_calls[-1]["active_dit_height"] == {0: 1024, 1: 512}

        # Complete GPU 0 (1024^2) while GPU 1 (512^2) remains active.
        release_0.set()
        assert (await t0)["status"] == "ok"
        assert eng._active_dit_ranks == {0: 0, 1: 1, 2: 0}
        assert eng._active_dit_heights == {0: [], 1: [512], 2: []}
        eng._pick_initial_gpu(pol, "cot_then_dit")
        assert select_calls[-1]["active_dit_height"] == {1: 512}

        # Complete GPU 1 (512^2): no active DiTs remain.
        release_1.set()
        assert (await t1)["status"] == "ok"
        assert eng._active_dit_ranks == {0: 0, 1: 0, 2: 0}
        assert eng._active_dit_heights == {0: [], 1: [], 2: []}
        eng._pick_initial_gpu(pol, "ar_only")
        assert select_calls[-1]["active_dit_height"] == {}

        assert (0, 1024, 20000.0) in active_dit_calls
        assert (1, 512, 5500.0) in active_dit_calls
        assert active_dit_calls[-1] == (1, 0, 0.0)

    asyncio.run(_run())


def test_cluster_engine_active_dit_heights_cleanup_on_exception_and_cancel() -> None:
    """Exceptions, cancellations, or `set_active_dit` failures never leak stale `_active_dit_heights`."""

    async def _run() -> None:
        eng, pol, select_calls, _ = _make_stub_engine(num_gpus=2)
        turn_1024 = SimpleNamespace(prompt="boom", height=1024, width=1024, dit_steps=20)

        # 1. RPC raises RuntimeError.
        async def _rpc_boom(_gpu: int, _cmd: dict[str, Any]) -> dict[str, Any]:
            assert eng._active_dit_heights[0] == [1024]
            raise RuntimeError("worker_rank_fault")

        eng._rpc = _rpc_boom  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="worker_rank_fault"):
            await eng._exec_dit_on_locked_gpu(
                0, "ctx_err", turn_1024, 0, save_tmp=None, ephemeral_gen_ctx=False, needs_return_ship=False
            )
        assert eng._active_dit_ranks[0] == 0
        assert eng._active_dit_heights[0] == []
        eng._pick_initial_gpu(pol, "ar_only")
        assert select_calls[-1]["active_dit_height"] == {}

        # 2. Task cancellation mid-DiT RPC.
        entered = asyncio.Event()
        never = asyncio.Event()

        async def _rpc_hang(_gpu: int, _cmd: dict[str, Any]) -> dict[str, Any]:
            entered.set()
            await never.wait()
            return {"status": "ok"}

        eng._rpc = _rpc_hang  # type: ignore[assignment]
        task = asyncio.create_task(
            eng._exec_dit_on_locked_gpu(
                1, "ctx_cancel", turn_1024, 0, save_tmp=None, ephemeral_gen_ctx=False, needs_return_ship=False
            )
        )
        await entered.wait()
        assert eng._active_dit_heights[1] == [1024]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert eng._active_dit_ranks[1] == 0
        assert eng._active_dit_heights[1] == []
        eng._pick_initial_gpu(pol, "ar_only")
        assert select_calls[-1]["active_dit_height"] == {}

        # 3. Router `set_active_dit` raises on entry -> finally still rolls back ranks & heights cleanly.
        orig_set_active = eng.router.set_active_dit
        first_call = True

        def _flaky_set_active(gpu: int, height: int, rem_ms: float) -> None:
            nonlocal first_call
            if first_call:
                first_call = False
                raise RuntimeError("router_set_active_dit_fail")
            orig_set_active(gpu, height, rem_ms)

        eng.router.set_active_dit = _flaky_set_active
        with pytest.raises(RuntimeError, match="router_set_active_dit_fail"):
            await eng._exec_dit_on_locked_gpu(
                0, "ctx_set_fail", turn_1024, 0, save_tmp=None, ephemeral_gen_ctx=False, needs_return_ship=False
            )
        assert eng._active_dit_ranks[0] == 0
        assert eng._active_dit_heights[0] == []

    asyncio.run(_run())


def test_cluster_engine_active_dit_heights_nested_max_reset_and_uninitialized_compat() -> None:
    """Overlapping turns report `max(hs)`, `_reset_rank_runtime_state` clears heights, and `__new__` stays compatible."""

    async def _run() -> None:
        eng, pol, select_calls, _ = _make_stub_engine(num_gpus=2)
        started_512 = asyncio.Event()
        started_1024 = asyncio.Event()
        release_512 = asyncio.Event()
        release_1024 = asyncio.Event()

        async def _rpc_by_ctx(_gpu: int, cmd: dict[str, Any]) -> dict[str, Any]:
            if cmd["ctx_id"] == "c512":
                started_512.set()
                await release_512.wait()
            else:
                started_1024.set()
                await release_1024.wait()
            return {"status": "ok"}

        eng._rpc = _rpc_by_ctx  # type: ignore[assignment]
        turn_512 = SimpleNamespace(prompt="a", height=512, width=512, dit_steps=20)
        turn_1024 = SimpleNamespace(prompt="b", height=1024, width=1024, dit_steps=20)

        t_512 = asyncio.create_task(
            eng._exec_dit_on_locked_gpu(
                0, "c512", turn_512, 0, save_tmp=None, ephemeral_gen_ctx=False, needs_return_ship=False
            )
        )
        t_1024 = asyncio.create_task(
            eng._exec_dit_on_locked_gpu(
                0, "c1024", turn_1024, 0, save_tmp=None, ephemeral_gen_ctx=False, needs_return_ship=False
            )
        )
        await asyncio.gather(started_512.wait(), started_1024.wait())

        # Both active on GPU 0 -> max is 1024.
        eng._pick_initial_gpu(pol, "ar_only")
        assert select_calls[-1]["active_dit_height"] == {0: 1024}

        # 1024 finishes first -> drops back to 512 without clearing it.
        release_1024.set()
        await t_1024
        eng._pick_initial_gpu(pol, "ar_only")
        assert select_calls[-1]["active_dit_height"] == {0: 512}

        # 512 finishes -> empty.
        release_512.set()
        await t_512
        eng._pick_initial_gpu(pol, "ar_only")
        assert select_calls[-1]["active_dit_height"] == {}

        # Run reset clears any pre-populated state across all GPUs.
        eng._active_dit_heights[0].append(1024)
        eng._active_dit_heights[1].append(512)
        eng._reset_rank_runtime_state(2)
        assert eng._active_dit_heights == {0: [], 1: []}

        # Legacy `__new__` test harness without `_active_dit_heights` attribute still works cleanly.
        del eng._active_dit_heights
        eng._pick_initial_gpu(pol, "ar_only")
        assert select_calls[-1]["active_dit_height"] == {}

        async def _rpc_ok(_gpu: int, _cmd: dict[str, Any]) -> dict[str, Any]:
            return {"status": "ok"}

        eng._rpc = _rpc_ok  # type: ignore[assignment]
        res = await eng._exec_dit_on_locked_gpu(
            0, "c_compat", turn_512, 0, save_tmp=None, ephemeral_gen_ctx=False, needs_return_ship=False
        )
        assert res["status"] == "ok"
        assert eng._active_dit_heights[0] == []

    asyncio.run(_run())
