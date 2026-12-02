"""Offline pure-Python unit tests for Commit 1 (`ADOPT-1..10`, M4 multimodal batching, 40 GB Arena-2 A/B knob)."""

from __future__ import annotations

import asyncio
import ctypes
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from morphserve.engine.worker_runtime import WorkerRuntime
from morphserve.models import bagel_adapter as bagel_mod
from morphserve.models.bagel_adapter import (
    BagelCPTGAdapter,
    BagelSessionContext,
    _collect_kv_context_views,
    copy_views_to_chunk,
)
from morphserve.vmm import kv_cache as kv_cache_mod
from morphserve.vmm.kv_cache import VmmNaiveCache
from morphserve.vmm.pager import ExpertPartitionSpec, LayerExpertPager, LayerPackPlan
from morphserve.worker.preemptive_scheduler import PreemptionSession


class _FakeOomError(MemoryError):
    pass


class _MiniByteTensor:
    """Tiny pure-Python byte tensor stand-in so Commit 1 tests run offline even without PyTorch."""

    def __init__(self, data: bytearray, shape: tuple[int, ...] | None = None, dtype: str = "torch.uint8") -> None:
        self._buf = data
        self.shape = shape if shape is not None else (len(data),)
        self.dtype = dtype
        self.device = SimpleNamespace(type="cpu")
        self.is_cuda = False

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def element_size(self) -> int:
        return 2 if "bfloat16" in self.dtype else 1

    def detach(self) -> "_MiniByteTensor":
        return self

    def is_contiguous(self) -> bool:
        return True

    def contiguous(self) -> "_MiniByteTensor":
        return self

    def view(self, dtype: Any) -> "_MiniByteTensor":
        del dtype
        return _MiniByteTensor(self._buf, shape=(len(self._buf),), dtype="torch.uint8")

    def reshape(self, *shape: int) -> "_MiniByteTensor":
        del shape
        return _MiniByteTensor(self._buf, shape=(len(self._buf),), dtype="torch.uint8")

    def __getitem__(self, slc: slice) -> "_MiniSlice":
        return _MiniSlice(self._buf, slc)

    def tolist(self) -> list[int]:
        return list(self._buf)


class _MiniSlice:
    def __init__(self, buf: bytearray, slc: slice) -> None:
        self._buf = buf
        self._slc = slc

    def copy_(self, src: "_MiniSlice", non_blocking: bool = False) -> None:
        del non_blocking
        self._buf[self._slc] = src._buf[src._slc]


class _FakeTorchMod:
    uint8 = "torch.uint8"
    bfloat16 = "torch.bfloat16"

    @staticmethod
    def device(dev: Any) -> Any:
        return SimpleNamespace(type=str(dev))

    @staticmethod
    def is_tensor(obj: Any) -> bool:
        return isinstance(obj, _MiniByteTensor)

    @staticmethod
    def empty(shape: tuple[int, ...], dtype: str = "torch.uint8") -> _MiniByteTensor:
        n = 1
        for d in shape:
            n *= int(d)
        return _MiniByteTensor(bytearray(n), shape=shape, dtype=dtype)

    @staticmethod
    def frombuffer(buf: Any, dtype: str = "torch.uint8") -> _MiniByteTensor:
        raw = bytearray(memoryview(buf).tobytes())
        return _MiniByteTensor(raw, shape=(len(raw),), dtype=dtype)

    class cuda:
        @staticmethod
        def is_available() -> bool:
            return False


class _FakeAdapter:
    def __init__(self, *, ar_sleep_s: float = 0.0, dit_oom: bool = False) -> None:
        self.device = SimpleNamespace(type="cpu")
        self.num_expert_layers = 4
        self.ar_sleep_s = ar_sleep_s
        self.dit_oom = dit_oom
        self.events: list[tuple[str, Any]] = []
        self.batch_sizes: list[int] = []

    def resident_alpha(self) -> float:
        return 1.0

    def available_kv_bytes(self, *, for_dit: bool = False) -> int:
        del for_dit
        return 8 * 1024**3

    def reported_kv_free_bytes(self) -> int:
        return 8 * 1024**3

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.batch_sizes.append(len(batch_cmds))
        self.events.append(("AR_BATCH", [c.get("cmd_id") for c in batch_cmds]))
        if self.ar_sleep_s > 0:
            time.sleep(self.ar_sleep_s)
        return [
            {
                "text": "ok",
                "tokens": 2,
                "ttft_ms": 5.0,
                "tpots_ms": [5.0],
                "kv_bytes": 1024,
                "batched_width": len(batch_cmds),
            }
            for _ in batch_cmds
        ]

    def generate_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        poll_preempt_cmds=None,
        emit_preempt_ack=None,
    ) -> dict[str, Any]:
        del ctx_id, cmd, emit_preempt_ack
        if poll_preempt_cmds is not None:
            _ = poll_preempt_cmds()
        if self.dit_oom:
            raise _FakeOomError("CUDA out of memory during DiT")
        return {"status": "ok", "elapsed_ms": 10.0, "kv_bytes": 1024, "yield_count": 0}

    def pack_state(self, ctx_id: str, include_cfg_dup: bool = False) -> Any:
        del include_cfg_dup
        self.events.append(("PACK_CTX", ctx_id))
        return SimpleNamespace(meta={"total_bytes": 4, "logical_bytes": 4}, payload=b"1234", logical_bytes=4)

    def unpack_state(self, new_ctx_id: str, meta: dict[str, Any], raw_payload: Any) -> int:
        del meta, raw_payload
        self.events.append(("UNPACK_CTX", new_ctx_id))
        return 4

    def release_context(self, ctx_id: str) -> None:
        self.events.append(("RELEASE_CTX", ctx_id))

    def memory_and_vmm_stats(self) -> dict[str, Any]:
        self.events.append(("GET_STATS", None))
        return {"peak_reserved_mib": 100.0}


def test_adopt1_fast_main_q_priority_and_no_shutdown_overtake() -> None:
    """`ADOPT-1`: PACK/UNPACK/RELEASE overtake late preempts; GET_STATS & SHUTDOWN stay behind EXEC_AR."""
    acks: list[dict[str, Any]] = []
    adapter = _FakeAdapter()
    pol = SimpleNamespace(preemption_mode="layer_chunk", routing_mode="dual_path", cptg_architecture="tight_mot")
    rt = WorkerRuntime(rank=0, policy=pol, adapter=adapter, peer_mesh=None, ack_sink=acks.append)

    rt.enqueue_command({"op": "EXEC_AR_PREEMPT", "cmd_id": "pre_1", "ctx_id": "c_pre"})
    rt.enqueue_command({"op": "EXEC_AR", "cmd_id": "ar_1", "ctx_id": "c_ar"})
    rt.enqueue_command({"op": "GET_STATS", "cmd_id": "st_1"})
    rt.enqueue_command({"op": "PACK_CTX", "cmd_id": "pk_1", "ctx_id": "c_pk"})
    rt.enqueue_command({"op": "RELEASE_CTX", "cmd_id": "rel_1", "ctx_id": "c_rel"})
    rt.enqueue_command({"op": "SHUTDOWN", "cmd_id": "sd_1"})

    while rt.step_once(timeout_s=0.0):
        pass

    ack_ids = [a["cmd_id"] for a in acks]
    assert ack_ids.index("pk_1") < ack_ids.index("pre_1")
    assert ack_ids.index("rel_1") < ack_ids.index("pre_1")
    assert ack_ids.index("ar_1") < ack_ids.index("st_1") < ack_ids.index("sd_1")


def test_adopt6_condition_wakeup_eliminates_20ms_blind_spot() -> None:
    """`ADOPT-6` + P0-Code-1: Idle `serve_forever()` wakes immediately (<15 ms) on `EXEC_AR_PREEMPT` across ALL preemption modes."""
    for pre_mode in ("layer_chunk", "step_preemptive"):
        acks: list[dict[str, Any]] = []
        done = threading.Event()

        def _sink(ack: dict[str, Any]) -> None:
            acks.append(ack)
            if ack.get("cmd_id") == "wake_pre":
                done.set()

        adapter = _FakeAdapter()
        pol = SimpleNamespace(preemption_mode=pre_mode, routing_mode="dual_path", cptg_architecture="tight_mot")
        rt = WorkerRuntime(rank=0, policy=pol, adapter=adapter, peer_mesh=None, ack_sink=_sink)
        thr = threading.Thread(target=rt.serve_forever, daemon=True)
        thr.start()
        try:
            time.sleep(0.03)
            t0 = time.perf_counter()
            rt.enqueue_command({"op": "EXEC_AR_PREEMPT", "cmd_id": "wake_pre", "ctx_id": "c_wake"})
            assert done.wait(timeout=0.5)
            wake_ms = (time.perf_counter() - t0) * 1000.0
            assert wake_ms < 15.0, f"expected immediate wake (<15ms) for {pre_mode}, got {wake_ms:.2f}ms"
        finally:
            rt.enqueue_command({"op": "SHUTDOWN", "cmd_id": "sd_wake"})
            thr.join(timeout=2.0)

    # DiT-OOM bystander requeue must also wake unconditionally in `step_preemptive`.
    wake_calls = 0
    adapter_oom = _FakeAdapter(dit_oom=True)
    pol_step = SimpleNamespace(preemption_mode="step_preemptive", routing_mode="sticky_least_loaded", cptg_architecture="tight_mot")
    rt_step = WorkerRuntime(rank=0, policy=pol_step, adapter=adapter_oom, peer_mesh=None, ack_sink=lambda _: None)
    orig_wake = rt_step._notify_main_wake

    def _spy_wake() -> None:
        nonlocal wake_calls
        wake_calls += 1
        orig_wake()

    rt_step._notify_main_wake = _spy_wake  # type: ignore[method-assign]
    rt_step.enqueue_command({"op": "EXEC_DIT", "cmd_id": "dit_oom_step", "ctx_id": "c_dit"})
    rt_step.enqueue_command({"op": "EXEC_AR_PREEMPT", "cmd_id": "bystander_step", "ctx_id": "c_ar"})
    wake_calls = 0
    rt_step._dispatch_main_cmd(rt_step.main_cmd_q.get_nowait())
    assert wake_calls >= 1


def test_adopt7_dit_oom_requeues_innocent_ar_cmds_without_collateral_kill() -> None:
    """`ADOPT-7`: DiT OOM emits status='oom' ONLY for DiT and re-queues innocent AR cmds cleanly."""
    acks: list[dict[str, Any]] = []
    adapter = _FakeAdapter(dit_oom=True)
    pol = SimpleNamespace(preemption_mode="layer_chunk", routing_mode="dual_path", cptg_architecture="tight_mot")
    rt = WorkerRuntime(rank=0, policy=pol, adapter=adapter, peer_mesh=None, ack_sink=acks.append)

    rt.enqueue_command({"op": "EXEC_DIT", "cmd_id": "dit_oom_1", "ctx_id": "c_dit"})
    rt.enqueue_command({"op": "EXEC_AR_PREEMPT", "cmd_id": "innocent_ar", "ctx_id": "c_ar"})
    dit_cmd = rt.main_cmd_q.get_nowait()
    rt._dispatch_main_cmd(dit_cmd)
    assert rt.step_once(timeout_s=0.0)
    by_id = {a["cmd_id"]: a for a in acks}
    assert by_id["dit_oom_1"]["status"] == "oom"
    assert by_id["innocent_ar"]["status"] == "ok"
    assert len(acks) == 2

    aborted: list[Any] = []
    fake_sched = SimpleNamespace(
        active_ar_tasks=[],
        completed_ar_tasks=[],
        external_arrival_poll=None,
        on_task_complete=None,
        on_oom_reclaim=None,
        reset_telemetry=lambda **kw: None,
        compute_adaptive_chunk_layers=lambda: 2,
        last_effective_chunk_layers=2,
        drain_remaining_ar_tasks=lambda: None,
    )
    sess = PreemptionSession(
        fake_sched,
        on_abort_cmd=lambda cmd, exc: aborted.append((cmd, exc)),
    )
    deferred_cmd = {"cmd_id": "def_1", "ctx_id": "c_def"}
    with pytest.raises(_FakeOomError):
        with sess:
            sess._deferred_cmds.append(deferred_cmd)
            raise _FakeOomError("CUDA out of memory in enclosing DiT")
    assert aborted == []
    assert sess.rejected_cmds == [deferred_cmd]


def test_m4_multimodal_ar_batching_gated_to_layer_chunk() -> None:
    """M4 multimodal AR batching coalesces non-prepare_for_dit image ARs under `layer_chunk`, NOT under baseline."""
    acks_m4: list[dict[str, Any]] = []
    ad_m4 = _FakeAdapter()
    pol_m4 = SimpleNamespace(preemption_mode="layer_chunk", routing_mode="dual_path", cptg_architecture="tight_mot")
    rt_m4 = WorkerRuntime(rank=0, policy=pol_m4, adapter=ad_m4, peer_mesh=None, ack_sink=acks_m4.append)
    rt_m4.enqueue_command({"op": "EXEC_AR", "cmd_id": "mm_1", "ctx_id": "c1", "image_paths": ["a.png"]})
    rt_m4.enqueue_command({"op": "EXEC_AR", "cmd_id": "mm_2", "ctx_id": "c2", "image_paths": ["b.png"]})
    rt_m4.enqueue_command(
        {"op": "EXEC_AR", "cmd_id": "cot_3", "ctx_id": "c3", "image_paths": ["c.png"], "prepare_for_dit": True}
    )
    while rt_m4.step_once(timeout_s=0.0):
        pass
    assert ad_m4.batch_sizes == [2, 1]

    ad_pref = _FakeAdapter()
    rt_pref = WorkerRuntime(rank=0, policy=pol_m4, adapter=ad_pref, peer_mesh=None, ack_sink=lambda _: None)
    rt_pref.enqueue_command({"op": "EXEC_AR", "cmd_id": "txt_1", "ctx_id": "t1"})
    rt_pref.enqueue_command(
        {"op": "EXEC_AR", "cmd_id": "mm_pref", "ctx_id": "m1", "image_paths": ["a.png"], "_prefilled": True}
    )
    while rt_pref.step_once(timeout_s=0.0):
        pass
    assert ad_pref.batch_sizes == [2]

    ad_base = _FakeAdapter()
    pol_base = SimpleNamespace(preemption_mode="step_preemptive", routing_mode="monolithic", cptg_architecture="tight_mot")
    rt_base = WorkerRuntime(rank=0, policy=pol_base, adapter=ad_base, peer_mesh=None, ack_sink=lambda _: None)
    rt_base.enqueue_command({"op": "EXEC_AR", "cmd_id": "mm_1", "ctx_id": "c1", "image_paths": ["a.png"]})
    rt_base.enqueue_command({"op": "EXEC_AR", "cmd_id": "mm_2", "ctx_id": "c2", "image_paths": ["b.png"]})
    while rt_base.step_once(timeout_s=0.0):
        pass
    assert ad_base.batch_sizes == [1, 1]


def test_adopt3_direct_swapped_kv_split_half_and_dedicated_regions(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ADOPT-3`: Direct host-swapped stream views work for BOTH split-half and dedicated KV regions with 0 swap-ins."""
    import sys

    fake_torch = _FakeTorchMod()
    monkeypatch.setattr(kv_cache_mod, "_TORCH", fake_torch)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    half_b = 1024
    shared_buf = (ctypes.c_uint8 * (2 * half_b))()
    k0_raw = bytes([0x11] * 128)
    v0_raw = bytes([0x22] * 128)
    ctypes.memmove(ctypes.addressof(shared_buf), k0_raw, len(k0_raw))
    ctypes.memmove(ctypes.addressof(shared_buf) + half_b, v0_raw, len(v0_raw))

    k1_buf = (ctypes.c_uint8 * 256)(*([0x33] * 256))
    v1_buf = (ctypes.c_uint8 * 256)(*([0x44] * 256))

    host_views = {
        10: (ctypes.addressof(shared_buf), half_b + 128),
        20: (ctypes.addressof(k1_buf), 256),
        21: (ctypes.addressof(v1_buf), 256),
    }

    class _FakeVmm:
        _closed = False

        def __init__(self) -> None:
            self.pinned_calls: list[tuple[int, bool]] = []
            self.swap_in_calls = 0

        def kv_session_create(self) -> int:
            return 7

        def kv_session_set_pinned(self, sid: int, pinned: bool) -> None:
            self.pinned_calls.append((sid, pinned))

        def kv_region_is_swapped(self, rid: int) -> bool:
            return rid in host_views

        def kv_region_host_swap_view(self, rid: int) -> tuple[int, int] | None:
            return host_views.get(rid)

        def kv_session_mark_active(self, sid: int, stream: int = 0) -> int:
            del sid, stream
            self.swap_in_calls += 1
            return 3

    vmm = _FakeVmm()
    cache = VmmNaiveCache(num_layers=2, vmm=vmm)
    dict.__setitem__(cache.key_cache, 0, _MiniByteTensor(bytearray(128), shape=(4, 2, 8), dtype="torch.bfloat16"))
    dict.__setitem__(cache.value_cache, 0, _MiniByteTensor(bytearray(128), shape=(4, 2, 8), dtype="torch.bfloat16"))
    dict.__setitem__(cache.key_cache, 1, _MiniByteTensor(bytearray(256), shape=(8, 2, 8), dtype="torch.bfloat16"))
    dict.__setitem__(cache.value_cache, 1, _MiniByteTensor(bytearray(256), shape=(8, 2, 8), dtype="torch.bfloat16"))
    cache._shared_layers[0] = half_b
    cache._region_ids[("k", 0)] = 10
    cache._region_ids[("v", 0)] = 10
    cache._region_ids[("k", 1)] = 20
    cache._region_ids[("v", 1)] = 21
    cache._swapped_flag = True

    cache.pin_without_swap_in(True)
    assert vmm.pinned_calls == [(7, True)]
    assert vmm.swap_in_calls == 0

    meta, views = _collect_kv_context_views(
        {"past_key_values": cache, "kv_lens": [4], "ropes": [4]},
        target_dev=fake_torch.device("cpu"),
        allow_vmm_host_swapped=True,
    )
    assert vmm.swap_in_calls == 0
    assert meta["total_bytes"] == 128 + 128 + 256 + 256
    chunk = fake_torch.empty((meta["total_bytes"],), dtype="torch.uint8")
    assert copy_views_to_chunk(views, 0, chunk) == meta["total_bytes"]
    got = bytes(chunk.tolist())
    assert got == k0_raw + v0_raw + bytes([0x33] * 256) + bytes([0x44] * 256)

    # Verify BagelCPTGAdapter.prepare_stream_send gates on `!kv_vmm_only`.
    adapter = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    adapter.device = fake_torch.device("cpu")
    adapter.vmm = vmm
    adapter.policy = SimpleNamespace(kv_vmm_only=False)
    adapter._ctx_lock = threading.RLock()
    sess = BagelSessionContext(main_ctx={"past_key_values": cache, "kv_lens": [4], "ropes": [4]})
    adapter._ctx_store = {"s1": sess}
    adapter._active_ctx_pins = {}
    adapter._direct_swapped_stream_pins = {}
    adapter._ctx_last_used_s = {}
    adapter._pending_h2d_weight_ms = {}
    adapter._pending_vae_encode_ms = {}
    adapter._pending_loaded_layers = {}
    adapter._pending_h2d_weight_bytes = {}
    adapter._naive_offload_held_ctx_ids = set()

    s_meta, s_views = adapter.prepare_stream_send("s1", include_cfg_dup=False)
    assert s_meta["total_bytes"] == 768
    assert len(s_views) == 4
    assert vmm.swap_in_calls == 0
    adapter.finish_stream_send("s1", release_ctx=False)
    assert vmm.pinned_calls[-1] == (7, False)
    assert "s1" not in adapter._direct_swapped_stream_pins

    # With `kv_vmm_only=True`, must raise `_NeedsMainThreadRecomputeError` (C3 fairness gate).
    adapter.policy = SimpleNamespace(kv_vmm_only=True)
    with pytest.raises(bagel_mod._NeedsMainThreadRecomputeError):
        adapter.prepare_stream_send("s1", include_cfg_dup=False)


def test_adopt8_pager_resume_pacer_and_exception_safe_release() -> None:
    """`ADOPT-8`: `resume_generation_prefetch_async` acquires pacer and `generation_mode` finally releases even on error."""
    pacer_events: list[str] = []

    class _FakePacerSlot:
        def __enter__(self) -> int:
            pacer_events.append("enter")
            return 0

        def __exit__(self, *args: Any) -> None:
            pacer_events.append("exit")

    class _FakePacer:
        def acquire_process_slot(self, rank: int) -> _FakePacerSlot:
            del rank
            return _FakePacerSlot()

    class _FakeVmm:
        device = 0
        is_simulated = True
        resident = 0
        pinned = False
        prefetch_calls = 0

        def expert_resident_count(self, eid: int) -> int:
            del eid
            return self.resident

        def ensure_expert_headroom(self, *args: Any, **kwargs: Any) -> int:
            del args, kwargs
            return 0

        def set_expert_pinned(self, eid: int, pinned: bool) -> None:
            del eid
            self.pinned = pinned

        def prefetch_expert_async(self, eid: int, lo: int, hi: int) -> int:
            del eid
            self.prefetch_calls += 1
            self.resident = hi - lo
            return hi - lo

        def wait_expert_layer(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

    spec = ExpertPartitionSpec(
        name="fake_dec",
        plans=[LayerPackPlan(layer_idx=i, params=[], used_bytes=64 * 1024**2) for i in range(8)],
        layer_stride_bytes=64 * 1024**2,
        install_module_hooks=True,
        hook_modules=[object()],
    )
    pager = LayerExpertPager(spec)
    pager.vmm = _FakeVmm()
    pager.expert_id = 0
    pacer = _FakePacer()

    with pytest.raises(RuntimeError, match="mid_step_boom"):
        with pager.generation_mode(prefetch_all=True, pacer=pacer, rank=0):
            pager.vmm.resident = 0
            queued = pager.resume_generation_prefetch_async(pacer=pacer, rank=0)
            assert queued == 8
            raise RuntimeError("mid_step_boom")

    assert pacer_events.count("enter") == pacer_events.count("exit")
    assert pacer_events.count("enter") == 2
    assert pager.vmm.pinned is False


def test_adopt5_dynamic_dit_slack_epoch_guard_and_batched_width() -> None:
    """`ADOPT-5`: Dynamic slack decrements across preemptions, divides by batched_width, ignores stale gen_tok."""
    from morphserve.engine.cluster_engine import MorphServeClusterEngine
    from morphserve.router import topology as topo_mod

    eng = MorphServeClusterEngine.__new__(MorphServeClusterEngine)
    eng._active_dit_ranks = {0: 1}
    eng._active_dit_slo_critical = {0: 1}
    eng._active_dit_slack_budget_ms = {0: 4500.0}
    eng._active_dit_gen = {0: 1}
    eng._active_preemptions = {0: 0}
    eng._gpu_locks = [SimpleNamespace(locked=lambda: True)]
    eng.router = SimpleNamespace(set_colocated_ar_count=lambda g, c: None)

    pol = SimpleNamespace(
        routing_mode="dual_path",
        preemption_mode="layer_chunk",
        cptg_architecture="tight_mot",
        model_family="bagel",
        ar_tpot_slo_ms=101.4,
        gpu_queue_mode="fcfs",
        gpu_memory_quota_mib=None,
        gpu_memory_fraction=None,
    )
    turn = SimpleNamespace(prompt="hi", image_paths=[], max_ar_tokens=20, height=512, width=512)

    orig_prof = topo_mod.default_operator_profile
    fake_prof = SimpleNamespace(ar_prefill_ms=125.0, ar_tpot_ms=50.7)

    async def _fake_rpc(gpu: int, cmd: dict[str, Any]) -> dict[str, Any]:
        del gpu, cmd
        await asyncio.sleep(0.01)
        return {"status": "ok", "preempted_mid_dit": True, "batched_width": 2, "queue_ms": 0.0}

    eng._rpc = _fake_rpc  # type: ignore[assignment]
    eng._supports_mid_dit_preemption = lambda p: True  # type: ignore[assignment]

    async def _run() -> None:
        from morphserve.engine import cluster_engine as ce_mod

        orig_ce_prof = ce_mod.default_operator_profile
        ce_mod.default_operator_profile = lambda: fake_prof  # type: ignore[assignment]
        try:
            res1, mid1 = await eng._execute_ar_phase(pol, 0, "c1", turn, prepare_for_dit=False)
            assert res1["status"] == "ok" and mid1 is True
            assert eng._active_dit_slack_budget_ms[0] is not None
            assert eng._active_dit_slack_budget_ms[0] < 4500.0

            eng._active_dit_slack_budget_ms[0] = 5000.0

            async def _rpc_advances_gen(gpu: int, cmd: dict[str, Any]) -> dict[str, Any]:
                del gpu, cmd
                eng._active_dit_gen[0] += 1
                eng._active_dit_slack_budget_ms[0] = 9999.0
                return {"status": "ok", "preempted_mid_dit": True, "batched_width": 1}

            eng._rpc = _rpc_advances_gen  # type: ignore[assignment]
            await eng._execute_ar_phase(pol, 0, "c2", turn, prepare_for_dit=False)
            assert eng._active_dit_slack_budget_ms[0] == 9999.0

            # Exhausted slack flips `dit_crit` to tier 2 so router avoids GPU 0.
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_slo_critical[0] = 1
            eng._gpu_locks = [SimpleNamespace(locked=lambda: False)]
            eng._inflight_ar_on_gpu = {0: 0}
            eng._ar_drained_events = [asyncio.Event()]
            eng.router = SimpleNamespace(
                set_colocated_ar_count=lambda g, c: None,
                reserve_ar_queue=lambda g, ms: None,
                release_ar_queue=lambda g, ms: None,
            )
            pol.ar_ttft_slo_for = lambda **kw: 250.0
            eng._rpc = _fake_rpc  # type: ignore[assignment]
            _, mid_blocked = await eng._execute_ar_phase(pol, 0, "c3", turn, prepare_for_dit=False)
            assert mid_blocked is False
            assert eng._active_dit_slo_critical[0] == 2
        finally:
            ce_mod.default_operator_profile = orig_ce_prof
            topo_mod.default_operator_profile = orig_prof

    asyncio.run(_run())


def test_unified_vmm_stats_c_and_config_c_field_alignment() -> None:
    """Verify ctypes struct fields match C++ `UnifiedVmmStatsPod` & `MsVmmConfigC` additions."""
    from morphserve._core import MsVmmConfigC, UnifiedVmmStatsC

    stat_names = [f[0] for f in UnifiedVmmStatsC._fields_]
    assert stat_names[-3:] == [
        "kv_swap_in_sessions_total",
        "kv_swap_in_us_total",
        "kv_swap_in_p95_us",
    ]
    cfg_names = [f[0] for f in MsVmmConfigC._fields_]
    assert cfg_names[-1] == "kv_vmm_only"

