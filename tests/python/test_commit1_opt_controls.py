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
from morphserve.models.bagel_adapter import BagelCPTGAdapter
from morphserve.models.bagel_context import BagelSessionContext, _collect_kv_context_views
from morphserve.models.base import NeedsMainThreadRecomputeError, copy_views_to_chunk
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


def test_multimodal_ar_batching_symmetric_across_tight_mot_baselines() -> None:
    """Non-preemptive multimodal VQA `B<=4` batching applies symmetrically across all `tight_mot` baselines
    (`layer_chunk`, `step_preemptive`, `non_preemptive`) in both `_collect_ar_batch` and `_drain_late_preempt_cmds`,
    while `prepare_for_dit=True` stays serial, batches cap at `B<=4`, and `bridge_mllm_dit` stays unbatched."""
    for pre_mode, route_mode in (
        ("layer_chunk", "dual_path"),
        ("step_preemptive", "sticky_least_loaded"),
        ("non_preemptive", "sticky_least_loaded"),
        ("non_preemptive", "static_nccl_fission"),
    ):
        acks_mm: list[dict[str, Any]] = []
        ad_mm = _FakeAdapter()
        pol_mm = SimpleNamespace(preemption_mode=pre_mode, routing_mode=route_mode, cptg_architecture="tight_mot")
        rt_mm = WorkerRuntime(rank=0, policy=pol_mm, adapter=ad_mm, peer_mesh=None, ack_sink=acks_mm.append)
        rt_mm.enqueue_command({"op": "EXEC_AR", "cmd_id": "mm_1", "ctx_id": "c1", "image_paths": ["a.png"]})
        rt_mm.enqueue_command({"op": "EXEC_AR", "cmd_id": "mm_2", "ctx_id": "c2", "image_paths": ["b.png"]})
        rt_mm.enqueue_command(
            {"op": "EXEC_AR", "cmd_id": "cot_3", "ctx_id": "c3", "image_paths": ["c.png"], "prepare_for_dit": True}
        )
        while rt_mm.step_once(timeout_s=0.0):
            pass
        assert ad_mm.batch_sizes == [2, 1], f"expected [2, 1] for ({pre_mode}, {route_mode}), got {ad_mm.batch_sizes}"

        # Cap multimodal VQA batches at B<=4 in both main queue and late-preempt drain.
        ad_cap = _FakeAdapter()
        rt_cap = WorkerRuntime(rank=0, policy=pol_mm, adapter=ad_cap, peer_mesh=None, ack_sink=lambda _: None)
        for idx in range(5):
            rt_cap.enqueue_command({"op": "EXEC_AR", "cmd_id": f"cap_{idx}", "ctx_id": f"cc_{idx}", "image_paths": ["x.png"]})
        while rt_cap.step_once(timeout_s=0.0):
            pass
        assert ad_cap.batch_sizes == [4, 1]

        ad_late = _FakeAdapter()
        rt_late = WorkerRuntime(rank=0, policy=pol_mm, adapter=ad_late, peer_mesh=None, ack_sink=lambda _: None)
        for idx in range(5):
            rt_late.enqueue_command(
                {"op": "EXEC_AR_PREEMPT", "cmd_id": f"late_{idx}", "ctx_id": f"lc_{idx}", "image_paths": ["y.png"]}
            )
        assert rt_late._drain_late_preempt_cmds() is True
        assert ad_late.batch_sizes == [4, 1]

    # Already-prefilled multimodal AR coalesces with text AR.
    ad_pref = _FakeAdapter()
    pol_m4 = SimpleNamespace(preemption_mode="layer_chunk", routing_mode="dual_path", cptg_architecture="tight_mot")
    rt_pref = WorkerRuntime(rank=0, policy=pol_m4, adapter=ad_pref, peer_mesh=None, ack_sink=lambda _: None)
    rt_pref.enqueue_command({"op": "EXEC_AR", "cmd_id": "txt_1", "ctx_id": "t1"})
    rt_pref.enqueue_command(
        {"op": "EXEC_AR", "cmd_id": "mm_pref", "ctx_id": "m1", "image_paths": ["a.png"], "_prefilled": True}
    )
    while rt_pref.step_once(timeout_s=0.0):
        pass
    assert ad_pref.batch_sizes == [2]

    # `bridge_mllm_dit` (InternVL-U) and unconfigured (`policy=None`) workers must keep multimodal ARs unbatched.
    ad_bridge = _FakeAdapter()
    pol_bridge = SimpleNamespace(preemption_mode="layer_chunk", routing_mode="dual_path", cptg_architecture="bridge_mllm_dit")
    rt_bridge = WorkerRuntime(rank=0, policy=pol_bridge, adapter=ad_bridge, peer_mesh=None, ack_sink=lambda _: None)
    rt_bridge.enqueue_command({"op": "EXEC_AR", "cmd_id": "b_1", "ctx_id": "b1", "image_paths": ["a.png"]})
    rt_bridge.enqueue_command({"op": "EXEC_AR", "cmd_id": "b_2", "ctx_id": "b2", "image_paths": ["b.png"]})
    while rt_bridge.step_once(timeout_s=0.0):
        pass
    assert ad_bridge.batch_sizes == [1, 1]

    rt_nopol = WorkerRuntime.__new__(WorkerRuntime)
    assert rt_nopol._allows_multimodal_ar_batching() is False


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

    # Verify BagelCPTGAdapter.prepare_stream_send is symmetric for BOTH `kv_vmm_only=False` and `kv_vmm_only=True`.
    adapter = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    adapter.device = fake_torch.device("cpu")
    adapter.vmm = vmm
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

    for kv_only_flag in (False, True):
        adapter.policy = SimpleNamespace(kv_vmm_only=kv_only_flag)
        s_meta, s_views = adapter.prepare_stream_send("s1", include_cfg_dup=False)
        assert s_meta["total_bytes"] == 768
        assert len(s_views) == 4
        assert vmm.swap_in_calls == 0
        adapter.finish_stream_send("s1", release_ctx=False)
        assert vmm.pinned_calls[-1] == (7, False)
        assert "s1" not in adapter._direct_swapped_stream_pins

    # Without VMM (`vmm is None`), swapped session must fall back to `NeedsMainThreadRecomputeError`.
    adapter.vmm = None
    with pytest.raises(NeedsMainThreadRecomputeError):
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
    """`ADOPT-5` + P0-4 fairness: Dynamic slack reservation & criticality guard apply symmetrically to
    BOTH `layer_chunk` (`dual_path`) and `step_preemptive` (`sticky_least_loaded` / Prism+TetriServe)."""
    from morphserve.engine.cluster_engine import MorphServeClusterEngine
    from morphserve.router import topology as topo_mod

    turn = SimpleNamespace(prompt="hi", image_paths=[], max_ar_tokens=20, height=512, width=512)
    orig_prof = topo_mod.default_operator_profile
    fake_prof = SimpleNamespace(ar_prefill_ms=125.0, ar_tpot_ms=50.7)

    async def _run_for_policy(routing_mode: str, preemption_mode: str) -> None:
        from morphserve.engine import cluster_engine as ce_mod

        eng = MorphServeClusterEngine.__new__(MorphServeClusterEngine)
        eng._active_dit_ranks = {0: 1}
        eng._active_dit_slo_critical = {0: 1}
        eng._active_dit_slack_budget_ms = {0: 4500.0}
        eng._active_dit_gen = {0: 1}
        eng._active_preemptions = {0: 0}
        eng._gpu_locks = [SimpleNamespace(locked=lambda: True)]
        eng.router = SimpleNamespace(set_colocated_ar_count=lambda g, c: None)

        pol = SimpleNamespace(
            routing_mode=routing_mode,
            preemption_mode=preemption_mode,
            cptg_architecture="tight_mot",
            model_family="bagel",
            ar_tpot_slo_ms=101.4,
            gpu_queue_mode="fcfs",
            gpu_memory_quota_mib=None,
            gpu_memory_fraction=None,
            use_tripool_vmm=True,
            use_expert_pager=(preemption_mode == "layer_chunk"),
            enable_dit_slo_preempt_guard=True,
        )

        async def _fake_rpc(gpu: int, cmd: dict[str, Any]) -> dict[str, Any]:
            del gpu, cmd
            await asyncio.sleep(0.01)
            return {"status": "ok", "preempted_mid_dit": True, "batched_width": 2, "queue_ms": 0.0}

        eng._rpc = _fake_rpc  # type: ignore[assignment]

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

    for r_mode, p_mode in (
        ("dual_path", "layer_chunk"),
        ("sticky_least_loaded", "step_preemptive"),
    ):
        asyncio.run(_run_for_policy(r_mode, p_mode))

    # Non-VMM quota-capped InternVL-U (`Prism+TetriServe`: `use_expert_pager=False`) must NOT pay the
    # 2400 ms `vmm_handoff_ms` penalty, whereas VMM co-paged MorphServe (`use_expert_pager=True`) must.
    async def _check_bridge_vmm_handoff(use_pager: bool, expect_mid_preempt: bool) -> None:
        from morphserve.engine import cluster_engine as ce_mod

        eng = MorphServeClusterEngine.__new__(MorphServeClusterEngine)
        eng._active_dit_ranks = {0: 1}
        eng._active_dit_slo_critical = {0: 1}
        eng._active_dit_slack_budget_ms = {0: 3500.0}
        eng._active_dit_gen = {0: 1}
        eng._active_preemptions = {0: 0}
        eng._gpu_locks = [SimpleNamespace(locked=lambda: False)]
        eng._inflight_ar_on_gpu = {0: 0}
        eng._ar_drained_events = [asyncio.Event()]
        eng.router = SimpleNamespace(
            set_colocated_ar_count=lambda g, c: None,
            reserve_ar_queue=lambda g, ms: None,
            release_ar_queue=lambda g, ms: None,
        )
        pol = SimpleNamespace(
            routing_mode="dual_path" if use_pager else "sticky_least_loaded",
            preemption_mode="step_preemptive",
            cptg_architecture="bridge_mllm_dit",
            model_family="internvl_u",
            ar_tpot_slo_ms=101.4,
            gpu_queue_mode="fcfs",
            gpu_memory_quota_mib=12288.0,
            gpu_memory_fraction=None,
            use_tripool_vmm=True,
            use_expert_pager=use_pager,
            enable_dit_slo_preempt_guard=True,
            ar_ttft_slo_for=lambda **kw: 250.0,
        )

        async def _fake_rpc(gpu: int, cmd: dict[str, Any]) -> dict[str, Any]:
            del gpu, cmd
            return {"status": "ok", "preempted_mid_dit": True, "batched_width": 1, "queue_ms": 0.0}

        eng._rpc = _fake_rpc  # type: ignore[assignment]
        orig_ce_prof = ce_mod.default_operator_profile
        ce_mod.default_operator_profile = lambda: fake_prof  # type: ignore[assignment]
        try:
            _, mid = await eng._execute_ar_phase(pol, 0, "cb", turn, prepare_for_dit=False)
            assert mid is expect_mid_preempt
            if not expect_mid_preempt:
                assert eng._active_dit_slo_critical[0] == 2
        finally:
            ce_mod.default_operator_profile = orig_ce_prof
            topo_mod.default_operator_profile = orig_prof

    asyncio.run(_check_bridge_vmm_handoff(use_pager=False, expect_mid_preempt=True))
    asyncio.run(_check_bridge_vmm_handoff(use_pager=True, expect_mid_preempt=False))


def test_symmetric_nccl_32mib_chunking_and_double_buffered_gpu_events(monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-4 fairness: Both `dual_path` and `static_nccl_fission` unlock 32 MiB chunked streaming
    in `ClusterStateShipper` and double-buffered async GPU-Event NCCL in `WorkerRuntime`."""
    import sys
    from morphserve.engine.state_transfer import ClusterStateShipper, MIB

    # 1. `ClusterStateShipper` uses 32 MiB chunks symmetrically for both `dual_path` and `static_nccl_fission`.
    for route_mode in ("dual_path", "static_nccl_fission"):
        seen_chunks: list[tuple[str, int]] = []

        async def _rpc(rank: int, cmd: dict[str, Any]) -> dict[str, Any]:
            del rank
            op = str(cmd["op"])
            if "chunk_bytes" in cmd:
                seen_chunks.append((op, int(cmd["chunk_bytes"])))
            if op == "PIN_STREAM_CTX":
                return {"status": "ok", "stream_id": "s_1", "meta": {"total_bytes": 96 * MIB, "logical_bytes": 96 * MIB}}
            if op == "PREP_STREAM_RECV":
                return {"status": "ok", "recv_id": "r_1"}
            if op in ("STREAM_SEND_NCCL", "STREAM_RECV_NCCL"):
                return {"status": "ok", "ship_ms": 1.0}
            return {"status": "ok"}

        locks = [SimpleNamespace(release=lambda: None), SimpleNamespace(release=lambda: None)]
        shipper = ClusterStateShipper(
            rpc=_rpc,
            acquire_exclusive_gpu=lambda *a, **kw: asyncio.sleep(0),
            gpu_locks=locks,
            xfer_locks=[asyncio.Lock(), asyncio.Lock()],
            staging_sems=[asyncio.Semaphore(2), asyncio.Semaphore(2)],
            await_bg_release_ctx=lambda *a, **kw: asyncio.sleep(0),
            schedule_bg_release_ctx=lambda *a, **kw: None,
            schedule_bg_unpin_stream_ctx=lambda *a, **kw: None,
            supports_stream_transfer_fn=lambda _s, _d: True,
            cptg_architecture="tight_mot",
            routing_mode=route_mode,
            stream_threshold_bytes=64 * MIB,
            stream_chunk_bytes=64 * MIB,
        )

        async def _run_ship() -> None:
            async with shipper.nccl_transfer_guard(
                0, 1, "c_src", "c_dst", False, est_state_bytes=96 * MIB
            ) as res:
                assert res["status"] == "ok"

        asyncio.run(_run_ship())
        assert seen_chunks, f"expected chunked streaming RPCs for {route_mode}"
        assert all(cb == 32 * MIB for _, cb in seen_chunks), f"expected 32 MiB chunks for {route_mode}, got {seen_chunks}"

    # 2. `WorkerRuntime._stream_send_nccl` & `_stream_recv_nccl` use double-buffered async GPU-Event NCCL
    #    symmetrically for both `dual_path` and `static_nccl_fission`.
    class _FakeCudaByteTensor:
        def __init__(self, data: bytearray | memoryview, device: Any) -> None:
            self._mv = data if isinstance(data, memoryview) else memoryview(data)
            self.shape = (len(self._mv),)
            self.dtype = "torch.uint8"
            self.device = device
            self.is_cuda = True

        def numel(self) -> int:
            return len(self._mv)

        def __getitem__(self, slc: slice) -> "_FakeCudaByteTensor":
            return _FakeCudaByteTensor(self._mv[slc], self.device)

        def copy_(self, src: "_FakeCudaByteTensor", non_blocking: bool = False) -> None:
            del non_blocking
            self._mv[:] = src._mv

        def tobytes(self) -> bytes:
            return self._mv.tobytes()

    class _FakeEvent:
        _next_id = 100

        def __init__(self) -> None:
            _FakeEvent._next_id += 1
            self.cuda_event = _FakeEvent._next_id

        def record(self, stream: Any = None) -> None:
            del stream

        def synchronize(self) -> None:
            return None

    class _FakeStream:
        def __init__(self, device: Any = None) -> None:
            self.device = device
            self.wait_events: list[Any] = []

        def wait_event(self, ev: Any) -> None:
            self.wait_events.append(ev)

        def record_event(self) -> _FakeEvent:
            return _FakeEvent()

        def synchronize(self) -> None:
            return None

        def __enter__(self) -> "_FakeStream":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeCudaTorch:
        uint8 = "torch.uint8"

        @staticmethod
        def empty(shape: tuple[int, ...], dtype: str = "torch.uint8", device: Any = None) -> _FakeCudaByteTensor:
            del dtype
            n = 1
            for d in shape:
                n *= int(d)
            return _FakeCudaByteTensor(bytearray(n), device=device)

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def set_device(dev: Any) -> None:
                del dev

            @staticmethod
            def Stream(device: Any = None) -> _FakeStream:
                return _FakeStream(device=device)

            @staticmethod
            def Event() -> _FakeEvent:
                return _FakeEvent()

            @staticmethod
            def stream(s: _FakeStream) -> _FakeStream:
                return s

            @staticmethod
            def current_stream(device: Any = None) -> _FakeStream:
                return _FakeStream(device=device)

            @staticmethod
            def default_stream(device: Any = None) -> _FakeStream:
                return _FakeStream(device=device)

    fake_dev = SimpleNamespace(type="cuda", index=0)
    monkeypatch.setitem(sys.modules, "torch", _FakeCudaTorch)

    for route_mode in ("dual_path", "static_nccl_fission"):
        gpu_wait_sends: list[bool] = []
        gpu_wait_recvs: list[bool] = []
        sent_chunks: list[bytes] = []
        sync_calls = 0

        class _FakeMesh:
            def alloc_recv_u8(self, nbytes: int) -> _FakeCudaByteTensor:
                return _FakeCudaByteTensor(bytearray(nbytes), device=fake_dev)

            def wait_cuda_event(self, ev: Any) -> None:
                del ev

            def record_cuda_event(self, ev: Any) -> None:
                del ev

            def sync_transfer_stream(self) -> None:
                nonlocal sync_calls
                sync_calls += 1

            def send_u8(self, buf: Any, *, dst_rank: int, sync_stream: bool = True, ready_event: Any = None, use_gpu_wait: bool = False) -> float:
                del dst_rank, sync_stream, ready_event
                gpu_wait_sends.append(bool(use_gpu_wait))
                sent_chunks.append(buf.tobytes())
                return 0.5

            def recv_u8(self, nbytes: int, *, src_rank: int, sync_stream: bool = True, out_tensor: Any = None, ready_event: Any = None, use_gpu_wait: bool = False) -> tuple[Any, float]:
                del src_rank, sync_stream, ready_event
                gpu_wait_recvs.append(bool(use_gpu_wait))
                chunk = sent_chunks.pop(0)
                assert len(chunk) == nbytes
                out_tensor.copy_(_FakeCudaByteTensor(bytearray(chunk), device=fake_dev))
                return out_tensor, 0.5

        pol = SimpleNamespace(preemption_mode="non_preemptive", routing_mode=route_mode, cptg_architecture="tight_mot")
        ad = _FakeAdapter()
        ad.device = fake_dev
        rt = WorkerRuntime(rank=0, policy=pol, adapter=ad, peer_mesh=_FakeMesh(), ack_sink=lambda _: None)

        payload_src = bytearray((i * 17) & 0xFF for i in range(4096))
        src_view = _FakeCudaByteTensor(bytearray(payload_src), device=fake_dev)
        dst_view = _FakeCudaByteTensor(bytearray(4096), device=fake_dev)
        rt._stream_send_store["st1"] = ("c1", [src_view], None, 4096)
        rt._stream_recv_store["rv1"] = ("c2", None, [dst_view], {"total_bytes": 4096}, None)

        ack_s = rt._stream_send_nccl({"cmd_id": "s1", "stream_id": "st1", "dst_rank": 1, "chunk_bytes": 1024})
        ack_r = rt._stream_recv_nccl({"cmd_id": "r1", "recv_id": "rv1", "src_rank": 0, "chunk_bytes": 1024})
        assert ack_s["status"] == "ok" and ack_r["status"] == "ok"
        assert gpu_wait_sends == [True, True, True, True], f"expected double-buffered GPU-wait sends for {route_mode}"
        assert gpu_wait_recvs == [True, True, True, True], f"expected double-buffered GPU-wait recvs for {route_mode}"
        assert sync_calls == 2
        assert dst_view.tobytes() == bytes(payload_src)


def test_unified_vmm_stats_c_and_config_c_field_alignment() -> None:
    """Verify ctypes struct fields match C++ `UnifiedVmmStatsPod` & `MsVmmConfigC` additions."""
    from morphserve._core import MsVmmConfigC, UnifiedVmmStatsC

    stat_names = [f[0] for f in UnifiedVmmStatsC._fields_]
    assert stat_names[-4:] == [
        "kv_swap_in_sessions_total",
        "kv_swap_in_us_total",
        "kv_swap_in_p95_us",
        "expert_wait_us",
    ]
    cfg_names = [f[0] for f in MsVmmConfigC._fields_]
    assert cfg_names[-1] == "kv_vmm_only"


def test_r2_exact_ar_compute_charging_and_bounded_deferral_guard() -> None:
    """Fix 1 + Fix 2 coordinator seams: exact `ar_compute_ms` charging, fallback cap, and bounded-deferral override."""
    from morphserve.engine import cluster_engine as ce_mod
    from morphserve.engine.cluster_engine import MorphServeClusterEngine

    turn = SimpleNamespace(prompt="follow-up", image_paths=[], max_ar_tokens=20, height=512, width=512, dit_steps=20)
    fake_prof = SimpleNamespace(ar_prefill_ms=125.0, ar_tpot_ms=50.7)

    async def _run() -> None:
        eng = MorphServeClusterEngine.__new__(MorphServeClusterEngine)
        eng._active_dit_ranks = {0: 1}
        eng._active_dit_slo_critical = {0: 0}
        eng._active_dit_slack_budget_ms = {0: 5000.0}
        eng._active_dit_est_end_ms = {0: None}
        eng._active_dit_gen = {0: 1}
        eng._active_preemptions = {0: 0}
        eng._inflight_ar_on_gpu = {0: 0}
        eng._ar_drained_events = [asyncio.Event()]
        eng._gpu_locks = [SimpleNamespace(locked=lambda: False)]
        eng.router = SimpleNamespace(
            set_colocated_ar_count=lambda g, c: None,
            reserve_ar_queue=lambda g, ms: None,
            release_ar_queue=lambda g, ms: None,
            set_active_dit=lambda g, h, est: None,
        )
        pol = SimpleNamespace(
            routing_mode="dual_path",
            preemption_mode="layer_chunk",
            cptg_architecture="tight_mot",
            model_family="bagel",
            ar_tpot_slo_ms=101.4,
            gpu_queue_mode="memory_slack",
            gpu_memory_quota_mib=None,
            gpu_memory_fraction=None,
            use_tripool_vmm=True,
            use_expert_pager=True,
            enable_dit_slo_preempt_guard=True,
            ar_ttft_slo_for=lambda **kw: 2800.0,
        )

        orig_ce_prof = ce_mod.default_operator_profile
        ce_mod.default_operator_profile = lambda: fake_prof  # type: ignore[assignment]
        try:
            # 1) Fix 1: Exact `ar_compute_ms` is charged directly (NOT `dt_pre_ms` and NOT double-divided by `batched_width`).
            async def _rpc_exact(_gpu: int, _cmd: dict[str, Any]) -> dict[str, Any]:
                await asyncio.sleep(0.03)
                return {
                    "status": "ok", "preempted_mid_dit": True,
                    "batched_width": 2, "ar_compute_ms": 920.0, "queue_ms": 0.0,
                }

            eng._rpc = _rpc_exact  # type: ignore[assignment]
            res1, mid1 = await eng._execute_ar_phase(pol, 0, "c_exact", turn, prepare_for_dit=False)
            assert res1["status"] == "ok" and mid1 is True
            assert eng._active_dit_slack_budget_ms[0] == pytest.approx(5000.0 - 920.0, abs=1e-3)

            # 2) Fix 1 fallback: Missing `ar_compute_ms` caps charge at `min(dt_pre_ms / batched_w, est_ar_ms)`.
            eng._active_dit_slack_budget_ms[0] = 5000.0
            real_pc = ce_mod.time.perf_counter
            ticks = iter([100.0, 105.0, 105.0])  # Simulated 5000 ms interleaved wall clock

            async def _rpc_no_compute(_gpu: int, _cmd: dict[str, Any]) -> dict[str, Any]:
                return {"status": "ok", "preempted_mid_dit": True, "batched_width": 1, "queue_ms": 0.0}

            eng._rpc = _rpc_no_compute  # type: ignore[assignment]
            orig_pc = ce_mod.time.perf_counter
            ce_mod.time.perf_counter = lambda: next(ticks)  # type: ignore[assignment]
            try:
                _, mid_fb = await eng._execute_ar_phase(pol, 0, "c_fb", turn, prepare_for_dit=False)
            finally:
                ce_mod.time.perf_counter = orig_pc  # type: ignore[assignment]
            assert mid_fb is True
            # est_ar_ms = 50.7 * 20 = 1014.0 << 5000.0 wall-clock!
            assert eng._active_dit_slack_budget_ms[0] == pytest.approx(5000.0 - 1014.0, abs=1e-3)

            # 3) Fix 2: Bounded-deferral joint-SLO guard when `dit_slack_ok` is tight (`slack=500.0`).
            #    AR budget = 2800 ms -> max_defer_ms = min(3500, 0.5*2800) = 1400 ms.
            eng._rpc = _rpc_exact  # type: ignore[assignment]

            # 3a) Intact AR with rem_dit_ms = 12000 > 1400 -> overrides & preempts, while flagging slo_critical = 2!
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_slo_critical[0] = 0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 + 12000.0
            _, mid_override = await eng._execute_ar_phase(
                pol, 0, "c_ovr", turn, prepare_for_dit=False, session_slo_intact=True
            )
            assert mid_override is True
            assert eng._active_dit_slo_critical[0] == 2

            # 3b) Intact AR with rem_dit_ms = 900 <= 1400 -> defers cleanly.
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_slo_critical[0] = 0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 + 900.0
            _, mid_defer_short = await eng._execute_ar_phase(
                pol, 0, "c_short", turn, prepare_for_dit=False, session_slo_intact=True
            )
            assert mid_defer_short is False
            assert eng._active_dit_slo_critical[0] == 2

            # 3c) Fix C Bypass 1: Non-intact AR (`budget=2800 -> max_defer=min(5000, 0.8*2800)=2240 ms`)
            #     preempts when `rem_dit_ms > 2240` (preventing 15-38 s trap!) and defers when `<= 2240`.
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_slo_critical[0] = 0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 + 15000.0
            _, mid_non_intact_preempt = await eng._execute_ar_phase(
                pol, 0, "c_dead_pre", turn, prepare_for_dit=False, session_slo_intact=False
            )
            assert mid_non_intact_preempt is True
            assert eng._active_dit_slo_critical[0] == 2

            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_slo_critical[0] = 0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 + 2000.0
            _, mid_non_intact_defer = await eng._execute_ar_phase(
                pol, 0, "c_dead_def", turn, prepare_for_dit=False, session_slo_intact=False
            )
            assert mid_non_intact_defer is False
            assert eng._active_dit_slo_critical[0] == 2

            # 3d) Large AR budget (10000 ms): caps intact at 3500 ms and non-intact at 5000 ms.
            pol.ar_ttft_slo_for = lambda **kw: 10000.0
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 + 3000.0
            _, mid_cap_defer = await eng._execute_ar_phase(
                pol, 0, "c_cap_def", turn, prepare_for_dit=False, session_slo_intact=True
            )
            assert mid_cap_defer is False
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 + 4200.0
            _, mid_cap_preempt = await eng._execute_ar_phase(
                pol, 0, "c_cap_pre", turn, prepare_for_dit=False, session_slo_intact=True
            )
            assert mid_cap_preempt is True
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 + 4500.0
            _, mid_dead_cap_defer = await eng._execute_ar_phase(
                pol, 0, "c_dead_cap_def", turn, prepare_for_dit=False, session_slo_intact=False
            )
            assert mid_dead_cap_defer is False
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 + 5500.0
            _, mid_dead_cap_preempt = await eng._execute_ar_phase(
                pol, 0, "c_dead_cap_pre", turn, prepare_for_dit=False, session_slo_intact=False
            )
            assert mid_dead_cap_preempt is True

            # 3d2) Fix C Bypass 2: Overrunning active DiT (`est_end <= now_ms` with `_active_dit_ranks > 0`)
            #      MUST NOT clamp `rem_dit_ms` to 0.0 and trap arriving AR turns!
            eng._active_dit_ranks[0] = 1
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 - 2500.0
            _, mid_overrun_intact = await eng._execute_ar_phase(
                pol, 0, "c_over_intact", turn, prepare_for_dit=False, session_slo_intact=True
            )
            assert mid_overrun_intact is True
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 - 2500.0
            _, mid_overrun_dead = await eng._execute_ar_phase(
                pol, 0, "c_over_dead", turn, prepare_for_dit=False, session_slo_intact=False
            )
            assert mid_overrun_dead is True

            # Concurrent AR #2 arriving while AR #1 is already preempting an overrunning DiT MUST NOT be trapped
            # by AR #1's `reserved_end_shift` pushing an already-expired `est_end` slightly past `now_ms`!
            orig_rpc_over = eng._rpc
            gate_over = asyncio.Event()
            started_over = asyncio.Event()

            async def _rpc_overrun_hold(_gpu: int, cmd: dict[str, Any]) -> dict[str, Any]:
                if cmd.get("ctx_id") == "c_over_hold1":
                    started_over.set()
                    await gate_over.wait()
                return {"status": "ok", "preempted_mid_dit": True, "batched_width": 1, "ar_compute_ms": 1200.0, "queue_ms": 0.0}

            eng._rpc = _rpc_overrun_hold  # type: ignore[assignment]
            eng._active_dit_ranks[0] = 1
            eng._active_dit_slack_budget_ms[0] = 500.0
            overrun_end_ms = real_pc() * 1000.0 - 500.0
            eng._active_dit_est_end_ms[0] = overrun_end_ms
            t_hold1 = asyncio.create_task(
                eng._execute_ar_phase(pol, 0, "c_over_hold1", turn, prepare_for_dit=False, session_slo_intact=True)
            )
            await started_over.wait()
            # `est_end` MUST stay <= now_ms (unshifted) while AR #1 is in flight, so AR #2 also preempts!
            assert float(eng._active_dit_est_end_ms[0]) <= real_pc() * 1000.0
            _, mid_overrun_second = await eng._execute_ar_phase(
                pol, 0, "c_over_hold2", turn, prepare_for_dit=False, session_slo_intact=False
            )
            assert mid_overrun_second is True
            gate_over.set()
            _, mid_overrun_first = await t_hold1
            assert mid_overrun_first is True
            assert eng._active_dit_est_end_ms[0] == pytest.approx(overrun_end_ms, abs=1e-3)
            eng._rpc = orig_rpc_over  # type: ignore[assignment]
            # Without an active DiT (`_active_dit_ranks == 0`), stale `est_end <= now_ms` does NOT spuriously override.
            async def _noop_acquire(**_kw: Any) -> None:
                return None

            eng._active_dit_ranks[0] = 0
            eng._gpu_locks = [SimpleNamespace(locked=lambda: True, acquire=_noop_acquire, release=lambda: None)]
            eng._active_dit_slack_budget_ms[0] = 500.0
            eng._active_dit_est_end_ms[0] = real_pc() * 1000.0 - 2500.0
            _, mid_overrun_nodit = await eng._execute_ar_phase(
                pol, 0, "c_over_nodit", turn, prepare_for_dit=False, session_slo_intact=True
            )
            assert mid_overrun_nodit is False
            eng._active_dit_ranks[0] = 1
            eng._gpu_locks = [SimpleNamespace(locked=lambda: False)]

            # 3e) Mid-DiT preemption shifts `_active_dit_est_end_ms` forward by exact `ar_compute_ms`
            #     so subsequent intact ARs see true extended remaining DiT time (preventing stale-end starvation).
            pol.ar_ttft_slo_for = lambda **kw: 10000.0  # max_defer_ms = 3500.0
            base_end_ms = real_pc() * 1000.0 + 3000.0  # Initially 3000 ms remaining (<= 3500 ms)
            eng._active_dit_slack_budget_ms[0] = 5000.0
            eng._active_dit_est_end_ms[0] = base_end_ms

            async def _rpc_stall(_gpu: int, _cmd: dict[str, Any]) -> dict[str, Any]:
                return {"status": "ok", "preempted_mid_dit": True, "batched_width": 1, "ar_compute_ms": 1500.0, "queue_ms": 0.0}

            eng._rpc = _rpc_stall  # type: ignore[assignment]
            _, mid_stall = await eng._execute_ar_phase(
                pol, 0, "c_stall1", turn, prepare_for_dit=False, session_slo_intact=True
            )
            assert mid_stall is True
            assert eng._active_dit_est_end_ms[0] == pytest.approx(base_end_ms + 1500.0, abs=1e-3)
            # Now true remaining DiT time is ~4500 ms > 3500 ms: even with tight slack, next intact AR preempts!
            eng._active_dit_slack_budget_ms[0] = 500.0
            _, mid_after_stall = await eng._execute_ar_phase(
                pol, 0, "c_stall2", turn, prepare_for_dit=False, session_slo_intact=True
            )
            assert mid_after_stall is True

            # 3f) Non-mid-DiT completion rolls back `_active_dit_est_end_ms` shift, and NaN `ar_compute_ms` falls back cleanly.
            end_before_nomid = real_pc() * 1000.0 + 8000.0
            eng._active_dit_slack_budget_ms[0] = 5000.0
            eng._active_dit_est_end_ms[0] = end_before_nomid

            async def _rpc_nomid(_gpu: int, _cmd: dict[str, Any]) -> dict[str, Any]:
                return {"status": "ok", "preempted_mid_dit": False, "batched_width": 1, "ar_compute_ms": 999.0, "queue_ms": 0.0}

            eng._rpc = _rpc_nomid  # type: ignore[assignment]
            _, mid_no = await eng._execute_ar_phase(
                pol, 0, "c_nomid", turn, prepare_for_dit=False, session_slo_intact=True
            )
            assert mid_no is False
            assert eng._active_dit_est_end_ms[0] == pytest.approx(end_before_nomid, abs=1e-3)
            assert eng._active_dit_slack_budget_ms[0] == pytest.approx(5000.0, abs=1e-3)

            async def _rpc_nan(_gpu: int, _cmd: dict[str, Any]) -> dict[str, Any]:
                return {"status": "ok", "preempted_mid_dit": True, "batched_width": 1, "ar_compute_ms": float("nan"), "queue_ms": 0.0}

            eng._rpc = _rpc_nan  # type: ignore[assignment]
            eng._active_dit_slack_budget_ms[0] = 5000.0
            eng._active_dit_est_end_ms[0] = end_before_nomid
            _, mid_nan = await eng._execute_ar_phase(
                pol, 0, "c_nan", turn, prepare_for_dit=False, session_slo_intact=True
            )
            assert mid_nan is True
            assert eng._active_dit_slack_budget_ms[0] is not None and eng._active_dit_slack_budget_ms[0] <= 5000.0
            assert eng._active_dit_est_end_ms[0] is not None and eng._active_dit_est_end_ms[0] >= end_before_nomid

            # 4) `_exec_dit_on_locked_gpu` populates & restores `_active_dit_est_end_ms` and forwards `est_dit_ms`.
            seen_dit_cmds: list[dict[str, Any]] = []
            seen_end_during_rpc: list[float | None] = []

            async def _rpc_dit(_gpu: int, cmd: dict[str, Any]) -> dict[str, Any]:
                seen_dit_cmds.append(dict(cmd))
                seen_end_during_rpc.append(eng._active_dit_est_end_ms.get(0))
                return {"status": "ok"}

            eng.policy = pol
            eng._active_dit_est_end_ms = {0: None}
            eng._rpc = _rpc_dit  # type: ignore[assignment]
            dit_res = await eng._exec_dit_on_locked_gpu(
                0, "dit_ctx", turn, 0, save_tmp=None, ephemeral_gen_ctx=False,
                needs_return_ship=False, dit_slo_intact=True, dit_slo_slack_ms=4000.0,
                est_dit_ms=19073.2, guard_enabled=True,
            )
            assert dit_res["status"] == "ok"
            assert seen_dit_cmds[0]["est_dit_ms"] == pytest.approx(19073.2)
            assert seen_end_during_rpc[0] is not None
            assert eng._active_dit_est_end_ms[0] is None
        finally:
            ce_mod.default_operator_profile = orig_ce_prof

    asyncio.run(_run())


def test_vmm_fine_to_super_coalesces_native_suite_report_roundtrip() -> None:
    """Fix 4: Verify C++ `ctrl.aggregate_report` and Python `ClusterRunReport` natively serialize `vmm_fine_to_super_coalesces`."""
    from morphserve._core import control_rpc
    from morphserve.engine.cluster_engine import ClusterRunReport
    from morphserve.engine.config import EnginePolicyConfig

    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=2)
    outcomes = [
        {
            "session_id": "s0", "quadrant": "interleaved_co_creation", "arrival_offset_s": 1.0,
            "status": "ok", "e2e_ms": 6200.0, "active_jct_ms": 6200.0, "planned_turns": 1,
            "ar_ttfts_ms": [180.0], "ar_tpots_ms": [50.0, 52.0], "dit_turns_ms": [5000.0],
            "dit_turn_heights": [512], "dit_turn_steps": [20],
            "ar_slo_met": True, "dit_slo_met": True, "joint_slo_met": True,
        }
    ]
    worker_stats = [
        {"vmm_stats": {"super_to_fine_carves": 19, "fine_to_super_coalesces": 11}},
        {"vmm_stats": {"super_to_fine_carves": 8, "fine_to_super_coalesces": 6}},
    ]
    agg = control_rpc(
        "ctrl.aggregate_report",
        {
            "policy": pol.to_dict(), "suite_name": "suite_a_coalesce_test", "offered_qps": 0.4,
            "wall_seconds": 10.0, "host_shmem_delta_gib": 0.0, "outcomes": outcomes, "worker_stats": worker_stats,
        },
    )
    assert agg["vmm_super_to_fine_carves"] == 27
    assert agg["vmm_fine_to_super_coalesces"] == 17
    rep = ClusterRunReport.from_dict(agg)
    assert rep.vmm_super_to_fine_carves == 27
    assert rep.vmm_fine_to_super_coalesces == 17
    assert rep.to_dict()["vmm_fine_to_super_coalesces"] == 17


