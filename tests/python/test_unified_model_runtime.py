"""Seam 2 behavioral TDD suite: `GpuDeviceProbe`, `ModelBackendAdapter`, `TransferViewLease`, `UnifiedModelRuntime`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

MIB = 1024**2
GIB = 1024**3


def _make_policy(preset: str = "morphserve", num_gpus: int = 1, **overrides: Any) -> Any:
    from morphserve.engine.config import EnginePolicyConfig

    return EnginePolicyConfig.from_preset(preset, num_gpus=num_gpus, **overrides)


# ---------------------------------------------------------------------------
# 1. GpuDeviceProbe / FakeGpuDeviceProbe / CudaGpuDeviceProbe
# ---------------------------------------------------------------------------
def test_gpu_device_probe_protocols_and_fake_probe_accounting() -> None:
    from morphserve.models.device_probe import (
        CudaGpuDeviceProbe,
        FakeGpuDeviceProbe,
        GpuDeviceProbe,
    )

    cpu_probe = CudaGpuDeviceProbe(device="cpu", device_index=0)
    assert isinstance(cpu_probe, GpuDeviceProbe)
    assert cpu_probe.is_cuda is False
    assert cpu_probe.mem_get_info() == (0, 0)
    assert cpu_probe.memory_allocated() == 0
    assert cpu_probe.memory_reserved() == 0
    assert cpu_probe.max_memory_reserved() == 0
    assert cpu_probe.current_stream_ptr() == 0
    cpu_probe.set_memory_fraction(0.5)
    cpu_probe.empty_cache()
    cpu_probe.reset_peak_memory_stats()
    cpu_probe.synchronize_device()
    cpu_probe.synchronize_current_stream()

    fake = FakeGpuDeviceProbe(
        total_mib=40_442.0,
        free_mib=12_000.0,
        allocated_mib=14_000.0,
        reserved_mib=15_500.0,
        max_reserved_mib=16_000.0,
        device_index=2,
    )
    assert isinstance(fake, GpuDeviceProbe)
    assert fake.is_cuda is True
    assert fake.device_index == 2
    assert fake.mem_get_info() == (12_000 * MIB, 40_442 * MIB)
    assert fake.memory_allocated() == 14_000 * MIB
    assert fake.memory_reserved() == 15_500 * MIB
    assert fake.max_memory_reserved() == 16_000 * MIB

    fake.set_memory_fraction(0.625)
    assert fake.memory_fractions_set == [pytest.approx(0.625)]

    fake.empty_cache()
    assert fake.empty_cache_calls == 1
    # Unused 1,500 MiB returned to free driver headroom on empty_cache()
    assert fake.memory_reserved() == 14_000 * MIB
    assert fake.mem_get_info()[0] == 13_500 * MIB

    fake.synchronize_device()
    fake.synchronize_current_stream()
    assert fake.sync_calls == 2

    fake.reset_peak_memory_stats()
    assert fake.peak_resets == 1
    assert fake.max_memory_reserved() == 14_000 * MIB


# ---------------------------------------------------------------------------
# 2. Memory Plan Parity via UnifiedModelRuntime + FakeGpuDeviceProbe (NO monkeypatch!)
# ---------------------------------------------------------------------------
def test_unified_runtime_35gib_bagel_quota_memory_plan_no_monkeypatch() -> None:
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime
    from morphserve.vmm import SimulatedTriPoolBackend

    pol = _make_policy(
        "morphserve",
        num_gpus=8,
        gpu_memory_quota_mib=35.0 * 1024.0,
        super_pool_mib=12_544,
        fine_kv_pool_mib=1_920,
        allow_vmm_overflow=False,
        preemption_mode="non_preemptive",
    )
    probe = FakeGpuDeviceProbe(
        total_mib=40_442.0,
        free_mib=24_000.0,
        allocated_mib=15_500.0,
        reserved_mib=15_600.0,
    )
    backend = SyntheticModelAdapter(architecture="tight_mot", quota_reserve_kind="bagel", num_expert_layers=28, layer_stride_mib=448)
    captured_vmm_kwargs: dict[str, Any] = {}

    def _vmm_factory(**kw: Any) -> SimulatedTriPoolBackend:
        captured_vmm_kwargs.update(kw)
        return SimulatedTriPoolBackend(
            device=kw["device"],
            super_pool_mib=kw["super_pool_mib"],
            fine_kv_pool_mib=kw["fine_kv_pool_mib"],
            super_handle_mib=kw["super_handle_mib"],
            allow_overflow=kw["allow_overflow"],
            max_pool_bytes=kw.get("max_pool_bytes"),
            kv_vmm_only=kw.get("kv_vmm_only", False),
        )

    rt = UnifiedModelRuntime(rank=0, policy=pol, backend=backend, cuda_probe=probe, vmm_factory=_vmm_factory)
    try:
        rt.attach_expert_mirror(None, populate=True)
        info = rt.bind_runtime_resources()
        plan = info["memory_plan"]
        assert plan["quota_constrained"] is True
        assert plan["allow_overflow"] is False
        assert plan["super_pool_mib"] == 12_544
        assert plan["cuda_nccl_reserve_mib"] == pytest.approx(1408.0, abs=0.1)
        assert plan["vmm_physical_pool_mib"] == plan["super_pool_mib"] + plan["fine_kv_pool_mib"]
        assert plan["pytorch_cap_mib"] == pytest.approx(35.0 * 1024.0 - plan["vmm_physical_pool_mib"] - 1408.0, abs=0.2)
        assert captured_vmm_kwargs["allow_overflow"] is False
        assert captured_vmm_kwargs["max_pool_bytes"] == plan["vmm_physical_pool_mib"] * MIB
        # Memory fraction pushed directly via GpuDeviceProbe (ZERO torch.cuda monkeypatch!)
        assert len(probe.memory_fractions_set) == 1
        assert probe.memory_fractions_set[0] == pytest.approx(plan["pytorch_cap_mib"] / 40_442.0, abs=1e-4)
        # Reported PyTorch headroom reflects cap - reserved
        pt_free = rt.reported_pt_free_bytes()
        assert pt_free is not None
        assert pt_free == max(0, int(plan["pytorch_cap_mib"] * MIB) - probe.memory_reserved())
    finally:
        rt.close()


def test_unified_runtime_12gib_internvlu_quota_memory_plan_via_cpp_rpc() -> None:
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime
    from morphserve.vmm import SimulatedTriPoolBackend

    pol = _make_policy(
        "morphserve",
        num_gpus=8,
        model_family="internvl_u",
        gpu_memory_quota_mib=12.0 * 1024.0,
        super_pool_mib=4096,
        fine_kv_pool_mib=128,
        allow_vmm_overflow=False,
        preemption_mode="non_preemptive",
    )
    probe = FakeGpuDeviceProbe(
        total_mib=40_960.0,
        free_mib=36_000.0,
        allocated_mib=3_200.0,
        reserved_mib=3_200.0,
    )
    backend = SyntheticModelAdapter(
        architecture="bridge_mllm_dit",
        model_family="internvl_u",
        quota_reserve_kind="internvl_u",
        num_expert_layers=20,
        layer_stride_mib=192,
    )
    rt = UnifiedModelRuntime(rank=0, policy=pol, backend=backend, cuda_probe=probe, vmm_factory=SimulatedTriPoolBackend)
    try:
        rt.attach_expert_mirror(None, populate=True)
        info = rt.bind_runtime_resources()
        plan = info["memory_plan"]
        assert plan["quota_constrained"] is True
        assert plan["allow_overflow"] is False
        assert plan["super_pool_mib"] > 0
        assert len(probe.memory_fractions_set) == 1
        assert 0.05 <= probe.memory_fractions_set[0] <= 1.0
        stats = rt.memory_and_vmm_stats()
        assert stats["memory_plan"]["quota_constrained"] is True
    finally:
        rt.close()


def test_unified_runtime_40gb_elastic_floor_symmetry_with_fake_probe() -> None:
    """Both MorphServe (with pager) and Prism-WT (`kv_vmm_only`, no pager) share exact 2,816 MiB elastic floor."""
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime

    def _plan_for(preset: str, num_gpus: int, has_pager: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        pol = _make_policy(preset, num_gpus=num_gpus, preemption_mode="non_preemptive")
        probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=12_000.0, allocated_mib=28_000.0, reserved_mib=28_000.0)
        backend = SyntheticModelAdapter(
            architecture="tight_mot",
            quota_reserve_kind="bagel",
            num_expert_layers=28 if has_pager else 0,
            layer_stride_mib=448,
            emit_partition_specs=has_pager,
        )
        captured: dict[str, Any] = {}

        class _CapVmm:
            def __init__(self, **kw: Any) -> None:
                captured.update(kw)
                self.max_pool_bytes = int(kw.get("max_pool_bytes", 0))
                self.allow_overflow = bool(kw.get("allow_overflow", True))

            def stats_dict(self) -> dict[str, Any]:
                return {"pool_total_bytes": 0, "pool_free_bytes": 0}

            def register_expert(self, **_kw: Any) -> int:
                return 0

            def set_expert_layer_used_bytes(self, *_a: Any) -> None:
                pass

            def expert_layer_uint8_view(self, *_a: Any) -> memoryview:
                return memoryview(b"")

            def load_expert_layers_sync(self, *_a: Any) -> None:
                pass

            def expert_resident_count(self, *_a: Any) -> int:
                return 28

            def set_expert_pinned(self, *_a: Any) -> None:
                pass

            def shutdown(self) -> None:
                pass

        rt = UnifiedModelRuntime(rank=0, policy=pol, backend=backend, cuda_probe=probe, vmm_factory=_CapVmm)
        try:
            if has_pager:
                rt.attach_expert_mirror(None, populate=True)
            info = rt.bind_runtime_resources()
            return dict(info["memory_plan"]), captured
        finally:
            rt.close()

    plan_ms_1g, _ = _plan_for("morphserve", num_gpus=1, has_pager=True)
    plan_ms_8g, _ = _plan_for("morphserve", num_gpus=8, has_pager=True)
    plan_prism, cap_prism = _plan_for("prism_tetriserve_coloc", num_gpus=8, has_pager=False)

    assert plan_ms_1g["elastic_floor_mib"] == 2816
    assert plan_ms_8g["elastic_floor_mib"] == 768 + 2816
    assert plan_prism["elastic_floor_mib"] == 2816
    assert plan_prism["fine_kv_pool_mib"] == 1024
    assert plan_prism["max_pool_mib"] == pytest.approx(12_000.0 - 2816.0, abs=0.1)
    assert cap_prism["max_pool_bytes"] == (12_000 - 2816) * MIB


# ---------------------------------------------------------------------------
# 3. SimulatedTriPoolBackend + Pager + Pinning + LRU Eviction + Suite Reset
# ---------------------------------------------------------------------------
def test_unified_runtime_lru_eviction_respects_pins_and_drains_releases() -> None:
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime
    from morphserve.vmm import SimulatedTriPoolBackend

    pol = _make_policy(
        "morphserve",
        num_gpus=1,
        super_pool_mib=512,
        fine_kv_pool_mib=128,
        allow_vmm_overflow=False,
        use_idle_kv_swap=True,
        preemption_mode="non_preemptive",
    )
    probe = FakeGpuDeviceProbe(total_mib=40_960.0, free_mib=30_000.0, is_cuda=False)
    backend = SyntheticModelAdapter(
        architecture="tight_mot",
        num_expert_layers=4,
        layer_stride_mib=64,
        kv_turn_bytes=16 * MIB,
    )
    rt = UnifiedModelRuntime(rank=0, policy=pol, backend=backend, cuda_probe=probe, vmm_factory=SimulatedTriPoolBackend)
    try:
        rt.attach_expert_mirror(None, populate=True)
        rt.bind_runtime_resources()

        rt.prepare_turn("c1", {"prompt": "first"})
        rt.prepare_turn("c2", {"prompt": "second"})
        rt.prepare_turn("c3", {"prompt": "third"})

        # Pin oldest context c1 via streaming send -> c1 MUST NOT be evicted!
        meta, _views = rt.prepare_stream_send("c1", include_cfg_dup=False)
        assert meta["total_bytes"] > 0
        assert rt.is_context_pinned("c1") is True
        assert rt.is_context_pinned("c2") is False

        drained = {"calls": 0}

        def _drain_cb() -> int:
            drained["calls"] += 1
            return 0

        rt.set_release_drain_cb(_drain_cb)

        freed = rt.evict_idle_kv_to_host(1 << 40, exclude_ctx_ids=("c3",), reclaim_delta_bytes=16 * MIB)
        assert drained["calls"] >= 1
        assert freed >= 16 * MIB
        # c1 was pinned, c3 was excluded -> c2 (next oldest unpinned) MUST be evicted!
        assert backend.context_is_swapped("c1") is False
        assert backend.context_is_swapped("c2") is True
        assert backend.context_is_swapped("c3") is False

        # Unpin c1, then evicting again evicts c1!
        rt.finish_stream_send("c1", release_ctx=False)
        assert rt.is_context_pinned("c1") is False
        freed2 = rt.evict_idle_kv_to_host(1 << 40, exclude_ctx_ids=("c3",), reclaim_delta_bytes=16 * MIB)
        assert freed2 >= 16 * MIB
        assert backend.context_is_swapped("c1") is True

        # Using c2 again transparently restores it from host swap!
        ar_out = rt.decode_ar("c2", max_tokens=4)
        assert ar_out["tokens"] == 4
        assert backend.context_is_swapped("c2") is False

        # Residency alpha and suite reset (coalescing fine->super + clearing contexts)
        assert rt.set_residency_alpha(0.5) == pytest.approx(0.5, abs=0.05)
        alpha_after = rt.reset_for_new_suite()
        assert alpha_after == pytest.approx(1.0, abs=0.05)
        assert backend.context_ids() == []
    finally:
        rt.close()


def test_unified_runtime_recompute_eviction_and_needs_main_thread_recompute() -> None:
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.base import NeedsMainThreadRecomputeError
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime
    from morphserve.vmm import SimulatedTriPoolBackend

    pol = _make_policy(
        "morphserve_kv_recompute",
        num_gpus=1,
        super_pool_mib=512,
        fine_kv_pool_mib=128,
        allow_vmm_overflow=False,
        preemption_mode="non_preemptive",
    )
    backend = SyntheticModelAdapter(
        architecture="tight_mot",
        num_expert_layers=4,
        layer_stride_mib=64,
        kv_turn_bytes=16 * MIB,
    )
    rt = UnifiedModelRuntime(
        rank=0,
        policy=pol,
        backend=backend,
        cuda_probe=FakeGpuDeviceProbe(is_cuda=False),
        vmm_factory=SimulatedTriPoolBackend,
    )
    try:
        rt.attach_expert_mirror(None, populate=True)
        rt.bind_runtime_resources()
        rt.prepare_turn("c_rec", {"prompt": "remember me"})

        evicted = rt.evict_idle_kv_to_host(1 << 40, reclaim_delta_bytes=16 * MIB)
        assert evicted >= 16 * MIB

        # Stream send on a recompute-dropped context MUST raise NeedsMainThreadRecomputeError!
        with pytest.raises(NeedsMainThreadRecomputeError):
            rt.prepare_stream_send("c_rec", include_cfg_dup=False)

        # Decoding or ensure_ctx_resident transparently restores it
        restored_b = rt.ensure_ctx_resident("c_rec")
        assert restored_b >= 16 * MIB
        stats = rt.memory_and_vmm_stats()
        assert stats["kv_recompute_evictions"] >= 1
        assert stats["kv_recompute_restores"] >= 1
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 4. Deterministic Single-Retry OOM Protection & Overflow Trim Rules
# ---------------------------------------------------------------------------
def test_unified_runtime_single_retry_oom_reclaim_succeeds_and_caps_at_one_retry() -> None:
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.base import SyntheticOutOfMemoryError
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime
    from morphserve.vmm import SimulatedTriPoolBackend, VmmOutOfMemoryError

    pol = _make_policy(
        "morphserve",
        num_gpus=1,
        super_pool_mib=512,
        fine_kv_pool_mib=128,
        allow_vmm_overflow=False,
        use_idle_kv_swap=True,
        preemption_mode="non_preemptive",
    )
    probe = FakeGpuDeviceProbe(total_mib=40_960.0, free_mib=1024.0, allocated_mib=10_000.0, reserved_mib=10_256.0, is_cuda=True)
    backend = SyntheticModelAdapter(
        architecture="tight_mot",
        num_expert_layers=4,
        layer_stride_mib=64,
        kv_turn_bytes=16 * MIB,
    )
    rt = UnifiedModelRuntime(rank=0, policy=pol, backend=backend, cuda_probe=probe, vmm_factory=SimulatedTriPoolBackend)
    try:
        rt.attach_expert_mirror(None, populate=True)
        rt.bind_runtime_resources()
        rt.prepare_turn("c_idle", {"prompt": "idle resident"})

        # Inject a single transient OOM -> runtime evicts c_idle, retries ONCE, succeeds!
        backend.inject_oom_once(op="prepare_turn")
        nbytes = rt.prepare_turn("c_new", {"prompt": "new turn after oom"})
        assert nbytes >= 16 * MIB
        assert backend.context_is_swapped("c_idle") is True
        assert backend.has_context("c_new") is True

        # Inject 2 consecutive OOMs -> single retry fails on 2nd attempt and propagates OOM cleanly!
        rt.prepare_turn("c_idle2", {"prompt": "another idle"})
        backend.inject_oom_sequence(op="prepare_turn", count=2)
        with pytest.raises(SyntheticOutOfMemoryError):
            rt.prepare_turn("c_fail", {"prompt": "fails twice"})
        assert backend.has_context("c_fail") is False

        # Verify VmmOutOfMemoryError never trims VMM overflow, while CUDA OOM trims bounded 2048 MiB
        trim_calls: list[int] = []
        rt.vmm.release_free_overflow_bytes = lambda target=0: trim_calls.append(int(target)) or 0  # type: ignore[method-assign]
        rt.reclaim_for_oom(exc=VmmOutOfMemoryError("vmm full"))
        assert trim_calls == []
        rt.reclaim_for_oom(exc=RuntimeError("CUDA out of memory"))
        assert trim_calls == [2048 * MIB]
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 5. Unified TransferViewLease: Packed AND Chunked Streaming Round-Trip
# ---------------------------------------------------------------------------
def test_unified_runtime_transfer_view_lease_packed_and_streaming_round_trip() -> None:
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.base import copy_chunk_to_views, copy_views_to_chunk
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime
    from morphserve.vmm import SimulatedTriPoolBackend

    torch = pytest.importorskip("torch")
    pol = _make_policy(
        "morphserve",
        num_gpus=2,
        super_pool_mib=512,
        fine_kv_pool_mib=128,
        allow_vmm_overflow=False,
        use_idle_kv_swap=True,
        preemption_mode="non_preemptive",
    )

    def _mk(rank: int) -> UnifiedModelRuntime:
        b = SyntheticModelAdapter(architecture="tight_mot", num_expert_layers=4, layer_stride_mib=64, kv_turn_bytes=16 * MIB)
        r = UnifiedModelRuntime(
            rank=rank,
            policy=pol,
            backend=b,
            cuda_probe=FakeGpuDeviceProbe(is_cuda=False),
            vmm_factory=SimulatedTriPoolBackend,
        )
        r.attach_expert_mirror(None, populate=True)
        r.bind_runtime_resources()
        return r

    src, dst = _mk(0), _mk(1)
    try:
        src.prepare_turn("s_pack", {"prompt": "hello packed world"})
        packed = src.pack_state("s_pack", include_cfg_dup=False)
        assert packed.logical_bytes > 0
        restored_b = dst.unpack_state("s_pack_dst", packed.meta, packed.payload)
        assert restored_b == packed.logical_bytes
        ar_dst = dst.decode_ar("s_pack_dst", max_tokens=3)
        assert "hello packed world" in ar_dst["text"]

        # Chunked streaming transfer built atop the SAME TransferViewLease primitive!
        assert src.supports_stream_transfer() is True
        src.prepare_turn("s_stream", {"prompt": "hello stream world"})
        meta, send_views = src.prepare_stream_send("s_stream", include_cfg_dup=False)
        assert src.is_context_pinned("s_stream") is True
        partial, recv_views = dst.prepare_stream_recv("s_stream_dst", meta)
        assert dst.is_context_pinned("s_stream_dst") is True

        total_b = int(meta["total_bytes"])
        chunk_sz = max(16, total_b // 3)
        off = 0
        while off < total_b:
            n = min(chunk_sz, total_b - off)
            buf = torch.empty((n,), dtype=torch.uint8)
            assert copy_views_to_chunk(send_views, off, buf) == n
            assert copy_chunk_to_views(recv_views, off, buf) == n
            off += n

        committed_b = dst.commit_stream_recv("s_stream_dst", partial, meta)
        assert committed_b == int(meta["logical_bytes"])
        assert dst.is_context_pinned("s_stream_dst") is False

        src.finish_stream_send("s_stream", release_ctx=True)
        assert src.is_context_pinned("s_stream") is False
        assert src.backend.has_context("s_stream") is False

        ar_stream = dst.decode_ar("s_stream_dst", max_tokens=3)
        assert "hello stream world" in ar_stream["text"]

        # Abort stream recv cleans up and unpins cleanly
        partial_ab, _ = dst.prepare_stream_recv("s_aborted", meta)
        assert dst.is_context_pinned("s_aborted") is True
        dst.abort_stream_recv("s_aborted", partial_ab)
        assert dst.is_context_pinned("s_aborted") is False
        assert dst.backend.has_context("s_aborted") is False

        # Direct swapped-KV streaming (host-swapped without forcing swap-in)
        src.prepare_turn("s_direct", {"prompt": "swapped direct stream"})
        assert src.evict_idle_kv_to_host(1 << 40, exclude_ctx_ids=("s_pack",), reclaim_delta_bytes=16 * MIB) >= 16 * MIB
        assert src.backend.context_is_swapped("s_direct") is True
        d_meta, d_views = src.prepare_stream_send("s_direct", include_cfg_dup=False)
        assert src.is_context_pinned("s_direct") is True
        assert src._direct_swapped_stream_pins.get("s_direct", 0) == 1
        assert src.backend.context_is_swapped("s_direct") is True  # No swap-in!
        assert int(d_meta["total_bytes"]) == sum(int(v.numel()) for v in d_views)
        src.finish_stream_send("s_direct", release_ctx=False)
        assert src._direct_swapped_stream_pins.get("s_direct", 0) == 0
        assert src.is_context_pinned("s_direct") is False
    finally:
        src.close()
        dst.close()


# ---------------------------------------------------------------------------
# 6. Layer 2 WorkerRuntime Drop-In Compatibility
# ---------------------------------------------------------------------------
def test_unified_runtime_works_directly_with_layer2_worker_runtime() -> None:
    from morphserve.engine.worker_runtime import WorkerRuntime
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime
    from morphserve.vmm import SimulatedTriPoolBackend

    pol = _make_policy(
        "morphserve",
        num_gpus=1,
        super_pool_mib=512,
        fine_kv_pool_mib=128,
        allow_vmm_overflow=False,
        preemption_mode="layer_chunk",
    )
    backend = SyntheticModelAdapter(architecture="tight_mot", num_expert_layers=4, layer_stride_mib=64, kv_turn_bytes=8 * MIB)
    rt = UnifiedModelRuntime(
        rank=0,
        policy=pol,
        backend=backend,
        cuda_probe=FakeGpuDeviceProbe(is_cuda=False),
        vmm_factory=SimulatedTriPoolBackend,
    )
    rt.attach_expert_mirror(None, populate=True)
    rt.bind_runtime_resources()

    acks: list[dict[str, Any]] = []
    worker = WorkerRuntime(rank=0, policy=pol, adapter=rt, peer_mesh=None, ack_sink=acks.append)
    try:
        assert worker.supports_stream_transfer() is True
        worker._dispatch_main_cmd({"op": "PREP_DIT", "cmd_id": 1, "ctx_id": "w1", "prompt": "draw a sunset", "prepare_for_dit": True})
        assert acks[-1]["status"] == "ok" and acks[-1]["cmd_id"] == 1

        worker._dispatch_main_cmd({"op": "EXEC_DIT", "cmd_id": 2, "ctx_id": "w1", "height": 512, "width": 512, "dit_steps": 2})
        assert acks[-1]["status"] == "ok" and acks[-1]["cmd_id"] == 2

        worker._dispatch_main_cmd({"op": "PACK_CTX", "cmd_id": 3, "ctx_id": "w1", "include_cfg_dup": False})
        assert acks[-1]["status"] == "ok" and "packed_id" in acks[-1]

        worker._dispatch_main_cmd({"op": "GET_STATS", "cmd_id": 4})
        assert acks[-1]["status"] == "ok" and "vmm_stats" in acks[-1]

        worker._dispatch_main_cmd({"op": "RESET_SUITE", "cmd_id": 5})
        assert acks[-1]["status"] == "ok"
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 7. Concrete Adapters: VllmOmniBagelAdapter & InternVLUAdapter inside UnifiedModelRuntime
# ---------------------------------------------------------------------------
def test_vllm_omni_bagel_adapter_manifest_and_unified_runtime_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from morphserve.models.backend_seam import ModelBackendAdapter, StreamTransferBackend
    from morphserve.models.bagel_adapter import VllmOmniBagelAdapter
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime
    from tests.python.test_models_adapters import _build_bagel_stub

    pipe, cache_cls = _build_bagel_stub(torch)
    pol = _make_policy(
        "monolithic_dp",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_scoped_vae=False,
        use_module3_cow_loopback=True,
        preemption_mode="non_preemptive",
    )
    probe = FakeGpuDeviceProbe(is_cuda=False, device=torch.device("cpu"))
    backend = VllmOmniBagelAdapter(
        rank=0,
        policy=pol,
        bench_root=tmp_path,
        pipeline=pipe,
        naive_cache_cls=cache_cls,
        cuda_probe=probe,
    )
    assert isinstance(backend, ModelBackendAdapter)
    assert isinstance(backend, StreamTransferBackend)
    assert backend.manifest.architecture == "tight_mot"
    assert backend.manifest.model_family == "bagel"
    assert backend.manifest.supports_vmm_kv_cache is True
    assert backend.manifest.supports_stream_transfer is True
    assert backend.manifest.supports_cow_cfg is True
    assert backend.manifest.supports_gpu_loopback is True
    assert backend.manifest.quota_reserve_kind == "bagel"

    rt = UnifiedModelRuntime(rank=0, policy=pol, backend=backend, cuda_probe=probe)
    try:
        rt.bind_runtime_resources()
        assert backend._inner.budget is rt.budget
        assert backend._inner._ctx_lock is rt.budget._pin_lock
        kv_b = rt.prepare_turn("b1", {"prompt": "describe a cat"})
        assert kv_b > 0
        ar = rt.decode_ar("b1", max_tokens=2)
        assert ar["tokens"] >= 1

        # Packed round-trip via TransferViewLease
        packed = rt.pack_state("b1", include_cfg_dup=False)
        assert packed.logical_bytes > 0
        rt.unpack_state("b1_copy", packed.meta, packed.payload)
        assert backend.has_context("b1_copy")

        # Streaming round-trip via TransferViewLease
        meta, s_views = rt.prepare_stream_send("b1", include_cfg_dup=False)
        partial, r_views = rt.prepare_stream_recv("b1_stream", meta)
        for sv, rv in zip(s_views, r_views):
            rv.copy_(sv)
        committed = rt.commit_stream_recv("b1_stream", partial, meta)
        assert committed > 0
        rt.finish_stream_send("b1", release_ctx=False)
        assert backend.has_context("b1_stream")
    finally:
        rt.close()


def test_internvl_u_adapter_manifest_and_unified_runtime_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from morphserve.models.backend_seam import ModelBackendAdapter
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.internvl_u_adapter import InternVLUAdapter
    from morphserve.models.runtime import UnifiedModelRuntime

    class _StubImgProc:
        merge_size = 2
        patch_size = 16

    class _StubProc:
        image_gen_processor = _StubImgProc()

        def __call__(self, *, prompt: Any, image: Any = None, generation_mode: str = "text", **_kw: Any) -> dict[str, Any]:
            return {
                "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                "generation_flags": torch.tensor([[1]], dtype=torch.long),
            }

    class _StubVlm:
        def generate_hidden_states(self, **kw: Any) -> Any:
            return SimpleNamespace(hidden_states=torch.ones((1, 3, 8), dtype=torch.float32))

        def generate(self, **kw: Any) -> Any:
            return SimpleNamespace(generate_output=[torch.tensor([10, 11], dtype=torch.long)])

    class _StubPipe:
        device = torch.device("cpu")
        processor = _StubProc()
        vlm = _StubVlm()
        generation_decoder = None
        tokenizer = SimpleNamespace(
            pad_token_id=0,
            eos_token_id=2,
            unk_token_id=3,
            decode=lambda ids, skip_special_tokens=True: "internvl_ok",
        )

        def _generate(self, **kw: Any) -> Any:
            streamer = kw.get("streamer")
            if streamer is not None:
                streamer.put(torch.tensor([10]))
                streamer.put(torch.tensor([11]))
            return SimpleNamespace(generate_output=[torch.tensor([10, 11], dtype=torch.long)])

        def _prepare_diffusion_inputs(self, **kw: Any) -> dict[str, Any]:
            return {
                "prompt_embeds": kw["vlm_hidden_states"].clone(),
                "flags": kw["generation_flags"].clone(),
            }

    pol = _make_policy(
        "monolithic_dp",
        num_gpus=1,
        model_family="internvl_u",
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_scoped_vae=False,
        preemption_mode="non_preemptive",
    )
    probe = FakeGpuDeviceProbe(is_cuda=False, device=torch.device("cpu"))
    backend = InternVLUAdapter(rank=0, policy=pol, bench_root=tmp_path, pipeline=_StubPipe(), cuda_probe=probe)
    assert isinstance(backend, ModelBackendAdapter)
    assert backend.manifest.architecture == "bridge_mllm_dit"
    assert backend.manifest.model_family == "internvl_u"
    assert backend.manifest.supports_vmm_kv_cache is False
    assert backend.manifest.supports_stream_transfer is False
    assert backend.manifest.supports_cow_cfg is False
    assert backend.manifest.supports_gpu_loopback is False
    assert backend.manifest.quota_reserve_kind == "internvl_u"

    rt = UnifiedModelRuntime(rank=0, policy=pol, backend=backend, cuda_probe=probe)
    try:
        assert rt.supports_stream_transfer() is False
        rt.bind_runtime_resources()
        rt.prepare_turn("iv1", {"prompt": "hello internvl", "prepare_for_dit": False})
        ar = rt.decode_ar("iv1", max_tokens=2)
        assert ar["text"] == "internvl_ok"

        bridge_b = rt.prepare_turn("iv1", {"prompt": "draw bridge", "prepare_for_dit": True, "height": 64, "width": 64})
        assert bridge_b > 0
        packed = rt.pack_state("iv1", include_cfg_dup=False)
        assert packed.logical_bytes > 0
        unpacked_b = rt.unpack_state("iv1_dst", packed.meta, packed.payload)
        assert unpacked_b == packed.logical_bytes
        assert backend.has_context("iv1_dst")
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 8. Exports, Mid-DiT Preemption, 3-Way Partition Dispatch & Thread-Safe Pinning
# ---------------------------------------------------------------------------
def test_models_package_exports_all_seam_b_symbols() -> None:
    import morphserve.models as models_pkg

    expected = (
        "GpuDeviceProbe",
        "CudaGpuDeviceProbe",
        "FakeGpuDeviceProbe",
        "BackendManifest",
        "TransferViewLease",
        "RuntimeMemoryHooks",
        "SessionSlot",
        "ModelBackendAdapter",
        "StreamTransferBackend",
        "SyntheticModelAdapter",
        "UnifiedModelRuntime",
        "VllmOmniBagelAdapter",
        "InternVLUAdapter",
    )
    for sym in expected:
        assert hasattr(models_pkg, sym), f"Missing export {sym} in morphserve.models"
        assert sym in models_pkg.__all__, f"{sym} missing from morphserve.models.__all__"


def test_unified_runtime_mid_dit_preemption_and_concurrent_pin_eviction_safety() -> None:
    import threading
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime
    from morphserve.vmm import SimulatedTriPoolBackend

    pol = _make_policy(
        "morphserve",
        num_gpus=1,
        super_pool_mib=512,
        fine_kv_pool_mib=128,
        allow_vmm_overflow=False,
        use_idle_kv_swap=True,
        preemption_mode="layer_chunk",
    )
    backend = SyntheticModelAdapter(architecture="tight_mot", num_expert_layers=4, layer_stride_mib=64, kv_turn_bytes=8 * MIB)
    rt = UnifiedModelRuntime(
        rank=0,
        policy=pol,
        backend=backend,
        cuda_probe=FakeGpuDeviceProbe(is_cuda=False),
        vmm_factory=SimulatedTriPoolBackend,
    )
    try:
        rt.attach_expert_mirror(None, populate=True)
        rt.bind_runtime_resources()
        rt.prepare_turn("dit_ctx", {"prompt": "paint mountains", "prepare_for_dit": True})

        # Mid-DiT preemption callback execution
        urgent_queue = [{"cmd_id": 99, "ctx_id": "ar_urgent", "prompt": "urgent question", "max_ar_tokens": 3}]
        emitted_acks: list[dict[str, Any]] = []

        def _poll() -> list[dict[str, Any]]:
            if urgent_queue:
                return [urgent_queue.pop(0)]
            return []

        dit_out = rt.generate_dit(
            "dit_ctx",
            {"ctx_id": "dit_ctx", "height": 512, "width": 512, "dit_steps": 2},
            poll_preempt_cmds=_poll,
            emit_preempt_ack=emitted_acks.append,
        )
        assert dit_out["status"] == "ok"
        assert dit_out["yield_count"] == 1
        assert len(emitted_acks) == 1
        assert emitted_acks[0]["cmd_id"] == 99
        assert emitted_acks[0]["preempted_mid_dit"] is True

        # Concurrent stream-send pinning vs idle KV eviction race safety
        rt.prepare_turn("race_pinned", {"prompt": "keep pinned"})
        rt.prepare_turn("race_victim", {"prompt": "evictable victim"})
        errors: list[BaseException] = []
        pin_violations: list[bool] = []

        def _pin_worker() -> None:
            try:
                for _ in range(25):
                    rt.prepare_stream_send("race_pinned", include_cfg_dup=False)
                    was_direct_swapped = rt._direct_swapped_stream_pins.get("race_pinned", 0) > 0
                    if not was_direct_swapped:
                        # Must NEVER be evicted while actively pinned!
                        if backend.context_is_swapped("race_pinned"):
                            pin_violations.append(True)
                    rt.finish_stream_send("race_pinned", release_ctx=False)
            except BaseException as exc:
                errors.append(exc)

        def _evict_worker() -> None:
            try:
                for _ in range(25):
                    rt.evict_idle_kv_to_host(1 << 40, exclude_ctx_ids=("dit_ctx", "ar_urgent"), reclaim_delta_bytes=8 * MIB)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_pin_worker)
        t2 = threading.Thread(target=_evict_worker)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not errors, f"Concurrency errors: {errors}"
        assert not pin_violations, "Pinned context was evicted during active stream send!"
    finally:
        rt.close()


def test_unified_runtime_naive_offload_and_static_fission_partition_dispatch() -> None:
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime

    # Naive host offloader policy
    pol_naive = _make_policy("naive_host_offload", num_gpus=1, preemption_mode="non_preemptive")
    rt_naive = UnifiedModelRuntime(
        rank=0,
        policy=pol_naive,
        backend=SyntheticModelAdapter(architecture="tight_mot", num_expert_layers=2, layer_stride_mib=64),
        cuda_probe=FakeGpuDeviceProbe(is_cuda=False),
    )
    try:
        assert rt_naive.naive_offloader is not None
        assert rt_naive.pager is None
        assert rt_naive.fission_dropper is None
        rt_naive.bind_runtime_resources()
        assert rt_naive._memory_hooks is not None
        assert rt_naive._memory_hooks.naive_offloader is rt_naive.naive_offloader
    finally:
        rt_naive.close()

    # Static NCCL fission policy on `und` rank -> StaticFissionDropper
    pol_fission = _make_policy("static_nccl_fission", num_gpus=2, preemption_mode="non_preemptive")
    und_rank = pol_fission.static_und_ranks[0]
    rt_fission = UnifiedModelRuntime(
        rank=und_rank,
        policy=pol_fission,
        backend=SyntheticModelAdapter(architecture="tight_mot", num_expert_layers=2, layer_stride_mib=64),
        cuda_probe=FakeGpuDeviceProbe(is_cuda=False),
    )
    try:
        assert rt_fission.fission_dropper is not None
        assert rt_fission.pager is None
        assert rt_fission.naive_offloader is None
    finally:
        rt_fission.close()


def test_unified_runtime_propagates_secondary_naive_offloader_to_internvlu(tmp_path: Path) -> None:
    """Under quota-constrained `naive_host_offload`, `UnifiedModelRuntime` must propagate
    `secondary_naive_offloader` via `RuntimeMemoryHooks` to `InternVLUAdapter._inner.vlm_naive_offloader`
    and share `budget_coordinator`."""
    torch = pytest.importorskip("torch")
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.internvl_u_adapter import InternVLUAdapter
    from morphserve.models.runtime import UnifiedModelRuntime
    from tests.python.test_models_adapters import _build_internvlu_stub

    pol = _make_policy(
        "naive_host_offload",
        num_gpus=1,
        model_family="internvl_u",
        gpu_memory_quota_mib=12.0 * 1024.0,
        preemption_mode="non_preemptive",
    )
    pipe = _build_internvlu_stub(torch)
    probe = FakeGpuDeviceProbe(is_cuda=False, device=torch.device("cpu"))
    backend = InternVLUAdapter(rank=0, policy=pol, bench_root=tmp_path, pipeline=pipe, cuda_probe=probe)
    rt = UnifiedModelRuntime(rank=0, policy=pol, backend=backend, cuda_probe=probe)
    try:
        assert rt.naive_offloader is not None
        assert rt.secondary_naive_offloader is not None
        rt.bind_runtime_resources()
        assert rt._memory_hooks is not None
        assert rt._memory_hooks.secondary_naive_offloader is rt.secondary_naive_offloader
        assert backend._inner.vlm_naive_offloader is rt.secondary_naive_offloader
        assert backend._inner.budget is rt.budget
    finally:
        rt.close()


def test_vllm_omni_bagel_restore_context_accounting_and_store_delegation(tmp_path: Path) -> None:
    """(1) Host-bundle swap-out -> swap-in under `UnifiedModelRuntime(backend=VllmOmniBagelAdapter)`
    accurately updates `kv_host_swap_ins == 1` and decrements `kv_host_pinned_bytes == 0`;
    (2) `_RuntimeEvictableStoreAdapter` delegates `context_reclaimable_vmm_bytes`,
    `estimate_preempt_ar_demand_bytes`, and `estimate_preempt_ar_pt_headroom_bytes` to the backend."""
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_adapter import VllmOmniBagelAdapter
    from morphserve.models.bagel_context import BagelSessionContext
    from morphserve.models.device_probe import FakeGpuDeviceProbe
    from morphserve.models.runtime import UnifiedModelRuntime
    from tests.python.test_models_adapters import _build_bagel_stub

    pipe, cache_cls = _build_bagel_stub(torch)
    pol = _make_policy(
        "monolithic_dp",
        num_gpus=1,
        use_tripool_vmm=False,
        use_expert_pager=False,
        use_scoped_vae=False,
        use_idle_kv_swap=True,
        preemption_mode="non_preemptive",
    )
    probe = FakeGpuDeviceProbe(is_cuda=False, device=torch.device("cpu"))
    backend = VllmOmniBagelAdapter(
        rank=0, policy=pol, bench_root=tmp_path, pipeline=pipe, naive_cache_cls=cache_cls, cuda_probe=probe
    )
    rt = UnifiedModelRuntime(rank=0, policy=pol, backend=backend, cuda_probe=probe)
    try:
        rt.bind_runtime_resources()
        kv_b = rt.prepare_turn("s_host", {"prompt": "describe a bright star"})
        assert kv_b > 0

        # 1) Host-bundle swap-out -> swap-in accounting (zero leak!)
        evicted = rt.evict_idle_kv_to_host(1 << 40, reclaim_delta_bytes=1)
        assert evicted > 0
        assert backend.context_is_swapped("s_host") is True
        st_out = rt.memory_and_vmm_stats()
        assert st_out["kv_host_swap_outs"] == 1
        assert st_out["kv_host_swap_ins"] == 0
        assert st_out["kv_host_pinned_bytes"] == evicted

        restored_b = rt.ensure_ctx_resident("s_host")
        assert restored_b > 0
        assert backend.context_is_swapped("s_host") is False
        st_in = rt.memory_and_vmm_stats()
        assert st_in["kv_host_swap_outs"] == 1
        assert st_in["kv_host_swap_ins"] == 1
        assert st_in["kv_host_pinned_bytes"] == 0

        # 2) `_RuntimeEvictableStoreAdapter` delegation: VMM-reclaimable filtering & BAGEL AR demand!
        class _FakeVmmPkv:
            def __init__(self, *, uses_vmm: bool, mapped_b: int, thinking: bool, pinned: bool = False) -> None:
                self.uses_vmm_backing = uses_vmm
                self._mapped_b = mapped_b
                self.is_thinking = thinking
                self.is_pinned_active = pinned
                self.key_cache = [torch.zeros((8, 1, 4))]

            def mapped_bytes(self) -> int:
                return self._mapped_b

            def close(self, **_kw: Any) -> None:
                pass

        inner = backend._inner
        inner._ctx_store["vmm_think"] = BagelSessionContext(
            {"kv_lens": [8], "ropes": [8], "past_key_values": _FakeVmmPkv(uses_vmm=True, mapped_b=256 * MIB, thinking=True)}
        )
        inner._ctx_store["vmm_nonthink"] = BagelSessionContext(
            {"kv_lens": [8], "ropes": [8], "past_key_values": _FakeVmmPkv(uses_vmm=True, mapped_b=256 * MIB, thinking=False)}
        )
        inner._ctx_store["vmm_pinned"] = BagelSessionContext(
            {"kv_lens": [8], "ropes": [8], "past_key_values": _FakeVmmPkv(uses_vmm=True, mapped_b=256 * MIB, thinking=True, pinned=True)}
        )

        store = rt._evictable_store
        # Non-VMM context (`s_host` uses `_FallbackNaiveCache`) MUST report 0 reclaimable VMM bytes!
        assert store.context_reclaimable_vmm_bytes("s_host", auto_swap=True) == 0
        # Pinned VMM context MUST report 0 reclaimable VMM bytes!
        assert store.context_reclaimable_vmm_bytes("vmm_pinned", auto_swap=True) == 0
        # Non-thinking VMM context MUST report 0 when `auto_swap=False`, and 256 MiB when `auto_swap=True`!
        assert store.context_reclaimable_vmm_bytes("vmm_nonthink", auto_swap=False) == 0
        assert store.context_reclaimable_vmm_bytes("vmm_nonthink", auto_swap=True) == 256 * MIB
        # Thinking VMM context reports exact mapped_bytes!
        assert store.context_reclaimable_vmm_bytes("vmm_think", auto_swap=False) == 256 * MIB

        # BAGEL exact AR demand (`112 MiB` text, `784 MiB` 1-img, `1120 MiB` 3-img) & PT headroom (`768`/`384 MiB`)
        assert rt.budget.estimate_preempt_ar_demand_bytes({"ctx_id": "new_txt", "prompt": "hi"}) == 112 * MIB
        assert rt.budget.estimate_preempt_ar_demand_bytes({"ctx_id": "new_1img", "image_paths": ["a.png"]}) == 784 * MIB
        assert rt.budget.estimate_preempt_ar_demand_bytes({"ctx_id": "new_3img", "image_paths": ["a", "b", "c"]}) == 1120 * MIB
        assert rt.budget.estimate_preempt_ar_pt_headroom_bytes({"ctx_id": "new_txt", "prompt": "hi"}) == 384 * MIB
        assert rt.budget.estimate_preempt_ar_pt_headroom_bytes({"ctx_id": "new_1img", "image_paths": ["a.png"]}) == 768 * MIB
    finally:
        rt.close()

