"""Interface tests for pybind11 `_control`/`_vmm`, `config`, `TriPoolVmm`, `VmmKvCache`, `ExpertPager`, and `HbmBudgetManager`."""

from __future__ import annotations

import threading
from typing import Any

import pytest
import torch
import torch.nn as nn

from crossfade import control_ext, vmm_ext
from crossfade.config import MIB, ClusterConfig, PreemptConfig, TopologySpec, VmmConfig
from crossfade.memory import (
    AllocatorScopeCollisionError,
    HbmBudgetManager,
    ModelMemoryProfile,
    auto_super_handle_mib,
    compute_vmm_max_pool_bytes,
    resolve_vmm_pool_sizes,
)
from crossfade.telemetry import is_oom_exception, percentile
from crossfade.vmm import (
    ExpertPager,
    ExpertPartitionSpec,
    H2dLock,
    NumaMirror,
    PeerTransport,
    TriPoolVmm,
    VmmKvCache,
    build_layer_pack_plans,
)


def test_control_and_vmm_extensions_load_independently() -> None:
    c = control_ext()
    v = vmm_ext()
    assert c is not None and v is not None

    edf = c.EdfScheduler(100.0, 0)
    assert edf.predicted_ar_step_ms(1) == 0.0
    assert float(edf.record_segment_sample(c.SegmentKind.LAYER, 10.0, 1024)) == pytest.approx(10.0)
    assert float(edf.predicted_segment_ms(c.SegmentKind.LAYER, 2304)) == pytest.approx(22.5)
    assert float(edf.record_ar_batch_sample(20.0, 1)) == pytest.approx(20.0)
    assert float(edf.record_ar_batch_sample(32.0, 4)) == pytest.approx(32.0)
    assert float(edf.predicted_ar_step_ms(4)) == pytest.approx(32.0)
    assert 1 <= int(edf.analytical_max_batch(-1.0, 0)) <= 16

    cpp_cfg = VmmConfig(super_pool_mib=16, fine_kv_pool_mib=8, super_handle_mib=8, allow_overflow=False).to_cpp(
        device=0, simulated=True
    )
    raw = v.TriPoolVMM.create(cpp_cfg)
    try:
        snap = raw.stats()
        assert snap.pool_total_bytes == 24 * MIB
        assert snap.pool_free_bytes == 24 * MIB
    finally:
        raw.shutdown()


def test_vmm_oom_maps_to_typed_exception() -> None:
    oom_cls = vmm_ext().VmmOutOfMemoryError
    assert issubclass(oom_cls, MemoryError)
    assert is_oom_exception(oom_cls("pool exhausted"))
    assert is_oom_exception(RuntimeError("CUDA out of memory"))
    assert not is_oom_exception(ValueError("bad shape"))

    cfg = VmmConfig(super_pool_mib=2, fine_kv_pool_mib=2, super_handle_mib=2, allow_overflow=False)
    vmm = TriPoolVmm(cfg, device=0, simulated=True)
    try:
        rid = vmm.kv_region_alloc(64 * MIB, 0)
        with pytest.raises(oom_cls):
            vmm.kv_region_ensure(rid, 32 * MIB)
    finally:
        vmm.close()


def test_config_roundtrip_and_topology_helpers() -> None:
    topo = TopologySpec.a100_default(num_gpus=16, gpus_per_node=8)
    assert topo.same_node(0, 7)
    assert not topo.same_node(0, 8)
    assert topo.half_group_id(0) == 0
    assert topo.half_group_id(4) == 1
    assert topo.half_group_id(8) == 2
    assert topo.intra_half_cap_gbps == 19.67
    assert topo.inter_socket_cap_gbps == 9.98
    assert topo.inter_node_cap_gbps == 1.12
    assert TopologySpec.from_dict(topo.to_dict()) == topo

    c = control_ext()
    rc = c.RouterConfig()
    assert hasattr(rc, "use_live_contention")
    assert not hasattr(rc, "overlap_efficiency") and not hasattr(rc, "map_overhead_ms_full")
    ws = c.WorkerState()
    assert not hasattr(ws, "p2p_concurrent_links") and not hasattr(ws, "active_h2d_transfers") and not hasattr(ws, "role")
    vc = vmm_ext().VmmConfig()
    assert not hasattr(vc, "kv_swap_high_watermark") and not hasattr(vc, "kv_swap_low_watermark")
    assert not hasattr(vc, "kv_swap_min_idle_s") and not hasattr(vc, "kv_va_gib")
    assert VmmConfig().super_handle_mib == 0 and VmmConfig().super_pool_mib == 0 and VmmConfig().fine_kv_pool_mib == 0

    cfg = ClusterConfig(
        name="custom",
        num_gpus=8,
        model_family="internvl_u",
        routing_mode="dual_path",
        use_live_contention=False,
        initial_alphas=((0, 0.0), (1, 0.0), (2, 1.0)),
        vmm=VmmConfig(super_pool_mib=6656, fine_kv_pool_mib=32, super_handle_mib=16, allow_overflow=False),
        preempt=PreemptConfig(mode="step_preemptive", tpot_slo_ms=80.0),
    )
    assert cfg.resolved_arch == "bridge_mllm_dit"
    assert VmmConfig().batch_invariant_decode is True
    assert PreemptConfig().max_ar_batch_size is None
    assert ClusterConfig.from_dict(cfg.to_dict()) == cfg


@pytest.mark.parametrize(
    ("vals", "pct", "expected"),
    [
        ([], 50.0, 0.0),
        ([10.0], 95.0, 10.0),
        ([10.0, 20.0, 30.0, 40.0], 50.0, 25.0),
        ([10.0, 20.0, 30.0, 40.0], 100.0, 40.0),
    ],
)
def test_percentile_table(vals: list[float], pct: float, expected: float) -> None:
    assert percentile(vals, pct) == expected


def test_tripool_vmm_kv_cache_swap_and_direct_stream_view() -> None:
    cfg = VmmConfig(super_pool_mib=16, fine_kv_pool_mib=16, super_handle_mib=8, allow_overflow=False)
    vmm = TriPoolVmm(cfg, device=0, simulated=True)
    cache = VmmKvCache(num_layers=2, vmm=vmm, max_va_bytes_per_tensor=4 * MIB)
    try:
        k0 = torch.randn(4, 2, 16, dtype=torch.float32)
        v0 = torch.randn(4, 2, 16, dtype=torch.float32)
        cache.append_layer(0, k0, v0)
        cache.append_layer(1, k0 * 2.0, v0 * 2.0)
        assert cache.seq_len() == 4
        assert cache.logical_bytes() == 4 * k0.numel() * k0.element_size()

        freed = cache.swap_out()
        assert freed > 0
        assert cache.is_swapped
        views = cache.collect_direct_stream_views()
        assert len(views) == 4
        assert all(ptr != 0 and nb > 0 for ptr, nb in views)

        cache.ensure_resident()
        assert not cache.is_swapped
        cache.truncate(2)
        assert cache.seq_len() == 2
    finally:
        cache.close()
        vmm.close()


def test_numa_mirror_h2d_lock_and_tcp_transport_roundtrip(tmp_path: Any) -> None:
    mirror = NumaMirror.create(64 * 1024, numa_node=0, name="cf_test_mirror")
    try:
        payload = b"crossfade-numa-mirror-bytes" * 16
        mirror.write(512, payload)
        assert mirror.read(512, len(payload)) == payload
        assert mirror.info()["nbytes"] >= 64 * 1024
        u8 = mirror.as_uint8_tensor()
        assert bytes(u8[512 : 512 + len(payload)].tolist()) == payload
    finally:
        mirror.close()

    h2d = H2dLock(TopologySpec.a100_default(4, 4), max_concurrent_per_half=1)
    try:
        with h2d.slot(0):
            pass
    finally:
        h2d.close()

    h2d_fp = H2dLock(
        TopologySpec.a100_default(4, 4),
        max_concurrent_per_half=1,
        lock_dir=str(tmp_path / "h2d_locks"),
        cross_process=True,
    )
    try:
        assert h2d_fp.cross_process is True
        with h2d_fp.slot(0):
            with h2d_fp.process_slot(2) as gid:
                assert gid == 1
    finally:
        h2d_fp.close()

    t0 = PeerTransport.create_tcp(rank=0, world_size=2, bind_host="127.0.0.1")
    t1 = PeerTransport.create_tcp(rank=1, world_size=2, bind_host="127.0.0.1")
    try:
        t0.set_peer(1, "127.0.0.1", t1.bound_port)
        t1.set_peer(0, "127.0.0.1", t0.bound_port)
        msg = bytes(range(256)) * 64
        out_box: list[bytes] = []

        def _recv() -> None:
            data, _ms = t1.recv_bytes(len(msg), src_rank=0)
            out_box.append(data)

        th = threading.Thread(target=_recv)
        th.start()
        t0.send_bytes(msg, dst_rank=1)
        th.join(timeout=5.0)
        assert out_box == [msg]
    finally:
        t0.close()
        t1.close()


def test_expert_pager_binds_evicts_and_reloads() -> None:
    layers = nn.ModuleList([nn.Linear(32, 32) for _ in range(4)])
    plans, stride_b = build_layer_pack_plans(layers, super_handle_mib=4)
    spec = ExpertPartitionSpec(name="test_exp", plans=plans, layer_stride_bytes=stride_b, hook_modules=list(layers))

    cfg = VmmConfig(super_pool_mib=24, fine_kv_pool_mib=4, super_handle_mib=4, allow_overflow=False)
    vmm = TriPoolVmm(cfg, device=0, simulated=True)
    pager = ExpertPager(spec, numa_node=0)
    try:
        pager.bind(vmm, populate_mirror=True, initial_alpha=0.5)
        assert pager.resident_alpha() == 0.5
        with pager.generation_mode(async_prefetch=False) as stall_ms:
            assert stall_ms >= 0.0
            assert pager.resident_alpha() == 1.0
        pager.evict_all()
        assert pager.resident_alpha() == 0.0
    finally:
        pager.close()
        vmm.close()


def test_real_cuda_tripool_three_arenas_end_to_end(tmp_path: Any) -> None:
    if not torch.cuda.is_available():
        return

    cfg = VmmConfig(
        super_pool_mib=64,
        fine_kv_pool_mib=16,
        super_handle_mib=8,
        transient_va_gib=1,
        allow_overflow=False,
    )
    vmm = TriPoolVmm(cfg, device=0, simulated=False)
    cache = VmmKvCache(num_layers=2, vmm=vmm, max_va_bytes_per_tensor=8 * MIB)
    h2d = H2dLock(TopologySpec.a100_default(2, 2), max_concurrent_per_half=1, lock_dir=str(tmp_path / "locks"))
    layers = nn.ModuleList([nn.Linear(256, 256, device="cuda:0", dtype=torch.bfloat16) for _ in range(4)])
    plans, stride_b = build_layer_pack_plans(layers, super_handle_mib=8)
    spec = ExpertPartitionSpec(name="cuda_exp", plans=plans, layer_stride_bytes=stride_b, hook_modules=list(layers))
    pager = ExpertPager(spec, numa_node=0)
    try:
        k0 = torch.randn(4, 2, 32, device="cuda:0", dtype=torch.bfloat16)
        v0 = torch.randn(4, 2, 32, device="cuda:0", dtype=torch.bfloat16)
        k1 = torch.randn(4, 2, 32, device="cuda:0", dtype=torch.bfloat16)
        v1 = torch.randn(4, 2, 32, device="cuda:0", dtype=torch.bfloat16)
        cache.append_layer(0, k0, v0)
        cache.append_layer(0, k1, v1)
        k_expected = torch.cat([k0, k1], dim=0)
        v_expected = torch.cat([v0, v1], dim=0)
        rid_k0 = cache._regions[("k", 0)]
        assert cache.key_cache[0].is_cuda
        assert cache.key_cache[0].data_ptr() == vmm.kv_region_va(rid_k0)
        assert torch.equal(cache.key_cache[0], k_expected)

        freed = cache.swap_out()
        assert freed > 0 and cache.is_swapped
        assert dict.get(cache.key_cache, 0) is None
        assert cache.seq_len() == 8
        assert len(cache.collect_direct_stream_views()) == 2

        cache.ensure_resident()
        assert not cache.is_swapped
        assert cache.key_cache[0].data_ptr() == vmm.kv_region_va(rid_k0)
        assert torch.equal(cache.key_cache[0], k_expected)
        assert torch.equal(cache.value_cache[0], v_expected)

        assert vmm.has_pluggable_allocator
        with vmm.transient_scope():
            scratch = torch.ones((16 * MIB,), dtype=torch.uint8, device="cuda:0")
            assert vmm.stats().transient_live_allocs >= 1
            out_sum = int(scratch[:1024].sum().item())
            del scratch
        assert out_sum == 1024
        assert vmm.stats().transient_live_allocs == 0

        x = torch.randn(2, 256, device="cuda:0", dtype=torch.bfloat16)
        y_ref = x
        for lyr in layers:
            y_ref = lyr(y_ref)
        y_ref = y_ref.clone()

        pager.bind(vmm, populate_mirror=True, initial_alpha=0.5, pacer=h2d)
        eid = pager.expert_id
        assert pager.resident_alpha() == 0.5
        for lidx, plan in enumerate(spec.plans):
            base_va = vmm.expert_layer_va(eid, lidx)
            for ps in plan.params:
                assert ps.param_ref.data_ptr() == base_va + ps.offset

        hooks_before = len(pager._hook_handles)
        pager.bind(vmm, populate_mirror=False, initial_alpha=1.0)
        assert pager.expert_id == eid and len(pager._hook_handles) == hooks_before

        pager.evict_all()
        assert pager.resident_alpha() == 0.0
        with pager.generation_mode(async_prefetch=True):
            y_reloaded = x
            for lyr in layers:
                y_reloaded = lyr(y_reloaded)
        assert pager.resident_alpha() == 1.0
        assert torch.equal(y_reloaded, y_ref)
    finally:
        pager.close()
        h2d.close()
        cache.close()
        vmm.close()


def test_budget_manager_pins_reclaims_scoped_vae_and_allocator_scopes() -> None:
    cfg = VmmConfig(super_pool_mib=16, fine_kv_pool_mib=16, super_handle_mib=8, allow_overflow=False, kv_eviction_mode="swap")
    vmm = TriPoolVmm(cfg, device=0, simulated=True)
    mgr = HbmBudgetManager(cfg, ModelMemoryProfile(model_family="synthetic"), vmm=vmm)
    c_pinned = VmmKvCache(2, vmm=vmm)
    c_idle = VmmKvCache(2, vmm=vmm)
    try:
        t = torch.ones(4, 2, 16, dtype=torch.float32)
        c_pinned.append_layer(0, t, t)
        c_idle.append_layer(0, t, t)
        mgr.register_cache("pinned", c_pinned)
        mgr.register_cache("idle", c_idle)

        with mgr.pin_context("pinned"):
            assert mgr.is_pinned("pinned") and not mgr.is_pinned("idle")
            reclaimed = mgr.reclaim_headroom(1 * MIB)
            assert reclaimed > 0
            assert c_idle.is_swapped and not c_pinned.is_swapped
        assert not mgr.is_pinned("pinned")
    finally:
        c_pinned.close()
        c_idle.close()
        vmm.close()

    # Scoped-VAE clone + Arena-2 unmap
    cfg2 = VmmConfig(super_pool_mib=16, fine_kv_pool_mib=8, super_handle_mib=8, allow_overflow=False, use_scoped_vae=True)
    vmm2 = TriPoolVmm(cfg2, device=0, simulated=True)
    prof2 = ModelMemoryProfile(model_family="bagel", cuda_nccl_reserve_mib=1408.0, force_scope_vae=True)
    mgr2 = HbmBudgetManager(cfg2, prof2, vmm=vmm2)
    try:
        src = torch.arange(16, dtype=torch.float32)
        out = mgr2.scoped_vae_call(lambda x: x + 1.0, src, is_decode=True, height=1024, width=1024)
        assert torch.equal(out, src + 1.0)
        assert mgr2.vae_scope_calls == 1
        assert vmm2.stats().transient_live_allocs == 0
    finally:
        vmm2.close()

    # Quota summary + allocator scope fraction lift + collision guard + direct_swapped pin
    qcfg = VmmConfig(super_pool_mib=12544, fine_kv_pool_mib=1920, gpu_memory_quota_mib=35840.0)
    qmgr = HbmBudgetManager(qcfg, ModelMemoryProfile(model_family="bagel", cuda_nccl_reserve_mib=1408.0))
    summary = qmgr.compute_quota_summary()
    assert summary["quota_mib"] == 35840.0
    assert summary["vmm_pool_mib"] == 14464.0
    assert summary["pt_cap_mib"] == 19968.0
    assert qmgr.pt_quota_fraction is not None and 0.4 < qmgr.pt_quota_fraction < 0.6
    assert compute_vmm_max_pool_bytes(qcfg, qmgr.profile) == int((35840.0 - 1408.0) * MIB)

    acfg = VmmConfig(
        super_pool_mib=16, fine_kv_pool_mib=16, super_handle_mib=8, allow_overflow=False, gpu_memory_quota_mib=1024.0
    )
    avmm = TriPoolVmm(acfg, device=0, simulated=True)
    amgr = HbmBudgetManager(
        acfg,
        ModelMemoryProfile(model_family="bagel", cuda_nccl_reserve_mib=128.0),
        vmm=avmm,
        simulated=True,
        total_device_bytes=2048 * MIB,
    )
    try:
        assert amgr.pt_quota_fraction is not None
        base_frac = amgr.pt_quota_fraction
        amgr.allocator.applied_fractions.clear()
        with avmm.transient_scope():
            assert amgr.allocator.is_in_transient_scope()
            assert amgr.allocator.applied_fractions == [1.0]
            with pytest.raises(AllocatorScopeCollisionError):
                with amgr.allocator.allocator_scope("vllm_cumem"):
                    pass
            before_sup = amgr.allocator.suppressed_empty_cache_calls
            amgr.flush_torch_cache()
            assert amgr.allocator.suppressed_empty_cache_calls == before_sup + 1
        assert not amgr.allocator.is_in_transient_scope()
        assert amgr.allocator.applied_fractions[-1] == base_frac

        ep0 = amgr.pin_release_epoch
        with amgr.pin_context("ctx_s", direct_swapped=True):
            assert amgr.is_pinned("ctx_s") and amgr.is_direct_swapped_pinned("ctx_s")
        assert not amgr.is_pinned("ctx_s") and amgr.pin_release_epoch == ep0 + 1
    finally:
        avmm.close()


def test_t2_zero_knob_auto_pool_sizing_driver_calibration_and_full_oom_reclaim() -> None:
    assert auto_super_handle_mib([445 * MIB] * 28) == 64
    assert auto_super_handle_mib([195 * MIB] * 20) == 16
    assert auto_super_handle_mib([12 * MIB] * 4) == 4
    assert auto_super_handle_mib([5 * MIB] * 4) == 2

    auto_bagel = resolve_vmm_pool_sizes(
        VmmConfig(super_pool_mib=0, fine_kv_pool_mib=0, super_handle_mib=0),
        total_mirror_bytes=12446 * MIB,
        default_ar_demand_bytes=112 * MIB,
        preferred_super_handle_mib=64,
    )
    assert auto_bagel.super_handle_mib == 64
    assert auto_bagel.super_pool_mib == 12480
    assert auto_bagel.fine_kv_pool_mib == 112

    auto_ivlu = resolve_vmm_pool_sizes(
        VmmConfig(super_pool_mib=0, fine_kv_pool_mib=0, super_handle_mib=0, gpu_memory_quota_mib=12288.0),
        total_mirror_bytes=(3900 + 8000) * MIB,
        default_ar_demand_bytes=112 * MIB,
        vmm_kv_demand_bytes=0,
        vmm_super_demand_bytes=8000 * MIB,
        preferred_super_handle_mib=16,
    )
    assert auto_ivlu.super_handle_mib == 16 and auto_ivlu.fine_kv_pool_mib == 0 and auto_ivlu.super_pool_mib == 8000

    explicit_cfg = resolve_vmm_pool_sizes(
        VmmConfig(super_pool_mib=8192, fine_kv_pool_mib=32, super_handle_mib=2),
        total_mirror_bytes=4352 * MIB,
        default_ar_demand_bytes=112 * MIB,
        preferred_super_handle_mib=16,
    )
    assert explicit_cfg.super_handle_mib == 2 and explicit_cfg.super_pool_mib == 8192 and explicit_cfg.fine_kv_pool_mib == 32

    no_vmm_cfg = resolve_vmm_pool_sizes(
        VmmConfig(use_vmm=False, super_pool_mib=0, fine_kv_pool_mib=0),
        total_mirror_bytes=12446 * MIB,
        default_ar_demand_bytes=112 * MIB,
    )
    assert no_vmm_cfg.super_pool_mib == 0 and no_vmm_cfg.fine_kv_pool_mib == 0

    qcfg = VmmConfig(
        super_pool_mib=64, fine_kv_pool_mib=16, super_handle_mib=8, allow_overflow=False, gpu_memory_quota_mib=128.0
    )
    vmm = TriPoolVmm(qcfg, device=0, simulated=True)
    mgr = HbmBudgetManager(
        qcfg, ModelMemoryProfile(model_family="bagel"), vmm=vmm, simulated=True, total_device_bytes=2048 * MIB
    )
    c1 = VmmKvCache(2, vmm=vmm)
    c2 = VmmKvCache(2, vmm=vmm)
    try:
        assert vmm.stats().pool_total_bytes == 80 * MIB
        res_mib = mgr.calibrate_driver_reserve(observed_driver_bytes=32 * MIB, observed_pt_need_bytes=56 * MIB)
        assert res_mib == 32.0
        summary = mgr.compute_quota_summary()
        assert summary["reserve_mib"] == 32.0 and summary["vmm_pool_mib"] == 40.0 and summary["pt_cap_mib"] == 56.0
        assert summary["reserve_mib"] + summary["vmm_pool_mib"] + summary["pt_cap_mib"] == summary["quota_mib"]
        assert vmm.stats().pool_total_bytes <= 40 * MIB

        t = torch.ones(4, 2, 16, dtype=torch.float32)
        c1.append_layer(0, t, t)
        c2.append_layer(0, t, t)
        mgr.register_cache("c1", c1)
        mgr.register_cache("c2", c2)
        assert mgr.reclaim_headroom(None) > 0
        assert c1.is_swapped and c2.is_swapped
    finally:
        c1.close()
        c2.close()
        vmm.close()
