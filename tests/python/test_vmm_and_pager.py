"""Interface tests for `TriPoolVmm`, `NumaMirror`, `H2dLock`, `PeerTransport`, `VmmKvCache`, and `ExpertPager`."""

from __future__ import annotations

import threading
from typing import Any
import torch
import torch.nn as nn

from crossfade.config import MIB, TopologySpec, VmmConfig
from crossfade.runtime.vmm import (
    ExpertPager,
    ExpertPartitionSpec,
    H2dLock,
    NumaMirror,
    PeerTransport,
    TriPoolVmm,
    VmmKvCache,
    build_layer_pack_plans,
)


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


def test_numa_mirror_h2d_lock_and_tcp_transport_roundtrip() -> None:
    mirror = NumaMirror.create(64 * 1024, numa_node=0, name="cf_test_mirror")
    try:
        payload = b"crossfade-numa-mirror-bytes" * 16
        mirror.write(512, payload)
        assert mirror.read(512, len(payload)) == payload
        assert mirror.info()["nbytes"] >= 64 * 1024
    finally:
        mirror.close()

    h2d = H2dLock(TopologySpec.a100_default(4, 4), max_concurrent_per_half=1)
    try:
        with h2d.slot(0):
            pass
    finally:
        h2d.close()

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


def test_h2d_lock_cross_process_flock_slot(tmp_path: Any) -> None:
    h2d = H2dLock(
        TopologySpec.a100_default(4, 4),
        max_concurrent_per_half=1,
        lock_dir=str(tmp_path / "h2d_locks"),
        cross_process=True,
    )
    try:
        assert h2d.cross_process is True
        with h2d.slot(0):
            with h2d.process_slot(2) as gid:
                assert gid == 1
    finally:
        h2d.close()


def test_real_cuda_tripool_three_arenas_end_to_end(tmp_path: Any) -> None:
    if not torch.cuda.is_available():
        return

    cfg = VmmConfig(
        super_pool_mib=64,
        fine_kv_pool_mib=16,
        super_handle_mib=8,
        transient_va_gib=1,
        kv_va_gib=1,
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
        # --- Arena 1: zero-copy CUDA VA KV append, host swap-out, and bit-exact swap-in ---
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
        assert freed > 0
        assert cache.is_swapped
        assert dict.get(cache.key_cache, 0) is None
        assert cache.seq_len() == 8
        assert len(cache.collect_direct_stream_views()) == 2

        cache.ensure_resident()
        assert not cache.is_swapped
        assert cache.key_cache[0].data_ptr() == vmm.kv_region_va(rid_k0)
        assert torch.equal(cache.key_cache[0], k_expected)
        assert torch.equal(cache.value_cache[0], v_expected)

        # --- Arena 2: PyTorch CUDAPluggableAllocator + MemPool wired to cf_alloc/cf_free ---
        assert vmm.has_pluggable_allocator
        with vmm.transient_scope():
            scratch = torch.ones((16 * MIB,), dtype=torch.uint8, device="cuda:0")
            assert vmm.stats().transient_live_allocs >= 1
            out_sum = int(scratch[:1024].sum().item())
            del scratch
        assert out_sum == 1024
        assert vmm.stats().transient_live_allocs == 0

        # --- Arena 3: ExpertPager parameter VA rebinding, double-bind guard, evict & async reload ---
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

        # Second bind() call must be an idempotent no-op (no leaked expert_id or duplicate hooks).
        hooks_before = len(pager._hook_handles)
        pager.bind(vmm, populate_mirror=False, initial_alpha=1.0)
        assert pager.expert_id == eid
        assert len(pager._hook_handles) == hooks_before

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
