"""Interface tests for `TriPoolVmm`, `NumaMirror`, `H2dLock`, `PeerTransport`, `VmmKvCache`, and `ExpertPager`."""

from __future__ import annotations

import threading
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
