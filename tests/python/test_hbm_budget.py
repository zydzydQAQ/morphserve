"""Interface tests for model-agnostic `HbmBudgetManager` (pinning, LRU reclaim, Scoped-VAE, quotas)."""

from __future__ import annotations

import torch

from crossfade.config import MIB, VmmConfig
from crossfade.runtime.memory import (
    AllocatorScopeCollisionError,
    HbmBudgetManager,
    ModelMemoryProfile,
    VaeScopePolicy,
    compute_vmm_max_pool_bytes,
    resolve_vmm_pool_sizes,
)
from crossfade.runtime.vmm import TriPoolVmm, VmmKvCache


def test_budget_manager_pins_and_lru_reclaims_unpinned_contexts() -> None:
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
            assert mgr.is_pinned("pinned")
            assert not mgr.is_pinned("idle")
            reclaimed = mgr.reclaim_headroom(1 * MIB)
            assert reclaimed > 0
            assert c_idle.is_swapped
            assert not c_pinned.is_swapped
        assert not mgr.is_pinned("pinned")
    finally:
        c_pinned.close()
        c_idle.close()
        vmm.close()


def test_budget_manager_scoped_vae_clones_output_and_unmaps_arena2() -> None:
    cfg = VmmConfig(super_pool_mib=16, fine_kv_pool_mib=8, super_handle_mib=8, allow_overflow=False, use_scoped_vae=True)
    vmm = TriPoolVmm(cfg, device=0, simulated=True)
    prof = ModelMemoryProfile(
        model_family="bagel",
        cuda_nccl_reserve_mib=1408.0,
        vae_scope_policy=VaeScopePolicy(force_always_scope=True),
    )
    mgr = HbmBudgetManager(cfg, prof, vmm=vmm)
    try:
        src = torch.arange(16, dtype=torch.float32)
        out = mgr.scoped_vae_call(lambda x: x + 1.0, src, is_decode=True, height=1024, width=1024)
        assert torch.equal(out, src + 1.0)
        assert mgr.vae_scope_calls == 1
        assert vmm.stats().transient_live_allocs == 0
    finally:
        vmm.close()


def test_quota_summary_computation() -> None:
    cfg = VmmConfig(super_pool_mib=12544, fine_kv_pool_mib=1920, gpu_memory_quota_mib=35840.0)
    mgr = HbmBudgetManager(cfg, ModelMemoryProfile(model_family="bagel", cuda_nccl_reserve_mib=1408.0))
    summary = mgr.compute_quota_summary()
    assert summary["quota_mib"] == 35840.0
    assert summary["vmm_pool_mib"] == 14464.0
    assert summary["pt_cap_mib"] == 19968.0
    assert mgr.pt_quota_fraction is not None
    assert 0.4 < mgr.pt_quota_fraction < 0.6
    assert compute_vmm_max_pool_bytes(cfg, mgr.profile) == int((35840.0 - 1408.0) * MIB)


def test_allocator_scope_fraction_lift_collision_and_direct_swapped_pin() -> None:
    cfg = VmmConfig(
        super_pool_mib=16,
        fine_kv_pool_mib=16,
        super_handle_mib=8,
        allow_overflow=False,
        gpu_memory_quota_mib=1024.0,
    )
    vmm = TriPoolVmm(cfg, device=0, simulated=True)
    mgr = HbmBudgetManager(
        cfg,
        ModelMemoryProfile(model_family="bagel", cuda_nccl_reserve_mib=128.0),
        vmm=vmm,
        simulated=True,
        total_device_bytes=2048 * MIB,
    )
    try:
        assert mgr.pt_quota_fraction is not None
        base_frac = mgr.pt_quota_fraction
        mgr.allocator.applied_fractions.clear()

        with vmm.transient_scope():
            assert mgr.allocator.is_in_transient_scope()
            assert mgr.allocator.applied_fractions == [1.0]
            # Nesting incompatible vllm_cumem inside tripool_arena2 must raise.
            try:
                with mgr.allocator.allocator_scope("vllm_cumem"):
                    assert False, "expected AllocatorScopeCollisionError"
            except AllocatorScopeCollisionError:
                pass
            # Non-OOM empty_cache is suppressed inside transient scope.
            before_sup = mgr.allocator.suppressed_empty_cache_calls
            mgr.flush_torch_cache()
            assert mgr.allocator.suppressed_empty_cache_calls == before_sup + 1

        assert not mgr.allocator.is_in_transient_scope()
        assert mgr.allocator.applied_fractions[-1] == base_frac

        # Direct-swapped pin prevents reclaim and increments release epoch on unpin.
        ep0 = mgr.pin_release_epoch
        with mgr.pin_context("ctx_s", direct_swapped=True):
            assert mgr.is_pinned("ctx_s")
            assert mgr.is_direct_swapped_pinned("ctx_s")
        assert not mgr.is_pinned("ctx_s")
        assert mgr.pin_release_epoch == ep0 + 1
    finally:
        vmm.close()


def test_t2_zero_knob_auto_pool_sizing_driver_calibration_and_full_oom_reclaim() -> None:
    """Verify T2 zero-knob pool auto-sizing, post-warmup driver reserve calibration, and full OOM reclaim."""
    # 1. Auto-size VmmConfig defaults (0/0) from model mirror bytes and AR demand; preserve explicit overrides.
    auto_cfg = resolve_vmm_pool_sizes(
        VmmConfig(super_pool_mib=0, fine_kv_pool_mib=0, super_handle_mib=64),
        total_mirror_bytes=12446 * MIB,
        default_ar_demand_bytes=112 * MIB,
    )
    assert auto_cfg.super_pool_mib == 12480  # ceil(12446 / 64) * 64
    assert auto_cfg.fine_kv_pool_mib == 112
    explicit_cfg = resolve_vmm_pool_sizes(
        VmmConfig(super_pool_mib=8192, fine_kv_pool_mib=32, super_handle_mib=16),
        total_mirror_bytes=4352 * MIB,
        default_ar_demand_bytes=112 * MIB,
    )
    assert explicit_cfg.super_pool_mib == 8192 and explicit_cfg.fine_kv_pool_mib == 32
    no_vmm_cfg = resolve_vmm_pool_sizes(
        VmmConfig(use_vmm=False, super_pool_mib=0, fine_kv_pool_mib=0),
        total_mirror_bytes=12446 * MIB,
        default_ar_demand_bytes=112 * MIB,
    )
    assert no_vmm_cfg.super_pool_mib == 0 and no_vmm_cfg.fine_kv_pool_mib == 0

    # 2. Live driver reserve calibration updates pt_cap_mib, pt_quota_fraction, and VMM max_pool_bytes.
    qcfg = VmmConfig(
        super_pool_mib=16,
        fine_kv_pool_mib=8,
        super_handle_mib=8,
        allow_overflow=True,
        gpu_memory_quota_mib=1024.0,
    )
    vmm = TriPoolVmm(qcfg, device=0, simulated=True)
    mgr = HbmBudgetManager(
        qcfg,
        ModelMemoryProfile(model_family="bagel"),  # cuda_nccl_reserve_mib=0.0 (auto)
        vmm=vmm,
        simulated=True,
        total_device_bytes=2048 * MIB,
    )
    c1 = VmmKvCache(2, vmm=vmm)
    c2 = VmmKvCache(2, vmm=vmm)
    try:
        assert mgr.compute_quota_summary()["reserve_mib"] == 0.0
        assert mgr.compute_quota_summary()["pt_cap_mib"] == 1000.0
        res_mib = mgr.calibrate_driver_reserve(observed_driver_bytes=256 * MIB)
        assert res_mib == 256.0
        assert mgr.compute_quota_summary()["pt_cap_mib"] == 744.0
        assert mgr.pt_quota_bytes == 744 * MIB
        # VMM max_pool_bytes updated to quota - driver = 768 MiB -> kv_free_bytes reflects overflow headroom.
        assert vmm.kv_free_bytes() == 768 * MIB

        # 3. Unknown-size OOM retry (`reclaim_headroom(None)`) reclaims ALL unpinned KV sessions in one shot.
        t = torch.ones(4, 2, 16, dtype=torch.float32)
        c1.append_layer(0, t, t)
        c2.append_layer(0, t, t)
        mgr.register_cache("c1", c1)
        mgr.register_cache("c2", c2)
        freed = mgr.reclaim_headroom(None)
        assert freed > 0
        assert c1.is_swapped and c2.is_swapped
    finally:
        c1.close()
        c2.close()
        vmm.close()
