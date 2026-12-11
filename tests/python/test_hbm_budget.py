"""Interface tests for model-agnostic `HbmBudgetManager` (pinning, LRU reclaim, Scoped-VAE, quotas)."""

from __future__ import annotations

import torch

from crossfade.config import MIB, VmmConfig
from crossfade.runtime.memory import (
    AllocatorScopeCollisionError,
    HbmBudgetManager,
    ModelMemoryProfile,
    VaeScopePolicy,
    auto_super_handle_mib,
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
    """Verify T2 zero-knob super-handle & pool auto-sizing, additive quota closure + C++ shrink, and full OOM reclaim."""
    # 1. Auto-derived super_handle_mib: 64 MiB for BAGEL (~445 MiB/layer), 16 MiB for InternVL-U (~195 MiB/block).
    assert auto_super_handle_mib([445 * MIB] * 28) == 64
    assert auto_super_handle_mib([195 * MIB] * 20) == 16
    assert auto_super_handle_mib([12 * MIB] * 4) == 4
    assert auto_super_handle_mib([5 * MIB] * 4) == 2

    # 2. Auto-size VmmConfig defaults (0/0/0) from model mirror bytes, AR VMM demand & co-paged super demand.
    auto_bagel = resolve_vmm_pool_sizes(
        VmmConfig(super_pool_mib=0, fine_kv_pool_mib=0, super_handle_mib=0),
        total_mirror_bytes=12446 * MIB,
        default_ar_demand_bytes=112 * MIB,
        preferred_super_handle_mib=64,
    )
    assert auto_bagel.super_handle_mib == 64
    assert auto_bagel.super_pool_mib == 12480  # ceil(12446 / 64) * 64
    assert auto_bagel.fine_kv_pool_mib == 112

    auto_ivlu = resolve_vmm_pool_sizes(
        VmmConfig(super_pool_mib=0, fine_kv_pool_mib=0, super_handle_mib=0, gpu_memory_quota_mib=12288.0),
        total_mirror_bytes=(3900 + 8000) * MIB,
        default_ar_demand_bytes=112 * MIB,
        vmm_kv_demand_bytes=0,
        vmm_super_demand_bytes=8000 * MIB,
        preferred_super_handle_mib=16,
    )
    assert auto_ivlu.super_handle_mib == 16
    assert auto_ivlu.fine_kv_pool_mib == 0
    assert auto_ivlu.super_pool_mib == 8000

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

    # 3. Exact additive NVML quota closure: R_drv + pt_cap + vmm_max == quota, with C++ pool shrink.
    qcfg = VmmConfig(
        super_pool_mib=64,
        fine_kv_pool_mib=16,
        super_handle_mib=8,
        allow_overflow=False,
        gpu_memory_quota_mib=128.0,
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
        assert vmm.stats().pool_total_bytes == 80 * MIB
        # Observed R_drv = 32 MiB, W_pt_need = 56 MiB -> avail_for_vmm = 128 - 56 - 32 = 40 MiB < 80 MiB!
        # Calibration MUST shrink C++ VMM pool to <= 40 MiB and lock pt_cap = 56 MiB (32 + 56 + 40 == 128).
        res_mib = mgr.calibrate_driver_reserve(observed_driver_bytes=32 * MIB, observed_pt_need_bytes=56 * MIB)
        assert res_mib == 32.0
        summary = mgr.compute_quota_summary()
        assert summary["reserve_mib"] == 32.0
        assert summary["vmm_pool_mib"] == 40.0
        assert summary["pt_cap_mib"] == 56.0
        assert summary["reserve_mib"] + summary["vmm_pool_mib"] + summary["pt_cap_mib"] == summary["quota_mib"]
        assert vmm.stats().pool_total_bytes <= 40 * MIB

        # 4. Unknown-size OOM retry (`reclaim_headroom(None)`) reclaims ALL unpinned KV sessions in one shot.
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
