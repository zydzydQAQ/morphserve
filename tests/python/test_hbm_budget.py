"""Interface tests for model-agnostic `HbmBudgetManager` (pinning, LRU reclaim, Scoped-VAE, quotas)."""

from __future__ import annotations

import torch

from crossfade.config import MIB, VmmConfig
from crossfade.runtime.memory import HbmBudgetManager, ModelMemoryProfile, VaeScopePolicy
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
        vae_scope_policy=VaeScopePolicy(force_always_scope=False, min_decode_pixels=512 * 512),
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
