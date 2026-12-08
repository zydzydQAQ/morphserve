"""Offline unit tests for 40 GB elastic floor symmetry, VMM overflow hysteresis,
35 GiB strict-quota expert-reload recovery, and native 40 GB `b=2` VAE cluster mode."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

MIB = 1024**2
GIB = 1024**3


def _make_stub_bagel_pipeline(torch: Any, *, res: int = 1024) -> tuple[Any, dict[str, Any]]:
    """Build a lightweight CPU stub pipeline recording `vae.decode` tensor shapes."""
    recorded: dict[str, Any] = {"decode_shapes": [], "decode_contiguous": []}

    class _StubVae:
        def __init__(self) -> None:
            self._p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def parameters(self):
            return iter([self._p])

        def decode(self, z: Any) -> Any:
            recorded["decode_shapes"].append(tuple(int(d) for d in z.shape))
            recorded["decode_contiguous"].append(bool(z.is_contiguous()))
            b, _c, lh, lw = z.shape
            out = torch.empty((b, 3, lh * 8, lw * 8), dtype=z.dtype, device=z.device)
            # Candidate 0 carries deterministic ramp values; candidate 1 differs so we verify [0] extraction.
            out[0].fill_(0.5)
            for idx in range(1, b):
                out[idx].fill_(-0.5)
            return out

    class _StubBagel:
        latent_downsample = 16
        latent_patch_size = 2
        latent_channel = 16
        max_latent_size = 64

        def generate_image(self, **kwargs: Any) -> tuple[list[Any]]:
            h = res // self.latent_downsample
            w = res // self.latent_downsample
            p = self.latent_patch_size
            c = self.latent_channel
            lat = torch.zeros((h * w, p * p * c), dtype=torch.float32)
            return ([lat],)

    class _StubPipe:
        def __init__(self) -> None:
            self.bagel = _StubBagel()
            self.vae = _StubVae()
            self.scheduler = object()
            self.scheduler_kwargs: dict[str, Any] = {}
            self.tokenizer = SimpleNamespace(decode=lambda ids: "ok")
            self.new_token_ids = {"eos_token_id": 2}

        def _forward_single(self, _inp: Any, sampling: Any, prepare_only: bool = False) -> dict[str, Any]:
            H = int(getattr(sampling, "height", res))
            W = int(getattr(sampling, "width", res))
            gp = SimpleNamespace(
                num_timesteps=1,
                timestep_shift=3.0,
                cfg_text_scale=4.0,
                cfg_img_scale=1.5,
                cfg_interval=[0.4, 1.0],
                cfg_renorm_min=0.0,
                cfg_renorm_type="global",
            )
            return {
                "gen_params": gp,
                "image_shape": (H, W),
                "gen_context": {"past_key_values": getattr(sampling, "past_key_values", None)},
                "cfg_text_context": {"past_key_values": getattr(sampling, "cfg_text_past_key_values", None)},
                "cfg_img_context": {"past_key_values": getattr(sampling, "cfg_img_past_key_values", None)},
                "generation_input": {},
                "cfg_text_packed_position_ids": None,
                "cfg_img_packed_position_ids": None,
            }

        def _decode_image_from_latent(self, bagel: Any, vae: Any, latent: Any, img_shape: tuple[int, int]) -> Any:
            from PIL import Image
            from morphserve.kernels import decode_latent_to_u8_gpu

            u8 = decode_latent_to_u8_gpu(bagel, vae, latent, img_shape)
            return Image.fromarray(u8.permute(1, 2, 0).contiguous().cpu().numpy())

    return _StubPipe(), recorded


# ---------------------------------------------------------------------------
# Task 1: Equalized 40 GB `kv_vmm_only` (`Prism-WT`) Elastic KV Floor
# ---------------------------------------------------------------------------
def test_40gb_kv_vmm_only_elastic_floor_symmetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """`kv_vmm_only` (`Prism-WT` / `Prism+CoW`) gets the exact same 2,816 MiB elastic non-VAE
    PyTorch floor as Crossfade on native 40 GB while keeping `fine_kv_pool_mib=1024` & `pt_reserve_mib=6656`."""
    from morphserve._core import bagel_quota_cuda_reserve_mib
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.vmm import (
        BudgetPlanSpec,
        FakeGpuDeviceProbe,
        HbmBudgetCoordinator,
        SimulatedTriPoolBackend,
    )

    monkeypatch.delenv("MORPHSERVE_40GB_ARENA2_VAE", raising=False)

    def _run_plan(preset: str, *, num_gpus: int, has_pager: bool, free_drv_mib: int, unfreed_exp_mib: int) -> dict[str, Any]:
        pol = EnginePolicyConfig.from_preset(preset, num_gpus=num_gpus, preemption_mode="non_preemptive")
        probe = FakeGpuDeviceProbe(
            total_mib=40_442.0,
            free_mib=float(free_drv_mib),
            allocated_mib=0.0,
            reserved_mib=0.0,
            is_cuda=True,
        )
        spec = BudgetPlanSpec.from_policy(pol, cuda_reserve_fn=bagel_quota_cuda_reserve_mib)
        coord = HbmBudgetCoordinator(probe=probe, plan_spec=spec)
        pager = (
            SimpleNamespace(
                mirror=None,
                total_mirror_bytes=unfreed_exp_mib * MIB,
                num_layers=28,
                layer_stride_bytes=448 * MIB,
                layer_stride_mib=448,
                spec=SimpleNamespace(vae_scope_policy=None),
                bind_vmm=lambda *_a, **_kw: None,
                set_scope_vae_gate=lambda _g: None,
                set_budget_coordinator=lambda _c: None,
                needs_lazy_d2d_migration=lambda: unfreed_exp_mib > 0,
                unfreed_param_bytes=lambda: unfreed_exp_mib * MIB,
            )
            if has_pager
            else None
        )
        captured: dict[str, Any] = {}

        def _cap_vmm(**kwargs: Any) -> SimulatedTriPoolBackend:
            captured.update(kwargs)
            return SimulatedTriPoolBackend(
                device=kwargs["device"],
                super_pool_mib=16,
                fine_kv_pool_mib=8,
                super_handle_mib=8,
                allow_overflow=bool(kwargs.get("allow_overflow", True)),
                max_pool_bytes=int(kwargs.get("max_pool_bytes", 0)) or None,
                kv_vmm_only=bool(kwargs.get("kv_vmm_only", False)),
            )

        plan, vmm = coord.plan_and_bind_vmm(spec, pager=pager, rank=0, vmm_factory=_cap_vmm)
        try:
            return {"plan": plan.to_dict(), "vmm_kwargs": captured}
        finally:
            if vmm is not None:
                vmm.shutdown()

    # Same 40 GB HBM footprint (free_drv=12000 MiB after 27.5 GiB weights):
    # Crossfade (1 GPU, nccl=0) has 12,544 MiB expert weights migrating out of PyTorch -> avail = 24,544 MiB
    # Prism-WT (8 GPU, nccl=0) keeps 12,544 MiB expert weights in PyTorch -> avail = 12,000 MiB (KV-only pool)
    res_ms_1g = _run_plan("morphserve", num_gpus=1, has_pager=True, free_drv_mib=12000, unfreed_exp_mib=12544)
    res_ms_8g = _run_plan("morphserve", num_gpus=8, has_pager=True, free_drv_mib=12000, unfreed_exp_mib=12544)
    res_prism = _run_plan("prism_tetriserve_coloc", num_gpus=8, has_pager=False, free_drv_mib=12000, unfreed_exp_mib=0)

    p_ms_1g, p_ms_8g, p_prism = res_ms_1g["plan"], res_ms_8g["plan"], res_prism["plan"]

    # Preserve existing Prism-WT pool invariants
    assert p_prism["fine_kv_pool_mib"] == 1024
    assert p_prism["vmm_physical_pool_mib"] == 1024
    assert p_prism["pt_reserve_mib"] == 6656
    assert p_prism["super_pool_mib"] == 0
    assert p_prism["allow_overflow"] is True
    assert p_prism["prefer_kv_swap_over_expert_evict"] is False

    # Exact elastic non-VAE PyTorch floor parity: 2,816 MiB for both Crossfade and Prism-WT!
    assert p_ms_1g["elastic_floor_mib"] == 2816
    assert p_ms_8g["elastic_floor_mib"] == 768 + 2816
    assert p_prism["elastic_floor_mib"] == 2816

    # Prism-WT elastic KV cap = avail_drv - 2816 = 9,184 MiB (was artificially capped at 12000 - 6656 = 5,344 MiB!)
    assert p_prism["max_pool_mib"] == pytest.approx(12000.0 - 2816.0, abs=0.1)
    assert res_prism["vmm_kwargs"]["max_pool_bytes"] == (12000 - 2816) * MIB
    # Crossfade 1-GPU non-expert KV ceiling = max_pool_mib - 12544 == 12000 - 2816 == Prism-WT KV ceiling!
    assert (p_ms_1g["max_pool_mib"] - 12544.0) == pytest.approx(p_prism["max_pool_mib"], abs=0.1)


# ---------------------------------------------------------------------------
# Task 2: VMM Overflow Thrashing Elimination & Hysteresis
# ---------------------------------------------------------------------------
def test_overflow_hysteresis_no_spurious_thrash_and_vmm_oom_no_trim() -> None:
    """Verify via real `HbmBudgetCoordinator` + `FakeGpuDeviceProbe` (ZERO `torch.cuda` monkeypatch):
    (1) `ensure_driver_headroom` never dumps PyTorch warm cache before checking VMM overflow
        and obeys the 256 MiB hysteresis deadband;
    (2) `reclaim_for_oom` suppresses VMM overflow trimming on `VmmOutOfMemoryError` and trims bounded
        2,048 MiB (not `0 -> SIZE_MAX`) on non-VMM CUDA OOM;
    (3) `prepare_dit_headroom` for `kv_vmm_only` avoids premature 5.5 GiB pre-DiT overflow dumps."""
    from morphserve.vmm import (
        BudgetPlanSpec,
        FakeGpuDeviceProbe,
        HbmBudgetCoordinator,
        VmmOutOfMemoryError,
    )

    release_calls: list[int] = []
    flushed = {"n": 0}
    probe = FakeGpuDeviceProbe(
        total_mib=40_442.0,
        free_mib=1_500.0,
        allocated_mib=0.0,
        reserved_mib=4_700.0,
        is_cuda=True,
    )

    class _MockVmm:
        def __init__(self, total_mib: int = 18000, free_mib: int = 2000) -> None:
            self.total_b = total_mib * MIB
            self.free_b = free_mib * MIB
            self.credit_probe = False

        def stats_dict(self) -> dict[str, int]:
            return {"pool_total_bytes": self.total_b, "pool_free_bytes": self.free_b}

        def release_free_overflow_bytes(self, target: int = 0) -> int:
            release_calls.append(int(target))
            give = min(int(target) if target > 0 else self.free_b, self.free_b)
            self.free_b -= give
            self.total_b -= give
            if self.credit_probe and give > 0:
                cur_free_b, _ = probe.mem_get_info()
                probe.set_memory_state(free_mib=(cur_free_b + give) / MIB)
            return give

        def flush_kv_swaps(self) -> None:
            flushed["n"] += 1

    vmm = _MockVmm()
    spec = BudgetPlanSpec(
        use_idle_kv_swap=True,
        allow_vmm_overflow=True,
        use_scoped_vae=False,
        kv_vmm_only=True,
    )
    coord = HbmBudgetCoordinator(probe=probe, plan_spec=spec)
    coord.attach_runtime_handles(vmm=vmm, pager=None, quota_constrained=False, vmm_initial_pool_mib=16_512.0)

    # Case A: Steady state (`free_drv=1500 + unused_pt=4700 = 6200 >= 6144`, `free_drv >= 256`) -> NO churn!
    assert coord.ensure_driver_headroom(6144 * MIB) == 0
    assert release_calls == []
    assert probe.empty_cache_calls == 0

    # Case B: Sub-deadband deficit (`eff_free=6000`, deficit `144 MiB < 256 MiB`, `free_drv=1500 >= 256`) -> NO overflow trim!
    probe.set_memory_state(reserved_mib=4_500.0)
    assert coord.ensure_driver_headroom(6144 * MIB) == 0
    assert release_calls == []

    # Case C: Real deficit (`free_drv=1000`, `unused_pt=4500` -> deficit `644 MiB >= 256 MiB`):
    # MUST release only `644 MiB` of VMM overflow FIRST and NOT dump PyTorch's 4500 MiB warm cache beforehand!
    empty_before_c = probe.empty_cache_calls
    probe.set_memory_state(free_mib=1_000.0, reserved_mib=4_500.0, allocated_mib=0.0)
    vmm.credit_probe = True
    trimmed = coord.ensure_driver_headroom(6144 * MIB)
    assert trimmed == 644 * MIB
    assert release_calls == [644 * MIB]
    assert probe.empty_cache_calls == empty_before_c  # PyTorch warm 4.5 GiB VAE cache preserved intact!

    # Case D: `reclaim_for_oom` on `VmmOutOfMemoryError` MUST NOT release VMM overflow back to driver!
    release_calls.clear()
    coord.reclaim_for_oom(exclude_ctx_ids=("s0",), exc=VmmOutOfMemoryError("fine kv full"))
    assert release_calls == []
    assert flushed["n"] >= 1

    # Case E: `reclaim_for_oom` on non-VMM CUDA OOM trims bounded `2048 * MIB` (never `0 -> SIZE_MAX`).
    release_calls.clear()
    coord.reclaim_for_oom(exclude_ctx_ids=("s0",), exc=RuntimeError("CUDA out of memory"))
    assert release_calls == [2048 * MIB]

    # Case F: `prepare_dit_headroom` for `kv_vmm_only` at 1024px uses 2,048 MiB pre-DiT threshold
    # (no premature 5.5 GiB overflow dump when `free_drv + unused_pt == 3584 MiB`).
    release_calls.clear()
    empty_before_f = probe.empty_cache_calls
    probe.set_memory_state(free_mib=3_072.0, reserved_mib=512.0, allocated_mib=0.0)
    coord.prepare_dit_headroom("p0", 1024, 1024, has_pending=False, use_idle_kv_swap=True)
    assert release_calls == []
    assert probe.empty_cache_calls == empty_before_f


# ---------------------------------------------------------------------------
# Task 3: 35 GiB Strict-Quota Expert Reload Recovery & Guard Hardening
# ---------------------------------------------------------------------------
def test_35gib_expert_reload_vmm_headroom_and_xfer_pin_wait() -> None:
    """Reproduces the `0bf5c52` 35 GiB `q=0.40` layer-27 reload OOM (`allow_overflow=0`):
    7 super-slots missing (`448 MiB`), `free_super=6`, `free_fine=24` (stranded `< 32`), and
    an idle session temporarily pinned by an overlapping Path-A NCCL stream send on XFER thread.
    `HbmBudgetCoordinator.ensure_expert_reload_headroom` MUST wake on pin release, swap idle KV,
    flush swaps, and coalesce fine->super so all 7 super-slots are ready before `prefetch_expert_async`."""
    from morphserve.vmm import BudgetPlanSpec, FakeGpuDeviceProbe, HbmBudgetCoordinator

    vmm_state = {
        "super_handle_bytes": 64 * MIB,
        "min_granularity_bytes": 2 * MIB,
        "expert_mapped_handles_current": 189,  # 27/28 layers (196 - 7 = 189; layer 27 evicted)
        "super_pool_free_handles": 6,
        "fine_pool_free_pages": 24,  # 48 MiB stranded < 32 pages
        "pool_free_bytes": 6 * 64 * MIB + 24 * 2 * MIB,
        "pool_total_bytes": 14848 * MIB,
    }
    coalesce_calls: list[int] = []
    flush_calls = {"n": 0}
    swapped: set[str] = set()

    class _StrictQuotaVmm:
        allow_overflow = False
        max_pool_bytes = 14848 * MIB

        def stats_dict(self) -> dict[str, int]:
            return dict(vmm_state)

        def flush_kv_swaps(self) -> None:
            flush_calls["n"] += 1

        def coalesce_fine_to_super(self, max_handles: int = 1) -> int:
            coalesce_calls.append(int(max_handles))
            made = min(int(max_handles), vmm_state["fine_pool_free_pages"] // 32)
            if made > 0:
                vmm_state["fine_pool_free_pages"] -= made * 32
                vmm_state["super_pool_free_handles"] += made
            return made

    class _Store:
        def context_ids(self) -> list[str]:
            return ["s_dit", "s_xfer"]

        def has_context(self, ctx_id: str) -> bool:
            return ctx_id in ("s_dit", "s_xfer")

        def context_is_swapped(self, ctx_id: str) -> bool:
            return ctx_id in swapped

        def context_last_used_s(self, ctx_id: str) -> float:
            return 1.0

        def context_logical_bytes(self, ctx_id: str) -> int:
            return 32 * MIB

        def clear_speculative_caches(self, exclude_ctx_ids: Any = ()) -> int:
            return 0

        def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]:
            # Once unpinned, swapping `s_xfer` frees 16 fine pages (32 MiB) -> 24 + 16 = 40 >= 32 -> 1 super-slot!
            swapped.add(ctx_id)
            vmm_state["fine_pool_free_pages"] += 16
            vmm_state["pool_free_bytes"] += 16 * 2 * MIB
            return 16 * 2 * MIB, False

    spec = BudgetPlanSpec(
        super_handle_mib=64,
        allow_vmm_overflow=False,
        use_idle_kv_swap=True,
        kv_eviction_mode="swap",
    )
    coord = HbmBudgetCoordinator(
        probe=FakeGpuDeviceProbe(is_cuda=True),
        plan_spec=spec,
        store=_Store(),
    )
    coord.attach_runtime_handles(
        vmm=_StrictQuotaVmm(),
        pager=SimpleNamespace(num_layers=28, layer_stride_bytes=448 * MIB, total_mirror_bytes=12544 * MIB),
        quota_constrained=True,
    )
    coord.pin_context("s_dit")
    coord.pin_context("s_xfer")  # `s_xfer` pinned by Path-A NCCL send!

    def _release_xfer_pin_soon() -> None:
        time.sleep(0.03)
        coord.unpin_context("s_xfer")

    t = threading.Thread(target=_release_xfer_pin_soon, daemon=True)
    t.start()
    reclaimed = coord.ensure_expert_reload_headroom(exclude_ctx_ids=("s_dit",), wait_for_pins_s=0.5)
    t.join(timeout=1.0)

    assert reclaimed > 0
    assert vmm_state["super_pool_free_handles"] == 7  # Exact 7 super-slots ready for layer 27!
    assert len(coalesce_calls) >= 1
    assert flush_calls["n"] >= 2


def test_35gib_should_scope_vae_and_quota_defrag_hardening() -> None:
    """Verify tightened 35 GiB `should_scope_vae` (`4480 MiB` 1024px decode, `3072/2304 MiB` encode),
    `defrag_pytorch_for_quota` checking `(pt_cap - res) < cap_headroom`, and `has_mid_dit_headroom_for_ar`
    enforcing PyTorch headroom (`768 / 384 MiB`) via real `HbmBudgetCoordinator` + `FakeGpuDeviceProbe`."""
    from morphserve._core import bagel_quota_cuda_reserve_mib
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.models.bagel_loader import BAGEL_VAE_SCOPE_POLICY
    from morphserve.vmm import (
        BudgetPlanSpec,
        FakeGpuDeviceProbe,
        HbmBudgetCoordinator,
        SimulatedTriPoolBackend,
        VaeShapeInfo,
    )

    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=8,
        gpu_memory_quota_mib=35840.0,
        preemption_mode="non_preemptive",
    )
    probe = FakeGpuDeviceProbe(
        total_mib=40_442.0,
        free_mib=20_000.0,
        allocated_mib=15_600.0,
        reserved_mib=15_600.0,
        is_cuda=True,
    )
    spec = BudgetPlanSpec.from_policy(pol, cuda_reserve_fn=bagel_quota_cuda_reserve_mib)
    coord = HbmBudgetCoordinator(probe=probe, plan_spec=spec, vae_scope_policy=BAGEL_VAE_SCOPE_POLICY)

    bound_gate: dict[str, Any] = {}
    pager = SimpleNamespace(
        mirror=object(),
        total_mirror_bytes=12544 * MIB,
        num_layers=28,
        layer_stride_bytes=448 * MIB,
        layer_stride_mib=448,
        spec=SimpleNamespace(vae_scope_policy=BAGEL_VAE_SCOPE_POLICY),
        bind_vmm=lambda *_a, **_kw: None,
        set_scope_vae_gate=lambda g: bound_gate.__setitem__("gate", g),
        set_budget_coordinator=lambda _c: None,
        needs_lazy_d2d_migration=lambda: False,
        unfreed_param_bytes=lambda: 0,
    )
    plan, vmm = coord.plan_and_bind_vmm(
        spec,
        pager=pager,
        rank=0,
        vmm_factory=lambda **kw: SimulatedTriPoolBackend(
            device=kw["device"],
            super_pool_mib=16,
            fine_kv_pool_mib=8,
            super_handle_mib=8,
            allow_overflow=bool(kw.get("allow_overflow", False)),
            max_pool_bytes=int(kw.get("max_pool_bytes", 0)) or None,
        ),
    )
    try:
        gate = bound_gate["gate"]
        assert gate is coord
        pt_cap_mib = float(plan.to_dict()["pytorch_cap_mib"])

        # Real 35 GiB steady-state free PT (`4368 MiB < 4480 MiB`) MUST scope 1024px decode!
        probe.set_memory_state(allocated_mib=pt_cap_mib - 4368.0, reserved_mib=pt_cap_mib - 4368.0)
        assert gate.should_scope_vae(VaeShapeInfo(is_decode=True, height=1024, width=1024, batch_size=1)) is True
        assert gate.should_scope_vae(VaeShapeInfo(is_decode=False, height=1024, width=1024, batch_size=1)) is False
        # Encode thresholds (`3072 MiB` @ 1024px, `2304 MiB` @ 512px)
        probe.set_memory_state(allocated_mib=pt_cap_mib - 2800.0, reserved_mib=pt_cap_mib - 2800.0)
        assert gate.should_scope_vae(VaeShapeInfo(is_decode=False, height=1024, width=1024, batch_size=1)) is True
        assert gate.should_scope_vae(VaeShapeInfo(is_decode=False, height=512, width=512, batch_size=1)) is False

        # With 4568 MiB free (>= 4480 MiB), 1024px b=1 decode stays un-scoped; `force_scoped_vae_once` overrides it.
        probe.set_memory_state(allocated_mib=pt_cap_mib - 4568.0, reserved_mib=pt_cap_mib - 4568.0)
        assert gate.should_scope_vae(VaeShapeInfo(is_decode=True, height=1024, width=1024, batch_size=1)) is False
        coord.force_scoped_vae_once = True
        assert gate.should_scope_vae(VaeShapeInfo(is_decode=True, height=1024, width=1024, batch_size=1)) is True
        coord.force_scoped_vae_once = False

        # `defrag_pytorch_for_quota`: when `pt_cap - res = 800 MiB < 1280 MiB` and `unused = 600 MiB >= 256 MiB`,
        # MUST defragment even though `pt_cap - alloc = 1400 MiB >= 1280 MiB`!
        calls_before = probe.empty_cache_calls
        probe.set_memory_state(reserved_mib=pt_cap_mib - 800.0, allocated_mib=pt_cap_mib - 1400.0)
        assert coord.defrag_pytorch_for_quota(unused_thresh_bytes=1024 * MIB, cap_headroom_bytes=1280 * MIB) is True
        assert probe.empty_cache_calls == calls_before + 1

        # Negative boundary: `unused = 200 MiB < 256 MiB` MUST NOT defragment.
        calls_before = probe.empty_cache_calls
        probe.set_memory_state(reserved_mib=pt_cap_mib - 800.0, allocated_mib=pt_cap_mib - 1000.0)
        assert coord.defrag_pytorch_for_quota(unused_thresh_bytes=1024 * MIB, cap_headroom_bytes=1280 * MIB) is False
        assert probe.empty_cache_calls == calls_before

        # `has_mid_dit_headroom_for_ar`: enforces PyTorch headroom (`768 MiB` image / `384 MiB` text) under quota!
        coord.available_mid_dit_vmm_bytes = lambda **_kw: 4096 * MIB  # type: ignore[method-assign]
        probe.set_memory_state(reserved_mib=pt_cap_mib - 512.0, allocated_mib=pt_cap_mib - 512.0)
        assert (
            coord.has_mid_dit_headroom_for_ar(
                {"ctx_id": "ar0", "image_paths": ["a.png"]},
                enclosing_ctx_id="dit0",
                demand_bytes=256 * MIB,
                required_pt_bytes=768 * MIB,
            )
            is False
        )
        assert (
            coord.has_mid_dit_headroom_for_ar(
                {"ctx_id": "ar0", "prompt": "hi"},
                enclosing_ctx_id="dit0",
                demand_bytes=256 * MIB,
                required_pt_bytes=384 * MIB,
            )
            is True
        )
    finally:
        if vmm is not None:
            vmm.shutdown()


# ---------------------------------------------------------------------------
# Task 4: Native 40 GB `b=2` Batch-2 VAE Cluster Mode
# ---------------------------------------------------------------------------
def test_vae_batch_size_cli_cluster_engine_and_native_40gb_b2_decode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify `--vae-batch-size 2` CLI parsing, `MorphServeClusterEngine` `EXEC_DIT` plumbing &
    shared-mirror env guard, and `BagelCPTGAdapter` real `[2, 16, 128, 128]` FLUX VAE decode +
    native 40 GB Arena-2 lazy mirror materialization."""
    torch = pytest.importorskip("torch")
    from morphserve.bench.run_phase2_bagel_main import _engine_factory_with_vae_bs, build_arg_parser
    from morphserve.engine.cluster_engine import MorphServeClusterEngine
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.engine.workload import InterleavedTurn
    from morphserve.models.bagel_adapter import BagelCPTGAdapter, BagelSessionContext

    # 1) CLI parser & factory wrapper
    parser = build_arg_parser()
    ns_default = parser.parse_args(
        ["--mode", "suite_a", "--model-dir", str(tmp_path), "--bench-root", str(tmp_path), "--output-dir", str(tmp_path)]
    )
    assert ns_default.vae_batch_size == 1
    ns_b2 = parser.parse_args(
        [
            "--mode", "suite_a", "--model-dir", str(tmp_path), "--bench-root", str(tmp_path),
            "--output-dir", str(tmp_path), "--vae-batch-size", "2",
        ]
    )
    assert ns_b2.vae_batch_size == 2

    dummy_factory = lambda *a, **kw: SimpleNamespace(vae_batch_size=1)
    assert _engine_factory_with_vae_bs(dummy_factory, 1) is dummy_factory
    wrapped = _engine_factory_with_vae_bs(dummy_factory, 2)
    assert wrapped is not None and wrapped().vae_batch_size == 2

    # 2) `MorphServeClusterEngine`: `EXEC_DIT` forwarding & explicit `fleet.lazy_host_mirror` propagation (no global env mutation)
    seen_env: dict[str, Any] = {}

    class _FakeFleet:
        lazy_host_mirror: bool | None = None

        def start(self, **_kw: Any) -> dict[str, Any]:
            seen_env["lazy_during_start"] = os.environ.get("MORPHSERVE_LAZY_HOST_MIRROR")
            seen_env["fleet_lazy_host_mirror"] = self.lazy_host_mirror
            return {"host_shmem_delta_gib": 0.0, "workers": {0: {"resident_alpha": 1.0, "kv_free_bytes": 4 * GIB}}}

        def stop(self) -> None:
            pass

    monkeypatch.delenv("MORPHSERVE_LAZY_HOST_MIRROR", raising=False)
    monkeypatch.delenv("MORPHSERVE_VAE_BATCH_SIZE", raising=False)
    pol8 = EnginePolicyConfig.from_preset("morphserve", num_gpus=8)
    eng2 = MorphServeClusterEngine(pol8, tmp_path, tmp_path, tmp_path / "t2", fleet=_FakeFleet(), vae_batch_size=2)
    eng2.start()
    assert seen_env["fleet_lazy_host_mirror"] is False
    assert seen_env["lazy_during_start"] is None
    assert "MORPHSERVE_LAZY_HOST_MIRROR" not in os.environ

    sent_cmds: list[dict[str, Any]] = []

    async def _fake_rpc(_rank: int, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        sent_cmds.append(dict(payload))
        return {"status": "ok"}

    eng2._rpc = _fake_rpc  # type: ignore[method-assign]
    turn = InterleavedTurn(turn_idx=0, modality_plan="dit_t2i", prompt="draw a cat", height=1024, width=1024, dit_steps=4)
    asyncio.run(
        eng2._exec_dit_on_locked_gpu(
            dst_gpu=0, dit_ctx_id="s0", turn=turn, turn_idx=0, save_tmp=None,
            ephemeral_gen_ctx=False, needs_return_ship=False,
        )
    )
    assert sent_cmds[-1]["vae_batch_size"] == 2

    eng1 = MorphServeClusterEngine(pol8, tmp_path, tmp_path, tmp_path / "t1", fleet=_FakeFleet(), vae_batch_size=1)
    eng1._rpc = _fake_rpc  # type: ignore[method-assign]
    asyncio.run(
        eng1._exec_dit_on_locked_gpu(
            dst_gpu=0, dit_ctx_id="s1", turn=turn, turn_idx=0, save_tmp=None,
            ephemeral_gen_ctx=False, needs_return_ship=False,
        )
    )
    assert "vae_batch_size" not in sent_cmds[-1]

    # 3) `BagelCPTGAdapter` real `[2, 16, 128, 128]` decode + native 40 GB Arena-2 lazy mirror materialization
    pipe, rec = _make_stub_bagel_pipeline(torch, res=1024)
    pol1 = EnginePolicyConfig.from_preset("morphserve", num_gpus=1)
    ad = BagelCPTGAdapter(
        rank=0,
        policy=pol1,
        bench_root=tmp_path,
        pipeline=pipe,
        device=torch.device("cpu"),
        _skip_partition_init=True,
    )
    ad._ensure_nvml_poller = lambda: None  # type: ignore[method-assign]
    ad.interceptor = SimpleNamespace(generation_session=lambda **_kw: nullcontext())  # type: ignore[assignment]
    ad._quota_constrained = False
    ad._memory_plan = {"quota_constrained": False, "arena2_40gb_scoped_vae": False}
    ad._calibrated_ar_step_ms = 55.0
    ad._default_vae_batch_size = 2
    ad._should_scope_vae_fn = lambda is_decode, **_kw: bool(is_decode)

    mirror_materialized = {"n": 0}
    scope_seen_during_decode: list[bool] = []
    orig_decode = pipe.vae.decode

    def _spy_decode(z: Any) -> Any:
        scope_seen_during_decode.append(bool(getattr(ad, "_force_scoped_vae_once", False)))
        return orig_decode(z)

    pipe.vae.decode = _spy_decode  # type: ignore[method-assign]

    class _LazyPager:
        num_layers = 28
        layer_stride_bytes = 448 * MIB
        total_mirror_bytes = 12544 * MIB
        mirror: Any = None

        def materialize_host_mirror_from_vmm(self) -> Any:
            mirror_materialized["n"] += 1
            self.mirror = object()
            return self.mirror

        def restore_free_super_layers_async(self) -> int:
            return 0

        def generation_mode(self, **_kw: Any) -> Any:
            return nullcontext()

        def resident_alpha(self) -> float:
            return 1.0

    class _Native40gbVmm:
        allow_overflow = True
        max_pool_bytes = 21000 * MIB

        def stats_dict(self) -> dict[str, int]:
            return {
                "pool_total_bytes": 16512 * MIB,
                "pool_free_bytes": 2048 * MIB,
                "expert_unpinned_bytes": 12544 * MIB if ad.pager.mirror is not None else 0,
            }

    ad.pager = _LazyPager()
    ad.vmm = _Native40gbVmm()
    ad._is_cuda_device = lambda: True  # type: ignore[method-assign]
    ad._cuda_unused_reserved_bytes = lambda: 1024 * MIB  # type: ignore[method-assign]
    ad._update_hwm = lambda: None  # type: ignore[method-assign]
    ad._drain_pending_releases = lambda: 0  # type: ignore[method-assign]
    ad._ensure_cuda_driver_headroom_for_dit = lambda *_a, **_kw: 0  # type: ignore[method-assign]
    ad._vmm_h2d_delta = lambda _st0: (0.0, 0, 0)  # type: ignore[method-assign]
    ad.resident_alpha = lambda: 1.0  # type: ignore[method-assign]
    ad.reported_kv_free_bytes = lambda: 4096 * MIB  # type: ignore[method-assign]
    ad._eff_use_cow_cfg = lambda: True  # type: ignore[method-assign]
    ad._eff_use_gpu_loopback = lambda: True  # type: ignore[method-assign]

    sess = BagelSessionContext({"kv_lens": [16], "ropes": [16], "past_key_values": None})
    ad._ctx_store = {"b2_s0": sess}
    ad._ensure_ctx_resident = lambda cid, **_kw: ad._ctx_store[cid]  # type: ignore[method-assign]

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (2048 * MIB, 40442 * MIB))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda enable_timing=True: SimpleNamespace(record=lambda _s=None: None, elapsed_time=lambda _o: 1.0),
    )
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())

    res = ad.generate_dit("b2_s0", {"height": 1024, "width": 1024, "dit_steps": 1, "prompt": "hi", "vae_batch_size": 2})
    assert res["status"] == "ok"
    assert rec["decode_shapes"] == [(2, 16, 128, 128)]
    assert rec["decode_contiguous"] == [True]
    assert mirror_materialized["n"] == 1
    assert scope_seen_during_decode == [True]
    assert ad._force_scoped_vae_once is False  # Cleanly restored in `finally`!
    assert sess.last_img_u8 is not None and tuple(sess.last_img_u8.shape) == (3, 1024, 1024)
    # Candidate 0 had value 0.5 -> ((0.5 * 0.5 + 0.5) * 255) = 191 (not candidate 1's -0.5 -> 63)!
    assert int(sess.last_img_u8[0, 0, 0].item()) == 191

    # Also verify `warmup()` explicitly passes `"vae_batch_size": 1` even when `_default_vae_batch_size == 2`!
    warm_cmds: list[dict[str, Any]] = []
    ad.role = "gen"
    ad._new_aux_ctx = lambda: {"kv_lens": [0], "ropes": [0], "past_key_values": None}  # type: ignore[method-assign]
    ad._update_text_ctx = lambda *_a, **_kw: None  # type: ignore[method-assign]
    ad.generate_dit = lambda _cid, cmd, **_kw: warm_cmds.append(dict(cmd)) or {"status": "ok"}  # type: ignore[method-assign]
    ad.release_context = lambda *_a, **_kw: None  # type: ignore[method-assign]
    ad.reset_peak_memory_stats = lambda: None  # type: ignore[method-assign]
    ad.pager.set_residency_alpha = lambda _a: None  # type: ignore[attr-defined]
    ad.warmup()
    assert len(warm_cmds) == 1 and warm_cmds[0]["vae_batch_size"] == 1


def test_worker_init_timeout_default_and_failed_start_shutdown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify 900s configurable init timeout and guaranteed fleet teardown when `engine.start()` fails midway."""
    from morphserve.engine.cluster_engine import MorphServeClusterEngine
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.engine.worker_proc import LocalNodeWorkerHost

    monkeypatch.delenv("MORPHSERVE_WORKER_INIT_TIMEOUT_S", raising=False)
    assert LocalNodeWorkerHost._default_init_timeout_s() == 900.0
    monkeypatch.setenv("MORPHSERVE_WORKER_INIT_TIMEOUT_S", "1200")
    assert LocalNodeWorkerHost._default_init_timeout_s() == 1200.0

    shutdown_calls = {"n": 0}

    class _FailingFleet:
        def start(self, **_kw: Any) -> dict[str, Any]:
            raise TimeoutError("simulated READY_FOR_NCCL timeout")

        def send(self, _rank: int, _payload: dict[str, Any]) -> None:
            pass

        def shutdown(self) -> None:
            shutdown_calls["n"] += 1

    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=2)
    eng = MorphServeClusterEngine(
        policy=pol, model_dir=tmp_path, bench_root=tmp_path, tmp_root=tmp_path / "run", fleet=_FailingFleet()  # type: ignore[arg-type]
    )
    with pytest.raises(TimeoutError, match="READY_FOR_NCCL"):
        eng.start()
    assert shutdown_calls["n"] >= 1
    eng.shutdown()
    assert shutdown_calls["n"] >= 2


def test_bug_a11_1_and_a10_4_lazy_d2d_driver_headroom_no_spurious_eviction_and_counter_reset() -> None:
    """Bug A11.1 & A10.4 regressions:
    - `ensure_driver_headroom` with `_vmm_initial_pool_mib == 0` / lazy_d2d when `release_free_overflow`
      returns 0 must NOT trigger spurious idle-KV evictions;
    - `reset_eviction_counters()` is thread-safe and supports optional `reset_host_pinned_bytes`."""
    from morphserve.vmm import BudgetPlanSpec, FakeGpuDeviceProbe, HbmBudgetCoordinator

    evicted: list[str] = []

    class _ZeroReleaseVmm:
        allow_overflow = True

        def quick_pool_bytes(self) -> tuple[int, int, int]:
            return 12_544 * MIB, 0, 0

        def stats_dict(self) -> dict[str, int]:
            return {"pool_total_bytes": 12_544 * MIB, "pool_free_bytes": 0}

        def release_free_overflow_bytes(self, _target: int = 0) -> int:
            return 0

        def flush_kv_swaps(self) -> None:
            pass

    class _Store:
        def context_ids(self) -> list[str]:
            return ["s_idle"]

        def has_context(self, ctx_id: str) -> bool:
            return ctx_id == "s_idle"

        def context_is_swapped(self, _ctx_id: str) -> bool:
            return False

        def context_last_used_s(self, _ctx_id: str) -> float:
            return 1.0

        def context_logical_bytes(self, _ctx_id: str) -> int:
            return 512 * MIB

        def clear_speculative_caches(self, exclude_ctx_ids: Any = ()) -> int:
            return 0

        def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]:
            evicted.append(ctx_id)
            return 512 * MIB, False

    probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=1_024.0, allocated_mib=25_000.0, reserved_mib=25_000.0)
    coord = HbmBudgetCoordinator(
        probe=probe,
        plan_spec=BudgetPlanSpec(allow_vmm_overflow=True, use_idle_kv_swap=True),
        store=_Store(),
    )
    coord.attach_runtime_handles(
        vmm=_ZeroReleaseVmm(),
        pager=SimpleNamespace(mirror=None, total_mirror_bytes=12_544 * MIB),
        quota_constrained=False,
        vmm_initial_pool_mib=0.0,
    )
    assert coord.ensure_driver_headroom(4096 * MIB) == 0
    assert evicted == []

    # A10.4: reset_eviction_counters preserves kv_host_pinned_bytes by default, resets when requested
    coord.kv_host_swap_outs = 3
    coord.kv_host_swap_ins = 2
    coord.kv_host_pinned_bytes = 256 * MIB
    coord.kv_recompute_evictions = 1
    coord.kv_recompute_restores = 1
    coord.reset_eviction_counters()
    assert coord.kv_host_swap_outs == 0 and coord.kv_host_swap_ins == 0
    assert coord.kv_recompute_evictions == 0 and coord.kv_recompute_restores == 0
    assert coord.kv_host_pinned_bytes == 256 * MIB
    coord.reset_eviction_counters(reset_host_pinned_bytes=True)
    assert coord.kv_host_pinned_bytes == 0

