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
    torch = pytest.importorskip("torch")
    import morphserve.models.bagel_adapter as ba
    from morphserve.engine.config import EnginePolicyConfig

    def _run_plan(preset: str, *, num_gpus: int, has_pager: bool, free_drv_mib: int, unfreed_exp_mib: int) -> dict[str, Any]:
        pol = EnginePolicyConfig.from_preset(preset, num_gpus=num_gpus, preemption_mode="non_preemptive")
        ad = ba.BagelCPTGAdapter.__new__(ba.BagelCPTGAdapter)
        ad.rank = 0
        ad.cuda_device_index = 0
        ad.policy = pol
        ad.device = torch.device("cuda:0")
        ad.role = pol.role_of(0)
        ad._init_gpu_lifecycle_state()
        ad.vmm = None
        ad.naive_offloader = None
        ad.pacer = None
        ad.sched = None
        ad.interceptor = SimpleNamespace(
            enable_shared_prefix_cfg=lambda **_kw: None,
            set_batch_invariant_decode=lambda _v: None,
        )
        ad._ctx_store = {}
        ad._memory_plan = {}
        ad._quota_constrained = False
        ad._max_pytorch_reserved_mib = 0.0
        ad._max_reserved_mib = 0.0
        ad._vmm_initial_pool_mib = 0.0
        ad._should_scope_vae_fn = None
        ad._is_cuda_device = lambda: True  # type: ignore[method-assign]
        ad._cuda_unused_reserved_bytes = lambda: 0  # type: ignore[method-assign]
        ad._update_hwm = lambda: None  # type: ignore[method-assign]
        ad._vmm_physical_pool_mib = lambda: 0.0  # type: ignore[method-assign]
        ad.resident_alpha = lambda: 1.0  # type: ignore[method-assign]
        ad.reported_kv_free_bytes = lambda: 4096 * MIB  # type: ignore[method-assign]
        if has_pager:
            ad.pager = SimpleNamespace(
                mirror=None,
                total_mirror_bytes=unfreed_exp_mib * MIB,
                num_layers=28,
                layer_stride_bytes=448 * MIB,
                bind_vmm=lambda *_a, **_kw: None,
                set_scope_vae_gate=lambda _fn: None,
                needs_lazy_d2d_migration=lambda: unfreed_exp_mib > 0,
                unfreed_param_bytes=lambda: unfreed_exp_mib * MIB,
            )
            ad._aligned_pager_mirror_mib = lambda _h: 12544  # type: ignore[method-assign]
        else:
            ad.pager = None
            ad._aligned_pager_mirror_mib = lambda _h: 0  # type: ignore[method-assign]
        ad.pipeline = SimpleNamespace(bagel=None)
        ad._nvml_poller = None
        ad._ensure_nvml_poller = lambda: None  # type: ignore[method-assign]

        captured: dict[str, Any] = {}

        class _CaptureVMM:
            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)
                self.max_pool_bytes = int(kwargs.get("max_pool_bytes", 0))
                self.allow_overflow = bool(kwargs.get("allow_overflow", True))

            def stats_dict(self) -> dict[str, int]:
                return {"pool_total_bytes": 0, "pool_free_bytes": 0}

            def reset_suite_stats(self) -> None:
                pass

        monkeypatch.setattr(ba, "TriPoolVMM", _CaptureVMM)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (free_drv_mib * MIB, 40442 * MIB))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d=None: 0)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.delenv("MORPHSERVE_40GB_ARENA2_VAE", raising=False)

        ad.bind_runtime_resources()
        return {"plan": dict(ad._memory_plan), "vmm_kwargs": captured}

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
def test_overflow_hysteresis_no_spurious_thrash_and_vmm_oom_no_trim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify:
    (1) `_ensure_cuda_driver_headroom_for_dit` never dumps PyTorch warm cache before checking VMM overflow
        and obeys the 256 MiB hysteresis deadband;
    (2) `_reclaim_for_oom` suppresses VMM overflow trimming on `VmmOutOfMemoryError` and trims bounded
        2,048 MiB (not `0 -> SIZE_MAX`) on non-VMM CUDA OOM;
    (3) `_prepare_dit_headroom` for `kv_vmm_only` avoids premature 5.5 GiB pre-DiT overflow dumps."""
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_adapter import BagelCPTGAdapter
    from morphserve.vmm import VmmOutOfMemoryError

    release_calls: list[int] = []
    empty_calls: list[int] = []
    evict_calls: list[int] = []
    flushed = {"n": 0}

    class _MockVmm:
        def __init__(self, total_mib: int = 18000, free_mib: int = 2000) -> None:
            self.total_b = total_mib * MIB
            self.free_b = free_mib * MIB

        def stats_dict(self) -> dict[str, int]:
            return {"pool_total_bytes": self.total_b, "pool_free_bytes": self.free_b}

        def release_free_overflow_bytes(self, target: int = 0) -> int:
            release_calls.append(int(target))
            give = min(int(target) if target > 0 else self.free_b, self.free_b)
            self.free_b -= give
            self.total_b -= give
            return give

        def flush_kv_swaps(self) -> None:
            flushed["n"] += 1

    ad = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad.device = torch.device("cuda:0")
    ad.policy = SimpleNamespace(use_idle_kv_swap=True, allow_vmm_overflow=True, use_scoped_vae=False, kv_vmm_only=True)
    ad.vmm = _MockVmm()
    ad.pager = None
    ad._quota_constrained = False
    ad._vmm_initial_pool_mib = 16512.0
    ad._suppress_oom_overflow_trim = False
    ad._is_cuda_device = lambda: True  # type: ignore[method-assign]
    ad._update_hwm = lambda: None  # type: ignore[method-assign]
    ad._drain_pending_releases = lambda: 0  # type: ignore[method-assign]
    ad.clear_all_speculative_loopback_caches = lambda **_kw: 0  # type: ignore[method-assign]
    ad.available_kv_bytes = lambda **_kw: 1024 * MIB  # type: ignore[method-assign]
    ad.evict_idle_kv_to_host = lambda *a, **kw: evict_calls.append(int(kw.get("reclaim_delta_bytes") or 0)) or 0  # type: ignore[method-assign]

    state = {"free_drv": 1500 * MIB, "unused_pt": 4700 * MIB}
    ad._cuda_unused_reserved_bytes = lambda: state["unused_pt"]  # type: ignore[method-assign]

    def _fake_mem_info(_dev: Any = None) -> tuple[int, int]:
        return (state["free_drv"], 40442 * MIB)

    def _fake_empty_cache() -> None:
        empty_calls.append(1)
        state["free_drv"] += state["unused_pt"]
        state["unused_pt"] = 0

    monkeypatch.setattr(torch.cuda, "mem_get_info", _fake_mem_info)
    monkeypatch.setattr(torch.cuda, "empty_cache", _fake_empty_cache)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: state["unused_pt"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)

    # Case A: Steady state (`free_drv=1500 + unused_pt=4700 = 6200 >= 6144`, `free_drv >= 256`) -> NO churn!
    assert ad._ensure_cuda_driver_headroom_for_dit(6144 * MIB) == 0
    assert release_calls == []
    assert empty_calls == []

    # Case B: Sub-deadband deficit (`eff_free=6000`, deficit `144 MiB < 256 MiB`, `free_drv=1500 >= 256`) -> NO overflow trim!
    state["unused_pt"] = 4500 * MIB
    assert ad._ensure_cuda_driver_headroom_for_dit(6144 * MIB) == 0
    assert release_calls == []

    # Case C: Real deficit (`free_drv=1000`, `unused_pt=4500` -> deficit `644 MiB >= 256 MiB`):
    # MUST release only `644 MiB` of VMM overflow FIRST and NOT dump PyTorch's 4500 MiB warm cache beforehand!
    empty_calls.clear()
    state["free_drv"] = 1000 * MIB
    state["unused_pt"] = 4500 * MIB
    orig_release = ad.vmm.release_free_overflow_bytes

    def _release_and_credit(target: int = 0) -> int:
        got = orig_release(target)
        state["free_drv"] += got
        return got

    ad.vmm.release_free_overflow_bytes = _release_and_credit  # type: ignore[method-assign]
    trimmed = ad._ensure_cuda_driver_headroom_for_dit(6144 * MIB)
    assert trimmed == 644 * MIB
    assert release_calls == [644 * MIB]
    assert empty_calls == []  # PyTorch warm 4.5 GiB VAE cache preserved intact!

    # Case D: `_reclaim_for_oom` on `VmmOutOfMemoryError` MUST NOT release VMM overflow back to driver!
    release_calls.clear()
    ad._reclaim_for_oom(exclude_ctx_ids=("s0",), exc=VmmOutOfMemoryError("fine kv full"))
    assert release_calls == []
    assert flushed["n"] >= 1

    # Case E: `_reclaim_for_oom` on non-VMM CUDA OOM trims bounded `2048 * MIB` (never `0 -> SIZE_MAX`).
    release_calls.clear()
    ad._reclaim_for_oom(exclude_ctx_ids=("s0",), exc=RuntimeError("CUDA out of memory"))
    assert release_calls == [2048 * MIB]

    # Case F: `_prepare_dit_headroom` for `kv_vmm_only` at 1024px uses 2,048 MiB pre-DiT threshold
    # (no premature 5.5 GiB overflow dump when `free_drv + unused_pt == 3584 MiB`).
    release_calls.clear()
    empty_calls.clear()
    state["free_drv"] = 3072 * MIB
    state["unused_pt"] = 512 * MIB
    ad._prepare_dit_headroom("p0", 1024, 1024, has_pending=False, use_idle_kv_swap=True)
    assert release_calls == []
    assert empty_calls == []


# ---------------------------------------------------------------------------
# Task 3: 35 GiB Strict-Quota Expert Reload Recovery & Guard Hardening
# ---------------------------------------------------------------------------
def test_35gib_expert_reload_vmm_headroom_and_xfer_pin_wait() -> None:
    """Reproduces the `0bf5c52` 35 GiB `q=0.40` layer-27 reload OOM (`allow_overflow=0`):
    7 super-slots missing (`448 MiB`), `free_super=6`, `free_fine=24` (stranded `< 32`), and
    an idle session temporarily pinned by an overlapping Path-A NCCL stream send on XFER thread.
    `_ensure_expert_reload_vmm_headroom` MUST wait for the pin to clear, swap idle KV, flush swaps,
    and coalesce fine->super so all 7 super-slots are ready before `prefetch_expert_async`."""
    from morphserve.models.bagel_adapter import BagelCPTGAdapter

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

    ad = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad.policy = SimpleNamespace(
        super_handle_mib=64,
        allow_vmm_overflow=False,
        use_idle_kv_swap=True,
        kv_eviction_mode="swap",
    )
    ad.vmm = _StrictQuotaVmm()
    ad.pager = SimpleNamespace(num_layers=28, layer_stride_bytes=448 * MIB, total_mirror_bytes=12544 * MIB)
    ad._ctx_lock = threading.RLock()
    ad._active_ctx_pins = {"s_dit": 1, "s_xfer": 1}  # `s_xfer` pinned by Path-A NCCL send!
    ad._release_drain_cb = None
    ad._quota_constrained = True
    ad.available_kv_bytes = lambda **_kw: vmm_state["pool_free_bytes"]  # type: ignore[method-assign]

    def _evict_idle(_target: int, exclude_ctx_ids: Any = (), **_kw: Any) -> int:
        with ad._ctx_lock:
            if ad._active_ctx_pins.get("s_xfer", 0) > 0:
                return 0  # Still pinned by XFER thread!
        # Once unpinned, swapping `s_xfer` frees 16 fine pages (32 MiB) -> 24 + 16 = 40 >= 32 -> 1 super-slot!
        vmm_state["fine_pool_free_pages"] += 16
        vmm_state["pool_free_bytes"] += 16 * 2 * MIB
        return 16 * 2 * MIB

    ad.evict_idle_kv_to_host = _evict_idle  # type: ignore[method-assign]

    def _release_xfer_pin_soon() -> None:
        time.sleep(0.03)
        with ad._ctx_lock:
            ad._active_ctx_pins.pop("s_xfer", None)

    t = threading.Thread(target=_release_xfer_pin_soon, daemon=True)
    t.start()
    reclaimed = ad._ensure_expert_reload_vmm_headroom(exclude_ctx_ids=("s_dit",), wait_for_pins_s=0.5)
    t.join(timeout=1.0)

    assert reclaimed > 0
    assert vmm_state["super_pool_free_handles"] == 7  # Exact 7 super-slots ready for layer 27!
    assert len(coalesce_calls) >= 1
    assert flush_calls["n"] >= 2


def test_35gib_should_scope_vae_and_quota_defrag_hardening(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify tightened 35 GiB `_should_scope_vae` (`4480 MiB` 1024px decode, `3072/2304 MiB` encode),
    `_quota_defrag_pytorch` checking `(pt_cap - res) < cap_headroom`, and `_has_mid_dit_vmm_headroom_for_ar`
    enforcing PyTorch headroom even with `enable_graceful_admission_control=False`."""
    torch = pytest.importorskip("torch")
    import morphserve.models.bagel_adapter as ba
    from morphserve.engine.config import EnginePolicyConfig

    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=8, gpu_memory_quota_mib=35840.0, preemption_mode="non_preemptive")
    ad = ba.BagelCPTGAdapter.__new__(ba.BagelCPTGAdapter)
    ad.rank = 0
    ad.cuda_device_index = 0
    ad.policy = pol
    ad.device = torch.device("cuda:0")
    ad.role = pol.role_of(0)
    ad._init_gpu_lifecycle_state()
    ad.vmm = None
    ad.naive_offloader = None
    ad.pacer = None
    ad.sched = None
    ad.interceptor = SimpleNamespace(
        enable_shared_prefix_cfg=lambda **_kw: None,
        set_batch_invariant_decode=lambda _v: None,
    )
    ad._ctx_store = {}
    ad._memory_plan = {}
    ad._quota_constrained = False
    ad._max_pytorch_reserved_mib = 0.0
    ad._max_reserved_mib = 0.0
    ad._vmm_initial_pool_mib = 0.0
    ad._should_scope_vae_fn = None
    ad.pipeline = SimpleNamespace(bagel=None)
    ad._nvml_poller = None
    ad._ensure_nvml_poller = lambda: None  # type: ignore[method-assign]
    ad._is_cuda_device = lambda: True  # type: ignore[method-assign]
    ad._cuda_unused_reserved_bytes = lambda: 0  # type: ignore[method-assign]
    ad._update_hwm = lambda: None  # type: ignore[method-assign]
    ad._vmm_physical_pool_mib = lambda: 0.0  # type: ignore[method-assign]
    ad.resident_alpha = lambda: 1.0  # type: ignore[method-assign]
    ad.reported_kv_free_bytes = lambda: 2048 * MIB  # type: ignore[method-assign]

    scope_gate: dict[str, Any] = {}
    ad.pager = SimpleNamespace(
        mirror=object(),
        total_mirror_bytes=12544 * MIB,
        num_layers=28,
        layer_stride_bytes=448 * MIB,
        bind_vmm=lambda *_a, **_kw: None,
        set_scope_vae_gate=lambda fn: scope_gate.__setitem__("fn", fn),
    )
    ad._aligned_pager_mirror_mib = lambda _h: 12544  # type: ignore[method-assign]

    class _StubVmm:
        def __init__(self, **kwargs: Any) -> None:
            self.allow_overflow = bool(kwargs.get("allow_overflow", False))
            self.max_pool_bytes = int(kwargs.get("max_pool_bytes", 0))

        def stats_dict(self) -> dict[str, int]:
            return {"pool_total_bytes": 14848 * MIB, "pool_free_bytes": 2048 * MIB}

    monkeypatch.setattr(ba, "TriPoolVMM", _StubVmm)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (20000 * MIB, 40442 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 15600 * MIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 15600 * MIB)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d=None: 15600 * MIB)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    ad.bind_runtime_resources()

    gate = scope_gate["fn"]
    pt_cap_mib = float(ad._memory_plan["pytorch_cap_mib"])
    # Real 35 GiB steady-state free PT (`4368 MiB < 4480 MiB`) MUST scope 1024px decode!
    res_low = int((pt_cap_mib - 4368.0) * MIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: res_low)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: res_low)
    assert gate(True, height=1024, width=1024, batch_size=1) is True
    assert gate(False, height=1024, width=1024, batch_size=1) is False

    # With 4568 MiB free (>= 4480 MiB), 1024px b=1 decode stays un-scoped; `_force_scoped_vae_once` overrides it.
    res_ok = int((pt_cap_mib - 4568.0) * MIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: res_ok)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: res_ok)
    assert gate(True, height=1024, width=1024, batch_size=1) is False
    ad._force_scoped_vae_once = True
    assert gate(True, height=1024, width=1024, batch_size=1) is True
    ad._force_scoped_vae_once = False

    # `_quota_defrag_pytorch`: when `pt_cap - res = 800 MiB < 1280 MiB` and `unused = 300 MiB >= 256 MiB`,
    # MUST defragment even though `pt_cap - alloc = 1100 MiB` (or `>= 1280 MiB`)!
    defrag_calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: defrag_calls.append(1))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: int((pt_cap_mib - 800.0) * MIB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: int((pt_cap_mib - 1400.0) * MIB))
    assert ad._quota_defrag_pytorch(unused_thresh_bytes=1024 * MIB, cap_headroom_bytes=1280 * MIB) is True
    assert len(defrag_calls) == 1

    # Negative boundary: `unused = 200 MiB < 256 MiB` MUST NOT defragment.
    defrag_calls.clear()
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: int((pt_cap_mib - 800.0) * MIB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: int((pt_cap_mib - 1000.0) * MIB))
    assert ad._quota_defrag_pytorch(unused_thresh_bytes=1024 * MIB, cap_headroom_bytes=1280 * MIB) is False
    assert defrag_calls == []

    # `_has_mid_dit_vmm_headroom_for_ar`: enforces PyTorch headroom under `_quota_constrained` even with guard OFF.
    ad.policy.enable_graceful_admission_control = False
    ad._available_mid_dit_vmm_bytes = lambda **_kw: 4096 * MIB  # type: ignore[method-assign]
    ad._estimate_preempt_ar_vmm_demand_bytes = lambda _m: 256 * MIB  # type: ignore[method-assign]
    ad.reported_pt_free_bytes = lambda: 512 * MIB  # type: ignore[method-assign]
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "ar0", "image_paths": ["a.png"]}, enclosing_ctx_id="dit0") is False
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "ar0", "prompt": "hi"}, enclosing_ctx_id="dit0") is True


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

    # 2) `MorphServeClusterEngine`: `EXEC_DIT` forwarding & multi-GPU shared-mirror env guard
    seen_env: dict[str, Any] = {}

    class _FakeFleet:
        def start(self, **_kw: Any) -> dict[str, Any]:
            seen_env["lazy_during_start"] = os.environ.get("MORPHSERVE_LAZY_HOST_MIRROR")
            return {"host_shmem_delta_gib": 0.0, "workers": {0: {"resident_alpha": 1.0, "kv_free_bytes": 4 * GIB}}}

        def stop(self) -> None:
            pass

    monkeypatch.delenv("MORPHSERVE_LAZY_HOST_MIRROR", raising=False)
    monkeypatch.delenv("MORPHSERVE_VAE_BATCH_SIZE", raising=False)
    pol8 = EnginePolicyConfig.from_preset("morphserve", num_gpus=8)
    eng2 = MorphServeClusterEngine(pol8, tmp_path, tmp_path, tmp_path / "t2", fleet=_FakeFleet(), vae_batch_size=2)
    eng2.start()
    assert seen_env["lazy_during_start"] == "0"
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
    ad = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad.rank = 0
    ad.cuda_device_index = 0
    ad.policy = pol1
    ad.role = "unified"
    ad._init_gpu_lifecycle_state()
    ad._nvml_poller = None
    ad._ensure_nvml_poller = lambda: None  # type: ignore[method-assign]
    ad._naive_offload_held_ctx_ids = set()
    ad._direct_swapped_stream_pins = {}
    ad._img_cache = {}
    ad.pipeline = pipe
    ad.device = torch.device("cpu")
    ad.naive_offloader = None
    ad.sched = None
    ad.pacer = None
    ad.interceptor = SimpleNamespace(generation_session=lambda **_kw: nullcontext())
    ad._quota_constrained = False
    ad._memory_plan = {"quota_constrained": False, "arena2_40gb_scoped_vae": False}
    ad._ctx_lock = threading.RLock()
    ad._active_ctx_pins = {}
    ad._ctx_last_used_s = {}
    ad._pending_h2d_weight_ms = {}
    ad._pending_vae_encode_ms = {}
    ad._pending_loaded_layers = {}
    ad._pending_h2d_weight_bytes = {}
    ad._calibrated_layer_ms_by_hw = {}
    ad._calibrated_ar_step_ms = 55.0
    ad._transient_expert_reloads = 0
    ad._transient_expert_reload_layers = 0
    ad._active_vae_resolution = 512
    ad._active_vae_batch_size = 1
    ad._force_scoped_vae_once = False
    ad._suppress_oom_overflow_trim = False
    ad._default_vae_batch_size = 2
    ad._should_scope_vae_fn = lambda is_decode, **_kw: bool(is_decode)
    ad._release_drain_cb = None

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
