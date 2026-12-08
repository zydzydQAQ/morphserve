"""Seam 5 TDD suite: Layer-4 `HbmBudgetCoordinator`, `AllocatorScopeController`, `ParamFilterSpec`,
`VaeScopePolicy`/`VaeScopeGate`, `device_probe` promotion, and `UnifiedModelRuntime` delegation."""

from __future__ import annotations

import ast
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any
import weakref

import pytest

MIB = 1024**2
GIB = 1024**3
REPO_ROOT = Path(__file__).resolve().parents[2]
VMM_DIR = REPO_ROOT / "python" / "morphserve" / "vmm"


# ---------------------------------------------------------------------------
# 1. Layer 4 Strict DAG & Model-Agnostic Pager AST Firewall
# ---------------------------------------------------------------------------
def test_layer4_vmm_ast_firewall_zero_upward_imports_and_zero_bagel_tokens() -> None:
    """Layer 4 (`python/morphserve/vmm/*.py`) must NEVER import models/engine/worker/vllm
    and must contain ZERO model-specific identifiers/literals or bare empty_cache calls."""
    forbidden_prefixes = (
        "morphserve.models",
        "morphserve.engine",
        "morphserve.worker",
        "vllm",
        "vllm_omni",
    )
    forbidden_substrings = ("moe_gen", ".gen_exp.", ".gen_weight", "internvl_u", "internvlu", "image_paths", "use_prev_image")
    forbidden_exact_strings = {"bagel", "internvl_u", "image_paths", "use_prev_image", "budget.internvlu_plan"}
    forbidden_identifiers = {
        "bagel",
        "internvl_u",
        "image_paths",
        "use_prev_image",
        "bagel_quota_cuda_reserve_mib",
        "internvlu_quota_cuda_reserve_mib",
        "quota_reserve_kind",
    }
    import_violations: list[str] = []
    token_violations: list[str] = []
    bare_cuda_violations: list[str] = []

    for path in sorted(VMM_DIR.glob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        strict_no_bagel_substring = path.name != "kv_cache.py"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == p or alias.name.startswith(f"{p}.") for p in forbidden_prefixes):
                        import_violations.append(f"{rel}:{node.lineno}: import {alias.name}")
                    for ident in (alias.name, alias.asname):
                        if ident and (ident in forbidden_identifiers or "internvl" in ident.lower() or (strict_no_bagel_substring and "bagel" in ident.lower())):
                            token_violations.append(f"{rel}:{node.lineno}: forbidden import identifier {ident!r}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0 and any(mod == p or mod.startswith(f"{p}.") for p in forbidden_prefixes):
                    import_violations.append(f"{rel}:{node.lineno}: from {mod} import ...")
                for alias in node.names:
                    for ident in (alias.name, alias.asname):
                        if ident and (ident in forbidden_identifiers or "internvl" in ident.lower() or (strict_no_bagel_substring and "bagel" in ident.lower())):
                            token_violations.append(f"{rel}:{node.lineno}: forbidden import identifier {ident!r}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value
                low = val.lower()
                if val in forbidden_exact_strings:
                    token_violations.append(f"{rel}:{node.lineno}: forbidden string literal {val!r}")
                else:
                    for tok in forbidden_substrings:
                        if tok in low:
                            token_violations.append(f"{rel}:{node.lineno}: hardcoded token {tok!r}")
                    if strict_no_bagel_substring and "bagel" in low:
                        token_violations.append(f"{rel}:{node.lineno}: hardcoded 'bagel' literal in {rel}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                nm = node.name
                if nm in forbidden_identifiers or "internvl" in nm.lower() or (strict_no_bagel_substring and "bagel" in nm.lower()):
                    token_violations.append(f"{rel}:{node.lineno}: forbidden def/class name {nm!r}")
            elif isinstance(node, ast.Name):
                nm = node.id
                if nm in forbidden_identifiers or "internvl" in nm.lower() or (strict_no_bagel_substring and "bagel" in nm.lower()):
                    token_violations.append(f"{rel}:{node.lineno}: forbidden identifier {nm!r}")
            elif isinstance(node, ast.arg):
                nm = node.arg
                if nm in forbidden_identifiers or "internvl" in nm.lower() or (strict_no_bagel_substring and "bagel" in nm.lower()):
                    token_violations.append(f"{rel}:{node.lineno}: forbidden arg name {nm!r}")
            elif isinstance(node, ast.Attribute):
                nm = node.attr
                if nm in forbidden_identifiers or "internvl" in nm.lower() or (strict_no_bagel_substring and "bagel" in nm.lower()):
                    token_violations.append(f"{rel}:{node.lineno}: forbidden attribute {nm!r}")
                if path.name in ("tripool.py", "pager.py", "kv_cache.py") and nm in (
                    "empty_cache",
                    "set_per_process_memory_fraction",
                ):
                    bare_cuda_violations.append(f"{rel}:{node.lineno}: bare .{nm}()")

    assert not import_violations, "Layer 4 upward import violation:\n" + "\n".join(import_violations)
    assert not token_violations, "Model-specific token/identifier in Layer 4:\n" + "\n".join(token_violations)
    assert not bare_cuda_violations, "Bare CUDA allocator/cache call outside device_probe/budget_coordinator:\n" + "\n".join(
        bare_cuda_violations
    )


def test_device_probe_promoted_to_layer4_with_identical_compat_reexport() -> None:
    from morphserve.models import device_probe as models_dp
    from morphserve.vmm import (
        CudaGpuDeviceProbe,
        FakeGpuDeviceProbe,
        GpuDeviceProbe,
    )
    from morphserve.vmm import device_probe as vmm_dp

    assert models_dp.GpuDeviceProbe is vmm_dp.GpuDeviceProbe is GpuDeviceProbe
    assert models_dp.CudaGpuDeviceProbe is vmm_dp.CudaGpuDeviceProbe is CudaGpuDeviceProbe
    assert models_dp.FakeGpuDeviceProbe is vmm_dp.FakeGpuDeviceProbe is FakeGpuDeviceProbe


# ---------------------------------------------------------------------------
# 2. AllocatorScopeController, Collision Guard, Ref-Counted Fraction & Cache Gate
# ---------------------------------------------------------------------------
def test_allocator_scope_controller_collision_nesting_fraction_and_empty_cache_guard() -> None:
    from morphserve.vmm.budget_coordinator import (
        AllocatorScopeCollisionError,
        AllocatorScopeController,
    )
    from morphserve.vmm.device_probe import FakeGpuDeviceProbe

    probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=10_000.0, allocated_mib=14_000.0, reserved_mib=15_000.0)
    hwm_calls = {"n": 0}
    ext_tag = {"val": None}

    ctrl = AllocatorScopeController(
        probe=probe,
        external_allocator_tag_fn=lambda: ext_tag["val"],
        update_hwm_cb=lambda: hwm_calls.__setitem__("n", hwm_calls["n"] + 1),
    )

    ctrl.set_baseline_memory_fraction(0.50, apply_now=True)
    assert probe.memory_fractions_set == [pytest.approx(0.50)]

    # Nested same-tag `tripool_arena2` is permitted and ref-counts fraction lift 0->1 / 1->0!
    with ctrl.allocator_scope("tripool_arena2", lift_memory_fraction=True):
        assert probe.memory_fractions_set == [pytest.approx(0.50), pytest.approx(1.0)]
        with ctrl.allocator_scope("tripool_arena2", lift_memory_fraction=True):
            assert len(probe.memory_fractions_set) == 2
            # Entering `vllm_cumem` while `tripool_arena2` is active MUST fail fast!
            with pytest.raises(AllocatorScopeCollisionError):
                with ctrl.allocator_scope("vllm_cumem"):
                    pass
        # Inner exit must NOT restore baseline yet!
        assert len(probe.memory_fractions_set) == 2
    # Outermost exit restores baseline fraction once!
    assert probe.memory_fractions_set == [pytest.approx(0.50), pytest.approx(1.0), pytest.approx(0.50)]

    # Entering `tripool_arena2` while `vllm_cumem` is active (in-stack) raises collision error.
    with ctrl.allocator_scope("vllm_cumem"):
        with pytest.raises(AllocatorScopeCollisionError):
            with ctrl.allocator_scope("tripool_arena2"):
                pass
        # Non-OOM `release_torch_cache` is suppressed when `vllm_cumem` is active!
        assert ctrl.release_torch_cache("non_oom_trim", min_unused_bytes=256 * MIB) == 0
        assert probe.empty_cache_calls == 0
        assert ctrl.suppressed_empty_cache_by_reason["non_oom_trim"] == 1
        # Emergency/OOM `allow_inside_pool=True` still succeeds if explicitly requested.
        freed_oom = ctrl.release_torch_cache("oom_inside", allow_inside_pool=True)
        assert freed_oom == 1000 * MIB
        assert probe.empty_cache_calls == 1
        assert ctrl.empty_cache_calls_by_reason["oom_inside"] == 1

    # External callback reporting `vllm_cumem` ALSO triggers both collision guard and suppression!
    probe.set_memory_state(allocated_mib=14_000.0, reserved_mib=14_512.0)
    ext_tag["val"] = "vllm_cumem"
    with pytest.raises(AllocatorScopeCollisionError):
        with ctrl.allocator_scope("tripool_arena2"):
            pass
    assert ctrl.release_torch_cache("ext_suppressed") == 0
    assert probe.empty_cache_calls == 1

    # Clear external tag: min_unused_bytes hysteresis works cleanly.
    ext_tag["val"] = None
    assert ctrl.release_torch_cache("too_small", min_unused_bytes=1024 * MIB) == 0
    assert probe.empty_cache_calls == 1
    freed = ctrl.release_torch_cache("normal_defrag", min_unused_bytes=256 * MIB)
    assert freed == 512 * MIB
    assert probe.empty_cache_calls == 2
    assert hwm_calls["n"] == 2
    assert ctrl.empty_cache_calls_by_reason["normal_defrag"] == 1


def test_tripool_vmm_binds_budget_coordinator_for_collision_nesting_and_zero_retention() -> None:
    from morphserve.vmm import (
        AllocatorScopeCollisionError,
        HbmBudgetCoordinator,
        SimulatedTriPoolBackend,
    )
    from morphserve.vmm.device_probe import FakeGpuDeviceProbe

    probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=20_000.0, allocated_mib=15_000.0, reserved_mib=15_500.0)
    coord = HbmBudgetCoordinator(probe=probe)
    coord.set_baseline_memory_fraction(0.49, apply_now=True)

    vmm = SimulatedTriPoolBackend(super_pool_mib=24, fine_kv_pool_mib=0, super_handle_mib=8, allow_overflow=False)
    try:
        vmm.set_budget_coordinator(coord)
        vmm.set_scoped_torch_hooks(pt_quota_fraction=0.49)

        # Nested `transient_scope()` succeeds (`scope_depth == 2`)
        with vmm.transient_scope():
            assert vmm.scope_depth == 1
            with vmm.transient_scope():
                assert vmm.scope_depth == 2
        assert vmm.scope_depth == 0

        # Entering `transient_scope` or `run_in_transient_scope` under `vllm_cumem` raises collision error!
        with coord.allocator_scope("vllm_cumem"):
            with pytest.raises(AllocatorScopeCollisionError):
                with vmm.transient_scope():
                    pass
            with pytest.raises(AllocatorScopeCollisionError):
                vmm.run_in_transient_scope(lambda: 42)
        assert vmm.scope_depth == 0

        # `run_in_transient_scope` lifts fraction on enter, restores on exit, and retains zero output refs!
        class _TransientBox:
            def __init__(self, v: int) -> None:
                self.v = v

        box_refs: list[weakref.ref[Any]] = []
        fracs_before = len(probe.memory_fractions_set)

        def _produce() -> _TransientBox:
            b = _TransientBox(99)
            box_refs.append(weakref.ref(b))
            return b

        out = vmm.run_in_transient_scope(_produce, clone_fn=lambda b: _TransientBox(b.v + 1))
        assert out.v == 100
        assert probe.memory_fractions_set[fracs_before:] == [pytest.approx(1.0), pytest.approx(0.49)]
        assert box_refs[0]() is None  # Transient box NOT retained by coordinator or scope!
    finally:
        vmm.shutdown()


# ---------------------------------------------------------------------------
# 3. OSDI '27 Planning Regimes (35 GiB BAGEL, 12 GiB InternVL-U, 40 GB Elastic)
# ---------------------------------------------------------------------------
def test_budget_coordinator_35gib_bagel_1g_and_8g_and_load_fraction() -> None:
    from morphserve._core import bagel_quota_cuda_reserve_mib
    from morphserve.vmm import BudgetPlanSpec, HbmBudgetCoordinator, SimulatedTriPoolBackend
    from morphserve.vmm.device_probe import FakeGpuDeviceProbe

    for num_gpus, exp_res, exp_pt_cap in ((8, 1408.0, 19968.0), (1, 1216.0, 20160.0)):
        probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=24_000.0, allocated_mib=15_500.0, reserved_mib=15_600.0)
        spec = BudgetPlanSpec(
            cuda_reserve_fn=bagel_quota_cuda_reserve_mib,
            num_gpus=num_gpus,
            use_tripool_vmm=True,
            use_scoped_vae=True,
            super_pool_mib=12_544,
            fine_kv_pool_mib=1_920,
            super_handle_mib=64,
            allow_vmm_overflow=False,
            gpu_memory_quota_mib=35.0 * 1024.0,
        )
        coord = HbmBudgetCoordinator(probe=probe, plan_spec=spec)
        load_frac = coord.apply_load_quota_fraction(spec)
        assert load_frac == pytest.approx((35840.0 - exp_res) / 40_442.0, abs=1e-4)

        fake_pager = SimpleNamespace(
            mirror=object(),
            total_mirror_bytes=12_544 * MIB,
            num_layers=28,
            layer_stride_bytes=448 * MIB,
            layer_stride_mib=448,
            spec=SimpleNamespace(vae_scope_policy=None),
            bind_vmm=lambda *_a, **_kw: None,
            set_scope_vae_gate=lambda _g: None,
            set_budget_coordinator=lambda _c: None,
            needs_lazy_d2d_migration=lambda: False,
            unfreed_param_bytes=lambda: 0,
        )
        captured: dict[str, Any] = {}

        def _cap_vmm(**kw: Any) -> SimulatedTriPoolBackend:
            captured.update(kw)
            return SimulatedTriPoolBackend(
                device=kw["device"],
                super_pool_mib=16,
                fine_kv_pool_mib=8,
                super_handle_mib=8,
                allow_overflow=kw["allow_overflow"],
                max_pool_bytes=kw.get("max_pool_bytes"),
            )

        plan, vmm = coord.plan_and_bind_vmm(spec, pager=fake_pager, rank=0, vmm_factory=_cap_vmm)
        try:
            d = plan.to_dict()
            assert d["quota_constrained"] is True
            assert d["super_pool_mib"] == 12_544
            assert d["fine_kv_pool_mib"] == 1_920
            assert d["vmm_physical_pool_mib"] == 14_464
            assert d["cuda_nccl_reserve_mib"] == pytest.approx(exp_res, abs=0.1)
            assert d["pytorch_cap_mib"] == pytest.approx(exp_pt_cap, abs=0.1)
            assert d["allow_overflow"] is False
            assert captured["super_pool_mib"] == 12_544
            assert captured["fine_kv_pool_mib"] == 1_920
            assert captured["allow_overflow"] is False
            assert captured["max_pool_bytes"] == 14_464 * MIB
            assert probe.memory_fractions_set[-1] == pytest.approx(exp_pt_cap / 40_442.0, abs=1e-4)
        finally:
            if vmm is not None:
                vmm.shutdown()


def test_budget_coordinator_12gib_internvlu_plan_via_cpp_rpc() -> None:
    from morphserve._core import internvlu_quota_cuda_reserve_mib
    from morphserve.models.internvl_u_adapter import compute_internvlu_memory_plan
    from morphserve.vmm import BudgetPlanSpec, HbmBudgetCoordinator, SimulatedTriPoolBackend
    from morphserve.vmm.device_probe import FakeGpuDeviceProbe

    probe = FakeGpuDeviceProbe(total_mib=40_960.0, free_mib=36_000.0, allocated_mib=3_200.0, reserved_mib=3_200.0)
    spec = BudgetPlanSpec(
        cuda_reserve_fn=internvlu_quota_cuda_reserve_mib,
        precomputed_plan_fn=compute_internvlu_memory_plan,
        num_gpus=8,
        routing_mode="dual_path",
        use_tripool_vmm=True,
        use_scoped_vae=True,
        super_pool_mib=4096,
        fine_kv_pool_mib=128,
        super_handle_mib=64,
        allow_vmm_overflow=False,
        gpu_memory_quota_mib=12.0 * 1024.0,
    )
    coord = HbmBudgetCoordinator(probe=probe, plan_spec=spec)
    fake_pager = SimpleNamespace(
        mirror=object(),
        total_mirror_bytes=3840 * MIB,
        num_layers=20,
        layer_stride_bytes=192 * MIB,
        layer_stride_mib=192,
        spec=SimpleNamespace(vae_scope_policy=None),
        bind_vmm=lambda *_a, **_kw: None,
        set_scope_vae_gate=lambda _g: None,
        set_budget_coordinator=lambda _c: None,
        needs_lazy_d2d_migration=lambda: False,
    )
    plan, vmm = coord.plan_and_bind_vmm(
        spec,
        pager=fake_pager,
        rank=0,
        vmm_factory=lambda **kw: SimulatedTriPoolBackend(
            device=kw["device"], super_pool_mib=16, fine_kv_pool_mib=8, super_handle_mib=8, allow_overflow=kw["allow_overflow"]
        ),
    )
    try:
        d = plan.to_dict()
        assert d["quota_constrained"] is True
        assert d["allow_overflow"] is False
        assert d["super_pool_mib"] > 0
        assert len(probe.memory_fractions_set) == 1
        assert 0.05 <= probe.memory_fractions_set[0] <= 1.0
    finally:
        if vmm is not None:
            vmm.shutdown()


# ---------------------------------------------------------------------------
# 4. Unified Pin Registry & `_pin_release_epoch` Race Closure (6b84344)
# ---------------------------------------------------------------------------
def test_pin_release_epoch_closes_concurrent_drop_and_repin_race() -> None:
    """Reproduces the `6b84344` race: while `ensure_expert_reload_headroom(wait_for_pins_s=0.0)`
    runs pass 1, `s_xfer_1` unpins AND `s_xfer_2` immediately pins (so `other_pinned` stays True!).
    Because `_pin_release_epoch` incremented on `s_xfer_1`'s unpin, the coordinator MUST retry
    eviction immediately and reclaim `s_xfer_1` to reach all 7 super-slots!"""
    from morphserve.vmm import BudgetPlanSpec, HbmBudgetCoordinator
    from morphserve.vmm.device_probe import FakeGpuDeviceProbe

    vmm_state = {
        "super_handle_bytes": 64 * MIB,
        "min_granularity_bytes": 2 * MIB,
        "expert_mapped_handles_current": 189,  # 27/28 layers -> 7 super-slots missing
        "super_pool_free_handles": 6,
        "fine_pool_free_pages": 24,
        "pool_free_bytes": 6 * 64 * MIB + 24 * 2 * MIB,
        "pool_total_bytes": 14848 * MIB,
    }

    class _StrictVmm:
        allow_overflow = False
        max_pool_bytes = 14848 * MIB

        def stats_dict(self) -> dict[str, int]:
            return dict(vmm_state)

        def flush_kv_swaps(self) -> None:
            pass

        def coalesce_fine_to_super(self, max_handles: int = 1) -> int:
            made = min(int(max_handles), vmm_state["fine_pool_free_pages"] // 32)
            if made > 0:
                vmm_state["fine_pool_free_pages"] -= made * 32
                vmm_state["super_pool_free_handles"] += made
            return made

    evict_attempts = {"n": 0}
    swapped: set[str] = set()

    class _RaceStore:
        def __init__(self, coord_box: dict[str, Any]) -> None:
            self._box = coord_box

        def context_ids(self) -> list[str]:
            return ["s_dit", "s_xfer_1", "s_xfer_2"]

        def has_context(self, ctx_id: str) -> bool:
            return ctx_id in ("s_dit", "s_xfer_1", "s_xfer_2")

        def context_is_swapped(self, ctx_id: str) -> bool:
            return ctx_id in swapped

        def context_last_used_s(self, ctx_id: str) -> float:
            return {"s_xfer_1": 1.0, "s_xfer_2": 2.0, "s_dit": 3.0}[ctx_id]

        def context_logical_bytes(self, ctx_id: str) -> int:
            return 32 * MIB

        def clear_speculative_caches(self, exclude_ctx_ids: Any = ()) -> int:
            # On pass 1, simulate concurrent XFER thread dropping s_xfer_1 and immediately pinning s_xfer_2!
            evict_attempts["n"] += 1
            if evict_attempts["n"] == 1:
                c: HbmBudgetCoordinator = self._box["coord"]
                c.unpin_context("s_xfer_1")
                c.pin_context("s_xfer_2")
            return 0

        def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]:
            if ctx_id in swapped:
                return 0, False
            swapped.add(ctx_id)
            vmm_state["fine_pool_free_pages"] += 16
            vmm_state["pool_free_bytes"] += 16 * 2 * MIB
            return 16 * 2 * MIB, False

    box: dict[str, Any] = {}
    spec = BudgetPlanSpec(super_handle_mib=64, allow_vmm_overflow=False, use_idle_kv_swap=True)
    coord = HbmBudgetCoordinator(
        probe=FakeGpuDeviceProbe(is_cuda=True),
        plan_spec=spec,
        store=_RaceStore(box),
    )
    box["coord"] = coord
    coord.attach_runtime_handles(
        vmm=_StrictVmm(),
        pager=SimpleNamespace(num_layers=28, layer_stride_bytes=448 * MIB, total_mirror_bytes=12544 * MIB),
        quota_constrained=True,
    )

    # Pin ref-count epoch invariant: 2 -> 1 does NOT increment epoch; 1 -> 0 DOES!
    coord.pin_context("s_dit")
    coord.pin_context("s_xfer_1")
    coord.pin_context("s_xfer_1")
    e0 = coord.pin_release_epoch
    coord.unpin_context("s_xfer_1")
    assert coord.pin_release_epoch == e0
    assert coord.is_context_pinned("s_xfer_1") is True

    # Even with `wait_for_pins_s=0.0`, the epoch change during pass 1 forces immediate retry!
    reclaimed = coord.ensure_expert_reload_headroom(exclude_ctx_ids=("s_dit",), wait_for_pins_s=0.0)
    assert reclaimed > 0
    assert "s_xfer_1" in swapped
    assert "s_xfer_2" not in swapped
    assert vmm_state["super_pool_free_handles"] == 7


def test_pin_condition_wakes_ensure_expert_reload_immediately_on_unpin() -> None:
    from morphserve.vmm import BudgetPlanSpec, HbmBudgetCoordinator
    from morphserve.vmm.device_probe import FakeGpuDeviceProbe

    vmm_state = {
        "super_handle_bytes": 64 * MIB,
        "min_granularity_bytes": 2 * MIB,
        "expert_mapped_handles_current": 189,
        "super_pool_free_handles": 6,
        "fine_pool_free_pages": 24,
        "pool_free_bytes": 6 * 64 * MIB + 24 * 2 * MIB,
        "pool_total_bytes": 14848 * MIB,
    }
    swapped: set[str] = set()

    class _StrictVmm:
        allow_overflow = False
        max_pool_bytes = 14848 * MIB

        def stats_dict(self) -> dict[str, int]:
            return dict(vmm_state)

        def flush_kv_swaps(self) -> None:
            pass

        def coalesce_fine_to_super(self, max_handles: int = 1) -> int:
            made = min(int(max_handles), vmm_state["fine_pool_free_pages"] // 32)
            if made > 0:
                vmm_state["fine_pool_free_pages"] -= made * 32
                vmm_state["super_pool_free_handles"] += made
            return made

    class _SimpleStore:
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
            swapped.add(ctx_id)
            vmm_state["fine_pool_free_pages"] += 16
            vmm_state["pool_free_bytes"] += 16 * 2 * MIB
            return 16 * 2 * MIB, False

    coord = HbmBudgetCoordinator(
        probe=FakeGpuDeviceProbe(is_cuda=True),
        plan_spec=BudgetPlanSpec(super_handle_mib=64, allow_vmm_overflow=False, use_idle_kv_swap=True),
        store=_SimpleStore(),
    )
    coord.attach_runtime_handles(
        vmm=_StrictVmm(),
        pager=SimpleNamespace(num_layers=28, layer_stride_bytes=448 * MIB, total_mirror_bytes=12544 * MIB),
        quota_constrained=True,
    )
    coord.pin_context("s_dit")
    coord.pin_context("s_xfer", direct_swapped=True)

    def _drop_soon() -> None:
        time.sleep(0.015)
        coord.unpin_context("s_xfer", direct_swapped=True)

    t0 = time.perf_counter()
    thr = threading.Thread(target=_drop_soon, daemon=True)
    thr.start()
    reclaimed = coord.ensure_expert_reload_headroom(exclude_ctx_ids=("s_dit",), wait_for_pins_s=1.0)
    elapsed_s = time.perf_counter() - t0
    thr.join(timeout=1.0)

    assert reclaimed > 0
    assert vmm_state["super_pool_free_handles"] == 7
    assert elapsed_s < 0.35


# ---------------------------------------------------------------------------
# 5. Scoped-VAE Policy, b=2 Native 40 GB Scope (9216/3584 MiB), & OOM Recovery
# ---------------------------------------------------------------------------
def test_vae_decode_scope_b2_native_40gb_lazy_mirror_and_oom_recovery() -> None:
    from morphserve.vmm import (
        BudgetPlanSpec,
        HbmBudgetCoordinator,
        VaeScopeGate,
        VaeScopePolicy,
        VaeShapeInfo,
    )
    from morphserve.vmm.device_probe import FakeGpuDeviceProbe

    probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=2_048.0, allocated_mib=24_000.0, reserved_mib=25_024.0)
    spec = BudgetPlanSpec(use_scoped_vae=True, allow_vmm_overflow=True, use_idle_kv_swap=True)
    coord = HbmBudgetCoordinator(probe=probe, plan_spec=spec, vae_scope_policy=VaeScopePolicy())
    assert isinstance(coord, VaeScopeGate)

    materialized = {"n": 0}

    class _LazyPager:
        num_layers = 28
        layer_stride_bytes = 448 * MIB
        total_mirror_bytes = 12_544 * MIB
        mirror: Any = None

        def materialize_host_mirror_from_vmm(self) -> Any:
            materialized["n"] += 1
            self.mirror = object()
            return self.mirror

    pager = _LazyPager()

    class _Vmm:
        allow_overflow = True
        max_pool_bytes = 21_000 * MIB

        def stats_dict(self) -> dict[str, int]:
            return {
                "pool_total_bytes": 16_512 * MIB,
                "pool_free_bytes": 2_048 * MIB,
                "expert_unpinned_bytes": 12_544 * MIB if pager.mirror is not None else 0,
            }

        def flush_kv_swaps(self) -> None:
            pass

    coord.attach_runtime_handles(vmm=_Vmm(), pager=pager, quota_constrained=False, memory_plan={"quota_constrained": False})

    # Native 40 GB `b=2` 1024px: eff_pt = 2048 + 1024 = 3072 < 10240 -> forces Arena-2 scope,
    # checks 9216 MiB need vs avail_b2 (2048+2048=4096 < 9216) -> materializes lazy mirror once!
    with coord.vae_decode_scope("s0", height=1024, width=1024, vae_batch_size=2):
        assert coord.should_scope_vae(VaeShapeInfo(is_decode=True, height=1024, width=1024, batch_size=2)) is True
        assert materialized["n"] == 1
    # Cleanly restored on exit!
    assert coord.force_scoped_vae_once is False

    # Quota `handle_vae_decode_oom` promotes to forced Arena-2 scope on first OOM!
    probe.set_memory_state(free_mib=4000.0, allocated_mib=14_000.0, reserved_mib=14_512.0)
    coord.attach_runtime_handles(
        vmm=_Vmm(),
        pager=pager,
        quota_constrained=True,
        memory_plan={"quota_constrained": True, "pytorch_cap_mib": 19_968.0},
    )
    assert coord.force_scoped_vae_once is False
    assert coord.handle_vae_decode_oom("s0", RuntimeError("CUDA out of memory"), vae_batch_size=1) is True
    assert coord.force_scoped_vae_once is True
    assert coord.should_scope_vae(VaeShapeInfo(is_decode=True, height=512, width=512, batch_size=1)) is True


# ---------------------------------------------------------------------------
# 6. Declarative ParamFilterSpec, Model Loaders, Pager & VmmNaiveCache Routing
# ---------------------------------------------------------------------------
def test_param_filter_spec_and_model_loader_policies() -> None:
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_loader import (
        BAGEL_GENERATION_PARAM_FILTER,
        BAGEL_VAE_SCOPE_POLICY,
        build_bagel_expert_partition,
    )
    from morphserve.models.internvl_u_loader import (
        INTERNVLU_VAE_SCOPE_POLICY,
        build_internvlu_decoder_partition,
    )
    from morphserve.vmm import ParamFilterSpec, VaeScopePolicy, VaeShapeInfo, build_layer_pack_plans

    flt = ParamFilterSpec(contains_any=("foo",), suffixes_any=(".bar",), exact_any=("baz",))
    assert flt.matches("x.foo.w") is True
    assert flt.matches("x.bar") is True
    assert flt.matches("baz") is True
    assert flt.matches("other") is False
    assert flt.inverted().matches("x.foo.w") is False
    assert flt.inverted().matches("other") is True

    class _Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe_gen_w = torch.nn.Parameter(torch.zeros(4, 4))
            self.und_w = torch.nn.Parameter(torch.zeros(4, 4))

    layers = torch.nn.ModuleList([_Layer(), _Layer()])
    gen_plans, _ = build_layer_pack_plans(layers, param_filter=BAGEL_GENERATION_PARAM_FILTER, super_handle_mib=8)
    assert all([ps.name for ps in p.params] == ["moe_gen_w"] for p in gen_plans)
    und_plans, _ = build_layer_pack_plans(layers, param_filter=BAGEL_GENERATION_PARAM_FILTER.inverted(), super_handle_mib=8)
    assert all([ps.name for ps in p.params] == ["und_w"] for p in und_plans)

    pipe = SimpleNamespace(
        bagel=SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers))),
        vae=None,
    )
    bagel_spec = build_bagel_expert_partition(pipe, role="generation", super_handle_mib=8, wrap_vae=False)
    assert bagel_spec.vae_scope_policy == BAGEL_VAE_SCOPE_POLICY
    assert bagel_spec.vae_scope_policy.quota_decode_1024_mib == 4480
    assert bagel_spec.vae_scope_policy.quota_encode_small_mib == 2304

    iv_pipe = SimpleNamespace(generation_decoder=torch.nn.Linear(4, 4), vae=None)
    iv_spec = build_internvlu_decoder_partition(iv_pipe, super_handle_mib=8, wrap_vae=False)
    assert iv_spec.vae_scope_policy == INTERNVLU_VAE_SCOPE_POLICY
    assert iv_spec.vae_scope_policy.force_always_scope is True

    # Confirm VaeScopePolicy drives HbmBudgetCoordinator.should_scope_vae
    from morphserve.vmm import HbmBudgetCoordinator
    from morphserve.vmm.device_probe import FakeGpuDeviceProbe

    c_iv = HbmBudgetCoordinator(
        probe=FakeGpuDeviceProbe(total_mib=40_960.0, free_mib=30_000.0),
        vae_scope_policy=VaeScopePolicy(force_always_scope=True),
    )
    assert c_iv.should_scope_vae(VaeShapeInfo(is_decode=True, height=512, width=512, batch_size=1)) is True


def test_pager_and_kv_cache_route_empty_cache_through_bound_budget_coordinator() -> None:
    from morphserve.vmm import (
        ExpertPartitionSpec,
        HbmBudgetCoordinator,
        LayerExpertPager,
        LayerPackPlan,
        ParamSlice,
        SimulatedTriPoolBackend,
        VaeShapeInfo,
        VmmNaiveCache,
        VmmOutOfMemoryError,
    )
    from morphserve.vmm.device_probe import FakeGpuDeviceProbe

    probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=10_000.0, allocated_mib=10_000.0, reserved_mib=10_512.0)
    coord = HbmBudgetCoordinator(probe=probe)

    # 1) LayerExpertPager accepts typed VaeScopeGate (`coord`) AND routes empty_cache via `coord`!
    vmm = SimulatedTriPoolBackend(super_pool_mib=16, fine_kv_pool_mib=4, super_handle_mib=8, allow_overflow=True)
    vmm.set_budget_coordinator(coord)
    spec = ExpertPartitionSpec(
        name="gate_test",
        plans=[LayerPackPlan(layer_idx=0, used_bytes=4096, params=[ParamSlice("w", 0, 4096, (1024,), "float32")])],
        layer_stride_bytes=8 * MIB,
        hook_modules=[],
        install_module_hooks=False,
    )
    pager = LayerExpertPager(spec, budget_coordinator=coord)
    try:
        pager.bind_vmm(vmm, initial_alpha=1.0)
        seen: list[VaeShapeInfo] = []

        class _TypedGate:
            def should_scope_vae(self, shape: VaeShapeInfo) -> bool:
                seen.append(shape)
                return False

        pager.set_scope_vae_gate(_TypedGate())
        attempts = {"n": 0}

        def _oom_once(x: Any) -> Any:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("CUDA out of memory")
            return x

        wrapped = pager._wrap_vae_callable(_oom_once, is_decode=True)
        fake_t = SimpleNamespace(shape=(1, 16, 128, 128))
        assert wrapped(fake_t) is fake_t
        assert seen[0] == VaeShapeInfo(is_decode=True, height=1024, width=1024, batch_size=1)
        assert probe.empty_cache_calls >= 1
        assert any(k.startswith("pager_") for k in coord.allocator.empty_cache_calls_by_reason)

        # 2) VmmNaiveCache._ensure_vmm_region_with_reclaim routes overflow empty_cache through `coord`
        #    and suppresses it when `vllm_cumem` is active!
        cache = VmmNaiveCache(num_layers=1, vmm=vmm, max_seq_len=128)
        calls_kv = {"n": 0}
        orig_ensure = vmm.kv_region_ensure

        def _flaky_ensure(rid: int, needed: int, stream_ptr: int = 0) -> int:
            calls_kv["n"] += 1
            if calls_kv["n"] == 1:
                raise VmmOutOfMemoryError("first ensure triggers overflow cache release")
            return orig_ensure(rid, needed, stream_ptr=stream_ptr)

        rid = vmm.kv_region_alloc(4 * MIB)
        vmm.kv_region_ensure = _flaky_ensure  # type: ignore[method-assign]
        probe.set_memory_state(allocated_mib=10_000.0, reserved_mib=10_512.0)

        # Under `vllm_cumem`, non-OOM kv_cache empty_cache is suppressed!
        with coord.allocator_scope("vllm_cumem"):
            with pytest.raises(VmmOutOfMemoryError):
                cache._ensure_vmm_region_with_reclaim(rid, 2 * MIB, 2 * MIB, (), 0)
        assert coord.allocator.suppressed_empty_cache_by_reason.get("kv_cache_vmm_oom_overflow", 0) == 1

        # Outside `vllm_cumem`, it releases >=128 MiB unused PyTorch cache and retries successfully!
        calls_kv["n"] = 0
        cache._ensure_vmm_region_with_reclaim(rid, 2 * MIB, 2 * MIB, (), 0)
        assert coord.allocator.empty_cache_calls_by_reason.get("kv_cache_vmm_oom_overflow", 0) == 1
        cache.close()
    finally:
        pager.close()
        vmm.shutdown()


# ---------------------------------------------------------------------------
# 7. UnifiedModelRuntime Delegation to HbmBudgetCoordinator
# ---------------------------------------------------------------------------
def test_unified_model_runtime_wires_budget_coordinator_and_memory_hooks() -> None:
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.models.backend_seam import SyntheticModelAdapter
    from morphserve.models.runtime import UnifiedModelRuntime
    from morphserve.vmm import (
        AllocatorScopeCollisionError,
        FakeGpuDeviceProbe,
        HbmBudgetCoordinator,
        SimulatedTriPoolBackend,
    )

    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        super_pool_mib=512,
        fine_kv_pool_mib=128,
        allow_vmm_overflow=False,
        preemption_mode="non_preemptive",
    )
    probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=24_000.0, allocated_mib=15_000.0, reserved_mib=15_512.0)
    backend = SyntheticModelAdapter(architecture="tight_mot", num_expert_layers=4, layer_stride_mib=64, kv_turn_bytes=16 * MIB)
    rt = UnifiedModelRuntime(rank=0, policy=pol, backend=backend, cuda_probe=probe, vmm_factory=SimulatedTriPoolBackend)
    try:
        assert isinstance(rt.budget, HbmBudgetCoordinator)
        rt.attach_expert_mirror(None, populate=True)
        rt.bind_runtime_resources()
        assert rt._memory_hooks is not None
        assert rt._memory_hooks.budget_coordinator is rt.budget

        # Runtime pinning shares the exact coordinator pin registry & epoch!
        e0 = rt.budget.pin_release_epoch
        with rt._pinned_ctx("u0"):
            assert rt.is_context_pinned("u0") is True
            assert rt.budget.is_context_pinned("u0") is True
        assert rt.is_context_pinned("u0") is False
        assert rt.budget.pin_release_epoch == e0 + 1

        # VMM bound to runtime shares coordinator allocator collision guard!
        with rt.budget.allocator_scope("vllm_cumem"):
            with pytest.raises(AllocatorScopeCollisionError):
                with rt.vmm.transient_scope():
                    pass
    finally:
        rt.close()


def test_budget_coordinator_model_agnostic_spec_public_properties_and_overflow_cap() -> None:
    """Layer-4 `BudgetPlanSpec` uses injected reserve/plan callables & `default_ar_demand_bytes`
    with zero model names, and `HbmBudgetCoordinator` exposes public pin/plan properties and
    deduplicated `_compute_vmm_overflow_cap_bytes`."""
    from dataclasses import fields
    from types import MappingProxyType
    from morphserve.vmm import BudgetPlanSpec, FakeGpuDeviceProbe, HbmBudgetCoordinator

    field_names = {f.name for f in fields(BudgetPlanSpec)}
    assert "quota_reserve_kind" not in field_names
    assert {"cuda_reserve_mib", "cuda_reserve_fn", "precomputed_plan_fn", "default_ar_demand_bytes"} <= field_names

    # Static reserve + default AR demand with no store parses ZERO model-specific keys from ar_msg
    probe = FakeGpuDeviceProbe(total_mib=40_960.0, free_mib=10_000.0, allocated_mib=10_000.0, reserved_mib=10_000.0)
    spec = BudgetPlanSpec(
        cuda_reserve_mib=1024.0,
        default_ar_demand_bytes=128 * MIB,
        default_ar_pt_headroom_bytes=256 * MIB,
        gpu_memory_quota_mib=16_384.0,
        allow_vmm_overflow=False,
    )
    coord = HbmBudgetCoordinator(probe=probe, plan_spec=spec)
    assert coord.estimate_preempt_ar_demand_bytes({"ctx_id": "x", "image_paths": ["a.png", "b.png"]}) == 128 * MIB
    assert coord.pin_lock is coord._pin_lock
    assert coord.pin_cv is coord._pin_cv
    assert isinstance(coord.active_pins, MappingProxyType)
    assert isinstance(coord.direct_swapped_pins, MappingProxyType)
    with pytest.raises(TypeError):
        coord.active_pins["illegal_direct_write"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        coord.direct_swapped_pins["illegal_direct_write"] = 1  # type: ignore[index]
    assert coord.memory_plan_dict == {}

    # `notify_pin_released_locked` increments epoch cleanly
    e0 = coord.pin_release_epoch
    with coord.pin_lock:
        e1 = coord.notify_pin_released_locked()
    assert e1 == e0 + 1
    assert coord.pin_release_epoch == e0 + 1

    # `record_host_swap_in` decrements `kv_host_pinned_bytes` without underflow
    coord.kv_host_pinned_bytes = 256 * MIB
    coord.record_host_swap_in(256 * MIB)
    assert coord.kv_host_swap_ins == 1
    assert coord.kv_host_pinned_bytes == 0

    # Deduplicated `_compute_vmm_overflow_cap_bytes` helper
    coord.attach_runtime_handles(
        vmm=SimpleNamespace(allow_overflow=True, max_pool_bytes=20_000 * MIB, stats_dict=lambda: {}),
        quota_constrained=False,
    )
    assert coord._compute_vmm_overflow_cap_bytes(
        {"pool_free_bytes": 1000 * MIB, "pool_total_bytes": 18_000 * MIB},
        driver_free_bytes=5000 * MIB,
    ) == 3000 * MIB
    assert coord._compute_vmm_overflow_cap_bytes(
        {"pool_free_bytes": 1000 * MIB, "pool_total_bytes": 18_000 * MIB},
        driver_free_bytes=500 * MIB,
    ) == 1500 * MIB


# ---------------------------------------------------------------------------
# 8. Workstream 2: Decomposed Modules, PinRegistry, OOM, A5, A6, A11.4, B3
# ---------------------------------------------------------------------------
def test_canonical_layer4_oom_classifiers_and_decomposed_reexports() -> None:
    from morphserve.vmm import (
        AllocatorScopeCollisionError,
        AllocatorScopeController,
        BudgetPlanSpec,
        HbmMemoryPlan,
        PinRegistry,
        VaeScopeCoordinator,
        VaeScopeGate,
        VaeScopePolicy,
        VaeShapeInfo,
        VmmOutOfMemoryError,
        allocator_scope,
        budget_coordinator,
        is_oom_exception,
        is_vmm_oom_exception,
        memory_planner,
        oom,
        pin_registry,
        vae_scope,
    )

    assert budget_coordinator.AllocatorScopeCollisionError is allocator_scope.AllocatorScopeCollisionError is AllocatorScopeCollisionError
    assert budget_coordinator.AllocatorScopeController is allocator_scope.AllocatorScopeController is AllocatorScopeController
    assert budget_coordinator.PinRegistry is pin_registry.PinRegistry is PinRegistry
    assert budget_coordinator.BudgetPlanSpec is memory_planner.BudgetPlanSpec is BudgetPlanSpec
    assert budget_coordinator.HbmMemoryPlan is memory_planner.HbmMemoryPlan is HbmMemoryPlan
    assert budget_coordinator.VaeScopeCoordinator is vae_scope.VaeScopeCoordinator is VaeScopeCoordinator
    assert budget_coordinator.VaeScopeGate is vae_scope.VaeScopeGate is VaeScopeGate
    assert budget_coordinator.VaeScopePolicy is vae_scope.VaeScopePolicy is VaeScopePolicy
    assert budget_coordinator.VaeShapeInfo is vae_scope.VaeShapeInfo is VaeShapeInfo
    assert budget_coordinator.is_oom_exception is oom.is_oom_exception is is_oom_exception
    assert budget_coordinator.is_vmm_oom_exception is oom.is_vmm_oom_exception is is_vmm_oom_exception

    class OutOfMemoryError(RuntimeError):
        pass

    assert is_vmm_oom_exception(VmmOutOfMemoryError("pool full")) is True
    assert is_vmm_oom_exception(RuntimeError("Out of VMM memory on device 0")) is True
    assert is_vmm_oom_exception(RuntimeError("CUDA out of memory")) is False
    assert is_vmm_oom_exception(MemoryError("host")) is False

    for exc in (
        MemoryError("host"),
        VmmOutOfMemoryError("vmm"),
        OutOfMemoryError("torch"),
        RuntimeError("CUDA out of memory"),
        RuntimeError("out of vmm memory"),
        RuntimeError("cudaErrorMemoryAllocation"),
        RuntimeError("CUBLAS_STATUS_ALLOC_FAILED"),
        RuntimeError("CUDNN_STATUS_ALLOC_FAILED"),
        RuntimeError("torch_call_dispatcher failed in aten::new_empty"),
    ):
        assert is_oom_exception(exc) is True, f"expected OOM for {exc!r}"
    assert is_oom_exception(ValueError("bad shape")) is False


def test_pin_registry_readonly_views_lifecycle_callbacks_and_rollback() -> None:
    from types import MappingProxyType
    from morphserve.vmm import FakeGpuDeviceProbe, HbmBudgetCoordinator, PinRegistry

    events: list[tuple[str, str]] = []
    fail_acquire = {"boom": False}

    def _on_acq(cid: str) -> None:
        if fail_acquire["boom"]:
            raise RuntimeError("injected swap-in OOM")
        events.append(("acq", cid))

    reg = PinRegistry()
    reg.set_lifecycle_callbacks(
        on_pin_acquired=_on_acq,
        on_pin_released=lambda cid: events.append(("rel", cid)),
        on_direct_swap_pin_acquired=lambda cid: events.append(("ds_acq", cid)),
        on_direct_swap_pin_released=lambda cid: events.append(("ds_rel", cid)),
    )
    assert isinstance(reg.active_pins, MappingProxyType)
    assert isinstance(reg.direct_swapped_pins, MappingProxyType)
    with pytest.raises(TypeError):
        reg.active_pins["c0"] = 1  # type: ignore[index]

    # 0 -> 1 fires acquired; 1 -> 2 does NOT; 2 -> 1 does NOT; 1 -> 0 fires released + bumps epoch!
    e0 = reg.pin_release_epoch
    assert reg.pin_context("c0") == 1
    assert reg.pin_context("c0") == 2
    assert events == [("acq", "c0")]
    assert reg.unpin_context("c0") == 1
    assert events == [("acq", "c0")]
    assert reg.pin_release_epoch == e0
    assert reg.unpin_context("c0") == 0
    assert events == [("acq", "c0"), ("rel", "c0")]
    assert reg.pin_release_epoch == e0 + 1
    assert "c0" not in reg.active_pins

    # Rollback on 0 -> 1 failure leaves pin count at 0 with zero leaked entries!
    fail_acquire["boom"] = True
    with pytest.raises(RuntimeError, match="injected swap-in OOM"):
        reg.pin_context("c_fail")
    assert reg.is_context_pinned("c_fail") is False
    assert "c_fail" not in reg.active_pins
    fail_acquire["boom"] = False

    # Direct-swapped pins fire ONLY direct-swap callbacks (0 -> 1 / 1 -> 0)
    events.clear()
    with reg.direct_swapped_pinned_context("c_ds"):
        assert reg.is_context_pinned("c_ds") is True
        assert reg.is_direct_swapped_pinned("c_ds") is True
        assert reg.direct_swapped_pins["c_ds"] == 1
        assert reg.pin_direct_swapped("c_ds") == 2
        assert reg.unpin_direct_swapped("c_ds") == 1
        assert events == [("ds_acq", "c_ds")]
    assert events == [("ds_acq", "c_ds"), ("ds_rel", "c_ds")]
    assert reg.is_context_pinned("c_ds") is False
    assert reg.is_direct_swapped_pinned("c_ds") is False

    # HbmBudgetCoordinator dispatches optional EvictableStoreAdapter pin lifecycle hooks!
    store_events: list[tuple[str, str]] = []

    class _HookStore:
        def context_ids(self) -> list[str]:
            return []

        def has_context(self, ctx_id: str) -> bool:
            return False

        def context_is_swapped(self, ctx_id: str) -> bool:
            return False

        def context_last_used_s(self, ctx_id: str) -> float:
            return 0.0

        def context_logical_bytes(self, ctx_id: str) -> int:
            return 0

        def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]:
            return 0, False

        def clear_speculative_caches(self, exclude_ctx_ids: Any = ()) -> int:
            return 0

        def on_context_pin_acquired(self, cid: str) -> None:
            store_events.append(("store_acq", cid))

        def on_context_pin_released(self, cid: str) -> None:
            store_events.append(("store_rel", cid))

        def on_direct_swap_pin_acquired(self, cid: str) -> None:
            store_events.append(("store_ds_acq", cid))

        def on_direct_swap_pin_released(self, cid: str) -> None:
            store_events.append(("store_ds_rel", cid))

    coord = HbmBudgetCoordinator(probe=FakeGpuDeviceProbe(is_cuda=True), store=_HookStore())
    with coord.pinned_context("s1"):
        with coord.pinned_context("s1"):
            pass
    with coord.direct_swapped_pinned_context("s2"):
        pass
    assert store_events == [
        ("store_acq", "s1"),
        ("store_rel", "s1"),
        ("store_ds_acq", "s2"),
        ("store_ds_rel", "s2"),
    ]


def test_bug_a6_spec_freed_does_not_satisfy_vmm_reclaim_delta_bytes() -> None:
    """Bug A6 regression: PyTorch speculative cache bytes (`clear_speculative_caches`) must NEVER
    prematurely satisfy a VMM physical-page `reclaim_delta_bytes` request when `self.vmm is not None`."""
    from morphserve.vmm import BudgetPlanSpec, FakeGpuDeviceProbe, HbmBudgetCoordinator

    evicted: list[str] = []

    class _Vmm:
        allow_overflow = False

        def quick_pool_bytes(self) -> tuple[int, int, int]:
            return 1024 * MIB, 0, 0

        def stats_dict(self) -> dict[str, int]:
            return {"pool_total_bytes": 1024 * MIB, "pool_free_bytes": 0, "kv_free_bytes": 0}

    class _Store:
        def context_ids(self) -> list[str]:
            return ["idle_a", "idle_b"]

        def has_context(self, ctx_id: str) -> bool:
            return ctx_id in ("idle_a", "idle_b")

        def context_is_swapped(self, ctx_id: str) -> bool:
            return ctx_id in evicted

        def context_last_used_s(self, ctx_id: str) -> float:
            return 1.0 if ctx_id == "idle_a" else 2.0

        def context_logical_bytes(self, ctx_id: str) -> int:
            return 64 * MIB

        def clear_speculative_caches(self, exclude_ctx_ids: Any = ()) -> int:
            # Huge PyTorch speculative cache release (> requested 64 MiB VMM delta!)
            return 256 * MIB

        def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]:
            evicted.append(ctx_id)
            return 64 * MIB, False

    coord = HbmBudgetCoordinator(
        probe=FakeGpuDeviceProbe(is_cuda=True),
        plan_spec=BudgetPlanSpec(allow_vmm_overflow=False, use_idle_kv_swap=True),
        store=_Store(),
    )
    coord.attach_runtime_handles(vmm=_Vmm(), quota_constrained=True)

    reclaimed = coord.evict_idle_kv_to_host(
        64 * MIB,
        exclude_ctx_ids=(),
        for_dit=True,
        reclaim_delta_bytes=64 * MIB,
    )
    assert reclaimed == 64 * MIB
    assert evicted == ["idle_a"]


def test_bug_a5_run_in_transient_scope_keeps_arena2_tag_through_scope_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug A5 regression: `run_in_transient_scope` MUST keep `'tripool_arena2'` on
    `ctrl.active_pool_stack` all the way through `ms_vmm_scope_end`."""
    from morphserve.vmm import FakeGpuDeviceProbe, HbmBudgetCoordinator, SimulatedTriPoolBackend

    probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=20_000.0, allocated_mib=10_000.0, reserved_mib=10_000.0)
    coord = HbmBudgetCoordinator(probe=probe)
    coord.set_baseline_memory_fraction(0.50, apply_now=True)
    vmm = SimulatedTriPoolBackend(super_pool_mib=24, fine_kv_pool_mib=0, super_handle_mib=8, allow_overflow=False)
    try:
        vmm.set_budget_coordinator(coord)
        stacks_during_scope_end: list[tuple[str, ...]] = []
        fracs_during_scope_end: list[float] = []
        orig_end = vmm._end_vmm_scope

        def _spy_end(stream_ptr: int, *, unwinding_exc: bool = False) -> int:
            stacks_during_scope_end.append(coord.allocator.active_pool_stack)
            fracs_during_scope_end.append(probe.memory_fractions_set[-1])
            return orig_end(stream_ptr, unwinding_exc=unwinding_exc)

        monkeypatch.setattr(vmm, "_end_vmm_scope", _spy_end)

        out = vmm.run_in_transient_scope(lambda: (vmm.allocate_transient_mib(8), "ok")[1])
        assert out == "ok"
        assert stacks_during_scope_end == [("tripool_arena2",)]
        assert fracs_during_scope_end == [pytest.approx(1.0)]
        assert coord.allocator.active_pool_stack == ()
        assert probe.memory_fractions_set[-1] == pytest.approx(0.50)

        # `transient_scope()` also lifts memory fraction consistently under strict quota!
        stacks_during_scope_end.clear()
        fracs_during_scope_end.clear()
        with vmm.transient_scope():
            assert probe.memory_fractions_set[-1] == pytest.approx(1.0)
            vmm.allocate_transient_mib(8)
        assert stacks_during_scope_end == [("tripool_arena2",)]
        assert fracs_during_scope_end == [pytest.approx(1.0)]
        assert probe.memory_fractions_set[-1] == pytest.approx(0.50)
    finally:
        vmm.shutdown()


def test_bug_a11_4_b2_vae_decode_scope_does_not_block_oom_mirror_materialization() -> None:
    """Bug A11.4 regression: when `b2_native_40gb_scope` enters with `mirror is None` and
    `avail_b2 >= arena2_need_b`, `_force_scoped_vae_once` must stay False so a subsequent
    Arena-2 OOM in `handle_vae_decode_oom` can still materialize the lazy host mirror."""
    from morphserve.vmm import BudgetPlanSpec, FakeGpuDeviceProbe, HbmBudgetCoordinator, VaeScopePolicy

    probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=6_000.0, allocated_mib=18_000.0, reserved_mib=18_500.0)
    coord = HbmBudgetCoordinator(
        probe=probe,
        plan_spec=BudgetPlanSpec(use_scoped_vae=True, allow_vmm_overflow=True, use_idle_kv_swap=True),
        vae_scope_policy=VaeScopePolicy(),
    )
    materialized = {"n": 0}

    class _LazyPager:
        num_layers = 28
        layer_stride_bytes = 448 * MIB
        total_mirror_bytes = 12_544 * MIB
        mirror: Any = None

        def materialize_host_mirror_from_vmm(self) -> Any:
            materialized["n"] += 1
            self.mirror = object()
            return self.mirror

    class _HeadroomVmm:
        allow_overflow = True
        max_pool_bytes = 24_000 * MIB

        def quick_pool_bytes(self) -> tuple[int, int, int]:
            return 14_000 * MIB, 6_000 * MIB, 6_000 * MIB

        def stats_dict(self) -> dict[str, int]:
            return {
                "pool_total_bytes": 14_000 * MIB,
                "pool_free_bytes": 6_000 * MIB,
                "expert_unpinned_bytes": 12_544 * MIB if pager.mirror is not None else 0,
            }

        def flush_kv_swaps(self) -> None:
            pass

    pager = _LazyPager()
    coord.attach_runtime_handles(vmm=_HeadroomVmm(), pager=pager, quota_constrained=False, memory_plan={"quota_constrained": False})

    # avail_b2 = 6000 + min(10000, 6000) = 12000 MiB >= 9216 MiB -> mirror NOT materialized eagerly!
    with coord.vae_decode_scope("s0", height=1024, width=1024, vae_batch_size=2):
        assert pager.mirror is None
        assert materialized["n"] == 0
        assert coord.force_scoped_vae_once is False
        # Subsequent Arena-2 OOM MUST enter mirror materialization fallback!
        assert coord.handle_vae_decode_oom("s0", RuntimeError("CUDA out of memory"), vae_batch_size=2) is True
        assert materialized["n"] == 1
        assert pager.mirror is not None
        assert coord.force_scoped_vae_once is True
    assert coord.force_scoped_vae_once is False


def test_perf_b3_quick_pool_bytes_avoids_stats_dict_and_probe_protocol() -> None:
    """Perf B3 & GpuDeviceProbe protocol: `available_kv_bytes` and `vmm_physical_pool_mib`
    prefer `quick_pool_bytes()` / skip `stats_dict()` when `allow_vmm_overflow=False`."""
    from morphserve.vmm import BudgetPlanSpec, FakeGpuDeviceProbe, GpuDeviceProbe, HbmBudgetCoordinator

    probe = FakeGpuDeviceProbe(total_mib=40_442.0, free_mib=10_000.0, allocated_mib=12_000.0, reserved_mib=12_512.0)
    assert isinstance(probe, GpuDeviceProbe)
    assert probe.unused_reserved_bytes() == 512 * MIB

    stats_calls = {"n": 0}
    quick_calls = {"n": 0}

    class _FastVmm:
        allow_overflow = False

        def kv_free_bytes(self, for_dit: bool = False, extra_driver_free_bytes: int = 0) -> int:
            return 2048 * MIB

        def quick_pool_bytes(self) -> tuple[int, int, int]:
            quick_calls["n"] += 1
            return 14_464 * MIB, 2048 * MIB, 2048 * MIB

        def stats_dict(self) -> dict[str, int]:
            stats_calls["n"] += 1
            return {"pool_total_bytes": 14_464 * MIB, "pool_free_bytes": 2048 * MIB, "kv_free_bytes": 2048 * MIB}

    coord = HbmBudgetCoordinator(
        probe=probe,
        plan_spec=BudgetPlanSpec(allow_vmm_overflow=False),
    )
    coord.attach_runtime_handles(vmm=_FastVmm(), quota_constrained=True)
    assert coord.available_kv_bytes(for_dit=False) == 2048 * MIB
    assert coord.vmm_physical_pool_mib() == pytest.approx(14_464.0)
    assert stats_calls["n"] == 0
    assert quick_calls["n"] == 1


