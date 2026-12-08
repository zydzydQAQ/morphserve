"""Slim Layer-4 `HbmBudgetCoordinator` composing `AllocatorScopeController`, `PinRegistry`,
`memory_planner`, and `VaeScopeCoordinator`.

Strict Layer-4 DAG: imports ONLY stdlib, `morphserve._core`, and `morphserve.vmm.*`.
Re-exports all decomposed public symbols for 100% import compatibility.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import gc
import threading
import time
import traceback
from typing import Any, Callable, Protocol, runtime_checkable

from .allocator_scope import AllocatorScopeCollisionError, AllocatorScopeController
from .device_probe import CudaGpuDeviceProbe, GpuDeviceProbe
from .memory_planner import (
    BudgetPlanSpec,
    GIB,
    HbmMemoryPlan,
    MIB,
    RuntimeBudgetPlanResult,
    _compute_vmm_available_kv_bytes,
    _invoke_vmm_factory,
    aligned_pager_mirror_mib,
    compute_load_quota_fraction,
    compute_quota_reserve_mib,
    compute_vmm_available_kv_bytes,
    plan_runtime_memory_budget,
)
from .oom import is_oom_exception, is_vmm_oom_exception
from .pin_registry import PinRegistry
from .vae_scope import VaeScopeCoordinator, VaeScopeGate, VaeScopePolicy, VaeShapeInfo

_UNSET: Any = object()


@runtime_checkable
class EvictableStoreAdapter(Protocol):
    """Narrow context-store protocol enabling Layer-4 LRU KV eviction without importing Layer 3 models."""

    def context_ids(self) -> list[str]: ...

    def has_context(self, ctx_id: str) -> bool: ...

    def context_is_swapped(self, ctx_id: str) -> bool: ...

    def context_last_used_s(self, ctx_id: str) -> float: ...

    def context_logical_bytes(self, ctx_id: str) -> int: ...

    def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]: ...

    def clear_speculative_caches(self, exclude_ctx_ids: Iterable[str] = ()) -> int: ...


class HbmBudgetCoordinator:
    """Layer-4 HBM budget coordinator delegating scope isolation, pinning, planning, and Scoped-VAE."""

    def __init__(
        self,
        probe: GpuDeviceProbe | None = None,
        *,
        plan_spec: BudgetPlanSpec | None = None,
        vae_scope_policy: VaeScopePolicy | None = None,
        allocator_controller: AllocatorScopeController | None = None,
        pin_registry: PinRegistry | None = None,
        external_allocator_tag_fn: Callable[[], str | None] | None = None,
        update_hwm_cb: Callable[[], None] | None = None,
        store: EvictableStoreAdapter | None = None,
        release_drain_cb: Callable[[], int] | None = None,
        vmm_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.probe: GpuDeviceProbe = probe if probe is not None else CudaGpuDeviceProbe()
        self.plan_spec: BudgetPlanSpec = plan_spec if plan_spec is not None else BudgetPlanSpec()
        self.allocator: AllocatorScopeController = (
            allocator_controller
            if allocator_controller is not None
            else AllocatorScopeController(
                probe=self.probe,
                external_allocator_tag_fn=external_allocator_tag_fn,
                update_hwm_cb=update_hwm_cb,
            )
        )
        self._update_hwm_cb = update_hwm_cb
        self._store = store
        self._release_drain_cb = release_drain_cb
        self._vmm_factory = vmm_factory

        # Attached Layer-4 handles
        self.vmm: Any | None = None
        self.pager: Any | None = None
        self.secondary_pager: Any | None = None

        # Active plan & runtime state
        self.memory_plan: HbmMemoryPlan = HbmMemoryPlan()
        self._memory_plan_dict: dict[str, Any] = {}
        self._quota_constrained: bool = False
        self._vmm_initial_pool_mib: float = 0.0
        self._initial_bound_alpha: float = 1.0
        self._initial_secondary_alpha: float = 0.0
        self._arena2_40gb_scoped_vae: bool = False

        # Composed Scoped-VAE coordinator
        self.vae_scope = VaeScopeCoordinator(
            self,
            policy=vae_scope_policy,
            explicit=(vae_scope_policy is not None),
        )

        # Sole-owner PinRegistry with dynamic store lifecycle dispatch
        self.pins: PinRegistry = pin_registry if pin_registry is not None else PinRegistry()
        self._pins = self.pins
        if pin_registry is None:
            self.pins.set_lifecycle_callbacks(
                on_pin_acquired=lambda cid: self._dispatch_store_pin_hook("on_context_pin_acquired", cid),
                on_pin_released=lambda cid: self._dispatch_store_pin_hook("on_context_pin_released", cid),
                on_direct_swap_pin_acquired=lambda cid: self._dispatch_store_pin_hook("on_direct_swap_pin_acquired", cid),
                on_direct_swap_pin_released=lambda cid: self._dispatch_store_pin_hook("on_direct_swap_pin_released", cid),
            )

        # Re-entrant VMM-OOM overflow-trim suppression counter
        self._oom_lock = threading.RLock()
        self._oom_overflow_suppress_depth: int = 0

        # Eviction accounting counters
        self.kv_host_swap_outs: int = 0
        self.kv_host_swap_ins: int = 0
        self.kv_host_pinned_bytes: int = 0
        self.kv_recompute_evictions: int = 0
        self.kv_recompute_restores: int = 0

    def _dispatch_store_pin_hook(self, hook_name: str, cid: str) -> None:
        store = self._store
        if store is not None:
            fn = getattr(store, hook_name, None)
            if callable(fn):
                fn(cid)

    # ------------------------------------------------------------------
    # Properties & Binding Helpers
    # ------------------------------------------------------------------
    @property
    def quota_constrained(self) -> bool:
        return self._quota_constrained

    @property
    def memory_plan_dict(self) -> dict[str, Any]:
        return self._memory_plan_dict

    @property
    def vmm_initial_pool_mib(self) -> float:
        return self._vmm_initial_pool_mib

    @property
    def initial_bound_alpha(self) -> float:
        return self._initial_bound_alpha

    @property
    def initial_secondary_alpha(self) -> float:
        return self._initial_secondary_alpha

    @property
    def vae_scope_policy(self) -> VaeScopePolicy:
        return self.vae_scope.policy

    @vae_scope_policy.setter
    def vae_scope_policy(self, value: VaeScopePolicy) -> None:
        self.vae_scope.policy = value

    @property
    def _explicit_vae_policy(self) -> bool:
        return self.vae_scope.explicit_policy

    @_explicit_vae_policy.setter
    def _explicit_vae_policy(self, value: bool) -> None:
        self.vae_scope.explicit_policy = bool(value)

    @property
    def force_scoped_vae_once(self) -> bool:
        return self.vae_scope.force_scoped_vae_once

    @force_scoped_vae_once.setter
    def force_scoped_vae_once(self, value: bool) -> None:
        self.vae_scope.force_scoped_vae_once = bool(value)

    _force_scoped_vae_once = force_scoped_vae_once

    @property
    def active_vae_resolution(self) -> int:
        return self.vae_scope.active_vae_resolution

    @active_vae_resolution.setter
    def active_vae_resolution(self, value: int) -> None:
        self.vae_scope.active_vae_resolution = int(value)

    _active_vae_resolution = active_vae_resolution

    @property
    def active_vae_batch_size(self) -> int:
        return self.vae_scope.active_vae_batch_size

    @active_vae_batch_size.setter
    def active_vae_batch_size(self, value: int) -> None:
        self.vae_scope.active_vae_batch_size = max(1, int(value))

    _active_vae_batch_size = active_vae_batch_size

    @property
    def scoped_vae_growth_cap_bytes(self) -> int | None:
        return self.vae_scope.scoped_vae_growth_cap_bytes

    @scoped_vae_growth_cap_bytes.setter
    def scoped_vae_growth_cap_bytes(self, value: int | None) -> None:
        self.vae_scope.scoped_vae_growth_cap_bytes = None if value is None else int(value)

    _scoped_vae_growth_cap_bytes = scoped_vae_growth_cap_bytes

    @property
    def pin_lock(self) -> threading.RLock:
        return self.pins.pin_lock

    @property
    def _pin_lock(self) -> threading.RLock:
        return self.pins.pin_lock

    @property
    def pin_cv(self) -> threading.Condition:
        return self.pins.pin_cv

    @property
    def _pin_cv(self) -> threading.Condition:
        return self.pins.pin_cv

    @property
    def active_pins(self) -> Mapping[str, int]:
        return self.pins.active_pins

    @property
    def direct_swapped_pins(self) -> Mapping[str, int]:
        return self.pins.direct_swapped_pins

    @property
    def pin_release_epoch(self) -> int:
        return self.pins.pin_release_epoch

    def notify_pin_released_locked(self) -> int:
        return self.pins.notify_pin_released_locked()

    def bind_external_pin_registry(
        self,
        *,
        lock: threading.RLock | None = None,
        active_pins: dict[str, int] | None = None,
        direct_swapped_pins: dict[str, int] | None = None,
    ) -> None:
        """Deprecated compatibility adapter forwarding to `PinRegistry._bind_external_compat`."""
        self.pins._bind_external_compat(
            lock=lock,
            active_pins=active_pins,
            direct_swapped_pins=direct_swapped_pins,
        )

    def sync_runtime_state(
        self,
        *,
        vmm: Any = _UNSET,
        pager: Any = _UNSET,
        secondary_pager: Any = _UNSET,
        quota_constrained: bool | None = None,
        memory_plan: dict[str, Any] | None = None,
        vmm_initial_pool_mib: float | None = None,
    ) -> None:
        """Synchronize runtime handles/plan state (including clearing handles to `None`)."""
        if vmm is not _UNSET:
            self.vmm = vmm
        if pager is not _UNSET:
            self.pager = pager
        if secondary_pager is not _UNSET:
            self.secondary_pager = secondary_pager
        if quota_constrained is not None:
            self._quota_constrained = bool(quota_constrained)
        if memory_plan is not None:
            self._memory_plan_dict = memory_plan
            self._arena2_40gb_scoped_vae = bool(memory_plan.get("arena2_40gb_scoped_vae", False))
        if vmm_initial_pool_mib is not None:
            self._vmm_initial_pool_mib = float(vmm_initial_pool_mib)

    def set_store(self, store: EvictableStoreAdapter | None) -> None:
        self._store = store

    def set_release_drain_cb(self, cb: Callable[[], int] | None) -> None:
        self._release_drain_cb = cb

    def set_update_hwm_cb(self, cb: Callable[[], None] | None) -> None:
        self._update_hwm_cb = cb
        self.allocator.set_update_hwm_cb(cb)

    def set_vae_scope_policy(self, policy: VaeScopePolicy, *, explicit: bool = False) -> None:
        self.vae_scope.set_policy(policy, explicit=explicit)

    def attach_runtime_handles(
        self,
        *,
        vmm: Any | None = None,
        pager: Any | None = None,
        secondary_pager: Any | None = None,
        quota_constrained: bool | None = None,
        memory_plan: dict[str, Any] | None = None,
        vmm_initial_pool_mib: float | None = None,
    ) -> None:
        """Bind or update VMM/pager handles (used by `plan_and_bind_vmm` and unit seams)."""
        if vmm is not None:
            self.vmm = vmm
            if callable(getattr(vmm, "set_budget_coordinator", None)):
                vmm.set_budget_coordinator(self)
        if pager is not None:
            self.pager = pager
            if callable(getattr(pager, "set_budget_coordinator", None)):
                pager.set_budget_coordinator(self)
            if not self.vae_scope.explicit_policy:
                spec_pol = getattr(getattr(pager, "spec", None), "vae_scope_policy", None)
                if isinstance(spec_pol, VaeScopePolicy):
                    self.vae_scope.policy = spec_pol
        if secondary_pager is not None:
            self.secondary_pager = secondary_pager
            if callable(getattr(secondary_pager, "set_budget_coordinator", None)):
                secondary_pager.set_budget_coordinator(self)
        if quota_constrained is not None:
            self._quota_constrained = bool(quota_constrained)
        if memory_plan is not None:
            self._memory_plan_dict = dict(memory_plan)
            self._arena2_40gb_scoped_vae = bool(memory_plan.get("arena2_40gb_scoped_vae", False))
            if vmm_initial_pool_mib is None and "vmm_physical_pool_mib" in memory_plan:
                self._vmm_initial_pool_mib = float(memory_plan["vmm_physical_pool_mib"] or 0.0)
        if vmm_initial_pool_mib is not None:
            self._vmm_initial_pool_mib = float(vmm_initial_pool_mib)

    def reset_eviction_counters(self, *, reset_host_pinned_bytes: bool = False) -> None:
        with self.pin_lock:
            self.kv_host_swap_outs = 0
            self.kv_host_swap_ins = 0
            self.kv_recompute_evictions = 0
            self.kv_recompute_restores = 0
            if reset_host_pinned_bytes:
                self.kv_host_pinned_bytes = 0

    def release_host_pinned_bytes(self, freed_bytes: int) -> None:
        if freed_bytes > 0:
            with self.pin_lock:
                self.kv_host_pinned_bytes = max(0, self.kv_host_pinned_bytes - int(freed_bytes))

    def record_host_swap_in(self, restored_bytes: int) -> None:
        with self.pin_lock:
            self.kv_host_swap_ins += 1
            if restored_bytes > 0:
                self.kv_host_pinned_bytes = max(0, self.kv_host_pinned_bytes - int(restored_bytes))

    # ------------------------------------------------------------------
    # Allocator Scope & Cache Forwarding
    # ------------------------------------------------------------------
    def allocator_scope(self, pool_tag: str, *, lift_memory_fraction: bool = False):
        return self.allocator.allocator_scope(pool_tag, lift_memory_fraction=lift_memory_fraction)

    def release_torch_cache(
        self,
        reason: str,
        *,
        min_unused_bytes: int = 0,
        record_hwm: bool = True,
        allow_inside_pool: bool = False,
    ) -> int:
        return self.allocator.release_torch_cache(
            reason,
            min_unused_bytes=min_unused_bytes,
            record_hwm=record_hwm,
            allow_inside_pool=allow_inside_pool,
        )

    def set_baseline_memory_fraction(self, fraction: float | None, *, apply_now: bool = True) -> None:
        self.allocator.set_baseline_memory_fraction(fraction, apply_now=apply_now)

    def unused_reserved_bytes(self) -> int:
        if not self.probe.is_cuda:
            return 0
        unused_fn = getattr(self.probe, "unused_reserved_bytes", None)
        if callable(unused_fn):
            return max(0, int(unused_fn()))
        return max(0, int(self.probe.memory_reserved()) - int(self.probe.memory_allocated()))

    def _pool_total_bytes_from_stats(self, st: Mapping[str, Any]) -> int:
        for key in ("pool_total_bytes", "physical_pool_bytes"):
            if key in st:
                return max(0, int(st[key]))
        overflow_b = int(st.get("overflow_creates", 0)) * int(
            st.get("super_handle_bytes", int(self.plan_spec.super_handle_mib) * MIB)
        )
        return max(0, int(round(self._vmm_initial_pool_mib * MIB)) + overflow_b)

    def _quick_pool_total_and_free(self) -> tuple[int, int]:
        if self.vmm is None:
            return 0, 0
        quick_fn = getattr(self.vmm, "quick_pool_bytes", None)
        if callable(quick_fn):
            total_b, free_b, _ = quick_fn()
            return max(0, int(total_b)), max(0, int(free_b))
        st = self.vmm.stats_dict()
        return self._pool_total_bytes_from_stats(st), max(0, int(st.get("pool_free_bytes", 0)))

    def vmm_physical_pool_mib(self) -> float:
        if self.vmm is None:
            return 0.0
        total_b, _ = self._quick_pool_total_and_free()
        return float(total_b) / MIB

    # ------------------------------------------------------------------
    # Unified Context Pin Registry Delegation
    # ------------------------------------------------------------------
    def pin_context(self, ctx_id: str, *, direct_swapped: bool = False) -> int:
        return self.pins.pin_context(ctx_id, direct_swapped=direct_swapped)

    def unpin_context(self, ctx_id: str, *, direct_swapped: bool = False) -> int:
        return self.pins.unpin_context(ctx_id, direct_swapped=direct_swapped)

    def pin_direct_swapped(self, ctx_id: str) -> int:
        return self.pins.pin_direct_swapped(ctx_id)

    def unpin_direct_swapped(self, ctx_id: str) -> int:
        return self.pins.unpin_direct_swapped(ctx_id)

    def clear_context_pins(self, ctx_id: str, *, invoke_callbacks: bool = False) -> None:
        self.pins.clear_context_pins(ctx_id, invoke_callbacks=invoke_callbacks)

    def is_context_pinned(self, ctx_id: str) -> bool:
        return self.pins.is_context_pinned(ctx_id)

    def is_direct_swapped_pinned(self, ctx_id: str) -> bool:
        return self.pins.is_direct_swapped_pinned(ctx_id)

    def pinned_context_ids(self) -> set[str]:
        return self.pins.pinned_context_ids()

    def pinned_context(
        self,
        *ctx_ids: str,
        direct_swapped: bool = False,
        on_unpin: Callable[[str], None] | None = None,
    ):
        return self.pins.pinned_context(*ctx_ids, direct_swapped=direct_swapped, on_unpin=on_unpin)

    def direct_swapped_pinned_context(
        self,
        ctx_id: str,
        *,
        on_unpin: Callable[[str], None] | None = None,
    ):
        return self.pins.direct_swapped_pinned_context(ctx_id, on_unpin=on_unpin)

    # ------------------------------------------------------------------
    # Memory Planning & TriPoolVMM Binding (All OSDI '27 Regimes)
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_quota_reserve_mib(spec: BudgetPlanSpec, *, use_tripool_vmm: bool) -> float:
        return compute_quota_reserve_mib(spec, use_tripool_vmm=use_tripool_vmm)

    @staticmethod
    def _aligned_pager_mirror_mib(pager: Any | None, handle_mib: int) -> int:
        return aligned_pager_mirror_mib(pager, handle_mib)

    def apply_load_quota_fraction(self, spec: BudgetPlanSpec | None = None) -> float | None:
        eff_spec = spec if spec is not None else self.plan_spec
        self.plan_spec = eff_spec
        if not self.probe.is_cuda:
            return None
        _, total_drv = self.probe.mem_get_info()
        total_dev_mib = float(total_drv) / float(MIB)
        load_frac = compute_load_quota_fraction(eff_spec, total_dev_mib=total_dev_mib)
        if load_frac is not None:
            self.set_baseline_memory_fraction(load_frac, apply_now=True)
        return load_frac

    def _default_vmm_factory(self) -> Callable[..., Any]:
        if self._vmm_factory is not None:
            return self._vmm_factory
        from .tripool import TriPoolVMM

        return TriPoolVMM

    def _bind_vmm_and_pagers_common(
        self,
        *,
        vmm: Any,
        pt_frac: float | None,
        pager: Any | None,
        secondary_pager: Any | None,
    ) -> None:
        self.attach_runtime_handles(vmm=vmm, pager=pager, secondary_pager=secondary_pager)
        if hasattr(vmm, "set_scoped_torch_hooks"):
            vmm.set_scoped_torch_hooks(pt_quota_fraction=pt_frac, pre_scope_hwm_cb=self._update_hwm_cb)

    def plan_and_bind_vmm(
        self,
        spec: BudgetPlanSpec | None = None,
        *,
        pager: Any | None = None,
        secondary_pager: Any | None = None,
        rank: int = 0,
        initial_alphas: dict[int, float] | None = None,
        vmm_factory: Callable[..., Any] | None = None,
    ) -> tuple[HbmMemoryPlan, Any | None]:
        eff_spec = spec if spec is not None else self.plan_spec
        self.plan_spec = eff_spec
        eff_pager = pager if pager is not None else self.pager
        eff_sec_pager = secondary_pager if secondary_pager is not None else self.secondary_pager
        eff_factory = vmm_factory if vmm_factory is not None else self._default_vmm_factory()

        is_cuda = self.probe.is_cuda
        gc.collect()
        if is_cuda:
            self.release_torch_cache("bind_runtime_resources")
            free_drv, total_drv = self.probe.mem_get_info()
            total_dev_mib = float(total_drv) / MIB
            free_dev_mib = float(free_drv) / MIB
            base_pt_mib = float(self.probe.memory_allocated()) / MIB
            unused_res_b = self.unused_reserved_bytes()
        else:
            free_drv, total_drv = 0, 0
            total_dev_mib, free_dev_mib, base_pt_mib, unused_res_b = 40_960.0, 32_768.0, 0.0, 0

        result: RuntimeBudgetPlanResult = plan_runtime_memory_budget(
            eff_spec,
            device_index=int(self.probe.device_index),
            is_cuda=is_cuda,
            free_drv=free_drv,
            total_drv=total_drv,
            total_dev_mib=total_dev_mib,
            free_dev_mib=free_dev_mib,
            base_pt_mib=base_pt_mib,
            unused_reserved_b=unused_res_b,
            pager=eff_pager,
            secondary_pager=eff_sec_pager,
            rank=rank,
            initial_alphas=initial_alphas,
        )

        self.memory_plan = result.plan
        self._memory_plan_dict = dict(result.plan.raw_plan)
        self._quota_constrained = bool(result.plan.quota_constrained)
        self._arena2_40gb_scoped_vae = bool(result.arena2_40gb_scoped_vae)
        if result.vmm_kwargs is not None:
            self._vmm_initial_pool_mib = float(result.vmm_initial_pool_mib)

        if result.pt_fraction is not None:
            self.set_baseline_memory_fraction(result.pt_fraction, apply_now=result.apply_pt_fraction_now)

        if result.vmm_kwargs is None:
            return self.memory_plan, None

        vmm = _invoke_vmm_factory(eff_factory, result.vmm_kwargs)
        self._bind_vmm_and_pagers_common(
            vmm=vmm,
            pt_frac=result.pt_fraction,
            pager=eff_pager,
            secondary_pager=(eff_sec_pager if result.bind_secondary_pager else None),
        )
        if eff_pager is not None:
            self._initial_bound_alpha = float(result.initial_bound_alpha)
            eff_pager.bind_vmm(vmm, initial_alpha=self._initial_bound_alpha)
            if result.lazy_d2d and callable(getattr(vmm, "reset_suite_stats", None)):
                vmm.reset_suite_stats()
            if eff_spec.use_scoped_vae and callable(getattr(eff_pager, "set_scope_vae_gate", None)):
                if result.reset_vae_shape_defaults:
                    self.active_vae_resolution = int(self.vae_scope.policy.default_vae_resolution_px)
                    self.active_vae_batch_size = 1
                eff_pager.set_scope_vae_gate(self)
        if result.bind_secondary_pager and eff_sec_pager is not None:
            self._initial_secondary_alpha = float(result.initial_secondary_alpha)
            eff_sec_pager.bind_vmm(vmm, initial_alpha=self._initial_secondary_alpha)

        return self.memory_plan, vmm

    # ------------------------------------------------------------------
    # Headroom Queries & Strict-Quota Mid-DiT Admission Checks
    # ------------------------------------------------------------------
    def _auto_idle_kv_swap_enabled(self) -> bool:
        if self.plan_spec.use_idle_kv_swap is not None:
            return bool(self.plan_spec.use_idle_kv_swap)
        return bool(self.pager is not None or self.plan_spec.kv_vmm_only)

    def _kv_recompute_enabled(self) -> bool:
        return str(self.plan_spec.kv_eviction_mode).strip().lower() == "recompute"

    def is_strict_vmm_quota_mode(self) -> bool:
        if self.vmm is None:
            return False
        return bool(
            (not bool(self.plan_spec.allow_vmm_overflow))
            or self._quota_constrained
            or (not bool(getattr(self.vmm, "allow_overflow", True)))
        )

    def missing_expert_handles(self, vmm_st: dict[str, Any] | None = None, super_b: int | None = None) -> int:
        if self.pager is None or self.vmm is None:
            return 0
        st = vmm_st if vmm_st is not None else self.vmm.stats_dict()
        if "expert_mapped_handles_current" not in st:
            return 0
        sb = max(1, int(super_b if super_b is not None else st.get("super_handle_bytes", int(self.plan_spec.super_handle_mib) * MIB)))
        num_layers = int(getattr(self.pager, "num_layers", 0) or 0)
        stride_b = int(getattr(self.pager, "layer_stride_bytes", 0) or 0)
        if num_layers > 0 and stride_b > 0:
            full_h = num_layers * ((stride_b + sb - 1) // sb)
        else:
            dit_full = int(getattr(self.pager, "total_mirror_bytes", 0) or 0)
            full_h = (dit_full + sb - 1) // sb if dit_full > 0 else 0
        return max(0, full_h - int(st["expert_mapped_handles_current"])) if full_h > 0 else 0

    def available_kv_bytes(self, *, for_dit: bool = False) -> int:
        is_cuda = self.probe.is_cuda
        raw_quota_mib = self.plan_spec.gpu_memory_quota_mib
        raw_frac = self.plan_spec.gpu_memory_fraction
        if self.vmm is not None:
            extra_drv_free, cap_b = 0, None
            allow_ovf = bool(self.plan_spec.allow_vmm_overflow)
            if allow_ovf and is_cuda:
                free_drv, total_drv = self.probe.mem_get_info()
                if raw_quota_mib is not None and float(raw_quota_mib) > 0.0:
                    cap_b = int(float(raw_quota_mib) * MIB)
                elif raw_frac is not None:
                    cap_b = int(total_drv * float(raw_frac))
                if cap_b is None:
                    reserve_b = min(1536 * MIB, int(total_drv) // 16) if int(total_drv) > 0 else (1536 * MIB)
                    extra_drv_free = max(0, int(free_drv) + self.unused_reserved_bytes() - reserve_b)
            vmm_avail = compute_vmm_available_kv_bytes(
                self.vmm,
                has_pageable_experts=(self.pager is not None),
                for_dit=for_dit,
                extra_driver_free_bytes=extra_drv_free,
            )
            # Perf B3: skip `stats_dict()` altogether when overflow cap adjustment is not needed
            if not (allow_ovf and is_cuda):
                return vmm_avail
            has_kv_free_fn = callable(getattr(self.vmm, "kv_free_bytes", None))
            if cap_b is None:
                if has_kv_free_fn:
                    return vmm_avail
                vmm_st = self.vmm.stats_dict()
                return vmm_avail if ("kv_free_bytes" in vmm_st) else (vmm_avail + extra_drv_free)
            quick_fn = getattr(self.vmm, "quick_pool_bytes", None)
            if has_kv_free_fn and callable(quick_fn) and (for_dit or self.pager is None):
                pool_total_b, pool_free_b, _ = quick_fn()
                cur_used_b = int(self.probe.memory_reserved()) + max(0, int(pool_total_b))
                extra_b = max(0, cap_b - cur_used_b - 512 * MIB)
                return min(vmm_avail, max(0, int(pool_free_b)) + extra_b)
            vmm_st = self.vmm.stats_dict()
            vmm_includes_overflow = has_kv_free_fn or ("kv_free_bytes" in vmm_st)
            cur_used_b = int(self.probe.memory_reserved()) + self._pool_total_bytes_from_stats(vmm_st)
            extra_b = max(0, cap_b - cur_used_b - 512 * MIB)
            if vmm_includes_overflow:
                in_pool = int(vmm_st.get("pool_free_bytes", 0)) + (
                    0 if for_dit else int(vmm_st.get("expert_unpinned_bytes", 0))
                )
                return min(vmm_avail, in_pool + extra_b)
            return vmm_avail + extra_b

        if not is_cuda:
            active_b = 0
            if self._store is not None:
                active_b = sum(
                    self._store.context_logical_bytes(cid)
                    for cid in self._store.context_ids()
                    if not self._store.context_is_swapped(cid)
                )
            return max(0, 16 * GIB - active_b)
        free_drv, total_drv = self.probe.mem_get_info()
        if raw_quota_mib is not None and float(raw_quota_mib) > 0.0:
            res_b = int(compute_quota_reserve_mib(self.plan_spec, use_tripool_vmm=False) * MIB)
            return max(0, int(float(raw_quota_mib) * MIB) - int(self.probe.memory_allocated()) - res_b)
        if raw_frac is not None:
            return max(0, int(total_drv * float(raw_frac)) - int(self.probe.memory_allocated()) - 512 * MIB)
        return max(0, int(free_drv) + self.unused_reserved_bytes() - 1024 * MIB)

    def reported_kv_free_bytes(self) -> int:
        if (
            self.vmm is not None
            and self.pager is not None
            and self.plan_spec.gpu_memory_fraction is None
            and self.plan_spec.gpu_memory_quota_mib is None
        ):
            if not self.probe.is_cuda:
                return self.available_kv_bytes(for_dit=True)
            st = self.vmm.stats_dict()
            kv_mapped = int(st.get("kv_mapped_pages_current", 0)) * int(st.get("min_granularity_bytes", 2 * MIB))
            transient_b = int(st.get("transient_mapped_handles_current", 0)) * int(st.get("super_handle_bytes", 64 * MIB))
            dit_exp = int(getattr(self.pager, "total_mirror_bytes", 0)) or (
                int(getattr(self.pager, "num_layers", 0)) * int(getattr(self.pager, "layer_stride_bytes", 0))
            )
            free_drv, _ = self.probe.mem_get_info()
            return max(
                0,
                (int(st.get("pool_total_bytes", 0)) - kv_mapped - transient_b - dit_exp)
                + int(free_drv)
                + self.unused_reserved_bytes()
                - 1024 * MIB,
            )
        return self.available_kv_bytes()

    def reported_pt_free_bytes(self) -> int | None:
        if not self._quota_constrained or not self.probe.is_cuda:
            return None
        pt_cap_mib = float(self._memory_plan_dict.get("pytorch_cap_mib") or 0.0)
        if pt_cap_mib <= 0.0:
            return None
        return max(0, int(pt_cap_mib * MIB) - int(self.probe.memory_reserved()))

    def available_mid_dit_vmm_bytes(self, *, enclosing_ctx_id: str, ar_ctx_id: str) -> int:
        if self.vmm is None:
            return 0
        st = self.vmm.stats_dict()
        if "kv_dit_headroom_bytes" in st:
            free_vmm_b = max(0, int(st["kv_dit_headroom_bytes"]))
        elif "fine_pool_free_pages" in st:
            min_gran = max(1, int(st.get("min_granularity_bytes", 2 * MIB)))
            super_b = max(1, int(st.get("super_handle_bytes", int(self.plan_spec.super_handle_mib) * MIB)))
            free_vmm_b = max(0, int(st.get("fine_pool_free_pages", 0))) * min_gran + max(
                0, int(st.get("super_pool_free_handles", 0)) - self.missing_expert_handles(st, super_b)
            ) * super_b
        else:
            free_vmm_b = max(0, int(st.get("pool_free_bytes", 0)))

        reclaimable_b = 0
        auto_swap = self._auto_idle_kv_swap_enabled()
        if self._store is not None and (auto_swap or not self._kv_recompute_enabled()):
            excluded = {enclosing_ctx_id, ar_ctx_id} | self.pinned_context_ids()
            rec_fn = getattr(self._store, "context_reclaimable_vmm_bytes", None)
            for cid in self._store.context_ids():
                if cid in excluded or cid.startswith("__warm_") or self._store.context_is_swapped(cid):
                    continue
                if callable(rec_fn):
                    reclaimable_b += max(0, int(rec_fn(cid, auto_swap=auto_swap)))
                else:
                    reclaimable_b += max(0, int(self._store.context_logical_bytes(cid)))
        return free_vmm_b + reclaimable_b

    def estimate_preempt_ar_demand_bytes(self, ar_msg: dict[str, Any]) -> int:
        if self._store is not None:
            est_fn = getattr(self._store, "estimate_preempt_ar_demand_bytes", None)
            if callable(est_fn):
                return max(0, int(est_fn(ar_msg)))
        return max(0, int(self.plan_spec.default_ar_demand_bytes))

    def estimate_preempt_ar_pt_headroom_bytes(self, ar_msg: dict[str, Any]) -> int:
        if self._store is not None:
            pt_fn = getattr(self._store, "estimate_preempt_ar_pt_headroom_bytes", None)
            if callable(pt_fn):
                return max(0, int(pt_fn(ar_msg)))
        return max(0, int(self.plan_spec.default_ar_pt_headroom_bytes))

    def has_mid_dit_headroom_for_ar(
        self,
        ar_msg: dict[str, Any],
        *,
        enclosing_ctx_id: str,
        demand_bytes: int | None = None,
        required_pt_bytes: int | None = None,
    ) -> bool:
        if not self.is_strict_vmm_quota_mode():
            return True
        ar_cid = str(ar_msg.get("ctx_id", ""))
        eff_demand = int(demand_bytes) if demand_bytes is not None else self.estimate_preempt_ar_demand_bytes(ar_msg)
        if self.available_mid_dit_vmm_bytes(enclosing_ctx_id=enclosing_ctx_id, ar_ctx_id=ar_cid) < eff_demand:
            return False
        if self._quota_constrained and self.probe.is_cuda:
            pt_free_b = self.reported_pt_free_bytes()
            if pt_free_b is not None:
                req_pt_b = (
                    max(0, int(required_pt_bytes))
                    if required_pt_bytes is not None
                    else self.estimate_preempt_ar_pt_headroom_bytes(ar_msg)
                )
                if req_pt_b > 0 and pt_free_b < req_pt_b:
                    return False
        return True

    # ------------------------------------------------------------------
    # Release Drain, Overflow Trim, Eviction, Defrag & OOM Reclaim
    # ------------------------------------------------------------------
    def drain_pending_releases(self) -> int:
        cb = self._release_drain_cb
        if not callable(cb):
            return 0
        try:
            return int(cb() or 0)
        except Exception:
            return 0

    def _flush_vmm_kv_swaps(self) -> None:
        if self.vmm is not None and callable(getattr(self.vmm, "flush_kv_swaps", None)):
            self.vmm.flush_kv_swaps()

    def release_vmm_overflow_to_driver(self, target_bytes: int = 0) -> int:
        with self._oom_lock:
            if self.vmm is None or self._oom_overflow_suppress_depth > 0:
                return 0
        fn = getattr(self.vmm, "release_free_overflow_bytes", None)
        return int(fn(int(max(0, target_bytes)))) if callable(fn) else 0

    def evict_idle_kv_to_host(
        self,
        target_free_bytes: int,
        exclude_ctx_ids: Iterable[str] = (),
        *,
        for_dit: bool = False,
        reclaim_delta_bytes: int | None = None,
    ) -> int:
        freed_from_releases = 0
        if callable(self._release_drain_cb):
            avail_before = self.available_kv_bytes(for_dit=for_dit)
            if self.drain_pending_releases() > 0:
                freed_from_releases = max(0, self.available_kv_bytes(for_dit=for_dit) - avail_before)
        if (reclaim_delta_bytes is not None and freed_from_releases >= int(reclaim_delta_bytes)) or (
            reclaim_delta_bytes is None
            and freed_from_releases > 0
            and self.available_kv_bytes(for_dit=for_dit) >= int(target_free_bytes)
        ):
            return freed_from_releases

        if self._store is None:
            return freed_from_releases

        spec_freed = int(self._store.clear_speculative_caches(exclude_ctx_ids=exclude_ctx_ids) or 0)
        # Bug A6: keep VMM physical-page evictions strictly separate from PyTorch speculative
        # cache bytes (`spec_freed`) for VMM Arena-0/Arena-2 headroom calls (`for_dit=True`)
        # so PyTorch cache frees never prematurely satisfy a VMM `reclaim_delta_bytes` request!
        vmm_delta_mode = bool(self.vmm is not None and reclaim_delta_bytes is not None and for_dit)
        vmm_evicted_total = freed_from_releases
        evicted_total = freed_from_releases + spec_freed
        mode = "recompute" if self._kv_recompute_enabled() else "swap"

        with self.pin_lock:
            excluded = set(exclude_ctx_ids) | self.pinned_context_ids()
            candidates = sorted(
                (
                    (float(self._store.context_last_used_s(cid)), cid)
                    for cid in self._store.context_ids()
                    if cid not in excluded
                    and not cid.startswith("__warm_")
                    and not self._store.context_is_swapped(cid)
                ),
                key=lambda item: item[0],
            )
            for _, cid in candidates:
                progress = vmm_evicted_total if vmm_delta_mode else evicted_total
                if (reclaim_delta_bytes is not None and progress >= int(reclaim_delta_bytes)) or (
                    reclaim_delta_bytes is None and self.available_kv_bytes(for_dit=for_dit) >= int(target_free_bytes)
                ):
                    break
                if self.is_context_pinned(cid) or not self._store.has_context(cid):
                    continue
                reclaimed, used_bundle = self._store.evict_context(cid, mode=mode)
                reclaimed_i = int(reclaimed)
                if reclaimed_i <= 0:
                    continue
                evicted_total += reclaimed_i
                vmm_evicted_total += reclaimed_i
                if mode == "recompute":
                    self.kv_recompute_evictions += 1
                elif used_bundle:
                    self.kv_host_swap_outs += 1
                    self.kv_host_pinned_bytes += reclaimed_i

        if evicted_total > 0 and self.vmm is None and self.probe.is_cuda:
            self.release_torch_cache("evict_idle_kv_non_vmm")
        return vmm_evicted_total if vmm_delta_mode else evicted_total

    def ensure_expert_reload_headroom(
        self,
        *,
        exclude_ctx_ids: Iterable[str] = (),
        wait_for_pins_s: float = 0.0,
    ) -> int:
        """Reclaim & coalesce missing super-slots before expert reload under strict VMM quota."""
        if self.vmm is None or self.pager is None:
            return 0
        st = self.vmm.stats_dict()
        super_b = max(1, int(st.get("super_handle_bytes", int(self.plan_spec.super_handle_mib) * MIB)))
        missing_exp = self.missing_expert_handles(st, super_b)
        if missing_exp <= 0:
            return 0
        min_gran = max(1, int(st.get("min_granularity_bytes", 2 * MIB)))
        sub_pages = max(1, super_b // min_gran)
        allow_ovf = bool(getattr(self.vmm, "allow_overflow", self.plan_spec.allow_vmm_overflow))
        max_p_b = int(getattr(self.vmm, "max_pool_bytes", 0) or 0)

        def _usable_slots(cur_st: dict[str, Any]) -> int:
            if "super_pool_free_handles" in cur_st and "fine_pool_free_pages" in cur_st:
                slots = int(cur_st.get("super_pool_free_handles", 0)) + int(cur_st.get("fine_pool_free_pages", 0)) // sub_pages
            else:
                slots = int(cur_st.get("pool_free_bytes", 0)) // super_b
            if allow_ovf and max_p_b > 0:
                slots += max(0, max_p_b - int(cur_st.get("pool_total_bytes", 0))) // super_b
            elif allow_ovf:
                slots += missing_exp
            return slots

        def _try_coalesce(cur_st: dict[str, Any], cur_missing: int) -> int:
            if cur_missing <= 0 or int(cur_st.get("super_pool_free_handles", 0)) >= cur_missing:
                return 0
            coal_fn = getattr(self.vmm, "coalesce_fine_to_super", None)
            if not callable(coal_fn):
                return 0
            need_more = max(1, cur_missing - int(cur_st.get("super_pool_free_handles", 0)))
            return int(coal_fn(need_more) or 0)

        reclaimed_total = 0
        excl_set = set(exclude_ctx_ids)
        deadline_s = time.perf_counter() + max(0.0, float(wait_for_pins_s))
        first_pass = True

        while True:
            epoch_before = self.pin_release_epoch

            if self.drain_pending_releases() > 0:
                reclaimed_total += 1
            self._flush_vmm_kv_swaps()
            st = self.vmm.stats_dict()
            missing_exp = self.missing_expert_handles(st, super_b)
            if missing_exp <= 0:
                break
            if _usable_slots(st) >= missing_exp:
                if _try_coalesce(st, missing_exp) > 0:
                    reclaimed_total += 1
                break

            free_super = int(st.get("super_pool_free_handles", 0))
            free_fine = int(st.get("fine_pool_free_pages", 0))
            need_slots = max(1, missing_exp - free_super)
            need_fine_pages = max(0, need_slots * sub_pages - free_fine)
            deficit_b = max(super_b, need_fine_pages * min_gran)
            if self._auto_idle_kv_swap_enabled() or (not self._kv_recompute_enabled()):
                ev_b = int(
                    self.evict_idle_kv_to_host(
                        self.available_kv_bytes(for_dit=True) + deficit_b,
                        exclude_ctx_ids=excl_set,
                        for_dit=True,
                        reclaim_delta_bytes=deficit_b,
                    )
                )
                if ev_b > 0:
                    reclaimed_total += ev_b
                    self._flush_vmm_kv_swaps()
                    st = self.vmm.stats_dict()

            cur_missing = self.missing_expert_handles(st, super_b)
            if _try_coalesce(st, cur_missing) > 0:
                reclaimed_total += 1
                st = self.vmm.stats_dict()
                cur_missing = self.missing_expert_handles(st, super_b)
            if cur_missing <= 0 or _usable_slots(st) >= cur_missing:
                break

            if first_pass:
                first_pass = False
                gc.collect()
                if self.drain_pending_releases() > 0:
                    reclaimed_total += 1
                self._flush_vmm_kv_swaps()
                st = self.vmm.stats_dict()
                cur_missing = self.missing_expert_handles(st, super_b)
                if cur_missing <= 0 or _usable_slots(st) >= cur_missing:
                    if _try_coalesce(st, cur_missing) > 0:
                        reclaimed_total += 1
                    break

            if not self.pins.wait_for_pin_release(
                epoch_before=epoch_before,
                deadline_s=deadline_s,
                exclude_ctx_ids=excl_set,
                has_release_drain=callable(self._release_drain_cb),
            ):
                break

        return reclaimed_total

    def ensure_driver_headroom(
        self,
        needed_driver_bytes: int,
        *,
        exclude_ctx_ids: Iterable[str] = (),
    ) -> int:
        """Ensure PyTorch + CUDA driver have real headroom without thrashing warm VMM/PyTorch pools."""
        if self.vmm is None or not self.probe.is_cuda:
            return 0
        needed, min_raw_drv, deadband = int(needed_driver_bytes), 256 * MIB, 256 * MIB
        free_drv = int(self.probe.mem_get_info()[0])
        unused_pt = self.unused_reserved_bytes()
        eff_free = free_drv + unused_pt
        if eff_free >= needed and free_drv >= min_raw_drv:
            return 0

        trimmed = 0
        deficit = max(max(0, needed - eff_free), max(0, min_raw_drv - free_drv))
        if deficit >= deadband or free_drv < min_raw_drv:
            trimmed += self.release_vmm_overflow_to_driver(max(deficit, deadband))
            free_drv = int(self.probe.mem_get_info()[0])
            unused_pt = self.unused_reserved_bytes()
            eff_free = free_drv + unused_pt

        allow_ovf = bool(getattr(self.vmm, "allow_overflow", self.plan_spec.allow_vmm_overflow))
        if (eff_free < needed or free_drv < min_raw_drv) and allow_ovf and self._auto_idle_kv_swap_enabled():
            baseline_b = int(round(float(self._vmm_initial_pool_mib) * MIB))
            if baseline_b <= 0:
                plan_pool_mib = float(self._memory_plan_dict.get("vmm_physical_pool_mib") or 0.0)
                if plan_pool_mib > 0.0:
                    baseline_b = int(round(plan_pool_mib * MIB))
            # Bug A11.1: in lazy_d2d / zero-initial-pool configurations, never treat the entire
            # pool as releasable overflow when `release_free_overflow` returned 0, and exclude
            # unmirrored lazy-D2D expert weights from releasable excess.
            if baseline_b <= 0 and trimmed == 0:
                vmm_excess = 0
            else:
                if self.pager is not None and getattr(self.pager, "mirror", None) is None:
                    baseline_b = max(baseline_b, int(getattr(self.pager, "total_mirror_bytes", 0) or 0))
                pool_total_b, _ = self._quick_pool_total_and_free()
                vmm_excess = max(0, pool_total_b - baseline_b)
            if vmm_excess > 0:
                rem_def = min(max(max(0, needed - eff_free), max(0, min_raw_drv - free_drv)), vmm_excess)
                if rem_def >= deadband or free_drv < min_raw_drv:
                    if (
                        self.evict_idle_kv_to_host(
                            self.available_kv_bytes(for_dit=True) + rem_def,
                            exclude_ctx_ids=exclude_ctx_ids,
                            for_dit=True,
                            reclaim_delta_bytes=rem_def,
                        )
                        > 0
                    ):
                        self._flush_vmm_kv_swaps()
                        trimmed += self.release_vmm_overflow_to_driver(rem_def)
                        free_drv = int(self.probe.mem_get_info()[0])
                        unused_pt = self.unused_reserved_bytes()
                        eff_free = free_drv + unused_pt

        if (free_drv < min_raw_drv or eff_free < needed) and unused_pt >= 256 * MIB:
            self.release_torch_cache("ensure_driver_headroom", min_unused_bytes=256 * MIB)
        return trimmed

    def reclaim_driver_headroom(self, needed_bytes: int, exclude_ctx_ids: Iterable[str] = ()) -> int:
        needed = max(0, int(needed_bytes))
        if needed <= 0 or not self.probe.is_cuda:
            return 0
        reclaimed = 0
        if self.vmm is not None:
            reclaimed += self.ensure_driver_headroom(needed, exclude_ctx_ids=exclude_ctx_ids)
        elif self._auto_idle_kv_swap_enabled():
            free_drv = int(self.probe.mem_get_info()[0])
            eff = free_drv + self.unused_reserved_bytes()
            if eff < needed:
                reclaimed += self.evict_idle_kv_to_host(
                    max(needed, self.available_kv_bytes(for_dit=False) + (needed - eff)),
                    exclude_ctx_ids=exclude_ctx_ids,
                    for_dit=False,
                )
        if int(self.probe.mem_get_info()[0]) < needed:
            self.release_torch_cache("reclaim_driver_headroom")
        return reclaimed

    def prepare_dit_headroom(
        self,
        ctx_id: str,
        height: int,
        width: int,
        *,
        has_pending: bool = False,
        use_idle_kv_swap: bool | None = None,
        vae_batch_size: int = 1,
    ) -> int:
        hi_res = int(self.vae_scope.policy.high_res_threshold_px)
        is_1024 = int(height) >= hi_res or int(width) >= hi_res
        eff_vae_bs = max(1, int(vae_batch_size))
        eff_swap = self._auto_idle_kv_swap_enabled() if use_idle_kv_swap is None else bool(use_idle_kv_swap)
        est_dit_vae = (
            (2048 * MIB if is_1024 else 1536 * MIB)
            if self.plan_spec.use_scoped_vae
            else (5120 * MIB if is_1024 else 3072 * MIB)
        )
        self.drain_pending_releases()
        if self.pager is not None and self.vmm is not None:
            reclaimed = 0
            if self._quota_constrained:
                extra_kv = (640 * MIB if is_1024 else 256 * MIB) if has_pending else (64 * MIB)
                if self.available_kv_bytes(for_dit=True) < extra_kv:
                    reclaimed += self.evict_idle_kv_to_host(extra_kv, exclude_ctx_ids=(ctx_id,), for_dit=True)
                    self._flush_vmm_kv_swaps()
                reclaimed += self.ensure_expert_reload_headroom(exclude_ctx_ids=(ctx_id,), wait_for_pins_s=0.5)
            reclaimed += self.ensure_driver_headroom(est_dit_vae, exclude_ctx_ids=(ctx_id,))
            return reclaimed

        if not eff_swap:
            return 0
        if self.vmm is not None:
            est_base = (2048 * MIB) if is_1024 else ((4096 * MIB) if eff_vae_bs >= 2 else (3072 * MIB))
        elif eff_vae_bs >= 2:
            est_base = int(10.0 * GIB) if is_1024 else int(4.0 * GIB)
        else:
            est_base = int(5.5 * GIB) if is_1024 else int(3.5 * GIB)

        is_cuda = self.probe.is_cuda
        free_est = (
            (int(self.probe.mem_get_info()[0]) + self.unused_reserved_bytes())
            if is_cuda
            else self.available_kv_bytes(for_dit=False)
        )
        if free_est >= est_base:
            return 0
        reclaimed = 0
        deficit = est_base - free_est
        if self.vmm is not None:
            got = self.release_vmm_overflow_to_driver(deficit)
            reclaimed += got
            if got > 0 and is_cuda:
                free_est = int(self.probe.mem_get_info()[0]) + self.unused_reserved_bytes()
        if free_est < est_base:
            rem = est_base - free_est
            ev = self.evict_idle_kv_to_host(
                self.available_kv_bytes(for_dit=False) + rem,
                exclude_ctx_ids=(ctx_id,),
                for_dit=False,
            )
            reclaimed += ev
            if ev > 0:
                self._flush_vmm_kv_swaps()
                if self.vmm is not None:
                    reclaimed += self.release_vmm_overflow_to_driver(rem)
                    if is_cuda and int(self.probe.mem_get_info()[0]) < 256 * MIB:
                        self.release_torch_cache("prepare_dit_headroom_low_drv")
                elif is_cuda:
                    self.release_torch_cache("prepare_dit_headroom_non_vmm")
        return reclaimed

    def defrag_pytorch_for_quota(
        self,
        *,
        unused_thresh_bytes: int = 256 * MIB,
        cap_headroom_bytes: int = 1280 * MIB,
    ) -> bool:
        """Defragment PyTorch caching allocator under explicit memory quota (checks both alloc and res)."""
        if not self._quota_constrained or not self.probe.is_cuda:
            return False
        res_b = int(self.probe.memory_reserved())
        alloc_b = int(self.probe.memory_allocated())
        unused_b = max(0, res_b - alloc_b)
        min_floor = min(256 * MIB, max(0, int(unused_thresh_bytes)))
        if unused_b < min_floor:
            return False
        pt_cap_mib = float(self._memory_plan_dict.get("pytorch_cap_mib") or 0.0)
        pt_cap_b = int(pt_cap_mib * MIB) if pt_cap_mib > 0.0 else 0
        low_cap_headroom = pt_cap_b > 0 and (
            (pt_cap_b - alloc_b) < int(cap_headroom_bytes)
            or (pt_cap_b - res_b) < int(cap_headroom_bytes)
        )
        if unused_b >= int(unused_thresh_bytes) or low_cap_headroom:
            before = self.allocator.empty_cache_calls_by_reason.get("quota_defrag_pytorch", 0)
            self.release_torch_cache("quota_defrag_pytorch", min_unused_bytes=min_floor)
            return self.allocator.empty_cache_calls_by_reason.get("quota_defrag_pytorch", 0) > before
        return False

    def reclaim_for_oom(
        self,
        exclude_ctx_ids: Iterable[str] = (),
        *,
        exc: BaseException | None = None,
        allow_kv_swap: bool | None = None,
        kv_target_bytes: int = 1 << 50,
        kv_fallback_full: bool = False,
        overflow_trim_bytes: int | None = None,
    ) -> bool:
        is_cuda = self.probe.is_cuda
        if callable(self._update_hwm_cb):
            self._update_hwm_cb()
        free_before = int(self.probe.mem_get_info()[0]) if is_cuda else 0
        pt_res_before = int(self.probe.memory_reserved()) if is_cuda else 0
        pt_alloc_before = int(self.probe.memory_allocated()) if is_cuda else 0
        pt_unused_before = max(0, pt_res_before - pt_alloc_before)
        _, vmm_free_before = self._quick_pool_total_and_free()

        if exc is not None and exc.__traceback__ is not None:
            try:
                traceback.clear_frames(exc.__traceback__)
            except Exception:
                pass

        is_vmm_oom = bool(exc is not None and is_vmm_oom_exception(exc))
        with self._oom_lock:
            if is_vmm_oom:
                self._oom_overflow_suppress_depth += 1
        try:
            spec_freed = (
                int(self._store.clear_speculative_caches(exclude_ctx_ids=exclude_ctx_ids) or 0)
                if self._store is not None
                else 0
            )
            eff_allow_swap = self._auto_idle_kv_swap_enabled() if allow_kv_swap is None else bool(allow_kv_swap)
            freed = 0
            if eff_allow_swap:
                freed = int(
                    self.evict_idle_kv_to_host(kv_target_bytes, exclude_ctx_ids=exclude_ctx_ids, for_dit=False)
                )
                if freed == 0 and kv_fallback_full and kv_target_bytes < (1 << 50):
                    freed = int(self.evict_idle_kv_to_host(1 << 50, exclude_ctx_ids=exclude_ctx_ids, for_dit=False))

            vmm_trimmed = 0
            if self.vmm is not None:
                self._flush_vmm_kv_swaps()
                if not is_vmm_oom:
                    trim_b = (2048 * MIB) if overflow_trim_bytes is None else max(0, int(overflow_trim_bytes))
                    if trim_b > 0:
                        vmm_trimmed = int(self.release_vmm_overflow_to_driver(trim_b))

            _, vmm_free_after = self._quick_pool_total_and_free()
            if is_cuda:
                gc.collect()
                self.release_torch_cache("oom_reclaim", record_hwm=False, allow_inside_pool=True)
            free_after = int(self.probe.mem_get_info()[0]) if is_cuda else 0
            pt_res_after = int(self.probe.memory_reserved()) if is_cuda else 0
            pt_alloc_after = int(self.probe.memory_allocated()) if is_cuda else 0

            return bool(
                spec_freed > 0
                or freed > 0
                or vmm_trimmed > 0
                or (vmm_free_after - vmm_free_before) >= 2 * MIB
                or (free_after - free_before) >= 32 * MIB
                or (pt_res_before - pt_res_after) >= 32 * MIB
                or (pt_alloc_before - pt_alloc_after) >= 32 * MIB
                or (self._quota_constrained and pt_unused_before >= 64 * MIB)
            )
        finally:
            with self._oom_lock:
                if is_vmm_oom:
                    self._oom_overflow_suppress_depth = max(0, self._oom_overflow_suppress_depth - 1)

    # ------------------------------------------------------------------
    # Scoped-VAE Delegation (`VaeScopeGate` & `VaeScopeCoordinator`)
    # ------------------------------------------------------------------
    def _compute_vmm_overflow_cap_bytes(
        self,
        vmm_stats: dict[str, Any] | None,
        driver_free_bytes: int,
    ) -> int:
        """Compute current VMM free bytes plus bounded driver-backed overflow growth headroom."""
        if vmm_stats is not None:
            vmm_free_b = int(vmm_stats.get("pool_free_bytes", 0))
            vmm_total_b = int(vmm_stats.get("pool_total_bytes", 0))
        else:
            vmm_total_b, vmm_free_b = self._quick_pool_total_and_free()
        allow_ovf = bool(getattr(self.vmm, "allow_overflow", self.plan_spec.allow_vmm_overflow))
        if not allow_ovf:
            return vmm_free_b
        max_p_b = int(getattr(self.vmm, "max_pool_bytes", 0) or 0)
        drv_free_b = max(0, int(driver_free_bytes))
        if max_p_b > 0:
            grow_b = max(0, max_p_b - vmm_total_b)
            return vmm_free_b + min(grow_b, drv_free_b)
        return vmm_free_b + drv_free_b

    def should_scope_vae(self, shape: VaeShapeInfo) -> bool:
        return self.vae_scope.should_scope_vae(shape)

    def ensure_scoped_vae_headroom(
        self,
        vae_need_bytes: int,
        *,
        is_decode: bool,
        exclude_ctx_ids: Iterable[str] = (),
        shape: VaeShapeInfo | None = None,
        growth_cap_bytes: int | None = None,
    ) -> int:
        return self.vae_scope.ensure_scoped_vae_headroom(
            vae_need_bytes,
            is_decode=is_decode,
            exclude_ctx_ids=exclude_ctx_ids,
            shape=shape,
            growth_cap_bytes=growth_cap_bytes,
        )

    def vae_decode_scope(
        self,
        ctx_id: str,
        *,
        height: int,
        width: int,
        vae_batch_size: int = 1,
        use_idle_kv_swap: bool | None = None,
    ):
        return self.vae_scope.vae_decode_scope(
            ctx_id,
            height=height,
            width=width,
            vae_batch_size=vae_batch_size,
            use_idle_kv_swap=use_idle_kv_swap,
        )

    def handle_vae_decode_oom(
        self,
        ctx_id: str,
        exc: BaseException,
        *,
        vae_batch_size: int = 1,
        use_idle_kv_swap: bool | None = None,
    ) -> bool:
        return self.vae_scope.handle_vae_decode_oom(
            ctx_id,
            exc,
            vae_batch_size=vae_batch_size,
            use_idle_kv_swap=use_idle_kv_swap,
        )


__all__ = [
    "AllocatorScopeCollisionError",
    "AllocatorScopeController",
    "BudgetPlanSpec",
    "EvictableStoreAdapter",
    "HbmBudgetCoordinator",
    "HbmMemoryPlan",
    "PinRegistry",
    "RuntimeBudgetPlanResult",
    "VaeScopeCoordinator",
    "VaeScopeGate",
    "VaeScopePolicy",
    "VaeShapeInfo",
    "_compute_vmm_available_kv_bytes",
    "_invoke_vmm_factory",
    "compute_vmm_available_kv_bytes",
    "is_oom_exception",
    "is_vmm_oom_exception",
    "plan_runtime_memory_budget",
]
