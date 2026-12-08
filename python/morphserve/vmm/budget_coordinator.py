"""Deep Layer-4 `HbmBudgetCoordinator`, `AllocatorScopeController`, and declarative memory/VAE policies.

Single source of truth for GPU HBM planning, allocator scope collision prevention (`tripool_arena2`
vs `vllm_cumem`), ref-counted PyTorch memory-fraction lifting, unified context pinning with monotonic
`_pin_release_epoch` wakeup, overflow hysteresis, OOM reclaim, and Scoped-VAE routing.

Strict Layer-4 DAG: imports ONLY stdlib, `morphserve._core`, and `morphserve.vmm.*`.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import inspect
import os
import threading
import time
import traceback
from typing import Any, Callable, Iterator, Protocol, runtime_checkable

from morphserve._core import VmmOutOfMemoryError

from .device_probe import CudaGpuDeviceProbe, GpuDeviceProbe

MIB = 1024**2
GIB = 1024**3
_UNSET: Any = object()


class AllocatorScopeCollisionError(RuntimeError):
    """Raised when incompatible CUDA allocator pools (e.g. `tripool_arena2` vs `vllm_cumem`) nest."""


def _invoke_vmm_factory(factory: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    """Call `factory(**kwargs)`, filtering to accepted keyword names when `factory` has no `**kwargs`."""
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(**kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return factory(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return factory(**filtered)


def _compute_vmm_available_kv_bytes(
    vmm: Any | None,
    *,
    has_pageable_experts: bool = False,
    for_dit: bool = False,
    extra_driver_free_bytes: int = 0,
) -> int:
    """Layer-4 free + drop-clean reclaimable KV capacity query for `TriPoolVMM`."""
    if vmm is None:
        return 0
    extra_b = max(0, int(extra_driver_free_bytes))
    kv_free_fn = getattr(vmm, "kv_free_bytes", None)
    if callable(kv_free_fn):
        if extra_b > 0:
            try:
                return max(0, int(kv_free_fn(for_dit=bool(for_dit), extra_driver_free_bytes=extra_b)))
            except TypeError:
                pass
        try:
            return max(0, int(kv_free_fn(for_dit=bool(for_dit))))
        except TypeError:
            if not for_dit:
                return max(0, int(kv_free_fn()))
    if not for_dit:
        direct_fn = getattr(vmm, "available_kv_bytes", None)
        if callable(direct_fn):
            return max(0, int(direct_fn()))
    st = vmm.stats_dict()
    if for_dit and "kv_dit_headroom_bytes" in st:
        return max(0, int(st["kv_dit_headroom_bytes"]))
    if not for_dit and "kv_free_bytes" in st:
        return max(0, int(st["kv_free_bytes"]))
    min_gran = int(st.get("min_granularity_bytes", 2 * MIB))
    super_bytes = int(st.get("super_handle_bytes", 64 * MIB))
    fine_free = int(st.get("fine_pool_free_pages", 0)) * min_gran
    super_free = int(st.get("super_pool_free_handles", 0)) * super_bytes
    reclaimable_exp = int(st.get("expert_mapped_handles_current", 0)) * super_bytes if has_pageable_experts else 0
    return max(0, (super_free if for_dit else (fine_free + super_free)) + reclaimable_exp)


@dataclass(frozen=True, slots=True)
class VaeShapeInfo:
    """Declarative VAE tensor invocation shape passed to `VaeScopeGate.should_scope_vae`."""

    is_decode: bool
    height: int | None = None
    width: int | None = None
    batch_size: int | None = None

    @property
    def effective_resolution(self) -> int | None:
        if self.height is None and self.width is None:
            return None
        return max(int(self.height or 0), int(self.width or 0))


@dataclass(frozen=True, slots=True)
class VaeScopePolicy:
    """Declarative model-supplied thresholds for Arena-2 Scoped-VAE routing & `b>=2` headroom."""

    force_always_scope: bool = False
    quota_force_scope_batch_ge: int = 2
    quota_decode_1024_mib: int = 4480
    quota_decode_small_mib: int = 3584
    quota_encode_1024_mib: int = 3072
    quota_encode_small_mib: int = 2304
    quota_defrag_min_unused_mib: int = 128
    unconstrained_encode_mib: int = 3072
    unconstrained_decode_b2_mib: int = 7680
    unconstrained_decode_1024_mib: int = 5632
    unconstrained_decode_small_mib: int = 3584
    b2_pt_thresh_1024_mib: int = 10240
    b2_pt_thresh_small_mib: int = 4096
    b2_arena2_need_1024_mib: int = 9216
    b2_arena2_need_small_mib: int = 3584
    direct_decode_need_mib: int = 6144
    lazy_1024_need_mib: int = 4096
    encode_need_mib: int = 2048
    oom_retry_quota_need_mib: int = 4096


@runtime_checkable
class VaeScopeGate(Protocol):
    """Typed Scoped-VAE routing gate consulted by `LayerExpertPager` before VAE encode/decode."""

    def should_scope_vae(self, shape: VaeShapeInfo) -> bool: ...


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


@dataclass(frozen=True, slots=True)
class BudgetPlanSpec:
    """Declarative, model-agnostic HBM budget configuration decoupled from Layer-1/2/3 policies."""

    cuda_reserve_mib: float | None = None
    cuda_reserve_fn: Callable[..., float] | None = None
    precomputed_plan_fn: Callable[..., dict[str, Any]] | None = None
    default_ar_demand_bytes: int = 0
    default_ar_pt_headroom_bytes: int = 0
    num_gpus: int = 1
    routing_mode: str = "dual_path"
    use_tripool_vmm: bool = True
    use_scoped_vae: bool = True
    kv_vmm_only: bool = False
    allow_vmm_overflow: bool = True
    super_pool_mib: int = 12_544
    fine_kv_pool_mib: int = 1_024
    super_handle_mib: int = 64
    transient_va_gib: int = 16
    kv_va_gib: int = 16
    gpu_memory_quota_mib: float | None = None
    gpu_memory_fraction: float | None = None
    use_idle_kv_swap: bool | None = None
    kv_eviction_mode: str = "swap"
    enable_40gb_arena2_vae: bool | None = None
    arena2_40gb_pt_reserve_mib: int | None = None

    @classmethod
    def from_policy(
        cls,
        policy: Any,
        *,
        cuda_reserve_mib: float | None = None,
        cuda_reserve_fn: Callable[..., float] | None = None,
        precomputed_plan_fn: Callable[..., dict[str, Any]] | None = None,
        default_ar_demand_bytes: int = 0,
        default_ar_pt_headroom_bytes: int = 0,
    ) -> "BudgetPlanSpec":
        raw_q = getattr(policy, "gpu_memory_quota_mib", None)
        raw_f = getattr(policy, "gpu_memory_fraction", None)
        raw_swap = getattr(policy, "use_idle_kv_swap", None)
        return cls(
            cuda_reserve_mib=None if cuda_reserve_mib is None else float(cuda_reserve_mib),
            cuda_reserve_fn=cuda_reserve_fn,
            precomputed_plan_fn=precomputed_plan_fn,
            default_ar_demand_bytes=max(0, int(default_ar_demand_bytes)),
            default_ar_pt_headroom_bytes=max(0, int(default_ar_pt_headroom_bytes)),
            num_gpus=int(getattr(policy, "num_gpus", 1)),
            routing_mode=str(getattr(policy, "routing_mode", "dual_path")),
            use_tripool_vmm=bool(getattr(policy, "use_tripool_vmm", False)),
            use_scoped_vae=bool(getattr(policy, "use_scoped_vae", False)),
            kv_vmm_only=bool(getattr(policy, "kv_vmm_only", False)),
            allow_vmm_overflow=bool(getattr(policy, "allow_vmm_overflow", True)),
            super_pool_mib=int(getattr(policy, "super_pool_mib", 0)),
            fine_kv_pool_mib=int(getattr(policy, "fine_kv_pool_mib", 0)),
            super_handle_mib=int(getattr(policy, "super_handle_mib", 64)),
            transient_va_gib=int(getattr(policy, "transient_va_gib", 16)),
            kv_va_gib=int(getattr(policy, "kv_va_gib", 16)),
            gpu_memory_quota_mib=None if raw_q is None else float(raw_q),
            gpu_memory_fraction=None if raw_f is None else float(raw_f),
            use_idle_kv_swap=None if raw_swap is None else bool(raw_swap),
            kv_eviction_mode=str(getattr(policy, "kv_eviction_mode", "swap")),
        )


@dataclass(slots=True)
class HbmMemoryPlan:
    """Structured HBM memory plan preserving 100% OSDI '27 dictionary schema via `to_dict()`."""

    quota_constrained: bool = False
    quota_mib: float | None = None
    super_pool_mib: int = 0
    fine_kv_pool_mib: int = 0
    vmm_physical_pool_mib: int = 0
    cuda_nccl_reserve_mib: float = 0.0
    pytorch_cap_mib: float | None = None
    pytorch_memory_fraction: float | None = None
    pt_reserve_mib: int | None = None
    nccl_reserve_mib: int | None = None
    elastic_floor_mib: int | None = None
    max_pool_mib: float | None = None
    max_pool_bytes: int = 0
    allow_overflow: bool = False
    kv_swap_high_watermark: float = 0.85
    kv_swap_low_watermark: float = 0.65
    kv_swap_min_idle_s: float = 1.0
    prefer_kv_swap_over_expert_evict: bool = False
    arena2_40gb_scoped_vae: bool = False
    lazy_host_mirror: bool = False
    raw_plan: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.raw_plan)


class AllocatorScopeController:
    """Thread-safe controller serializing CUDA allocator pools, fraction lifts, and cache flushes.

    Prevents `tripool_arena2` and external `vllm_cumem` pools from colliding, ref-counts
    `set_memory_fraction(1.0)` lifts (`0 -> 1` / `1 -> 0`), and suppresses non-OOM `empty_cache()`
    calls while an external `vllm_cumem` pool is active.
    """

    def __init__(
        self,
        probe: GpuDeviceProbe | None = None,
        *,
        external_allocator_tag_fn: Callable[[], str | None] | None = None,
        update_hwm_cb: Callable[[], None] | None = None,
    ) -> None:
        self._probe: GpuDeviceProbe = probe if probe is not None else CudaGpuDeviceProbe()
        self._alloc_lock = threading.RLock()
        self._baseline_pt_fraction: float | None = None
        self._fraction_lift_depth: int = 0
        self._active_pool_stack: list[str] = []
        self._external_allocator_tag_fn = external_allocator_tag_fn
        self._update_hwm_cb = update_hwm_cb
        self.empty_cache_calls_by_reason: dict[str, int] = {}
        self.suppressed_empty_cache_by_reason: dict[str, int] = {}

    @property
    def probe(self) -> GpuDeviceProbe:
        return self._probe

    @property
    def baseline_pt_fraction(self) -> float | None:
        with self._alloc_lock:
            return self._baseline_pt_fraction

    @property
    def active_pool_stack(self) -> tuple[str, ...]:
        with self._alloc_lock:
            return tuple(self._active_pool_stack)

    def set_update_hwm_cb(self, cb: Callable[[], None] | None) -> None:
        with self._alloc_lock:
            self._update_hwm_cb = cb

    def set_external_allocator_tag_fn(self, fn: Callable[[], str | None] | None) -> None:
        with self._alloc_lock:
            self._external_allocator_tag_fn = fn

    def set_baseline_memory_fraction(self, fraction: float | None, *, apply_now: bool = True) -> None:
        with self._alloc_lock:
            self._baseline_pt_fraction = None if fraction is None else float(fraction)
            if apply_now and self._baseline_pt_fraction is not None and self._fraction_lift_depth == 0 and self._probe.is_cuda:
                self._probe.set_memory_fraction(self._baseline_pt_fraction)

    def _effective_active_tags(self) -> set[str]:
        tags = set(self._active_pool_stack)
        fn = self._external_allocator_tag_fn
        if callable(fn):
            ext = fn()
            if ext:
                tags.add(str(ext))
        return tags

    def is_vllm_cumem_active(self) -> bool:
        with self._alloc_lock:
            return "vllm_cumem" in self._effective_active_tags()

    @contextmanager
    def allocator_scope(
        self,
        pool_tag: str,
        *,
        lift_memory_fraction: bool = False,
    ) -> Iterator["AllocatorScopeController"]:
        tag = str(pool_tag)
        lifted = False
        with self._alloc_lock:
            active = self._effective_active_tags()
            if tag == "tripool_arena2" and "vllm_cumem" in active:
                raise AllocatorScopeCollisionError(
                    "Cannot enter 'tripool_arena2' allocator scope while external 'vllm_cumem' scope is active"
                )
            if tag == "vllm_cumem" and "tripool_arena2" in active:
                raise AllocatorScopeCollisionError(
                    "Cannot enter 'vllm_cumem' allocator scope while 'tripool_arena2' scope is active"
                )
            self._active_pool_stack.append(tag)
            if lift_memory_fraction:
                prev_depth = self._fraction_lift_depth
                self._fraction_lift_depth = prev_depth + 1
                lifted = True
                if prev_depth == 0 and self._baseline_pt_fraction is not None and self._probe.is_cuda:
                    try:
                        self._probe.set_memory_fraction(1.0)
                    except BaseException:
                        self._fraction_lift_depth = prev_depth
                        self._active_pool_stack.pop()
                        raise
        try:
            yield self
        finally:
            with self._alloc_lock:
                if self._active_pool_stack and self._active_pool_stack[-1] == tag:
                    self._active_pool_stack.pop()
                elif tag in self._active_pool_stack:
                    idx = len(self._active_pool_stack) - 1 - self._active_pool_stack[::-1].index(tag)
                    self._active_pool_stack.pop(idx)
                if lifted:
                    self._fraction_lift_depth = max(0, self._fraction_lift_depth - 1)
                    if self._fraction_lift_depth == 0 and self._baseline_pt_fraction is not None and self._probe.is_cuda:
                        self._probe.set_memory_fraction(self._baseline_pt_fraction)

    def release_torch_cache(
        self,
        reason: str,
        *,
        min_unused_bytes: int = 0,
        record_hwm: bool = True,
        allow_inside_pool: bool = False,
    ) -> int:
        with self._alloc_lock:
            if not self._probe.is_cuda:
                return 0
            if self.is_vllm_cumem_active() and not allow_inside_pool:
                self.suppressed_empty_cache_by_reason[reason] = self.suppressed_empty_cache_by_reason.get(reason, 0) + 1
                return 0
            try:
                res_before = int(self._probe.memory_reserved())
            except Exception:
                res_before = 0
            if int(min_unused_bytes) > 0:
                unused_fn = getattr(self._probe, "unused_reserved_bytes", None)
                if callable(unused_fn):
                    unused_before = max(0, int(unused_fn()))
                else:
                    alloc_before = int(self._probe.memory_allocated())
                    unused_before = max(0, res_before - alloc_before)
                if unused_before < int(min_unused_bytes):
                    return 0
            if record_hwm and callable(self._update_hwm_cb):
                self._update_hwm_cb()
            self._probe.empty_cache()
            self.empty_cache_calls_by_reason[reason] = self.empty_cache_calls_by_reason.get(reason, 0) + 1
            try:
                res_after = int(self._probe.memory_reserved())
            except Exception:
                res_after = res_before
            return max(0, res_before - res_after)


class HbmBudgetCoordinator:
    """Deep Layer-4 HBM budget planner, pin registry, overflow/OOM governor, and `VaeScopeGate`."""

    def __init__(
        self,
        probe: GpuDeviceProbe | None = None,
        *,
        plan_spec: BudgetPlanSpec | None = None,
        vae_scope_policy: VaeScopePolicy | None = None,
        allocator_controller: AllocatorScopeController | None = None,
        external_allocator_tag_fn: Callable[[], str | None] | None = None,
        update_hwm_cb: Callable[[], None] | None = None,
        store: EvictableStoreAdapter | None = None,
        release_drain_cb: Callable[[], int] | None = None,
        vmm_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.probe: GpuDeviceProbe = probe if probe is not None else CudaGpuDeviceProbe()
        self.plan_spec: BudgetPlanSpec = plan_spec if plan_spec is not None else BudgetPlanSpec()
        self.vae_scope_policy: VaeScopePolicy = vae_scope_policy if vae_scope_policy is not None else VaeScopePolicy()
        self._explicit_vae_policy = vae_scope_policy is not None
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

        # Scoped-VAE dynamic invocation state
        self._active_vae_resolution: int = 512
        self._active_vae_batch_size: int = 1
        self._force_scoped_vae_once: bool = False
        self._scoped_vae_growth_cap_bytes: int | None = None

        # Unified pin registry with monotonic release epoch & condition variable (fixes 6b84344)
        self._pin_lock = threading.RLock()
        self._pin_cv = threading.Condition(self._pin_lock)
        self._active_pins: dict[str, int] = {}
        self._direct_swapped_pins: dict[str, int] = {}
        self._pin_release_epoch: int = 0

        # Re-entrant VMM-OOM overflow-trim suppression counter
        self._oom_lock = threading.RLock()
        self._oom_overflow_suppress_depth: int = 0

        # Eviction accounting counters
        self.kv_host_swap_outs: int = 0
        self.kv_host_swap_ins: int = 0
        self.kv_host_pinned_bytes: int = 0
        self.kv_recompute_evictions: int = 0
        self.kv_recompute_restores: int = 0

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
    def force_scoped_vae_once(self) -> bool:
        return self._force_scoped_vae_once

    @force_scoped_vae_once.setter
    def force_scoped_vae_once(self, value: bool) -> None:
        self._force_scoped_vae_once = bool(value)

    @property
    def pin_lock(self) -> threading.RLock:
        return self._pin_lock

    @property
    def pin_cv(self) -> threading.Condition:
        return self._pin_cv

    @property
    def active_pins(self) -> dict[str, int]:
        return self._active_pins

    @property
    def direct_swapped_pins(self) -> dict[str, int]:
        return self._direct_swapped_pins

    @property
    def pin_release_epoch(self) -> int:
        with self._pin_lock:
            return self._pin_release_epoch

    @property
    def active_vae_resolution(self) -> int:
        return self._active_vae_resolution

    @active_vae_resolution.setter
    def active_vae_resolution(self, value: int) -> None:
        self._active_vae_resolution = int(value)

    @property
    def active_vae_batch_size(self) -> int:
        return self._active_vae_batch_size

    @active_vae_batch_size.setter
    def active_vae_batch_size(self, value: int) -> None:
        self._active_vae_batch_size = max(1, int(value))

    @property
    def scoped_vae_growth_cap_bytes(self) -> int | None:
        return self._scoped_vae_growth_cap_bytes

    @scoped_vae_growth_cap_bytes.setter
    def scoped_vae_growth_cap_bytes(self, value: int | None) -> None:
        self._scoped_vae_growth_cap_bytes = None if value is None else int(value)

    def notify_pin_released_locked(self) -> int:
        """Increment `pin_release_epoch` and notify waiters (caller must hold `pin_lock`)."""
        self._pin_release_epoch += 1
        self._pin_cv.notify_all()
        return self._pin_release_epoch

    def bind_external_pin_registry(
        self,
        *,
        lock: threading.RLock | None = None,
        active_pins: dict[str, int] | None = None,
        direct_swapped_pins: dict[str, int] | None = None,
    ) -> None:
        """Share an existing adapter lock/pin dicts (for legacy adapter stubs without private field mutation)."""
        if lock is not None and self._pin_lock is not lock:
            self._pin_lock = lock
            self._pin_cv = threading.Condition(lock)
        if active_pins is not None and self._active_pins is not active_pins:
            self._active_pins = active_pins
        if direct_swapped_pins is not None and self._direct_swapped_pins is not direct_swapped_pins:
            self._direct_swapped_pins = direct_swapped_pins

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
        self.vae_scope_policy = policy
        if explicit:
            self._explicit_vae_policy = True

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
            if not self._explicit_vae_policy:
                spec_pol = getattr(getattr(pager, "spec", None), "vae_scope_policy", None)
                if isinstance(spec_pol, VaeScopePolicy):
                    self.vae_scope_policy = spec_pol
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

    def reset_eviction_counters(self) -> None:
        self.kv_host_swap_outs = 0
        self.kv_host_swap_ins = 0
        self.kv_recompute_evictions = 0
        self.kv_recompute_restores = 0

    def release_host_pinned_bytes(self, freed_bytes: int) -> None:
        if freed_bytes > 0:
            with self._pin_lock:
                self.kv_host_pinned_bytes = max(0, self.kv_host_pinned_bytes - int(freed_bytes))

    def record_host_swap_in(self, restored_bytes: int) -> None:
        with self._pin_lock:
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

    def vmm_physical_pool_mib(self) -> float:
        if self.vmm is None:
            return 0.0
        st = self.vmm.stats_dict()
        for key in ("pool_total_bytes", "physical_pool_bytes"):
            if key in st:
                return float(st[key]) / MIB
        overflow_b = int(st.get("overflow_creates", 0)) * int(
            st.get("super_handle_bytes", int(self.plan_spec.super_handle_mib) * MIB)
        )
        return self._vmm_initial_pool_mib + float(overflow_b) / MIB

    # ------------------------------------------------------------------
    # Unified Context Pin Registry
    # ------------------------------------------------------------------
    def pin_context(self, ctx_id: str, *, direct_swapped: bool = False) -> int:
        with self._pin_lock:
            new_cnt = self._active_pins.get(ctx_id, 0) + 1
            self._active_pins[ctx_id] = new_cnt
            if direct_swapped:
                self._direct_swapped_pins[ctx_id] = self._direct_swapped_pins.get(ctx_id, 0) + 1
            return new_cnt

    def unpin_context(self, ctx_id: str, *, direct_swapped: bool = False) -> int:
        with self._pin_lock:
            released_any = False
            if direct_swapped:
                prev_d = self._direct_swapped_pins.get(ctx_id, 0)
                rem_d = prev_d - 1
                if rem_d <= 0:
                    if prev_d > 0:
                        self._direct_swapped_pins.pop(ctx_id, None)
                        released_any = True
                else:
                    self._direct_swapped_pins[ctx_id] = rem_d
            prev_a = self._active_pins.get(ctx_id, 0)
            rem_a = prev_a - 1
            if rem_a <= 0:
                if prev_a > 0:
                    self._active_pins.pop(ctx_id, None)
                    released_any = True
                rem_a = 0
            else:
                self._active_pins[ctx_id] = rem_a
            if released_any:
                self._pin_release_epoch += 1
                self._pin_cv.notify_all()
            return rem_a

    def clear_context_pins(self, ctx_id: str) -> None:
        with self._pin_lock:
            had_a = self._active_pins.pop(ctx_id, 0) > 0
            had_d = self._direct_swapped_pins.pop(ctx_id, 0) > 0
            if had_a or had_d:
                self._pin_release_epoch += 1
                self._pin_cv.notify_all()

    def is_context_pinned(self, ctx_id: str) -> bool:
        with self._pin_lock:
            return (
                int(self._active_pins.get(ctx_id, 0)) > 0
                or int(self._direct_swapped_pins.get(ctx_id, 0)) > 0
            )

    def pinned_context_ids(self) -> set[str]:
        with self._pin_lock:
            return (
                {cid for cid, cnt in self._active_pins.items() if cnt > 0}
                | {cid for cid, cnt in self._direct_swapped_pins.items() if cnt > 0}
            )

    @contextmanager
    def pinned_context(
        self,
        *ctx_ids: str,
        direct_swapped: bool = False,
        on_unpin: Callable[[str], None] | None = None,
    ) -> Iterator[None]:
        pinned: list[str] = []
        try:
            for cid in ctx_ids:
                self.pin_context(cid, direct_swapped=direct_swapped)
                pinned.append(cid)
            yield
        finally:
            for cid in pinned:
                self.unpin_context(cid, direct_swapped=direct_swapped)
                if callable(on_unpin):
                    on_unpin(cid)

    # ------------------------------------------------------------------
    # Memory Planning & TriPoolVMM Binding (All OSDI '27 Regimes)
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_quota_reserve_mib(spec: BudgetPlanSpec, *, use_tripool_vmm: bool) -> float:
        if spec.cuda_reserve_mib is not None:
            return float(spec.cuda_reserve_mib)
        if callable(spec.cuda_reserve_fn):
            num_gpus = int(spec.num_gpus)
            try:
                return float(spec.cuda_reserve_fn(num_gpus, use_tripool_vmm=bool(use_tripool_vmm)))
            except TypeError:
                return float(spec.cuda_reserve_fn(num_gpus, bool(use_tripool_vmm)))
        return 0.0

    @staticmethod
    def _aligned_pager_mirror_mib(pager: Any | None, handle_mib: int) -> int:
        if pager is None or int(getattr(pager, "total_mirror_bytes", 0)) <= 0:
            return 0
        mirror_mib = int((int(pager.total_mirror_bytes) + MIB - 1) // MIB)
        return ((mirror_mib + handle_mib - 1) // handle_mib) * handle_mib

    def apply_load_quota_fraction(self, spec: BudgetPlanSpec | None = None) -> float | None:
        eff_spec = spec if spec is not None else self.plan_spec
        self.plan_spec = eff_spec
        if not self.probe.is_cuda:
            return None
        load_frac: float | None = float(eff_spec.gpu_memory_fraction) if eff_spec.gpu_memory_fraction is not None else None
        raw_quota = eff_spec.gpu_memory_quota_mib
        if raw_quota is not None and float(raw_quota) > 0.0:
            _, total_drv = self.probe.mem_get_info()
            total_dev_mib = float(total_drv) / float(MIB)
            if total_dev_mib > 0.0:
                res_mib = self._compute_quota_reserve_mib(eff_spec, use_tripool_vmm=eff_spec.use_tripool_vmm)
                q_frac = min(1.0, max(0.05, max(256.0, float(raw_quota) - res_mib) / total_dev_mib))
                load_frac = q_frac if load_frac is None else min(load_frac, q_frac)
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

    def _plan_and_bind_precomputed_vmm(
        self,
        spec: BudgetPlanSpec,
        *,
        is_cuda: bool,
        total_dev_mib: float,
        free_dev_mib: float,
        base_pt_mib: float,
        pager: Any | None,
        secondary_pager: Any | None,
        rank: int,
        initial_alphas: dict[int, float] | None,
        vmm_factory: Callable[..., Any],
    ) -> tuple[HbmMemoryPlan, Any]:
        assert spec.precomputed_plan_fn is not None
        max_stage_mirror_b = max(
            int(getattr(pager, "total_mirror_bytes", 0)) if pager is not None else 0,
            int(getattr(secondary_pager, "total_mirror_bytes", 0)) if secondary_pager is not None else 0,
        )
        raw_plan = spec.precomputed_plan_fn(
            total_dev_mib=float(total_dev_mib),
            free_dev_mib=float(free_dev_mib),
            base_pytorch_alloc_mib=float(base_pt_mib),
            mirror_bytes=int(max_stage_mirror_b),
            policy_super_pool_mib=int(spec.super_pool_mib),
            policy_fine_kv_pool_mib=int(spec.fine_kv_pool_mib),
            super_handle_mib=int(spec.super_handle_mib),
            allow_vmm_overflow=bool(spec.allow_vmm_overflow),
            gpu_memory_fraction=None if spec.gpu_memory_fraction is None else float(spec.gpu_memory_fraction),
            gpu_memory_quota_mib=None if spec.gpu_memory_quota_mib is None else float(spec.gpu_memory_quota_mib),
        )
        plan_dict = dict(raw_plan)
        self._memory_plan_dict = plan_dict
        self._quota_constrained = bool(plan_dict["quota_constrained"])
        self._arena2_40gb_scoped_vae = False
        pt_frac = float(plan_dict["pytorch_memory_fraction"]) if plan_dict.get("pytorch_memory_fraction") is not None else None
        if pt_frac is not None:
            self.set_baseline_memory_fraction(pt_frac, apply_now=is_cuda)
        lazy_d2d = bool(
            pager is not None
            and secondary_pager is None
            and bool(plan_dict["allow_overflow"])
            and callable(getattr(pager, "needs_lazy_d2d_migration", None))
            and pager.needs_lazy_d2d_migration()
        )
        self._vmm_initial_pool_mib = float(plan_dict["vmm_physical_pool_mib"])
        vmm = _invoke_vmm_factory(
            vmm_factory,
            {
                "device": int(self.probe.device_index),
                "super_pool_mib": (0 if lazy_d2d else int(plan_dict["super_pool_mib"])),
                "fine_kv_pool_mib": int(plan_dict["fine_kv_pool_mib"]),
                "super_handle_mib": int(spec.super_handle_mib),
                "transient_va_gib": int(spec.transient_va_gib),
                "kv_va_gib": int(spec.kv_va_gib),
                "allow_overflow": bool(plan_dict["allow_overflow"]),
            },
        )
        self._bind_vmm_and_pagers_common(vmm=vmm, pt_frac=pt_frac, pager=pager, secondary_pager=secondary_pager)
        alphas = initial_alphas or {}
        if pager is not None:
            use_elastic_split = bool(
                self._quota_constrained
                and secondary_pager is not None
                and int(spec.num_gpus) >= 2
                and str(spec.routing_mode) == "dual_path"
            )
            if not self._quota_constrained:
                init_alpha = 1.0
            elif use_elastic_split:
                init_alpha = 1.0 if (int(rank) % 2 == 1) else 0.0
            else:
                init_alpha = 0.0 if secondary_pager is not None else float(alphas.get(int(rank), 1.0))
            if self._quota_constrained and not bool(plan_dict["allow_overflow"]):
                max_fit = int(plan_dict["super_pool_mib"]) // max(1, int(pager.layer_stride_mib))
                init_alpha = min(init_alpha, min(1.0, float(max_fit) / float(max(1, int(pager.num_layers)))))
            self._initial_bound_alpha = float(init_alpha)
            pager.bind_vmm(vmm, initial_alpha=init_alpha)
            if lazy_d2d and callable(getattr(vmm, "reset_suite_stats", None)):
                vmm.reset_suite_stats()
            if spec.use_scoped_vae and callable(getattr(pager, "set_scope_vae_gate", None)):
                pager.set_scope_vae_gate(self)
        if secondary_pager is not None:
            sec_fit = secondary_pager.layers_fitting_bytes(int(plan_dict["super_pool_mib"]) * MIB)
            sec_init = (
                0.0
                if float(self._initial_bound_alpha) > 0.0
                else min(1.0, float(sec_fit) / float(max(1, int(secondary_pager.num_layers))))
            )
            self._initial_secondary_alpha = float(sec_init)
            secondary_pager.bind_vmm(vmm, initial_alpha=sec_init)

        plan_obj = HbmMemoryPlan(
            quota_constrained=self._quota_constrained,
            quota_mib=float(plan_dict["quota_mib"]) if plan_dict.get("quota_mib") is not None else None,
            super_pool_mib=int(plan_dict["super_pool_mib"]),
            fine_kv_pool_mib=int(plan_dict["fine_kv_pool_mib"]),
            vmm_physical_pool_mib=int(plan_dict["vmm_physical_pool_mib"]),
            cuda_nccl_reserve_mib=float(plan_dict.get("cuda_nccl_reserve_mib", 0.0) or 0.0),
            pytorch_cap_mib=float(plan_dict["pytorch_cap_mib"]) if plan_dict.get("pytorch_cap_mib") is not None else None,
            pytorch_memory_fraction=pt_frac,
            allow_overflow=bool(plan_dict["allow_overflow"]),
            lazy_host_mirror=lazy_d2d,
            raw_plan=plan_dict,
        )
        self.memory_plan = plan_obj
        return plan_obj, vmm

    def _plan_and_bind_elastic_vmm(
        self,
        spec: BudgetPlanSpec,
        *,
        is_cuda: bool,
        free_drv: int,
        total_drv: int,
        total_dev_mib: float,
        base_pt_mib: float,
        quota_mib: float | None,
        pager: Any | None,
        rank: int,
        initial_alphas: dict[int, float] | None,
        vmm_factory: Callable[..., Any],
    ) -> tuple[HbmMemoryPlan, Any]:
        eff_super_mib = int(spec.super_pool_mib)
        eff_fine_mib = int(spec.fine_kv_pool_mib)
        eff_allow_overflow = bool(spec.allow_vmm_overflow)
        max_pool_b = 0
        eff_pt_frac: float | None = None
        eff_kv_high_wm, eff_kv_low_wm, eff_kv_min_idle_s, eff_prefer_kv_swap = 0.85, 0.65, 1.0, False
        enable_40gb_arena2_vae = False
        handle_mib = max(2, int(spec.super_handle_mib))
        cuda_reserve_mib = 0.0
        pt_cap_mib: float | None = None
        pt_reserve_mib: int | None = None
        nccl_res: int | None = None
        elastic_floor_mib: int | None = None

        lazy_d2d = bool(
            pager is not None
            and callable(getattr(pager, "needs_lazy_d2d_migration", None))
            and pager.needs_lazy_d2d_migration()
        )
        unfreed_exp_b = (
            int(pager.unfreed_param_bytes())
            if (lazy_d2d and callable(getattr(pager, "unfreed_param_bytes", None)))
            else 0
        )

        if quota_mib is not None:
            eff_allow_overflow = False
            cuda_reserve_mib = self._compute_quota_reserve_mib(spec, use_tripool_vmm=True)
            if pager is not None:
                aligned_m = self._aligned_pager_mirror_mib(pager, handle_mib)
                if aligned_m > 0:
                    eff_super_mib = aligned_m
                min_pt_act = 2048.0 if int(spec.num_gpus) < 2 else 2560.0
                rem_fine = max(256.0, quota_mib - base_pt_mib - min_pt_act - float(eff_super_mib) - cuda_reserve_mib)
                eff_fine_mib = min(
                    max(256, min(2048, eff_fine_mib)) if eff_fine_mib > 0 else 512,
                    max(256, (int(rem_fine) // 64) * 64),
                )
                init_pool_mib = eff_super_mib + eff_fine_mib
            else:
                eff_super_mib = 0
                rem_fine = max(64.0, quota_mib - base_pt_mib - 1536.0 - cuda_reserve_mib)
                eff_fine_mib = min(
                    max(256, min(2048, eff_fine_mib)) if eff_fine_mib > 0 else 1024,
                    max(64, (int(rem_fine) // 64) * 64),
                )
                init_pool_mib = eff_fine_mib
            pt_cap_mib = max(256.0, quota_mib - float(init_pool_mib) - cuda_reserve_mib)
            max_pool_b = int(init_pool_mib) * MIB
            if is_cuda and total_dev_mib > 0.0:
                eff_pt_frac = min(1.0, max(0.05, pt_cap_mib / total_dev_mib))
                self.set_baseline_memory_fraction(eff_pt_frac, apply_now=True)
            plan_dict: dict[str, Any] = {
                "quota_constrained": True,
                "quota_mib": round(quota_mib, 2),
                "super_pool_mib": int(eff_super_mib),
                "fine_kv_pool_mib": int(eff_fine_mib),
                "vmm_physical_pool_mib": int(init_pool_mib),
                "cuda_nccl_reserve_mib": round(cuda_reserve_mib, 2),
                "pytorch_cap_mib": round(pt_cap_mib, 2),
                "allow_overflow": False,
                "prefer_kv_swap_over_expert_evict": False,
            }
        elif (pager is not None or spec.kv_vmm_only) and eff_allow_overflow and is_cuda and int(total_drv) > 0:
            nccl_res = (
                (768 + 64 * max(0, int(spec.num_gpus) - 8))
                if (int(spec.num_gpus) >= 2 and str(spec.routing_mode) in ("dual_path", "static_nccl_fission"))
                else 0
            )
            aligned_m = self._aligned_pager_mirror_mib(pager, handle_mib)
            if aligned_m > 0:
                eff_super_mib = min(eff_super_mib, aligned_m)
            env_a2 = (
                bool(spec.enable_40gb_arena2_vae)
                if spec.enable_40gb_arena2_vae is not None
                else (((os.environ.get("MORPHSERVE_40GB_ARENA2_VAE") or "").strip() or "0").lower() in ("1", "true", "yes"))
            )
            enable_40gb_arena2_vae = bool(env_a2 and pager is not None and spec.use_scoped_vae)
            if enable_40gb_arena2_vae:
                raw_pt_res = (
                    int(spec.arena2_40gb_pt_reserve_mib)
                    if spec.arena2_40gb_pt_reserve_mib is not None
                    else int(((os.environ.get("MORPHSERVE_40GB_PT_RESERVE_MIB") or "").strip() or "4608"))
                )
                pt_reserve_mib = max(2048, raw_pt_res)
            else:
                pt_reserve_mib = (6912 if nccl_res > 0 else 7168) if pager is not None else 6656
            headroom_b = (nccl_res + pt_reserve_mib) * MIB
            avail_drv_b = int(free_drv) + self.unused_reserved_bytes() + unfreed_exp_b
            rem_safe = max(256, max(eff_super_mib + 256, int(max(0, avail_drv_b - headroom_b) // MIB)) - eff_super_mib)
            if pager is not None:
                eff_fine_mib = min(
                    rem_safe,
                    min(8192, max(eff_fine_mib, max(256, (rem_safe // handle_mib) * handle_mib))),
                )
                init_pool_mib = eff_super_mib + eff_fine_mib
                if enable_40gb_arena2_vae:
                    elastic_floor_mib = int(nccl_res + pt_reserve_mib)
                    max_pool_b = (init_pool_mib * MIB) if rem_safe <= 8192 else max(init_pool_mib * MIB, avail_drv_b - headroom_b)
                else:
                    elastic_floor_mib = int(nccl_res + 2816)
                    max_pool_b = max(init_pool_mib * MIB, avail_drv_b - elastic_floor_mib * MIB)
            else:
                eff_fine_mib = min(max(eff_fine_mib, 1024), rem_safe)
                init_pool_mib = eff_super_mib + eff_fine_mib
                elastic_floor_mib = int(nccl_res + 2816)
                max_pool_b = max(init_pool_mib * MIB, avail_drv_b - elastic_floor_mib * MIB)
            eff_kv_high_wm, eff_kv_low_wm, eff_kv_min_idle_s, eff_prefer_kv_swap = (
                1.0,
                0.99,
                2.0,
                bool(pager is not None),
            )
            plan_dict = {
                "quota_constrained": False,
                "super_pool_mib": int(eff_super_mib),
                "fine_kv_pool_mib": int(eff_fine_mib),
                "vmm_physical_pool_mib": int(init_pool_mib),
                "pt_reserve_mib": int(pt_reserve_mib),
                "nccl_reserve_mib": int(nccl_res),
                "elastic_floor_mib": int(elastic_floor_mib),
                "max_pool_mib": round(float(max_pool_b) / MIB, 2),
                "allow_overflow": True,
                "kv_swap_high_watermark": eff_kv_high_wm,
                "kv_swap_low_watermark": eff_kv_low_wm,
                "kv_swap_min_idle_s": eff_kv_min_idle_s,
                "prefer_kv_swap_over_expert_evict": eff_prefer_kv_swap,
                "arena2_40gb_scoped_vae": enable_40gb_arena2_vae,
                "lazy_host_mirror": bool(lazy_d2d),
            }
        else:
            init_pool_mib = eff_super_mib + eff_fine_mib
            plan_dict = {
                "quota_constrained": False,
                "super_pool_mib": int(eff_super_mib),
                "fine_kv_pool_mib": int(eff_fine_mib),
                "vmm_physical_pool_mib": int(init_pool_mib),
                "allow_overflow": bool(eff_allow_overflow),
            }

        self._memory_plan_dict = plan_dict
        self._quota_constrained = bool(plan_dict["quota_constrained"])
        self._arena2_40gb_scoped_vae = bool(enable_40gb_arena2_vae)
        self._vmm_initial_pool_mib = float(init_pool_mib)
        init_super_for_vmm = 0 if (lazy_d2d and eff_allow_overflow) else eff_super_mib

        vmm = _invoke_vmm_factory(
            vmm_factory,
            {
                "device": int(self.probe.device_index),
                "super_pool_mib": init_super_for_vmm,
                "fine_kv_pool_mib": eff_fine_mib,
                "super_handle_mib": int(spec.super_handle_mib),
                "transient_va_gib": int(spec.transient_va_gib),
                "kv_va_gib": int(spec.kv_va_gib),
                "allow_overflow": eff_allow_overflow,
                "kv_swap_high_watermark": eff_kv_high_wm,
                "kv_swap_low_watermark": eff_kv_low_wm,
                "kv_swap_min_idle_s": eff_kv_min_idle_s,
                "max_pool_bytes": max_pool_b,
                "prefer_kv_swap_over_expert_evict": eff_prefer_kv_swap,
                "kv_vmm_only": bool(spec.kv_vmm_only),
            },
        )
        self._bind_vmm_and_pagers_common(vmm=vmm, pt_frac=eff_pt_frac, pager=pager, secondary_pager=None)
        if pager is not None:
            alphas = initial_alphas or {}
            self._initial_bound_alpha = float(alphas.get(int(rank), 1.0))
            pager.bind_vmm(vmm, initial_alpha=self._initial_bound_alpha)
            if lazy_d2d and callable(getattr(vmm, "reset_suite_stats", None)):
                vmm.reset_suite_stats()
            if spec.use_scoped_vae and callable(getattr(pager, "set_scope_vae_gate", None)):
                self._active_vae_resolution = 512
                self._active_vae_batch_size = 1
                pager.set_scope_vae_gate(self)

        plan_obj = HbmMemoryPlan(
            quota_constrained=self._quota_constrained,
            quota_mib=quota_mib,
            super_pool_mib=int(eff_super_mib),
            fine_kv_pool_mib=int(eff_fine_mib),
            vmm_physical_pool_mib=int(init_pool_mib),
            cuda_nccl_reserve_mib=float(cuda_reserve_mib),
            pytorch_cap_mib=pt_cap_mib,
            pytorch_memory_fraction=eff_pt_frac,
            pt_reserve_mib=pt_reserve_mib,
            nccl_reserve_mib=nccl_res,
            elastic_floor_mib=elastic_floor_mib,
            max_pool_mib=round(float(max_pool_b) / MIB, 2) if max_pool_b > 0 else None,
            max_pool_bytes=int(max_pool_b),
            allow_overflow=bool(eff_allow_overflow),
            kv_swap_high_watermark=eff_kv_high_wm,
            kv_swap_low_watermark=eff_kv_low_wm,
            kv_swap_min_idle_s=eff_kv_min_idle_s,
            prefer_kv_swap_over_expert_evict=eff_prefer_kv_swap,
            arena2_40gb_scoped_vae=enable_40gb_arena2_vae,
            lazy_host_mirror=bool(lazy_d2d),
            raw_plan=plan_dict,
        )
        self.memory_plan = plan_obj
        return plan_obj, vmm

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
        else:
            free_drv, total_drv = 0, 0
            total_dev_mib, free_dev_mib, base_pt_mib = 40_960.0, 32_768.0, 0.0

        raw_quota_mib = eff_spec.gpu_memory_quota_mib
        raw_frac = eff_spec.gpu_memory_fraction
        quota_mib = float(raw_quota_mib) if (raw_quota_mib is not None and float(raw_quota_mib) > 0.0) else None
        if quota_mib is None and raw_frac is not None and float(raw_frac) < 0.999:
            quota_mib = total_dev_mib * float(raw_frac)
        self._quota_constrained = quota_mib is not None

        if eff_spec.precomputed_plan_fn is not None:
            if eff_spec.use_tripool_vmm and not eff_spec.kv_vmm_only:
                return self._plan_and_bind_precomputed_vmm(
                    eff_spec,
                    is_cuda=is_cuda,
                    total_dev_mib=total_dev_mib,
                    free_dev_mib=free_dev_mib,
                    base_pt_mib=base_pt_mib,
                    pager=eff_pager,
                    secondary_pager=eff_sec_pager,
                    rank=rank,
                    initial_alphas=initial_alphas,
                    vmm_factory=eff_factory,
                )
            self._memory_plan_dict = {}
            self.memory_plan = HbmMemoryPlan(quota_constrained=self._quota_constrained, quota_mib=quota_mib, raw_plan={})
            return self.memory_plan, None

        if eff_spec.use_tripool_vmm:
            return self._plan_and_bind_elastic_vmm(
                eff_spec,
                is_cuda=is_cuda,
                free_drv=free_drv,
                total_drv=total_drv,
                total_dev_mib=total_dev_mib,
                base_pt_mib=base_pt_mib,
                quota_mib=quota_mib,
                pager=eff_pager,
                rank=rank,
                initial_alphas=initial_alphas,
                vmm_factory=eff_factory,
            )

        if quota_mib is not None and is_cuda and total_dev_mib > 0.0:
            cuda_reserve_mib = self._compute_quota_reserve_mib(eff_spec, use_tripool_vmm=False)
            pt_cap_mib = max(256.0, quota_mib - cuda_reserve_mib)
            pt_frac = min(1.0, max(0.05, pt_cap_mib / total_dev_mib))
            self.set_baseline_memory_fraction(pt_frac, apply_now=True)
            plan_dict = {
                "quota_constrained": True,
                "quota_mib": round(quota_mib, 2),
                "super_pool_mib": 0,
                "fine_kv_pool_mib": 0,
                "vmm_physical_pool_mib": 0,
                "cuda_nccl_reserve_mib": round(cuda_reserve_mib, 2),
                "pytorch_cap_mib": round(pt_cap_mib, 2),
                "allow_overflow": False,
            }
            self._memory_plan_dict = plan_dict
            self.memory_plan = HbmMemoryPlan(
                quota_constrained=True,
                quota_mib=quota_mib,
                cuda_nccl_reserve_mib=cuda_reserve_mib,
                pytorch_cap_mib=pt_cap_mib,
                pytorch_memory_fraction=pt_frac,
                allow_overflow=False,
                raw_plan=plan_dict,
            )
            return self.memory_plan, None

        self._memory_plan_dict = {}
        self.memory_plan = HbmMemoryPlan(quota_constrained=self._quota_constrained, quota_mib=quota_mib, raw_plan={})
        return self.memory_plan, None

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
            if bool(self.plan_spec.allow_vmm_overflow) and is_cuda:
                free_drv, total_drv = self.probe.mem_get_info()
                if raw_quota_mib is not None and float(raw_quota_mib) > 0.0:
                    cap_b = int(float(raw_quota_mib) * MIB)
                elif raw_frac is not None:
                    cap_b = int(total_drv * float(raw_frac))
                if cap_b is None:
                    reserve_b = min(1536 * MIB, int(total_drv) // 16) if int(total_drv) > 0 else (1536 * MIB)
                    extra_drv_free = max(0, int(free_drv) + self.unused_reserved_bytes() - reserve_b)
            vmm_avail = _compute_vmm_available_kv_bytes(
                self.vmm,
                has_pageable_experts=(self.pager is not None),
                for_dit=for_dit,
                extra_driver_free_bytes=extra_drv_free,
            )
            vmm_st = self.vmm.stats_dict()
            vmm_includes_overflow = callable(getattr(self.vmm, "kv_free_bytes", None)) or ("kv_free_bytes" in vmm_st)
            if bool(self.plan_spec.allow_vmm_overflow) and is_cuda:
                if cap_b is not None:
                    cur_used_b = int(self.probe.memory_reserved()) + int(self.vmm_physical_pool_mib() * MIB)
                    extra_b = max(0, cap_b - cur_used_b - 512 * MIB)
                    if vmm_includes_overflow:
                        in_pool = int(vmm_st.get("pool_free_bytes", 0)) + (
                            0 if for_dit else int(vmm_st.get("expert_unpinned_bytes", 0))
                        )
                        return min(vmm_avail, in_pool + extra_b)
                    return vmm_avail + extra_b
                if not vmm_includes_overflow:
                    return vmm_avail + extra_drv_free
            return vmm_avail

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
            res_b = int(self._compute_quota_reserve_mib(self.plan_spec, use_tripool_vmm=False) * MIB)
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
        evicted_total = freed_from_releases + spec_freed
        mode = "recompute" if self._kv_recompute_enabled() else "swap"

        with self._pin_lock:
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
                if (reclaim_delta_bytes is not None and evicted_total >= int(reclaim_delta_bytes)) or (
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
                if mode == "recompute":
                    self.kv_recompute_evictions += 1
                elif used_bundle:
                    self.kv_host_swap_outs += 1
                    self.kv_host_pinned_bytes += reclaimed_i

        if evicted_total > 0 and self.vmm is None and self.probe.is_cuda:
            self.release_torch_cache("evict_idle_kv_non_vmm")
        return evicted_total

    def ensure_expert_reload_headroom(
        self,
        *,
        exclude_ctx_ids: Iterable[str] = (),
        wait_for_pins_s: float = 0.0,
    ) -> int:
        """Reclaim & coalesce missing super-slots before expert reload under strict VMM quota.

        Uses monotonic `_pin_release_epoch` + `_pin_cv.wait(...)` to close the concurrent XFER-pin
        drop + re-pin race (`6b84344`) without busy-polling or blind `time.sleep()`.
        """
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
            with self._pin_lock:
                epoch_before = self._pin_release_epoch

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

            with self._pin_lock:
                if self._pin_release_epoch != epoch_before:
                    # A pin dropped during eviction or gc.collect() (even if another ctx re-pinned); retry immediately!
                    continue
                now_s = time.perf_counter()
                if now_s >= deadline_s:
                    break
                other_pinned = any(
                    cnt > 0 and cid not in excl_set for cid, cnt in self._active_pins.items()
                ) or any(cnt > 0 and cid not in excl_set for cid, cnt in self._direct_swapped_pins.items())
                if not other_pinned and not callable(self._release_drain_cb):
                    break
                rem = deadline_s - now_s
                self._pin_cv.wait(timeout=min(0.01, max(0.001, rem)))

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

        if (eff_free < needed or free_drv < min_raw_drv) and self._auto_idle_kv_swap_enabled():
            vmm_excess = max(
                0,
                int(self.vmm.stats_dict().get("pool_total_bytes", 0)) - int(round(float(self._vmm_initial_pool_mib) * MIB)),
            )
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
        is_1024 = int(height) >= 1024 or int(width) >= 1024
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
        vmm_free_before = int(self.vmm.stats_dict().get("pool_free_bytes", 0)) if self.vmm is not None else 0

        if exc is not None and exc.__traceback__ is not None:
            try:
                traceback.clear_frames(exc.__traceback__)
            except Exception:
                pass

        is_vmm_oom = isinstance(exc, VmmOutOfMemoryError)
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

            vmm_free_after = int(self.vmm.stats_dict().get("pool_free_bytes", 0)) if self.vmm is not None else 0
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
    # Scoped-VAE Gate (`VaeScopeGate`), Headroom, Decode Scope & OOM Recovery
    # ------------------------------------------------------------------
    def should_scope_vae(self, shape: VaeShapeInfo) -> bool:
        pol = self.vae_scope_policy
        if pol.force_always_scope:
            return True
        if self._arena2_40gb_scoped_vae or not self.probe.is_cuda or self._force_scoped_vae_once:
            return True
        eff_res = shape.effective_resolution if shape.effective_resolution is not None else int(self._active_vae_resolution or 512)
        eff_batch = max(1, int(shape.batch_size) if shape.batch_size is not None else int(self._active_vae_batch_size or 1))

        if self._quota_constrained:
            if eff_batch >= int(pol.quota_force_scope_batch_ge):
                return True
            pt_cap_mib = float(self._memory_plan_dict.get("pytorch_cap_mib") or 0.0)
            if pt_cap_mib <= 0.0:
                return True
            pt_cap_b = int(pt_cap_mib * MIB)
            if shape.is_decode:
                thresh_b = (int(pol.quota_decode_1024_mib) if eff_res >= 1024 else int(pol.quota_decode_small_mib)) * MIB
            else:
                thresh_b = (int(pol.quota_encode_1024_mib) if eff_res >= 1024 else int(pol.quota_encode_small_mib)) * MIB
            res_b = int(self.probe.memory_reserved())
            if (pt_cap_b - res_b) >= thresh_b:
                return False
            alloc_b = int(self.probe.memory_allocated())
            if (pt_cap_b - alloc_b) >= thresh_b:
                min_unused = int(pol.quota_defrag_min_unused_mib) * MIB
                if (res_b - alloc_b) >= min_unused:
                    self.release_torch_cache("should_scope_vae_quota_defrag", min_unused_bytes=min_unused)
                return (pt_cap_b - int(self.probe.memory_reserved())) < thresh_b
            return True

        if not shape.is_decode:
            thresh_b = int(pol.unconstrained_encode_mib) * MIB
        elif eff_batch >= 2:
            thresh_b = int(pol.unconstrained_decode_b2_mib) * MIB
        elif eff_res >= 1024:
            thresh_b = int(pol.unconstrained_decode_1024_mib) * MIB
        else:
            thresh_b = int(pol.unconstrained_decode_small_mib) * MIB
        free_d = int(self.probe.mem_get_info()[0])
        return (free_d + self.unused_reserved_bytes()) < thresh_b

    def ensure_scoped_vae_headroom(
        self,
        vae_need_bytes: int,
        *,
        is_decode: bool,
        exclude_ctx_ids: Iterable[str] = (),
        shape: VaeShapeInfo | None = None,
        growth_cap_bytes: int | None = None,
    ) -> int:
        eff_shape = shape if shape is not None else VaeShapeInfo(is_decode=bool(is_decode))
        if (
            self.vmm is None
            or self.pager is None
            or (not self.plan_spec.use_scoped_vae)
            or (not self._auto_idle_kv_swap_enabled())
            or (not self.should_scope_vae(eff_shape))
        ):
            return 0
        st = self.vmm.stats_dict()
        super_b = max(1, int(st.get("super_handle_bytes", int(self.plan_spec.super_handle_mib) * MIB)))
        min_gran = max(1, int(st.get("min_granularity_bytes", 2 * MIB)))
        max_p_b = int(getattr(self.vmm, "max_pool_bytes", 0) or 0)
        allow_ovf = bool(getattr(self.vmm, "allow_overflow", self.plan_spec.allow_vmm_overflow))
        drv_cap_b = growth_cap_bytes if growth_cap_bytes is not None else self._scoped_vae_growth_cap_bytes
        if allow_ovf and max_p_b > 0:
            grow_b = max(0, max_p_b - int(st.get("pool_total_bytes", 0)))
            if drv_cap_b is not None:
                grow_b = min(grow_b, max(0, int(drv_cap_b)))
        elif allow_ovf and drv_cap_b is not None:
            grow_b = max(0, int(drv_cap_b))
        else:
            grow_b = 0
        missing_exp = self.missing_expert_handles(st, super_b)
        if "super_pool_free_handles" in st and "fine_pool_free_pages" in st:
            free_slots = int(st.get("super_pool_free_handles", 0)) + int(st.get("fine_pool_free_pages", 0)) // max(
                1, super_b // min_gran
            )
        else:
            free_slots = int(st.get("pool_free_bytes", 0)) // super_b
        usable_free_b = max(0, free_slots + (grow_b // super_b) - missing_exp) * super_b
        need_b = ((max(0, int(vae_need_bytes)) + super_b - 1) // super_b) * super_b
        if usable_free_b >= need_b:
            return 0
        deficit_b = need_b - usable_free_b
        reclaimed = int(
            self.evict_idle_kv_to_host(
                self.available_kv_bytes(for_dit=True) + deficit_b,
                exclude_ctx_ids=exclude_ctx_ids,
                for_dit=True,
                reclaim_delta_bytes=deficit_b,
            )
        )
        self._flush_vmm_kv_swaps()
        return reclaimed

    def _compute_vmm_overflow_cap_bytes(
        self,
        vmm_stats: dict[str, Any],
        driver_free_bytes: int,
    ) -> int:
        """Compute current VMM free bytes plus bounded driver-backed overflow growth headroom."""
        vmm_free_b = int(vmm_stats.get("pool_free_bytes", 0))
        allow_ovf = bool(getattr(self.vmm, "allow_overflow", self.plan_spec.allow_vmm_overflow))
        if not allow_ovf:
            return vmm_free_b
        max_p_b = int(getattr(self.vmm, "max_pool_bytes", 0) or 0)
        drv_free_b = max(0, int(driver_free_bytes))
        if max_p_b > 0:
            grow_b = max(0, max_p_b - int(vmm_stats.get("pool_total_bytes", 0)))
            return vmm_free_b + min(grow_b, drv_free_b)
        return vmm_free_b + drv_free_b

    @contextmanager
    def vae_decode_scope(
        self,
        ctx_id: str,
        *,
        height: int,
        width: int,
        vae_batch_size: int = 1,
        use_idle_kv_swap: bool | None = None,
    ) -> Iterator["HbmBudgetCoordinator"]:
        """Prepare Scoped-VAE / native 40 GB `b=2` / driver headroom before VAE decode and restore flags cleanly.

        Never retains any decode output tensors.
        """
        pol = self.vae_scope_policy
        is_cuda = self.probe.is_cuda
        eff_bs = max(1, int(vae_batch_size))
        is_1024_img = int(height) >= 1024 or int(width) >= 1024
        eff_swap = self._auto_idle_kv_swap_enabled() if use_idle_kv_swap is None else bool(use_idle_kv_swap)

        prev_force = self._force_scoped_vae_once
        prev_res = self._active_vae_resolution
        prev_bs = self._active_vae_batch_size
        self._active_vae_resolution = max(int(height), int(width))
        self._active_vae_batch_size = eff_bs
        try:
            if self.vmm is not None and is_cuda and (is_1024_img or eff_bs >= 2):
                is_quota = self._quota_constrained
                b2_native_40gb_scope = False
                if (not is_quota) and eff_bs >= 2 and self.plan_spec.use_scoped_vae and self.pager is not None:
                    free_d_b2 = int(self.probe.mem_get_info()[0])
                    eff_pt_b2 = free_d_b2 + self.unused_reserved_bytes()
                    b2_pt_thresh = (
                        int(pol.b2_pt_thresh_1024_mib) if is_1024_img else int(pol.b2_pt_thresh_small_mib)
                    ) * MIB
                    if eff_pt_b2 < b2_pt_thresh:
                        b2_native_40gb_scope = True
                    else:
                        b2_native_40gb_scope = self.should_scope_vae(
                            VaeShapeInfo(is_decode=True, height=int(height), width=int(width), batch_size=eff_bs)
                        )
                use_arena2_direct = bool(
                    self.plan_spec.use_scoped_vae
                    and (is_quota or self._arena2_40gb_scoped_vae or b2_native_40gb_scope)
                )
                if use_arena2_direct:
                    if b2_native_40gb_scope:
                        self._force_scoped_vae_once = True
                    if b2_native_40gb_scope and (not is_quota) and (not self._arena2_40gb_scoped_vae):
                        arena2_need_b = (
                            int(pol.b2_arena2_need_1024_mib) if is_1024_img else int(pol.b2_arena2_need_small_mib)
                        ) * MIB
                        st_b2 = self.vmm.stats_dict()
                        drv_free_b2 = int(self.probe.mem_get_info()[0])
                        avail_b2 = self._compute_vmm_overflow_cap_bytes(st_b2, drv_free_b2)
                        if (
                            getattr(self.pager, "mirror", None) is None
                            and avail_b2 < arena2_need_b
                            and callable(getattr(self.pager, "materialize_host_mirror_from_vmm", None))
                        ):
                            self.pager.materialize_host_mirror_from_vmm()
                            st_b2 = self.vmm.stats_dict()
                        evictable_exp_b = (
                            int(st_b2.get("expert_unpinned_bytes", 0))
                            if getattr(self.pager, "mirror", None) is not None
                            else 0
                        )
                        if (avail_b2 + evictable_exp_b) < arena2_need_b:
                            self.ensure_scoped_vae_headroom(
                                max(0, arena2_need_b - evictable_exp_b),
                                is_decode=True,
                                exclude_ctx_ids=(ctx_id,),
                            )
                    else:
                        self.ensure_scoped_vae_headroom(
                            int(pol.direct_decode_need_mib) * MIB,
                            is_decode=True,
                            exclude_ctx_ids=(ctx_id,),
                        )
                    if is_quota:
                        self.defrag_pytorch_for_quota(unused_thresh_bytes=256 * MIB)
                    else:
                        free_drv_a2 = int(self.probe.mem_get_info()[0])
                        unused_pt_a2 = self.unused_reserved_bytes()
                        if (free_drv_a2 < 256 * MIB or (free_drv_a2 + unused_pt_a2) < 512 * MIB) and unused_pt_a2 >= 384 * MIB:
                            self.release_torch_cache("vae_decode_arena2_defrag", min_unused_bytes=384 * MIB)
                else:
                    is_elastic_unconstrained = (not is_quota) and (
                        self.plan_spec.kv_vmm_only or (self.pager is not None)
                    )
                    if eff_bs >= 2:
                        need_drv = (
                            int(pol.b2_pt_thresh_1024_mib) if is_1024_img else int(pol.b2_pt_thresh_small_mib)
                        ) * MIB
                    else:
                        need_drv = (
                            (6144 * MIB)
                            if (self.pager is not None and is_elastic_unconstrained)
                            else ((5632 * MIB) if is_elastic_unconstrained else (5120 * MIB))
                        )
                    self.ensure_driver_headroom(need_drv, exclude_ctx_ids=(ctx_id,))
                    if is_elastic_unconstrained:
                        free_drv_now = int(self.probe.mem_get_info()[0])
                        unused_pt_now = self.unused_reserved_bytes()
                        if (need_drv - (free_drv_now + unused_pt_now)) >= 256 * MIB or free_drv_now < 256 * MIB:
                            self.release_vmm_overflow_to_driver(max(0, need_drv - free_drv_now))
                    free_drv_post = int(self.probe.mem_get_info()[0])
                    unused_pt_post = self.unused_reserved_bytes()
                    if (
                        (need_drv - (free_drv_post + unused_pt_post)) >= 256 * MIB or free_drv_post < 256 * MIB
                    ) and unused_pt_post >= 384 * MIB:
                        self.release_torch_cache("vae_decode_unscoped_defrag", min_unused_bytes=384 * MIB)

                    if (
                        self.plan_spec.use_scoped_vae
                        and self.pager is not None
                        and getattr(self.pager, "mirror", None) is None
                        and self.should_scope_vae(
                            VaeShapeInfo(is_decode=True, height=int(height), width=int(width), batch_size=eff_bs)
                        )
                    ):
                        lazy_1024_need_b = int(pol.lazy_1024_need_mib) * MIB
                        st_lazy = self.vmm.stats_dict()
                        drv_free_b = int(self.probe.mem_get_info()[0])
                        avail_vmm_drv_b = self._compute_vmm_overflow_cap_bytes(st_lazy, drv_free_b)
                        if avail_vmm_drv_b < lazy_1024_need_b:
                            self.ensure_scoped_vae_headroom(
                                lazy_1024_need_b,
                                is_decode=True,
                                exclude_ctx_ids=(ctx_id,),
                                growth_cap_bytes=drv_free_b,
                            )
            elif self.vmm is None and is_cuda and eff_swap and eff_bs >= 2:
                need_non_vmm = (
                    int(pol.b2_pt_thresh_1024_mib) if is_1024_img else int(pol.b2_pt_thresh_small_mib)
                ) * MIB
                eff_non_vmm = int(self.probe.mem_get_info()[0]) + self.unused_reserved_bytes()
                if eff_non_vmm < need_non_vmm:
                    rem_non_vmm = need_non_vmm - eff_non_vmm
                    if (
                        self.evict_idle_kv_to_host(
                            self.available_kv_bytes(for_dit=False) + rem_non_vmm,
                            exclude_ctx_ids=(ctx_id,),
                            for_dit=False,
                        )
                        > 0
                    ):
                        self.release_torch_cache("vae_decode_non_vmm_b2")
            yield self
        finally:
            self._force_scoped_vae_once = prev_force
            self._active_vae_resolution = prev_res
            self._active_vae_batch_size = prev_bs

    def handle_vae_decode_oom(
        self,
        ctx_id: str,
        exc: BaseException,
        *,
        vae_batch_size: int = 1,
        use_idle_kv_swap: bool | None = None,
    ) -> bool:
        if exc.__traceback__ is not None:
            try:
                traceback.clear_frames(exc.__traceback__)
            except Exception:
                pass
        gc.collect()
        self.drain_pending_releases()
        eff_bs = max(1, int(vae_batch_size))
        if (
            (self._quota_constrained or eff_bs >= 2)
            and self.plan_spec.use_scoped_vae
            and self.vmm is not None
            and self.pager is not None
            and not self._force_scoped_vae_once
        ):
            self._force_scoped_vae_once = True
            if self.probe.is_cuda:
                self.release_torch_cache(
                    "vae_decode_oom_promote",
                    min_unused_bytes=128 * MIB,
                    allow_inside_pool=True,
                )
            if self._quota_constrained:
                self.ensure_scoped_vae_headroom(
                    int(self.vae_scope_policy.oom_retry_quota_need_mib) * MIB,
                    is_decode=True,
                    exclude_ctx_ids=(ctx_id,),
                )
            elif getattr(self.pager, "mirror", None) is None and callable(
                getattr(self.pager, "materialize_host_mirror_from_vmm", None)
            ):
                self.pager.materialize_host_mirror_from_vmm()
            return True
        return self.reclaim_for_oom(
            exclude_ctx_ids=(ctx_id,),
            exc=exc,
            allow_kv_swap=use_idle_kv_swap,
        )


__all__ = [
    "AllocatorScopeCollisionError",
    "AllocatorScopeController",
    "BudgetPlanSpec",
    "EvictableStoreAdapter",
    "HbmBudgetCoordinator",
    "HbmMemoryPlan",
    "VaeScopeGate",
    "VaeScopePolicy",
    "VaeShapeInfo",
]
