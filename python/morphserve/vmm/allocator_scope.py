"""Layer-4 CUDA allocator pool isolation, ref-counted fraction lifting, and guarded cache flushing."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Callable, Iterator

from .device_probe import CudaGpuDeviceProbe, GpuDeviceProbe


class AllocatorScopeCollisionError(RuntimeError):
    """Raised when incompatible CUDA allocator pools (e.g. `tripool_arena2` vs `vllm_cumem`) nest."""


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
            if (
                apply_now
                and self._baseline_pt_fraction is not None
                and self._fraction_lift_depth == 0
                and self._probe.is_cuda
            ):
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


__all__ = [
    "AllocatorScopeCollisionError",
    "AllocatorScopeController",
]
