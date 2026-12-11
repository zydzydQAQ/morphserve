"""Deep model-agnostic `HbmBudgetManager`: quota enforcement, allocator scope isolation, context pinning, LRU KV reclaim & Scoped-VAE."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, replace
import gc
import math
import threading
import time
from typing import Any, Iterator

from ..config import MIB, VmmConfig
from ..telemetry import is_oom_exception
from .vmm import ExpertPager, TriPoolVmm, VmmKvCache


class AllocatorScopeCollisionError(RuntimeError):
    """Raised when incompatible CUDA allocator pools (e.g. `tripool_arena2` vs `vllm_cumem`) nest."""


class AllocatorScopeController:
    """Thread-safe controller serializing CUDA allocator pools, ref-counted fraction lifts, and guarded cache flushes."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        simulated: bool = False,
        external_allocator_tag_fn: Callable[[], str | None] | None = None,
    ) -> None:
        self.device_index = int(device_index)
        self.simulated = bool(simulated)
        self._lock = threading.RLock()
        self._baseline_pt_fraction: float | None = None
        self._fraction_lift_depth: int = 0
        self._active_pool_stack: list[str] = []
        self._external_allocator_tag_fn = external_allocator_tag_fn
        self.empty_cache_calls: int = 0
        self.suppressed_empty_cache_calls: int = 0
        self.applied_fractions: list[float] = []

    @property
    def baseline_pt_fraction(self) -> float | None:
        with self._lock:
            return self._baseline_pt_fraction

    @property
    def active_pool_stack(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._active_pool_stack)

    def _cuda_ready(self) -> bool:
        if self.simulated:
            return False
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _apply_memory_fraction(self, fraction: float) -> None:
        frac = max(0.01, min(1.0, float(fraction)))
        self.applied_fractions.append(frac)
        if not self._cuda_ready():
            return
        import torch

        torch.cuda.set_per_process_memory_fraction(frac, device=self.device_index)

    def set_baseline_memory_fraction(self, fraction: float | None, *, apply_now: bool = True) -> None:
        with self._lock:
            self._baseline_pt_fraction = None if fraction is None else max(0.01, min(1.0, float(fraction)))
            if apply_now and self._baseline_pt_fraction is not None and self._fraction_lift_depth == 0:
                self._apply_memory_fraction(self._baseline_pt_fraction)

    def _effective_active_tags(self) -> set[str]:
        tags = set(self._active_pool_stack)
        if callable(self._external_allocator_tag_fn):
            ext = self._external_allocator_tag_fn()
            if ext:
                tags.add(str(ext))
        return tags

    def is_in_transient_scope(self) -> bool:
        with self._lock:
            return "tripool_arena2" in self._effective_active_tags()

    def is_vllm_cumem_active(self) -> bool:
        with self._lock:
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
        with self._lock:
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
                if prev_depth == 0 and self._baseline_pt_fraction is not None:
                    try:
                        self._apply_memory_fraction(1.0)
                    except BaseException:
                        self._fraction_lift_depth = prev_depth
                        self._active_pool_stack.pop()
                        raise
        try:
            yield self
        finally:
            with self._lock:
                if self._active_pool_stack and self._active_pool_stack[-1] == tag:
                    self._active_pool_stack.pop()
                elif tag in self._active_pool_stack:
                    self._active_pool_stack.remove(tag)
                if lifted:
                    self._fraction_lift_depth = max(0, self._fraction_lift_depth - 1)
                    if self._fraction_lift_depth == 0 and self._baseline_pt_fraction is not None:
                        self._apply_memory_fraction(self._baseline_pt_fraction)

    def release_torch_cache(self, *, allow_inside_pool: bool = False) -> None:
        with self._lock:
            active = self._effective_active_tags()
            if not allow_inside_pool and ("tripool_arena2" in active or "vllm_cumem" in active):
                self.suppressed_empty_cache_calls += 1
                return
            self.empty_cache_calls += 1
        if not self._cuda_ready():
            return
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


@dataclass(frozen=True)
class VaeScopePolicy:
    """Declarative policy selecting when VAE encode/decode executes inside Arena-2 `MemPool`."""

    force_always_scope: bool = True

    def should_scope(self, *, is_decode: bool, height: int, width: int, quota_constrained: bool) -> bool:
        del is_decode, height, width
        return self.force_always_scope or quota_constrained


@dataclass(frozen=True)
class ModelMemoryProfile:
    """Declarative model-specific memory metadata consumed by `HbmBudgetManager`.

    `cuda_nccl_reserve_mib == 0.0` (default) auto-measures live CUDA/NCCL/cuBLAS driver bytes
    after warmup via `HbmBudgetManager.calibrate_driver_reserve()`.
    """

    model_family: str
    cuda_nccl_reserve_mib: float = 0.0
    default_ar_demand_bytes: int = 2 * MIB
    vae_scope_policy: VaeScopePolicy = VaeScopePolicy()
    clone_output_fn: Callable[[Any], Any] | None = None


def resolve_vmm_pool_sizes(
    vmm_cfg: VmmConfig,
    *,
    total_mirror_bytes: int = 0,
    default_ar_demand_bytes: int = 2 * MIB,
) -> VmmConfig:
    """Resolve `super_pool_mib == 0` / `fine_kv_pool_mib == 0` from model structural metadata."""
    if not vmm_cfg.use_vmm:
        return vmm_cfg
    super_mib = int(vmm_cfg.super_pool_mib)
    fine_mib = int(vmm_cfg.fine_kv_pool_mib)
    if super_mib <= 0:
        unit_mib = max(2, int(vmm_cfg.super_handle_mib))
        mirror_b = max(0, int(total_mirror_bytes)) if vmm_cfg.use_expert_pager else 0
        if mirror_b > 0:
            super_mib = max(unit_mib, int(math.ceil(mirror_b / float(unit_mib * MIB))) * unit_mib)
        else:
            super_mib = unit_mib
    if fine_mib <= 0:
        demand_b = max(2 * MIB, int(default_ar_demand_bytes))
        fine_mib = max(2, int(math.ceil(demand_b / float(2 * MIB))) * 2)
    if super_mib == vmm_cfg.super_pool_mib and fine_mib == vmm_cfg.fine_kv_pool_mib:
        return vmm_cfg
    return replace(vmm_cfg, super_pool_mib=super_mib, fine_kv_pool_mib=fine_mib)


def _default_clone_output(obj: Any) -> Any:
    """Clone tensors out of Arena-2 transient memory before physical unmap."""
    try:
        import torch
    except ImportError:
        return obj
    if torch.is_tensor(obj):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_default_clone_output(x) for x in obj)
    if isinstance(obj, list):
        return [_default_clone_output(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _default_clone_output(v) for k, v in obj.items()}
    return obj


def compute_vmm_max_pool_bytes(
    vmm_cfg: VmmConfig,
    profile: ModelMemoryProfile,
    *,
    device_index: int = 0,
    simulated: bool = False,
    driver_reserve_mib: float | None = None,
) -> int:
    """Compute C++ `TriPoolVMM` max_pool_bytes cap from quota or live CUDA headroom (zero magic padding)."""
    if not vmm_cfg.use_vmm:
        return 0
    base_pool_mib = float(vmm_cfg.super_pool_mib + vmm_cfg.fine_kv_pool_mib)
    eff_reserve_mib = (
        float(driver_reserve_mib)
        if driver_reserve_mib is not None
        else float(profile.cuda_nccl_reserve_mib)
    )
    quota_mib = float(vmm_cfg.gpu_memory_quota_mib or 0.0)
    if quota_mib > 0.0:
        if not vmm_cfg.allow_overflow:
            return int(base_pool_mib * MIB)
        max_vmm_mib = max(base_pool_mib, quota_mib - eff_reserve_mib)
        return int(max_vmm_mib * MIB)
    if simulated:
        return 0
    if not vmm_cfg.allow_overflow:
        return int(base_pool_mib * MIB)
    # Unconstrained overflow is bounded directly by live `cuMemGetInfo` in `DriverFreeOverflowBytes()`.
    return 0


class HbmBudgetManager:
    """Single deep model-agnostic manager owning HBM quota, allocator scope, context pins, LRU KV swap, and Scoped-VAE."""

    def __init__(
        self,
        vmm_cfg: VmmConfig,
        profile: ModelMemoryProfile,
        *,
        vmm: TriPoolVmm | None = None,
        pager: ExpertPager | None = None,
        device_index: int = 0,
        simulated: bool | None = None,
        total_device_bytes: int | None = None,
    ) -> None:
        self.vmm_cfg = vmm_cfg
        self.profile = profile
        self.vmm = vmm
        self.pager = pager
        self.device_index = int(device_index)
        self.is_simulated = bool(
            simulated if simulated is not None else (vmm.is_simulated if vmm is not None else (profile.model_family == "synthetic"))
        )
        self._total_device_bytes_override = int(total_device_bytes) if total_device_bytes is not None else None

        self._lock = threading.RLock()
        self._pin_cv = threading.Condition(self._lock)
        self._pin_counts: dict[str, int] = {}
        self._direct_swapped_pins: dict[str, int] = {}
        self._pin_release_epoch: int = 0
        self._caches: dict[str, VmmKvCache] = {}
        self._evict_cbs: dict[str, Callable[[], int]] = {}
        self._last_used_s: dict[str, float] = {}
        self.vae_scope_calls = 0
        self.kv_reclaims = 0

        self.allocator = AllocatorScopeController(device_index=self.device_index, simulated=self.is_simulated)
        if self.vmm is not None:
            self.vmm.set_allocator_controller(self.allocator)

        self.pt_quota_bytes: int = 0
        self.pt_quota_fraction: float | None = None
        self.measured_driver_reserve_bytes: int = 0
        self._configure_memory_quota()

    @property
    def effective_driver_reserve_mib(self) -> float:
        if float(self.profile.cuda_nccl_reserve_mib) > 0.0:
            return float(self.profile.cuda_nccl_reserve_mib)
        return float(self.measured_driver_reserve_bytes) / float(MIB)

    def calibrate_driver_reserve(self, *, observed_driver_bytes: int | None = None) -> float:
        """Measure live non-PyTorch, non-VMM CUDA/NCCL/cuBLAS driver bytes after warmup and re-apply caps."""
        if observed_driver_bytes is not None:
            measured_b = max(0, int(observed_driver_bytes))
        elif not self.is_simulated:
            measured_b = 0
            try:
                import torch

                if torch.cuda.is_available():
                    free_b, total_b = torch.cuda.mem_get_info(self.device_index)
                    pt_res = int(torch.cuda.memory_reserved(self.device_index))
                    vmm_pool = int(self.vmm.stats().pool_total_bytes) if self.vmm is not None else 0
                    measured_b = max(0, (int(total_b) - int(free_b)) - pt_res - vmm_pool)
            except Exception:
                measured_b = 0
        else:
            measured_b = 0

        self.measured_driver_reserve_bytes = measured_b
        self._configure_memory_quota()
        if self.vmm is not None and self.vmm_cfg.use_vmm:
            new_max = compute_vmm_max_pool_bytes(
                self.vmm_cfg,
                self.profile,
                device_index=self.device_index,
                simulated=self.is_simulated,
                driver_reserve_mib=self.effective_driver_reserve_mib,
            )
            self.vmm.set_max_pool_bytes(new_max)
        return self.effective_driver_reserve_mib

    def _detect_total_device_bytes(self) -> int:
        if self._total_device_bytes_override is not None and self._total_device_bytes_override > 0:
            return self._total_device_bytes_override
        if not self.is_simulated:
            try:
                import torch

                if torch.cuda.is_available():
                    props = torch.cuda.get_device_properties(self.device_index)
                    return int(props.total_memory)
            except Exception:
                pass
        return 40 * 1024 * MIB

    def _configure_memory_quota(self) -> None:
        summary = self.compute_quota_summary()
        pt_cap_mib = float(summary["pt_cap_mib"])
        if summary["quota_mib"] > 0.0 and pt_cap_mib > 0.0:
            self.pt_quota_bytes = int(pt_cap_mib * MIB)
            total_b = max(self.pt_quota_bytes, self._detect_total_device_bytes())
            frac = max(0.05, min(1.0, float(self.pt_quota_bytes) / float(total_b)))
            self.pt_quota_fraction = frac
            self.allocator.set_baseline_memory_fraction(frac, apply_now=(not self.is_simulated))

    @property
    def is_quota_constrained(self) -> bool:
        return (self.vmm_cfg.gpu_memory_quota_mib or 0.0) > 0.0 or (not self.vmm_cfg.allow_overflow)

    @property
    def pin_release_epoch(self) -> int:
        with self._lock:
            return self._pin_release_epoch

    def register_cache(
        self, ctx_id: str, cache: VmmKvCache, *, evict_cb: Callable[[], int] | None = None
    ) -> None:
        with self._lock:
            self._caches[ctx_id] = cache
            if evict_cb is not None:
                self._evict_cbs[ctx_id] = evict_cb
            else:
                self._evict_cbs.pop(ctx_id, None)
            self._last_used_s[ctx_id] = time.monotonic()
            cache._reclaim_cb = lambda need, _cid=ctx_id: self.reclaim_headroom(need, exclude_ctx_ids=(_cid,))

    def unregister_cache(self, ctx_id: str) -> None:
        with self._lock:
            self._caches.pop(ctx_id, None)
            self._evict_cbs.pop(ctx_id, None)
            self._last_used_s.pop(ctx_id, None)
            had = self._pin_counts.pop(ctx_id, 0) + self._direct_swapped_pins.pop(ctx_id, 0)
            if had > 0:
                self._pin_release_epoch += 1
                self._pin_cv.notify_all()

    def touch(self, ctx_id: str) -> None:
        with self._lock:
            self._last_used_s[ctx_id] = time.monotonic()

    def is_pinned(self, ctx_id: str) -> bool:
        with self._lock:
            return self._pin_counts.get(ctx_id, 0) > 0 or self._direct_swapped_pins.get(ctx_id, 0) > 0

    def is_direct_swapped_pinned(self, ctx_id: str) -> bool:
        with self._lock:
            return self._direct_swapped_pins.get(ctx_id, 0) > 0

    def pin_acquire(self, ctx_id: str, *, direct_swapped: bool = False) -> None:
        with self._lock:
            self._pin_counts[ctx_id] = self._pin_counts.get(ctx_id, 0) + 1
            if direct_swapped:
                self._direct_swapped_pins[ctx_id] = self._direct_swapped_pins.get(ctx_id, 0) + 1
            self._last_used_s[ctx_id] = time.monotonic()
            cache = self._caches.get(ctx_id)
            if cache is not None:
                if direct_swapped and hasattr(cache, "pin_without_swap_in"):
                    cache.pin_without_swap_in(True)
                else:
                    cache.set_pinned(True)

    def pin_release(self, ctx_id: str, *, direct_swapped: bool = False) -> None:
        with self._lock:
            if direct_swapped:
                d_rem = max(0, self._direct_swapped_pins.get(ctx_id, 1) - 1)
                if d_rem == 0:
                    self._direct_swapped_pins.pop(ctx_id, None)
                else:
                    self._direct_swapped_pins[ctx_id] = d_rem
            rem = max(0, self._pin_counts.get(ctx_id, 1) - 1)
            if rem == 0:
                self._pin_counts.pop(ctx_id, None)
                cache = self._caches.get(ctx_id)
                if cache is not None:
                    cache.set_pinned(False)
                self._pin_release_epoch += 1
                self._pin_cv.notify_all()
            else:
                self._pin_counts[ctx_id] = rem

    @contextmanager
    def pin_context(self, ctx_id: str, *, direct_swapped: bool = False) -> Iterator[None]:
        """Refcounted pin protecting `ctx_id` from LRU KV eviction during active compute or transfer."""
        self.pin_acquire(ctx_id, direct_swapped=direct_swapped)
        try:
            yield
        finally:
            self.pin_release(ctx_id, direct_swapped=direct_swapped)

    def wait_for_pin_release(
        self,
        *,
        epoch_before: int,
        deadline_s: float,
        exclude_ctx_ids: Iterable[str] = (),
        max_wait_s: float = 0.01,
    ) -> bool:
        """Wait for a concurrent pin release or epoch advance; returns True if caller should retry reclaim."""
        excl = set(exclude_ctx_ids)
        with self._lock:
            if self._pin_release_epoch != int(epoch_before):
                return True
            now_s = time.perf_counter()
            if now_s >= float(deadline_s):
                return False
            other_pinned = any(cnt > 0 and cid not in excl for cid, cnt in self._pin_counts.items())
            if not other_pinned:
                return False
            self._pin_cv.wait(timeout=min(float(max_wait_s), max(0.001, float(deadline_s) - now_s)))
            return True

    def available_kv_bytes(self, *, for_dit: bool = False) -> int:
        if self.vmm is not None:
            return self.vmm.kv_free_bytes(for_dit=for_dit)
        return self.vmm_cfg.fine_kv_pool_mib * MIB

    def available_pt_bytes(self) -> int:
        """Report live PyTorch allocator headroom bytes distinct from VMM Arena-1 KV free bytes."""
        if not self.is_simulated:
            try:
                import torch

                if torch.cuda.is_available():
                    alloc_b = int(torch.cuda.memory_allocated(self.device_index))
                    if self.pt_quota_bytes > 0:
                        return max(0, self.pt_quota_bytes - alloc_b)
                    free_b, _total_b = torch.cuda.mem_get_info(self.device_index)
                    res_b = int(torch.cuda.memory_reserved(self.device_index))
                    return max(0, int(free_b) + max(0, res_b - alloc_b))
            except Exception:
                pass
        if self.pt_quota_bytes > 0:
            return self.pt_quota_bytes
        return self.available_kv_bytes(for_dit=False)

    def reclaim_headroom(
        self, needed_bytes: int | None = None, *, exclude_ctx_ids: Iterable[str] = ()
    ) -> int:
        """Reclaim HBM via (1) unpinned LRU KV swap/drop, (2) VMM overflow release, (3) PyTorch cache flush.

        Pass `needed_bytes=None` (or `< 0`) on unknown-size OOM retries to reclaim all unpinned KV and free overflow.
        """
        reclaim_all = needed_bytes is None or int(needed_bytes) < 0
        target_b = 0 if reclaim_all else max(0, int(needed_bytes))
        excluded = set(exclude_ctx_ids)
        reclaimed = 0
        with self._lock:
            cands = sorted(
                (
                    (self._last_used_s.get(cid, 0.0), cid, cache)
                    for cid, cache in self._caches.items()
                    if cid not in excluded
                    and self._pin_counts.get(cid, 0) == 0
                    and self._direct_swapped_pins.get(cid, 0) == 0
                    and not cache.is_swapped
                ),
                key=lambda x: x[0],
            )
        for _ts, cid, cache in cands:
            if not reclaim_all and reclaimed >= target_b:
                break
            with self._lock:
                evict_cb = self._evict_cbs.get(cid)
            if evict_cb is not None:
                freed = int(evict_cb())
            elif self.vmm_cfg.kv_eviction_mode == "recompute":
                freed = cache.logical_bytes()
                cache.truncate(0)
            else:
                freed = cache.swap_out()
            if freed > 0:
                reclaimed += freed
                self.kv_reclaims += 1

        if (
            (reclaim_all or reclaimed < target_b)
            and self.pager is not None
            and getattr(self.pager, "_lazy_pinned_no_mirror", False)
        ):
            try:
                self.pager.materialize_host_mirror_from_vmm()
            except Exception:
                pass
        if self.vmm is not None:
            reclaimed += self.vmm.release_free_overflow(None if reclaim_all else target_b)
        self.flush_torch_cache()
        return reclaimed

    def flush_torch_cache(self, *, allow_inside_pool: bool = False) -> None:
        self.allocator.release_torch_cache(allow_inside_pool=allow_inside_pool)

    def scoped_vae_call(
        self,
        fn: Callable[..., Any],
        *args: Any,
        is_decode: bool = True,
        height: int = 512,
        width: int = 512,
        **kwargs: Any,
    ) -> Any:
        """Execute VAE encode/decode inside TriPool-VMM Arena 2, cloning outputs and unmapping cleanly."""
        should_scope = (
            self.vmm is not None
            and self.vmm_cfg.use_scoped_vae
            and self.profile.vae_scope_policy.should_scope(
                is_decode=is_decode, height=height, width=width, quota_constrained=self.is_quota_constrained
            )
        )
        if not should_scope:
            return fn(*args, **kwargs)

        assert self.vmm is not None
        self.vae_scope_calls += 1
        cloner = self.profile.clone_output_fn or _default_clone_output

        def _invoke() -> Any:
            assert self.vmm is not None
            if hasattr(self.vmm, "run_in_transient_scope"):
                return self.vmm.run_in_transient_scope(fn, *args, clone_fn=cloner, **kwargs)
            with self.vmm.transient_scope():
                raw_out = fn(*args, **kwargs)
                cloned = cloner(raw_out)
                del raw_out
                gc.collect()
                return cloned

        for attempt in range(2):
            try:
                return _invoke()
            except Exception as exc:
                if not is_oom_exception(exc) or attempt == 1:
                    raise
                if self.pager is not None and getattr(self.pager, "_lazy_pinned_no_mirror", False):
                    self.pager.materialize_host_mirror_from_vmm()
                self.reclaim_headroom(None)
        raise RuntimeError("scoped_vae_call unreachable")

    def compute_quota_summary(self) -> dict[str, float]:
        quota_mib = float(self.vmm_cfg.gpu_memory_quota_mib or 0.0)
        vmm_mib = float(self.vmm_cfg.super_pool_mib + self.vmm_cfg.fine_kv_pool_mib) if self.vmm_cfg.use_vmm else 0.0
        reserve_mib = self.effective_driver_reserve_mib
        pt_cap = max(0.0, quota_mib - vmm_mib - reserve_mib) if quota_mib > 0.0 else 0.0
        return {
            "quota_mib": quota_mib,
            "vmm_pool_mib": vmm_mib,
            "reserve_mib": round(reserve_mib, 2),
            "pt_cap_mib": round(pt_cap, 2),
        }
