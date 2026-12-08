"""Deep model-agnostic `HbmBudgetManager`: quota planning, context pinning, LRU KV reclaim & Scoped-VAE."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import threading
import time
from typing import Any, Iterator

from ..config import MIB, VmmConfig
from .vmm import ExpertPager, TriPoolVmm, VmmKvCache


@dataclass(frozen=True)
class VaeScopePolicy:
    """Declarative policy selecting when VAE encode/decode executes inside Arena-2 `MemPool`."""

    force_always_scope: bool = False
    min_decode_pixels: int = 1024 * 1024  # 1024x1024+ triggers Arena-2 on unconstrained 40 GB

    def should_scope(self, *, is_decode: bool, height: int, width: int, quota_constrained: bool) -> bool:
        if self.force_always_scope or quota_constrained:
            return True
        return is_decode and (int(height) * int(width) >= self.min_decode_pixels)


@dataclass(frozen=True)
class ModelMemoryProfile:
    """Declarative model-specific memory metadata consumed by `HbmBudgetManager`."""

    model_family: str
    cuda_nccl_reserve_mib: float = 1408.0
    default_ar_demand_bytes: int = 112 * MIB
    vae_scope_policy: VaeScopePolicy = VaeScopePolicy()
    clone_output_fn: Callable[[Any], Any] | None = None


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


class HbmBudgetManager:
    """Single deep model-agnostic manager owning HBM quota, context pins, LRU KV swap, and Scoped-VAE."""

    def __init__(
        self,
        vmm_cfg: VmmConfig,
        profile: ModelMemoryProfile,
        *,
        vmm: TriPoolVmm | None = None,
        pager: ExpertPager | None = None,
        device_index: int = 0,
    ) -> None:
        self.vmm_cfg = vmm_cfg
        self.profile = profile
        self.vmm = vmm
        self.pager = pager
        self.device_index = int(device_index)

        self._lock = threading.RLock()
        self._pin_counts: dict[str, int] = {}
        self._caches: dict[str, VmmKvCache] = {}
        self._last_used_s: dict[str, float] = {}
        self._in_transient_scope = False
        self.vae_scope_calls = 0
        self.kv_reclaims = 0

    @property
    def is_quota_constrained(self) -> bool:
        return (self.vmm_cfg.gpu_memory_quota_mib or 0.0) > 0.0 or (not self.vmm_cfg.allow_overflow)

    def register_cache(self, ctx_id: str, cache: VmmKvCache) -> None:
        with self._lock:
            self._caches[ctx_id] = cache
            self._last_used_s[ctx_id] = time.monotonic()

    def unregister_cache(self, ctx_id: str) -> None:
        with self._lock:
            self._caches.pop(ctx_id, None)
            self._last_used_s.pop(ctx_id, None)
            self._pin_counts.pop(ctx_id, None)

    def touch(self, ctx_id: str) -> None:
        with self._lock:
            self._last_used_s[ctx_id] = time.monotonic()

    def is_pinned(self, ctx_id: str) -> bool:
        with self._lock:
            return self._pin_counts.get(ctx_id, 0) > 0

    @contextmanager
    def pin_context(self, ctx_id: str) -> Iterator[None]:
        """Refcounted pin protecting `ctx_id` from LRU KV eviction during active compute or transfer."""
        with self._lock:
            self._pin_counts[ctx_id] = self._pin_counts.get(ctx_id, 0) + 1
            self._last_used_s[ctx_id] = time.monotonic()
            cache = self._caches.get(ctx_id)
            if cache is not None:
                cache.set_pinned(True)
        try:
            yield
        finally:
            with self._lock:
                rem = max(0, self._pin_counts.get(ctx_id, 1) - 1)
                if rem == 0:
                    self._pin_counts.pop(ctx_id, None)
                    cache = self._caches.get(ctx_id)
                    if cache is not None:
                        cache.set_pinned(False)
                else:
                    self._pin_counts[ctx_id] = rem

    def available_kv_bytes(self, *, for_dit: bool = False) -> int:
        if self.vmm is not None:
            return self.vmm.kv_free_bytes(for_dit=for_dit)
        return self.vmm_cfg.fine_kv_pool_mib * MIB

    def reclaim_headroom(self, needed_bytes: int, *, exclude_ctx_ids: Iterable[str] = ()) -> int:
        """Reclaim HBM via (1) unpinned LRU KV swap/drop, (2) VMM overflow release, (3) PyTorch cache flush."""
        excluded = set(exclude_ctx_ids)
        reclaimed = 0
        with self._lock:
            cands = sorted(
                (
                    (self._last_used_s.get(cid, 0.0), cid, cache)
                    for cid, cache in self._caches.items()
                    if cid not in excluded and self._pin_counts.get(cid, 0) == 0 and not cache.is_swapped
                ),
                key=lambda x: x[0],
            )
        for _ts, cid, cache in cands:
            if reclaimed >= needed_bytes:
                break
            if self.vmm_cfg.kv_eviction_mode == "swap":
                freed = cache.swap_out()
            else:
                freed = cache.logical_bytes()
                cache.truncate(0)
            if freed > 0:
                reclaimed += freed
                self.kv_reclaims += 1

        if self.vmm is not None and reclaimed < needed_bytes:
            reclaimed += self.vmm.release_free_overflow(needed_bytes - reclaimed)
        self.flush_torch_cache()
        return reclaimed

    def flush_torch_cache(self) -> None:
        if self._in_transient_scope:
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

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
        self._in_transient_scope = True
        try:
            with self.vmm.transient_scope():
                raw_out = fn(*args, **kwargs)
                cloned = cloner(raw_out)
                del raw_out
                gc.collect()
                return cloned
        finally:
            self._in_transient_scope = False

    def compute_quota_summary(self) -> dict[str, float]:
        quota_mib = float(self.vmm_cfg.gpu_memory_quota_mib or 0.0)
        vmm_mib = float(self.vmm_cfg.super_pool_mib + self.vmm_cfg.fine_kv_pool_mib) if self.vmm_cfg.use_vmm else 0.0
        pt_cap = max(0.0, quota_mib - vmm_mib - self.profile.cuda_nccl_reserve_mib) if quota_mib > 0.0 else 0.0
        return {
            "quota_mib": quota_mib,
            "vmm_pool_mib": vmm_mib,
            "reserve_mib": self.profile.cuda_nccl_reserve_mib,
            "pt_cap_mib": round(pt_cap, 2),
        }
