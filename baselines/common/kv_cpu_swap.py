"""Pure PyTorch pinned-CPU KV swap manager for `Mono-KVSwap` and `Static-Fis.+Swap`.

Strictly PyTorch-native (`tensor.to("cpu", non_blocking=True)` + `torch.cuda.empty_cache()`):
ZERO `cuMemMap`, ZERO CUDA VMM, ZERO Crossfade `TriPoolVmm`.
"""

from __future__ import annotations

import gc
import threading
import time
from typing import Any

from .vanilla_models import MIB, VanillaSessionCtx, naive_cache_bytes


class CpuKvSwapManager:
    """Manages pure PyTorch GPU <-> pinned-CPU KV offloading for stock `NaiveCache` sessions."""

    def __init__(
        self,
        *,
        device: Any,
        enabled: bool = True,
        watermark_free_mib: float = 4096.0,
    ) -> None:
        self.device = device
        self.enabled = bool(enabled)
        self.watermark_free_bytes = int(max(0.0, float(watermark_free_mib)) * MIB)
        self._lock = threading.RLock()
        self._sessions: dict[str, VanillaSessionCtx] = {}
        self._pinned: set[str] = set()
        self._swapped: dict[str, tuple[dict[int, Any], dict[int, Any]]] = {}
        self._last_used: dict[str, float] = {}
        self.swap_out_count = 0
        self.swap_in_count = 0
        self.swapped_bytes_total = 0

    def register(self, ctx_id: str, ctx: VanillaSessionCtx) -> None:
        with self._lock:
            self._sessions[ctx_id] = ctx
            self._last_used[ctx_id] = time.monotonic()

    def unregister(self, ctx_id: str) -> None:
        with self._lock:
            self._sessions.pop(ctx_id, None)
            self._pinned.discard(ctx_id)
            self._swapped.pop(ctx_id, None)
            self._last_used.pop(ctx_id, None)

    def pin(self, ctx_id: str) -> None:
        with self._lock:
            self._pinned.add(ctx_id)
            self._last_used[ctx_id] = time.monotonic()

    def unpin(self, ctx_id: str) -> None:
        with self._lock:
            self._pinned.discard(ctx_id)
            self._last_used[ctx_id] = time.monotonic()

    def is_swapped(self, ctx_id: str) -> bool:
        with self._lock:
            return ctx_id in self._swapped

    def swap_out(self, ctx_id: str) -> int:
        """Offload `ctx_id`'s `NaiveCache` GPU tensors to pinned CPU RAM and flush PyTorch cache."""
        if not self.enabled:
            return 0
        with self._lock:
            if ctx_id in self._swapped or ctx_id in self._pinned:
                return 0
            ctx = self._sessions.get(ctx_id)
            if ctx is None or ctx.past_key_values is None:
                return 0

        cache = ctx.past_key_values
        kc, vc = getattr(cache, "key_cache", None), getattr(cache, "value_cache", None)
        if kc is None or vc is None:
            return 0

        try:
            import torch
        except ImportError:
            return 0

        use_pin = bool(torch.cuda.is_available() and getattr(self.device, "type", "") == "cuda")
        cpu_k: dict[int, Any] = {}
        cpu_v: dict[int, Any] = {}
        freed = 0

        indices = list(kc.keys()) if isinstance(kc, dict) else list(range(len(kc)))
        for lidx in indices:
            kt = kc[lidx]
            vt = vc[lidx]
            if kt is not None and torch.is_tensor(kt):
                freed += int(kt.numel()) * int(kt.element_size())
                if use_pin and kt.is_cuda:
                    host_k = torch.empty(kt.shape, dtype=kt.dtype, device="cpu", pin_memory=True)
                    host_k.copy_(kt, non_blocking=True)
                    cpu_k[lidx] = host_k
                else:
                    cpu_k[lidx] = kt.detach().cpu()
                kc[lidx] = None
            if vt is not None and torch.is_tensor(vt):
                freed += int(vt.numel()) * int(vt.element_size())
                if use_pin and vt.is_cuda:
                    host_v = torch.empty(vt.shape, dtype=vt.dtype, device="cpu", pin_memory=True)
                    host_v.copy_(vt, non_blocking=True)
                    cpu_v[lidx] = host_v
                else:
                    cpu_v[lidx] = vt.detach().cpu()
                vc[lidx] = None

        if freed == 0:
            return 0

        if use_pin:
            torch.cuda.current_stream(self.device).synchronize()
            torch.cuda.empty_cache()

        with self._lock:
            self._swapped[ctx_id] = (cpu_k, cpu_v)
            self.swap_out_count += 1
            self.swapped_bytes_total += freed
        return freed

    def swap_in(self, ctx_id: str) -> int:
        """Restore `ctx_id`'s offloaded CPU KV tensors back onto GPU HBM."""
        with self._lock:
            entry = self._swapped.pop(ctx_id, None)
            ctx = self._sessions.get(ctx_id)
        if entry is None or ctx is None or ctx.past_key_values is None:
            return 0

        cpu_k, cpu_v = entry
        cache = ctx.past_key_values
        kc, vc = cache.key_cache, cache.value_cache
        try:
            import torch
        except ImportError:
            return 0

        is_cuda = bool(torch.cuda.is_available() and getattr(self.device, "type", "") == "cuda")
        restored = 0
        for lidx, kt in cpu_k.items():
            kc[lidx] = kt.to(self.device, non_blocking=is_cuda)
            restored += int(kt.numel()) * int(kt.element_size())
        for lidx, vt in cpu_v.items():
            vc[lidx] = vt.to(self.device, non_blocking=is_cuda)
            restored += int(vt.numel()) * int(vt.element_size())
        if is_cuda:
            torch.cuda.current_stream(self.device).synchronize()
        with self._lock:
            self.swap_in_count += 1
        return restored

    def reclaim_lru(self, needed_bytes: int, *, exclude_ctx_id: str = "") -> int:
        """Evict oldest unpinned idle sessions to CPU RAM until `needed_bytes` is reclaimed."""
        if not self.enabled:
            return 0
        with self._lock:
            cands = sorted(
                (
                    (self._last_used.get(cid, 0.0), cid)
                    for cid in self._sessions
                    if cid != exclude_ctx_id and cid not in self._pinned and cid not in self._swapped
                ),
                key=lambda x: x[0],
            )
        reclaimed = 0
        for _ts, cid in cands:
            if reclaimed >= needed_bytes:
                break
            reclaimed += self.swap_out(cid)
        if reclaimed > 0:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        return reclaimed

    def check_watermark_and_reclaim(self, *, exclude_ctx_id: str = "", quota_bytes: int = 0) -> int:
        """If live free GPU HBM drops below `watermark_free_bytes`, proactively swap oldest idle KV to CPU."""
        if not self.enabled or self.watermark_free_bytes <= 0:
            return 0
        try:
            import torch

            if not (torch.cuda.is_available() and getattr(self.device, "type", "") == "cuda"):
                return 0
            if quota_bytes > 0:
                used = int(torch.cuda.memory_allocated(self.device))
                free_b = max(0, quota_bytes - used)
            else:
                free_b, _ = torch.cuda.mem_get_info(self.device)
        except Exception:
            return 0
        if free_b >= self.watermark_free_bytes:
            return 0
        return self.reclaim_lru(self.watermark_free_bytes - free_b, exclude_ctx_id=exclude_ctx_id)

    def resident_kv_bytes(self) -> int:
        with self._lock:
            return sum(
                naive_cache_bytes(ctx.past_key_values)
                for cid, ctx in self._sessions.items()
                if cid not in self._swapped
            )
