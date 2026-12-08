"""Upstream `ovg-project/kvcached` 2 MiB CUDA VMM KV ballooning backend for Prism (Decision 4).

Calls unmodified vendored `kvcached.vmm_ops` (`third_party/kvcached/`) directly:
- `init_kvcached(dev_str, page_size=2*MIB, contiguous_layout=False, instance_name=...)`
- `create_kv_tensors(size=va_bytes, dtype_size=2, dev_str=..., num_layers=1, num_kv_buffers=1, unified_pool=True, page_size=2*MIB)`
- `map_to_kv_tensors_with_result(offsets, group_id=0)` (2 MiB `cuMemCreate` + `cuMemMap`)
- `unmap_from_kv_tensors(offsets, group_id=0)` (2 MiB `cuMemUnmap` + `cuMemRelease`)
- `set_instance_budget_limit` / `physical_budget_state` / `shutdown_kvcached`

ZERO Crossfade `TriPoolVmm`, `VmmKvCache`, or `ExpertPager` code is imported or shared.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import gc
import math
import os
from pathlib import Path
import sys
from typing import Any

MIB = 1024 * 1024
KVCACHED_PAGE_BYTES = 2 * MIB  # Upstream kvcached fixed 2 MiB CUDA VMM granularity.
_ALIGN_BYTES = 256


def _ensure_kvcached_on_path() -> None:
    env_p = os.environ.get("KVCACHED_REPO_DIR", "").strip()
    cands: list[Path] = []
    if env_p:
        cands.append(Path(env_p))
    repo_root = Path(__file__).resolve().parents[2]
    cands.append(repo_root / "third_party" / "kvcached")
    for p in cands:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


@dataclass
class _TensorSlotMeta:
    kind: str  # "k" | "v"
    layer: int
    byte_off: int
    num_bytes: int
    shape: tuple[int, ...]
    dtype_name: str


@dataclass
class _SessionSlab:
    ctx_id: str
    slot_idx: int
    start_page: int
    max_pages: int
    mapped_pages: int = 0
    used_bytes: int = 0
    tensors_meta: list[_TensorSlotMeta] = field(default_factory=list)
    cpu_backup: Any = None  # Pinned CPU uint8 tensor when ballooned out
    ballooned_out: bool = False
    pinned: bool = False


class KvcachedNaiveCache:
    """`NaiveCache`-compatible KV container backed by `KvcachedBalloonPool` 2 MiB VMM pages."""

    def __init__(self, num_layers: int, ctx_id: str, pool: "KvcachedBalloonPool") -> None:
        self.num_layers = int(num_layers)
        self.ctx_id = str(ctx_id)
        self.pool = pool
        self.key_cache: list[Any] = [None] * self.num_layers
        self.value_cache: list[Any] = [None] * self.num_layers
        self.key_values_lens: list[int] | None = None

    @staticmethod
    def merge(caches: Any) -> Any:
        return list(caches)

    @property
    def seq_lens(self) -> list[int]:
        k0 = self.key_cache[0] if self.key_cache else None
        if k0 is not None and hasattr(k0, "shape") and len(k0.shape) >= 1:
            return [int(k0.shape[0])]
        return [0]

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        import copy
        from ..common.vanilla_models import resolve_stock_naive_cache_cls

        cls = resolve_stock_naive_cache_cls()
        cloned = cls(self.num_layers)
        memo[id(self)] = cloned
        for lidx in range(self.num_layers):
            k = self.key_cache[lidx]
            v = self.value_cache[lidx]
            cloned.key_cache[lidx] = k.clone() if hasattr(k, "clone") else copy.deepcopy(k, memo)
            cloned.value_cache[lidx] = v.clone() if hasattr(v, "clone") else copy.deepcopy(v, memo)
        if hasattr(cloned, "key_values_lens"):
            cloned.key_values_lens = copy.deepcopy(self.key_values_lens, memo)
        return cloned

    def commit_to_vmm(self) -> int:
        """Pack live per-layer K/V tensors into `kvcached` 2 MiB VMM pages and free PyTorch copies."""
        return self.pool.commit_cache(self.ctx_id, self)

    def balloon_out(self) -> int:
        """Copy live bytes to host pinned RAM and unmap all 2 MiB CUDA VMM pages back to CUDA driver."""
        return self.pool.balloon_out(self.ctx_id, self)

    def balloon_in(self) -> int:
        """Map 2 MiB CUDA VMM pages via `kvcached` and restore live K/V views from host RAM."""
        return self.pool.balloon_in(self.ctx_id, self)

    def release(self) -> int:
        """Unmap and release all `kvcached` 2 MiB VMM pages owned by this session."""
        return self.pool.release_session(self.ctx_id, self)


class KvcachedBalloonPool:
    """Per-GPU 2 MiB VMM KV ballooning pool driven by real upstream `kvcached.vmm_ops`."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        rank: int = 0,
        max_va_gib: float = 16.0,
        slot_va_mib: int = 2048,
        budget_limit_mib: float | None = None,
        simulated: bool = False,
    ) -> None:
        self.device_index = int(device_index)
        self.rank = int(rank)
        self.page_bytes = KVCACHED_PAGE_BYTES
        self.slot_pages = max(1, int(math.ceil((int(slot_va_mib) * MIB) / self.page_bytes)))
        total_va_bytes = max(self.slot_pages * self.page_bytes, int(float(max_va_gib) * 1024 * MIB))
        self.num_slots = max(4, total_va_bytes // (self.slot_pages * self.page_bytes))
        self.total_pages = self.num_slots * self.slot_pages
        self.total_va_bytes = self.total_pages * self.page_bytes
        self.budget_limit_bytes = int(float(budget_limit_mib) * MIB) if (budget_limit_mib and budget_limit_mib > 0) else 0
        self.simulated = bool(simulated)

        self._vmm_ops: Any = None
        self._flat_u8: Any = None  # 1-D uint8 view over kvcached virtual tensor (or CPU sim buffer)
        self._sim_pages: dict[int, bytearray] = {}

        self._free_slots: list[int] = list(range(self.num_slots - 1, -1, -1))
        self._slabs: OrderedDict[str, _SessionSlab] = OrderedDict()
        self._caches: dict[str, KvcachedNaiveCache] = {}
        self._budget_rev = 0

        self.mapped_pages_current: int = 0
        self.mapped_pages_peak: int = 0
        self.map_ops_total: int = 0
        self.unmap_ops_total: int = 0
        self.balloon_out_count: int = 0
        self.balloon_in_count: int = 0
        self.evictions_pressure: int = 0

        if not self.simulated:
            self._init_real_kvcached()

    def _init_real_kvcached(self) -> None:
        _ensure_kvcached_on_path()
        import torch
        import kvcached.vmm_ops as vmm_ops  # type: ignore

        dev_str = f"cuda:{self.device_index}"
        os.environ.setdefault("KVCACHED_GPU_UTILIZATION", "0.95")

        instance_name = f"prism_r{self.rank}_p{os.getpid()}"
        vmm_ops.init_kvcached(
            dev_str=dev_str,
            page_size=self.page_bytes,
            contiguous_layout=False,
            instance_name=instance_name,
        )
        tensors = vmm_ops.create_kv_tensors(
            self.total_va_bytes,
            2,  # bf16 = 2 bytes
            dev_str,
            1,  # num_layers=1 -> exact 1:1 2 MiB page mapping per offset
            1,  # num_kv_buffers=1
            0,  # group_id=0
            True,  # unified_pool=True
            self.page_bytes,
        )
        if not tensors:
            raise RuntimeError("kvcached.vmm_ops.create_kv_tensors returned empty tensor list")
        self._vmm_ops = vmm_ops
        self._flat_u8 = tensors[0].view(torch.uint8).reshape(-1)
        if self.budget_limit_bytes > 0:
            self._budget_rev += 1
            vmm_ops.set_instance_budget_limit(self.budget_limit_bytes, self._budget_rev, 0)

    def _acquire_slot(self, slab: _SessionSlab) -> int:
        if slab.slot_idx >= 0:
            return slab.slot_idx
        if not self._free_slots:
            self._reclaim_lru_pages(1, exclude_ctx_id=slab.ctx_id)
        if not self._free_slots:
            # Fallback: detach any unpinned zero-page slab still holding a slot.
            for cid, other in list(self._slabs.items()):
                if cid == slab.ctx_id or other.pinned or other.slot_idx < 0:
                    continue
                if other.mapped_pages > 0:
                    self.balloon_out(cid)
                else:
                    self._free_slots.append(other.slot_idx)
                    other.slot_idx = -1
                    other.start_page = -1
                if self._free_slots:
                    break
        if not self._free_slots:
            raise RuntimeError(f"kvcached virtual slot table exhausted ({self.num_slots} resident slots)")
        slot_idx = self._free_slots.pop()
        slab.slot_idx = slot_idx
        slab.start_page = slot_idx * self.slot_pages
        return slot_idx

    def _release_slot(self, slab: _SessionSlab) -> None:
        if slab.slot_idx >= 0:
            self._free_slots.append(slab.slot_idx)
            slab.slot_idx = -1
            slab.start_page = -1

    def create_cache(self, ctx_id: str, num_layers: int) -> KvcachedNaiveCache:
        if ctx_id in self._caches:
            return self._caches[ctx_id]
        slab = _SessionSlab(
            ctx_id=ctx_id,
            slot_idx=-1,
            start_page=-1,
            max_pages=self.slot_pages,
        )
        self._slabs[ctx_id] = slab
        cache = KvcachedNaiveCache(num_layers=num_layers, ctx_id=ctx_id, pool=self)
        self._caches[ctx_id] = cache
        return cache

    def pin(self, ctx_id: str) -> None:
        slab = self._slabs.get(ctx_id)
        if slab is not None:
            slab.pinned = True
            self._slabs.move_to_end(ctx_id)

    def unpin(self, ctx_id: str) -> None:
        slab = self._slabs.get(ctx_id)
        if slab is not None:
            slab.pinned = False
            self._slabs.move_to_end(ctx_id)

    def _map_page_range(self, start_page: int, count: int, *, exclude_ctx_id: str) -> None:
        if count <= 0:
            return
        if self.budget_limit_bytes > 0:
            max_pages = max(1, self.budget_limit_bytes // self.page_bytes)
            if self.mapped_pages_current + count > max_pages:
                need = (self.mapped_pages_current + count) - max_pages
                self._reclaim_lru_pages(need, exclude_ctx_id=exclude_ctx_id)
            if self.mapped_pages_current + count > max_pages:
                raise MemoryError(
                    f"kvcached physical budget exceeded ({(self.mapped_pages_current + count) * 2} MiB > {max_pages * 2} MiB)"
                )

        if self.simulated:
            for p in range(start_page, start_page + count):
                if p not in self._sim_pages:
                    self._sim_pages[p] = bytearray(self.page_bytes)
            self.mapped_pages_current += count
            self.mapped_pages_peak = max(self.mapped_pages_peak, self.mapped_pages_current)
            self.map_ops_total += 1
            return

        offsets = [(start_page + i) * self.page_bytes for i in range(count)]
        import torch

        def _try_map() -> tuple[bool, str]:
            try:
                ok_r, _newly = self._vmm_ops.map_to_kv_tensors_with_result(offsets, 0)
                return bool(ok_r), ""
            except RuntimeError as exc:
                msg = str(exc)
                if "capacity_exhausted" in msg or "out of memory" in msg.lower():
                    return False, msg
                raise

        ok, err_msg = _try_map()
        if not ok:
            # Return idle PyTorch cached blocks to CUDA driver + deflate LRU kvcached pages, then retry once.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._reclaim_lru_pages(max(count, 64), exclude_ctx_id=exclude_ctx_id)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            ok, err_msg = _try_map()
        if not ok:
            detail = f": {err_msg}" if err_msg else ""
            raise torch.cuda.OutOfMemoryError(
                f"kvcached.vmm_ops.map_to_kv_tensors_with_result refused {count}x2MiB pages on rank {self.rank}{detail}"
            )
        self.mapped_pages_current += count
        self.mapped_pages_peak = max(self.mapped_pages_peak, self.mapped_pages_current)
        self.map_ops_total += 1

    def _unmap_page_range(self, start_page: int, count: int) -> int:
        if count <= 0:
            return 0
        if self.simulated:
            for p in range(start_page, start_page + count):
                self._sim_pages.pop(p, None)
        else:
            offsets = [(start_page + i) * self.page_bytes for i in range(count)]
            self._vmm_ops.unmap_from_kv_tensors(offsets, 0)
        self.mapped_pages_current = max(0, self.mapped_pages_current - count)
        self.unmap_ops_total += 1
        return count * self.page_bytes

    def _write_sim_bytes(self, start_page: int, byte_off: int, data: bytes) -> None:
        pos = byte_off
        rem = memoryview(data)
        while rem:
            p_idx = start_page + (pos // self.page_bytes)
            in_p = pos % self.page_bytes
            take = min(len(rem), self.page_bytes - in_p)
            self._sim_pages[p_idx][in_p : in_p + take] = rem[:take]
            pos += take
            rem = rem[take:]

    def _read_sim_bytes(self, start_page: int, byte_off: int, length: int) -> bytes:
        out = bytearray(length)
        pos = byte_off
        written = 0
        while written < length:
            p_idx = start_page + (pos // self.page_bytes)
            in_p = pos % self.page_bytes
            take = min(length - written, self.page_bytes - in_p)
            out[written : written + take] = self._sim_pages[p_idx][in_p : in_p + take]
            pos += take
            written += take
        return bytes(out)

    def _rebind_views_from_vmm(self, slab: _SessionSlab, cache: KvcachedNaiveCache) -> None:
        if self.simulated:
            for m in slab.tensors_meta:
                raw = self._read_sim_bytes(slab.start_page, m.byte_off, m.num_bytes)
                target = cache.key_cache if m.kind == "k" else cache.value_cache
                target[m.layer] = raw
            return

        import torch

        base_b = slab.start_page * self.page_bytes
        for m in slab.tensors_meta:
            dt = getattr(torch, m.dtype_name)
            sl = self._flat_u8[base_b + m.byte_off : base_b + m.byte_off + m.num_bytes]
            t_view = sl.view(dt).reshape(m.shape)
            if m.kind == "k":
                cache.key_cache[m.layer] = t_view
            else:
                cache.value_cache[m.layer] = t_view

    def commit_cache(self, ctx_id: str, cache: KvcachedNaiveCache) -> int:
        """Pack current `NaiveCache` tensors into `kvcached` 2 MiB VMM pages and replace views."""
        slab = self._slabs.get(ctx_id)
        if slab is None:
            return 0
        slab.ballooned_out = False
        slab.cpu_backup = None

        entries: list[tuple[str, int, Any, int, tuple[int, ...], str]] = []
        offset = 0
        if self.simulated:
            for lidx in range(cache.num_layers):
                for kind, cont in (("k", cache.key_cache), ("v", cache.value_cache)):
                    val = cont[lidx] if lidx < len(cont) else None
                    if val is None:
                        continue
                    if isinstance(val, (bytes, bytearray)):
                        raw_b = bytes(val)
                        shape, dt_name = (len(raw_b),), "uint8"
                    else:
                        import torch

                        raw_b = val.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
                        shape = tuple(int(d) for d in val.shape)
                        dt_name = str(val.dtype).removeprefix("torch.")
                    aligned = ((offset + _ALIGN_BYTES - 1) // _ALIGN_BYTES) * _ALIGN_BYTES
                    entries.append((kind, lidx, raw_b, aligned, shape, dt_name))
                    offset = aligned + len(raw_b)
        else:
            import torch

            for lidx in range(cache.num_layers):
                for kind, cont in (("k", cache.key_cache), ("v", cache.value_cache)):
                    t = cont[lidx] if lidx < len(cont) else None
                    if t is None or not torch.is_tensor(t):
                        continue
                    nbytes = int(t.numel()) * int(t.element_size())
                    aligned = ((offset + _ALIGN_BYTES - 1) // _ALIGN_BYTES) * _ALIGN_BYTES
                    entries.append((kind, lidx, t, aligned, tuple(int(d) for d in t.shape), str(t.dtype).removeprefix("torch.")))
                    offset = aligned + nbytes

        if offset == 0:
            if slab.mapped_pages > 0 and slab.slot_idx >= 0:
                self._unmap_page_range(slab.start_page, slab.mapped_pages)
                slab.mapped_pages = 0
            self._release_slot(slab)
            slab.used_bytes = 0
            slab.tensors_meta = []
            return 0

        need_pages = int(math.ceil(offset / float(self.page_bytes)))
        if need_pages > slab.max_pages:
            raise MemoryError(
                f"kvcached session {ctx_id} exceeded slot VA limit ({need_pages * 2} MiB > {slab.max_pages * 2} MiB)"
            )
        if need_pages > slab.mapped_pages:
            prev_slot = slab.slot_idx
            self._acquire_slot(slab)
            try:
                self._map_page_range(
                    slab.start_page + slab.mapped_pages, need_pages - slab.mapped_pages, exclude_ctx_id=ctx_id
                )
            except BaseException:
                if prev_slot < 0 and slab.mapped_pages == 0:
                    self._release_slot(slab)
                raise
            slab.mapped_pages = need_pages
        else:
            self._acquire_slot(slab)

        meta_list: list[_TensorSlotMeta] = []
        if self.simulated:
            for kind, lidx, raw_b, byte_off, shape, dt_name in entries:
                self._write_sim_bytes(slab.start_page, byte_off, raw_b)
                meta_list.append(_TensorSlotMeta(kind, lidx, byte_off, len(raw_b), shape, dt_name))
        else:
            import torch

            base_b = slab.start_page * self.page_bytes
            # Snapshot into contiguous staging if any source already aliases this slab, then copy into VMM slab.
            staged: list[tuple[str, int, Any, int, int, tuple[int, ...], str]] = []
            for kind, lidx, t, byte_off, shape, dt_name in entries:
                nbytes = int(t.numel()) * int(t.element_size())
                src_u8 = t.detach().contiguous().view(torch.uint8).reshape(-1)
                if src_u8.data_ptr() >= self._flat_u8.data_ptr() and src_u8.data_ptr() < self._flat_u8.data_ptr() + self.total_va_bytes:
                    src_u8 = src_u8.clone()
                staged.append((kind, lidx, src_u8, byte_off, nbytes, shape, dt_name))
            for kind, lidx, src_u8, byte_off, nbytes, shape, dt_name in staged:
                dst_u8 = self._flat_u8[base_b + byte_off : base_b + byte_off + nbytes]
                dst_u8.copy_(src_u8, non_blocking=False)
                meta_list.append(_TensorSlotMeta(kind, lidx, byte_off, nbytes, shape, dt_name))
            del staged

        # Shrink excess mapped pages if KV shrank.
        if slab.mapped_pages > need_pages:
            self._unmap_page_range(slab.start_page + need_pages, slab.mapped_pages - need_pages)
            slab.mapped_pages = need_pages

        slab.used_bytes = offset
        slab.tensors_meta = meta_list
        self._rebind_views_from_vmm(slab, cache)
        self._slabs.move_to_end(ctx_id)
        return slab.used_bytes

    def balloon_out(self, ctx_id: str, cache: KvcachedNaiveCache | None = None) -> int:
        """Deflate session's `kvcached` 2 MiB VMM pages back to CUDA driver (saving bytes in CPU RAM)."""
        slab = self._slabs.get(ctx_id)
        if slab is None or slab.pinned or slab.ballooned_out or slab.mapped_pages <= 0 or slab.slot_idx < 0:
            return 0
        c = cache or self._caches.get(ctx_id)

        if self.simulated:
            slab.cpu_backup = self._read_sim_bytes(slab.start_page, 0, slab.used_bytes)
        else:
            import torch

            base_b = slab.start_page * self.page_bytes
            src = self._flat_u8[base_b : base_b + slab.used_bytes]
            cpu_buf = torch.empty((slab.used_bytes,), dtype=torch.uint8, pin_memory=torch.cuda.is_available())
            cpu_buf.copy_(src, non_blocking=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device_index)
            slab.cpu_backup = cpu_buf

        if c is not None:
            for lidx in range(c.num_layers):
                c.key_cache[lidx] = None
                c.value_cache[lidx] = None

        freed = self._unmap_page_range(slab.start_page, slab.mapped_pages)
        slab.mapped_pages = 0
        self._release_slot(slab)
        slab.ballooned_out = True
        self.balloon_out_count += 1
        return freed

    def balloon_in(self, ctx_id: str, cache: KvcachedNaiveCache | None = None) -> int:
        """Re-map 2 MiB `kvcached` VMM pages and restore session KV from host pinned RAM."""
        slab = self._slabs.get(ctx_id)
        if slab is None or not slab.ballooned_out or slab.used_bytes <= 0:
            return 0
        c = cache or self._caches.get(ctx_id)
        need_pages = int(math.ceil(slab.used_bytes / float(self.page_bytes)))
        self._acquire_slot(slab)
        try:
            self._map_page_range(slab.start_page, need_pages, exclude_ctx_id=ctx_id)
        except BaseException:
            self._release_slot(slab)
            raise
        slab.mapped_pages = need_pages

        if self.simulated:
            if isinstance(slab.cpu_backup, (bytes, bytearray)):
                self._write_sim_bytes(slab.start_page, 0, bytes(slab.cpu_backup))
        else:
            import torch

            base_b = slab.start_page * self.page_bytes
            dst = self._flat_u8[base_b : base_b + slab.used_bytes]
            dst.copy_(slab.cpu_backup, non_blocking=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device_index)

        slab.cpu_backup = None
        slab.ballooned_out = False
        if c is not None:
            self._rebind_views_from_vmm(slab, c)
        self.balloon_in_count += 1
        self._slabs.move_to_end(ctx_id)
        return slab.used_bytes

    def _reclaim_lru_pages(self, target_pages: int, *, exclude_ctx_id: str = "") -> int:
        reclaimed = 0
        for cid in list(self._slabs.keys()):
            if reclaimed >= target_pages:
                break
            if cid == exclude_ctx_id:
                continue
            slab = self._slabs.get(cid)
            if slab is None or slab.pinned or slab.ballooned_out or slab.mapped_pages <= 0:
                continue
            pages_before = slab.mapped_pages
            freed = self.balloon_out(cid)
            if freed > 0:
                reclaimed += pages_before
                self.evictions_pressure += 1
        return reclaimed

    def check_pressure_and_deflate(self, *, free_bytes: int, watermark_bytes: int, exclude_ctx_id: str = "") -> int:
        if free_bytes >= watermark_bytes:
            return 0
        deficit_pages = int(math.ceil((watermark_bytes - free_bytes) / float(self.page_bytes)))
        return self._reclaim_lru_pages(deficit_pages, exclude_ctx_id=exclude_ctx_id)

    def release_session(self, ctx_id: str, cache: KvcachedNaiveCache | None = None) -> int:
        c = cache or self._caches.pop(ctx_id, None)
        slab = self._slabs.pop(ctx_id, None)
        if c is not None:
            for lidx in range(c.num_layers):
                c.key_cache[lidx] = None
                c.value_cache[lidx] = None
        if slab is None:
            return 0
        freed = 0
        if slab.mapped_pages > 0 and slab.slot_idx >= 0:
            freed = self._unmap_page_range(slab.start_page, slab.mapped_pages)
            slab.mapped_pages = 0
        slab.cpu_backup = None
        self._release_slot(slab)
        return freed

    @property
    def mapped_bytes(self) -> int:
        return self.mapped_pages_current * self.page_bytes

    @property
    def peak_mapped_bytes(self) -> int:
        return self.mapped_pages_peak * self.page_bytes

    def stats(self) -> dict[str, Any]:
        return {
            "kvcached_mapped_mib": round(self.mapped_bytes / MIB, 2),
            "kvcached_peak_mapped_mib": round(self.peak_mapped_bytes / MIB, 2),
            "kvcached_map_ops": self.map_ops_total,
            "kvcached_unmap_ops": self.unmap_ops_total,
            "kvcached_balloon_outs": self.balloon_out_count,
            "kvcached_balloon_ins": self.balloon_in_count,
            "kvcached_pressure_evictions": self.evictions_pressure,
            "kvcached_slot_va_mib": round((self.slot_pages * self.page_bytes) / MIB, 2),
            "kvcached_num_slots": self.num_slots,
            "kvcached_simulated": self.simulated,
        }

    def shutdown(self) -> None:
        for cid in list(self._slabs.keys()):
            self.release_session(cid)
        self._flat_u8 = None
        if self._vmm_ops is not None:
            try:
                self._vmm_ops.shutdown_kvcached()
            except Exception:
                pass
            self._vmm_ops = None
        gc.collect()
