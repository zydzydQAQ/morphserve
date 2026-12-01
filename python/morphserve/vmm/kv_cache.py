"""Contiguous-VA `VmmNaiveCache` backed by `TriPoolVMM` Arena-1 `2 MiB` physical pages with in-place append & async Host Pinned swap."""

from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Any
import weakref

from morphserve._core import cuda_memcpy_dtoh, cuda_memcpy_htod

MIB = 1024**2
DEFAULT_MAX_KV_TOKENS = 32_768

try:
    import torch as _TORCH
except ImportError:  # pragma: no cover
    _TORCH = None  # type: ignore[assignment]

try:
    import numpy as _NP
except ImportError:  # pragma: no cover
    _NP = None  # type: ignore[assignment]


def _stream_ptr_for_device(device: Any) -> int:
    if _TORCH is not None:
        try:
            if _TORCH.cuda.is_available() and str(device).startswith("cuda"):
                return int(_TORCH.cuda.current_stream(device).cuda_stream)
        except Exception:
            pass
    return 0


class _SimArrayKVTensor:
    """Zero-copy NumPy-backed tensor view over `SimulatedTriPoolBackend` fixed `mmap` VA (for PyTorch-free tests)."""

    def __init__(self, arr: Any, device: str = "cpu") -> None:
        self.array = arr
        self.shape = tuple(int(d) for d in arr.shape)
        self.dtype = arr.dtype
        self.device = device
        self._vmm_external_ro = False

    @property
    def ndim(self) -> int:
        return int(self.array.ndim)

    def data_ptr(self) -> int:
        return int(self.array.ctypes.data)

    def stride(self) -> tuple[int, ...]:
        isz = max(1, int(self.array.itemsize))
        return tuple(int(s // isz) for s in self.array.strides)

    def numel(self) -> int:
        return int(self.array.size)

    def element_size(self) -> int:
        return int(self.array.itemsize)

    def clone(self) -> "_SimArrayKVTensor":
        return _SimArrayKVTensor(self.array.copy(), device=self.device)

    def __getitem__(self, item: Any) -> "_SimArrayKVTensor":
        return _SimArrayKVTensor(self.array[item], device=self.device)

    def __array__(self, dtype: Any = None) -> Any:
        return self.array if dtype is None else self.array.astype(dtype)


class _GpuRawKVTensor:
    """Zero-copy GPU VA tensor descriptor delegating raw H2D/D2H verification copies to `morphserve._core`."""

    def __init__(self, va_ptr: int, shape: tuple[int, ...], np_dtype: Any, device: str = "cuda:0") -> None:
        assert _NP is not None
        self._va_ptr = int(va_ptr)
        self.shape = tuple(int(d) for d in shape)
        self.dtype = _NP.dtype(np_dtype)
        self.device = device
        self._dev_idx = int(str(device).split(":")[1]) if ":" in str(device) else 0
        self._vmm_external_ro = False

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def data_ptr(self) -> int:
        return self._va_ptr

    def element_size(self) -> int:
        return int(self.dtype.itemsize)

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def stride(self) -> tuple[int, ...]:
        if not self.shape:
            return ()
        st = [1] * len(self.shape)
        for i in range(len(self.shape) - 2, -1, -1):
            st[i] = st[i + 1] * self.shape[i + 1]
        return tuple(st)

    @property
    def row_bytes(self) -> int:
        if not self.shape or self.shape[0] == 0:
            return self.element_size()
        return (self.numel() // self.shape[0]) * self.element_size()

    def __getitem__(self, slc: slice) -> "_GpuRawKVTensor":
        if not isinstance(slc, slice):
            raise TypeError("_GpuRawKVTensor supports row-slice indexing")
        start, stop, step = slc.indices(self.shape[0])
        if step != 1:
            raise ValueError("_GpuRawKVTensor requires contiguous step=1 slicing")
        new_len = max(0, stop - start)
        off_b = start * self.row_bytes
        return _GpuRawKVTensor(self._va_ptr + off_b, (new_len, *self.shape[1:]), self.dtype, device=self.device)

    def copy_from_numpy(self, arr: Any) -> None:
        assert _NP is not None
        contig = _NP.ascontiguousarray(arr, dtype=self.dtype)
        nbytes = int(contig.nbytes)
        if nbytes > 0:
            cuda_memcpy_htod(self._dev_idx, self._va_ptr, int(contig.ctypes.data), nbytes)

    def to_numpy(self) -> Any:
        assert _NP is not None
        out = _NP.empty(self.shape, dtype=self.dtype)
        nbytes = int(out.nbytes)
        if nbytes > 0:
            cuda_memcpy_dtoh(self._dev_idx, int(out.ctypes.data), self._va_ptr, nbytes)
        return out


class _VmmLayerTensorMap(dict):
    """Custom per-layer tensor dict intercepting `NaiveCache` reads & writes with auto swap-in."""

    def __init__(self, owner: "VmmNaiveCache", kind: str) -> None:
        super().__init__()
        self._owner = owner
        self._kind = kind  # "k" | "v"
        for lidx in range(owner.num_layers):
            super().__setitem__(lidx, None)

    def _prepare_read(self) -> None:
        self._owner.flush_fast_ar_if_dirty()
        self._owner._touch_access()
        self._owner._ensure_cow_parent_resident_if_any()
        if self._owner.is_swapped:
            self._owner.ensure_resident()

    def __getitem__(self, layer_idx: int) -> Any:
        self._prepare_read()
        return super().__getitem__(int(layer_idx))

    def get(self, layer_idx: int, default: Any = None) -> Any:
        self._prepare_read()
        return super().get(int(layer_idx), default)

    def values(self):  # type: ignore[override]
        self._prepare_read()
        return super().values()

    def items(self):  # type: ignore[override]
        self._prepare_read()
        return super().items()

    def copy(self) -> dict[int, Any]:
        self._prepare_read()
        return {k: dict.__getitem__(self, k) for k in self}

    def __setitem__(self, layer_idx: int, value: Any) -> None:
        if self._owner._fast_ar_active or self._owner._fast_ar_dirty:
            self._owner.invalidate_fast_ar()
        lidx = int(layer_idx)
        self._owner._touch_access()
        if value is None:
            self._owner._release_slot(self._kind, lidx)
            super().__setitem__(lidx, None)
            return
        owner_ref = getattr(value, "_vmm_owner_ref", None)
        if self._owner.vmm is None:
            if owner_ref is not None and owner_ref() is not self._owner:
                self._owner._cow_parent_ref = owner_ref
            super().__setitem__(lidx, value)
            return
        if self._owner.is_swapped:
            self._owner.ensure_resident()
        bound = self._owner._store_layer_tensor(self._kind, lidx, value, super().get(lidx))
        super().__setitem__(lidx, bound)


def _normalize_step_tensor(t: Any) -> Any:
    """Accept `[H, D]` single-token or `[ΔL, H, D]` multi-token KV step tensors."""
    ndim = getattr(t, "ndim", None)
    if ndim is None and hasattr(t, "shape"):
        ndim = len(t.shape)
    if ndim == 2:
        if hasattr(t, "unsqueeze"):
            return t.unsqueeze(0)
        if _NP is not None and isinstance(t, _NP.ndarray):
            return _NP.expand_dims(t, axis=0)
    return t


def _concat_fallback(old_t: Any, new_t: Any) -> Any:
    if old_t is None:
        return new_t
    if _TORCH is not None and _TORCH.is_tensor(old_t):
        return _TORCH.cat([old_t, new_t], dim=0)
    if isinstance(old_t, _SimArrayKVTensor) and _NP is not None:
        rhs = new_t.array if isinstance(new_t, _SimArrayKVTensor) else _NP.asarray(new_t)
        return _SimArrayKVTensor(_NP.concatenate([old_t.array, rhs], axis=0), device=old_t.device)
    if _NP is not None and isinstance(old_t, _NP.ndarray):
        return _NP.concatenate([old_t, _NP.asarray(new_t)], axis=0)
    raise TypeError(f"unsupported fallback concat tensor type: {type(old_t)!r}")


class VmmNaiveCache:
    """Drop-in `vllm_omni` `NaiveCache` replacement growing K/V tensors in-place on `TriPoolVMM` Arena 1.

    Key properties:
      - Reserves contiguous virtual address space per `(layer, K/V)` (`0 B` physical RAM initially).
      - Maps `2 MiB` physical pages (`2,048` tokens/page for BAGEL `4x128 bf16`) strictly on demand,
        caching full-capacity typed tensor views so 2,047/2,048 token appends issue **zero** `ctypes`
        or `__cuda_array_interface__` calls and **zero** `torch.cat` allocations.
      - Supports async VA-preserving swap-out / swap-in of inactive thinking-period sessions to
        Host Pinned DRAM under high VMM watermark, maintaining base-pointer identity (`data_ptr()`)
        across page growth and across swap-out/swap-in cycles.
    """

    _bagel_subclasses: dict[type, type] = {}

    def __init__(
        self,
        num_layers: int,
        vmm: Any = None,
        max_seq_len: int = DEFAULT_MAX_KV_TOKENS,
        max_row_bytes: int = 1024,
    ) -> None:
        self._num_layers = int(num_layers)
        self.vmm = vmm
        self.max_seq_len = max(128, int(max_seq_len))
        self.default_max_va_bytes = max(2 * MIB, self.max_seq_len * int(max_row_bytes))
        self.key_values_lens: list[int] | None = None
        self._cow_shared_prefix_len: int = 0
        self._cow_origin_id: int | None = None

        self._region_ids: dict[tuple[str, int], int] = {}
        self._region_caps: dict[tuple[str, int], int] = {}
        self._mapped_bytes: dict[tuple[str, int], int] = {}
        self._row_bytes: dict[tuple[str, int], int] = {}
        self._lengths: dict[tuple[str, int], int] = {}
        self._capacity_views: dict[tuple[str, int], Any] = {}
        # Split-half shared 2 MiB VMM region tracking: when a layer's K and V each fit in <= half a
        # minimum VMM page (1 MiB -> <=1,024 tokens for BAGEL 4x128 bf16), both share ONE contiguous
        # 2 MiB region ([0, half_b) for K, [half_b, 2*half_b) for V), halving BAGEL's Arena-1 floor
        # from 112 MiB to 56 MiB while preserving 100% C-contiguous tensors and zero-loss promotion.
        self._shared_layers: dict[int, int] = {}
        self._cached_min_gran_bytes: int | None = None
        self._fast_k_caps: list[Any] = [None] * self._num_layers
        self._fast_v_caps: list[Any] = [None] * self._num_layers
        self._fast_k_lens: list[int] = [0] * self._num_layers
        self._fast_v_lens: list[int] = [0] * self._num_layers
        self._fast_ar_active: bool = False
        self._fast_ar_dirty: bool = False
        self._fast_is_torch: bool = False

        self._swapped_flag: bool = False
        self._c_evictable: bool = False
        self._is_thinking: bool = False
        self._is_pinned_active: bool = False
        self._last_access_mono: float = time.monotonic()
        self._closed = False
        self._session_id: int = 0
        self._self_ref: weakref.ReferenceType["VmmNaiveCache"] = weakref.ref(self)
        self._cow_parent_ref: weakref.ReferenceType["VmmNaiveCache"] | None = None

        self.key_cache = _VmmLayerTensorMap(self, "k")
        self.value_cache = _VmmLayerTensorMap(self, "v")

        if self.vmm is not None and hasattr(self.vmm, "kv_session_create"):
            self._session_id = int(self.vmm.kv_session_create())

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _sync_vmm_pinned(self, pinned: bool) -> None:
        """Synchronize Python and C++ `KvSession::pinned_active` state without drift."""
        self._is_pinned_active = bool(pinned)
        if (
            self._session_id > 0
            and self.vmm is not None
            and not self._closed
            and not getattr(self.vmm, "_closed", False)
            and hasattr(self.vmm, "kv_session_set_pinned")
        ):
            self.vmm.kv_session_set_pinned(self._session_id, bool(pinned))

    def _touch_access(self) -> None:
        self._last_access_mono = time.monotonic()
        if self._session_id > 0 and self.vmm is not None and not self._closed and not getattr(self.vmm, "_closed", False):
            if hasattr(self.vmm, "kv_session_touch"):
                self.vmm.kv_session_touch(self._session_id)

    def _tag_owner(self, view: Any) -> Any:
        try:
            view._vmm_owner_ref = self._self_ref
        except Exception:
            pass
        return view

    def _ensure_cow_parent_resident_if_any(self) -> None:
        pref = getattr(self, "_cow_parent_ref", None)
        if pref is not None:
            parent = pref()
            if parent is not None and parent is not self and not parent.is_closed and parent.is_swapped:
                parent.ensure_resident()

    def _resolve_stream_ptr(self, stream_ptr: int | None) -> int:
        if stream_ptr is not None:
            return int(stream_ptr)
        for mp in (self.key_cache, self.value_cache):
            for val in dict.values(mp):
                if val is not None:
                    dev = getattr(val, "device", "cpu")
                    if str(dev).startswith("cuda"):
                        return _stream_ptr_for_device(dev)
                    break
        if self.vmm is not None and hasattr(self.vmm, "_current_stream_ptr"):
            return int(self.vmm._current_stream_ptr())
        return 0

    def _exclude_session_ids(self) -> tuple[int, ...]:
        return (self._session_id,) if self._session_id > 0 else ()

    # ==================== Public Inspection & Lifecycle Properties ====================

    @property
    def session_id(self) -> int:
        return self._session_id

    @property
    def is_swapped(self) -> bool:
        if self._swapped_flag:
            return True
        if self._closed or self.vmm is None or not self._region_ids:
            return False
        if hasattr(self.vmm, "kv_region_is_swapped"):
            for rid in self._region_ids.values():
                if self.vmm.kv_region_is_swapped(rid):
                    self._swapped_flag = True
                    return True
        return False

    @property
    def is_swapped_out(self) -> bool:
        return self.is_swapped

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def uses_vmm_backing(self) -> bool:
        return self.vmm is not None and not self._closed

    @property
    def fast_ar_active(self) -> bool:
        return self._fast_ar_active

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def last_access_mono(self) -> float:
        return self._last_access_mono

    @property
    def idle_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._last_access_mono)

    @property
    def is_thinking(self) -> bool:
        return self._is_thinking

    @property
    def is_pinned_active(self) -> bool:
        return self._is_pinned_active

    @property
    def swapped_bytes(self) -> int:
        if self._closed or self.vmm is None or not self._region_ids:
            return 0
        if hasattr(self.vmm, "kv_region_swapped_bytes"):
            return sum(int(self.vmm.kv_region_swapped_bytes(rid)) for rid in set(self._region_ids.values()))
        return 0

    def peek_seq_len(self, layer_idx: int = 0) -> int:
        """Return sequence length at `layer_idx` without triggering swap-in or LRU touch."""
        lidx = int(layer_idx)
        if self._fast_ar_dirty and 0 <= lidx < self._num_layers:
            return int(self._fast_k_lens[lidx])
        if ("k", lidx) in self._lengths:
            return int(self._lengths[("k", lidx)])
        k = dict.get(self.key_cache, lidx)
        return int(k.shape[0]) if k is not None else 0

    def peek_layer_kv(self, layer_idx: int) -> tuple[Any | None, Any | None]:
        """Return raw `(key, value)` slots at `layer_idx` without triggering swap-in or LRU touch."""
        if self._fast_ar_dirty:
            self.flush_fast_ar()
        lidx = int(layer_idx)
        return dict.get(self.key_cache, lidx), dict.get(self.value_cache, lidx)

    def logical_bytes(self) -> int:
        """Return deduplicated logical KV bytes without triggering swap-in or LRU touch."""
        if self.is_swapped:
            return self.swapped_bytes
        if self._fast_ar_dirty:
            self.flush_fast_ar()
        seen: dict[int, int] = {}
        untracked = 0
        for lidx in range(self._num_layers):
            for t in (dict.get(self.key_cache, lidx), dict.get(self.value_cache, lidx)):
                if t is None:
                    continue
                nbytes = int(t.numel() * t.element_size()) if hasattr(t, "numel") else int(t.nbytes)
                if hasattr(t, "data_ptr"):
                    ptr = int(t.data_ptr())
                    seen[ptr] = max(seen.get(ptr, 0), nbytes)
                else:
                    untracked += nbytes
        return sum(seen.values()) + untracked

    def set_fast_ar_mode(self, enabled: bool, *, reserve_tokens: int = 128) -> None:
        """Enable or disable zero-overhead fast-AR capacity-view appends."""
        if enabled:
            if not self._fast_ar_active and self.uses_vmm_backing and not self.is_swapped:
                self.prepare_fast_ar_decode(reserve_tokens=reserve_tokens)
        else:
            self.invalidate_fast_ar()

    def flush_fast_ar_if_dirty(self) -> None:
        """Flush deferred fast-AR lengths back to `key_cache`/`value_cache` if dirty."""
        if self._fast_ar_dirty:
            self.flush_fast_ar()

    @classmethod
    def create_for_bagel(
        cls,
        naive_cache_cls: type,
        num_layers: int,
        vmm: Any = None,
        max_seq_len: int = DEFAULT_MAX_KV_TOKENS,
    ) -> "VmmNaiveCache":
        """Instantiate a `VmmNaiveCache` subclassing `vllm_omni`'s `NaiveCache` (`isinstance == True`)."""
        sub_cls = cls._bagel_subclasses.get(naive_cache_cls)
        if sub_cls is None:
            sub_cls = type("BagelVmmNaiveCache", (cls, naive_cache_cls), {})
            cls._bagel_subclasses[naive_cache_cls] = sub_cls
        return sub_cls(num_layers, vmm=vmm, max_seq_len=max_seq_len)

    def __deepcopy__(self, memo: dict[int, Any]) -> "VmmNaiveCache":
        """Deep-copy KV contents into a fresh Arena-1 `VmmNaiveCache` without pickling `self.vmm` (`CDLL`)."""
        self.flush_fast_ar_if_dirty()
        was_pinned = self._is_pinned_active
        was_thinking = self._is_thinking
        self.mark_active()
        dup = type(self)(self.num_layers, vmm=self.vmm, max_seq_len=self.max_seq_len)
        dup.mark_active()
        memo[id(self)] = dup
        try:
            self._ensure_cow_parent_resident_if_any()
            if self.is_swapped:
                self.ensure_resident()
            dup.key_values_lens = list(self.key_values_lens) if self.key_values_lens is not None else None
            dup._cow_shared_prefix_len = self._cow_shared_prefix_len
            dup._cow_origin_id = self._cow_origin_id
            for lidx in range(self.num_layers):
                k = dict.get(self.key_cache, lidx)
                v = dict.get(self.value_cache, lidx)
                if k is not None:
                    dup.key_cache[lidx] = k.clone() if (self.vmm is None and hasattr(k, "clone")) else k
                if v is not None:
                    dup.value_cache[lidx] = v.clone() if (self.vmm is None and hasattr(v, "clone")) else v
        except BaseException:
            dup.close()
            raise
        finally:
            if was_thinking:
                self.mark_thinking(trigger_watermark_check=False)
            else:
                self._is_thinking = False
                self._sync_vmm_pinned(was_pinned)
            dup._sync_vmm_pinned(False)
        return dup

    @property
    def seq_lens(self) -> int:
        return self.peek_seq_len(0)

    @property
    def mapped_bytes(self) -> int:
        if self._closed or self.vmm is None or getattr(self.vmm, "_closed", False):
            return 0
        return sum(int(self.vmm.kv_region_mapped_bytes(rid)) for rid in set(self._region_ids.values()))

    @property
    def allocated_regions(self) -> int:
        return len(set(self._region_ids.values()))

    @staticmethod
    def merge(caches: list[Any]) -> Any:
        """Delegate static `merge` to `vllm_omni` `NaiveCache.merge` (or `BagelExecutionInterceptor` hook)."""
        from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

        return NaiveCache.merge(caches)

    @staticmethod
    def split_with_zeros(tensor: Any, lengths: list[int]) -> list[Any | None]:
        """Exact match to `vllm_omni` `NaiveCache.split_with_zeros`."""
        expected = sum(ln for ln in lengths if ln > 0)
        if int(tensor.shape[0]) != expected:
            raise ValueError(f"tensor dim 0 ({tensor.shape[0]}) != sum of nonzero lengths ({expected})")
        result: list[Any | None] = []
        offset = 0
        for ln in lengths:
            if ln > 0:
                result.append(tensor[offset : offset + ln])
                offset += ln
            else:
                result.append(None)
        return result

    @classmethod
    def from_object(cls, obj: Any) -> Any:
        if isinstance(obj, cls):
            return obj
        from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

        return NaiveCache.from_object(obj)

    # ==================== Session Activity & Async Host Pinned DRAM Swap API ====================

    def _min_granularity_bytes(self) -> int:
        if self._cached_min_gran_bytes is None:
            gran = 2 * MIB
            if self.vmm is not None and hasattr(self.vmm, "stats_dict"):
                try:
                    gran = max(2 * MIB, int(self.vmm.stats_dict().get("min_granularity_bytes", 2 * MIB)))
                except Exception:
                    gran = 2 * MIB
            self._cached_min_gran_bytes = gran
        return self._cached_min_gran_bytes

    def _valid_bytes_for_rid(self, rid: int) -> int:
        """Compute contiguous prefix byte range covering valid data in `rid` (supports shared K/V pages)."""
        keys_for_rid = [k for k, r in self._region_ids.items() if r == rid]
        if not keys_for_rid:
            return 0
        lidx0 = keys_for_rid[0][1]
        half_b = self._shared_layers.get(lidx0)
        if half_b is not None:
            k_valid = int(self._lengths.get(("k", lidx0), 0)) * int(self._row_bytes.get(("k", lidx0), 0))
            v_valid = int(self._lengths.get(("v", lidx0), 0)) * int(self._row_bytes.get(("v", lidx0), 0))
            return (half_b + v_valid) if v_valid > 0 else k_valid
        key = keys_for_rid[0]
        return int(self._lengths.get(key, 0)) * int(self._row_bytes.get(key, 0))

    def _effective_slot_mapped_bytes(self, key: tuple[str, int], region_mapped_b: int) -> int:
        half_b = self._shared_layers.get(key[1])
        if half_b is not None:
            return min(half_b, max(0, int(region_mapped_b)))
        return max(0, int(region_mapped_b))

    def _collect_resident_rids_and_valid_bytes(self) -> tuple[list[int], list[int]]:
        """Return deduplicated `(rids, valid_bytes)` for all currently resident (non-swapped) VMM regions."""
        rids: list[int] = []
        vbytes: list[int] = []
        if self._closed or self.vmm is None or getattr(self.vmm, "_closed", False):
            return rids, vbytes
        is_swapped_fn = getattr(self.vmm, "kv_region_is_swapped", None)
        seen_rids: set[int] = set()
        for rid in self._region_ids.values():
            if rid in seen_rids:
                continue
            seen_rids.add(rid)
            if callable(is_swapped_fn) and is_swapped_fn(rid):
                continue
            rids.append(int(rid))
            vbytes.append(self._valid_bytes_for_rid(rid))
        return rids, vbytes

    def _rollback_failed_swap_in_vmm_state(
        self,
        *,
        prev_pinned: bool,
        prev_thinking: bool,
        prev_c_evictable: bool,
    ) -> None:
        """Restore Python & C++ VMM pin/thinking/evictable state after a failed `mark_active` or `swap_in_async`."""
        self._is_pinned_active = prev_pinned
        self._is_thinking = prev_thinking
        self._c_evictable = prev_c_evictable
        if self._closed or self.vmm is None or getattr(self.vmm, "_closed", False):
            return
        # Flush queued rollback swap-outs FIRST so partially restored fine pages return immediately
        # to `free_fine_handles_` and `kv_region_is_swapped(rid)` reflects the final region state.
        flush_fn = getattr(self.vmm, "flush_kv_swaps", None)
        if callable(flush_fn):
            try:
                flush_fn()
            except Exception:
                pass
        if self._session_id > 0:
            if prev_thinking and hasattr(self.vmm, "kv_session_mark_thinking"):
                try:
                    rids, vbytes = self._collect_resident_rids_and_valid_bytes()
                    self._c_evictable = bool(rids)
                    self.vmm.kv_session_mark_thinking(
                        self._session_id,
                        rids,
                        vbytes,
                        trigger_watermark=False,
                        stream_ptr=0,
                    )
                except Exception:
                    pass
            elif not prev_pinned and hasattr(self.vmm, "kv_session_set_pinned"):
                try:
                    self.vmm.kv_session_set_pinned(self._session_id, False)
                except Exception:
                    pass

    def mark_active(self, stream_ptr: int | None = None) -> None:
        """Pin this session's KV on GPU during an active AR/DiT turn and swap in if parked."""
        self.flush_fast_ar_if_dirty()
        prev_pinned = self._is_pinned_active
        prev_thinking = self._is_thinking
        prev_c_evictable = self._c_evictable
        self._is_pinned_active = True
        self._is_thinking = False
        self._touch_access()
        try:
            self._ensure_cow_parent_resident_if_any()
            if self._closed or self.vmm is None:
                return
            eff_s = self._resolve_stream_ptr(stream_ptr)
            if self._session_id > 0 and hasattr(self.vmm, "kv_session_mark_active"):
                was_swapped = self.is_swapped
                self.vmm.kv_session_mark_active(self._session_id, stream_ptr=eff_s)
                self._c_evictable = False
                if was_swapped:
                    for key, rid in list(self._region_ids.items()):
                        region_mapped = int(self.vmm.kv_region_mapped_bytes(rid))
                        slot_mapped = self._effective_slot_mapped_bytes(key, region_mapped)
                        self._mapped_bytes[key] = slot_mapped
                        self._refresh_layer_view_from_capacity(key, rid, slot_mapped)
                    self._swapped_flag = False
                return
            if self.is_swapped:
                self.ensure_resident(stream_ptr=stream_ptr)
        except BaseException:
            # Roll back partial active/pinned/evictable state cleanly so a failed swap-in never leaves
            # the session stuck pinned, leaks partially restored fine pages, or strips `evictable`.
            self._rollback_failed_swap_in_vmm_state(
                prev_pinned=prev_pinned,
                prev_thinking=prev_thinking,
                prev_c_evictable=prev_c_evictable,
            )
            raise

    def mark_thinking(self, trigger_watermark_check: bool = True, stream_ptr: int | None = None) -> int:
        """Mark session as inactive (inter-turn user think time) and optionally run high-watermark eviction."""
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        self._is_pinned_active = False
        self._is_thinking = True
        if self._closed or self.vmm is None:
            return 0
        eff_s = self._resolve_stream_ptr(stream_ptr)
        if self._session_id > 0 and hasattr(self.vmm, "kv_session_mark_thinking"):
            rids, vbytes = self._collect_resident_rids_and_valid_bytes()
            if rids:
                self._c_evictable = True
            return int(
                self.vmm.kv_session_mark_thinking(
                    self._session_id,
                    rids,
                    vbytes,
                    trigger_watermark=bool(trigger_watermark_check),
                    stream_ptr=eff_s,
                )
            )
        return 0

    mark_inactive = mark_thinking

    @contextmanager
    def active_turn_scope(self, mark_thinking_on_exit: bool = True, stream_ptr: int | None = None):
        """Context manager pinning KV during an active turn and marking thinking-period or unpinning on exit."""
        self.mark_active(stream_ptr=stream_ptr)
        try:
            yield self
        finally:
            if mark_thinking_on_exit:
                self.mark_thinking(trigger_watermark_check=True, stream_ptr=stream_ptr)
            else:
                self._sync_vmm_pinned(False)

    def swap_out_async(self, stream_ptr: int | None = None) -> int:
        """Asynchronously DMA all mapped K/V regions of this cache to Host Pinned DRAM and free GPU pages."""
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        if self._closed or self.vmm is None or getattr(self.vmm, "_closed", False) or not self._region_ids:
            return 0
        eff_stream = self._resolve_stream_ptr(stream_ptr)
        gran = self._min_granularity_bytes()
        reclaimed_bytes = 0
        any_swapped = False
        seen_rids: set[int] = set()
        for rid in list(self._region_ids.values()):
            if rid in seen_rids:
                continue
            seen_rids.add(rid)
            keys_for_rid = [k for k, r in self._region_ids.items() if r == rid]
            if self.vmm.kv_region_is_swapped(rid):
                any_swapped = True
                for k in keys_for_rid:
                    self._mapped_bytes[k] = 0
                continue
            valid_b = self._valid_bytes_for_rid(rid)
            pages = int(self.vmm.kv_region_swap_out_async(rid, valid_b, stream_ptr=eff_stream))
            if pages > 0 or self.vmm.kv_region_is_swapped(rid):
                any_swapped = True
                for k in keys_for_rid:
                    self._mapped_bytes[k] = 0
            reclaimed_bytes += pages * gran
        if any_swapped:
            self._c_evictable = False
            self._swapped_flag = True
        return reclaimed_bytes

    def swap_in_async(self, stream_ptr: int | None = None) -> int:
        """Asynchronously restore all swapped K/V regions back into their exact original GPU virtual addresses."""
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        if self._closed or self.vmm is None or getattr(self.vmm, "_closed", False) or not self.is_swapped:
            return 0
        was_pinned = self._is_pinned_active
        was_thinking = self._is_thinking
        was_c_evictable = self._c_evictable
        eff_stream = self._resolve_stream_ptr(stream_ptr)
        failed = False
        try:
            swapped_rids = {rid for rid in self._region_ids.values() if self.vmm.kv_region_is_swapped(rid)}
            restored_bytes = 0
            if self._session_id > 0 and hasattr(self.vmm, "kv_session_mark_active"):
                self.vmm.kv_session_mark_active(self._session_id, stream_ptr=eff_stream)
                self._c_evictable = False
                for rid in swapped_rids:
                    restored_bytes += int(self.vmm.kv_region_mapped_bytes(rid))
                for key, rid in list(self._region_ids.items()):
                    region_mapped = int(self.vmm.kv_region_mapped_bytes(rid))
                    slot_mapped = self._effective_slot_mapped_bytes(key, region_mapped)
                    self._mapped_bytes[key] = slot_mapped
                    if rid in swapped_rids:
                        self._refresh_layer_view_from_capacity(key, rid, slot_mapped)
            else:
                gran = self._min_granularity_bytes()
                restored_rids: set[int] = set()
                for rid in set(self._region_ids.values()):
                    was_region_swapped = rid in swapped_rids
                    pages = int(self.vmm.kv_region_swap_in_async(rid, stream_ptr=eff_stream))
                    restored_bytes += pages * gran
                    if was_region_swapped or pages > 0:
                        restored_rids.add(rid)
                for key, rid in list(self._region_ids.items()):
                    region_mapped = int(self.vmm.kv_region_mapped_bytes(rid))
                    slot_mapped = self._effective_slot_mapped_bytes(key, region_mapped)
                    self._mapped_bytes[key] = slot_mapped
                    if rid in restored_rids:
                        self._refresh_layer_view_from_capacity(key, rid, slot_mapped)
                self._c_evictable = False

            self._swapped_flag = False
            self._is_thinking = False
            self._touch_access()
            return restored_bytes
        except BaseException:
            failed = True
            self._rollback_failed_swap_in_vmm_state(
                prev_pinned=was_pinned,
                prev_thinking=was_thinking,
                prev_c_evictable=was_c_evictable,
            )
            raise
        finally:
            if not failed:
                self._sync_vmm_pinned(was_pinned)

    def ensure_resident(self, stream_ptr: int | None = None) -> bool:
        """Ensure all K/V regions are mapped on GPU (no-op if already resident)."""
        if not self.is_swapped:
            return False
        self.swap_in_async(stream_ptr=stream_ptr)
        return True

    # ==================== In-Place Single-Step & Polymorphic Append API ====================

    def flush_fast_ar(self) -> None:
        """Materialize lazily updated per-layer AR lengths and `_tag_owner` views back into `key_cache`/`value_cache`."""
        if not self._fast_ar_dirty:
            return
        self._fast_ar_dirty = False
        if self._closed:
            return
        for lidx in range(self._num_layers):
            kc = self._fast_k_caps[lidx]
            if kc is not None:
                kl = int(self._fast_k_lens[lidx])
                self._lengths[("k", lidx)] = kl
                dict.__setitem__(self.key_cache, lidx, self._tag_owner(kc[:kl]))
            vc = self._fast_v_caps[lidx]
            if vc is not None:
                vl = int(self._fast_v_lens[lidx])
                self._lengths[("v", lidx)] = vl
                dict.__setitem__(self.value_cache, lidx, self._tag_owner(vc[:vl]))
        self._touch_access()

    def invalidate_fast_ar(self) -> None:
        """Flush any deferred AR decode metadata and clear cached fast-path capacity views."""
        self.flush_fast_ar_if_dirty()
        self._fast_ar_active = False
        for lidx in range(self._num_layers):
            if self._fast_k_caps[lidx] is not None:
                self._fast_k_caps[lidx] = None
            if self._fast_v_caps[lidx] is not None:
                self._fast_v_caps[lidx] = None

    def prepare_fast_ar_decode(self, reserve_tokens: int = 128) -> bool:
        """Pre-grow all layer capacity views and materialize CoW prefixes once before an AR decode loop."""
        self.flush_fast_ar_if_dirty()
        if self._closed or self.vmm is None or getattr(self.vmm, "_closed", False):
            self._fast_ar_active = False
            return False
        self._touch_access()
        self._ensure_cow_parent_resident_if_any()
        if self.is_swapped:
            self.ensure_resident()

        prev_k0 = dict.get(self.key_cache, 0)
        if prev_k0 is None:
            self._fast_ar_active = False
            return False
        is_torch_k0 = bool(_TORCH is not None and _TORCH.is_tensor(prev_k0))
        is_sim_k0 = bool(_NP is not None and isinstance(prev_k0, (_NP.ndarray, _SimArrayKVTensor)))
        if not (is_torch_k0 or is_sim_k0):
            self._fast_ar_active = False
            return False

        stream_ptr = _stream_ptr_for_device(getattr(prev_k0, "device", "cpu"))
        is_sim = bool(getattr(self.vmm, "is_simulated", False))
        extra = max(16, int(reserve_tokens))

        try:
            for lidx in range(self._num_layers):
                for kind, target_map, caps_arr, lens_arr in (
                    ("k", self.key_cache, self._fast_k_caps, self._fast_k_lens),
                    ("v", self.value_cache, self._fast_v_caps, self._fast_v_lens),
                ):
                    prev = dict.get(target_map, lidx)
                    if prev is None:
                        self.invalidate_fast_ar()
                        return False
                    if is_torch_k0 and not (_TORCH is not None and _TORCH.is_tensor(prev)):
                        self.invalidate_fast_ar()
                        return False
                    if not is_torch_k0 and not (_NP is not None and isinstance(prev, (_NP.ndarray, _SimArrayKVTensor))):
                        self.invalidate_fast_ar()
                        return False

                    owner_ref = getattr(prev, "_vmm_owner_ref", None)
                    if owner_ref is not None:
                        ext_owner = owner_ref()
                        if ext_owner is not None and ext_owner is not self and not ext_owner.is_closed and ext_owner.is_swapped:
                            ext_owner.ensure_resident()

                    old_len = int(prev.shape[0])
                    trailing = tuple(int(d) for d in prev.shape[1:])
                    row_elems = 1
                    for d in trailing:
                        row_elems *= d
                    elem_sz = int(prev.element_size()) if hasattr(prev, "element_size") else int(prev.itemsize)
                    row_bytes = max(1, row_elems * elem_sz)
                    needed_tokens = old_len + extra

                    cap_view = self._get_or_grow_capacity_view(
                        kind, lidx, needed_tokens, row_bytes, trailing, prev, stream_ptr
                    )
                    if cap_view is None:
                        self.invalidate_fast_ar()
                        return False
                    if is_torch_k0 and (not (_TORCH is not None and _TORCH.is_tensor(cap_view)) or cap_view.device != prev.device):
                        self.invalidate_fast_ar()
                        return False
                    if not is_torch_k0 and not isinstance(cap_view, _SimArrayKVTensor):
                        self.invalidate_fast_ar()
                        return False

                    prev_after = dict.get(target_map, lidx)
                    if prev_after is not None:
                        prev = prev_after
                    same_base = (
                        hasattr(prev, "data_ptr")
                        and hasattr(cap_view, "data_ptr")
                        and int(prev.data_ptr()) == int(cap_view.data_ptr())
                    )
                    if old_len > 0 and not same_base:
                        self._copy_rows_into(cap_view, 0, old_len, prev[:old_len], is_sim=is_sim)
                        dict.__setitem__(target_map, lidx, self._tag_owner(cap_view[:old_len]))

                    self._lengths[(kind, lidx)] = old_len
                    caps_arr[lidx] = cap_view
                    lens_arr[lidx] = old_len
                # If the "v" iteration promoted a split-half shared layer to dedicated regions,
                # refresh `_fast_k_caps[lidx]` to point to the promoted dedicated K capacity view.
                promoted_k = self._capacity_views.get(("k", lidx))
                if promoted_k is not None:
                    self._fast_k_caps[lidx] = promoted_k
        except BaseException:
            self.invalidate_fast_ar()
            raise

        self._fast_is_torch = is_torch_k0
        self._fast_ar_active = True
        self._fast_ar_dirty = False
        return True

    def append_ar_token_fast(self, layer_idx: int, k_new: Any, v_new: Any) -> tuple[Any, Any]:
        """Zero-overhead per-layer AR token append into pre-reserved `cap_view` (zero `ctypes`/stream/tag calls)."""
        kc = self._fast_k_caps[layer_idx]
        vc = self._fast_v_caps[layer_idx]
        if kc is None or vc is None or self._swapped_flag:
            return self.append_inplace(layer_idx, k_new, v_new)

        is_2d = k_new.ndim == 2
        delta = 1 if is_2d else int(k_new.shape[0])
        kl = self._fast_k_lens[layer_idx]
        vl = self._fast_v_lens[layer_idx]
        new_kl = kl + delta
        new_vl = vl + delta

        if new_kl > int(kc.shape[0]) or new_vl > int(vc.shape[0]):
            self.flush_fast_ar()
            try:
                prepared = self.prepare_fast_ar_decode(reserve_tokens=max(256, delta + 128))
            except (MemoryError, RuntimeError) as exc:
                low = str(exc).lower()
                if isinstance(exc, MemoryError) or ("out of memory" in low) or ("cuda_error_out_of_memory" in low):
                    self.invalidate_fast_ar()
                    return self.append_inplace(layer_idx, k_new, v_new)
                raise
            if not prepared:
                return self.append_inplace(layer_idx, k_new, v_new)
            kc = self._fast_k_caps[layer_idx]
            vc = self._fast_v_caps[layer_idx]
            kl = self._fast_k_lens[layer_idx]
            vl = self._fast_v_lens[layer_idx]
            new_kl = kl + delta
            new_vl = vl + delta

        if self._fast_is_torch:
            if is_2d:
                kc[kl].copy_(k_new)
                vc[vl].copy_(v_new)
            elif delta > 0:
                kc[kl:new_kl].copy_(k_new)
                vc[vl:new_vl].copy_(v_new)
        else:
            rhs_k = k_new.array if isinstance(k_new, _SimArrayKVTensor) else k_new
            rhs_v = v_new.array if isinstance(v_new, _SimArrayKVTensor) else v_new
            if is_2d:
                kc.array[kl] = rhs_k
                vc.array[vl] = rhs_v
            elif delta > 0:
                kc.array[kl:new_kl] = rhs_k
                vc.array[vl:new_vl] = rhs_v

        self._fast_k_lens[layer_idx] = new_kl
        self._fast_v_lens[layer_idx] = new_vl
        self._fast_ar_dirty = True
        return kc[:new_kl], vc[:new_vl]

    def get_layer_kv(self, layer_idx: int) -> tuple[Any | None, Any | None, int]:
        """Return `(key_tensor, value_tensor, seq_len)` for `layer_idx`, auto-swapping in if needed."""
        self.flush_fast_ar_if_dirty()
        lidx = int(layer_idx)
        self._touch_access()
        self._ensure_cow_parent_resident_if_any()
        if self.is_swapped:
            self.ensure_resident()
        k = dict.get(self.key_cache, lidx)
        v = dict.get(self.value_cache, lidx)
        ln = int(k.shape[0]) if k is not None else 0
        return k, v, ln

    def append_inplace(self, layer_idx: int, new_k: Any, new_v: Any) -> tuple[Any, Any]:
        """Append `[ΔL, H, D]` (or `[H, D]` single-step) K/V in-place without `torch.cat` reallocation."""
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        lidx = int(layer_idx)
        self._touch_access()
        self._ensure_cow_parent_resident_if_any()
        if self.is_swapped:
            self.ensure_resident()

        nk = _normalize_step_tensor(new_k)
        nv = _normalize_step_tensor(new_v)
        delta_len = int(nk.shape[0])
        prev_k = dict.get(self.key_cache, lidx)
        prev_v = dict.get(self.value_cache, lidx)

        if delta_len == 0:
            return (nk if prev_k is None else prev_k), (nv if prev_v is None else prev_v)

        if self.vmm is None or self._closed:
            fk = _concat_fallback(prev_k, nk)
            fv = _concat_fallback(prev_v, nv)
            dict.__setitem__(self.key_cache, lidx, fk)
            dict.__setitem__(self.value_cache, lidx, fv)
            return fk, fv

        had_k_len = ("k", lidx) in self._lengths
        old_k_len = int(prev_k.shape[0]) if prev_k is not None else int(self._lengths.get(("k", lidx), 0))
        had_k_region = ("k", lidx) in self._region_ids

        fk = self._append_single_kind_inplace("k", lidx, nk, prev_k)
        try:
            # Re-read `prev_v` after K append in case K promoted a shared layer page to dedicated regions.
            prev_v_cur = dict.get(self.value_cache, lidx)
            fv = self._append_single_kind_inplace("v", lidx, nv, prev_v_cur)
        except BaseException:
            # Atomic K/V rollback on V OOM/error: never leave `_lengths[("k", lidx)]` ahead of V,
            # and never leak a newly allocated dedicated K region (empty layer or CoW fork).
            if prev_k is None and old_k_len == 0:
                if not had_k_region:
                    try:
                        self._release_slot("k", lidx)
                    except Exception:
                        pass
                dict.__setitem__(self.key_cache, lidx, None)
                self._lengths.pop(("k", lidx), None)
            elif not had_k_region:
                try:
                    self._release_slot("k", lidx)
                except Exception:
                    pass
                dict.__setitem__(self.key_cache, lidx, prev_k)
                if had_k_len:
                    self._lengths[("k", lidx)] = old_k_len
                else:
                    self._lengths.pop(("k", lidx), None)
            else:
                if had_k_len or old_k_len > 0:
                    self._lengths[("k", lidx)] = old_k_len
                else:
                    self._lengths.pop(("k", lidx), None)
                cur_k = dict.get(self.key_cache, lidx)
                if cur_k is not None and int(cur_k.shape[0]) > old_k_len:
                    dict.__setitem__(self.key_cache, lidx, self._tag_owner(cur_k[:old_k_len]))
            raise
        dict.__setitem__(self.key_cache, lidx, fk)
        dict.__setitem__(self.value_cache, lidx, fv)
        return fk, fv

    append_kv_step = append_inplace

    def append_kv(
        self,
        layer_idx: int,
        k_new: Any,
        v_new: Any,
        *,
        update_past_key_values: bool = True,
        key_lens_out: list[int] | None = None,
    ) -> tuple[Any, Any]:
        """Single polymorphic append entry hiding fast-AR, swap-in, and closed/fallback checks."""
        lidx = int(layer_idx)
        if not update_past_key_values:
            cache_k, cache_v, _ = self.get_layer_kv(lidx)
            nk = _normalize_step_tensor(k_new)
            nv = _normalize_step_tensor(v_new)
            fk = _concat_fallback(cache_k, nk)
            fv = _concat_fallback(cache_v, nv)
            if key_lens_out is not None:
                key_lens_out.append(int(fk.shape[0]))
            return fk, fv

        if self._fast_ar_active and not self._closed and not self._swapped_flag:
            fk, fv = self.append_ar_token_fast(lidx, k_new, v_new)
        else:
            fk, fv = self.append_inplace(lidx, k_new, v_new)
        if key_lens_out is not None:
            key_lens_out.append(int(fk.shape[0]))
        return fk, fv

    def truncate(self, new_seq_len: int) -> None:
        """Truncate active KV sequence length across all layers in O(1) without reallocating VA."""
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        target = max(0, int(new_seq_len))
        self._ensure_cow_parent_resident_if_any()
        if self.is_swapped and target > 0:
            self.ensure_resident()
        if target == 0:
            eff_stream = self._resolve_stream_ptr(None)
            if (
                eff_stream == 0
                and self.vmm is not None
                and not getattr(self.vmm, "is_simulated", False)
                and _TORCH is not None
                and _TORCH.cuda.is_available()
                and _TORCH.cuda.is_initialized()
            ):
                try:
                    eff_stream = int(_TORCH.cuda.current_stream(int(getattr(self.vmm, "device", 0))).cuda_stream)
                except Exception:
                    pass
            for lidx in range(self.num_layers):
                dict.__setitem__(self.key_cache, lidx, None)
                dict.__setitem__(self.value_cache, lidx, None)
            self._capacity_views.clear()
            rids = list(set(self._region_ids.values()))
            self._region_ids.clear()
            self._region_caps.clear()
            self._mapped_bytes.clear()
            self._lengths.clear()
            self._row_bytes.clear()
            self._shared_layers.clear()
            self._swapped_flag = False
            self._c_evictable = False
            if rids and self.vmm is not None and not self._closed and not getattr(self.vmm, "_closed", False):
                batch_fn = getattr(self.vmm, "kv_regions_free_batch", None)
                if callable(batch_fn):
                    batch_fn(rids, stream_ptr=eff_stream)
                else:
                    for rid in rids:
                        self.vmm.kv_region_free(rid, stream_ptr=eff_stream)
            return
        for lidx in range(self.num_layers):
            for kind, mp in (("k", self.key_cache), ("v", self.value_cache)):
                cur = dict.get(mp, lidx)
                if cur is not None and int(cur.shape[0]) > target:
                    dict.__setitem__(mp, lidx, self._tag_owner(cur[:target]))
                if (kind, lidx) in self._lengths and int(self._lengths[(kind, lidx)]) > target:
                    self._lengths[(kind, lidx)] = target

    # ==================== Internal VMM Region & Capacity View Management ====================

    def _alloc_vmm_region(self, cap: int) -> int:
        if self._session_id > 0 and hasattr(self.vmm, "kv_session_create"):
            return int(self.vmm.kv_region_alloc(cap, session_id=self._session_id))
        return int(self.vmm.kv_region_alloc(cap))

    def _ensure_vmm_region_with_reclaim(
        self, rid: int, req_b: int, reclaim_hint: int, excl: tuple[int, ...], stream_ptr: int
    ) -> None:
        try:
            self.vmm.kv_region_ensure(rid, req_b, stream_ptr=stream_ptr)
        except (MemoryError, RuntimeError) as exc:
            low = str(exc).lower()
            is_oom = isinstance(exc, MemoryError) or ("out of memory" in low) or ("cuda_error_out_of_memory" in low)
            if not is_oom:
                raise
            # Under overflow-enabled operation (e.g., 40 GB BAGEL), PyTorch's caching allocator may hold
            # multi-GiB of unused VAE/DiT scratch blocks that hide free HBM from `cuMemCreate`.
            # Release unused PyTorch cache back to CUDA driver FIRST before swapping live thinking KV.
            if (
                bool(getattr(self.vmm, "allow_overflow", False))
                and not getattr(self.vmm, "is_simulated", False)
                and _TORCH is not None
                and _TORCH.cuda.is_available()
                and _TORCH.cuda.is_initialized()
            ):
                try:
                    dev_i = int(getattr(self.vmm, "device", 0))
                    unused_pt = max(
                        0,
                        int(_TORCH.cuda.memory_reserved(dev_i)) - int(_TORCH.cuda.memory_allocated(dev_i)),
                    )
                    if unused_pt >= 128 * MIB:
                        _TORCH.cuda.empty_cache()
                        try:
                            self.vmm.kv_region_ensure(rid, req_b, stream_ptr=stream_ptr)
                            return
                        except (MemoryError, RuntimeError) as retry_exc:
                            rlow = str(retry_exc).lower()
                            if not (
                                isinstance(retry_exc, MemoryError)
                                or ("out of memory" in rlow)
                                or ("cuda_error_out_of_memory" in rlow)
                            ):
                                raise
                except Exception:
                    pass
            if hasattr(self.vmm, "reclaim_thinking_kv_bytes"):
                reclaimed = self.vmm.reclaim_thinking_kv_bytes(
                    max(2 * MIB, reclaim_hint),
                    sync=True,
                    exclude_session_ids=excl,
                    stream=stream_ptr,
                )
                if reclaimed > 0:
                    self.vmm.kv_region_ensure(rid, req_b, stream_ptr=stream_ptr)
                else:
                    raise
            else:
                raise

    def _promote_shared_layer(
        self,
        layer_idx: int,
        trigger_kind: str,
        trigger_req_b: int,
        trigger_row_bytes: int,
        stream_ptr: int,
    ) -> int:
        """Promote a split-half shared 2 MiB layer to dedicated contiguous K and V VMM regions."""
        excl = self._exclude_session_ids()
        old_half_b = self._shared_layers[layer_idx]
        old_rid = self._region_ids.get(("k", layer_idx))
        if old_rid is None:
            old_rid = self._region_ids.get(("v", layer_idx))
        kinds_to_migrate = [
            k for k in ("k", "v") if k == trigger_kind or (k, layer_idx) in self._region_ids
        ]
        old_views = {
            k: dict.get(self.key_cache if k == "k" else self.value_cache, layer_idx)
            for k in kinds_to_migrate
        }
        old_lens = {k: int(self._lengths.get((k, layer_idx), 0)) for k in kinds_to_migrate}
        old_row_b = {
            k: max(
                1,
                int(trigger_row_bytes)
                if k == trigger_kind
                else int(self._row_bytes.get((k, layer_idx), trigger_row_bytes)),
            )
            for k in kinds_to_migrate
        }
        req_by_kind = {
            k: (
                int(trigger_req_b)
                if k == trigger_kind
                else max(1, old_lens[k] * old_row_b[k])
            )
            for k in kinds_to_migrate
        }
        cap_by_kind = {
            k: max(self.default_max_va_bytes, self.max_seq_len * old_row_b[k], req_by_kind[k] * 2)
            for k in kinds_to_migrate
        }

        new_rids: dict[str, int] = {}
        new_mapped_by_kind: dict[str, int] = {}
        new_cap_views: dict[str, Any] = {}
        saved_cap_views = {k: self._capacity_views.get((k, layer_idx)) for k in kinds_to_migrate}
        is_sim = bool(getattr(self.vmm, "is_simulated", False))

        try:
            for k in kinds_to_migrate:
                n_rid = self._alloc_vmm_region(cap_by_kind[k])
                new_rids[k] = n_rid
                self._ensure_vmm_region_with_reclaim(
                    n_rid, req_by_kind[k], req_by_kind[k], excl, stream_ptr
                )
                new_mapped_by_kind[k] = int(self.vmm.kv_region_mapped_bytes(n_rid))

            # Temporarily mark layer as dedicated so `_build_capacity_view` uses offset 0.
            del self._shared_layers[layer_idx]
            for k in kinds_to_migrate:
                ov = old_views[k]
                ol = old_lens[k]
                if ov is not None and ol > 0:
                    trailing = tuple(int(d) for d in ov.shape[1:])
                    ncv = self._build_capacity_view(
                        (k, layer_idx), new_rids[k], new_mapped_by_kind[k], old_row_b[k], trailing, ov
                    )
                    if ncv is not None:
                        self._copy_rows_into(ncv, 0, ol, ov[:ol], is_sim=is_sim)
                        new_cap_views[k] = ncv
                else:
                    self._capacity_views.pop((k, layer_idx), None)
        except BaseException:
            self._shared_layers[layer_idx] = old_half_b
            for k, prev_cv in saved_cap_views.items():
                if prev_cv is not None:
                    self._capacity_views[(k, layer_idx)] = prev_cv
                else:
                    self._capacity_views.pop((k, layer_idx), None)
            for n_rid in new_rids.values():
                try:
                    self.vmm.kv_region_free(n_rid, stream_ptr=stream_ptr)
                except Exception:
                    pass
            raise

        for k in kinds_to_migrate:
            k_key = (k, layer_idx)
            self._region_ids[k_key] = new_rids[k]
            self._region_caps[k_key] = cap_by_kind[k]
            self._mapped_bytes[k_key] = new_mapped_by_kind[k]
            self._row_bytes[k_key] = old_row_b[k]
            if k in new_cap_views:
                target_map = self.key_cache if k == "k" else self.value_cache
                dict.__setitem__(target_map, layer_idx, self._tag_owner(new_cap_views[k][: old_lens[k]]))
                if k == "k" and self._fast_k_caps[layer_idx] is not None:
                    self._fast_k_caps[layer_idx] = new_cap_views[k]
                elif k == "v" and self._fast_v_caps[layer_idx] is not None:
                    self._fast_v_caps[layer_idx] = new_cap_views[k]
        if old_rid is not None:
            self.vmm.kv_region_free(old_rid, stream_ptr=stream_ptr)
        return new_rids[trigger_kind]

    def _ensure_region(self, kind: str, layer_idx: int, needed_bytes: int, row_bytes: int, stream_ptr: int) -> int:
        key = (kind, layer_idx)
        req_b = max(1, int(needed_bytes))
        row_b = max(1, int(row_bytes))
        cached_mapped = self._mapped_bytes.get(key, 0)
        rid = self._region_ids.get(key)
        cur_cap = self._region_caps.get(key, 0)
        if rid is not None and not self.is_swapped and req_b <= cur_cap and cached_mapped >= req_b:
            return rid

        excl = self._exclude_session_ids()
        delta_b = max(0, req_b - cached_mapped)
        if delta_b > 0 and hasattr(self.vmm, "maybe_evict_thinking_kv_on_high_watermark"):
            self.vmm.maybe_evict_thinking_kv_on_high_watermark(
                sync=False,
                exclude_session_ids=excl,
                extra_needed_bytes=delta_b,
                stream=stream_ptr,
            )

        # Case 1: Layer is currently split-half shared on a single 2 MiB VMM page.
        if layer_idx in self._shared_layers:
            half_b = self._shared_layers[layer_idx]
            if req_b > half_b:
                return self._promote_shared_layer(layer_idx, kind, req_b, row_b, stream_ptr)
            peer_kind = "v" if kind == "k" else "k"
            shared_rid = rid if rid is not None else self._region_ids.get((peer_kind, layer_idx))
            if shared_rid is not None:
                min_gran = self._min_granularity_bytes()
                if int(self.vmm.kv_region_mapped_bytes(shared_rid)) < min_gran:
                    self._ensure_vmm_region_with_reclaim(shared_rid, min_gran, min_gran, excl, stream_ptr)
                self._region_ids[key] = shared_rid
                self._region_caps[key] = half_b
                self._mapped_bytes[key] = half_b
                self._row_bytes[key] = row_b
                return shared_rid
            # Shared rid was released earlier; clear stale marker and allocate fresh below.
            del self._shared_layers[layer_idx]

        if rid is not None and req_b > cur_cap:
            # Transparently grow VA reservation if a marathon multi-turn session exceeds initial max_seq_len.
            target_map = self.key_cache if kind == "k" else self.value_cache
            old_view = dict.get(target_map, layer_idx)
            old_len = int(self._lengths.get(key, 0))
            new_cap = max(self.default_max_va_bytes, req_b * 2, cur_cap * 2)
            saved_cap_view = self._capacity_views.get(key)
            new_rid = self._alloc_vmm_region(new_cap)
            try:
                self._ensure_vmm_region_with_reclaim(new_rid, req_b, req_b, excl, stream_ptr)
                new_mapped = int(self.vmm.kv_region_mapped_bytes(new_rid))
                if old_view is not None and old_len > 0:
                    trailing = tuple(int(d) for d in old_view.shape[1:])
                    is_sim = bool(getattr(self.vmm, "is_simulated", False))
                    new_cap_view = self._build_capacity_view(
                        key, new_rid, new_mapped, row_b, trailing, old_view
                    )
                    if new_cap_view is not None:
                        self._copy_rows_into(new_cap_view, 0, old_len, old_view[:old_len], is_sim=is_sim)
                        dict.__setitem__(target_map, layer_idx, self._tag_owner(new_cap_view[:old_len]))
                else:
                    self._capacity_views.pop(key, None)
            except BaseException:
                if saved_cap_view is not None:
                    self._capacity_views[key] = saved_cap_view
                else:
                    self._capacity_views.pop(key, None)
                self.vmm.kv_region_free(new_rid, stream_ptr=stream_ptr)
                raise
            self.vmm.kv_region_free(rid, stream_ptr=stream_ptr)
            self._region_ids[key] = new_rid
            self._region_caps[key] = new_cap
            self._mapped_bytes[key] = new_mapped
            self._row_bytes[key] = row_b
            return new_rid

        allocated_new = False
        if rid is None:
            # Split-half shared 2 MiB region: allocate ONE shared VMM page when neither K nor V
            # exists yet on `layer_idx` and `req_b <= half_b` (halves BAGEL floor 112 -> 56 MiB).
            peer_kind = "v" if kind == "k" else "k"
            min_gran = self._min_granularity_bytes()
            half_b = (min_gran // 2) & ~255
            if (
                (peer_kind, layer_idx) not in self._region_ids
                and half_b >= max(256, row_b)
                and req_b <= half_b
            ):
                shared_rid = self._alloc_vmm_region(min_gran)
                try:
                    self._ensure_vmm_region_with_reclaim(shared_rid, min_gran, min_gran, excl, stream_ptr)
                except BaseException:
                    self.vmm.kv_region_free(shared_rid, stream_ptr=stream_ptr)
                    raise
                self._shared_layers[layer_idx] = half_b
                self._region_ids[key] = shared_rid
                self._region_caps[key] = half_b
                self._mapped_bytes[key] = half_b
                self._row_bytes[key] = row_b
                return shared_rid

            cap = max(self.default_max_va_bytes, self.max_seq_len * row_b, req_b)
            rid = self._alloc_vmm_region(cap)
            allocated_new = True
            self._region_ids[key] = rid
            self._region_caps[key] = cap

        try:
            self._ensure_vmm_region_with_reclaim(rid, req_b, delta_b, excl, stream_ptr)
        except BaseException:
            if allocated_new:
                self._region_ids.pop(key, None)
                self._region_caps.pop(key, None)
                try:
                    self.vmm.kv_region_free(rid, stream_ptr=stream_ptr)
                except Exception:
                    pass
            raise

        self._mapped_bytes[key] = int(self.vmm.kv_region_mapped_bytes(rid))
        self._row_bytes[key] = row_b
        return rid

    def prealloc_layer_tensor(
        self,
        kind: str,
        layer_idx: int,
        shape: tuple[int, ...],
        dtype: Any,
    ) -> Any:
        """Pre-map VMM Arena-1 backing pages for `(kind, layer_idx)` and return the writable layer view."""
        assert _TORCH is not None
        lidx = int(layer_idx)
        key = (kind, lidx)
        seq_l = int(shape[0]) if shape else 0
        trailing = tuple(int(d) for d in shape[1:])
        elem_sz = int(_TORCH.empty((), dtype=dtype).element_size())
        row_elems = 1
        for d in trailing:
            row_elems *= int(d)
        row_b = max(1, row_elems * elem_sz)
        mp = self.key_cache if kind == "k" else self.value_cache
        if self.vmm is None:
            dev = f"cuda:{_TORCH.cuda.current_device()}" if _TORCH.cuda.is_available() else "cpu"
            t = _TORCH.empty(shape, dtype=dtype, device=dev)
            dict.__setitem__(mp, lidx, t)
            self._lengths[key] = seq_l
            return t
        sample = _TORCH.empty((0,), dtype=dtype, device="cpu")
        dev = f"cuda:{getattr(self.vmm, 'device', 0)}" if not getattr(self.vmm, "is_simulated", False) else "cpu"
        stream_ptr = _stream_ptr_for_device(dev)
        cap_view = self._get_or_grow_capacity_view(kind, lidx, max(1, seq_l), row_b, trailing, sample, stream_ptr)
        view = self._tag_owner(cap_view[:seq_l])
        dict.__setitem__(mp, lidx, view)
        self._lengths[key] = seq_l
        return view

    def _build_capacity_view(
        self,
        key: tuple[str, int],
        rid: int,
        mapped_b: int,
        row_bytes: int,
        trailing_shape: tuple[int, ...],
        sample_tensor: Any,
    ) -> Any:
        kind, lidx = key
        half_b = self._shared_layers.get(lidx)
        if half_b is not None:
            byte_offset = 0 if kind == "k" else half_b
            region_mapped_b = int(self.vmm.kv_region_mapped_bytes(rid))
            avail_b = max(0, min(half_b, region_mapped_b - byte_offset))
        else:
            byte_offset = 0
            region_mapped_b = int(mapped_b)
            avail_b = int(mapped_b)

        cap_tokens = max(1, avail_b // max(1, row_bytes))
        usable_bytes = cap_tokens * row_bytes
        is_sim = bool(getattr(self.vmm, "is_simulated", False))

        if not is_sim:
            if _TORCH is not None and _TORCH.is_tensor(sample_tensor):
                raw_u8 = self.vmm.kv_region_uint8_view(rid, region_mapped_b)
                sub_u8 = raw_u8[byte_offset : byte_offset + usable_bytes]
                cap_view = sub_u8.view(sample_tensor.dtype).reshape((cap_tokens, *trailing_shape))
                self._capacity_views[key] = cap_view
                return cap_view
            if _NP is not None and isinstance(sample_tensor, (_NP.ndarray, _GpuRawKVTensor)):
                va_ptr = int(self.vmm.kv_region_va(rid)) + byte_offset
                cap_view = _GpuRawKVTensor(
                    va_ptr,
                    (cap_tokens, *trailing_shape),
                    sample_tensor.dtype,
                    device=f"cuda:{getattr(self.vmm, 'device', 0)}",
                )
                self._capacity_views[key] = cap_view
                return cap_view
            return None

        raw_u8 = self.vmm.kv_region_uint8_view(rid, region_mapped_b)
        sub_u8 = raw_u8[byte_offset : byte_offset + usable_bytes]
        if _TORCH is not None and _TORCH.is_tensor(sample_tensor):
            cap_view = (
                _TORCH.frombuffer(sub_u8, dtype=_TORCH.uint8, count=usable_bytes)
                .view(sample_tensor.dtype)
                .reshape((cap_tokens, *trailing_shape))
            )
            self._capacity_views[key] = cap_view
            return cap_view
        if _NP is not None and isinstance(sample_tensor, (_NP.ndarray, _SimArrayKVTensor)):
            np_dt = sample_tensor.dtype
            elem_cnt = usable_bytes // int(_NP.dtype(np_dt).itemsize)
            arr = _NP.frombuffer(sub_u8, dtype=np_dt, count=elem_cnt).reshape((cap_tokens, *trailing_shape))
            cap_view = _SimArrayKVTensor(arr, device="cpu")
            self._capacity_views[key] = cap_view
            return cap_view
        return None

    def _get_or_grow_capacity_view(
        self,
        kind: str,
        layer_idx: int,
        needed_tokens: int,
        row_bytes: int,
        trailing_shape: tuple[int, ...],
        sample_tensor: Any,
        stream_ptr: int,
    ) -> Any:
        key = (kind, layer_idx)
        needed_bytes = max(1, needed_tokens * row_bytes)
        cap_view = self._capacity_views.get(key)
        if (
            cap_view is not None
            and not self.is_swapped
            and self._mapped_bytes.get(key, 0) >= needed_bytes
            and int(cap_view.shape[0]) >= needed_tokens
            and tuple(int(d) for d in cap_view.shape[1:]) == trailing_shape
            and cap_view.dtype == sample_tensor.dtype
        ):
            return cap_view

        rid = self._ensure_region(kind, layer_idx, needed_bytes, row_bytes, stream_ptr)
        mapped_b = self._mapped_bytes[key]
        return self._build_capacity_view(key, rid, mapped_b, row_bytes, trailing_shape, sample_tensor)

    def _refresh_layer_view_from_capacity(self, key: tuple[str, int], rid: int, mapped_b: int) -> None:
        kind, lidx = key
        target_map = self.key_cache if kind == "k" else self.value_cache
        cur = dict.get(target_map, lidx)
        seq_l = int(self._lengths.get(key, 0))
        row_b = int(self._row_bytes.get(key, 0))
        if cur is None or seq_l <= 0 or row_b <= 0 or mapped_b <= 0:
            return
        trailing = tuple(int(d) for d in cur.shape[1:])
        cap_view = self._build_capacity_view(key, rid, mapped_b, row_b, trailing, cur)
        if cap_view is not None:
            dict.__setitem__(target_map, lidx, self._tag_owner(cap_view[:seq_l]))

    @staticmethod
    def _copy_rows_into(cap_view: Any, start: int, end: int, src: Any, is_sim: bool) -> None:
        if _TORCH is not None and _TORCH.is_tensor(cap_view):
            rhs = src.detach().cpu() if is_sim else src
            cap_view[start:end].copy_(rhs)
            return
        if isinstance(cap_view, _GpuRawKVTensor):
            arr = src.to_numpy() if isinstance(src, _GpuRawKVTensor) else src
            cap_view[start:end].copy_from_numpy(arr)
            return
        if isinstance(cap_view, _SimArrayKVTensor):
            rhs_arr = src.array if isinstance(src, _SimArrayKVTensor) else src
            cap_view.array[start:end] = rhs_arr
            return
        raise TypeError(f"unsupported capacity view type: {type(cap_view)!r}")

    def _append_single_kind_inplace(self, kind: str, layer_idx: int, step_tensor: Any, prev_view: Any | None) -> Any:
        key = (kind, layer_idx)
        delta_len = int(step_tensor.shape[0])
        trailing = tuple(int(d) for d in step_tensor.shape[1:])
        elem_sz = int(step_tensor.element_size()) if hasattr(step_tensor, "element_size") else int(step_tensor.itemsize)
        numel = int(step_tensor.numel()) if hasattr(step_tensor, "numel") else int(step_tensor.size)
        row_bytes = max(1, (numel // max(1, delta_len)) * elem_sz)
        dev = getattr(step_tensor, "device", "cpu")
        stream_ptr = _stream_ptr_for_device(dev)
        is_sim = bool(getattr(self.vmm, "is_simulated", False))

        ext_owner: VmmNaiveCache | None = None
        ext_was_thinking = False
        ext_was_pinned = False
        if prev_view is not None:
            owner_ref = getattr(prev_view, "_vmm_owner_ref", None)
            if owner_ref is not None:
                owner = owner_ref()
                if owner is not None and owner is not self and not owner.is_closed:
                    ext_owner = owner
                    ext_was_thinking = owner.is_thinking
                    ext_was_pinned = owner.is_pinned_active
                    owner.mark_active()

        old_len = int(prev_view.shape[0]) if prev_view is not None else 0
        new_len = old_len + delta_len

        try:
            cap_view = self._get_or_grow_capacity_view(
                kind, layer_idx, new_len, row_bytes, trailing, step_tensor, stream_ptr
            )
            if cap_view is None:
                # Bare duck-typed mock tensor fallback
                self._lengths[key] = new_len
                return step_tensor

            if ext_owner is None and old_len > 0:
                target_map = self.key_cache if kind == "k" else self.value_cache
                prev_view = dict.get(target_map, layer_idx)
            elif ext_owner is not None and old_len > 0:
                target_map = ext_owner.key_cache if kind == "k" else ext_owner.value_cache
                ext_cur = dict.get(target_map, layer_idx)
                if ext_cur is not None:
                    prev_view = ext_cur[:old_len]

            # Copy-on-Write check: if `prev_view` does not already alias `cap_view`'s base VA (e.g., external CoW fork),
            # materialize `[0 : old_len]` into our private VMM region before writing `[old_len : new_len]`.
            if old_len > 0 and prev_view is not None:
                same_base = (
                    hasattr(prev_view, "data_ptr")
                    and hasattr(cap_view, "data_ptr")
                    and int(prev_view.data_ptr()) == int(cap_view.data_ptr())
                )
                if not same_base:
                    self._copy_rows_into(cap_view, 0, old_len, prev_view, is_sim=is_sim)

            self._copy_rows_into(cap_view, old_len, new_len, step_tensor, is_sim=is_sim)
        finally:
            if ext_owner is not None:
                if ext_was_thinking:
                    ext_owner.mark_thinking(trigger_watermark_check=False)
                else:
                    ext_owner._sync_vmm_pinned(ext_was_pinned)
        self._lengths[key] = new_len
        out_view = self._tag_owner(cap_view[:new_len])
        if is_sim and _TORCH is not None and _TORCH.is_tensor(step_tensor) and step_tensor.device.type != "cpu":
            return out_view.to(step_tensor.device)
        return out_view

    def _store_layer_tensor(self, kind: str, layer_idx: int, tensor: Any, prev_view: Any | None) -> Any:
        key = (kind, layer_idx)
        owner_ref = getattr(tensor, "_vmm_owner_ref", None)
        foreign_owner = owner_ref() if owner_ref is not None else None
        if getattr(tensor, "_vmm_external_ro", False) or (foreign_owner is not None and foreign_owner is not self):
            if foreign_owner is not None and foreign_owner is not self:
                self._cow_parent_ref = owner_ref
            self._lengths[key] = int(tensor.shape[0])
            return tensor

        seq_len = int(tensor.shape[0])
        if seq_len == 0:
            self._lengths[key] = 0
            return tensor

        owner_ref = getattr(tensor, "_vmm_owner_ref", None)
        if owner_ref is not None:
            owner = owner_ref()
            if owner is not None and owner is not self and not owner.is_closed and owner.is_swapped:
                owner.ensure_resident()

        trailing = tuple(int(d) for d in tensor.shape[1:])
        elem_sz = (
            int(tensor.element_size())
            if hasattr(tensor, "element_size")
            else (int(tensor.itemsize) if hasattr(tensor, "itemsize") else 2)
        )
        numel = (
            int(tensor.numel())
            if hasattr(tensor, "numel")
            else (int(tensor.size) if hasattr(tensor, "size") else (seq_len * 512))
        )
        total_bytes = numel * elem_sz
        row_bytes = max(1, total_bytes // max(1, seq_len))
        dev = getattr(tensor, "device", "cpu")
        stream_ptr = _stream_ptr_for_device(dev)
        is_sim = bool(getattr(self.vmm, "is_simulated", False))

        cap_view = self._get_or_grow_capacity_view(
            kind, layer_idx, seq_len, row_bytes, trailing, tensor, stream_ptr
        )
        if cap_view is None:
            self._lengths[key] = seq_len
            return tensor

        va_typed = self._tag_owner(cap_view[:seq_len])
        already_aliased = (
            hasattr(tensor, "data_ptr")
            and hasattr(va_typed, "data_ptr")
            and int(tensor.data_ptr()) == int(va_typed.data_ptr())
            and getattr(tensor, "stride", lambda: None)() == va_typed.stride()
        )
        if not already_aliased:
            self._copy_rows_into(cap_view, 0, seq_len, tensor, is_sim=is_sim)

        self._lengths[key] = seq_len
        if is_sim and _TORCH is not None and _TORCH.is_tensor(tensor) and tensor.device.type != "cpu":
            return va_typed.to(tensor.device)
        return va_typed

    def _release_slot(self, kind: str, layer_idx: int) -> None:
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        key = (kind, layer_idx)
        target_map = self.key_cache if kind == "k" else self.value_cache
        cur = dict.get(target_map, layer_idx)
        eff_stream = _stream_ptr_for_device(getattr(cur, "device", "cpu")) if cur is not None else self._resolve_stream_ptr(None)
        dict.__setitem__(target_map, layer_idx, None)
        self._lengths.pop(key, None)
        self._mapped_bytes.pop(key, None)
        self._row_bytes.pop(key, None)
        self._capacity_views.pop(key, None)
        rid = self._region_ids.pop(key, None)
        self._region_caps.pop(key, None)
        still_referenced = rid is not None and rid in self._region_ids.values()
        if not still_referenced:
            self._shared_layers.pop(layer_idx, None)
            if rid is not None and self.vmm is not None and not self._closed and not getattr(self.vmm, "_closed", False):
                self.vmm.kv_region_free(rid, stream_ptr=eff_stream)
        if not self._region_ids:
            self._swapped_flag = False
            self._c_evictable = False

    def close(self, *, stream_ptr: int | None = None) -> None:
        if self._closed:
            return
        self._fast_ar_dirty = False
        self._fast_ar_active = False
        for lidx in range(self._num_layers):
            self._fast_k_caps[lidx] = None
            self._fast_v_caps[lidx] = None
        eff_stream = self._resolve_stream_ptr(stream_ptr)
        if (
            stream_ptr is None
            and eff_stream == 0
            and self.vmm is not None
            and not getattr(self.vmm, "is_simulated", False)
            and _TORCH is not None
            and _TORCH.cuda.is_available()
            and _TORCH.cuda.is_initialized()
        ):
            try:
                eff_stream = int(_TORCH.cuda.current_stream(int(getattr(self.vmm, "device", 0))).cuda_stream)
            except Exception:
                pass
        self._closed = True
        self._is_pinned_active = False
        self._is_thinking = False
        self._c_evictable = False
        self._cow_parent_ref = None
        for lidx in range(self.num_layers):
            dict.__setitem__(self.key_cache, lidx, None)
            dict.__setitem__(self.value_cache, lidx, None)
        self._capacity_views.clear()
        if self.vmm is not None and not getattr(self.vmm, "_closed", False):
            rids = list(set(self._region_ids.values()))
            if rids:
                batch_fn = getattr(self.vmm, "kv_regions_free_batch", None)
                if callable(batch_fn):
                    try:
                        batch_fn(rids, stream_ptr=eff_stream)
                    except Exception:
                        for rid in rids:
                            try:
                                self.vmm.kv_region_free(rid, stream_ptr=eff_stream)
                            except Exception:
                                pass
                else:
                    for rid in rids:
                        try:
                            self.vmm.kv_region_free(rid, stream_ptr=eff_stream)
                        except Exception:
                            pass
            if self._session_id > 0 and hasattr(self.vmm, "kv_session_destroy"):
                try:
                    self.vmm.kv_session_destroy(self._session_id)
                except Exception:
                    pass
        self._session_id = 0
        self._region_ids.clear()
        self._region_caps.clear()
        self._mapped_bytes.clear()
        self._row_bytes.clear()
        self._lengths.clear()
        self._shared_layers.clear()
        self._swapped_flag = False


__all__ = ["DEFAULT_MAX_KV_TOKENS", "VmmNaiveCache"]
