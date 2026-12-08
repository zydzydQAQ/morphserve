"""Contiguous-VA `VmmNaiveCache` backed by `TriPoolVMM` Arena-1 `2 MiB` physical pages with in-place append & async Host Pinned swap."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import contextmanager
import ctypes
import math
import time
from typing import Any
import weakref

from morphserve._core import cuda_memcpy_dtoh, cuda_memcpy_htod

from .allocator_scope import AllocatorScopeController
from .device_probe import CudaGpuDeviceProbe
from .oom import is_oom_exception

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


_is_vmm_oom_exc = is_oom_exception


class _SimArrayKVTensor:
    """Zero-copy NumPy-backed tensor view over `SimulatedTriPoolBackend` fixed `mmap` VA."""

    def __init__(self, arr: Any, device: str = "cpu") -> None:
        self.array, self.shape, self.dtype, self.device, self._vmm_external_ro = arr, tuple(int(d) for d in arr.shape), arr.dtype, device, False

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
        self._va_ptr, self.shape, self.dtype, self.device, self._vmm_external_ro = int(va_ptr), tuple(int(d) for d in shape), _NP.dtype(np_dtype), device, False
        self._dev_idx = int(str(device).split(":")[1]) if ":" in str(device) else 0

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def data_ptr(self) -> int:
        return self._va_ptr

    def element_size(self) -> int:
        return int(self.dtype.itemsize)

    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    def stride(self) -> tuple[int, ...]:
        if not self.shape:
            return ()
        st = [1] * len(self.shape)
        for i in range(len(self.shape) - 2, -1, -1):
            st[i] = st[i + 1] * self.shape[i + 1]
        return tuple(st)

    @property
    def row_bytes(self) -> int:
        return self.element_size() if (not self.shape or self.shape[0] == 0) else (self.numel() // self.shape[0]) * self.element_size()

    def __getitem__(self, slc: slice) -> "_GpuRawKVTensor":
        if not isinstance(slc, slice):
            raise TypeError("_GpuRawKVTensor supports row-slice indexing")
        start, stop, step = slc.indices(self.shape[0])
        if step != 1:
            raise ValueError("_GpuRawKVTensor requires contiguous step=1 slicing")
        return _GpuRawKVTensor(self._va_ptr + start * self.row_bytes, (max(0, stop - start), *self.shape[1:]), self.dtype, device=self.device)

    def copy_from_numpy(self, arr: Any) -> None:
        assert _NP is not None
        contig = _NP.ascontiguousarray(arr, dtype=self.dtype)
        if int(contig.nbytes) > 0:
            cuda_memcpy_htod(self._dev_idx, self._va_ptr, int(contig.ctypes.data), int(contig.nbytes))

    def to_numpy(self) -> Any:
        assert _NP is not None
        out = _NP.empty(self.shape, dtype=self.dtype)
        if int(out.nbytes) > 0:
            cuda_memcpy_dtoh(self._dev_idx, int(out.ctypes.data), self._va_ptr, int(out.nbytes))
        return out


class _VmmLayerTensorMap(dict):
    """Custom per-layer tensor dict intercepting `NaiveCache` reads & writes with auto swap-in."""

    def __init__(self, owner: "VmmNaiveCache", kind: str) -> None:
        super().__init__()
        self._owner, self._kind = owner, kind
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
            self._owner._bump_mutation_gen()
            return
        owner_ref = getattr(value, "_vmm_owner_ref", None)
        if self._owner.vmm is None:
            foreign = owner_ref() if owner_ref is not None else None
            if foreign is not None and foreign is not self._owner:
                self._owner._cow_parent_ref = owner_ref
                if hasattr(foreign, "register_cow_child"):
                    foreign.register_cow_child(self._owner)
            super().__setitem__(lidx, value)
            self._owner._bump_mutation_gen()
            return
        if self._owner.is_swapped:
            self._owner.ensure_resident()
        super().__setitem__(lidx, self._owner._store_layer_tensor(self._kind, lidx, value, super().get(lidx)))
        self._owner._bump_mutation_gen()


def _normalize_step_tensor(t: Any) -> Any:
    ndim = getattr(t, "ndim", len(t.shape) if hasattr(t, "shape") else None)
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
        return _SimArrayKVTensor(_NP.concatenate([old_t.array, new_t.array if isinstance(new_t, _SimArrayKVTensor) else _NP.asarray(new_t)], axis=0), device=old_t.device)
    if _NP is not None and isinstance(old_t, _NP.ndarray):
        return _NP.concatenate([old_t, _NP.asarray(new_t)], axis=0)
    raise TypeError(f"unsupported fallback concat tensor type: {type(old_t)!r}")


class VmmNaiveCache:
    """Model-agnostic paged KV cache growing K/V tensors in-place on `TriPoolVMM` Arena 1."""

    _compat_subclasses: dict[tuple[type, Any, Any], type] = {}
    _base_cache_cls: type | None = None
    _kv_compat: Any = None

    def __init__(self, num_layers: int, vmm: Any = None, max_seq_len: int = DEFAULT_MAX_KV_TOKENS, max_row_bytes: int = 1024) -> None:
        self._num_layers, self.vmm = int(num_layers), vmm
        self.max_seq_len = max(128, int(max_seq_len))
        self.default_max_va_bytes = max(2 * MIB, self.max_seq_len * int(max_row_bytes))
        self.key_values_lens: list[int] | None = None
        self._cow_shared_prefix_len, self._cow_origin_id = 0, None

        self._region_ids: dict[tuple[str, int], int] = {}
        self._region_caps: dict[tuple[str, int], int] = {}
        self._mapped_bytes: dict[tuple[str, int], int] = {}
        self._row_bytes: dict[tuple[str, int], int] = {}
        self._lengths: dict[tuple[str, int], int] = {}
        self._capacity_views: dict[tuple[str, int], Any] = {}
        self._shared_layers: dict[int, int] = {}
        self._cached_min_gran_bytes: int | None = None
        self._fast_k_caps: list[Any] = [None] * self._num_layers
        self._fast_v_caps: list[Any] = [None] * self._num_layers
        self._fast_k_lens: list[int] = [0] * self._num_layers
        self._fast_v_lens: list[int] = [0] * self._num_layers
        self._fast_ar_active = self._fast_ar_dirty = self._fast_is_torch = False

        self._swapped_flag = self._c_evictable = self._is_thinking = self._is_pinned_active = self._closed = False
        self._mutation_gen: int = 0
        self._last_access_mono = time.monotonic()
        self._self_ref: weakref.ReferenceType["VmmNaiveCache"] = weakref.ref(self)
        self._cow_parent_ref: weakref.ReferenceType["VmmNaiveCache"] | None = None
        self._cow_children: list[tuple[weakref.ref[Any], int | None]] = []
        self.key_cache, self.value_cache = _VmmLayerTensorMap(self, "k"), _VmmLayerTensorMap(self, "v")
        self._session_id = int(self.vmm.kv_session_create()) if (self.vmm is not None and hasattr(self.vmm, "kv_session_create")) else 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _vmm_live(self) -> bool:
        return (not self._closed) and self.vmm is not None and (not getattr(self.vmm, "_closed", False))

    def _sync_vmm_pinned(self, pinned: bool) -> None:
        self._is_pinned_active = bool(pinned)
        if self._session_id > 0 and self._vmm_live() and hasattr(self.vmm, "kv_session_set_pinned"):
            self.vmm.kv_session_set_pinned(self._session_id, bool(pinned))

    def pin_without_swap_in(self, pinned: bool) -> None:
        """Pin or unpin the VMM session without triggering host-to-GPU swap-in (`ADOPT-3` direct migration)."""
        self._sync_vmm_pinned(bool(pinned))

    def collect_direct_stream_views(self, target_dev: Any) -> tuple[list[list[Any] | None], list[Any], int] | None:
        """Collect flat uint8 views directly from host-swapped VMM slabs + resident VRAM without swap-in.

        Handles dedicated per-(layer, K/V) regions AND split-half `_shared_layers` (`[0:k_bytes]` for K,
        `[half_b:half_b+v_bytes]` for V). Caller MUST hold `pin_without_swap_in(True)` until streaming ends.
        """
        if not self._vmm_live() or not callable(getattr(self.vmm, "kv_region_host_swap_view", None)) or _TORCH is None:
            return None
        self.flush_fast_ar_if_dirty()
        layer_specs: list[list[Any] | None] = []
        views: list[Any] = []
        total_bytes = 0

        def _host_u8(addr: int, nbytes: int) -> Any:
            if nbytes <= 0:
                return _TORCH.empty((0,), dtype=_TORCH.uint8)
            return _TORCH.frombuffer((ctypes.c_uint8 * nbytes).from_address(int(addr)), dtype=_TORCH.uint8)

        def _dev_u8(t: Any) -> Any:
            src = t.detach()
            if target_dev is not None and src.device != target_dev:
                src = src.to(target_dev)
            return (src if src.is_contiguous() else src.contiguous()).view(_TORCH.uint8).reshape(-1)

        for lidx in range(self._num_layers):
            k, v = dict.get(self.key_cache, lidx), dict.get(self.value_cache, lidx)
            if k is None or v is None:
                layer_specs.append(None)
                continue
            k_bytes, v_bytes = int(k.numel() * k.element_size()), int(v.numel() * v.element_size())
            layer_specs.append([list(k.shape), list(v.shape), str(k.dtype).replace("torch.", "")])

            half_b = self._shared_layers.get(lidx)
            if half_b is not None:
                rid = self._region_ids.get(("k", lidx))
                if rid is None:
                    rid = self._region_ids.get(("v", lidx))
                hv = self.vmm.kv_region_host_swap_view(rid) if rid is not None else None
                if hv is not None:
                    host_ptr, valid_b = hv
                    if k_bytes > half_b or (v_bytes > 0 and half_b + v_bytes > valid_b) or (v_bytes == 0 and k_bytes > valid_b):
                        return None
                    views.extend((_host_u8(host_ptr, k_bytes), _host_u8(host_ptr + half_b, v_bytes)))
                    total_bytes += k_bytes + v_bytes
                    continue
                if rid is not None and self.vmm.kv_region_is_swapped(rid):
                    return None
                for t in (k, v):
                    u8 = _dev_u8(t)
                    views.append(u8)
                    total_bytes += int(u8.numel())
                continue

            for kind, t, nb in (("k", k, k_bytes), ("v", v, v_bytes)):
                rid = self._region_ids.get((kind, lidx))
                hv = self.vmm.kv_region_host_swap_view(rid) if rid is not None else None
                if hv is not None:
                    host_ptr, valid_b = hv
                    if nb > valid_b:
                        return None
                    views.append(_host_u8(host_ptr, nb))
                    total_bytes += nb
                else:
                    if rid is not None and self.vmm.kv_region_is_swapped(rid):
                        return None
                    u8 = _dev_u8(t)
                    views.append(u8)
                    total_bytes += int(u8.numel())
        return layer_specs, views, int(total_bytes)

    def _touch_access(self) -> None:
        self._last_access_mono = time.monotonic()
        if self._session_id > 0 and self._vmm_live() and hasattr(self.vmm, "kv_session_touch"):
            self.vmm.kv_session_touch(self._session_id)

    def _tag_owner(self, view: Any) -> Any:
        try:
            view._vmm_owner_ref = self._self_ref
        except Exception:
            pass
        return view

    def _ensure_cow_parent_resident_if_any(self) -> None:
        pref = getattr(self, "_cow_parent_ref", None)
        parent = pref() if pref is not None else None
        if parent is not None and parent is not self and not parent.is_closed and parent.is_swapped:
            parent.ensure_resident()

    def _bump_mutation_gen(self) -> None:
        self._mutation_gen += 1

    @property
    def mutation_gen(self) -> int:
        return self._mutation_gen

    def register_cow_child(self, child_cache: Any, prefix_len: int | None = None) -> None:
        """Register a CoW child cache via weakref so parent VA reallocations rebind its slices before freeing old VA."""
        if child_cache is None or child_cache is self:
            return
        eff_pref = None if prefix_len is None else max(0, int(prefix_len))
        alive: list[tuple[weakref.ref[Any], int | None]] = []
        found = False
        for ref, old_pref in self._cow_children:
            obj = ref()
            if obj is None or getattr(obj, "_closed", False):
                continue
            if obj is child_cache:
                alive.append((ref, eff_pref if eff_pref is not None else old_pref))
                found = True
            else:
                alive.append((ref, old_pref))
        if not found:
            alive.append((weakref.ref(child_cache), eff_pref))
        self._cow_children = alive

    def _rebind_registered_cow_children(
        self,
        layer_idx: int | None = None,
        *,
        kinds: Iterable[str] = ("k", "v"),
        old_ptrs: dict[tuple[str, int], int] | None = None,
    ) -> None:
        """Atomically rebind alive CoW children whose views alias old VAs before freeing old VMM regions."""
        if not self._cow_children:
            return
        kind_tuple = tuple(kinds)
        alive: list[tuple[weakref.ref[Any], int | None]] = []
        for ref, reg_pref in self._cow_children:
            child = ref()
            if child is None or getattr(child, "_closed", False):
                continue
            alive.append((ref, reg_pref))
            if child is self:
                continue
            c_num_layers = int(getattr(child, "num_layers", self._num_layers))
            layers = (int(layer_idx),) if layer_idx is not None else range(min(self._num_layers, c_num_layers))
            child_mutated = False
            for lidx in layers:
                if lidx < 0 or lidx >= c_num_layers:
                    continue
                for k in kind_tuple:
                    p_map = self.key_cache if k == "k" else self.value_cache
                    p_tensor = dict.get(p_map, lidx)
                    if p_tensor is None:
                        continue
                    c_map = getattr(child, "key_cache" if k == "k" else "value_cache", None)
                    if c_map is None:
                        continue
                    c_tensor = dict.get(c_map, lidx) if isinstance(c_map, dict) else c_map[lidx]
                    if c_tensor is None:
                        continue
                    oref = getattr(c_tensor, "_vmm_owner_ref", None)
                    owned_by_self = oref is not None and oref() is self
                    if not owned_by_self:
                        if old_ptrs is not None and (k, lidx) in old_ptrs and hasattr(c_tensor, "data_ptr"):
                            if int(c_tensor.data_ptr()) != old_ptrs[(k, lidx)]:
                                continue
                        else:
                            continue
                    if (
                        hasattr(c_tensor, "data_ptr")
                        and hasattr(p_tensor, "data_ptr")
                        and int(c_tensor.data_ptr()) == int(p_tensor.data_ptr())
                    ):
                        continue
                    c_len = min(int(c_tensor.shape[0]), int(p_tensor.shape[0]))
                    if reg_pref is not None:
                        c_len = min(c_len, int(reg_pref))
                    new_view = self._tag_owner(p_tensor[:c_len])
                    if getattr(c_tensor, "_vmm_external_ro", False):
                        try:
                            new_view._vmm_external_ro = True
                        except Exception:
                            pass
                    if isinstance(c_map, dict):
                        dict.__setitem__(c_map, lidx, new_view)
                    else:
                        c_map[lidx] = new_view
                    if isinstance(child, VmmNaiveCache):
                        if (k, lidx) not in child._region_ids:
                            child._lengths[(k, lidx)] = c_len
                        fast_arr = child._fast_k_caps if k == "k" else child._fast_v_caps
                        if 0 <= lidx < len(fast_arr):
                            fast_arr[lidx] = None
                    child_mutated = True
            if child_mutated and isinstance(child, VmmNaiveCache):
                child._bump_mutation_gen()
        self._cow_children = alive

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

    def _resolve_free_stream_ptr(self, stream_ptr: int | None) -> int:
        eff_stream = self._resolve_stream_ptr(stream_ptr)
        if stream_ptr is None and eff_stream == 0 and self.vmm is not None and not getattr(self.vmm, "is_simulated", False) and _TORCH is not None and _TORCH.cuda.is_available() and _TORCH.cuda.is_initialized():
            try:
                return int(_TORCH.cuda.current_stream(int(getattr(self.vmm, "device", 0))).cuda_stream)
            except Exception:
                pass
        return eff_stream

    def _exclude_session_ids(self) -> tuple[int, ...]:
        return (self._session_id,) if self._session_id > 0 else ()

    @property
    def session_id(self) -> int:
        return self._session_id

    @property
    def is_swapped(self) -> bool:
        if self._swapped_flag:
            return True
        if self._closed or self.vmm is None or not self._region_ids:
            return False
        # Perf B4: O(1) session-level query avoids 56-region FFI loop
        if self._session_id > 0:
            any_swapped_fn = getattr(self.vmm, "kv_session_any_swapped", None)
            if callable(any_swapped_fn):
                ans = any_swapped_fn(self._session_id)
                if ans is not None:
                    if ans:
                        self._swapped_flag = True
                        return True
                    return False
        if not hasattr(self.vmm, "kv_region_is_swapped"):
            return False
        if any(self.vmm.kv_region_is_swapped(rid) for rid in set(self._region_ids.values())):
            self._swapped_flag = True
            return True
        return False

    is_swapped_out = is_swapped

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
        if self._closed or self.vmm is None or not self._region_ids or not hasattr(self.vmm, "kv_region_swapped_bytes"):
            return 0
        return sum(int(self.vmm.kv_region_swapped_bytes(rid)) for rid in set(self._region_ids.values()))

    def swapped_aligned_bytes(self) -> int:
        """Return exact granularity-aligned HBM bytes required to restore all currently swapped regions."""
        if self._closed or self.vmm is None or not self._region_ids:
            return 0
        is_swapped_fn = getattr(self.vmm, "kv_region_is_swapped", None)
        swapped_bytes_fn = getattr(self.vmm, "kv_region_swapped_bytes", None)
        if not (callable(is_swapped_fn) and callable(swapped_bytes_fn)):
            return 0
        min_gran = max(1, self._min_granularity_bytes())
        return sum(
            max(min_gran, ((max(0, int(swapped_bytes_fn(rid))) + min_gran - 1) // min_gran) * min_gran)
            for rid in set(self._region_ids.values())
            if is_swapped_fn(rid)
        )

    @property
    def seq_lens(self) -> int:
        return self.peek_seq_len(0)

    @property
    def mapped_bytes(self) -> int:
        return sum(int(self.vmm.kv_region_mapped_bytes(rid)) for rid in set(self._region_ids.values())) if self._vmm_live() else 0

    @property
    def allocated_regions(self) -> int:
        return len(set(self._region_ids.values()))

    def peek_seq_len(self, layer_idx: int = 0) -> int:
        lidx = int(layer_idx)
        if self._fast_ar_dirty and 0 <= lidx < self._num_layers:
            return int(self._fast_k_lens[lidx])
        if ("k", lidx) in self._lengths:
            return int(self._lengths[("k", lidx)])
        k = dict.get(self.key_cache, lidx)
        return int(k.shape[0]) if k is not None else 0

    def peek_layer_kv(self, layer_idx: int) -> tuple[Any | None, Any | None]:
        if self._fast_ar_dirty:
            self.flush_fast_ar()
        lidx = int(layer_idx)
        return dict.get(self.key_cache, lidx), dict.get(self.value_cache, lidx)

    def logical_bytes(self) -> int:
        if self.is_swapped:
            return self.swapped_bytes
        if self._fast_ar_dirty:
            self.flush_fast_ar()
        seen, untracked = {}, 0
        for lidx in range(self._num_layers):
            for t in (dict.get(self.key_cache, lidx), dict.get(self.value_cache, lidx)):
                if t is None:
                    continue
                nb = int(t.numel() * t.element_size()) if hasattr(t, "numel") else int(t.nbytes)
                if hasattr(t, "data_ptr"):
                    seen[int(t.data_ptr())] = max(seen.get(int(t.data_ptr()), 0), nb)
                else:
                    untracked += nb
        return sum(seen.values()) + untracked

    def set_fast_ar_mode(self, enabled: bool, *, reserve_tokens: int = 128) -> None:
        if enabled:
            if not self._fast_ar_active and self.uses_vmm_backing and not self.is_swapped:
                self.prepare_fast_ar_decode(reserve_tokens=reserve_tokens)
        else:
            self.invalidate_fast_ar()

    def flush_fast_ar_if_dirty(self) -> None:
        if self._fast_ar_dirty:
            self.flush_fast_ar()

    @classmethod
    def create_with_compat(
        cls,
        compat: Any,
        num_layers: int,
        vmm: Any = None,
        max_seq_len: int = DEFAULT_MAX_KV_TOKENS,
    ) -> "VmmNaiveCache":
        """Instantiate a `VmmNaiveCache` subclass bound to an injected `KvCacheCompat` adapter or base class."""
        if isinstance(compat, type):
            base_cls = compat
            eff_compat: Any = None
            key: tuple[type, Any, Any] = (base_cls, None, None)
        else:
            base_cls = compat.base_cls
            eff_compat = compat
            key = (base_cls, getattr(compat, "merge_fn", None), getattr(compat, "from_object_fn", None))
        sub_cls = cls._compat_subclasses.get(key)
        if sub_cls is None:
            sub_cls = type(
                "CompatVmmNaiveCache",
                (cls, base_cls),
                {"_base_cache_cls": base_cls, "_kv_compat": eff_compat},
            )
            cls._compat_subclasses[key] = sub_cls
        return sub_cls(num_layers, vmm=vmm, max_seq_len=max_seq_len)

    @classmethod
    def create_for_bagel(cls, naive_cache_cls: type, num_layers: int, vmm: Any = None, max_seq_len: int = DEFAULT_MAX_KV_TOKENS) -> "VmmNaiveCache":
        """Thin compatibility alias over `create_with_compat`."""
        return cls.create_with_compat(naive_cache_cls, num_layers, vmm=vmm, max_seq_len=max_seq_len)

    def __deepcopy__(self, memo: dict[int, Any]) -> "VmmNaiveCache":
        self.flush_fast_ar_if_dirty()
        was_pinned, was_thinking = self._is_pinned_active, self._is_thinking
        self.mark_active()
        dup = type(self)(self.num_layers, vmm=self.vmm, max_seq_len=self.max_seq_len)
        dup.mark_active()
        memo[id(self)] = dup
        try:
            self._ensure_cow_parent_resident_if_any()
            if self.is_swapped:
                self.ensure_resident()
            dup.key_values_lens = list(self.key_values_lens) if self.key_values_lens is not None else None
            dup._cow_shared_prefix_len, dup._cow_origin_id = self._cow_shared_prefix_len, self._cow_origin_id
            for lidx in range(self.num_layers):
                for src_m, dst_m in ((self.key_cache, dup.key_cache), (self.value_cache, dup.value_cache)):
                    t = dict.get(src_m, lidx)
                    if t is not None:
                        dst_m[lidx] = t.clone() if (self.vmm is None and hasattr(t, "clone")) else t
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

    @classmethod
    def merge(cls, caches: list[Any]) -> Any:
        compat = getattr(cls, "_kv_compat", None)
        if compat is not None and callable(getattr(compat, "merge_fn", None)):
            return compat.merge_fn(caches)
        base_cls = getattr(cls, "_base_cache_cls", None)
        if base_cls is not None and callable(getattr(base_cls, "merge", None)):
            return base_cls.merge(caches)
        for item in caches:
            item_compat = getattr(type(item), "_kv_compat", None)
            if item_compat is not None and callable(getattr(item_compat, "merge_fn", None)):
                return item_compat.merge_fn(caches)
            item_base = getattr(type(item), "_base_cache_cls", None)
            if item_base is not None and callable(getattr(item_base, "merge", None)):
                return item_base.merge(caches)
        raise RuntimeError("VmmNaiveCache.merge requires a compat-bound subclass via create_with_compat() or create_for_bagel()")

    @staticmethod
    def split_with_zeros(tensor: Any, lengths: list[int]) -> list[Any | None]:
        expected = sum(ln for ln in lengths if ln > 0)
        if int(tensor.shape[0]) != expected:
            raise ValueError(f"tensor dim 0 ({tensor.shape[0]}) != sum of nonzero lengths ({expected})")
        res, off = [], 0
        for ln in lengths:
            res.append(tensor[off : off + ln] if ln > 0 else None)
            if ln > 0:
                off += ln
        return res

    @classmethod
    def from_object(cls, obj: Any) -> Any:
        if isinstance(obj, cls):
            return obj
        compat = getattr(cls, "_kv_compat", None)
        if compat is not None and callable(getattr(compat, "from_object_fn", None)):
            return compat.from_object_fn(obj)
        base_cls = getattr(cls, "_base_cache_cls", None)
        if base_cls is not None and callable(getattr(base_cls, "from_object", None)):
            return base_cls.from_object(obj)
        raise RuntimeError("VmmNaiveCache.from_object requires a compat-bound subclass via create_with_compat() or create_for_bagel()")

    def _min_granularity_bytes(self) -> int:
        if self._cached_min_gran_bytes is None:
            gran = 2 * MIB
            if self.vmm is not None and hasattr(self.vmm, "stats_dict"):
                try:
                    gran = max(2 * MIB, int(self.vmm.stats_dict().get("min_granularity_bytes", 2 * MIB)))
                except Exception:
                    pass
            self._cached_min_gran_bytes = gran
        return self._cached_min_gran_bytes

    def _rid_to_keys_map(self) -> dict[int, list[tuple[str, int]]]:
        mapping: dict[int, list[tuple[str, int]]] = {}
        for k, r in self._region_ids.items():
            mapping.setdefault(r, []).append(k)
        return mapping

    def _valid_bytes_for_rid(self, rid: int, keys: Sequence[tuple[str, int]] | None = None) -> int:
        eff_keys = keys if keys is not None else [k for k, r in self._region_ids.items() if r == rid]
        if not eff_keys:
            return 0
        lidx0 = eff_keys[0][1]
        half_b = self._shared_layers.get(lidx0)
        if half_b is not None:
            kv_b = int(self._lengths.get(("k", lidx0), 0)) * int(self._row_bytes.get(("k", lidx0), 0))
            vv_b = int(self._lengths.get(("v", lidx0), 0)) * int(self._row_bytes.get(("v", lidx0), 0))
            return (half_b + vv_b) if vv_b > 0 else kv_b
        return int(self._lengths.get(eff_keys[0], 0)) * int(self._row_bytes.get(eff_keys[0], 0))

    def _effective_slot_mapped_bytes(self, key: tuple[str, int], region_mapped_b: int) -> int:
        half_b = self._shared_layers.get(key[1])
        return min(half_b, max(0, int(region_mapped_b))) if half_b is not None else max(0, int(region_mapped_b))

    def _collect_resident_rids_and_valid_bytes(self) -> tuple[list[int], list[int]]:
        rids, vbytes = [], []
        if not self._vmm_live():
            return rids, vbytes
        is_swapped_fn = getattr(self.vmm, "kv_region_is_swapped", None)
        for rid, keys in self._rid_to_keys_map().items():
            if callable(is_swapped_fn) and is_swapped_fn(rid):
                continue
            rids.append(int(rid))
            vbytes.append(self._valid_bytes_for_rid(rid, keys))
        return rids, vbytes

    def _refresh_mapped_views(self, rids_filter: set[int] | None = None) -> None:
        for key, rid in list(self._region_ids.items()):
            slot_mapped = self._effective_slot_mapped_bytes(key, int(self.vmm.kv_region_mapped_bytes(rid)))
            self._mapped_bytes[key] = slot_mapped
            if rids_filter is None or rid in rids_filter:
                self._refresh_layer_view_from_capacity(key, rid, slot_mapped)
        self._rebind_registered_cow_children()

    def _rollback_failed_swap_in_vmm_state(self, *, prev_pinned: bool, prev_thinking: bool, prev_c_evictable: bool) -> None:
        self._is_pinned_active, self._is_thinking, self._c_evictable = prev_pinned, prev_thinking, prev_c_evictable
        if not self._vmm_live():
            return
        if callable(getattr(self.vmm, "flush_kv_swaps", None)):
            try:
                self.vmm.flush_kv_swaps()
            except Exception:
                pass
        if self._session_id > 0:
            if prev_thinking and hasattr(self.vmm, "kv_session_mark_thinking"):
                try:
                    rids, vbytes = self._collect_resident_rids_and_valid_bytes()
                    self._c_evictable = bool(rids)
                    self.vmm.kv_session_mark_thinking(self._session_id, rids, vbytes, trigger_watermark=False, stream_ptr=0)
                except Exception:
                    pass
            elif not prev_pinned and hasattr(self.vmm, "kv_session_set_pinned"):
                try:
                    self.vmm.kv_session_set_pinned(self._session_id, False)
                except Exception:
                    pass

    def mark_active(self, stream_ptr: int | None = None) -> None:
        self.flush_fast_ar_if_dirty()
        prev = (self._is_pinned_active, self._is_thinking, self._c_evictable)
        self._is_pinned_active, self._is_thinking = True, False
        self._touch_access()
        try:
            self._ensure_cow_parent_resident_if_any()
            if self._closed or self.vmm is None:
                return
            eff_s = self._resolve_stream_ptr(stream_ptr)
            if self._session_id > 0 and hasattr(self.vmm, "kv_session_mark_active"):
                was_swapped_pre = self.is_swapped
                swapped_in_rc = self.vmm.kv_session_mark_active(self._session_id, stream_ptr=eff_s)
                self._c_evictable = False
                swapped_in_n = int(swapped_in_rc) if isinstance(swapped_in_rc, int) else 0
                # Bug A8.3: refresh mapped views if swapped prior OR if C++ swapped in any regions
                # during the pre-lock race window (`swapped_in_n > 0` or mapped-bytes drift).
                need_refresh = bool(was_swapped_pre or swapped_in_n > 0 or self._swapped_flag)
                if not need_refresh and (prev[1] or prev[2]) and self._region_ids:
                    for key, rid in self._region_ids.items():
                        cur_m = self._effective_slot_mapped_bytes(key, int(self.vmm.kv_region_mapped_bytes(rid)))
                        if cur_m != self._mapped_bytes.get(key, 0):
                            need_refresh = True
                            break
                if need_refresh:
                    self._refresh_mapped_views()
                    self._swapped_flag = False
                    self._bump_mutation_gen()
                return
            if self.is_swapped:
                self.ensure_resident(stream_ptr=stream_ptr)
        except BaseException:
            self._rollback_failed_swap_in_vmm_state(prev_pinned=prev[0], prev_thinking=prev[1], prev_c_evictable=prev[2])
            raise

    def mark_thinking(self, trigger_watermark_check: bool = True, stream_ptr: int | None = None) -> int:
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        self._is_pinned_active, self._is_thinking = False, True
        if self._closed or self.vmm is None:
            return 0
        if self._session_id > 0 and hasattr(self.vmm, "kv_session_mark_thinking"):
            rids, vbytes = self._collect_resident_rids_and_valid_bytes()
            if rids:
                self._c_evictable = True
            return int(self.vmm.kv_session_mark_thinking(self._session_id, rids, vbytes, trigger_watermark=bool(trigger_watermark_check), stream_ptr=self._resolve_stream_ptr(stream_ptr)))
        return 0

    mark_inactive = mark_thinking

    @contextmanager
    def active_turn_scope(self, mark_thinking_on_exit: bool = True, stream_ptr: int | None = None):
        self.mark_active(stream_ptr=stream_ptr)
        try:
            yield self
        finally:
            if mark_thinking_on_exit:
                self.mark_thinking(trigger_watermark_check=True, stream_ptr=stream_ptr)
            else:
                self._sync_vmm_pinned(False)

    def swap_out_async(self, stream_ptr: int | None = None) -> int:
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        if not self._vmm_live() or not self._region_ids:
            return 0
        eff_stream, gran = self._resolve_stream_ptr(stream_ptr), self._min_granularity_bytes()
        reclaimed, any_swapped = 0, False
        for rid, keys in self._rid_to_keys_map().items():
            if self.vmm.kv_region_is_swapped(rid):
                any_swapped = True
                for k in keys:
                    self._mapped_bytes[k] = 0
                continue
            pages = int(self.vmm.kv_region_swap_out_async(rid, self._valid_bytes_for_rid(rid, keys), stream_ptr=eff_stream))
            if pages > 0 or self.vmm.kv_region_is_swapped(rid):
                any_swapped = True
                for k in keys:
                    self._mapped_bytes[k] = 0
            reclaimed += pages * gran
        if any_swapped:
            self._c_evictable, self._swapped_flag = False, True
            self._bump_mutation_gen()
        return reclaimed

    def swap_in_async(self, stream_ptr: int | None = None) -> int:
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        if not self._vmm_live() or not self.is_swapped:
            return 0
        was = (self._is_pinned_active, self._is_thinking, self._c_evictable)
        eff_stream, failed = self._resolve_stream_ptr(stream_ptr), False
        try:
            rid_to_keys = self._rid_to_keys_map()
            swapped_rids = {rid for rid in rid_to_keys if self.vmm.kv_region_is_swapped(rid)}
            restored = 0
            if self._session_id > 0 and hasattr(self.vmm, "kv_session_mark_active"):
                self.vmm.kv_session_mark_active(self._session_id, stream_ptr=eff_stream)
                restored = sum(int(self.vmm.kv_region_mapped_bytes(rid)) for rid in swapped_rids)
                self._refresh_mapped_views(swapped_rids)
            else:
                gran, restored_rids = self._min_granularity_bytes(), set()
                try:
                    for rid in rid_to_keys:
                        pages = int(self.vmm.kv_region_swap_in_async(rid, stream_ptr=eff_stream))
                        restored += pages * gran
                        if (rid in swapped_rids) or pages > 0:
                            restored_rids.add(rid)
                except BaseException:
                    # Bug A8.4: roll back partially restored regions in non-session swap-in
                    for done_rid in restored_rids:
                        if done_rid in swapped_rids:
                            try:
                                self.vmm.kv_region_swap_out_async(
                                    done_rid,
                                    self._valid_bytes_for_rid(done_rid, rid_to_keys.get(done_rid)),
                                    stream_ptr=eff_stream,
                                )
                                for k in rid_to_keys.get(done_rid, ()):
                                    self._mapped_bytes[k] = 0
                            except Exception:
                                pass
                    self._swapped_flag = True
                    raise
                self._refresh_mapped_views(restored_rids)
            self._c_evictable = self._swapped_flag = self._is_thinking = False
            self._touch_access()
            self._bump_mutation_gen()
            return restored
        except BaseException:
            failed = True
            self._rollback_failed_swap_in_vmm_state(prev_pinned=was[0], prev_thinking=was[1], prev_c_evictable=was[2])
            raise
        finally:
            if not failed:
                self._sync_vmm_pinned(was[0])

    def ensure_resident(self, stream_ptr: int | None = None) -> bool:
        """Ensure this cache (and any CoW parent) is resident in GPU HBM before bulk reads."""
        self._ensure_cow_parent_resident_if_any()
        if not self.is_swapped:
            return False
        self.swap_in_async(stream_ptr=stream_ptr)
        return True

    # ==================== In-Place Single-Step & Polymorphic Append API ====================

    def flush_fast_ar(self) -> None:
        if not self._fast_ar_dirty:
            return
        self._fast_ar_dirty = False
        if self._closed:
            return
        for lidx in range(self._num_layers):
            for kind, caps, lens, mp in (("k", self._fast_k_caps, self._fast_k_lens, self.key_cache), ("v", self._fast_v_caps, self._fast_v_lens, self.value_cache)):
                c = caps[lidx]
                if c is not None:
                    ln = int(lens[lidx])
                    self._lengths[(kind, lidx)] = ln
                    dict.__setitem__(mp, lidx, self._tag_owner(c[:ln]))
        self._touch_access()

    def invalidate_fast_ar(self) -> None:
        self.flush_fast_ar_if_dirty()
        self._fast_ar_active = False
        self._fast_k_caps = [None] * self._num_layers
        self._fast_v_caps = [None] * self._num_layers

    def prepare_fast_ar_decode(self, reserve_tokens: int = 128) -> bool:
        self.flush_fast_ar_if_dirty()
        if not self._vmm_live():
            self._fast_ar_active = False
            return False
        self._touch_access()
        self._ensure_cow_parent_resident_if_any()
        if self.is_swapped:
            self.ensure_resident()
        prev_k0 = dict.get(self.key_cache, 0)
        is_torch_k0 = bool(prev_k0 is not None and _TORCH is not None and _TORCH.is_tensor(prev_k0))
        is_sim_k0 = bool(prev_k0 is not None and _NP is not None and isinstance(prev_k0, (_NP.ndarray, _SimArrayKVTensor)))
        if not (is_torch_k0 or is_sim_k0):
            self._fast_ar_active = False
            return False
        stream_ptr, is_sim, extra = _stream_ptr_for_device(getattr(prev_k0, "device", "cpu")), bool(getattr(self.vmm, "is_simulated", False)), max(16, int(reserve_tokens))
        try:
            for lidx in range(self._num_layers):
                for kind, target_map, caps_arr, lens_arr in (("k", self.key_cache, self._fast_k_caps, self._fast_k_lens), ("v", self.value_cache, self._fast_v_caps, self._fast_v_lens)):
                    prev = dict.get(target_map, lidx)
                    ok_type = (_TORCH is not None and _TORCH.is_tensor(prev)) if is_torch_k0 else (_NP is not None and isinstance(prev, (_NP.ndarray, _SimArrayKVTensor)))
                    if prev is None or not ok_type:
                        self.invalidate_fast_ar()
                        return False
                    oref = getattr(prev, "_vmm_owner_ref", None)
                    ext = oref() if oref is not None else None
                    if ext is not None and ext is not self and not ext.is_closed and ext.is_swapped:
                        ext.ensure_resident()
                    old_len, trailing = int(prev.shape[0]), tuple(int(d) for d in prev.shape[1:])
                    row_b = max(1, (math.prod(trailing) if trailing else 1) * (int(prev.element_size()) if hasattr(prev, "element_size") else int(prev.itemsize)))
                    cap_view = self._get_or_grow_capacity_view(kind, lidx, old_len + extra, row_b, trailing, prev, stream_ptr)
                    cap_ok = (cap_view is not None and (_TORCH is not None and _TORCH.is_tensor(cap_view) and cap_view.device == prev.device)) if is_torch_k0 else isinstance(cap_view, _SimArrayKVTensor)
                    if not cap_ok:
                        self.invalidate_fast_ar()
                        return False
                    cur_prev = dict.get(target_map, lidx)
                    if cur_prev is not None:
                        prev = cur_prev
                    same_base = hasattr(prev, "data_ptr") and hasattr(cap_view, "data_ptr") and int(prev.data_ptr()) == int(cap_view.data_ptr())
                    if old_len > 0 and not same_base:
                        self._copy_rows_into(cap_view, 0, old_len, prev[:old_len], is_sim=is_sim)
                        dict.__setitem__(target_map, lidx, self._tag_owner(cap_view[:old_len]))
                    self._lengths[(kind, lidx)], caps_arr[lidx], lens_arr[lidx] = old_len, cap_view, old_len
                if self._capacity_views.get(("k", lidx)) is not None:
                    self._fast_k_caps[lidx] = self._capacity_views[("k", lidx)]
        except BaseException:
            self.invalidate_fast_ar()
            raise
        self._fast_is_torch, self._fast_ar_active, self._fast_ar_dirty = is_torch_k0, True, False
        return True

    def append_ar_token_fast(self, layer_idx: int, k_new: Any, v_new: Any) -> tuple[Any, Any]:
        kc, vc = self._fast_k_caps[layer_idx], self._fast_v_caps[layer_idx]
        if kc is None or vc is None or self._swapped_flag:
            return self.append_inplace(layer_idx, k_new, v_new)
        is_2d = k_new.ndim == 2
        delta = 1 if is_2d else int(k_new.shape[0])
        kl, vl = self._fast_k_lens[layer_idx], self._fast_v_lens[layer_idx]
        new_kl, new_vl = kl + delta, vl + delta
        if new_kl > int(kc.shape[0]) or new_vl > int(vc.shape[0]):
            self.flush_fast_ar()
            try:
                prepared = self.prepare_fast_ar_decode(reserve_tokens=max(256, delta + 128))
            except (MemoryError, RuntimeError) as exc:
                if is_oom_exception(exc):
                    self.invalidate_fast_ar()
                    return self.append_inplace(layer_idx, k_new, v_new)
                raise
            if not prepared:
                return self.append_inplace(layer_idx, k_new, v_new)
            kc, vc = self._fast_k_caps[layer_idx], self._fast_v_caps[layer_idx]
            kl, vl = self._fast_k_lens[layer_idx], self._fast_v_lens[layer_idx]
            new_kl, new_vl = kl + delta, vl + delta
        if self._fast_is_torch:
            if is_2d:
                kc[kl].copy_(k_new)
                vc[vl].copy_(v_new)
            elif delta > 0:
                kc[kl:new_kl].copy_(k_new)
                vc[vl:new_vl].copy_(v_new)
        else:
            rk = k_new.array if isinstance(k_new, _SimArrayKVTensor) else k_new
            rv = v_new.array if isinstance(v_new, _SimArrayKVTensor) else v_new
            if is_2d:
                kc.array[kl], vc.array[vl] = rk, rv
            elif delta > 0:
                kc.array[kl:new_kl], vc.array[vl:new_vl] = rk, rv
        self._fast_k_lens[layer_idx], self._fast_v_lens[layer_idx], self._fast_ar_dirty = new_kl, new_vl, True
        if delta > 0:
            self._bump_mutation_gen()
        return kc[:new_kl], vc[:new_vl]

    def get_layer_kv(self, layer_idx: int) -> tuple[Any | None, Any | None, int]:
        self.flush_fast_ar_if_dirty()
        lidx = int(layer_idx)
        self._touch_access()
        self._ensure_cow_parent_resident_if_any()
        if self.is_swapped:
            self.ensure_resident()
        k, v = dict.get(self.key_cache, lidx), dict.get(self.value_cache, lidx)
        return k, v, (int(k.shape[0]) if k is not None else 0)

    def append_inplace(self, layer_idx: int, new_k: Any, new_v: Any) -> tuple[Any, Any]:
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        lidx = int(layer_idx)
        self._touch_access()
        self._ensure_cow_parent_resident_if_any()
        if self.is_swapped:
            self.ensure_resident()
        nk, nv = _normalize_step_tensor(new_k), _normalize_step_tensor(new_v)
        prev_k, prev_v = dict.get(self.key_cache, lidx), dict.get(self.value_cache, lidx)
        if int(nk.shape[0]) == 0:
            return (nk if prev_k is None else prev_k), (nv if prev_v is None else prev_v)
        if self.vmm is None or self._closed:
            fk, fv = _concat_fallback(prev_k, nk), _concat_fallback(prev_v, nv)
            dict.__setitem__(self.key_cache, lidx, fk)
            dict.__setitem__(self.value_cache, lidx, fv)
            self._bump_mutation_gen()
            return fk, fv

        had_k_len, had_k_region = ("k", lidx) in self._lengths, ("k", lidx) in self._region_ids
        old_k_len = int(prev_k.shape[0]) if prev_k is not None else int(self._lengths.get(("k", lidx), 0))
        fk = self._append_single_kind_inplace("k", lidx, nk, prev_k)
        try:
            fv = self._append_single_kind_inplace("v", lidx, nv, dict.get(self.value_cache, lidx))
        except BaseException:
            if not had_k_region:
                try:
                    self._release_slot("k", lidx)
                except Exception:
                    pass
                dict.__setitem__(self.key_cache, lidx, None if (prev_k is None and old_k_len == 0) else prev_k)
                if had_k_len and not (prev_k is None and old_k_len == 0):
                    self._lengths[("k", lidx)] = old_k_len
                else:
                    self._lengths.pop(("k", lidx), None)
            else:
                if had_k_len or old_k_len > 0:
                    self._lengths[("k", lidx)] = old_k_len
                else:
                    self._lengths.pop(("k", lidx), None)
                cur_k = dict.get(self.key_cache, lidx)
                if prev_k is None and old_k_len == 0:
                    dict.__setitem__(self.key_cache, lidx, None)
                elif cur_k is not None and int(cur_k.shape[0]) > old_k_len:
                    dict.__setitem__(self.key_cache, lidx, self._tag_owner(cur_k[:old_k_len]))
            raise
        dict.__setitem__(self.key_cache, lidx, fk)
        dict.__setitem__(self.value_cache, lidx, fv)
        self._bump_mutation_gen()
        return fk, fv

    append_kv_step = append_inplace

    def append_kv(self, layer_idx: int, k_new: Any, v_new: Any, *, update_past_key_values: bool = True, key_lens_out: list[int] | None = None) -> tuple[Any, Any]:
        lidx = int(layer_idx)
        if not update_past_key_values:
            ck, cv, _ = self.get_layer_kv(lidx)
            fk, fv = _concat_fallback(ck, _normalize_step_tensor(k_new)), _concat_fallback(cv, _normalize_step_tensor(v_new))
        elif self._fast_ar_active and not self._closed and not self._swapped_flag:
            fk, fv = self.append_ar_token_fast(lidx, k_new, v_new)
        else:
            fk, fv = self.append_inplace(lidx, k_new, v_new)
        if key_lens_out is not None:
            key_lens_out.append(int(fk.shape[0]))
        return fk, fv

    def _free_rids_batch(self, rids: list[int], eff_stream: int, *, swallow_errors: bool = False) -> None:
        if not rids or self.vmm is None or getattr(self.vmm, "_closed", False):
            return
        batch_fn = getattr(self.vmm, "kv_regions_free_batch", None)
        if callable(batch_fn):
            try:
                batch_fn(rids, stream_ptr=eff_stream)
                return
            except Exception:
                if not swallow_errors:
                    raise
        for rid in rids:
            try:
                self.vmm.kv_region_free(rid, stream_ptr=eff_stream)
            except Exception:
                if not swallow_errors:
                    raise

    def _clear_layer_metadata(self) -> list[int]:
        for lidx in range(self.num_layers):
            dict.__setitem__(self.key_cache, lidx, None)
            dict.__setitem__(self.value_cache, lidx, None)
        rids = list(set(self._region_ids.values()))
        for d in (self._capacity_views, self._region_ids, self._region_caps, self._mapped_bytes, self._lengths, self._row_bytes, self._shared_layers):
            d.clear()
        self._swapped_flag = self._c_evictable = False
        return rids

    def truncate(self, new_seq_len: int) -> None:
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        target = max(0, int(new_seq_len))
        self._ensure_cow_parent_resident_if_any()
        if self.is_swapped and target > 0:
            self.ensure_resident()
        if target == 0:
            eff_stream = self._resolve_free_stream_ptr(None)
            rids = self._clear_layer_metadata()
            if not self._closed:
                self._free_rids_batch(rids, eff_stream, swallow_errors=False)
            self._bump_mutation_gen()
            return
        truncated_any = False
        for lidx in range(self.num_layers):
            for kind, mp in (("k", self.key_cache), ("v", self.value_cache)):
                cur = dict.get(mp, lidx)
                if cur is not None and int(cur.shape[0]) > target:
                    dict.__setitem__(mp, lidx, self._tag_owner(cur[:target]))
                    truncated_any = True
                if (kind, lidx) in self._lengths and int(self._lengths[(kind, lidx)]) > target:
                    self._lengths[(kind, lidx)] = target
                    truncated_any = True
        if truncated_any:
            self._bump_mutation_gen()

    def _alloc_vmm_region(self, cap: int) -> int:
        return int(self.vmm.kv_region_alloc(cap, session_id=self._session_id)) if (self._session_id > 0 and hasattr(self.vmm, "kv_session_create")) else int(self.vmm.kv_region_alloc(cap))

    def _ensure_vmm_region_with_reclaim(self, rid: int, req_b: int, reclaim_hint: int, excl: tuple[int, ...], stream_ptr: int) -> None:
        try:
            self.vmm.kv_region_ensure(rid, req_b, stream_ptr=stream_ptr)
        except (MemoryError, RuntimeError) as exc:
            if not is_oom_exception(exc):
                raise
            if bool(getattr(self.vmm, "allow_overflow", False)):
                try:
                    coord = getattr(self.vmm, "_budget_coordinator", None) or getattr(self.vmm, "_allocator_controller", None)
                    flushed_cache = False
                    if coord is not None and callable(getattr(coord, "release_torch_cache", None)):
                        alloc_obj = getattr(coord, "allocator", coord)
                        reason = "kv_cache_vmm_oom_overflow"
                        before_calls = int(getattr(alloc_obj, "empty_cache_calls_by_reason", {}).get(reason, 0))
                        released = int(
                            coord.release_torch_cache(
                                reason,
                                min_unused_bytes=128 * MIB,
                                record_hwm=False,
                                allow_inside_pool=False,
                            )
                        )
                        after_calls = int(getattr(alloc_obj, "empty_cache_calls_by_reason", {}).get(reason, 0))
                        flushed_cache = bool(released > 0 or after_calls > before_calls)
                    elif (
                        not getattr(self.vmm, "is_simulated", False)
                        and _TORCH is not None
                        and _TORCH.cuda.is_available()
                        and _TORCH.cuda.is_initialized()
                    ):
                        dev_i = int(getattr(self.vmm, "device", 0))
                        ctrl = AllocatorScopeController(probe=CudaGpuDeviceProbe(device_index=dev_i))
                        ctrl.release_torch_cache(
                            "kv_cache_vmm_oom_overflow",
                            min_unused_bytes=128 * MIB,
                            record_hwm=False,
                            allow_inside_pool=False,
                        )
                        flushed_cache = bool(ctrl.empty_cache_calls_by_reason.get("kv_cache_vmm_oom_overflow", 0) > 0)
                    if flushed_cache:
                        try:
                            self.vmm.kv_region_ensure(rid, req_b, stream_ptr=stream_ptr)
                            return
                        except (MemoryError, RuntimeError) as rexc:
                            if not is_oom_exception(rexc):
                                raise
                except Exception:
                    pass
            if hasattr(self.vmm, "reclaim_thinking_kv_bytes") and self.vmm.reclaim_thinking_kv_bytes(max(2 * MIB, reclaim_hint), sync=True, exclude_session_ids=excl, stream=stream_ptr) > 0:
                self.vmm.kv_region_ensure(rid, req_b, stream_ptr=stream_ptr)
            else:
                raise

    def _promote_shared_layer(self, layer_idx: int, trigger_kind: str, trigger_req_b: int, trigger_row_bytes: int, stream_ptr: int) -> int:
        excl, old_half_b = self._exclude_session_ids(), self._shared_layers[layer_idx]
        old_rid = self._region_ids.get(("k", layer_idx))
        if old_rid is None:
            old_rid = self._region_ids.get(("v", layer_idx))
        kinds = [k for k in ("k", "v") if k == trigger_kind or (k, layer_idx) in self._region_ids]
        old_views = {k: dict.get(self.key_cache if k == "k" else self.value_cache, layer_idx) for k in kinds}
        old_ptrs: dict[tuple[str, int], int] = {
            (k, layer_idx): int(ov.data_ptr())
            for k, ov in old_views.items()
            if ov is not None and hasattr(ov, "data_ptr")
        }
        old_lens = {k: int(self._lengths.get((k, layer_idx), 0)) for k in kinds}
        old_row_b = {k: max(1, int(trigger_row_bytes) if k == trigger_kind else int(self._row_bytes.get((k, layer_idx), trigger_row_bytes))) for k in kinds}
        req_by = {k: (int(trigger_req_b) if k == trigger_kind else max(1, old_lens[k] * old_row_b[k])) for k in kinds}
        cap_by = {k: max(self.default_max_va_bytes, self.max_seq_len * old_row_b[k], req_by[k] * 2) for k in kinds}
        new_rids, new_mapped, new_cvs, saved_cvs = {}, {}, {}, {k: self._capacity_views.get((k, layer_idx)) for k in kinds}
        is_sim = bool(getattr(self.vmm, "is_simulated", False))
        try:
            for k in kinds:
                new_rids[k] = self._alloc_vmm_region(cap_by[k])
                self._ensure_vmm_region_with_reclaim(new_rids[k], req_by[k], req_by[k], excl, stream_ptr)
                new_mapped[k] = int(self.vmm.kv_region_mapped_bytes(new_rids[k]))
            del self._shared_layers[layer_idx]
            for k in kinds:
                ov, ol = old_views[k], old_lens[k]
                if ov is not None and ol > 0:
                    ncv = self._build_capacity_view((k, layer_idx), new_rids[k], new_mapped[k], old_row_b[k], tuple(int(d) for d in ov.shape[1:]), ov)
                    if ncv is not None:
                        self._copy_rows_into(ncv, 0, ol, ov[:ol], is_sim=is_sim)
                        new_cvs[k] = ncv
                else:
                    self._capacity_views.pop((k, layer_idx), None)
        except BaseException:
            self._shared_layers[layer_idx] = old_half_b
            for k, prev_cv in saved_cvs.items():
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
        for k in kinds:
            kk = (k, layer_idx)
            self._region_ids[kk], self._region_caps[kk], self._mapped_bytes[kk], self._row_bytes[kk] = new_rids[k], cap_by[k], new_mapped[k], old_row_b[k]
            fast_arr = self._fast_k_caps if k == "k" else self._fast_v_caps
            if k in new_cvs:
                dict.__setitem__(self.key_cache if k == "k" else self.value_cache, layer_idx, self._tag_owner(new_cvs[k][: old_lens[k]]))
                if fast_arr[layer_idx] is not None:
                    fast_arr[layer_idx] = new_cvs[k]
            else:
                # Bug A2: clear any stale capacity view when `old_lens[k] == 0` so no dangling VA survives
                fast_arr[layer_idx] = None
        # Bug A2: atomically rebind every alive CoW child to new VAs BEFORE freeing `old_rid`
        self._rebind_registered_cow_children(layer_idx=layer_idx, kinds=kinds, old_ptrs=old_ptrs)
        self._bump_mutation_gen()
        if old_rid is not None:
            self.vmm.kv_region_free(old_rid, stream_ptr=stream_ptr)
        return new_rids[trigger_kind]

    def _ensure_region(self, kind: str, layer_idx: int, needed_bytes: int, row_bytes: int, stream_ptr: int) -> int:
        key, req_b, row_b = (kind, layer_idx), max(1, int(needed_bytes)), max(1, int(row_bytes))
        cached_mapped, rid, cur_cap = self._mapped_bytes.get(key, 0), self._region_ids.get(key), self._region_caps.get(key, 0)
        if rid is not None and not self.is_swapped and req_b <= cur_cap and cached_mapped >= req_b:
            return rid

        excl, delta_b = self._exclude_session_ids(), max(0, req_b - cached_mapped)
        if delta_b > 0 and hasattr(self.vmm, "maybe_evict_thinking_kv_on_high_watermark"):
            self.vmm.maybe_evict_thinking_kv_on_high_watermark(sync=False, exclude_session_ids=excl, extra_needed_bytes=delta_b, stream=stream_ptr)

        if layer_idx in self._shared_layers:
            half_b = self._shared_layers[layer_idx]
            if req_b > half_b:
                return self._promote_shared_layer(layer_idx, kind, req_b, row_b, stream_ptr)
            shared_rid = rid if rid is not None else self._region_ids.get(("v" if kind == "k" else "k", layer_idx))
            if shared_rid is not None:
                min_gran = self._min_granularity_bytes()
                if int(self.vmm.kv_region_mapped_bytes(shared_rid)) < min_gran:
                    self._ensure_vmm_region_with_reclaim(shared_rid, min_gran, min_gran, excl, stream_ptr)
                self._region_ids[key], self._region_caps[key], self._mapped_bytes[key], self._row_bytes[key] = shared_rid, half_b, half_b, row_b
                return shared_rid
            del self._shared_layers[layer_idx]

        if rid is not None and req_b > cur_cap:
            target_map = self.key_cache if kind == "k" else self.value_cache
            old_view, old_len = dict.get(target_map, layer_idx), int(self._lengths.get(key, 0))
            old_ptrs: dict[tuple[str, int], int] = (
                {(kind, layer_idx): int(old_view.data_ptr())}
                if (old_view is not None and hasattr(old_view, "data_ptr"))
                else {}
            )
            new_cap, saved_cv = max(self.default_max_va_bytes, req_b * 2, cur_cap * 2), self._capacity_views.get(key)
            new_rid = self._alloc_vmm_region(new_cap)
            ncv: Any = None
            try:
                self._ensure_vmm_region_with_reclaim(new_rid, req_b, req_b, excl, stream_ptr)
                new_mapped = int(self.vmm.kv_region_mapped_bytes(new_rid))
                if old_view is not None and old_len > 0:
                    ncv = self._build_capacity_view(key, new_rid, new_mapped, row_b, tuple(int(d) for d in old_view.shape[1:]), old_view)
                    if ncv is not None:
                        self._copy_rows_into(ncv, 0, old_len, old_view[:old_len], is_sim=bool(getattr(self.vmm, "is_simulated", False)))
                        dict.__setitem__(target_map, layer_idx, self._tag_owner(ncv[:old_len]))
                else:
                    self._capacity_views.pop(key, None)
            except BaseException:
                if saved_cv is not None:
                    self._capacity_views[key] = saved_cv
                else:
                    self._capacity_views.pop(key, None)
                self.vmm.kv_region_free(new_rid, stream_ptr=stream_ptr)
                raise
            fast_arr = self._fast_k_caps if kind == "k" else self._fast_v_caps
            if ncv is not None:
                if fast_arr[layer_idx] is not None:
                    fast_arr[layer_idx] = ncv
            else:
                fast_arr[layer_idx] = None
            self._region_ids[key], self._region_caps[key], self._mapped_bytes[key], self._row_bytes[key] = new_rid, new_cap, new_mapped, row_b
            # Bug A2: rebind every alive CoW child to new VA BEFORE freeing old `rid`
            self._rebind_registered_cow_children(layer_idx=layer_idx, kinds=(kind,), old_ptrs=old_ptrs)
            self._bump_mutation_gen()
            self.vmm.kv_region_free(rid, stream_ptr=stream_ptr)
            return new_rid

        allocated_new = False
        if rid is None:
            min_gran = self._min_granularity_bytes()
            half_b = (min_gran // 2) & ~255
            if (("v" if kind == "k" else "k", layer_idx) not in self._region_ids) and half_b >= max(256, row_b) and req_b <= half_b:
                shared_rid = self._alloc_vmm_region(min_gran)
                try:
                    self._ensure_vmm_region_with_reclaim(shared_rid, min_gran, min_gran, excl, stream_ptr)
                except BaseException:
                    self.vmm.kv_region_free(shared_rid, stream_ptr=stream_ptr)
                    raise
                self._shared_layers[layer_idx] = half_b
                self._region_ids[key], self._region_caps[key], self._mapped_bytes[key], self._row_bytes[key] = shared_rid, half_b, half_b, row_b
                return shared_rid
            cap = max(self.default_max_va_bytes, self.max_seq_len * row_b, req_b)
            rid, allocated_new = self._alloc_vmm_region(cap), True
            self._region_ids[key], self._region_caps[key] = rid, cap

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
        self._mapped_bytes[key], self._row_bytes[key] = int(self.vmm.kv_region_mapped_bytes(rid)), row_b
        return rid

    def prealloc_layer_tensor(self, kind: str, layer_idx: int, shape: tuple[int, ...], dtype: Any) -> Any:
        assert _TORCH is not None
        lidx, key, seq_l, trailing = int(layer_idx), (kind, int(layer_idx)), (int(shape[0]) if shape else 0), tuple(int(d) for d in shape[1:])
        row_b = max(1, (math.prod(trailing) if trailing else 1) * int(_TORCH.empty((), dtype=dtype).element_size()))
        mp = self.key_cache if kind == "k" else self.value_cache
        if self.vmm is None:
            t = _TORCH.empty(shape, dtype=dtype, device=(f"cuda:{_TORCH.cuda.current_device()}" if _TORCH.cuda.is_available() else "cpu"))
            dict.__setitem__(mp, lidx, t)
            self._lengths[key] = seq_l
            self._bump_mutation_gen()
            return t
        dev = f"cuda:{getattr(self.vmm, 'device', 0)}" if not getattr(self.vmm, "is_simulated", False) else "cpu"
        cap_view = self._get_or_grow_capacity_view(kind, lidx, max(1, seq_l), row_b, trailing, _TORCH.empty((0,), dtype=dtype, device="cpu"), _stream_ptr_for_device(dev))
        view = self._tag_owner(cap_view[:seq_l])
        dict.__setitem__(mp, lidx, view)
        self._lengths[key] = seq_l
        self._bump_mutation_gen()
        return view

    def _build_capacity_view(self, key: tuple[str, int], rid: int, mapped_b: int, row_bytes: int, trailing_shape: tuple[int, ...], sample_tensor: Any) -> Any:
        kind, lidx = key
        half_b = self._shared_layers.get(lidx)
        if half_b is not None:
            byte_off, reg_mapped = (0 if kind == "k" else half_b), int(self.vmm.kv_region_mapped_bytes(rid))
            avail_b = max(0, min(half_b, reg_mapped - byte_off))
        else:
            byte_off, reg_mapped, avail_b = 0, int(mapped_b), int(mapped_b)
        cap_tokens = max(1, avail_b // max(1, row_bytes))
        usable_b, is_sim = cap_tokens * row_bytes, bool(getattr(self.vmm, "is_simulated", False))
        cap_view: Any = None
        if not is_sim:
            if _TORCH is not None and _TORCH.is_tensor(sample_tensor):
                cap_view = self.vmm.kv_region_uint8_view(rid, reg_mapped)[byte_off : byte_off + usable_b].view(sample_tensor.dtype).reshape((cap_tokens, *trailing_shape))
            elif _NP is not None and isinstance(sample_tensor, (_NP.ndarray, _GpuRawKVTensor)):
                cap_view = _GpuRawKVTensor(int(self.vmm.kv_region_va(rid)) + byte_off, (cap_tokens, *trailing_shape), sample_tensor.dtype, device=f"cuda:{getattr(self.vmm, 'device', 0)}")
        else:
            sub_u8 = self.vmm.kv_region_uint8_view(rid, reg_mapped)[byte_off : byte_off + usable_b]
            if _TORCH is not None and _TORCH.is_tensor(sample_tensor):
                cap_view = _TORCH.frombuffer(sub_u8, dtype=_TORCH.uint8, count=usable_b).view(sample_tensor.dtype).reshape((cap_tokens, *trailing_shape))
            elif _NP is not None and isinstance(sample_tensor, (_NP.ndarray, _SimArrayKVTensor)):
                arr = _NP.frombuffer(sub_u8, dtype=sample_tensor.dtype, count=usable_b // int(_NP.dtype(sample_tensor.dtype).itemsize)).reshape((cap_tokens, *trailing_shape))
                cap_view = _SimArrayKVTensor(arr, device="cpu")
        if cap_view is not None:
            self._capacity_views[key] = cap_view
        return cap_view

    def _get_or_grow_capacity_view(self, kind: str, layer_idx: int, needed_tokens: int, row_bytes: int, trailing_shape: tuple[int, ...], sample_tensor: Any, stream_ptr: int) -> Any:
        key, needed_bytes = (kind, layer_idx), max(1, needed_tokens * row_bytes)
        cv = self._capacity_views.get(key)
        if cv is not None and not self.is_swapped and self._mapped_bytes.get(key, 0) >= needed_bytes and int(cv.shape[0]) >= needed_tokens and tuple(int(d) for d in cv.shape[1:]) == trailing_shape and cv.dtype == sample_tensor.dtype:
            return cv
        rid = self._ensure_region(kind, layer_idx, needed_bytes, row_bytes, stream_ptr)
        return self._build_capacity_view(key, rid, self._mapped_bytes[key], row_bytes, trailing_shape, sample_tensor)

    def _refresh_layer_view_from_capacity(self, key: tuple[str, int], rid: int, mapped_b: int) -> None:
        kind, lidx = key
        target_map = self.key_cache if kind == "k" else self.value_cache
        cur, seq_l, row_b = dict.get(target_map, lidx), int(self._lengths.get(key, 0)), int(self._row_bytes.get(key, 0))
        if cur is None or seq_l <= 0 or row_b <= 0 or mapped_b <= 0:
            return
        cv = self._build_capacity_view(key, rid, mapped_b, row_b, tuple(int(d) for d in cur.shape[1:]), cur)
        if cv is not None:
            dict.__setitem__(target_map, lidx, self._tag_owner(cv[:seq_l]))

    @staticmethod
    def _copy_rows_into(cap_view: Any, start: int, end: int, src: Any, is_sim: bool) -> None:
        if _TORCH is not None and _TORCH.is_tensor(cap_view):
            cap_view[start:end].copy_(src.detach().cpu() if is_sim else src)
        elif isinstance(cap_view, _GpuRawKVTensor):
            cap_view[start:end].copy_from_numpy(src.to_numpy() if isinstance(src, _GpuRawKVTensor) else src)
        elif isinstance(cap_view, _SimArrayKVTensor):
            cap_view.array[start:end] = src.array if isinstance(src, _SimArrayKVTensor) else src
        else:
            raise TypeError(f"unsupported capacity view type: {type(cap_view)!r}")

    def _append_single_kind_inplace(self, kind: str, layer_idx: int, step_tensor: Any, prev_view: Any | None) -> Any:
        key, delta_len, trailing = (kind, layer_idx), int(step_tensor.shape[0]), tuple(int(d) for d in step_tensor.shape[1:])
        elem_sz = int(step_tensor.element_size()) if hasattr(step_tensor, "element_size") else int(step_tensor.itemsize)
        numel = int(step_tensor.numel()) if hasattr(step_tensor, "numel") else int(step_tensor.size)
        row_b = max(1, (numel // max(1, delta_len)) * elem_sz)
        stream_ptr, is_sim = _stream_ptr_for_device(getattr(step_tensor, "device", "cpu")), bool(getattr(self.vmm, "is_simulated", False))

        ext_owner, ext_think, ext_pin = None, False, False
        if prev_view is not None:
            oref = getattr(prev_view, "_vmm_owner_ref", None)
            owner = oref() if oref is not None else None
            if owner is not None and owner is not self and not owner.is_closed:
                ext_owner, ext_think, ext_pin = owner, owner.is_thinking, owner.is_pinned_active
                owner.mark_active()
        old_len = int(prev_view.shape[0]) if prev_view is not None else 0
        new_len = old_len + delta_len
        try:
            cv = self._get_or_grow_capacity_view(kind, layer_idx, new_len, row_b, trailing, step_tensor, stream_ptr)
            if cv is None:
                self._lengths[key] = new_len
                return step_tensor
            if old_len > 0:
                if ext_owner is None:
                    prev_view = dict.get(self.key_cache if kind == "k" else self.value_cache, layer_idx)
                else:
                    ext_cur = dict.get(ext_owner.key_cache if kind == "k" else ext_owner.value_cache, layer_idx)
                    if ext_cur is not None:
                        prev_view = ext_cur[:old_len]
                if prev_view is not None and not (hasattr(prev_view, "data_ptr") and hasattr(cv, "data_ptr") and int(prev_view.data_ptr()) == int(cv.data_ptr())):
                    self._copy_rows_into(cv, 0, old_len, prev_view, is_sim=is_sim)
            self._copy_rows_into(cv, old_len, new_len, step_tensor, is_sim=is_sim)
        finally:
            if ext_owner is not None:
                if ext_think:
                    ext_owner.mark_thinking(trigger_watermark_check=False)
                else:
                    ext_owner._sync_vmm_pinned(ext_pin)
        self._lengths[key] = new_len
        out_view = self._tag_owner(cv[:new_len])
        return out_view.to(step_tensor.device) if (is_sim and _TORCH is not None and _TORCH.is_tensor(step_tensor) and step_tensor.device.type != "cpu") else out_view

    def _store_layer_tensor(self, kind: str, layer_idx: int, tensor: Any, prev_view: Any | None) -> Any:
        key = (kind, layer_idx)
        owner_ref = getattr(tensor, "_vmm_owner_ref", None)
        foreign = owner_ref() if owner_ref is not None else None
        if getattr(tensor, "_vmm_external_ro", False) or (foreign is not None and foreign is not self):
            if foreign is not None and foreign is not self:
                self._cow_parent_ref = owner_ref
                if hasattr(foreign, "register_cow_child"):
                    foreign.register_cow_child(self)
            self._lengths[key] = int(tensor.shape[0])
            return tensor
        seq_len = int(tensor.shape[0])
        if seq_len == 0:
            self._lengths[key] = 0
            return tensor
        trailing = tuple(int(d) for d in tensor.shape[1:])
        elem_sz = int(tensor.element_size()) if hasattr(tensor, "element_size") else (int(tensor.itemsize) if hasattr(tensor, "itemsize") else 2)
        numel = int(tensor.numel()) if hasattr(tensor, "numel") else (int(tensor.size) if hasattr(tensor, "size") else seq_len * 512)
        row_b = max(1, (numel * elem_sz) // max(1, seq_len))
        is_sim = bool(getattr(self.vmm, "is_simulated", False))
        cv = self._get_or_grow_capacity_view(kind, layer_idx, seq_len, row_b, trailing, tensor, _stream_ptr_for_device(getattr(tensor, "device", "cpu")))
        if cv is None:
            self._lengths[key] = seq_len
            return tensor
        va_typed = self._tag_owner(cv[:seq_len])
        already_aliased = hasattr(tensor, "data_ptr") and hasattr(va_typed, "data_ptr") and int(tensor.data_ptr()) == int(va_typed.data_ptr()) and getattr(tensor, "stride", lambda: None)() == va_typed.stride()
        if not already_aliased:
            self._copy_rows_into(cv, 0, seq_len, tensor, is_sim=is_sim)
        self._lengths[key] = seq_len
        return va_typed.to(tensor.device) if (is_sim and _TORCH is not None and _TORCH.is_tensor(tensor) and tensor.device.type != "cpu") else va_typed

    def _release_slot(self, kind: str, layer_idx: int) -> None:
        if self._fast_ar_active or self._fast_ar_dirty:
            self.invalidate_fast_ar()
        key, target_map = (kind, layer_idx), (self.key_cache if kind == "k" else self.value_cache)
        cur = dict.get(target_map, layer_idx)
        eff_stream = _stream_ptr_for_device(getattr(cur, "device", "cpu")) if cur is not None else self._resolve_stream_ptr(None)
        dict.__setitem__(target_map, layer_idx, None)
        for d in (self._lengths, self._mapped_bytes, self._row_bytes, self._capacity_views, self._region_caps):
            d.pop(key, None)
        rid = self._region_ids.pop(key, None)
        if rid is not None and rid not in self._region_ids.values():
            self._shared_layers.pop(layer_idx, None)
            if self._vmm_live():
                self.vmm.kv_region_free(rid, stream_ptr=eff_stream)
        if not self._region_ids:
            self._swapped_flag = self._c_evictable = False

    def close(self, *, stream_ptr: int | None = None) -> None:
        if self._closed:
            return
        self._fast_ar_dirty = self._fast_ar_active = False
        self._fast_k_caps, self._fast_v_caps = [None] * self._num_layers, [None] * self._num_layers
        eff_stream = self._resolve_free_stream_ptr(stream_ptr)
        self._closed = True
        self._bump_mutation_gen()
        self._is_pinned_active = self._is_thinking = self._c_evictable = False
        self._cow_parent_ref = None
        self._cow_children.clear()
        rids = self._clear_layer_metadata()
        self._free_rids_batch(rids, eff_stream, swallow_errors=True)
        if self._session_id > 0 and self.vmm is not None and not getattr(self.vmm, "_closed", False) and hasattr(self.vmm, "kv_session_destroy"):
            try:
                self.vmm.kv_session_destroy(self._session_id)
            except Exception:
                pass
        self._session_id = 0


__all__ = ["DEFAULT_MAX_KV_TOKENS", "VmmNaiveCache"]
