"""Model-agnostic TriPool-VMM LayerExpertPager, ExpertPartitionSpec, NaiveHostOffloader, and StaticFissionDropper."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import math
import threading
import time
from typing import Any, Callable, Iterator

from .allocator_scope import AllocatorScopeController
from .device_probe import CudaGpuDeviceProbe
from .oom import is_oom_exception
from .tripool import NumaMemfdMirror
from .vae_scope import VaeScopeGate, VaeScopePolicy, VaeShapeInfo

ALIGN_BYTES = 512
MIB = 1024**2
_VALID_VAE_ENCODE_RESTORE = ("none", "async", "sync")


def _release_torch_cache(
    reason: str,
    *,
    budget_coordinator: Any | None = None,
    vmm: Any | None = None,
    device: Any | None = None,
    allow_inside_pool: bool = False,
) -> int:
    """Route all Layer-4 pager cache flushes through `HbmBudgetCoordinator`/`AllocatorScopeController`."""
    coord = budget_coordinator
    if coord is None and vmm is not None:
        coord = getattr(vmm, "_budget_coordinator", None) or getattr(vmm, "_allocator_controller", None)
    if coord is not None and callable(getattr(coord, "release_torch_cache", None)):
        return int(coord.release_torch_cache(reason, record_hwm=False, allow_inside_pool=allow_inside_pool))
    dev_idx = int(getattr(vmm, "device", 0)) if vmm is not None else 0
    probe = CudaGpuDeviceProbe(device=device, device_index=dev_idx)
    return int(
        AllocatorScopeController(probe=probe).release_torch_cache(
            reason,
            record_hwm=False,
            allow_inside_pool=allow_inside_pool,
        )
    )


class _CallableVaeScopeGate:
    """Thin compatibility adapter wrapping legacy boolean/shape-aware callables as `VaeScopeGate`."""

    def __init__(self, fn: Callable[..., bool]) -> None:
        self._fn = fn
        self._accepts_shape = bool(getattr(fn, "_accepts_vae_shape", False))

    def should_scope_vae(self, shape: VaeShapeInfo) -> bool:
        if self._accepts_shape:
            return bool(self._fn(shape.is_decode, height=shape.height, width=shape.width, batch_size=shape.batch_size))
        return bool(self._fn(shape.is_decode))


def _normalize_vae_scope_gate(gate: VaeScopeGate | Callable[..., bool] | None) -> VaeScopeGate | None:
    if gate is None:
        return None
    if isinstance(gate, VaeScopeGate):
        return gate
    if callable(gate):
        return _CallableVaeScopeGate(gate)
    raise TypeError(f"expected VaeScopeGate, callable, or None; got {type(gate).__name__}")


@dataclass(frozen=True, slots=True)
class ParamFilterSpec:
    """Declarative parameter-name filter keeping Layer 4 completely free of model-specific tokens."""

    contains_any: tuple[str, ...] = ()
    suffixes_any: tuple[str, ...] = ()
    exact_any: tuple[str, ...] = ()
    invert: bool = False

    def matches(self, name: str) -> bool:
        hit = (
            any(tok in name for tok in self.contains_any)
            or any(name.endswith(suf) for suf in self.suffixes_any)
            or (name in self.exact_any)
        )
        return (not hit) if self.invert else hit

    def inverted(self) -> "ParamFilterSpec":
        return ParamFilterSpec(
            contains_any=self.contains_any,
            suffixes_any=self.suffixes_any,
            exact_any=self.exact_any,
            invert=not self.invert,
        )


@dataclass
class ParamSlice:
    name: str
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype_str: str
    param_ref: Any = field(default=None, repr=False)


@dataclass
class LayerPackPlan:
    layer_idx: int
    used_bytes: int
    params: list[ParamSlice] = field(default_factory=list)
    stride_bytes: int = 0  # Innovation 5A: 0 => inherit uniform ExpertPartitionSpec.layer_stride_bytes


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def pack_named_params(items: Sequence[tuple[str, Any]]) -> tuple[list[ParamSlice], int]:
    offset, entries = 0, []
    for pname, param in items:
        nbytes = int(param.numel() * param.element_size())
        entries.append(ParamSlice(name=pname, offset=offset, nbytes=nbytes, shape=tuple(int(d) for d in param.shape), dtype_str=str(param.dtype), param_ref=param))
        offset = align_up(offset + nbytes, ALIGN_BYTES)
    return entries, offset


_pack_named_params = pack_named_params


def build_layer_pack_plans(
    layers_module: Any,
    *,
    param_filter: ParamFilterSpec | Callable[[str], bool] | None = None,
    super_handle_mib: int = 64,
) -> tuple[list[LayerPackPlan], int]:
    if param_filter is None:
        pred: Callable[[str], bool] = lambda _name: True
    elif isinstance(param_filter, ParamFilterSpec):
        pred = param_filter.matches
    elif callable(param_filter):
        pred = param_filter
    else:
        raise TypeError(f"unsupported param_filter: {type(param_filter).__name__}")
    plans: list[LayerPackPlan] = []
    max_used = 0
    for layer_idx, layer in enumerate(layers_module):
        chosen = [(pn, p) for pn, p in layer.named_parameters() if bool(pred(pn))]
        entries, offset = _pack_named_params(chosen)
        max_used = max(max_used, max(offset, 4096) if entries else 0)
        plans.append(LayerPackPlan(layer_idx=layer_idx, used_bytes=offset, params=entries))
    super_b = int(super_handle_mib) * MIB
    return plans, max(super_b, int(math.ceil(max_used / super_b)) * super_b)


@dataclass
class ExpertPartitionSpec:
    """Declarative expert block & VAE partition specification driving `LayerExpertPager`."""

    name: str
    plans: list[LayerPackPlan]
    layer_stride_bytes: int
    hook_modules: list[Any]
    vae_module: Any | None = None
    extra_hook_methods: tuple[str, ...] = ()
    install_module_hooks: bool = True
    vae_encode_restore: str = "none"
    vae_output_cloner: Callable[[Any], Any] | None = None
    hook_layer_indices: list[int] = field(default_factory=list)
    vae_scope_policy: VaeScopePolicy = field(default_factory=VaeScopePolicy)

    def __post_init__(self) -> None:
        if self.vae_encode_restore not in _VALID_VAE_ENCODE_RESTORE:
            raise ValueError(f"vae_encode_restore must be one of {_VALID_VAE_ENCODE_RESTORE}, got {self.vae_encode_restore!r}")

    @property
    def num_layers(self) -> int:
        return len(self.plans)

    @property
    def layer_stride_mib(self) -> int:
        return self.layer_stride_bytes // MIB

    @property
    def layer_strides_bytes(self) -> list[int]:
        return [int(p.stride_bytes) if int(p.stride_bytes) > 0 else int(self.layer_stride_bytes) for p in self.plans]

    @property
    def layer_strides_mib(self) -> list[int]:
        return [max(1, sb // MIB) for sb in self.layer_strides_bytes]

    @property
    def uses_variable_stride(self) -> bool:
        return len(set(self.layer_strides_bytes)) > 1

    @property
    def total_mirror_bytes(self) -> int:
        return sum(self.layer_strides_bytes)


def _current_cuda_stream_ptr(device: Any) -> int:
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.current_stream(device).cuda_stream)
    except Exception:
        pass
    return 0


def _sync_cuda_stream(device: Any) -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.current_stream(device).synchronize()
    except Exception:
        pass


class LayerExpertPager:
    """Unified TriPool-VMM 64 MiB super-handle pager with async Step-1 H2D streaming & scoped VAE restoration."""

    def __init__(
        self,
        spec: ExpertPartitionSpec,
        numa_node: int = 0,
        should_wait_predicate: Callable[[], bool] | None = None,
        vae_output_cloner: Callable[[Any], Any] | None = None,
        *,
        budget_coordinator: Any | None = None,
    ) -> None:
        self.spec, self.numa_node = spec, int(numa_node)
        self.plans, self.num_layers = spec.plans, spec.num_layers
        self.layer_stride_bytes, self.layer_stride_mib = spec.layer_stride_bytes, spec.layer_stride_mib
        self.layer_strides_bytes: list[int] = spec.layer_strides_bytes
        self.layer_strides_mib: list[int] = spec.layer_strides_mib
        self.uses_variable_stride: bool = spec.uses_variable_stride
        offsets: list[int] = []
        acc_off = 0
        for sb in self.layer_strides_bytes:
            offsets.append(acc_off)
            acc_off += int(sb)
        self.layer_offsets_bytes: list[int] = offsets
        self.total_mirror_bytes = acc_off if offsets else (self.num_layers * self.layer_stride_bytes)
        self._should_wait_predicate = should_wait_predicate
        self._vae_scope_gate: VaeScopeGate | None = None
        self._vae_output_cloner = vae_output_cloner if vae_output_cloner is not None else spec.vae_output_cloner
        self._budget_coordinator: Any | None = budget_coordinator

        self.mirror: NumaMemfdMirror | None = None
        self._owns_mirror, self._mirror_offset, self.vmm, self.expert_id = False, 0, None, -1
        self._lazy_pinned_no_mirror = False
        self._suppress_vae_encode_restore = 0
        self._va_views: list[Any] = []
        self._hook_handles: list[Any] = []
        self._wrapped_layer_methods: list[tuple[Any, str, Any]] = []
        self._orig_vae_methods: list[tuple[Any, str, Any]] = []
        self._state_lock = threading.RLock()
        self._generation_active = self._all_resident_synced = self._has_pending_async_prefetch = False
        self._waited_layers: set[int] = set()
        self._active_pacer_release_cb: Callable[[bool], None] | None = None
        self._active_pacer_release_thread: threading.Thread | None = None
        self.layer_hook_calls, self.hook_methods_triggered = 0, set()
        self._packed_params_count = self._packed_data_bytes = 0

    @property
    def is_generation_active(self) -> bool:
        return self._generation_active

    @property
    def all_resident_synced(self) -> bool:
        return self._all_resident_synced

    @property
    def owns_mirror(self) -> bool:
        return self._owns_mirror

    def attach_mirror(self, mirror: Any, *, owns_mirror: bool = False, mirror_offset: int = 0) -> None:
        self.mirror, self._owns_mirror, self._mirror_offset = mirror, bool(owns_mirror), max(0, int(mirror_offset))
        if mirror is not None:
            self._lazy_pinned_no_mirror = False

    def needs_lazy_d2d_migration(self) -> bool:
        """True when host mirror is deferred and original GPU weight tensors are still live on params."""
        if self.mirror is not None:
            return False
        for plan in self.plans:
            for ps in plan.params:
                p = ps.param_ref
                if p is not None and hasattr(p, "data") and int(getattr(p, "numel", lambda: 0)()) > 0:
                    return True
        return False

    def unfreed_param_bytes(self) -> int:
        if self.mirror is not None:
            return 0
        total = 0
        for plan in self.plans:
            for ps in plan.params:
                p = ps.param_ref
                if p is not None and hasattr(p, "data") and int(getattr(p, "numel", lambda: 0)()) > 0:
                    total += int(ps.nbytes)
        return total

    @contextmanager
    def suppress_vae_encode_restore(self):
        """Suppress standalone post-`vae.encode` expert reload when caller immediately enters `generation_mode`."""
        self._suppress_vae_encode_restore += 1
        try:
            yield self
        finally:
            self._suppress_vae_encode_restore = max(0, self._suppress_vae_encode_restore - 1)

    def materialize_host_mirror_from_vmm(self) -> NumaMemfdMirror:
        """Lazily allocate and populate a host `NumaMemfdMirror` from resident Arena-3 VMM layers before any eviction."""
        if self.mirror is not None:
            return self.mirror
        if self.vmm is None or self.expert_id < 0:
            raise RuntimeError("cannot materialize lazy host mirror before bind_vmm()")
        mirror = NumaMemfdMirror.create(
            nbytes=max(4096, self.total_mirror_bytes),
            numa_node=self.numa_node,
            name=f"ms_lazy_{self.spec.name}",
        )
        try:
            is_sim = bool(getattr(self.vmm, "is_simulated", False))
            has_cuda_va = (
                (not is_sim)
                and int(getattr(mirror, "ptr", 0)) != 0
                and callable(getattr(self.vmm, "expert_layer_va", None))
                and any(bool(getattr(v, "is_cuda", False)) for v in self._va_views)
            )
            if has_cuda_va:
                from morphserve._core import cuda_memcpy_dtoh

                # Sync any prior D2D writes and CUDA-pin the memfd BEFORE D2H copy so `cuMemcpyDtoH`
                # streams directly at PCIe DMA bandwidth without PyTorch's pageable bounce buffer.
                _sync_cuda_stream(self.vmm.device)
                mirror.pin_cuda(self.vmm)
                dev_idx = int(self.vmm.device)
                mirror_base = int(mirror.ptr)
                for plan in self.plans:
                    base_off = self.layer_offsets_bytes[plan.layer_idx]
                    copy_b = min(int(plan.used_bytes), int(self.layer_strides_bytes[plan.layer_idx]))
                    if copy_b <= 0 or plan.layer_idx >= len(self._va_views):
                        continue
                    src_va = int(self.vmm.expert_layer_va(self.expert_id, plan.layer_idx))
                    if src_va != 0:
                        cuda_memcpy_dtoh(dev_idx, mirror_base + base_off, src_va, copy_b)
            else:
                has_torch_cuda = False
                host_u8 = None
                for plan in self.plans:
                    base_off = self.layer_offsets_bytes[plan.layer_idx]
                    copy_b = min(int(plan.used_bytes), int(self.layer_strides_bytes[plan.layer_idx]))
                    if copy_b <= 0 or plan.layer_idx >= len(self._va_views):
                        continue
                    layer_u8_va = self._va_views[plan.layer_idx]
                    if hasattr(layer_u8_va, "detach"):
                        if getattr(layer_u8_va, "is_cuda", False):
                            has_torch_cuda = True
                        if host_u8 is None:
                            host_u8 = mirror.as_uint8_tensor()
                        host_u8[base_off : base_off + copy_b].copy_(layer_u8_va[:copy_b].detach(), non_blocking=False)
                    elif len(layer_u8_va) >= copy_b:
                        mirror.write_bytes(base_off, bytes(layer_u8_va[:copy_b]))
                del host_u8
                if has_torch_cuda:
                    _sync_cuda_stream(self.vmm.device)
            # Register with VMM BEFORE attaching to `self.mirror` so any registration/pin failure leaves
            # `self.mirror is None` and `self._lazy_pinned_no_mirror == True` (never a dangling closed mirror).
            if callable(getattr(self.vmm, "set_expert_host_mirror", None)):
                self.vmm.set_expert_host_mirror(self.expert_id, mirror, mirror_offset=0, mirror_nbytes=self.total_mirror_bytes)
            self.attach_mirror(mirror, owns_mirror=True, mirror_offset=0)
            self._lazy_pinned_no_mirror = False
            if (not self._generation_active) and callable(getattr(self.vmm, "set_expert_pinned", None)):
                self.vmm.set_expert_pinned(self.expert_id, False)
            return mirror
        except BaseException:
            try:
                mirror.close()
            except Exception:
                pass
            raise

    def release_active_pacer(self, *, sync_stream: bool = False) -> None:
        with self._state_lock:
            cb = self._active_pacer_release_cb
        if callable(cb):
            cb(bool(sync_stream))

    def suspend_generation_for_preemption(self, *, unpin_expert: bool = False) -> None:
        """Thread-safely suspend generation state and release active H2D pacer (`sync_stream=True`) for preemption."""
        with self._state_lock:
            thr = self._active_pacer_release_thread
            self._active_pacer_release_thread = None
            cb = self._active_pacer_release_cb
        if thr is not None and thr is not threading.current_thread():
            thr.join(timeout=10.0)
        if callable(cb):
            cb(True)
        with self._state_lock:
            if self._active_pacer_release_cb is cb:
                self._active_pacer_release_cb = None
            self._generation_active = False
            self._all_resident_synced = False
            self._waited_layers.clear()
        if unpin_expert and self.vmm is not None and self.expert_id >= 0 and not self._lazy_pinned_no_mirror:
            self.vmm.set_expert_pinned(self.expert_id, False)

    def layers_fitting_bytes(self, budget_bytes: int) -> int:
        """Count how many leading layers `[0..k)` fit inside `budget_bytes` using exact per-layer strides."""
        rem, fitted = max(0, int(budget_bytes)), 0
        for sb in self.layer_strides_bytes:
            if sb > rem:
                break
            rem -= sb
            fitted += 1
        return fitted

    def _populate_and_drop_gpu_weights(self, mirror: NumaMemfdMirror, populate: bool) -> dict[str, Any]:
        packed_params = packed_bytes = 0
        has_torch = False
        for plan in self.plans:
            base_off = self._mirror_offset + self.layer_offsets_bytes[plan.layer_idx]
            for ps in plan.params:
                p = ps.param_ref
                if p is not None and hasattr(p, "detach"):
                    has_torch = True
                    import torch

                    if populate and ps.nbytes > 0:
                        host_u8 = mirror.as_uint8_tensor()
                        host_u8[base_off + ps.offset : base_off + ps.offset + ps.nbytes].copy_(p.detach().contiguous().cpu().view(torch.uint8).reshape(-1))
                        del host_u8
                    p.data = torch.empty(0, dtype=p.dtype, device=p.device)
                elif p is not None and hasattr(p, "raw_bytes"):
                    if populate and ps.nbytes > 0:
                        mirror.write_bytes(base_off + ps.offset, p.raw_bytes[: ps.nbytes])
                    p.bound_view = None
                packed_params += 1
                packed_bytes += ps.nbytes
        self._packed_params_count, self._packed_data_bytes = packed_params, packed_bytes
        gc.collect()
        if has_torch:
            _release_torch_cache(
                "pager_populate_drop_gpu_weights",
                budget_coordinator=self._budget_coordinator,
                vmm=self.vmm,
                allow_inside_pool=False,
            )
        return {
            "name": self.spec.name, "num_layers": self.num_layers, "layer_stride_mib": self.layer_stride_mib,
            "packed_params": packed_params, "packed_data_mib": round(packed_bytes / MIB, 2),
            "mirror_total_mib": round(self.total_mirror_bytes / MIB, 2), "mirror_offset_mib": round(self._mirror_offset / MIB, 2),
            "packing_efficiency_pct": round(100.0 * packed_bytes / max(1, self.total_mirror_bytes), 2),
            "populated": populate, "numa_bound": bool(mirror.numa_bound),
        }

    def offload_to_host_mirror(self) -> dict[str, Any]:
        mirror = NumaMemfdMirror.create(nbytes=self.total_mirror_bytes, numa_node=self.numa_node, name=f"ms_{self.spec.name}")
        self.attach_mirror(mirror, owns_mirror=True, mirror_offset=0)
        return self._populate_and_drop_gpu_weights(mirror, populate=True)

    def offload_to_shared_mirror(self, shared_mirror: NumaMemfdMirror, populate: bool = False, mirror_offset: int = 0) -> dict[str, Any]:
        off = max(0, int(mirror_offset))
        if off + self.total_mirror_bytes > int(shared_mirror.nbytes):
            raise ValueError(f"shared_mirror ({shared_mirror.nbytes} B) too small for {self.spec.name} at offset {off} ({self.total_mirror_bytes} B)")
        self.attach_mirror(shared_mirror, owns_mirror=False, mirror_offset=off)
        return self._populate_and_drop_gpu_weights(shared_mirror, populate=populate)

    def bind_vmm(self, vmm: Any, initial_alpha: float = 1.0) -> dict[str, Any]:
        if not 0.0 <= float(initial_alpha) <= 1.0:
            raise ValueError("initial_alpha must be in [0.0, 1.0]")
        lazy_d2d = self.mirror is None
        if lazy_d2d and float(initial_alpha) < 0.999:
            raise RuntimeError("call offload_to_host_mirror(), offload_to_shared_mirror(), or attach_mirror() before bind_vmm() with initial_alpha < 1.0")
        self.vmm = vmm
        if self.uses_variable_stride and callable(getattr(vmm, "register_expert_variable", None)):
            self.expert_id = vmm.register_expert_variable(layer_strides_mib=self.layer_strides_mib, mirror=self.mirror, mirror_offset=self._mirror_offset, mirror_nbytes=self.total_mirror_bytes)
        else:
            self.expert_id = vmm.register_expert(num_layers=self.num_layers, layer_stride_mib=self.layer_stride_mib, mirror=self.mirror, mirror_offset=self._mirror_offset, mirror_nbytes=self.total_mirror_bytes)

        self._va_views, is_sim = [], bool(getattr(vmm, "is_simulated", False))
        if lazy_d2d:
            # Native 40 GB lazy host-mirror path: migrate live GPU weights directly D2D layer-by-layer
            # into newly mapped Arena-3 VMM super-handles and free PyTorch blocks incrementally so peak
            # startup VRAM stays bounded without allocating a 24.6 GiB host memfd unless an eviction occurs.
            has_torch = False
            packed_params = packed_bytes = 0
            for idx, plan in enumerate(self.plans):
                vmm.set_expert_layer_used_bytes(self.expert_id, plan.layer_idx, max(1, plan.used_bytes))
                vmm.load_expert_layers_sync(self.expert_id, plan.layer_idx, plan.layer_idx + 1)
                layer_u8_va = vmm.expert_layer_uint8_view(self.expert_id, plan.layer_idx)
                self._va_views.append(layer_u8_va)
                # Bug A9.3: copy all parameters for the layer BEFORE mutating `p.data`, and restore
                # originals on any failure so partial migration never destroys live weights.
                layer_torch_commits: list[tuple[Any, Any, Any]] = []
                layer_sim_commits: list[tuple[Any, Any, Any]] = []
                for ps in plan.params:
                    p = ps.param_ref
                    if p is None:
                        continue
                    if not is_sim and hasattr(p, "data"):
                        import torch

                        has_torch = True
                        dst_u8 = layer_u8_va[ps.offset : ps.offset + ps.nbytes]
                        if ps.nbytes > 0 and int(p.numel()) > 0:
                            dst_u8.copy_(p.detach().contiguous().reshape(-1).view(torch.uint8))
                        new_view = dst_u8.view(p.dtype).view(ps.shape)
                        layer_torch_commits.append((p, p.data, new_view))
                    elif hasattr(p, "bound_view"):
                        if hasattr(p, "raw_bytes") and len(layer_u8_va) >= ps.offset + ps.nbytes:
                            try:
                                layer_u8_va[ps.offset : ps.offset + ps.nbytes] = p.raw_bytes[: ps.nbytes]
                            except Exception:
                                pass
                        new_view = layer_u8_va[ps.offset : ps.offset + ps.nbytes] if len(layer_u8_va) >= ps.offset + ps.nbytes else layer_u8_va
                        layer_sim_commits.append((p, p.bound_view, new_view))
                    packed_params += 1
                    packed_bytes += int(ps.nbytes)
                committed_torch: list[tuple[Any, Any]] = []
                committed_sim: list[tuple[Any, Any]] = []
                try:
                    for p, old_data, new_view in layer_torch_commits:
                        p.data = new_view
                        committed_torch.append((p, old_data))
                    for p, old_bound, new_view in layer_sim_commits:
                        p.bound_view = new_view
                        committed_sim.append((p, old_bound))
                except BaseException:
                    for p, old_data in reversed(committed_torch):
                        p.data = old_data
                    for p, old_bound in reversed(committed_sim):
                        p.bound_view = old_bound
                    raise
                del layer_torch_commits, layer_sim_commits, committed_torch, committed_sim
                if has_torch and ((idx + 1) % 2 == 0 or (idx + 1) == len(self.plans)):
                    _sync_cuda_stream(vmm.device)
                    gc.collect()
                    _release_torch_cache(
                        "pager_lazy_d2d_migration",
                        budget_coordinator=self._budget_coordinator,
                        vmm=vmm,
                        allow_inside_pool=False,
                    )
            self._packed_params_count, self._packed_data_bytes = packed_params, packed_bytes
            # Keep expert bank pinned while no host mirror exists so Arena-1/Arena-2 cannot drop unmirrored layers.
            vmm.set_expert_pinned(self.expert_id, True)
            self._lazy_pinned_no_mirror = True
        else:
            for plan in self.plans:
                vmm.set_expert_layer_used_bytes(self.expert_id, plan.layer_idx, max(1, plan.used_bytes))
                layer_u8_va = vmm.expert_layer_uint8_view(self.expert_id, plan.layer_idx)
                self._va_views.append(layer_u8_va)
                for ps in plan.params:
                    p = ps.param_ref
                    if p is None:
                        continue
                    if not is_sim and hasattr(p, "data"):
                        p.data = layer_u8_va[ps.offset : ps.offset + ps.nbytes].view(p.dtype).view(ps.shape)
                    elif hasattr(p, "bound_view"):
                        p.bound_view = layer_u8_va[ps.offset : ps.offset + ps.nbytes] if len(layer_u8_va) >= ps.offset + ps.nbytes else layer_u8_va

            initial_layers = int(round(float(initial_alpha) * self.num_layers))
            if initial_layers > 0:
                vmm.load_expert_layers_sync(self.expert_id, 0, initial_layers)
            self._lazy_pinned_no_mirror = False

        self._has_pending_async_prefetch = False
        self._waited_layers.clear()
        self._all_resident_synced = bool(self.num_layers > 0 and vmm.expert_resident_count(self.expert_id) == self.num_layers)
        if self.spec.install_module_hooks and self.spec.hook_modules:
            self._install_layer_hooks()
        if self.spec.vae_module is not None:
            self._install_vae_hooks(self.spec.vae_module)
        return {
            "expert_id": self.expert_id,
            "layer_stride_mib": self.layer_stride_mib,
            "initial_resident_layers": vmm.expert_resident_count(self.expert_id),
            "lazy_host_mirror": bool(lazy_d2d),
        }

    def set_budget_coordinator(self, coordinator: Any | None) -> None:
        self._budget_coordinator = coordinator

    def set_wait_gate(self, predicate: Callable[[], bool] | None) -> None:
        self._should_wait_predicate = predicate

    def set_scope_vae_gate(self, gate: VaeScopeGate | Callable[..., bool] | None) -> None:
        self._vae_scope_gate = _normalize_vae_scope_gate(gate)

    @property
    def _should_scope_vae_predicate(self) -> VaeScopeGate | None:
        return self._vae_scope_gate

    @_should_scope_vae_predicate.setter
    def _should_scope_vae_predicate(self, gate: VaeScopeGate | Callable[..., bool] | None) -> None:
        self.set_scope_vae_gate(gate)

    def wait_layer_if_needed(self, layer_idx: int, method_tag: str = "forward") -> None:
        if self.vmm is None or not self._generation_active or (self._should_wait_predicate is not None and not self._should_wait_predicate()):
            return
        self.layer_hook_calls += 1
        self.hook_methods_triggered.add(method_tag)
        if self._all_resident_synced:
            return
        lid = int(layer_idx)
        self.vmm.wait_expert_layer(self.expert_id, lid, _current_cuda_stream_ptr(self.vmm.device))
        self._waited_layers.add(lid)
        if len(self._waited_layers) >= self.num_layers:
            self._all_resident_synced, self._has_pending_async_prefetch = True, False

    def _install_layer_hooks(self) -> None:
        idx_map = (
            self.spec.hook_layer_indices
            if len(self.spec.hook_layer_indices) == len(self.spec.hook_modules)
            else list(range(len(self.spec.hook_modules)))
        )
        for mod, layer_idx in zip(self.spec.hook_modules, idx_map):
            if hasattr(mod, "register_forward_pre_hook"):
                self._hook_handles.append(mod.register_forward_pre_hook(lambda _m, _inp, idx=layer_idx: self.wait_layer_if_needed(idx, "forward")))
            for meth_name in self.spec.extra_hook_methods:
                orig_fn = getattr(mod, meth_name, None)
                if callable(orig_fn):
                    def _wrapped(*args: Any, _idx: int = layer_idx, _tag: str = meth_name, _fn: Any = orig_fn, **kwargs: Any) -> Any:
                        self.wait_layer_if_needed(_idx, _tag)
                        return _fn(*args, **kwargs)

                    setattr(mod, meth_name, _wrapped)
                    self._wrapped_layer_methods.append((mod, meth_name, orig_fn))

    def _wrap_vae_callable(self, orig_fn: Callable[..., Any], *, is_decode: bool, output_cloner: Callable[[Any], Any] | None = None) -> Callable[..., Any]:
        eff_cloner = output_cloner if output_cloner is not None else self._vae_output_cloner

        def _call_scope_gate(shape: VaeShapeInfo) -> bool:
            gate = getattr(self, "_vae_scope_gate", None)
            if gate is None:
                return True
            return bool(gate.should_scope_vae(shape))

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            assert self.vmm is not None
            vmm = self.vmm
            budget_coord = getattr(self, "_budget_coordinator", None)
            vae_h: int | None = None
            vae_w: int | None = None
            vae_b: int | None = None
            sample_t = args[0] if args else next((kwargs[k] for k in ("z", "x", "sample", "latents") if kwargs.get(k) is not None), None)
            shp = getattr(sample_t, "shape", None)
            if shp is not None and len(shp) >= 4:
                vae_b = max(1, int(shp[0]))
                h_t, w_t = int(shp[-2]), int(shp[-1])
                if is_decode and max(h_t, w_t) <= 256:
                    vae_h, vae_w = h_t * 8, w_t * 8
                else:
                    vae_h, vae_w = h_t, w_t
            shape_info = VaeShapeInfo(is_decode=bool(is_decode), height=vae_h, width=vae_w, batch_size=vae_b)
            if getattr(self, "_vae_scope_gate", None) is not None and not _call_scope_gate(shape_info):
                try:
                    return orig_fn(*args, **kwargs)
                except BaseException as exc:
                    if not is_oom_exception(exc):
                        raise
                    reclaimed_pt_b = 0
                    try:
                        import traceback

                        if exc.__traceback__ is not None:
                            traceback.clear_frames(exc.__traceback__)
                        gc.collect()
                        reclaimed_pt_b = _release_torch_cache(
                            "pager_unscoped_vae_oom",
                            budget_coordinator=budget_coord,
                            vmm=vmm,
                            allow_inside_pool=True,
                        )
                    except Exception:
                        pass
                    if reclaimed_pt_b >= 256 * MIB and not _call_scope_gate(shape_info):
                        try:
                            return orig_fn(*args, **kwargs)
                        except BaseException as exc2:
                            if not is_oom_exception(exc2):
                                raise
                            try:
                                import traceback

                                if exc2.__traceback__ is not None:
                                    traceback.clear_frames(exc2.__traceback__)
                                gc.collect()
                                _release_torch_cache(
                                    "pager_unscoped_vae_oom_retry",
                                    budget_coordinator=budget_coord,
                                    vmm=vmm,
                                    allow_inside_pool=True,
                                )
                            except Exception:
                                pass
            if getattr(self, "mirror", None) is None:
                # Native 40 GB lazy host-mirror fast path: keep experts pinned so Arena-2 uses free fine-KV
                # bundles / overflow super-handles first without allocating a 12.25 GiB host memfd mirror
                # per GPU. Only materialize the host mirror + unpin experts if Arena-2 genuinely hits OOM.
                try:
                    return (
                        vmm.run_in_transient_scope(orig_fn, *args, clone_fn=eff_cloner, **kwargs)
                        if eff_cloner is not None
                        else vmm.run_in_transient_scope(orig_fn, *args, **kwargs)
                    )
                except BaseException as exc_lazy:
                    if not is_oom_exception(exc_lazy):
                        raise
                    try:
                        import traceback

                        if exc_lazy.__traceback__ is not None:
                            traceback.clear_frames(exc_lazy.__traceback__)
                        gc.collect()
                        _release_torch_cache(
                            "pager_lazy_arena2_vae_oom",
                            budget_coordinator=budget_coord,
                            vmm=vmm,
                            allow_inside_pool=True,
                        )
                    except Exception:
                        pass
                    self.materialize_host_mirror_from_vmm()
            was_gen_active, had_pending, prev_res = self._generation_active, self._has_pending_async_prefetch, vmm.expert_resident_count(self.expert_id)
            self._generation_active = self._all_resident_synced = False
            self._waited_layers.clear()
            vmm.set_expert_pinned(self.expert_id, False)
            completed_ok = False
            try:
                out = vmm.run_in_transient_scope(orig_fn, *args, clone_fn=eff_cloner, **kwargs) if eff_cloner is not None else vmm.run_in_transient_scope(orig_fn, *args, **kwargs)
                completed_ok = True
                return out
            finally:
                try:
                    if completed_ok and (not is_decode) and self._suppress_vae_encode_restore <= 0:
                        pol, cur_res = self.spec.vae_encode_restore, vmm.expert_resident_count(self.expert_id)
                        has_hooks = bool(self.spec.install_module_hooks and self.spec.hook_modules)
                        if was_gen_active:
                            target_res = self.num_layers if had_pending else prev_res
                            if cur_res < target_res:
                                if pol == "sync" and not has_hooks:
                                    self._ensure_expert_headroom(target_res - cur_res)
                                    vmm.load_expert_layers_sync(self.expert_id, 0, target_res)
                                    self._has_pending_async_prefetch = False
                                elif pol != "none" or has_hooks:
                                    self._ensure_expert_headroom(target_res - cur_res)
                                    vmm.prefetch_expert_async(self.expert_id, 0, target_res)
                                    self._has_pending_async_prefetch = True
                                    if cur_res == 0:
                                        vmm.wait_expert_layer(self.expert_id, 0, _current_cuda_stream_ptr(vmm.device))
                        elif pol == "sync" and cur_res < self.num_layers:
                            self._ensure_expert_headroom(self.num_layers - cur_res)
                            vmm.load_expert_layers_sync(self.expert_id, 0, self.num_layers)
                            self._has_pending_async_prefetch = False
                        elif pol == "async" and cur_res < prev_res:
                            # Bug A9.4: ensure expert headroom before async post-encode prefetch
                            self._ensure_expert_headroom(prev_res - cur_res)
                            vmm.prefetch_expert_async(self.expert_id, 0, prev_res)
                            self._has_pending_async_prefetch = True
                finally:
                    self._generation_active = was_gen_active
                    if was_gen_active:
                        vmm.set_expert_pinned(self.expert_id, True)
                        self._all_resident_synced = bool((not self._has_pending_async_prefetch) and vmm.expert_resident_count(self.expert_id) == self.num_layers)

        return _wrapped

    def _install_vae_hooks(self, vae_mod: Any) -> None:
        for meth_name in ("decode", "encode"):
            orig_fn = getattr(vae_mod, meth_name, None)
            if callable(orig_fn):
                setattr(vae_mod, meth_name, self._wrap_vae_callable(orig_fn, is_decode=(meth_name == "decode"), output_cloner=self._vae_output_cloner))
                self._orig_vae_methods.append((vae_mod, meth_name, orig_fn))

    def _ensure_expert_headroom(self, missing_layers: int, *, exclude_session_ids: Sequence[int] = ()) -> int:
        if self.vmm is None or missing_layers <= 0:
            return 0
        margin = min(512 * MIB, self.layer_stride_bytes) if self.layer_stride_bytes >= 256 * MIB else 0
        if self.uses_variable_stride and callable(getattr(self.vmm, "expert_is_resident", None)):
            missing_bytes = sum(
                self.layer_strides_bytes[i] for i in range(self.num_layers) if not self.vmm.expert_is_resident(self.expert_id, i)
            )
            if missing_bytes <= 0:
                missing_bytes = sum(sorted(self.layer_strides_bytes, reverse=True)[: int(missing_layers)])
            needed_bytes = int(missing_bytes) + margin
        else:
            needed_bytes = int(missing_layers) * self.layer_stride_bytes + margin
        return int(self.vmm.ensure_expert_headroom(self.expert_id, needed_bytes, exclude_session_ids=exclude_session_ids, stream=_current_cuda_stream_ptr(self.vmm.device)))

    def resident_alpha(self) -> float:
        return (self.vmm.expert_resident_count(self.expert_id) / float(self.num_layers)) if (self.vmm is not None and self.num_layers > 0) else 0.0

    def ensure_all_resident_sync(self, *, exclude_session_ids: Sequence[int] = ()) -> None:
        if self.vmm is None:
            return
        cur = self.vmm.expert_resident_count(self.expert_id)
        if cur < self.num_layers:
            self._ensure_expert_headroom(self.num_layers - cur, exclude_session_ids=exclude_session_ids)
            self.vmm.load_expert_layers_sync(self.expert_id, 0, self.num_layers)
        self._has_pending_async_prefetch = False
        self._waited_layers.clear()
        self._all_resident_synced = bool(self.vmm.expert_resident_count(self.expert_id) == self.num_layers)

    def restore_free_super_layers_async(self) -> int:
        if self.vmm is None or self.expert_id < 0 or self.layer_stride_bytes <= 0:
            return 0
        cur_res = int(self.vmm.expert_resident_count(self.expert_id))
        if cur_res >= self.num_layers:
            return 0
        st = self.vmm.stats_dict()
        free_super_b = int(st.get("super_pool_free_handles", 0)) * int(st.get("super_handle_bytes", 0))
        if self.uses_variable_stride:
            can_restore, acc_b = 0, 0
            for lidx in range(cur_res, self.num_layers):
                sb = self.layer_strides_bytes[lidx]
                if acc_b + sb > free_super_b:
                    break
                acc_b += sb
                can_restore += 1
        else:
            can_restore = min(self.num_layers - cur_res, free_super_b // self.layer_stride_bytes)
        if can_restore <= 0:
            return 0
        queued = int(self.vmm.prefetch_expert_async(self.expert_id, cur_res, cur_res + can_restore))
        if queued > 0:
            self._has_pending_async_prefetch = True
        return queued

    def set_residency_alpha(self, alpha: float) -> int:
        assert self.vmm is not None
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError("alpha must be in [0.0, 1.0]")
        target = max(0, min(self.num_layers, int(round(float(alpha) * self.num_layers))))
        if target < self.num_layers and self.mirror is None:
            self.materialize_host_mirror_from_vmm()
        self._generation_active = self._all_resident_synced = self._has_pending_async_prefetch = False
        self._waited_layers.clear()
        if not self._lazy_pinned_no_mirror:
            self.vmm.set_expert_pinned(self.expert_id, False)
        if target < self.num_layers:
            self.vmm.evict_expert_range(self.expert_id, target, self.num_layers, _current_cuda_stream_ptr(self.vmm.device))
        cur = self.vmm.expert_resident_count(self.expert_id)
        if target > cur:
            self._ensure_expert_headroom(target - cur)
        if target > 0:
            self.vmm.load_expert_layers_sync(self.expert_id, 0, target)
        res = int(self.vmm.expert_resident_count(self.expert_id))
        self._all_resident_synced = bool(res == self.num_layers)
        return res

    @contextmanager
    def generation_mode(self, prefetch_all: bool = True, pacer: Any = None, rank: int = 0, *, exclude_session_ids: Sequence[int] = ()):
        assert self.vmm is not None
        vmm, cur = self.vmm, self.vmm.expert_resident_count(self.expert_id)
        pacer_cm: Any = None
        if pacer is not None and prefetch_all and max(0, self.num_layers - cur) >= min(8, max(1, self.num_layers // 4)):
            pacer_cm = pacer.acquire_process_slot(int(rank)) if hasattr(pacer, "acquire_process_slot") else (pacer if (hasattr(pacer, "__enter__") and hasattr(pacer, "__exit__")) else None)

        pacer_lock = threading.Lock() if pacer_cm is not None else None
        with self._state_lock:
            prev_cb = self._active_pacer_release_cb
        pacer_held, h2d_thread = False, None

        def _release_pacer_once(sync_stream: bool = False) -> None:
            nonlocal pacer_held
            if pacer_cm is None or pacer_lock is None:
                return
            with pacer_lock:
                if not pacer_held:
                    return
                if sync_stream:
                    _sync_cuda_stream(vmm.device)
                pacer_held = False
                pacer_cm.__exit__(None, None, None)

        if pacer_cm is not None:
            pacer_cm.__enter__()
            pacer_held = True
            with self._state_lock:
                self._active_pacer_release_cb = _release_pacer_once

        pinned_entered = False
        try:
            if prefetch_all and cur < self.num_layers:
                self._ensure_expert_headroom(self.num_layers - cur, exclude_session_ids=exclude_session_ids)
            vmm.set_expert_pinned(self.expert_id, True)
            with self._state_lock:
                pinned_entered = self._generation_active = True
                self._waited_layers.clear()
            if vmm.expert_resident_count(self.expert_id) == self.num_layers and not self._has_pending_async_prefetch:
                with self._state_lock:
                    self._all_resident_synced = True
                _release_pacer_once(False)
            else:
                with self._state_lock:
                    self._all_resident_synced = False
                if prefetch_all and ((self.spec.install_module_hooks and self.spec.hook_modules) or self._should_wait_predicate is not None):
                    if vmm.prefetch_expert_async(self.expert_id, 0, self.num_layers) > 0:
                        self._has_pending_async_prefetch = True
                        if callable(getattr(vmm, "sync_expert_h2d", None)) and not bool(getattr(vmm, "is_simulated", False)):
                            eid = int(self.expert_id)

                            def _wait_rel() -> None:
                                try:
                                    vmm.sync_expert_h2d(eid)
                                except Exception:
                                    pass
                                finally:
                                    _release_pacer_once(False)

                            h2d_thread = threading.Thread(target=_wait_rel, name=f"ms-h2d-pacer-rel-{eid}", daemon=True)
                            h2d_thread.start()
                        else:
                            _release_pacer_once(False)
                    else:
                        _release_pacer_once(False)
                else:
                    if prefetch_all:
                        self.ensure_all_resident_sync(exclude_session_ids=exclude_session_ids)
                    _release_pacer_once(False)
            yield self
        finally:
            # Bug A9.1: ALWAYS join in-flight H2D completion threads BEFORE releasing pacer callbacks
            # so the `HalfNodeH2DPacer` flock is never released while H2D transfers are still running.
            with self._state_lock:
                cur_cb = self._active_pacer_release_cb
                self._active_pacer_release_cb = prev_cb
                resumed_thr = self._active_pacer_release_thread
                self._active_pacer_release_thread = None
            if resumed_thr is not None:
                resumed_thr.join(timeout=10.0)
            if h2d_thread is not None:
                h2d_thread.join(timeout=10.0)
            if cur_cb is not None and cur_cb is not _release_pacer_once:
                try:
                    cur_cb(False)
                except Exception:
                    pass
            _release_pacer_once(False)
            with self._state_lock:
                self._generation_active = self._all_resident_synced = False
                self._waited_layers.clear()
            if pinned_entered and not self._lazy_pinned_no_mirror:
                vmm.set_expert_pinned(self.expert_id, False)

    def resume_generation_prefetch_async(
        self,
        *,
        pacer: Any = None,
        rank: int = 0,
        exclude_session_ids: Sequence[int] = (),
    ) -> int:
        """Re-pin and asynchronously prefetch evicted generation layers under `HalfNodeH2DPacer` after preemption (`ADOPT-8`)."""
        assert self.vmm is not None
        vmm = self.vmm
        with self._state_lock:
            prev_thr = self._active_pacer_release_thread
            self._active_pacer_release_thread = None
            prev_cb = self._active_pacer_release_cb
        if prev_thr is not None:
            prev_thr.join(timeout=10.0)
        if callable(prev_cb):
            prev_cb(False)

        cur_res = int(vmm.expert_resident_count(self.expert_id))
        missing = max(0, self.num_layers - cur_res)
        if missing <= 0:
            vmm.set_expert_pinned(self.expert_id, True)
            with self._state_lock:
                self._generation_active = True
                self._waited_layers.clear()
                self._all_resident_synced = not self._has_pending_async_prefetch
            return 0

        pacer_cm: Any = None
        if pacer is not None and missing >= min(8, max(1, self.num_layers // 4)):
            pacer_cm = pacer.acquire_process_slot(int(rank)) if hasattr(pacer, "acquire_process_slot") else (pacer if (hasattr(pacer, "__enter__") and hasattr(pacer, "__exit__")) else None)
        pacer_lock = threading.Lock() if pacer_cm is not None else None
        pacer_held = False

        def _release_resumed_once(sync_stream: bool = False) -> None:
            nonlocal pacer_held
            if pacer_cm is None or pacer_lock is None:
                return
            with pacer_lock:
                if not pacer_held:
                    return
                if sync_stream:
                    _sync_cuda_stream(vmm.device)
                pacer_held = False
                pacer_cm.__exit__(None, None, None)

        if pacer_cm is not None:
            pacer_cm.__enter__()
            pacer_held = True
            with self._state_lock:
                self._active_pacer_release_cb = _release_resumed_once

        pinned_in_resume = False
        thr: threading.Thread | None = None
        try:
            self._ensure_expert_headroom(missing, exclude_session_ids=exclude_session_ids)
            vmm.set_expert_pinned(self.expert_id, True)
            pinned_in_resume = True
            with self._state_lock:
                self._generation_active = True
                self._waited_layers.clear()
            queued = int(vmm.prefetch_expert_async(self.expert_id, 0, self.num_layers))
            with self._state_lock:
                self._has_pending_async_prefetch = bool(queued > 0)
                self._all_resident_synced = False
            if pacer_cm is not None and queued > 0 and callable(getattr(vmm, "sync_expert_h2d", None)) and not bool(getattr(vmm, "is_simulated", False)):
                eid = int(self.expert_id)

                def _wait_and_rel() -> None:
                    try:
                        vmm.sync_expert_h2d(eid)
                    except Exception:
                        pass
                    finally:
                        _release_resumed_once(False)

                thr = threading.Thread(target=_wait_and_rel, name=f"ms-h2d-resume-rel-{eid}", daemon=True)
                with self._state_lock:
                    self._active_pacer_release_thread = thr
                thr.start()
            else:
                _release_resumed_once(False)
            self.wait_layer_if_needed(0, "post_preempt_resume")
            return queued
        except BaseException:
            # Bug A9.2: roll back expert pin, generation state, and pacer thread on prefetch/wait failure
            if thr is not None:
                thr.join(timeout=10.0)
                with self._state_lock:
                    if self._active_pacer_release_thread is thr:
                        self._active_pacer_release_thread = None
            _release_resumed_once(False)
            with self._state_lock:
                if self._active_pacer_release_cb is _release_resumed_once:
                    self._active_pacer_release_cb = None
                self._generation_active = False
                self._all_resident_synced = False
                self._has_pending_async_prefetch = False
                self._waited_layers.clear()
            if pinned_in_resume and not self._lazy_pinned_no_mirror:
                try:
                    vmm.set_expert_pinned(self.expert_id, False)
                except Exception:
                    pass
            raise

    def unbind_vmm_keep_mirror(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        for mod, meth_name, orig_fn in (*self._wrapped_layer_methods, *self._orig_vae_methods):
            setattr(mod, meth_name, orig_fn)
        self._wrapped_layer_methods.clear()
        self._orig_vae_methods.clear()
        for plan in self.plans:
            for ps in plan.params:
                p = ps.param_ref
                if p is not None and hasattr(p, "detach"):
                    import torch

                    p.data = torch.empty(0, dtype=p.dtype, device=p.device)
                elif p is not None and hasattr(p, "bound_view"):
                    p.bound_view = None
        self._va_views.clear()
        self._generation_active, self.expert_id, self.vmm = False, -1, None

    def close(self) -> None:
        self.unbind_vmm_keep_mirror()
        if self.mirror is not None and self._owns_mirror:
            self.mirror.close()
        self.mirror = None


def drop_partition_weights(
    spec: ExpertPartitionSpec,
    device: Any | None = None,
    *,
    budget_coordinator: Any | None = None,
) -> int:
    import torch

    dropped = 0
    for plan in spec.plans:
        for ps in plan.params:
            p = ps.param_ref
            if p is not None and hasattr(p, "data"):
                dropped += ps.nbytes
                p.data = torch.empty(0, dtype=p.dtype, device=(device if device is not None else p.device))
    gc.collect()
    _release_torch_cache(
        "pager_drop_partition_weights",
        budget_coordinator=budget_coordinator,
        device=device,
        allow_inside_pool=False,
    )
    return dropped


class StaticFissionDropper:
    """Baseline `static_nccl_fission` secondary-expert dropper driven declaratively by `ExpertPartitionSpec`."""

    def __init__(
        self,
        spec: ExpertPartitionSpec,
        device: Any | None = None,
        *,
        budget_coordinator: Any | None = None,
    ) -> None:
        self.spec, self.device, self.dropped_bytes = spec, device, 0
        self._budget_coordinator = budget_coordinator

    def set_budget_coordinator(self, coordinator: Any | None) -> None:
        self._budget_coordinator = coordinator

    def drop(self) -> int:
        self.dropped_bytes = drop_partition_weights(
            self.spec,
            device=self.device,
            budget_coordinator=self._budget_coordinator,
        )
        return self.dropped_bytes

    def close(self) -> None:
        return None


class NaiveHostOffloader:
    """Baseline pinned-CPU async H2D/D2H weight offloader with ref-counted `hold_resident()` guard."""

    def __init__(
        self,
        spec: ExpertPartitionSpec,
        device: Any,
        *,
        budget_coordinator: Any | None = None,
    ) -> None:
        self.spec, self.device = spec, device
        self._budget_coordinator = budget_coordinator
        self._cpu_shadows: list[tuple[Any, Any]] = []
        self._resident_on_gpu, self._hold_depth, self._pinned_host = True, 0, False
        self.swap_in_count, self.last_h2d_ms, self.total_h2d_ms, self.total_bytes = 0, 0.0, 0.0, 0

    def set_budget_coordinator(self, coordinator: Any | None) -> None:
        self._budget_coordinator = coordinator

    @property
    def is_resident(self) -> bool:
        return self._resident_on_gpu

    @property
    def is_pinned_host(self) -> bool:
        return self._pinned_host

    @property
    def hold_depth(self) -> int:
        return self._hold_depth

    def _is_cuda_device(self) -> bool:
        import torch

        if not torch.cuda.is_available():
            return False
        dt = getattr(self.device, "type", None)
        return (str(dt) == "cuda") if dt is not None else str(self.device).startswith("cuda")

    def offload_to_cpu(self) -> int:
        import torch

        is_cuda, moved, pinned_all = self._is_cuda_device(), 0, self._is_cuda_device()
        self._cpu_shadows.clear()
        to_empty: list[Any] = []
        for plan in self.spec.plans:
            for ps in plan.params:
                p = ps.param_ref
                if p is not None and hasattr(p, "detach"):
                    src = p.detach().contiguous()
                    if is_cuda:
                        try:
                            cpu_t = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=True)
                            cpu_t.copy_(src, non_blocking=True)
                        except RuntimeError:
                            pinned_all, cpu_t = False, src.cpu()
                    else:
                        pinned_all, cpu_t = False, src.cpu().clone()
                    self._cpu_shadows.append((p, cpu_t))
                    to_empty.append(p)
                    moved += ps.nbytes
        if is_cuda:
            torch.cuda.current_stream(self.device).synchronize()
        for p in to_empty:
            p.data = torch.empty(0, dtype=p.dtype, device=self.device)
        self._pinned_host, self._resident_on_gpu, self._hold_depth = bool(pinned_all and self._cpu_shadows), False, 0
        self.total_bytes = int(moved)
        gc.collect()
        if is_cuda:
            _release_torch_cache(
                "naive_offload_to_cpu",
                budget_coordinator=self._budget_coordinator,
                device=self.device,
                allow_inside_pool=False,
            )
        return moved

    def swap_in_sync(self) -> bool:
        if self._resident_on_gpu or not self._cpu_shadows:
            return False
        import torch

        is_cuda, t0 = self._is_cuda_device(), time.perf_counter()
        try:
            for p, cpu_t in self._cpu_shadows:
                if p.numel() == 0:
                    p.data = cpu_t.to(self.device, non_blocking=is_cuda)
            if is_cuda:
                torch.cuda.current_stream(self.device).synchronize()
        except BaseException:
            if is_cuda:
                try:
                    torch.cuda.current_stream(self.device).synchronize()
                except Exception:
                    pass
            for p, _ in self._cpu_shadows:
                if p.numel() > 0:
                    p.data = torch.empty(0, dtype=p.dtype, device=self.device)
            self._resident_on_gpu = False
            if is_cuda:
                _release_torch_cache(
                    "naive_swap_in_oom_cleanup",
                    budget_coordinator=self._budget_coordinator,
                    device=self.device,
                    allow_inside_pool=True,
                )
            raise
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.last_h2d_ms, self.total_h2d_ms, self.swap_in_count, self._resident_on_gpu = round(dt_ms, 3), self.total_h2d_ms + dt_ms, self.swap_in_count + 1, True
        return True

    def drop_from_gpu(self, *, force: bool = False) -> None:
        if ((not force) and self._hold_depth > 0) or not self._cpu_shadows or not self._resident_on_gpu:
            return
        import torch

        is_cuda = self._is_cuda_device()
        if is_cuda:
            torch.cuda.current_stream(self.device).synchronize()
        for p, _ in self._cpu_shadows:
            p.data = torch.empty(0, dtype=p.dtype, device=self.device)
        self._resident_on_gpu = False
        if is_cuda:
            _release_torch_cache(
                "naive_drop_from_gpu",
                budget_coordinator=self._budget_coordinator,
                device=self.device,
                allow_inside_pool=False,
            )

    def acquire_resident(self, *, swap_in: bool = True) -> bool:
        self._hold_depth += 1
        if swap_in:
            try:
                return self.swap_in_sync()
            except BaseException:
                self._hold_depth = max(0, self._hold_depth - 1)
                raise
        return False

    def release_resident(self, *, drop_when_zero: bool = True) -> None:
        if self._hold_depth > 0:
            self._hold_depth -= 1
        if self._hold_depth == 0 and drop_when_zero:
            self.drop_from_gpu()

    @contextmanager
    def hold_resident(self, *, swap_in: bool = True, drop_on_release: bool = True) -> Iterator["NaiveHostOffloader"]:
        self.acquire_resident(swap_in=swap_in)
        try:
            yield self
        finally:
            self.release_resident(drop_when_zero=drop_on_release)

    def close(self) -> None:
        self._hold_depth, self._resident_on_gpu, self._pinned_host, self.total_bytes = 0, False, False, 0
        self._cpu_shadows.clear()
