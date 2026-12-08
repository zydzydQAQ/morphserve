"""Deep `UnifiedModelRuntime(CPTGModelAdapter)` owning memory planning, VMM/pager lifecycle, pinning, eviction, OOM retry, and `TransferViewLease` I/O ONCE for all model backends."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import contextmanager
import gc
import inspect
import os
import threading
import time
import traceback
from typing import Any, Callable

from morphserve._core import (
    bagel_quota_cuda_reserve_mib,
    control_rpc,
    internvlu_quota_cuda_reserve_mib,
)
from morphserve.vmm import (
    LayerExpertPager,
    NaiveHostOffloader,
    NumaMemfdMirror,
    TriPoolVMM,
    VmmOutOfMemoryError,
)
from morphserve.vmm.pager import StaticFissionDropper

from .backend_seam import (
    BackendManifest,
    ModelBackendAdapter,
    RuntimeMemoryHooks,
    TransferViewLease,
)
from .base import (
    CPTGModelAdapter,
    PackedTransferState,
    _FallbackHostMirror,
    _GpuNvmlPoller,
    compute_vmm_available_kv_bytes,
    copy_chunk_to_views,
    copy_views_to_chunk,
    is_oom_exception,
)
from .device_probe import CudaGpuDeviceProbe, FakeGpuDeviceProbe, GpuDeviceProbe

MIB = 1024**2
GIB = 1024**3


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


def _gather_views_to_payload(views: Sequence[Any], device: Any) -> Any:
    if not views:
        try:
            import torch

            if isinstance(device, torch.device):
                return torch.empty((0,), dtype=torch.uint8, device=device)
        except ImportError:
            pass
        return b""
    first = views[0]
    if hasattr(first, "numel") and hasattr(first, "copy_"):
        import torch

        total = sum(int(v.numel()) for v in views)
        target_dev = getattr(first, "device", device)
        flat = torch.empty((total,), dtype=torch.uint8, device=target_dev)
        if total > 0:
            copy_views_to_chunk(views, 0, flat)
        return flat
    return b"".join(bytes(v) for v in views)


def _scatter_payload_to_views(raw_payload: Any, views: Sequence[Any]) -> int:
    if not views or raw_payload is None:
        return 0
    first = views[0]
    if hasattr(first, "numel") and hasattr(first, "copy_"):
        import torch

        if torch.is_tensor(raw_payload):
            src_t = raw_payload.view(torch.uint8).reshape(-1)
        else:
            src_t = torch.frombuffer(bytearray(raw_payload), dtype=torch.uint8)
        target_dev = getattr(first, "device", None)
        if target_dev is not None and src_t.device != target_dev:
            src_t = src_t.to(target_dev)
        return copy_chunk_to_views(views, 0, src_t)
    raw_bytes = bytes(raw_payload)
    pos, total = 0, len(raw_bytes)
    for v in views:
        vlen = len(v)
        take = min(vlen, max(0, total - pos))
        if take > 0:
            v[:take] = raw_bytes[pos : pos + take]
            pos += take
        if pos >= total:
            break
    return pos


class UnifiedModelRuntime(CPTGModelAdapter):
    """Unified Layer 3 model runtime implementing `CPTGModelAdapter` atop any narrow `ModelBackendAdapter`."""

    def __init__(
        self,
        rank: int,
        policy: Any,
        backend: ModelBackendAdapter,
        *,
        cuda_probe: GpuDeviceProbe | None = None,
        vmm_factory: Callable[..., Any] | None = None,
        mirror_factory: Callable[..., Any] | None = None,
        numa_node: int = 0,
    ) -> None:
        self.rank = int(rank)
        self.policy = policy
        self.backend = backend
        self.manifest: BackendManifest = backend.manifest
        self.architecture = str(self.manifest.architecture)
        self.num_expert_layers = int(self.manifest.num_expert_layers)
        self.numa_node = int(numa_node)
        self.role = policy.role_of(self.rank) if hasattr(policy, "role_of") else "hybrid"

        self.cuda_probe: GpuDeviceProbe = (
            cuda_probe if cuda_probe is not None else CudaGpuDeviceProbe(device_index=self.rank)
        )
        self.device = self.cuda_probe.device
        self.cuda_device_index = int(self.cuda_probe.device_index)
        self._vmm_factory = vmm_factory
        self._mirror_factory = mirror_factory

        self.vmm: Any = None
        self.pacer: Any = None
        self.pager: LayerExpertPager | None = None
        self.secondary_pager: LayerExpertPager | None = None
        self.naive_offloader: NaiveHostOffloader | None = None
        self.secondary_naive_offloader: NaiveHostOffloader | None = None
        self.fission_dropper: StaticFissionDropper | None = None
        self._memory_hooks: RuntimeMemoryHooks | None = None

        self._memory_plan: dict[str, Any] = {}
        self._quota_constrained = False
        self._vmm_initial_pool_mib = 0.0
        self._max_reserved_mib = 0.0
        self._max_driver_used_mib = 0.0
        self._max_pytorch_reserved_mib = 0.0
        self._nvml_poller: _GpuNvmlPoller | None = None
        self._nvml_sm_util_mean_pct = 0.0
        self._nvml_sm_util_samples = 0
        self._nvml_mem_util_mean_pct = 0.0
        self._nvml_mem_util_samples = 0
        self._effective_hbm_util_mean_pct = 0.0
        self._effective_hbm_util_samples = 0

        self._initial_bound_alpha = float(
            policy.initial_alphas.get(self.rank, 1.0) if hasattr(policy, "initial_alphas") else 1.0
        )
        self._initial_secondary_alpha = 0.0
        self._fallback_alpha = self._initial_bound_alpha

        self._ctx_lock = threading.RLock()
        self._active_ctx_pins: dict[str, int] = {}
        self._direct_swapped_stream_pins: dict[str, int] = {}
        self._ctx_last_used_s: dict[str, float] = {}
        self._active_send_leases: dict[str, list[TransferViewLease]] = {}
        self._release_drain_cb: Callable[[], int] | None = None

        self._kv_host_swap_outs = 0
        self._kv_host_swap_ins = 0
        self._kv_host_pinned_bytes = 0
        self._kv_recompute_evictions = 0
        self._kv_recompute_restores = 0
        self._suppress_oom_overflow_trim = False

        self._init_partitions()

    def _init_partitions(self) -> None:
        specs = tuple(self.backend.build_partition_specs(self.policy, self.role) or ())
        if not specs:
            return
        is_static_fission = getattr(self.policy, "routing_mode", "") in ("static_nccl_fission", "twostage_shm")
        primary_spec = specs[0]
        if is_static_fission:
            if self.role == "und":
                self.fission_dropper = StaticFissionDropper(primary_spec, device=self.device)
                self._update_hwm()
                self.fission_dropper.drop()
        elif bool(getattr(self.policy, "use_naive_offload", False)):
            self.naive_offloader = NaiveHostOffloader(primary_spec, device=self.device)
            self._update_hwm()
            self.naive_offloader.offload_to_cpu()
        elif bool(getattr(self.policy, "use_expert_pager", False)):
            self.pager = LayerExpertPager(
                primary_spec,
                numa_node=self.numa_node,
                vae_output_cloner=getattr(primary_spec, "vae_output_cloner", None),
            )

        if len(specs) >= 2 and not is_static_fission:
            sec_spec = specs[1]
            if self.pager is not None and bool(getattr(self.policy, "use_tripool_vmm", False)):
                self.secondary_pager = LayerExpertPager(sec_spec, numa_node=self.numa_node)
            elif self.naive_offloader is not None and bool(getattr(self.policy, "use_naive_offload", False)):
                self.secondary_naive_offloader = NaiveHostOffloader(sec_spec, device=self.device)
                self._update_hwm()
                self.secondary_naive_offloader.offload_to_cpu()

    @property
    def total_mirror_bytes(self) -> int:
        return (self.pager.total_mirror_bytes if self.pager is not None else 0) + (
            self.secondary_pager.total_mirror_bytes if self.secondary_pager is not None else 0
        )

    @property
    def max_stage_mirror_bytes(self) -> int:
        return max(
            self.pager.total_mirror_bytes if self.pager is not None else 0,
            self.secondary_pager.total_mirror_bytes if self.secondary_pager is not None else 0,
        )

    @staticmethod
    def _pager_has_live_params(pager: LayerExpertPager) -> bool:
        for plan in pager.plans:
            for ps in plan.params:
                if ps.param_ref is not None:
                    return True
        return False

    def _attach_single_pager_mirror(
        self,
        pager: LayerExpertPager,
        shared_mirror: Any | None,
        *,
        populate: bool,
        mirror_offset: int,
    ) -> None:
        if shared_mirror is not None:
            if int(getattr(shared_mirror, "nbytes", 0)) >= mirror_offset + pager.total_mirror_bytes:
                pager.offload_to_shared_mirror(shared_mirror, populate=populate, mirror_offset=mirror_offset)
            else:
                pager.attach_mirror(shared_mirror, owns_mirror=False, mirror_offset=0)
            return

        if self._mirror_factory is not None:
            mirror = self._mirror_factory(
                nbytes=max(4096, pager.total_mirror_bytes),
                numa_node=self.numa_node,
                name=f"ms_{pager.spec.name}_r{self.rank}",
            )
            pager.attach_mirror(mirror, owns_mirror=True, mirror_offset=0)
            return

        if self._pager_has_live_params(pager):
            pager.offload_to_host_mirror()
            return

        # Compact mirror for simulated/synthetic specs whose plans hold metadata-only ParamSlices.
        compact_b = max(4096, min(4 * MIB, pager.total_mirror_bytes))
        if hasattr(os, "memfd_create"):
            mirror = NumaMemfdMirror.create(
                nbytes=compact_b,
                numa_node=self.numa_node,
                name=f"ms_{pager.spec.name}_r{self.rank}",
            )
        else:
            mirror = _FallbackHostMirror(nbytes=compact_b, numa_node=self.numa_node)
        pager.attach_mirror(mirror, owns_mirror=True, mirror_offset=0)

    def attach_expert_mirror(self, shared_mirror: Any | None, populate: bool = True) -> None:
        if self.pager is None:
            return
        self._attach_single_pager_mirror(self.pager, shared_mirror, populate=populate, mirror_offset=0)
        if self.secondary_pager is not None:
            self._attach_single_pager_mirror(
                self.secondary_pager,
                shared_mirror,
                populate=populate,
                mirror_offset=self.pager.total_mirror_bytes,
            )

    def _unused_reserved_bytes(self) -> int:
        if not self.cuda_probe.is_cuda:
            return 0
        return max(0, int(self.cuda_probe.memory_reserved()) - int(self.cuda_probe.memory_allocated()))

    def _aligned_pager_mirror_mib(self, handle_mib: int) -> int:
        if self.pager is None or int(getattr(self.pager, "total_mirror_bytes", 0)) <= 0:
            return 0
        mirror_mib = int((int(self.pager.total_mirror_bytes) + MIB - 1) // MIB)
        return ((mirror_mib + handle_mib - 1) // handle_mib) * handle_mib

    def _vmm_physical_pool_mib(self) -> float:
        if self.vmm is None:
            return 0.0
        st = self.vmm.stats_dict()
        for key in ("pool_total_bytes", "physical_pool_bytes"):
            if key in st:
                return float(st[key]) / MIB
        overflow_b = int(st.get("overflow_creates", 0)) * int(
            st.get("super_handle_bytes", int(getattr(self.policy, "super_handle_mib", 64)) * MIB)
        )
        return self._vmm_initial_pool_mib + float(overflow_b) / MIB

    def _ensure_nvml_poller(self) -> _GpuNvmlPoller | None:
        if not self.cuda_probe.is_cuda or isinstance(self.cuda_probe, FakeGpuDeviceProbe):
            return None
        if self._nvml_poller is None:
            self._nvml_poller = _GpuNvmlPoller(self.device, rank=self.rank, interval_s=0.075)
        self._nvml_poller.start()
        return self._nvml_poller

    def _sync_poller_snapshot(self, poller: _GpuNvmlPoller) -> float:
        snap = poller.snapshot_extended()
        if int(snap["sm_util_samples"]) > 0:
            self._nvml_sm_util_mean_pct, self._nvml_sm_util_samples = float(snap["sm_util_mean_pct"]), int(snap["sm_util_samples"])
        if int(snap["mem_util_samples"]) > 0:
            self._nvml_mem_util_mean_pct, self._nvml_mem_util_samples = float(snap["mem_util_mean_pct"]), int(snap["mem_util_samples"])
        if int(snap["hbm_util_samples"]) > 0:
            self._effective_hbm_util_mean_pct, self._effective_hbm_util_samples = float(snap["hbm_util_mean_pct"]), int(snap["hbm_util_samples"])
        return float(snap["peak_used_mib"])

    def _stop_nvml_poller(self) -> None:
        poller = self._nvml_poller
        if poller is None:
            return
        try:
            pk = self._sync_poller_snapshot(poller)
            self._max_driver_used_mib = max(self._max_driver_used_mib, pk)
            self._max_reserved_mib = max(self._max_reserved_mib, pk)
        finally:
            poller.stop()
            self._nvml_poller = None

    def _update_hwm(self) -> None:
        if not self.cuda_probe.is_cuda:
            vmm_mib = self._vmm_physical_pool_mib()
            self._max_driver_used_mib = max(self._max_driver_used_mib, vmm_mib)
            self._max_reserved_mib = max(self._max_reserved_mib, vmm_mib)
            return
        cur = float(self.cuda_probe.memory_reserved()) / MIB
        pk = float(self.cuda_probe.max_memory_reserved()) / MIB
        vmm_scope_pk = (
            float(getattr(self.vmm, "last_scope_default_peak_bytes", 0) or 0) / MIB if self.vmm is not None else 0.0
        )
        pt_peak = max(cur, pk, vmm_scope_pk)
        self._max_pytorch_reserved_mib = max(self._max_pytorch_reserved_mib, pt_peak)
        poller_peak = 0.0
        if self._nvml_poller is not None:
            sample_used = self._nvml_poller.sample_once()
            poller_peak = max(self._sync_poller_snapshot(self._nvml_poller), sample_used)
        free_drv, total_drv = self.cuda_probe.mem_get_info()
        vmm_pool_mib = self._vmm_physical_pool_mib()
        if int(total_drv) > 0:
            drv_used_mib = float(int(total_drv) - int(free_drv)) / MIB
            tot_mib = float(int(total_drv)) / MIB
            nvml_now = min(tot_mib, max(drv_used_mib, poller_peak))
            phys_now = max(nvml_now, min(tot_mib, cur + vmm_pool_mib), min(tot_mib, pt_peak))
            if self.vmm is None or not bool(getattr(self.policy, "allow_vmm_overflow", True)):
                phys_now = max(phys_now, min(tot_mib, pt_peak + vmm_pool_mib))
            self._max_driver_used_mib = max(self._max_driver_used_mib, nvml_now)
            self._max_reserved_mib = max(self._max_reserved_mib, phys_now)
        else:
            self._max_reserved_mib = max(self._max_reserved_mib, pt_peak + vmm_pool_mib)

    def _compute_quota_reserve_mib(self, *, use_tripool_vmm: bool) -> float:
        num_gpus = int(getattr(self.policy, "num_gpus", 1))
        if self.manifest.quota_reserve_kind == "bagel":
            return float(bagel_quota_cuda_reserve_mib(num_gpus, use_tripool_vmm=use_tripool_vmm))
        if self.manifest.quota_reserve_kind == "internvl_u":
            return float(internvlu_quota_cuda_reserve_mib(num_gpus, use_tripool_vmm=use_tripool_vmm))
        return 0.0

    def _bind_internvlu_vmm(
        self,
        *,
        is_cuda: bool,
        total_dev_mib: float,
        free_dev_mib: float,
        base_pt_mib: float,
    ) -> None:
        plan = control_rpc(
            "budget.internvlu_plan",
            {
                "total_dev_mib": float(total_dev_mib),
                "free_dev_mib": float(free_dev_mib),
                "base_pytorch_alloc_mib": float(base_pt_mib),
                "mirror_bytes": int(self.max_stage_mirror_bytes),
                "policy_super_pool_mib": int(self.policy.super_pool_mib),
                "policy_fine_kv_pool_mib": int(self.policy.fine_kv_pool_mib),
                "super_handle_mib": int(self.policy.super_handle_mib),
                "allow_vmm_overflow": bool(self.policy.allow_vmm_overflow),
                "gpu_memory_fraction": (
                    None
                    if getattr(self.policy, "gpu_memory_fraction", None) is None
                    else float(self.policy.gpu_memory_fraction)
                ),
                "gpu_memory_quota_mib": (
                    None
                    if getattr(self.policy, "gpu_memory_quota_mib", None) is None
                    else float(self.policy.gpu_memory_quota_mib)
                ),
            },
        )
        self._memory_plan = dict(plan)
        self._quota_constrained = bool(plan["quota_constrained"])
        pt_frac = float(plan["pytorch_memory_fraction"]) if plan.get("pytorch_memory_fraction") is not None else None
        if is_cuda and pt_frac is not None:
            self.cuda_probe.set_memory_fraction(pt_frac)
        lazy_d2d = bool(
            self.pager is not None
            and self.secondary_pager is None
            and bool(plan["allow_overflow"])
            and callable(getattr(self.pager, "needs_lazy_d2d_migration", None))
            and self.pager.needs_lazy_d2d_migration()
        )
        self._vmm_initial_pool_mib = float(plan["vmm_physical_pool_mib"])
        factory = self._vmm_factory or TriPoolVMM
        self.vmm = _invoke_vmm_factory(
            factory,
            {
                "device": self.cuda_device_index,
                "super_pool_mib": (0 if lazy_d2d else int(plan["super_pool_mib"])),
                "fine_kv_pool_mib": int(plan["fine_kv_pool_mib"]),
                "super_handle_mib": int(self.policy.super_handle_mib),
                "transient_va_gib": int(self.policy.transient_va_gib),
                "kv_va_gib": int(self.policy.kv_va_gib),
                "allow_overflow": bool(plan["allow_overflow"]),
            },
        )
        if hasattr(self.vmm, "set_scoped_torch_hooks"):
            self.vmm.set_scoped_torch_hooks(pt_quota_fraction=pt_frac, pre_scope_hwm_cb=self._update_hwm)
        if self.pager is not None:
            use_elastic_split = bool(
                self._quota_constrained
                and self.secondary_pager is not None
                and int(self.policy.num_gpus) >= 2
                and str(self.policy.routing_mode) == "dual_path"
            )
            if not self._quota_constrained:
                init_alpha = 1.0
            elif use_elastic_split:
                init_alpha = 1.0 if (self.rank % 2 == 1) else 0.0
            else:
                init_alpha = (
                    0.0
                    if self.secondary_pager is not None
                    else float(self.policy.initial_alphas.get(self.rank, 1.0))
                )
            if self._quota_constrained and not bool(plan["allow_overflow"]):
                max_fit = int(plan["super_pool_mib"]) // max(1, self.pager.layer_stride_mib)
                init_alpha = min(init_alpha, min(1.0, float(max_fit) / float(max(1, self.pager.num_layers))))
            self._initial_bound_alpha = float(init_alpha)
            self.pager.bind_vmm(self.vmm, initial_alpha=init_alpha)
            if lazy_d2d and callable(getattr(self.vmm, "reset_suite_stats", None)):
                self.vmm.reset_suite_stats()
        if self.secondary_pager is not None:
            sec_fit = self.secondary_pager.layers_fitting_bytes(int(plan["super_pool_mib"]) * MIB)
            sec_init = (
                0.0
                if float(self._initial_bound_alpha) > 0.0
                else min(1.0, float(sec_fit) / float(max(1, self.secondary_pager.num_layers)))
            )
            self._initial_secondary_alpha = float(sec_init)
            self.secondary_pager.bind_vmm(self.vmm, initial_alpha=sec_init)

    def _bind_bagel_or_generic_vmm(
        self,
        *,
        is_cuda: bool,
        free_drv: int,
        total_drv: int,
        total_dev_mib: float,
        base_pt_mib: float,
        quota_mib: float | None,
    ) -> None:
        eff_super_mib = int(self.policy.super_pool_mib)
        eff_fine_mib = int(self.policy.fine_kv_pool_mib)
        eff_allow_overflow = bool(self.policy.allow_vmm_overflow)
        max_pool_b = 0
        eff_pt_frac: float | None = None
        eff_kv_high_wm, eff_kv_low_wm, eff_kv_min_idle_s, eff_prefer_kv_swap = 0.85, 0.65, 1.0, False
        enable_40gb_arena2_vae = False
        handle_mib = max(2, int(self.policy.super_handle_mib))

        lazy_d2d = bool(
            self.pager is not None
            and callable(getattr(self.pager, "needs_lazy_d2d_migration", None))
            and self.pager.needs_lazy_d2d_migration()
        )
        unfreed_exp_b = (
            int(self.pager.unfreed_param_bytes())
            if (lazy_d2d and callable(getattr(self.pager, "unfreed_param_bytes", None)))
            else 0
        )

        if quota_mib is not None:
            eff_allow_overflow = False
            cuda_reserve_mib = self._compute_quota_reserve_mib(use_tripool_vmm=True)
            if self.pager is not None:
                aligned_m = self._aligned_pager_mirror_mib(handle_mib)
                if aligned_m > 0:
                    eff_super_mib = aligned_m
                min_pt_act = 2048.0 if int(self.policy.num_gpus) < 2 else 2560.0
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
                self.cuda_probe.set_memory_fraction(eff_pt_frac)
            self._memory_plan = {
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
        elif (
            (self.pager is not None or bool(getattr(self.policy, "kv_vmm_only", False)))
            and eff_allow_overflow
            and is_cuda
            and int(total_drv) > 0
        ):
            nccl_res = (
                (768 + 64 * max(0, int(self.policy.num_gpus) - 8))
                if (int(self.policy.num_gpus) >= 2 and str(self.policy.routing_mode) in ("dual_path", "static_nccl_fission"))
                else 0
            )
            aligned_m = self._aligned_pager_mirror_mib(handle_mib)
            if aligned_m > 0:
                eff_super_mib = min(eff_super_mib, aligned_m)
            enable_40gb_arena2_vae = (
                ((os.environ.get("MORPHSERVE_40GB_ARENA2_VAE") or "").strip() or "0").lower() in ("1", "true", "yes")
                and self.pager is not None
                and bool(getattr(self.policy, "use_scoped_vae", False))
            )
            if enable_40gb_arena2_vae:
                pt_reserve_mib = max(2048, int(((os.environ.get("MORPHSERVE_40GB_PT_RESERVE_MIB") or "").strip() or "4608")))
            else:
                pt_reserve_mib = (6912 if nccl_res > 0 else 7168) if self.pager is not None else 6656
            headroom_b = (nccl_res + pt_reserve_mib) * MIB
            avail_drv_b = int(free_drv) + self._unused_reserved_bytes() + unfreed_exp_b
            rem_safe = max(256, max(eff_super_mib + 256, int(max(0, avail_drv_b - headroom_b) // MIB)) - eff_super_mib)
            if self.pager is not None:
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
                bool(self.pager is not None),
            )
            self._memory_plan = {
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
            self._memory_plan = {
                "quota_constrained": False,
                "super_pool_mib": int(eff_super_mib),
                "fine_kv_pool_mib": int(eff_fine_mib),
                "vmm_physical_pool_mib": int(init_pool_mib),
                "allow_overflow": bool(eff_allow_overflow),
            }

        self._vmm_initial_pool_mib = float(init_pool_mib)
        init_super_for_vmm = 0 if (lazy_d2d and eff_allow_overflow) else eff_super_mib
        factory = self._vmm_factory or TriPoolVMM
        self.vmm = _invoke_vmm_factory(
            factory,
            {
                "device": self.cuda_device_index,
                "super_pool_mib": init_super_for_vmm,
                "fine_kv_pool_mib": eff_fine_mib,
                "super_handle_mib": int(self.policy.super_handle_mib),
                "transient_va_gib": int(self.policy.transient_va_gib),
                "kv_va_gib": int(self.policy.kv_va_gib),
                "allow_overflow": eff_allow_overflow,
                "kv_swap_high_watermark": eff_kv_high_wm,
                "kv_swap_low_watermark": eff_kv_low_wm,
                "kv_swap_min_idle_s": eff_kv_min_idle_s,
                "max_pool_bytes": max_pool_b,
                "prefer_kv_swap_over_expert_evict": eff_prefer_kv_swap,
                "kv_vmm_only": bool(getattr(self.policy, "kv_vmm_only", False)),
            },
        )
        if hasattr(self.vmm, "set_scoped_torch_hooks"):
            self.vmm.set_scoped_torch_hooks(pt_quota_fraction=eff_pt_frac, pre_scope_hwm_cb=self._update_hwm)
        if self.pager is not None:
            self._initial_bound_alpha = float(
                self.policy.initial_alphas.get(self.rank, 1.0) if hasattr(self.policy, "initial_alphas") else 1.0
            )
            self.pager.bind_vmm(self.vmm, initial_alpha=self._initial_bound_alpha)
            if lazy_d2d and callable(getattr(self.vmm, "reset_suite_stats", None)):
                self.vmm.reset_suite_stats()

    def bind_runtime_resources(self, pacer: Any | None = None) -> dict[str, Any]:
        self.pacer = pacer
        is_cuda = self.cuda_probe.is_cuda
        if is_cuda:
            self._ensure_nvml_poller()
        gc.collect()
        if is_cuda:
            self._update_hwm()
            self.cuda_probe.empty_cache()
            free_drv, total_drv = self.cuda_probe.mem_get_info()
            total_dev_mib = float(total_drv) / MIB
            free_dev_mib = float(free_drv) / MIB
            base_pt_mib = float(self.cuda_probe.memory_allocated()) / MIB
        else:
            free_drv, total_drv = 0, 0
            total_dev_mib, free_dev_mib, base_pt_mib = 40_960.0, 32_768.0, 0.0

        raw_quota_mib = getattr(self.policy, "gpu_memory_quota_mib", None)
        raw_frac = getattr(self.policy, "gpu_memory_fraction", None)
        quota_mib = float(raw_quota_mib) if (raw_quota_mib is not None and float(raw_quota_mib) > 0.0) else None
        if quota_mib is None and raw_frac is not None and float(raw_frac) < 0.999:
            quota_mib = total_dev_mib * float(raw_frac)
        self._quota_constrained = quota_mib is not None

        if self.manifest.quota_reserve_kind == "internvl_u":
            if bool(getattr(self.policy, "use_tripool_vmm", False)) and not bool(getattr(self.policy, "kv_vmm_only", False)):
                self._bind_internvlu_vmm(
                    is_cuda=is_cuda,
                    total_dev_mib=total_dev_mib,
                    free_dev_mib=free_dev_mib,
                    base_pt_mib=base_pt_mib,
                )
            elif self.secondary_naive_offloader is not None and not self.secondary_naive_offloader.is_resident:
                if self.naive_offloader is not None and self.naive_offloader.is_resident:
                    self.naive_offloader.drop_from_gpu(force=True)
                self.secondary_naive_offloader.swap_in_sync()
        else:
            if bool(getattr(self.policy, "use_tripool_vmm", False)):
                self._bind_bagel_or_generic_vmm(
                    is_cuda=is_cuda,
                    free_drv=free_drv,
                    total_drv=total_drv,
                    total_dev_mib=total_dev_mib,
                    base_pt_mib=base_pt_mib,
                    quota_mib=quota_mib,
                )
            elif quota_mib is not None and is_cuda and total_dev_mib > 0.0:
                cuda_reserve_mib = self._compute_quota_reserve_mib(use_tripool_vmm=False)
                pt_cap_mib = max(256.0, quota_mib - cuda_reserve_mib)
                self.cuda_probe.set_memory_fraction(min(1.0, max(0.05, pt_cap_mib / total_dev_mib)))
                self._memory_plan = {
                    "quota_constrained": True,
                    "quota_mib": round(quota_mib, 2),
                    "super_pool_mib": 0,
                    "fine_kv_pool_mib": 0,
                    "vmm_physical_pool_mib": 0,
                    "cuda_nccl_reserve_mib": round(cuda_reserve_mib, 2),
                    "pytorch_cap_mib": round(pt_cap_mib, 2),
                    "allow_overflow": False,
                }

        self._memory_hooks = RuntimeMemoryHooks(
            device=self.device,
            device_probe=self.cuda_probe,
            vmm=self.vmm,
            pager=self.pager,
            secondary_pager=self.secondary_pager,
            naive_offloader=self.naive_offloader,
            pacer=self.pacer,
            quota_constrained=self._quota_constrained,
            memory_plan=self._memory_plan,
            update_hwm=self._update_hwm,
            evict_idle_kv=self.evict_idle_kv_to_host,
            reclaim_for_oom=self.reclaim_for_oom,
            available_kv_bytes=self.available_kv_bytes,
            reported_kv_free_bytes=self.reported_kv_free_bytes,
            reported_pt_free_bytes=self.reported_pt_free_bytes,
            drain_pending_releases=self._drain_pending_releases,
        )
        self.backend.bind(self._memory_hooks, self.policy)

        self._update_hwm()
        return {
            "resident_alpha": self.resident_alpha(),
            "reserved_mib": round(self._max_pytorch_reserved_mib, 2),
            "combined_physical_mib": round(self._max_reserved_mib, 2),
            "pytorch_reserved_mib": round(self._max_pytorch_reserved_mib, 2),
            "vmm_physical_pool_mib": round(self._vmm_physical_pool_mib(), 2),
            "kv_free_bytes": self.reported_kv_free_bytes(),
            "memory_plan": dict(self._memory_plan),
        }

    def warmup(self) -> None:
        self.backend.warmup()
        self.reset_peak_memory_stats()

    # ------------------------------------------------------------------
    # Thread-safe context pinning, release drain, LRU eviction & OOM reclaim
    # ------------------------------------------------------------------
    def _pin_ctx_id(self, cid: str) -> None:
        with self._ctx_lock:
            self._active_ctx_pins[cid] = self._active_ctx_pins.get(cid, 0) + 1

    def _unpin_ctx_id(self, cid: str) -> None:
        with self._ctx_lock:
            rem = self._active_ctx_pins.get(cid, 1) - 1
            if rem <= 0:
                self._active_ctx_pins.pop(cid, None)
            else:
                self._active_ctx_pins[cid] = rem
            if self.backend.has_context(cid):
                self._ctx_last_used_s[cid] = time.perf_counter()

    @contextmanager
    def _pinned_ctx(self, *ctx_ids: str):
        for cid in ctx_ids:
            self._pin_ctx_id(cid)
        try:
            yield
        finally:
            for cid in ctx_ids:
                self._unpin_ctx_id(cid)

    def is_context_pinned(self, ctx_id: str) -> bool:
        with self._ctx_lock:
            return (
                int(self._active_ctx_pins.get(ctx_id, 0)) > 0
                or int(self._direct_swapped_stream_pins.get(ctx_id, 0)) > 0
            )

    def set_release_drain_cb(self, cb: Callable[[], int] | None) -> None:
        self._release_drain_cb = cb

    def _drain_pending_releases(self) -> int:
        cb = self._release_drain_cb
        if not callable(cb):
            return 0
        try:
            return int(cb() or 0)
        except Exception:
            return 0

    def _auto_idle_kv_swap_enabled(self) -> bool:
        val = getattr(self.policy, "use_idle_kv_swap", None)
        return bool(val) if val is not None else bool(self.pager is not None or getattr(self.policy, "kv_vmm_only", False))

    def _kv_recompute_enabled(self) -> bool:
        return str(getattr(self.policy, "kv_eviction_mode", "swap")).strip().lower() == "recompute"

    def _release_vmm_overflow_to_driver(self, target_bytes: int = 0) -> int:
        if self.vmm is None or self._suppress_oom_overflow_trim:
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
            if self._drain_pending_releases() > 0:
                freed_from_releases = max(0, self.available_kv_bytes(for_dit=for_dit) - avail_before)
        if (reclaim_delta_bytes is not None and freed_from_releases >= int(reclaim_delta_bytes)) or (
            reclaim_delta_bytes is None
            and freed_from_releases > 0
            and self.available_kv_bytes(for_dit=for_dit) >= int(target_free_bytes)
        ):
            return freed_from_releases

        clear_spec_fn = getattr(self.backend, "clear_all_speculative_loopback_caches", None)
        spec_freed = int(clear_spec_fn(exclude_ctx_ids=exclude_ctx_ids) or 0) if callable(clear_spec_fn) else 0

        evicted_total = freed_from_releases + spec_freed
        mode = "recompute" if self._kv_recompute_enabled() else "swap"
        with self._ctx_lock:
            excluded = (
                set(exclude_ctx_ids)
                | {cid for cid, cnt in self._active_ctx_pins.items() if cnt > 0}
                | {cid for cid, cnt in self._direct_swapped_stream_pins.items() if cnt > 0}
            )
            candidates = sorted(
                (
                    (self._ctx_last_used_s.get(cid, 0.0), cid)
                    for cid in self.backend.context_ids()
                    if cid not in excluded
                    and not cid.startswith("__warm_")
                    and not self.backend.context_is_swapped(cid)
                ),
                key=lambda item: item[0],
            )
            for _, cid in candidates:
                if (reclaim_delta_bytes is not None and evicted_total >= int(reclaim_delta_bytes)) or (
                    reclaim_delta_bytes is None and self.available_kv_bytes(for_dit=for_dit) >= int(target_free_bytes)
                ):
                    break
                if self.is_context_pinned(cid) or not self.backend.has_context(cid):
                    continue
                reclaimed, used_bundle = self.backend.evict_context(cid, mode=mode)
                reclaimed_i = int(reclaimed)
                if reclaimed_i <= 0:
                    continue
                evicted_total += reclaimed_i
                if mode == "recompute":
                    self._kv_recompute_evictions += 1
                elif used_bundle:
                    self._kv_host_swap_outs += 1
                    self._kv_host_pinned_bytes += reclaimed_i

        if evicted_total > 0 and self.vmm is None and self.cuda_probe.is_cuda:
            self._update_hwm()
            self.cuda_probe.empty_cache()
        return evicted_total

    def reclaim_for_oom(
        self,
        exclude_ctx_ids: Iterable[str] = (),
        *,
        exc: BaseException | None = None,
        allow_kv_swap: bool | None = None,
        kv_target_bytes: int = 1 << 50,
        overflow_trim_bytes: int | None = None,
    ) -> bool:
        is_cuda = self.cuda_probe.is_cuda
        self._update_hwm()
        free_before = int(self.cuda_probe.mem_get_info()[0]) if is_cuda else 0
        pt_res_before = int(self.cuda_probe.memory_reserved()) if is_cuda else 0
        pt_alloc_before = int(self.cuda_probe.memory_allocated()) if is_cuda else 0
        pt_unused_before = max(0, pt_res_before - pt_alloc_before)
        vmm_free_before = int(self.vmm.stats_dict().get("pool_free_bytes", 0)) if self.vmm is not None else 0

        if exc is not None and exc.__traceback__ is not None:
            try:
                traceback.clear_frames(exc.__traceback__)
            except Exception:
                pass

        clear_spec_fn = getattr(self.backend, "clear_all_speculative_loopback_caches", None)
        spec_freed = int(clear_spec_fn(exclude_ctx_ids=exclude_ctx_ids) or 0) if callable(clear_spec_fn) else 0

        eff_allow_swap = self._auto_idle_kv_swap_enabled() if allow_kv_swap is None else bool(allow_kv_swap)
        freed = 0
        if eff_allow_swap:
            freed = int(self.evict_idle_kv_to_host(kv_target_bytes, exclude_ctx_ids=exclude_ctx_ids, for_dit=False))

        is_vmm_oom = isinstance(exc, VmmOutOfMemoryError)
        vmm_trimmed = 0
        if self.vmm is not None:
            flush_fn = getattr(self.vmm, "flush_kv_swaps", None)
            if callable(flush_fn):
                flush_fn()
            if not is_vmm_oom:
                trim_b = (2048 * MIB) if overflow_trim_bytes is None else max(0, int(overflow_trim_bytes))
                if trim_b > 0:
                    vmm_trimmed = int(self._release_vmm_overflow_to_driver(trim_b))

        vmm_free_after = int(self.vmm.stats_dict().get("pool_free_bytes", 0)) if self.vmm is not None else 0
        if is_cuda:
            gc.collect()
            self.cuda_probe.empty_cache()
        free_after = int(self.cuda_probe.mem_get_info()[0]) if is_cuda else 0
        pt_res_after = int(self.cuda_probe.memory_reserved()) if is_cuda else 0
        pt_alloc_after = int(self.cuda_probe.memory_allocated()) if is_cuda else 0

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

    def _restore_if_needed(self, ctx_id: str, *, exclude_ctx_ids: Iterable[str] = ()) -> None:
        if not self.backend.has_context(ctx_id):
            return
        try:
            restored = self.backend.restore_context(ctx_id)
        except BaseException as exc:
            if is_oom_exception(exc) and self.reclaim_for_oom(exclude_ctx_ids=(ctx_id, *exclude_ctx_ids), exc=exc):
                restored = self.backend.restore_context(ctx_id)
            else:
                raise
        if restored and self.vmm is not None and callable(getattr(self.vmm, "flush_kv_swaps", None)):
            self.vmm.flush_kv_swaps()

    def ensure_ctx_resident(self, ctx_id: str) -> int:
        with self._pinned_ctx(ctx_id):
            if not self.backend.has_context(ctx_id):
                return 0
            self._restore_if_needed(ctx_id)
            return int(self.backend.context_logical_bytes(ctx_id))

    # ------------------------------------------------------------------
    # Turn execution with single-retry OOM protection
    # ------------------------------------------------------------------
    def _max_oom_retries(self) -> int:
        return max(0, int(getattr(self.policy, "max_oom_retries", 1)))

    def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int:
        had_entry = self.backend.has_context(ctx_id)

        def _drop_new() -> None:
            if not had_entry and self.backend.has_context(ctx_id):
                self.backend.release_context(ctx_id)

        with self._pinned_ctx(ctx_id):
            self._drain_pending_releases()
            try:
                if had_entry:
                    self._restore_if_needed(ctx_id)
                nbytes = int(self.backend.prepare_turn(ctx_id, cmd))
                self._ctx_last_used_s[ctx_id] = time.perf_counter()
                self._update_hwm()
                return nbytes
            except BaseException as exc:
                _drop_new()
                if (
                    is_oom_exception(exc)
                    and self._max_oom_retries() >= 1
                    and self.reclaim_for_oom(exclude_ctx_ids=(ctx_id,), exc=exc)
                ):
                    try:
                        if had_entry:
                            self._restore_if_needed(ctx_id)
                        nbytes = int(self.backend.prepare_turn(ctx_id, cmd))
                        self._ctx_last_used_s[ctx_id] = time.perf_counter()
                        self._update_hwm()
                        return nbytes
                    except BaseException:
                        _drop_new()
                        raise
                raise

    def decode_ar(self, ctx_id: str, max_tokens: int) -> dict[str, Any]:
        return self.decode_ar_batch([{"ctx_id": ctx_id, "max_ar_tokens": int(max_tokens), "_skip_prepare": True}])[0]

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not batch_cmds:
            return []
        cids = [str(cmd["ctx_id"]) for cmd in batch_cmds]
        with self._pinned_ctx(*cids):
            self._drain_pending_releases()
            for cmd in batch_cmds:
                cid = str(cmd["ctx_id"])
                if self.backend.has_context(cid):
                    self._restore_if_needed(cid, exclude_ctx_ids=cids)
            try:
                outputs = self.backend.decode_ar_batch(batch_cmds)
            except BaseException as exc:
                if (
                    is_oom_exception(exc)
                    and self._max_oom_retries() >= 1
                    and self.reclaim_for_oom(exclude_ctx_ids=cids, exc=exc)
                ):
                    outputs = self.backend.decode_ar_batch(batch_cmds)
                else:
                    raise
            self._update_hwm()
            alpha_now = self.resident_alpha()
            free_kv_now = self.reported_kv_free_bytes()
            now_s = time.perf_counter()
            for cid, out in zip(cids, outputs):
                self._ctx_last_used_s[cid] = now_s
                out.setdefault("resident_alpha", alpha_now)
                out.setdefault("kv_free_bytes", free_kv_now)
            return outputs

    def generate_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        with self._pinned_ctx(ctx_id):
            self._drain_pending_releases()
            if self.backend.has_context(ctx_id):
                self._restore_if_needed(ctx_id)
            try:
                res = self.backend.execute_dit(
                    ctx_id,
                    cmd,
                    poll_preempt_cmds=poll_preempt_cmds,
                    emit_preempt_ack=emit_preempt_ack,
                )
            except BaseException as exc:
                if (
                    is_oom_exception(exc)
                    and self._max_oom_retries() >= 1
                    and self.reclaim_for_oom(exclude_ctx_ids=(ctx_id,), exc=exc)
                ):
                    res = self.backend.execute_dit(
                        ctx_id,
                        cmd,
                        poll_preempt_cmds=poll_preempt_cmds,
                        emit_preempt_ack=emit_preempt_ack,
                    )
                else:
                    raise
            self._ctx_last_used_s[ctx_id] = time.perf_counter()
            self._update_hwm()
            res.setdefault("resident_alpha", self.resident_alpha())
            res.setdefault("kv_free_bytes", self.reported_kv_free_bytes())
            return res

    # ------------------------------------------------------------------
    # Unified TransferViewLease wire I/O (packed + chunked streaming)
    # ------------------------------------------------------------------
    def supports_stream_transfer(self) -> bool:
        return bool(self.manifest.supports_stream_transfer)

    def _evict_for_incoming_ctx(self, new_ctx_id: str, meta: dict[str, Any]) -> None:
        est_b = int(meta.get("logical_bytes", meta.get("total_bytes", 0)))
        if not (self._auto_idle_kv_swap_enabled() and est_b > 0):
            return
        if self.vmm is not None and not self._quota_constrained:
            avail_dit = self.available_kv_bytes(for_dit=True)
            if avail_dit < est_b:
                self.evict_idle_kv_to_host(
                    est_b,
                    exclude_ctx_ids=(new_ctx_id,),
                    for_dit=True,
                    reclaim_delta_bytes=est_b - avail_dit,
                )
        elif self.available_kv_bytes() < est_b + 512 * MIB:
            self.evict_idle_kv_to_host(est_b + 512 * MIB, exclude_ctx_ids=(new_ctx_id,))

    def pack_state(self, ctx_id: str, include_cfg_dup: bool = False) -> PackedTransferState:
        with self._pinned_ctx(ctx_id):
            self._restore_if_needed(ctx_id)
            lease = self.backend.export_transfer_views(
                ctx_id,
                include_cfg_dup=bool(include_cfg_dup),
                streaming=False,
            )
            try:
                payload = _gather_views_to_payload(lease.views, self.device)
                meta = dict(lease.meta)
                total_b = int(meta.get("total_bytes", len(payload) if not hasattr(payload, "numel") else int(payload.numel())))
                logical_b = int(meta.get("logical_bytes", total_b))
                return PackedTransferState(meta=meta, payload=payload, logical_bytes=logical_b)
            finally:
                if lease.abort is not None:
                    lease.abort()

    def unpack_state(self, new_ctx_id: str, meta: dict[str, Any], raw_payload: Any) -> int:
        self._drain_pending_releases()
        self.release_context(new_ctx_id, defrag=False)
        with self._pinned_ctx(new_ctx_id):
            self._evict_for_incoming_ctx(new_ctx_id, meta)
            try:
                lease = self.backend.import_transfer_views(
                    new_ctx_id,
                    meta,
                    raw_payload=raw_payload,
                    streaming=False,
                )
            except BaseException as exc:
                if is_oom_exception(exc) and self.reclaim_for_oom(exclude_ctx_ids=(new_ctx_id,), exc=exc):
                    lease = self.backend.import_transfer_views(
                        new_ctx_id,
                        meta,
                        raw_payload=raw_payload,
                        streaming=False,
                    )
                else:
                    raise
            try:
                if lease.views and raw_payload is not None:
                    _scatter_payload_to_views(raw_payload, lease.views)
                logical_b = (
                    int(lease.commit())
                    if lease.commit is not None
                    else int(meta.get("logical_bytes", meta.get("total_bytes", 0)))
                )
            except BaseException:
                if lease.abort is not None:
                    lease.abort()
                raise
            self._ctx_last_used_s[new_ctx_id] = time.perf_counter()
            self._update_hwm()
            return logical_b

    def prepare_stream_send(self, ctx_id: str, include_cfg_dup: bool = False) -> tuple[dict[str, Any], list[Any]]:
        if not self.supports_stream_transfer():
            raise NotImplementedError(f"{self.manifest.model_family} does not support streaming transfer")
        set_dev = getattr(self.cuda_probe, "set_device", None)
        if callable(set_dev):
            set_dev()
        with self._ctx_lock:
            lease = self.backend.export_transfer_views(
                ctx_id,
                include_cfg_dup=bool(include_cfg_dup),
                streaming=True,
            )
            self._active_ctx_pins[ctx_id] = self._active_ctx_pins.get(ctx_id, 0) + 1
            if lease.is_host_swapped:
                self._direct_swapped_stream_pins[ctx_id] = self._direct_swapped_stream_pins.get(ctx_id, 0) + 1
            self._active_send_leases.setdefault(ctx_id, []).append(lease)
            return dict(lease.meta), list(lease.views)

    def finish_stream_send(
        self,
        ctx_id: str,
        *,
        release_ctx: bool = False,
        stream_ptr: int | None = None,
    ) -> None:
        lease: TransferViewLease | None = None
        with self._ctx_lock:
            stack = self._active_send_leases.get(ctx_id)
            if stack:
                lease = stack.pop()
                if not stack:
                    self._active_send_leases.pop(ctx_id, None)
            if lease is not None and lease.is_host_swapped:
                rem_d = self._direct_swapped_stream_pins.get(ctx_id, 1) - 1
                if rem_d <= 0:
                    self._direct_swapped_stream_pins.pop(ctx_id, None)
                else:
                    self._direct_swapped_stream_pins[ctx_id] = rem_d
            self._unpin_ctx_id(ctx_id)
            if release_ctx:
                self._active_ctx_pins.pop(ctx_id, None)
                self._direct_swapped_stream_pins.pop(ctx_id, None)
                self._ctx_last_used_s.pop(ctx_id, None)
                self._active_send_leases.pop(ctx_id, None)

        if lease is not None and lease.abort is not None:
            lease.abort()
        if release_ctx:
            freed_host_b = int(self.backend.release_context(ctx_id, stream_ptr=stream_ptr))
            if freed_host_b > 0:
                with self._ctx_lock:
                    self._kv_host_pinned_bytes = max(0, self._kv_host_pinned_bytes - freed_host_b)

    def prepare_stream_recv(self, new_ctx_id: str, meta: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
        if not self.supports_stream_transfer():
            raise NotImplementedError(f"{self.manifest.model_family} does not support streaming transfer")
        self._drain_pending_releases()
        self.release_context(new_ctx_id, defrag=False)
        self._pin_ctx_id(new_ctx_id)
        try:
            self._evict_for_incoming_ctx(new_ctx_id, meta)
            try:
                lease = self.backend.import_transfer_views(
                    new_ctx_id,
                    meta,
                    raw_payload=None,
                    streaming=True,
                )
            except BaseException as exc:
                if is_oom_exception(exc) and self.reclaim_for_oom(exclude_ctx_ids=(new_ctx_id,), exc=exc):
                    lease = self.backend.import_transfer_views(
                        new_ctx_id,
                        meta,
                        raw_payload=None,
                        streaming=True,
                    )
                else:
                    raise
            return {"lease": lease, "new_ctx_id": new_ctx_id}, list(lease.views)
        except BaseException:
            self._unpin_ctx_id(new_ctx_id)
            raise

    def commit_stream_recv(self, new_ctx_id: str, partial: dict[str, Any], meta: dict[str, Any]) -> int:
        lease: TransferViewLease = partial["lease"]
        try:
            logical_b = (
                int(lease.commit())
                if lease.commit is not None
                else int(meta.get("logical_bytes", meta.get("total_bytes", 0)))
            )
            self._ctx_last_used_s[new_ctx_id] = time.perf_counter()
            self._update_hwm()
            return logical_b
        finally:
            self._unpin_ctx_id(new_ctx_id)

    def abort_stream_recv(self, new_ctx_id: str, partial: dict[str, Any] | None) -> None:
        try:
            lease = partial.get("lease") if isinstance(partial, dict) else None
            if lease is not None and lease.abort is not None:
                lease.abort()
        finally:
            self._unpin_ctx_id(new_ctx_id)

    # ------------------------------------------------------------------
    # Residency alpha, headroom reporting, suite reset & stats
    # ------------------------------------------------------------------
    def set_residency_alpha(self, alpha: float) -> float:
        if self.pager is not None and self.vmm is not None:
            self.pager.set_residency_alpha(float(alpha))
            return self.resident_alpha()
        if bool(getattr(self.policy, "use_expert_pager", False)) and self.num_expert_layers > 0:
            self._fallback_alpha = max(
                0.0,
                min(1.0, round(float(alpha) * self.num_expert_layers) / float(self.num_expert_layers)),
            )
        return round(self._fallback_alpha, 3)

    def resident_alpha(self) -> float:
        if self.pager is not None and self.vmm is not None and callable(getattr(self.pager, "resident_alpha", None)):
            return round(float(self.pager.resident_alpha()), 3)
        return round(float(self._fallback_alpha), 3)

    def available_kv_bytes(self, *, for_dit: bool = False) -> int:
        is_cuda = self.cuda_probe.is_cuda
        raw_quota_mib = getattr(self.policy, "gpu_memory_quota_mib", None)
        raw_frac = getattr(self.policy, "gpu_memory_fraction", None)
        if self.vmm is not None:
            extra_drv_free, cap_b = 0, None
            if bool(getattr(self.policy, "allow_vmm_overflow", True)) and is_cuda:
                free_drv, total_drv = self.cuda_probe.mem_get_info()
                if raw_quota_mib is not None and float(raw_quota_mib) > 0.0:
                    cap_b = int(float(raw_quota_mib) * MIB)
                elif raw_frac is not None:
                    cap_b = int(total_drv * float(raw_frac))
                if cap_b is None:
                    reserve_b = min(1536 * MIB, int(total_drv) // 16) if int(total_drv) > 0 else (1536 * MIB)
                    extra_drv_free = max(0, int(free_drv) + self._unused_reserved_bytes() - reserve_b)
            vmm_avail = compute_vmm_available_kv_bytes(
                self.vmm,
                has_pageable_experts=(self.pager is not None),
                for_dit=for_dit,
                extra_driver_free_bytes=extra_drv_free,
            )
            vmm_st = self.vmm.stats_dict()
            vmm_includes_overflow = callable(getattr(self.vmm, "kv_free_bytes", None)) or ("kv_free_bytes" in vmm_st)
            if bool(getattr(self.policy, "allow_vmm_overflow", True)) and is_cuda:
                if cap_b is not None:
                    cur_used_b = int(self.cuda_probe.memory_reserved()) + int(self._vmm_physical_pool_mib() * MIB)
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
            active_b = sum(
                self.backend.context_logical_bytes(cid)
                for cid in self.backend.context_ids()
                if not self.backend.context_is_swapped(cid)
            )
            return max(0, 16 * GIB - active_b)
        free_drv, total_drv = self.cuda_probe.mem_get_info()
        if raw_quota_mib is not None and float(raw_quota_mib) > 0.0:
            res_b = int(self._compute_quota_reserve_mib(use_tripool_vmm=False) * MIB)
            return max(0, int(float(raw_quota_mib) * MIB) - int(self.cuda_probe.memory_allocated()) - res_b)
        if raw_frac is not None:
            return max(0, int(total_drv * float(raw_frac)) - int(self.cuda_probe.memory_allocated()) - 512 * MIB)
        return max(0, int(free_drv) + self._unused_reserved_bytes() - 1024 * MIB)

    def reported_kv_free_bytes(self) -> int:
        if (
            self.vmm is not None
            and self.pager is not None
            and getattr(self.policy, "gpu_memory_fraction", None) is None
            and getattr(self.policy, "gpu_memory_quota_mib", None) is None
        ):
            if not self.cuda_probe.is_cuda:
                return self.available_kv_bytes(for_dit=True)
            st = self.vmm.stats_dict()
            kv_mapped = int(st.get("kv_mapped_pages_current", 0)) * int(st.get("min_granularity_bytes", 2 * MIB))
            transient_b = int(st.get("transient_mapped_handles_current", 0)) * int(st.get("super_handle_bytes", 64 * MIB))
            dit_exp = int(getattr(self.pager, "total_mirror_bytes", 0)) or (
                int(getattr(self.pager, "num_layers", 0)) * int(getattr(self.pager, "layer_stride_bytes", 0))
            )
            free_drv, _ = self.cuda_probe.mem_get_info()
            return max(
                0,
                (int(st.get("pool_total_bytes", 0)) - kv_mapped - transient_b - dit_exp)
                + int(free_drv)
                + self._unused_reserved_bytes()
                - 1024 * MIB,
            )
        return self.available_kv_bytes()

    def reported_pt_free_bytes(self) -> int | None:
        if not self._quota_constrained or not self.cuda_probe.is_cuda:
            return None
        pt_cap_mib = float(self._memory_plan.get("pytorch_cap_mib") or 0.0)
        if pt_cap_mib <= 0.0:
            return None
        return max(0, int(pt_cap_mib * MIB) - int(self.cuda_probe.memory_reserved()))

    def speculative_prewarm_loopback(
        self,
        ctx_id: str,
        *,
        abort_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        fn = getattr(self.backend, "speculative_prewarm_loopback", None)
        if callable(fn):
            return fn(ctx_id, abort_check=abort_check)
        return {"status": "unsupported"}

    def release_context(self, ctx_id: str, *, defrag: bool = True) -> None:
        with self._ctx_lock:
            self._active_ctx_pins.pop(ctx_id, None)
            self._direct_swapped_stream_pins.pop(ctx_id, None)
            self._ctx_last_used_s.pop(ctx_id, None)
            self._active_send_leases.pop(ctx_id, None)
        freed_host_b = int(self.backend.release_context(ctx_id))
        if freed_host_b > 0:
            with self._ctx_lock:
                self._kv_host_pinned_bytes = max(0, self._kv_host_pinned_bytes - freed_host_b)
        if defrag and self.cuda_probe.is_cuda and self.vmm is None:
            self._update_hwm()
            self.cuda_probe.empty_cache()

    def _sync_vmm_async_barriers(self) -> None:
        if self.vmm is None:
            return
        flush_fn = getattr(self.vmm, "flush_kv_swaps", None)
        if callable(flush_fn):
            flush_fn()
        sync_h2d_fn = getattr(self.vmm, "sync_expert_h2d", None)
        if callable(sync_h2d_fn):
            for pgr in (self.pager, self.secondary_pager):
                eid = int(getattr(pgr, "expert_id", -1)) if pgr is not None else -1
                if eid >= 0:
                    sync_h2d_fn(eid)

    def reset_peak_memory_stats(self) -> None:
        self._kv_host_swap_outs = 0
        self._kv_host_swap_ins = 0
        self._kv_recompute_evictions = 0
        self._kv_recompute_restores = 0
        self.backend.reset_extra_stats()
        gc.collect()
        if self.vmm is not None:
            self._sync_vmm_async_barriers()
            if callable(getattr(self.vmm, "reset_suite_stats", None)):
                self.vmm.reset_suite_stats()
            if callable(getattr(self.vmm, "reset_scope_default_peak", None)):
                self.vmm.reset_scope_default_peak()
        self._nvml_sm_util_mean_pct = 0.0
        self._nvml_sm_util_samples = 0
        self._nvml_mem_util_mean_pct = 0.0
        self._nvml_mem_util_samples = 0
        self._effective_hbm_util_mean_pct = 0.0
        self._effective_hbm_util_samples = 0

        if not self.cuda_probe.is_cuda:
            self._max_pytorch_reserved_mib = 0.0
            self._max_driver_used_mib = self._vmm_physical_pool_mib()
            self._max_reserved_mib = self._max_driver_used_mib
            return
        self.cuda_probe.synchronize_device()
        self.cuda_probe.empty_cache()
        self.cuda_probe.reset_peak_memory_stats()
        poller = self._ensure_nvml_poller()
        poller_base = poller.reset() if poller is not None else 0.0
        pt_mib = float(self.cuda_probe.memory_reserved()) / MIB
        free_drv, total_drv = self.cuda_probe.mem_get_info()
        drv_used_mib = (
            float(int(total_drv) - int(free_drv)) / MIB
            if int(total_drv) > 0
            else (pt_mib + self._vmm_physical_pool_mib())
        )
        base_phys = max(drv_used_mib, poller_base)
        self._max_pytorch_reserved_mib = pt_mib
        self._max_driver_used_mib = base_phys
        self._max_reserved_mib = base_phys

    def reset_for_new_suite(self) -> float:
        for cid in [c for c in self.backend.context_ids() if not c.startswith("__warm_")]:
            self.release_context(cid, defrag=False)
        if not any(self.backend.context_is_swapped(c) for c in self.backend.context_ids()):
            self._kv_host_pinned_bytes = 0

        if self.vmm is not None:
            self._sync_vmm_async_barriers()
            vmm_st = self.vmm.stats_dict() if callable(getattr(self.vmm, "stats_dict", None)) else {}
            if int(vmm_st.get("expert_fine_bundles_current", 0)) > 0:
                for pgr in (self.pager, self.secondary_pager):
                    if pgr is not None:
                        pgr.set_residency_alpha(0.0)
            if self.cuda_probe.is_cuda:
                self.cuda_probe.empty_cache()
            if bool(getattr(self.vmm, "allow_overflow", False)):
                self._release_vmm_overflow_to_driver(1 << 40)
            coal_fn = getattr(self.vmm, "coalesce_fine_to_super", None)
            if callable(coal_fn):
                coal_fn(0)

            if self.secondary_pager is not None:
                if self.pager is not None and self._initial_bound_alpha <= 0.0:
                    self.pager.set_residency_alpha(0.0)
                if self._initial_secondary_alpha <= 0.0:
                    self.secondary_pager.set_residency_alpha(0.0)
                if self.pager is not None and self._initial_bound_alpha > 0.0:
                    self.pager.set_residency_alpha(self._initial_bound_alpha)
                if self._initial_secondary_alpha > 0.0:
                    self.secondary_pager.set_residency_alpha(self._initial_secondary_alpha)
            elif self.pager is not None:
                self.pager.set_residency_alpha(self._initial_bound_alpha)

            if callable(coal_fn):
                coal_fn(0)
        else:
            if self.naive_offloader is not None and getattr(self.naive_offloader, "is_resident", False):
                self.naive_offloader.drop_from_gpu(force=True)
            if self.secondary_naive_offloader is not None and not getattr(self.secondary_naive_offloader, "is_resident", False):
                self.secondary_naive_offloader.swap_in_sync()
            self.set_residency_alpha(self._initial_bound_alpha)

        self.reset_peak_memory_stats()
        return self.resident_alpha()

    def memory_and_vmm_stats(self) -> dict[str, Any]:
        self._update_hwm()
        vmm_st = self.vmm.stats_dict() if self.vmm is not None else {}
        nvml_peak = self._max_driver_used_mib if self._max_driver_used_mib > 0.0 else self._max_reserved_mib
        comp_apps = self._nvml_poller.compute_apps_summary() if self._nvml_poller is not None else {}
        swap_in_sess = int(vmm_st.get("kv_swap_in_sessions_total", 0))
        swap_in_us = float(vmm_st.get("kv_swap_in_us_total", 0.0))
        swap_in_p95_us = float(vmm_st.get("kv_swap_in_p95_us", 0.0))
        swap_in_mean_ms = round((swap_in_us / 1000.0) / float(swap_in_sess), 2) if swap_in_sess > 0 else 0.0
        swap_in_p95_ms = round(swap_in_p95_us / 1000.0, 2)

        cids = self.backend.context_ids()
        extra = dict(self.backend.extra_stats() or {})
        recompute_evictions = max(int(self._kv_recompute_evictions), int(extra.pop("kv_recompute_evictions", 0)))
        recompute_restores = max(int(self._kv_recompute_restores), int(extra.pop("kv_recompute_restores", 0)))

        stats: dict[str, Any] = {
            "peak_reserved_mib": round(self._max_pytorch_reserved_mib, 2),
            "combined_physical_mib": round(self._max_reserved_mib, 2),
            "nvml_peak_used_mib": round(nvml_peak, 2),
            "peak_nvml_used_mib": round(nvml_peak, 2),
            "nvml_sm_util_mean_pct": round(self._nvml_sm_util_mean_pct, 2),
            "nvml_sm_util_samples": int(self._nvml_sm_util_samples),
            "nvml_mem_util_mean_pct": round(self._nvml_mem_util_mean_pct, 2),
            "nvml_mem_util_samples": int(self._nvml_mem_util_samples),
            "effective_hbm_util_mean_pct": round(self._effective_hbm_util_mean_pct, 2),
            "effective_hbm_util_samples": int(self._effective_hbm_util_samples),
            "pytorch_reserved_mib": round(self._max_pytorch_reserved_mib, 2),
            "vmm_physical_pool_mib": round(self._vmm_physical_pool_mib(), 2),
            "vmm_stats": vmm_st,
            "memory_plan": dict(self._memory_plan),
            "active_contexts": len(cids),
            "kv_free_bytes": self.reported_kv_free_bytes(),
            "swapped_kv_contexts": sum(1 for cid in cids if self.backend.context_is_swapped(cid)),
            "kv_host_swap_outs": int(vmm_st.get("kv_swap_outs_total", 0)) + self._kv_host_swap_outs,
            "kv_host_swap_ins": int(vmm_st.get("kv_swap_ins_total", 0)) + self._kv_host_swap_ins,
            "kv_host_swap_sessions": swap_in_sess,
            "kv_host_swap_regions": int(vmm_st.get("kv_swap_ins_total", 0)),
            "kv_swap_in_sessions_total": swap_in_sess,
            "kv_swap_in_us_total": round(swap_in_us, 2),
            "kv_swap_in_p95_us": round(swap_in_p95_us, 2),
            "kv_swap_in_mean_ms": swap_in_mean_ms,
            "kv_swap_in_p95_ms": swap_in_p95_ms,
            "kv_host_pinned_bytes": int(vmm_st.get("kv_swapped_bytes_current", 0)) + self._kv_host_pinned_bytes,
            "kv_recompute_evictions": recompute_evictions,
            "kv_recompute_restores": recompute_restores,
            **comp_apps,
            **extra,
        }
        return stats

    def close(self) -> None:
        self._stop_nvml_poller()
        for cid in list(self.backend.context_ids()):
            self.release_context(cid, defrag=False)
        self.backend.close()
        for attr in ("pager", "secondary_pager", "naive_offloader", "secondary_naive_offloader", "fission_dropper"):
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.close()
                setattr(self, attr, None)
        if self.vmm is not None:
            self.vmm.shutdown()
            self.vmm = None
        gc.collect()
        if self.cuda_probe.is_cuda:
            self.cuda_probe.empty_cache()


__all__ = ["UnifiedModelRuntime"]
