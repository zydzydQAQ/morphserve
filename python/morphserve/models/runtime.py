"""Deep `UnifiedModelRuntime(CPTGModelAdapter)` delegating Layer-4 HBM governance to `HbmBudgetCoordinator`."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
import gc
import os
import time
from typing import Any, Callable

from morphserve.telemetry import _GpuNvmlPoller
from morphserve.vmm import (
    BudgetPlanSpec,
    CudaGpuDeviceProbe,
    FakeGpuDeviceProbe,
    GpuDeviceProbe,
    HbmBudgetCoordinator,
    LayerExpertPager,
    NaiveHostOffloader,
    NumaMemfdMirror,
    StaticFissionDropper,
    VaeShapeInfo,
)

from .backend_seam import (
    BackendManifest,
    ModelBackendAdapter,
    RuntimeMemoryHooks,
    TransferViewLease,
)
from .base import (
    CPTGModelAdapter,
    PackedTransferState,
    PostDenoiseVaeOomError,
    _FallbackHostMirror,
    copy_chunk_to_views,
    copy_views_to_chunk,
    is_oom_exception,
)

MIB = 1024**2
GIB = 1024**3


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


class _RuntimeEvictableStoreAdapter:
    """Narrow Layer-3 adapter exposing `UnifiedModelRuntime` backend contexts to Layer-4 `HbmBudgetCoordinator`."""

    def __init__(self, runtime: "UnifiedModelRuntime") -> None:
        self._rt = runtime

    def context_ids(self) -> list[str]:
        return self._rt.backend.context_ids()

    def has_context(self, ctx_id: str) -> bool:
        return self._rt.backend.has_context(ctx_id)

    def context_is_swapped(self, ctx_id: str) -> bool:
        return self._rt.backend.context_is_swapped(ctx_id)

    def context_last_used_s(self, ctx_id: str) -> float:
        return float(self._rt._ctx_last_used_s.get(ctx_id, 0.0))

    def context_logical_bytes(self, ctx_id: str) -> int:
        return int(self._rt.backend.context_logical_bytes(ctx_id))

    def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]:
        return self._rt.backend.evict_context(ctx_id, mode=mode)

    def clear_speculative_caches(self, exclude_ctx_ids: Iterable[str] = ()) -> int:
        fn = getattr(self._rt.backend, "clear_all_speculative_loopback_caches", None)
        return int(fn(exclude_ctx_ids=exclude_ctx_ids) or 0) if callable(fn) else 0

    def context_reclaimable_vmm_bytes(self, ctx_id: str, *, auto_swap: bool) -> int:
        fn = getattr(self._rt.backend, "context_reclaimable_vmm_bytes", None)
        if callable(fn):
            return max(0, int(fn(ctx_id, auto_swap=auto_swap)))
        if not self._rt.manifest.supports_vmm_kv_cache:
            return 0
        return max(0, int(self._rt.backend.context_logical_bytes(ctx_id)))

    def estimate_preempt_ar_demand_bytes(self, ar_msg: dict[str, Any]) -> int:
        fn = getattr(self._rt.backend, "estimate_preempt_ar_demand_bytes", None)
        if callable(fn):
            return max(0, int(fn(ar_msg)))
        return max(0, int(self._rt.budget.plan_spec.default_ar_demand_bytes))

    def estimate_preempt_ar_pt_headroom_bytes(self, ar_msg: dict[str, Any]) -> int:
        fn = getattr(self._rt.backend, "estimate_preempt_ar_pt_headroom_bytes", None)
        if callable(fn):
            return max(0, int(fn(ar_msg)))
        return max(0, int(self._rt.budget.plan_spec.default_ar_pt_headroom_bytes))

    def on_context_pin_acquired(self, ctx_id: str) -> None:
        fn = getattr(self._rt.backend, "on_context_pin_acquired", None)
        if callable(fn):
            fn(ctx_id)

    def on_context_pin_released(self, ctx_id: str) -> None:
        fn = getattr(self._rt.backend, "on_context_pin_released", None)
        if callable(fn):
            fn(ctx_id)

    def on_direct_swap_pin_acquired(self, ctx_id: str) -> None:
        fn = getattr(self._rt.backend, "on_direct_swap_pin_acquired", None)
        if callable(fn):
            fn(ctx_id)

    def on_direct_swap_pin_released(self, ctx_id: str) -> None:
        fn = getattr(self._rt.backend, "on_direct_swap_pin_released", None)
        if callable(fn):
            fn(ctx_id)


class UnifiedModelRuntime(CPTGModelAdapter):
    """Unified Layer 3 model runtime implementing `CPTGModelAdapter` atop `HbmBudgetCoordinator` and any `ModelBackendAdapter`."""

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
        budget_coordinator: HbmBudgetCoordinator | None = None,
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

        self._plan_spec = self._build_plan_spec()
        self._ctx_last_used_s: dict[str, float] = {}
        self._active_send_leases: dict[str, list[TransferViewLease]] = {}
        self._evictable_store = _RuntimeEvictableStoreAdapter(self)
        self.budget: HbmBudgetCoordinator = (
            budget_coordinator
            if budget_coordinator is not None
            else HbmBudgetCoordinator(
                probe=self.cuda_probe,
                plan_spec=self._plan_spec,
                update_hwm_cb=self._update_hwm,
                store=self._evictable_store,
                vmm_factory=self._vmm_factory,
            )
        )
        if budget_coordinator is not None:
            self.budget.set_store(self._evictable_store)
            self.budget.set_update_hwm_cb(self._update_hwm)

        # Unified pin registry & lock owned exclusively by Layer-4 `HbmBudgetCoordinator`.
        self._ctx_lock = self.budget.pin_lock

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

        self._init_partitions()
        # Refresh manifest metadata in case `build_partition_specs` discovered actual layer count.
        self.manifest = self.backend.manifest
        self.architecture = str(self.manifest.architecture)
        self.num_expert_layers = int(self.manifest.num_expert_layers)

    @property
    def _active_ctx_pins(self) -> Mapping[str, int]:
        return self.budget.active_pins

    @property
    def _direct_swapped_stream_pins(self) -> Mapping[str, int]:
        return self.budget.direct_swapped_pins

    def _build_plan_spec(self) -> BudgetPlanSpec:
        builder = getattr(self.backend, "build_budget_plan_spec", None)
        if callable(builder):
            return builder(self.policy)
        return BudgetPlanSpec.from_policy(self.policy)

    def _init_partitions(self) -> None:
        specs = tuple(self.backend.build_partition_specs(self.policy, self.role) or ())
        if not specs:
            return
        is_static_fission = getattr(self.policy, "routing_mode", "") in ("static_nccl_fission", "twostage_shm")
        primary_spec = specs[0]
        spec_vae_policy = getattr(primary_spec, "vae_scope_policy", None)
        if spec_vae_policy is not None:
            self.budget.set_vae_scope_policy(spec_vae_policy)

        if is_static_fission:
            if self.role == "und":
                self.fission_dropper = StaticFissionDropper(
                    primary_spec,
                    device=self.device,
                    budget_coordinator=self.budget,
                )
                self._update_hwm()
                self.fission_dropper.drop()
        elif bool(getattr(self.policy, "use_naive_offload", False)):
            self.naive_offloader = NaiveHostOffloader(
                primary_spec,
                device=self.device,
                budget_coordinator=self.budget,
            )
            self._update_hwm()
            self.naive_offloader.offload_to_cpu()
        elif bool(getattr(self.policy, "use_expert_pager", False)):
            self.pager = LayerExpertPager(
                primary_spec,
                numa_node=self.numa_node,
                vae_output_cloner=getattr(primary_spec, "vae_output_cloner", None),
                budget_coordinator=self.budget,
            )

        if len(specs) >= 2 and not is_static_fission:
            sec_spec = specs[1]
            if self.pager is not None and bool(getattr(self.policy, "use_tripool_vmm", False)):
                self.secondary_pager = LayerExpertPager(
                    sec_spec,
                    numa_node=self.numa_node,
                    budget_coordinator=self.budget,
                )
            elif self.naive_offloader is not None and bool(getattr(self.policy, "use_naive_offload", False)):
                self.secondary_naive_offloader = NaiveHostOffloader(
                    sec_spec,
                    device=self.device,
                    budget_coordinator=self.budget,
                )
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
        return self.budget.unused_reserved_bytes()

    def _vmm_physical_pool_mib(self) -> float:
        return self.budget.vmm_physical_pool_mib()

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

    def bind_runtime_resources(self, pacer: Any | None = None) -> dict[str, Any]:
        self.pacer = pacer
        if self.cuda_probe.is_cuda:
            self._ensure_nvml_poller()

        self._plan_spec = self._build_plan_spec()
        _, self.vmm = self.budget.plan_and_bind_vmm(
            self._plan_spec,
            pager=self.pager,
            secondary_pager=self.secondary_pager,
            rank=self.rank,
            initial_alphas=getattr(self.policy, "initial_alphas", None),
            vmm_factory=self._vmm_factory,
        )
        if (
            self.vmm is None
            and self.cuda_probe.is_cuda
            and self.budget.quota_constrained
            and self.budget.allocator.baseline_pt_fraction is None
        ):
            raw_frac = getattr(self.policy, "gpu_memory_fraction", None)
            raw_quota = getattr(self.policy, "gpu_memory_quota_mib", None)
            if raw_frac is not None and (raw_quota is None or float(raw_quota) <= 0.0):
                self.budget.set_baseline_memory_fraction(float(raw_frac), apply_now=True)
            else:
                self.budget.apply_load_quota_fraction(self._plan_spec)

        if (
            self.vmm is None
            and self.secondary_naive_offloader is not None
            and not self.secondary_naive_offloader.is_resident
        ):
            if self.naive_offloader is not None and self.naive_offloader.is_resident:
                self.naive_offloader.drop_from_gpu(force=True)
            self.secondary_naive_offloader.swap_in_sync()

        self._memory_plan = self.budget.memory_plan_dict
        self._quota_constrained = self.budget.quota_constrained
        self._vmm_initial_pool_mib = self.budget.vmm_initial_pool_mib
        self._initial_bound_alpha = self.budget.initial_bound_alpha
        self._initial_secondary_alpha = self.budget.initial_secondary_alpha

        self._memory_hooks = RuntimeMemoryHooks(
            device=self.device,
            device_probe=self.cuda_probe,
            vmm=self.vmm,
            pager=self.pager,
            secondary_pager=self.secondary_pager,
            naive_offloader=self.naive_offloader,
            secondary_naive_offloader=self.secondary_naive_offloader,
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
            budget_coordinator=self.budget,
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
    # Delegated Layer-4 HBM Governance (Pinning, Eviction, OOM, Defrag, Cache)
    # ------------------------------------------------------------------
    def _pin_ctx_id(self, cid: str) -> None:
        self.budget.pin_context(cid)

    def _unpin_ctx_id(self, cid: str) -> None:
        self.budget.unpin_context(cid)
        if self.backend.has_context(cid):
            self._ctx_last_used_s[cid] = time.perf_counter()

    @contextmanager
    def _pinned_ctx(self, *ctx_ids: str):
        with self.budget.pinned_context(
            *ctx_ids,
            on_unpin=lambda cid: self._ctx_last_used_s.__setitem__(cid, time.perf_counter())
            if self.backend.has_context(cid)
            else None,
        ):
            yield

    def is_context_pinned(self, ctx_id: str) -> bool:
        return self.budget.is_context_pinned(ctx_id)

    def set_release_drain_cb(self, cb: Callable[[], int] | None) -> None:
        self.budget.set_release_drain_cb(cb)

    def _drain_pending_releases(self) -> int:
        return self.budget.drain_pending_releases()

    def _auto_idle_kv_swap_enabled(self) -> bool:
        val = getattr(self.policy, "use_idle_kv_swap", None)
        return bool(val) if val is not None else bool(self.pager is not None or getattr(self.policy, "kv_vmm_only", False))

    def _kv_recompute_enabled(self) -> bool:
        return str(getattr(self.policy, "kv_eviction_mode", "swap")).strip().lower() == "recompute"

    def _release_vmm_overflow_to_driver(self, target_bytes: int = 0) -> int:
        return self.budget.release_vmm_overflow_to_driver(target_bytes)

    def release_torch_cache(
        self,
        reason: str,
        *,
        min_unused_bytes: int = 0,
        record_hwm: bool = True,
        allow_inside_pool: bool = False,
    ) -> int:
        return self.budget.release_torch_cache(
            reason,
            min_unused_bytes=min_unused_bytes,
            record_hwm=record_hwm,
            allow_inside_pool=allow_inside_pool,
        )

    def evict_idle_kv_to_host(
        self,
        target_free_bytes: int,
        exclude_ctx_ids: Iterable[str] = (),
        *,
        for_dit: bool = False,
        reclaim_delta_bytes: int | None = None,
    ) -> int:
        return self.budget.evict_idle_kv_to_host(
            target_free_bytes,
            exclude_ctx_ids=exclude_ctx_ids,
            for_dit=for_dit,
            reclaim_delta_bytes=reclaim_delta_bytes,
        )

    def reclaim_for_oom(
        self,
        exclude_ctx_ids: Iterable[str] = (),
        *,
        exc: BaseException | None = None,
        allow_kv_swap: bool | None = None,
        kv_target_bytes: int = 1 << 50,
        overflow_trim_bytes: int | None = None,
    ) -> bool:
        return self.budget.reclaim_for_oom(
            exclude_ctx_ids=exclude_ctx_ids,
            exc=exc,
            allow_kv_swap=allow_kv_swap,
            kv_target_bytes=kv_target_bytes,
            overflow_trim_bytes=overflow_trim_bytes,
        )

    def ensure_expert_reload_headroom(
        self,
        *,
        exclude_ctx_ids: Iterable[str] = (),
        wait_for_pins_s: float = 0.0,
    ) -> int:
        return self.budget.ensure_expert_reload_headroom(
            exclude_ctx_ids=exclude_ctx_ids,
            wait_for_pins_s=wait_for_pins_s,
        )

    def ensure_driver_headroom(
        self,
        needed_driver_bytes: int,
        *,
        exclude_ctx_ids: Iterable[str] = (),
    ) -> int:
        return self.budget.ensure_driver_headroom(needed_driver_bytes, exclude_ctx_ids=exclude_ctx_ids)

    def reclaim_driver_headroom(self, needed_bytes: int, exclude_ctx_ids: Iterable[str] = ()) -> int:
        return self.budget.reclaim_driver_headroom(needed_bytes, exclude_ctx_ids=exclude_ctx_ids)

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
        return self.budget.prepare_dit_headroom(
            ctx_id,
            height,
            width,
            has_pending=has_pending,
            use_idle_kv_swap=use_idle_kv_swap,
            vae_batch_size=vae_batch_size,
        )

    def defrag_pytorch_for_quota(
        self,
        *,
        unused_thresh_bytes: int = 256 * MIB,
        cap_headroom_bytes: int = 1280 * MIB,
    ) -> bool:
        return self.budget.defrag_pytorch_for_quota(
            unused_thresh_bytes=unused_thresh_bytes,
            cap_headroom_bytes=cap_headroom_bytes,
        )

    def should_scope_vae(self, shape: VaeShapeInfo) -> bool:
        return self.budget.should_scope_vae(shape)

    def vae_decode_scope(
        self,
        ctx_id: str,
        *,
        height: int,
        width: int,
        vae_batch_size: int = 1,
        use_idle_kv_swap: bool | None = None,
    ):
        return self.budget.vae_decode_scope(
            ctx_id,
            height=height,
            width=width,
            vae_batch_size=vae_batch_size,
            use_idle_kv_swap=use_idle_kv_swap,
        )

    def handle_vae_decode_oom(
        self,
        ctx_id: str,
        exc: BaseException,
        *,
        vae_batch_size: int = 1,
        use_idle_kv_swap: bool | None = None,
    ) -> bool:
        return self.budget.handle_vae_decode_oom(
            ctx_id,
            exc,
            vae_batch_size=vae_batch_size,
            use_idle_kv_swap=use_idle_kv_swap,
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
                    and not isinstance(exc, PostDenoiseVaeOomError)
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
            direct_cand_fn = getattr(self.backend, "is_direct_swapped_stream_candidate", None)
            want_direct = (
                bool(direct_cand_fn(ctx_id))
                if callable(direct_cand_fn)
                else bool(self.backend.context_is_swapped(ctx_id))
            )
            self.budget.pin_context(ctx_id, direct_swapped=want_direct)
            pinned_direct = want_direct
            try:
                lease = self.backend.export_transfer_views(
                    ctx_id,
                    include_cfg_dup=bool(include_cfg_dup),
                    streaming=True,
                )
                actual_direct = bool(lease.is_host_swapped)
                if actual_direct != pinned_direct:
                    try:
                        self.budget.pin_context(ctx_id, direct_swapped=actual_direct)
                    except BaseException:
                        if lease.abort is not None:
                            lease.abort()
                        raise
                    self.budget.unpin_context(ctx_id, direct_swapped=pinned_direct)
                    pinned_direct = actual_direct
                self._active_send_leases.setdefault(ctx_id, []).append(lease)
                return dict(lease.meta), list(lease.views)
            except BaseException:
                self.budget.unpin_context(ctx_id, direct_swapped=pinned_direct)
                raise

    def finish_stream_send(
        self,
        ctx_id: str,
        *,
        release_ctx: bool = False,
        stream_ptr: int | None = None,
    ) -> None:
        leases_to_abort: list[TransferViewLease] = []
        with self._ctx_lock:
            stack = self._active_send_leases.get(ctx_id)
            lease: TransferViewLease | None = None
            if stack:
                lease = stack.pop()
                if not stack:
                    self._active_send_leases.pop(ctx_id, None)
            if lease is not None:
                leases_to_abort.append(lease)
            was_direct = bool(lease is not None and lease.is_host_swapped)
            self.budget.unpin_context(ctx_id, direct_swapped=was_direct)
            if self.backend.has_context(ctx_id):
                self._ctx_last_used_s[ctx_id] = time.perf_counter()
            if release_ctx:
                remaining = self._active_send_leases.pop(ctx_id, None) or []
                leases_to_abort.extend(remaining)
                self.budget.clear_context_pins(ctx_id, invoke_callbacks=True)
                self._ctx_last_used_s.pop(ctx_id, None)

        for active_lease in leases_to_abort:
            if active_lease.abort is not None:
                active_lease.abort()
        if release_ctx:
            freed_host_b = int(self.backend.release_context(ctx_id, stream_ptr=stream_ptr))
            if freed_host_b > 0:
                self.budget.release_host_pinned_bytes(freed_host_b)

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
        return self.budget.available_kv_bytes(for_dit=for_dit)

    def reported_kv_free_bytes(self) -> int:
        return self.budget.reported_kv_free_bytes()

    def reported_pt_free_bytes(self) -> int | None:
        return self.budget.reported_pt_free_bytes()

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
            remaining_leases = self._active_send_leases.pop(ctx_id, None) or []
            self.budget.clear_context_pins(ctx_id, invoke_callbacks=True)
            self._ctx_last_used_s.pop(ctx_id, None)
        for active_lease in remaining_leases:
            if active_lease.abort is not None:
                active_lease.abort()
        freed_host_b = int(self.backend.release_context(ctx_id))
        if freed_host_b > 0:
            self.budget.release_host_pinned_bytes(freed_host_b)
        if defrag and self.cuda_probe.is_cuda and self.vmm is None:
            self.release_torch_cache("release_context_non_vmm")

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
        self.budget.reset_eviction_counters()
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
        self.release_torch_cache("reset_peak_memory_stats", record_hwm=False)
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
            self.budget.reset_eviction_counters(reset_host_pinned_bytes=True)

        if self.vmm is not None:
            self._sync_vmm_async_barriers()
            vmm_st = self.vmm.stats_dict() if callable(getattr(self.vmm, "stats_dict", None)) else {}
            if int(vmm_st.get("expert_fine_bundles_current", 0)) > 0:
                for pgr in (self.pager, self.secondary_pager):
                    if pgr is not None:
                        pgr.set_residency_alpha(0.0)
            if self.cuda_probe.is_cuda:
                self.release_torch_cache("reset_for_new_suite", record_hwm=False)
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
        recompute_evictions = max(int(self.budget.kv_recompute_evictions), int(extra.pop("kv_recompute_evictions", 0)))
        recompute_restores = max(int(self.budget.kv_recompute_restores), int(extra.pop("kv_recompute_restores", 0)))
        extra_reload_layers = int(extra.pop("vmm_expert_reload_layers", 0))
        extra_h2d_bytes = int(extra.pop("vmm_expert_h2d_bytes", 0))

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
            "kv_host_swap_outs": int(vmm_st.get("kv_swap_outs_total", 0)) + self.budget.kv_host_swap_outs,
            "kv_host_swap_ins": int(vmm_st.get("kv_swap_ins_total", 0)) + self.budget.kv_host_swap_ins,
            "kv_host_swap_sessions": swap_in_sess,
            "kv_host_swap_regions": int(vmm_st.get("kv_swap_ins_total", 0)),
            "kv_swap_in_sessions_total": swap_in_sess,
            "kv_swap_in_us_total": round(swap_in_us, 2),
            "kv_swap_in_p95_us": round(swap_in_p95_us, 2),
            "kv_swap_in_mean_ms": swap_in_mean_ms,
            "kv_swap_in_p95_ms": swap_in_p95_ms,
            "kv_host_pinned_bytes": int(vmm_st.get("kv_swapped_bytes_current", 0)) + self.budget.kv_host_pinned_bytes,
            "kv_recompute_evictions": recompute_evictions,
            "kv_recompute_restores": recompute_restores,
            "vmm_expert_reload_layers": max(
                extra_reload_layers,
                int(vmm_st.get("expert_prefetch_layers_completed", 0)),
            ),
            "vmm_expert_h2d_bytes": max(
                extra_h2d_bytes,
                int(vmm_st.get("expert_h2d_bytes_total", 0)),
            ),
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
            self.budget.vmm = None
        gc.collect()
        if self.cuda_probe.is_cuda:
            self.release_torch_cache("runtime_close", record_hwm=False)


__all__ = ["UnifiedModelRuntime"]
