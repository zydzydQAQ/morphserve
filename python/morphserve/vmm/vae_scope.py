"""Layer-4 Scoped-VAE policy, typed gate protocol, and `VaeScopeCoordinator`."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import traceback
from typing import Any, Iterator, Protocol, runtime_checkable

MIB = 1024**2


@dataclass(frozen=True, slots=True)
class VaeShapeInfo:
    """Declarative VAE tensor invocation shape passed to `VaeScopeGate.should_scope_vae`."""

    is_decode: bool
    height: int | None = None
    width: int | None = None
    batch_size: int | None = None

    @property
    def effective_resolution(self) -> int | None:
        if self.height is None and self.width is None:
            return None
        return max(int(self.height or 0), int(self.width or 0))


@dataclass(frozen=True, slots=True)
class VaeScopePolicy:
    """Declarative model-supplied thresholds for Arena-2 Scoped-VAE routing & `b>=2` headroom."""

    force_always_scope: bool = False
    quota_force_scope_batch_ge: int = 2
    quota_decode_1024_mib: int = 4480
    quota_decode_small_mib: int = 3584
    quota_encode_1024_mib: int = 3072
    quota_encode_small_mib: int = 2304
    quota_defrag_min_unused_mib: int = 128
    unconstrained_encode_mib: int = 3072
    unconstrained_decode_b2_mib: int = 7680
    unconstrained_decode_1024_mib: int = 5632
    unconstrained_decode_small_mib: int = 3584
    b2_pt_thresh_1024_mib: int = 10240
    b2_pt_thresh_small_mib: int = 4096
    b2_arena2_need_1024_mib: int = 9216
    b2_arena2_need_small_mib: int = 3584
    direct_decode_need_mib: int = 6144
    lazy_1024_need_mib: int = 4096
    encode_need_mib: int = 2048
    oom_retry_quota_need_mib: int = 4096
    # Parameterized resolution, elastic headroom, and defrag thresholds (exact OSDI '27 defaults)
    high_res_threshold_px: int = 1024
    default_vae_resolution_px: int = 512
    quota_defrag_unused_thresh_mib: int = 256
    arena2_defrag_min_drv_free_mib: int = 256
    arena2_defrag_min_eff_free_mib: int = 512
    arena2_defrag_min_unused_mib: int = 384
    unscoped_defrag_deficit_mib: int = 256
    unscoped_elastic_pager_need_mib: int = 6144
    unscoped_elastic_kv_only_need_mib: int = 5632
    unscoped_default_need_mib: int = 5120
    oom_promote_defrag_min_unused_mib: int = 128


@runtime_checkable
class VaeScopeGate(Protocol):
    """Typed Scoped-VAE routing gate consulted by `LayerExpertPager` before VAE encode/decode."""

    def should_scope_vae(self, shape: VaeShapeInfo) -> bool: ...


class VaeScopeCoordinator:
    """Cohesive Scoped-VAE helper encapsulating `should_scope_vae`, headroom, decode scope, and OOM recovery."""

    def __init__(self, coordinator: Any, policy: VaeScopePolicy | None = None, *, explicit: bool = False) -> None:
        self._coord = coordinator
        self.policy: VaeScopePolicy = policy if policy is not None else VaeScopePolicy()
        self.explicit_policy: bool = bool(explicit)
        self.active_vae_resolution: int = int(self.policy.default_vae_resolution_px)
        self.active_vae_batch_size: int = 1
        self.force_scoped_vae_once: bool = False
        self.scoped_vae_growth_cap_bytes: int | None = None

    def set_policy(self, policy: VaeScopePolicy, *, explicit: bool = False) -> None:
        self.policy = policy
        if explicit:
            self.explicit_policy = True

    def should_scope_vae(self, shape: VaeShapeInfo) -> bool:
        c = self._coord
        pol = self.policy
        if pol.force_always_scope:
            return True
        if c._arena2_40gb_scoped_vae or not c.probe.is_cuda or self.force_scoped_vae_once:
            return True
        hi_res = int(pol.high_res_threshold_px)
        default_res = int(pol.default_vae_resolution_px)
        eff_res = shape.effective_resolution if shape.effective_resolution is not None else int(self.active_vae_resolution or default_res)
        eff_batch = max(1, int(shape.batch_size) if shape.batch_size is not None else int(self.active_vae_batch_size or 1))

        if c._quota_constrained:
            if eff_batch >= int(pol.quota_force_scope_batch_ge):
                return True
            pt_cap_mib = float(c._memory_plan_dict.get("pytorch_cap_mib") or 0.0)
            if pt_cap_mib <= 0.0:
                return True
            pt_cap_b = int(pt_cap_mib * MIB)
            if shape.is_decode:
                thresh_b = (int(pol.quota_decode_1024_mib) if eff_res >= hi_res else int(pol.quota_decode_small_mib)) * MIB
            else:
                thresh_b = (int(pol.quota_encode_1024_mib) if eff_res >= hi_res else int(pol.quota_encode_small_mib)) * MIB
            res_b = int(c.probe.memory_reserved())
            if (pt_cap_b - res_b) >= thresh_b:
                return False
            alloc_b = int(c.probe.memory_allocated())
            if (pt_cap_b - alloc_b) >= thresh_b:
                min_unused = int(pol.quota_defrag_min_unused_mib) * MIB
                if (res_b - alloc_b) >= min_unused:
                    c.release_torch_cache("should_scope_vae_quota_defrag", min_unused_bytes=min_unused)
                return (pt_cap_b - int(c.probe.memory_reserved())) < thresh_b
            return True

        if not shape.is_decode:
            thresh_b = int(pol.unconstrained_encode_mib) * MIB
        elif eff_batch >= 2:
            thresh_b = int(pol.unconstrained_decode_b2_mib) * MIB
        elif eff_res >= hi_res:
            thresh_b = int(pol.unconstrained_decode_1024_mib) * MIB
        else:
            thresh_b = int(pol.unconstrained_decode_small_mib) * MIB
        free_d = int(c.probe.mem_get_info()[0])
        return (free_d + c.unused_reserved_bytes()) < thresh_b

    def ensure_scoped_vae_headroom(
        self,
        vae_need_bytes: int,
        *,
        is_decode: bool,
        exclude_ctx_ids: Iterable[str] = (),
        shape: VaeShapeInfo | None = None,
        growth_cap_bytes: int | None = None,
    ) -> int:
        c = self._coord
        eff_shape = shape if shape is not None else VaeShapeInfo(is_decode=bool(is_decode))
        if (
            c.vmm is None
            or c.pager is None
            or (not c.plan_spec.use_scoped_vae)
            or (not c._auto_idle_kv_swap_enabled())
            or (not c.should_scope_vae(eff_shape))
        ):
            return 0
        st = c.vmm.stats_dict()
        super_b = max(1, int(st.get("super_handle_bytes", int(c.plan_spec.super_handle_mib) * MIB)))
        min_gran = max(1, int(st.get("min_granularity_bytes", 2 * MIB)))
        max_p_b = int(getattr(c.vmm, "max_pool_bytes", 0) or 0)
        allow_ovf = bool(getattr(c.vmm, "allow_overflow", c.plan_spec.allow_vmm_overflow))
        drv_cap_b = growth_cap_bytes if growth_cap_bytes is not None else self.scoped_vae_growth_cap_bytes
        if allow_ovf and max_p_b > 0:
            grow_b = max(0, max_p_b - int(st.get("pool_total_bytes", 0)))
            if drv_cap_b is not None:
                grow_b = min(grow_b, max(0, int(drv_cap_b)))
        elif allow_ovf and drv_cap_b is not None:
            grow_b = max(0, int(drv_cap_b))
        else:
            grow_b = 0
        missing_exp = c.missing_expert_handles(st, super_b)
        if "super_pool_free_handles" in st and "fine_pool_free_pages" in st:
            free_slots = int(st.get("super_pool_free_handles", 0)) + int(st.get("fine_pool_free_pages", 0)) // max(
                1, super_b // min_gran
            )
        else:
            free_slots = int(st.get("pool_free_bytes", 0)) // super_b
        usable_free_b = max(0, free_slots + (grow_b // super_b) - missing_exp) * super_b
        need_b = ((max(0, int(vae_need_bytes)) + super_b - 1) // super_b) * super_b
        if usable_free_b >= need_b:
            return 0
        deficit_b = need_b - usable_free_b
        reclaimed = int(
            c.evict_idle_kv_to_host(
                c.available_kv_bytes(for_dit=True) + deficit_b,
                exclude_ctx_ids=exclude_ctx_ids,
                for_dit=True,
                reclaim_delta_bytes=deficit_b,
            )
        )
        c._flush_vmm_kv_swaps()
        return reclaimed

    @contextmanager
    def vae_decode_scope(
        self,
        ctx_id: str,
        *,
        height: int,
        width: int,
        vae_batch_size: int = 1,
        use_idle_kv_swap: bool | None = None,
    ) -> Iterator[Any]:
        """Prepare Scoped-VAE / native 40 GB `b=2` / driver headroom before VAE decode and restore flags cleanly.

        Never retains any decode output tensors.
        """
        c = self._coord
        pol = self.policy
        is_cuda = c.probe.is_cuda
        eff_bs = max(1, int(vae_batch_size))
        hi_res = int(pol.high_res_threshold_px)
        is_hi_res = int(height) >= hi_res or int(width) >= hi_res
        eff_swap = c._auto_idle_kv_swap_enabled() if use_idle_kv_swap is None else bool(use_idle_kv_swap)

        prev_force = self.force_scoped_vae_once
        prev_res = self.active_vae_resolution
        prev_bs = self.active_vae_batch_size
        self.active_vae_resolution = max(int(height), int(width))
        self.active_vae_batch_size = eff_bs
        try:
            if c.vmm is not None and is_cuda and (is_hi_res or eff_bs >= 2):
                is_quota = c._quota_constrained
                b2_native_40gb_scope = False
                if (not is_quota) and eff_bs >= 2 and c.plan_spec.use_scoped_vae and c.pager is not None:
                    free_d_b2 = int(c.probe.mem_get_info()[0])
                    eff_pt_b2 = free_d_b2 + c.unused_reserved_bytes()
                    b2_pt_thresh = (
                        int(pol.b2_pt_thresh_1024_mib) if is_hi_res else int(pol.b2_pt_thresh_small_mib)
                    ) * MIB
                    if eff_pt_b2 < b2_pt_thresh:
                        b2_native_40gb_scope = True
                    else:
                        b2_native_40gb_scope = c.should_scope_vae(
                            VaeShapeInfo(is_decode=True, height=int(height), width=int(width), batch_size=eff_bs)
                        )
                use_arena2_direct = bool(
                    c.plan_spec.use_scoped_vae
                    and (is_quota or c._arena2_40gb_scoped_vae or b2_native_40gb_scope)
                )
                if use_arena2_direct:
                    if b2_native_40gb_scope and (not is_quota) and (not c._arena2_40gb_scoped_vae):
                        arena2_need_b = (
                            int(pol.b2_arena2_need_1024_mib) if is_hi_res else int(pol.b2_arena2_need_small_mib)
                        ) * MIB
                        has_mirror_before = getattr(c.pager, "mirror", None) is not None
                        st_b2 = c.vmm.stats_dict() if has_mirror_before else None
                        drv_free_b2 = int(c.probe.mem_get_info()[0])
                        avail_b2 = c._compute_vmm_overflow_cap_bytes(st_b2, drv_free_b2)
                        if (
                            (not has_mirror_before)
                            and avail_b2 < arena2_need_b
                            and callable(getattr(c.pager, "materialize_host_mirror_from_vmm", None))
                        ):
                            c.pager.materialize_host_mirror_from_vmm()
                            st_b2 = c.vmm.stats_dict()
                        has_mirror_now = getattr(c.pager, "mirror", None) is not None
                        # Bug A11.4: do NOT set `force_scoped_vae_once = True` prematurely when
                        # `mirror is None` and `avail_b2 >= arena2_need_b`, so `handle_vae_decode_oom`
                        # can still enter the lazy `materialize_host_mirror_from_vmm()` fallback if
                        # Arena-2 later hits OOM.
                        if has_mirror_now:
                            self.force_scoped_vae_once = True
                        evictable_exp_b = (
                            int((st_b2 if st_b2 is not None else c.vmm.stats_dict()).get("expert_unpinned_bytes", 0))
                            if has_mirror_now
                            else 0
                        )
                        if (avail_b2 + evictable_exp_b) < arena2_need_b:
                            c.ensure_scoped_vae_headroom(
                                max(0, arena2_need_b - evictable_exp_b),
                                is_decode=True,
                                exclude_ctx_ids=(ctx_id,),
                            )
                    else:
                        if b2_native_40gb_scope:
                            self.force_scoped_vae_once = True
                        c.ensure_scoped_vae_headroom(
                            int(pol.direct_decode_need_mib) * MIB,
                            is_decode=True,
                            exclude_ctx_ids=(ctx_id,),
                        )
                    if is_quota:
                        c.defrag_pytorch_for_quota(unused_thresh_bytes=int(pol.quota_defrag_unused_thresh_mib) * MIB)
                    else:
                        free_drv_a2 = int(c.probe.mem_get_info()[0])
                        unused_pt_a2 = c.unused_reserved_bytes()
                        min_drv_b = int(pol.arena2_defrag_min_drv_free_mib) * MIB
                        min_eff_b = int(pol.arena2_defrag_min_eff_free_mib) * MIB
                        min_un_b = int(pol.arena2_defrag_min_unused_mib) * MIB
                        if (free_drv_a2 < min_drv_b or (free_drv_a2 + unused_pt_a2) < min_eff_b) and unused_pt_a2 >= min_un_b:
                            c.release_torch_cache("vae_decode_arena2_defrag", min_unused_bytes=min_un_b)
                else:
                    is_elastic_unconstrained = (not is_quota) and (
                        c.plan_spec.kv_vmm_only or (c.pager is not None)
                    )
                    if eff_bs >= 2:
                        need_drv = (
                            int(pol.b2_pt_thresh_1024_mib) if is_hi_res else int(pol.b2_pt_thresh_small_mib)
                        ) * MIB
                    else:
                        need_drv = (
                            (int(pol.unscoped_elastic_pager_need_mib) * MIB)
                            if (c.pager is not None and is_elastic_unconstrained)
                            else (
                                (int(pol.unscoped_elastic_kv_only_need_mib) * MIB)
                                if is_elastic_unconstrained
                                else (int(pol.unscoped_default_need_mib) * MIB)
                            )
                        )
                    c.ensure_driver_headroom(need_drv, exclude_ctx_ids=(ctx_id,))
                    defrag_def_b = int(pol.unscoped_defrag_deficit_mib) * MIB
                    min_un_b = int(pol.arena2_defrag_min_unused_mib) * MIB
                    if is_elastic_unconstrained:
                        free_drv_now = int(c.probe.mem_get_info()[0])
                        unused_pt_now = c.unused_reserved_bytes()
                        if (need_drv - (free_drv_now + unused_pt_now)) >= defrag_def_b or free_drv_now < defrag_def_b:
                            c.release_vmm_overflow_to_driver(max(0, need_drv - free_drv_now))
                    free_drv_post = int(c.probe.mem_get_info()[0])
                    unused_pt_post = c.unused_reserved_bytes()
                    if (
                        (need_drv - (free_drv_post + unused_pt_post)) >= defrag_def_b or free_drv_post < defrag_def_b
                    ) and unused_pt_post >= min_un_b:
                        c.release_torch_cache("vae_decode_unscoped_defrag", min_unused_bytes=min_un_b)

                    if (
                        c.plan_spec.use_scoped_vae
                        and c.pager is not None
                        and getattr(c.pager, "mirror", None) is None
                        and c.should_scope_vae(
                            VaeShapeInfo(is_decode=True, height=int(height), width=int(width), batch_size=eff_bs)
                        )
                    ):
                        lazy_1024_need_b = int(pol.lazy_1024_need_mib) * MIB
                        drv_free_b = int(c.probe.mem_get_info()[0])
                        avail_vmm_drv_b = c._compute_vmm_overflow_cap_bytes(None, drv_free_b)
                        if avail_vmm_drv_b < lazy_1024_need_b:
                            c.ensure_scoped_vae_headroom(
                                lazy_1024_need_b,
                                is_decode=True,
                                exclude_ctx_ids=(ctx_id,),
                                growth_cap_bytes=drv_free_b,
                            )
            elif c.vmm is None and is_cuda and eff_swap and eff_bs >= 2:
                need_non_vmm = (
                    int(pol.b2_pt_thresh_1024_mib) if is_hi_res else int(pol.b2_pt_thresh_small_mib)
                ) * MIB
                eff_non_vmm = int(c.probe.mem_get_info()[0]) + c.unused_reserved_bytes()
                if eff_non_vmm < need_non_vmm:
                    rem_non_vmm = need_non_vmm - eff_non_vmm
                    if (
                        c.evict_idle_kv_to_host(
                            c.available_kv_bytes(for_dit=False) + rem_non_vmm,
                            exclude_ctx_ids=(ctx_id,),
                            for_dit=False,
                        )
                        > 0
                    ):
                        c.release_torch_cache("vae_decode_non_vmm_b2")
            yield c
        finally:
            self.force_scoped_vae_once = prev_force
            self.active_vae_resolution = prev_res
            self.active_vae_batch_size = prev_bs

    def handle_vae_decode_oom(
        self,
        ctx_id: str,
        exc: BaseException,
        *,
        vae_batch_size: int = 1,
        use_idle_kv_swap: bool | None = None,
    ) -> bool:
        c = self._coord
        pol = self.policy
        if exc.__traceback__ is not None:
            try:
                traceback.clear_frames(exc.__traceback__)
            except Exception:
                pass
        gc.collect()
        c.drain_pending_releases()
        eff_bs = max(1, int(vae_batch_size))
        if (
            (c._quota_constrained or eff_bs >= 2)
            and c.plan_spec.use_scoped_vae
            and c.vmm is not None
            and c.pager is not None
            and not self.force_scoped_vae_once
        ):
            self.force_scoped_vae_once = True
            if c.probe.is_cuda:
                c.release_torch_cache(
                    "vae_decode_oom_promote",
                    min_unused_bytes=int(pol.oom_promote_defrag_min_unused_mib) * MIB,
                    allow_inside_pool=True,
                )
            if c._quota_constrained:
                c.ensure_scoped_vae_headroom(
                    int(pol.oom_retry_quota_need_mib) * MIB,
                    is_decode=True,
                    exclude_ctx_ids=(ctx_id,),
                )
            elif getattr(c.pager, "mirror", None) is None and callable(
                getattr(c.pager, "materialize_host_mirror_from_vmm", None)
            ):
                c.pager.materialize_host_mirror_from_vmm()
            return True
        return c.reclaim_for_oom(
            exclude_ctx_ids=(ctx_id,),
            exc=exc,
            allow_kv_swap=use_idle_kv_swap,
        )


__all__ = [
    "VaeScopeCoordinator",
    "VaeScopeGate",
    "VaeScopePolicy",
    "VaeShapeInfo",
]
