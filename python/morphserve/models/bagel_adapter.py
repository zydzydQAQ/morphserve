"""Deep `BagelCPTGAdapter` (`tight_mot`) integrating `BagelSessionContext`, `VmmNaiveCache`, `LayerExpertPager`, and `BagelExecutionInterceptor`."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
import gc
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

from morphserve._core import bagel_quota_cuda_reserve_mib
from morphserve.kernels import (
    decode_latent_to_u8_gpu,
    prepare_vae_images_gpu,
    prepare_vit_images_gpu,
)
from morphserve.vmm import (
    NumaMemfdMirror,
    TriPoolVMM,
    VmmNaiveCache,
    VmmOutOfMemoryError,
)
from morphserve.worker import (
    ArDecodeTask,
    BagelExecutionInterceptor,
    PreemptionSession,
    UnifiedPreemptiveScheduler,
)

from .backend_seam import BackendManifest, RuntimeMemoryHooks, TransferViewLease
from .bagel_context import (
    BagelSessionContext,
    PendingDitDeferral,
    SpeculativeLoopbackCache,
    _CachedVaeEncodeProxy,
    _cache_is_swapped,
    _cache_seq_len,
    _close_ctx_vmm_if_any,
    _collect_kv_context_views,
    _dedup_pkv_bytes,
    _one_shot_vit_cache,
    _peek_layer_kv,
    _tensor_logical_bytes,
    _truncate_bagel_cache,
    bagel_ctx_nbytes,
    collect_bagel_stream_views,
    finalize_bagel_stream_recv,
    pack_bagel_kv_context,
    pack_bagel_multi_context,
    prealloc_bagel_stream_recv,
    unpack_bagel_kv_context,
    unpack_bagel_multi_context,
)
from .bagel_loader import (
    _FallbackNaiveCache,
    _patch_vllm_omni_bagel_vit,
    build_bagel_expert_partition,
    load_bagel_pipeline,
)
from .base import (
    AdmissionRejectedError,
    GpuCPTGAdapterMixin,
    NeedsMainThreadRecomputeError,
    PackedTransferState,
    compute_vmm_available_kv_bytes,
    copy_chunk_to_views,
    copy_views_to_chunk,
    is_oom_exception,
)

from .device_probe import GpuDeviceProbe

MIB = 1024**2
GIB = 1024**3

_NeedsMainThreadRecomputeError = NeedsMainThreadRecomputeError


class BagelCPTGAdapter(GpuCPTGAdapterMixin):
    """Production `BAGEL-7B-MoT` (`tight_mot`) adapter integrating `BagelSessionContext`, `VmmNaiveCache`, `LayerExpertPager` & `BagelExecutionInterceptor`."""

    architecture = "tight_mot"

    def __init__(
        self,
        rank: int,
        policy: Any,
        model_dir: Path | str | None = None,
        bench_root: Path | str | None = None,
        numa_node: int = 0,
        *,
        pipeline: Any | None = None,
        naive_cache_cls: type | None = None,
        device: Any | None = None,
        device_index: int | None = None,
        cuda_probe: GpuDeviceProbe | None = None,
        _skip_partition_init: bool = False,
    ) -> None:
        self.rank = int(rank)
        eff_dev_idx = self.rank if device_index is None else device_index
        if device_index is None and cuda_probe is not None:
            eff_dev_idx = int(cuda_probe.device_index)
        self.cuda_device_index = int(eff_dev_idx)
        self.policy = policy
        self.model_dir = Path(model_dir) if model_dir is not None else Path(".")
        self.bench_root = Path(bench_root) if bench_root is not None else Path(".")
        self.numa_node = int(numa_node)
        self.role = policy.role_of(self.rank)
        self._init_gpu_lifecycle_state()
        self._cuda_probe = cuda_probe

        from .vllm_omni_quarantine import ensure_cfg_attn_providers_registered, resolve_bagel_types

        ensure_cfg_attn_providers_registered()
        if naive_cache_cls is not None:
            self._naive_cache_cls = naive_cache_cls
        else:
            bagel_types = resolve_bagel_types()
            self._naive_cache_cls = (
                bagel_types.naive_cache_cls
                if bagel_types.has_vllm_omni
                else getattr(pipeline, "naive_cache_cls", _FallbackNaiveCache)
            )

        eff_device = cuda_probe.device if (device is None and cuda_probe is not None) else device
        self.device = self._resolve_gpu_device(eff_device, pipeline)

        if pipeline is not None:
            self.pipeline = pipeline
        else:
            import torch

            if self._is_cuda_device():
                torch.cuda.set_device(self.device)
                raw_frac = getattr(policy, "gpu_memory_fraction", None)
                load_frac: float | None = float(raw_frac) if raw_frac is not None else None
                raw_quota = getattr(policy, "gpu_memory_quota_mib", None)
                if raw_quota is not None and float(raw_quota) > 0.0:
                    _, total_drv = torch.cuda.mem_get_info(self.device)
                    total_dev_mib = float(total_drv) / float(MIB)
                    if total_dev_mib > 0.0:
                        res_mib = bagel_quota_cuda_reserve_mib(int(getattr(policy, "num_gpus", 1)), use_tripool_vmm=bool(getattr(policy, "use_tripool_vmm", False)))
                        q_frac = min(1.0, max(0.05, max(256.0, float(raw_quota) - res_mib) / total_dev_mib))
                        load_frac = q_frac if load_frac is None else min(load_frac, q_frac)
                if load_frac is not None:
                    torch.cuda.set_per_process_memory_fraction(float(load_frac), self.device)
            self.pipeline = load_bagel_pipeline(self.model_dir, device_index=self.cuda_device_index)

        lm_cfg = getattr(getattr(self.pipeline.bagel, "config", None), "llm_config", None)
        lm_mod = getattr(self.pipeline.bagel, "language_model", None)
        self.num_expert_layers = (
            int(lm_cfg.num_hidden_layers)
            if (lm_cfg is not None and hasattr(lm_cfg, "num_hidden_layers"))
            else (len(lm_mod.model.layers) if lm_mod is not None and hasattr(lm_mod, "model") else 0)
        )
        self.interceptor = (
            BagelExecutionInterceptor.for_pipeline(self.pipeline)
            if (lm_mod is not None and hasattr(lm_mod, "model"))
            else None
        )
        self.sched: UnifiedPreemptiveScheduler | None = None

        self._img_cache: dict[str, Any] = {}
        self._ctx_lock = threading.RLock()
        self._ctx_store: dict[str, BagelSessionContext] = {}
        self._active_ctx_pins: dict[str, int] = {}
        self._direct_swapped_stream_pins: dict[str, int] = {}
        self._ctx_last_used_s: dict[str, float] = {}
        self._kv_host_swap_outs = self._kv_host_swap_ins = self._kv_host_pinned_bytes = 0
        self._kv_recompute_evictions = self._kv_recompute_restores = 0
        self._kv_recompute_total_ms = 0.0
        self._spec_loopback_prewarms = self._spec_loopback_aborts = 0
        self._spec_loopback_vae_hits = self._spec_loopback_vit_hits = self._spec_loopback_evictions = 0
        self._transient_expert_reloads = 0
        self._transient_expert_reload_layers = 0
        self._calibrated_ar_step_ms: float | None = None
        self._calibrated_layer_ms_by_hw: dict[tuple[int, int], float] = {}
        self._naive_offload_held_ctx_ids: set[str] = set()
        self._pending_h2d_weight_ms: dict[str, float] = {}
        self._pending_vae_encode_ms: dict[str, float] = {}
        self._pending_loaded_layers: dict[str, int] = {}
        self._pending_h2d_weight_bytes: dict[str, int] = {}
        self._should_scope_vae_fn: Any = None
        self._release_drain_cb: Callable[[], int] | None = None
        self._suppress_oom_overflow_trim = False
        self._default_vae_batch_size: int | None = None

        if (not _skip_partition_init) and getattr(self.pipeline.bagel, "language_model", None) is not None:
            is_static_fission = policy.routing_mode in ("static_nccl_fission", "twostage_shm")
            gen_spec = build_bagel_expert_partition(
                self.pipeline,
                role="generation",
                super_handle_mib=policy.super_handle_mib,
                wrap_vae=policy.use_scoped_vae,
                vae_encode_restore="sync",
            )
            pager = self.bind_expert_partition(gen_spec, drop_for_fission=(is_static_fission and self.role == "und"))
            if pager is not None:
                self.interceptor.bind_pager(pager)
            if is_static_fission and self.role == "gen":
                self._drop_unused_gen_rank_modules()

    def is_context_pinned(self, ctx_id: str) -> bool:
        lock = getattr(self, "_ctx_lock", None)
        pins = getattr(self, "_active_ctx_pins", None)
        if not isinstance(pins, dict):
            return False
        if lock is None:
            return int(pins.get(ctx_id, 0)) > 0
        with lock:
            return int(pins.get(ctx_id, 0)) > 0

    def supports_stream_transfer(self) -> bool:
        return True

    @property
    def total_mirror_bytes(self) -> int:
        return self.pager.total_mirror_bytes if self.pager is not None else 0

    def _drop_unused_gen_rank_modules(self) -> int:
        """Free AR/ViT-only weights (`vit_model`, `connector`, untied `lm_head`) on static-fission `gen` ranks."""
        import torch

        bagel = getattr(self.pipeline, "bagel", None)
        if bagel is None:
            return 0
        lm = getattr(bagel, "language_model", None)
        embed_w = getattr(getattr(getattr(lm, "model", None), "embed_tokens", None), "weight", None)
        embed_ptr = int(embed_w.data_ptr()) if (embed_w is not None and hasattr(embed_w, "data_ptr")) else None

        dropped_bytes, seen = 0, set()
        for mod in (getattr(bagel, "vit_model", None), getattr(bagel, "connector", None), getattr(lm, "lm_head", None)):
            if mod is None or not hasattr(mod, "parameters"):
                continue
            for p in mod.parameters():
                if id(p) in seen or p.numel() == 0 or (embed_ptr is not None and int(p.data_ptr()) == embed_ptr):
                    continue
                seen.add(id(p))
                dropped_bytes += int(p.numel() * p.element_size())
                p.data = torch.empty((0,), dtype=p.dtype, device=p.device)
        if dropped_bytes > 0 and self._is_cuda_device():
            gc.collect()
            torch.cuda.empty_cache()
        return dropped_bytes

    def attach_expert_mirror(self, shared_mirror: NumaMemfdMirror | None, populate: bool = True) -> None:
        if self.pager is None:
            return
        if shared_mirror is not None:
            self.pager.offload_to_shared_mirror(shared_mirror, populate=populate)
        else:
            self.pager.offload_to_host_mirror()

    def _main_cache_factory(self) -> Callable[[int], Any]:
        return (lambda n: VmmNaiveCache.create_for_bagel(self._naive_cache_cls, n, self.vmm)) if self.vmm is not None else (lambda n: self._naive_cache_cls(n))

    def _aux_cache_factory(self) -> Callable[[int], Any]:
        return lambda n: self._naive_cache_cls(n)

    def _new_main_ctx(self) -> dict[str, Any]:
        return {"kv_lens": [0], "ropes": [0], "past_key_values": self._main_cache_factory()(self.num_expert_layers)}

    def _new_aux_ctx(self) -> dict[str, Any]:
        return {"kv_lens": [0], "ropes": [0], "past_key_values": self._aux_cache_factory()(self.num_expert_layers)}

    def _kv_recompute_enabled(self) -> bool:
        return str(getattr(self.policy, "kv_eviction_mode", "swap")).strip().lower() == "recompute"

    def _is_policy_or_runtime_quota_constrained(self) -> bool:
        if bool(getattr(self, "_quota_constrained", False)):
            return True
        raw_q = getattr(self.policy, "gpu_memory_quota_mib", None)
        if raw_q is not None and float(raw_q) > 0.0:
            return True
        raw_f = getattr(self.policy, "gpu_memory_fraction", None)
        return raw_f is not None and float(raw_f) < 0.999

    def _eff_use_cow_cfg(self) -> bool:
        p = getattr(self, "policy", None)
        if p is None:
            return False
        v = getattr(p, "use_cow_cfg", None)
        return bool(getattr(p, "use_module3_cow_loopback", False) if v is None else v)

    def _eff_use_gpu_loopback(self) -> bool:
        p = getattr(self, "policy", None)
        if p is None:
            return False
        v = getattr(p, "use_gpu_loopback", None)
        return bool(getattr(p, "use_module3_cow_loopback", False) if v is None else v)

    def reported_pt_free_bytes(self) -> int | None:
        if not bool(getattr(self, "_quota_constrained", False)) or not self._is_cuda_device():
            return None
        pt_cap_mib = float((getattr(self, "_memory_plan", None) or {}).get("pytorch_cap_mib") or 0.0)
        if pt_cap_mib <= 0.0:
            return None
        import torch

        return max(0, int(pt_cap_mib * MIB) - int(torch.cuda.memory_reserved(self.device)))

    def _speculative_loopback_enabled(self) -> bool:
        """Gate Innovation 3 strictly to unconstrained MorphServe `dual_path` + GPU loopback (C3 fairness)."""
        if getattr(self.policy, "routing_mode", "") != "dual_path" or not self._eff_use_gpu_loopback():
            return False
        if self._is_policy_or_runtime_quota_constrained():
            return False
        raw_env = os.environ.get("MORPHSERVE_SPECULATIVE_LOOPBACK")
        if raw_env is not None and raw_env.strip() != "":
            return raw_env.strip().lower() not in ("0", "false", "no", "off")
        return bool(getattr(self.policy, "enable_speculative_loopback", False))

    def clear_all_speculative_loopback_caches(self, exclude_ctx_ids: Iterable[str] = ()) -> int:
        """Drop all read-only speculative loopback caches (zero KV cost) before reclaiming live KV."""
        lock = getattr(self, "_ctx_lock", None)
        store = getattr(self, "_ctx_store", None)
        if lock is None or not store:
            return 0
        excl, freed_total = set(exclude_ctx_ids), 0
        with lock:
            for cid, sess in store.items():
                if cid not in excl and getattr(sess, "speculative_loopback", None) is not None:
                    freed_total += sess.clear_speculative_loopback()
                    self._spec_loopback_evictions = int(getattr(self, "_spec_loopback_evictions", 0)) + 1
        return freed_total

    def speculative_prewarm_loopback(
        self,
        ctx_id: str,
        *,
        abort_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Innovation 3: Think-time read-only speculative VAE/ViT feature prewarm (100% bit-exact, zero KV mutation)."""
        if not self._speculative_loopback_enabled():
            return {"status": "disabled"}

        def _aborted() -> bool:
            if abort_check is not None and abort_check():
                self._spec_loopback_aborts += 1
                return True
            return False

        if _aborted():
            return {"status": "aborted"}

        with self._ctx_lock:
            session = self._ctx_store.get(ctx_id)
        if session is None or session.main_ctx is None or session.is_swapped or session.is_dropped_for_recompute or session.last_img_u8 is None:
            return {"status": "not_eligible"}

        img_u8 = session.last_img_u8
        rope0 = int(session.main_ctx["ropes"][0]) if session.main_ctx.get("ropes") else 0
        existing = session.speculative_loopback
        if existing is not None and existing.matches_vae(img_u8, rope0) and existing.matches_vit(img_u8):
            return {"status": "already_warm"}

        import torch
        import torch.nn.functional as F

        if not torch.is_tensor(img_u8):
            return {"status": "not_tensor"}

        dev_type = getattr(self.device, "type", "cuda")
        is_cuda = self._is_cuda_device()
        min_headroom_mib = int(os.environ.get("MORPHSERVE_SPEC_LOOPBACK_MIN_HEADROOM_MIB", "2048"))
        if is_cuda and min_headroom_mib > 0:
            avail_b = int(self.available_kv_bytes(for_dit=True))
            if avail_b < min_headroom_mib * MIB:
                return {"status": "skipped_low_headroom", "avail_mib": round(avail_b / float(MIB), 1)}
        if _aborted():
            return {"status": "aborted"}

        ac_enabled = dev_type != "cpu"
        img_dev = img_u8.to(self.device) if img_u8.device != self.device else img_u8
        to_dev = lambda d: {k: (v.to(self.device) if (torch.is_tensor(v) and v.device != self.device) else v) for k, v in d.items()}
        try:
            with torch.inference_mode():
                skip_vae_scoped = bool(
                    self.pager is not None
                    and self._should_scope_vae_fn is not None
                    and self._should_scope_vae_fn(False)
                )
                vi_base: dict[str, Any] | None = None
                vae_n_tok = 0
                vae_latent = None
                if not skip_vae_scoped:
                    vi_base, _, _ = prepare_vae_images_gpu(self.pipeline.bagel, [img_dev], [0], [0], self.pipeline.new_token_ids)
                    vi_base = to_dev(vi_base)
                    vae_n_tok = int(vi_base["packed_seqlens"][0].item())
                    if _aborted():
                        return {"status": "aborted"}

                    vae_mod = getattr(self.pipeline, "vae", None)
                    if vae_mod is not None and callable(getattr(vae_mod, "encode", None)):
                        vae_seed = 10007 + rope0
                        fork_devices = [self.device] if is_cuda else []
                        with torch.random.fork_rng(devices=fork_devices):
                            torch.manual_seed(vae_seed)
                            if is_cuda:
                                torch.cuda.manual_seed(vae_seed)
                            try:
                                with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                                    vae_latent = vae_mod.encode(vi_base["padded_images"])
                            except Exception:
                                vae_latent = None
                    if _aborted():
                        return {"status": "aborted"}

                vti_base, _, _ = prepare_vit_images_gpu(self.pipeline.bagel, self.pipeline.image_processor, [img_dev], [0], [0], self.pipeline.new_token_ids)
                vti_base = to_dev(vti_base)
                vit_n_tok = int(vti_base["packed_seqlens"][0].item())
                if _aborted():
                    return {"status": "aborted"}

                vit_features = None
                vit_mod = getattr(self.pipeline.bagel, "vit_model", None)
                if vit_mod is not None and callable(vit_mod):
                    vit_lens = vti_base["vit_token_seqlens"]
                    cu_seqlens = F.pad(torch.cumsum(vit_lens, dim=0), (1, 0)).to(torch.int32)
                    max_seqlen = int(torch.max(vit_lens).item())
                    try:
                        with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                            vit_features = vit_mod(
                                packed_pixel_values=vti_base["packed_vit_tokens"],
                                packed_flattened_position_ids=vti_base["packed_vit_position_ids"],
                                cu_seqlens=cu_seqlens,
                                max_seqlen=max_seqlen,
                            )
                    except TypeError:
                        vit_features = None
                if _aborted():
                    return {"status": "aborted"}

            with self._ctx_lock:
                cur_sess = self._ctx_store.get(ctx_id)
                if cur_sess is not session or cur_sess.main_ctx is None or cur_sess.is_swapped or cur_sess.is_dropped_for_recompute or cur_sess.last_img_u8 is not img_u8:
                    return {"status": "stale"}
                cur_sess.speculative_loopback = SpeculativeLoopbackCache(
                    img_obj_id=id(img_u8), img_shape=tuple(int(d) for d in img_u8.shape), expected_rope0=rope0,
                    vae_base_input=vi_base, vae_latent=vae_latent, vae_num_tokens=vae_n_tok,
                    vit_base_input=vti_base, vit_features=vit_features, vit_num_tokens=vit_n_tok, created_s=time.perf_counter(),
                )
            self._spec_loopback_prewarms += 1
            return {
                "status": "ok", "has_vae_latent": vae_latent is not None,
                "has_vit_features": vit_features is not None, "cached_bytes": cur_sess.speculative_loopback.approx_bytes(),
            }
        except BaseException as exc:
            if is_oom_exception(exc):
                self._clear_exc_traceback(exc)
                return {"status": "skipped_oom"}
            raise

    def _sync_ctx_vmm_activity(self, cid: str, *, active: bool) -> None:
        with self._ctx_lock:
            session = self._ctx_store.get(cid)
        if session is None:
            return
        if active:
            session.mark_active()
        elif not self._kv_recompute_enabled():
            session.mark_thinking(trigger_watermark_check=False)

    def _pin_ctx_id(self, cid: str) -> None:
        with self._ctx_lock:
            prev = self._active_ctx_pins.get(cid, 0)
            self._active_ctx_pins[cid] = prev + 1
            try:
                self._sync_ctx_vmm_activity(cid, active=True)
            except BaseException:
                if prev <= 0:
                    self._active_ctx_pins.pop(cid, None)
                    try:
                        self._sync_ctx_vmm_activity(cid, active=False)
                    except Exception:
                        pass
                else:
                    self._active_ctx_pins[cid] = prev
                raise

    def _unpin_ctx_id(self, cid: str) -> None:
        with self._ctx_lock:
            rem = self._active_ctx_pins.get(cid, 1) - 1
            if rem <= 0:
                self._active_ctx_pins.pop(cid, None)
                self._sync_ctx_vmm_activity(cid, active=False)
            else:
                self._active_ctx_pins[cid] = rem
            if cid in self._ctx_store:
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

    def _clear_pending_for_ctx(self, ctx_id: str) -> None:
        for d in (self._pending_h2d_weight_ms, self._pending_vae_encode_ms, self._pending_loaded_layers, self._pending_h2d_weight_bytes):
            d.pop(ctx_id, None)

    def _clear_all_pending(self) -> None:
        for d in (self._pending_h2d_weight_ms, self._pending_vae_encode_ms, self._pending_loaded_layers, self._pending_h2d_weight_bytes):
            d.clear()

    def _flush_vmm_kv_swaps(self) -> None:
        if self.vmm is not None and callable(getattr(self.vmm, "flush_kv_swaps", None)):
            self.vmm.flush_kv_swaps()

    def available_kv_bytes(self, *, for_dit: bool = False) -> int:
        import torch

        is_cuda = self._is_cuda_device()
        raw_quota_mib = getattr(self.policy, "gpu_memory_quota_mib", None)
        raw_frac = getattr(self.policy, "gpu_memory_fraction", None)
        if self.vmm is not None:
            extra_drv_free, cap_b = 0, None
            if self.policy.allow_vmm_overflow and is_cuda:
                free_drv, total_drv = torch.cuda.mem_get_info(self.device)
                if raw_quota_mib is not None and float(raw_quota_mib) > 0.0:
                    cap_b = int(float(raw_quota_mib) * MIB)
                elif raw_frac is not None:
                    cap_b = int(total_drv * float(raw_frac))
                if cap_b is None:
                    reserve_b = min(1536 * MIB, int(total_drv) // 16) if int(total_drv) > 0 else (1536 * MIB)
                    extra_drv_free = max(0, int(free_drv) + self._cuda_unused_reserved_bytes() - reserve_b)
            vmm_avail = compute_vmm_available_kv_bytes(
                self.vmm, has_pageable_experts=(self.pager is not None), for_dit=for_dit, extra_driver_free_bytes=extra_drv_free
            )
            vmm_st = self.vmm.stats_dict()
            vmm_includes_overflow = callable(getattr(self.vmm, "kv_free_bytes", None)) or ("kv_free_bytes" in vmm_st)
            if self.policy.allow_vmm_overflow and is_cuda:
                if cap_b is not None:
                    cur_used_b = int(torch.cuda.memory_reserved(self.device)) + int(self._vmm_physical_pool_mib() * MIB)
                    extra_b = max(0, cap_b - cur_used_b - 512 * MIB)
                    if vmm_includes_overflow:
                        in_pool = int(vmm_st.get("pool_free_bytes", 0)) + (0 if for_dit else int(vmm_st.get("expert_unpinned_bytes", 0)))
                        return min(vmm_avail, in_pool + extra_b)
                    return vmm_avail + extra_b
                if not vmm_includes_overflow:
                    return vmm_avail + extra_drv_free
            return vmm_avail

        if not is_cuda:
            return max(0, 16 * GIB - sum(s.logical_bytes() for s in self._ctx_store.values() if not s.is_swapped))
        free_drv, total_drv = torch.cuda.mem_get_info(self.device)
        if raw_quota_mib is not None and float(raw_quota_mib) > 0.0:
            res_b = int(bagel_quota_cuda_reserve_mib(int(getattr(self.policy, "num_gpus", 1)), use_tripool_vmm=False) * MIB)
            return max(0, int(float(raw_quota_mib) * MIB) - int(torch.cuda.memory_allocated(self.device)) - res_b)
        if raw_frac is not None:
            return max(0, int(total_drv * float(raw_frac)) - int(torch.cuda.memory_allocated(self.device)) - 512 * MIB)
        return max(0, int(free_drv) + self._cuda_unused_reserved_bytes() - 1024 * MIB)

    def reported_kv_free_bytes(self) -> int:
        """Return true DiT-usable HBM headroom for `DualPathMorphRouter` and `MemorySlackGpuLock`."""
        import torch

        if (
            self.vmm is not None
            and self.pager is not None
            and getattr(self.policy, "gpu_memory_fraction", None) is None
            and getattr(self.policy, "gpu_memory_quota_mib", None) is None
        ):
            if not self._is_cuda_device():
                return self.available_kv_bytes(for_dit=True)
            st = self.vmm.stats_dict()
            kv_mapped = int(st.get("kv_mapped_pages_current", 0)) * int(st.get("min_granularity_bytes", 2 * MIB))
            transient_b = int(st.get("transient_mapped_handles_current", 0)) * int(st.get("super_handle_bytes", 64 * MIB))
            dit_exp = int(getattr(self.pager, "total_mirror_bytes", 0)) or (
                int(getattr(self.pager, "num_layers", 0)) * int(getattr(self.pager, "layer_stride_bytes", 0))
            )
            free_drv, _ = torch.cuda.mem_get_info(self.device)
            return max(0, (int(st.get("pool_total_bytes", 0)) - kv_mapped - transient_b - dit_exp) + int(free_drv) + self._cuda_unused_reserved_bytes() - 1024 * MIB)
        return self.available_kv_bytes()

    def _auto_idle_kv_swap_enabled(self) -> bool:
        val = getattr(self.policy, "use_idle_kv_swap", None)
        return bool(val) if val is not None else bool(self.pager is not None or getattr(self.policy, "kv_vmm_only", False))

    def _is_strict_vmm_quota_mode(self) -> bool:
        if self.vmm is None:
            return False
        pol = getattr(self, "policy", None)
        return bool(
            (not bool(getattr(pol, "allow_vmm_overflow", True)))
            or bool(getattr(self, "_quota_constrained", False))
            or (not bool(getattr(self.vmm, "allow_overflow", True)))
        )

    def _missing_expert_handles(self, vmm_st: dict[str, Any], super_b: int) -> int:
        if self.pager is None or "expert_mapped_handles_current" not in vmm_st:
            return 0
        num_layers = int(getattr(self.pager, "num_layers", 0) or 0)
        stride_b = int(getattr(self.pager, "layer_stride_bytes", 0) or 0)
        if num_layers > 0 and stride_b > 0:
            full_h = num_layers * ((stride_b + super_b - 1) // super_b)
        else:
            dit_full = int(getattr(self.pager, "total_mirror_bytes", 0) or 0)
            full_h = (dit_full + super_b - 1) // super_b if dit_full > 0 else 0
        return max(0, full_h - int(vmm_st["expert_mapped_handles_current"])) if full_h > 0 else 0

    def _estimate_preempt_ar_vmm_demand_bytes(self, ar_msg: dict[str, Any]) -> int:
        """Conservative VMM Arena-1 byte demand for admitting an incoming AR command mid-DiT."""
        ar_cid = str(ar_msg.get("ctx_id", ""))
        with self._ctx_lock:
            ar_sess = self._ctx_store.get(ar_cid)

        restore_b = 0
        if ar_sess is not None and (ar_sess.is_swapped or ar_sess.is_dropped_for_recompute):
            exact_b: int | None = None
            pkv = ar_sess.main_pkv
            rids = getattr(pkv, "_region_ids", None) if (ar_sess.is_swapped and pkv is not None) else None
            if (
                self.vmm is not None
                and isinstance(rids, dict)
                and rids
                and callable(getattr(self.vmm, "kv_region_is_swapped", None))
                and callable(getattr(self.vmm, "kv_region_swapped_bytes", None))
            ):
                min_gran = max(1, int((self.vmm.stats_dict() if callable(getattr(self.vmm, "stats_dict", None)) else {}).get("min_granularity_bytes", 2 * MIB)))
                tot_exact = sum(
                    max(min_gran, ((max(0, int(self.vmm.kv_region_swapped_bytes(rid))) + min_gran - 1) // min_gran) * min_gran)
                    for rid in set(rids.values())
                    if self.vmm.kv_region_is_swapped(rid)
                )
                if tot_exact > 0:
                    exact_b = tot_exact
            if exact_b is not None:
                restore_b = exact_b
            else:
                raw_b = max(0, int(ar_sess.logical_bytes()))
                if raw_b > 0:
                    restore_b = 56 * MIB if raw_b <= 56 * MIB else ((raw_b + 112 * MIB - 1) // (112 * MIB)) * (112 * MIB)

        raw_imgs = ar_msg.get("image_paths")
        n_explicit = (1 if raw_imgs else 0) if isinstance(raw_imgs, str) else len(raw_imgs or ())
        n_pending = len(ar_sess.pending_vae_only_paths) if (ar_sess is not None and bool(ar_msg.get("prepare_for_dit", False))) else 0
        n_imgs = n_explicit + (1 if ar_msg.get("use_prev_image") else 0) + n_pending
        return restore_b + (max(672 * MIB, n_imgs * 336 * MIB) if n_imgs > 0 else 0) + 112 * MIB

    def _available_mid_dit_vmm_bytes(self, *, enclosing_ctx_id: str, ar_ctx_id: str) -> int:
        if self.vmm is None:
            return 0
        st = self.vmm.stats_dict()
        if "kv_dit_headroom_bytes" in st:
            free_vmm_b = max(0, int(st["kv_dit_headroom_bytes"]))
        elif "fine_pool_free_pages" in st:
            min_gran = max(1, int(st.get("min_granularity_bytes", 2 * MIB)))
            super_b = max(1, int(st.get("super_handle_bytes", int(self.policy.super_handle_mib) * MIB)))
            free_vmm_b = max(0, int(st.get("fine_pool_free_pages", 0))) * min_gran + max(0, int(st.get("super_pool_free_handles", 0)) - self._missing_expert_handles(st, super_b)) * super_b
        else:
            free_vmm_b = max(0, int(st.get("pool_free_bytes", 0)))

        reclaimable_b = 0
        auto_swap = self._auto_idle_kv_swap_enabled()
        if auto_swap or (not self._kv_recompute_enabled()):
            with self._ctx_lock:
                excluded = {enclosing_ctx_id, ar_ctx_id} | {cid for cid, cnt in self._active_ctx_pins.items() if cnt > 0}
                for cid, sess in self._ctx_store.items():
                    if cid in excluded or cid.startswith("__warm_") or not sess.has_live_main_kv():
                        continue
                    pkv = sess.main_pkv
                    if pkv is None or not (isinstance(pkv, VmmNaiveCache) or bool(getattr(pkv, "uses_vmm_backing", False))):
                        continue
                    if bool(getattr(pkv, "is_pinned_active", False)) or ((not auto_swap) and (not bool(getattr(pkv, "is_thinking", False)))):
                        continue
                    mv = getattr(pkv, "mapped_bytes", None)
                    sess_b = int(mv()) if callable(mv) else (int(mv) if isinstance(mv, (int, float)) else int(sess.logical_bytes()))
                    reclaimable_b += max(0, sess_b)
        return free_vmm_b + reclaimable_b

    def _has_mid_dit_vmm_headroom_for_ar(self, ar_msg: dict[str, Any], *, enclosing_ctx_id: str) -> bool:
        if not self._is_strict_vmm_quota_mode():
            return True
        if self._available_mid_dit_vmm_bytes(enclosing_ctx_id=enclosing_ctx_id, ar_ctx_id=str(ar_msg.get("ctx_id", ""))) < self._estimate_preempt_ar_vmm_demand_bytes(ar_msg):
            return False
        if bool(getattr(self, "_quota_constrained", False)) and self._is_cuda_device():
            pt_free_b = self.reported_pt_free_bytes()
            if pt_free_b is not None:
                has_img = bool(ar_msg.get("image_paths") or ar_msg.get("use_prev_image"))
                req_pt_b = (768 if has_img else 384) * MIB
                if pt_free_b < req_pt_b:
                    return False
        return True

    def _release_naive_hold(self, ctx_id: str | None = None, *, force: bool = False) -> None:
        if ctx_id is not None:
            self._naive_offload_held_ctx_ids.discard(ctx_id)
        if force:
            self._naive_offload_held_ctx_ids.clear()
        if self.naive_offloader is not None and (force or not self._naive_offload_held_ctx_ids) and bool(getattr(self.naive_offloader, "_resident_on_gpu", False)):
            self._update_hwm()
            self.naive_offloader.drop_from_gpu(force=force)

    def set_release_drain_cb(self, cb: Callable[[], int] | None) -> None:
        self._release_drain_cb = cb

    def _drain_pending_releases(self) -> int:
        cb = getattr(self, "_release_drain_cb", None)
        if not callable(cb):
            return 0
        try:
            return int(cb() or 0)
        except Exception:
            return 0

    def _quota_defrag_pytorch(
        self,
        *,
        unused_thresh_bytes: int = 256 * MIB,
        cap_headroom_bytes: int = 1280 * MIB,
    ) -> bool:
        """Defragment PyTorch's caching allocator under explicit memory quota (never gated on `free_drv`)."""
        if not bool(getattr(self, "_quota_constrained", False)) or not self._is_cuda_device():
            return False
        import torch

        res_b = int(torch.cuda.memory_reserved(self.device))
        alloc_b = int(torch.cuda.memory_allocated(self.device))
        unused_b = max(0, res_b - alloc_b)
        min_floor = min(256 * MIB, max(0, int(unused_thresh_bytes)))
        if unused_b < min_floor:
            return False
        pt_cap_mib = float((getattr(self, "_memory_plan", None) or {}).get("pytorch_cap_mib") or 0.0)
        pt_cap_b = int(pt_cap_mib * MIB) if pt_cap_mib > 0.0 else 0
        low_cap_headroom = pt_cap_b > 0 and (
            (pt_cap_b - alloc_b) < int(cap_headroom_bytes)
            or (pt_cap_b - res_b) < int(cap_headroom_bytes)
        )
        if unused_b >= int(unused_thresh_bytes) or low_cap_headroom:
            self._update_hwm()
            torch.cuda.empty_cache()
            return True
        return False

    def evict_idle_kv_to_host(
        self,
        target_free_bytes: int,
        exclude_ctx_ids: Iterable[str] = (),
        *,
        for_dit: bool = False,
        reclaim_delta_bytes: int | None = None,
    ) -> int:
        """Evict LRU unpinned think-time sessions' KV to Host Pinned DRAM until headroom or `reclaim_delta_bytes` is met."""
        freed_from_releases = 0
        if callable(getattr(self, "_release_drain_cb", None)):
            avail_before_rel = self.available_kv_bytes(for_dit=for_dit)
            if self._drain_pending_releases() > 0:
                freed_from_releases = max(0, self.available_kv_bytes(for_dit=for_dit) - avail_before_rel)
        spec_freed = 0
        if not (
            (reclaim_delta_bytes is not None and freed_from_releases >= int(reclaim_delta_bytes))
            or (reclaim_delta_bytes is None and freed_from_releases > 0 and self.available_kv_bytes(for_dit=for_dit) >= int(target_free_bytes))
        ):
            spec_freed = int(self.clear_all_speculative_loopback_caches(exclude_ctx_ids=exclude_ctx_ids))
        with self._ctx_lock:
            excluded = set(exclude_ctx_ids) | {cid for cid, cnt in self._active_ctx_pins.items() if cnt > 0}
            candidates = sorted(
                (
                    (self._ctx_last_used_s.get(cid, 0.0), cid, session)
                    for cid, session in self._ctx_store.items()
                    if cid not in excluded and not cid.startswith("__warm_") and session.has_live_main_kv()
                ),
                key=lambda item: item[0],
            )
            evicted_total, use_recompute = freed_from_releases + spec_freed, self._kv_recompute_enabled()
            for _, cid, session in candidates:
                if (reclaim_delta_bytes is not None and evicted_total >= int(reclaim_delta_bytes)) or (
                    reclaim_delta_bytes is None and self.available_kv_bytes(for_dit=for_dit) >= int(target_free_bytes)
                ):
                    break
                if self._active_ctx_pins.get(cid, 0) > 0 or self._ctx_store.get(cid) is not session:
                    continue
                if use_recompute:
                    reclaimed = session.drop_for_recompute(device=self.device)
                    evicted_total += reclaimed
                    if reclaimed > 0:
                        self._kv_recompute_evictions += 1
                else:
                    reclaimed, used_bundle = session.swap_out(vmm=self.vmm, use_cow=self._eff_use_cow_cfg())
                    evicted_total += reclaimed
                    if used_bundle:
                        self._kv_host_swap_outs += 1
                        self._kv_host_pinned_bytes += reclaimed
        if evicted_total > 0 and self.vmm is None:
            import torch

            if torch.cuda.is_available():
                self._update_hwm()
                torch.cuda.empty_cache()
        return evicted_total

    def _resolve_vae_batch_size(self, cmd: dict[str, Any] | None = None) -> int:
        raw = (cmd or {}).get("vae_batch_size")
        if raw is None:
            raw = getattr(self, "_default_vae_batch_size", None)
        if raw is None:
            raw = os.environ.get("MORPHSERVE_VAE_BATCH_SIZE", "1")
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            return 1

    def _release_vmm_overflow_to_driver(self, target_bytes: int = 0) -> int:
        if bool(getattr(self, "_suppress_oom_overflow_trim", False)):
            return 0
        return super()._release_vmm_overflow_to_driver(target_bytes)

    def _reclaim_for_oom(self, exclude_ctx_ids: Iterable[str] = (), *, exc: BaseException | None = None) -> bool:
        spec_freed = self.clear_all_speculative_loopback_caches(exclude_ctx_ids=exclude_ctx_ids)
        is_vmm_oom = isinstance(exc, VmmOutOfMemoryError)
        prev_sup = bool(getattr(self, "_suppress_oom_overflow_trim", False))
        if is_vmm_oom:
            self._suppress_oom_overflow_trim = True
        try:
            reclaimed = self._reclaim_cuda_and_vmm_for_oom(
                exclude_ctx_ids,
                exc=exc,
                allow_kv_swap=self._auto_idle_kv_swap_enabled(),
                overflow_trim_bytes=(0 if is_vmm_oom else 2048 * MIB),
            )
        finally:
            self._suppress_oom_overflow_trim = prev_sup
        return bool(spec_freed > 0 or reclaimed)

    def _ensure_expert_reload_vmm_headroom(
        self,
        *,
        exclude_ctx_ids: Iterable[str] = (),
        wait_for_pins_s: float = 0.0,
    ) -> int:
        """Reclaim & coalesce enough 64 MiB super-slots before `prefetch_all=True` under strict VMM quota (`allow_overflow=0`).

        Prevents `TriPool super-handle pool exhausted (allow_overflow=0)` when evicted expert layers (e.g., layer 27)
        cannot be reloaded because free fine pages are fragmented below `sub_pages` (32 x 2 MiB) or resident idle KV
        is temporarily pinned by an overlapping Path-A NCCL stream send on the worker XFER thread.
        """
        if self.vmm is None or self.pager is None:
            return 0
        st = self.vmm.stats_dict()
        super_b = max(1, int(st.get("super_handle_bytes", int(self.policy.super_handle_mib) * MIB)))
        missing_exp = self._missing_expert_handles(st, super_b)
        if missing_exp <= 0:
            return 0
        min_gran = max(1, int(st.get("min_granularity_bytes", 2 * MIB)))
        sub_pages = max(1, super_b // min_gran)
        allow_ovf = bool(getattr(self.vmm, "allow_overflow", getattr(self.policy, "allow_vmm_overflow", True)))
        max_p_b = int(getattr(self.vmm, "max_pool_bytes", 0) or 0)

        def _usable_slots(cur_st: dict[str, Any]) -> int:
            if "super_pool_free_handles" in cur_st and "fine_pool_free_pages" in cur_st:
                slots = int(cur_st.get("super_pool_free_handles", 0)) + int(cur_st.get("fine_pool_free_pages", 0)) // sub_pages
            else:
                slots = int(cur_st.get("pool_free_bytes", 0)) // super_b
            if allow_ovf and max_p_b > 0:
                slots += max(0, max_p_b - int(cur_st.get("pool_total_bytes", 0))) // super_b
            elif allow_ovf:
                slots += missing_exp
            return slots

        def _try_coalesce(cur_st: dict[str, Any], cur_missing: int) -> int:
            if cur_missing <= 0 or int(cur_st.get("super_pool_free_handles", 0)) >= cur_missing:
                return 0
            coal_fn = getattr(self.vmm, "coalesce_fine_to_super", None)
            if not callable(coal_fn):
                return 0
            need_more = max(1, cur_missing - int(cur_st.get("super_pool_free_handles", 0)))
            return int(coal_fn(need_more) or 0)

        reclaimed_total = 0
        excl_set = set(exclude_ctx_ids)
        deadline_s = time.perf_counter() + max(0.0, float(wait_for_pins_s))
        first_pass = True
        while True:
            with self._ctx_lock:
                pinned_before = any(cnt > 0 and cid not in excl_set for cid, cnt in self._active_ctx_pins.items())
            if self._drain_pending_releases() > 0:
                reclaimed_total += 1
            self._flush_vmm_kv_swaps()
            st = self.vmm.stats_dict()
            missing_exp = self._missing_expert_handles(st, super_b)
            if missing_exp <= 0:
                break
            if _usable_slots(st) >= missing_exp:
                if _try_coalesce(st, missing_exp) > 0:
                    reclaimed_total += 1
                break
            free_super = int(st.get("super_pool_free_handles", 0))
            free_fine = int(st.get("fine_pool_free_pages", 0))
            need_slots = max(1, missing_exp - free_super)
            need_fine_pages = max(0, need_slots * sub_pages - free_fine)
            deficit_b = max(super_b, need_fine_pages * min_gran)
            if self._auto_idle_kv_swap_enabled() or (not self._kv_recompute_enabled()):
                ev_b = int(
                    self.evict_idle_kv_to_host(
                        self.available_kv_bytes(for_dit=True) + deficit_b,
                        exclude_ctx_ids=excl_set,
                        for_dit=True,
                        reclaim_delta_bytes=deficit_b,
                    )
                )
                if ev_b > 0:
                    reclaimed_total += ev_b
                    self._flush_vmm_kv_swaps()
                    st = self.vmm.stats_dict()
            cur_missing = self._missing_expert_handles(st, super_b)
            if _try_coalesce(st, cur_missing) > 0:
                reclaimed_total += 1
                st = self.vmm.stats_dict()
                cur_missing = self._missing_expert_handles(st, super_b)
            if cur_missing <= 0 or _usable_slots(st) >= cur_missing:
                break
            if first_pass:
                first_pass = False
                gc.collect()
                if self._drain_pending_releases() > 0:
                    reclaimed_total += 1
                self._flush_vmm_kv_swaps()
                st = self.vmm.stats_dict()
                cur_missing = self._missing_expert_handles(st, super_b)
                if cur_missing <= 0 or _usable_slots(st) >= cur_missing:
                    if _try_coalesce(st, cur_missing) > 0:
                        reclaimed_total += 1
                    break
            now_s = time.perf_counter()
            with self._ctx_lock:
                other_pinned = any(cnt > 0 and cid not in excl_set for cid, cnt in self._active_ctx_pins.items())
            if pinned_before and not other_pinned:
                # An overlapping XFER pin dropped during eviction or gc.collect(); retry eviction immediately!
                continue
            if now_s >= deadline_s:
                break
            if not other_pinned and not callable(getattr(self, "_release_drain_cb", None)):
                break
            time.sleep(min(0.01, max(0.001, deadline_s - now_s)))
        return reclaimed_total

    def _try_enable_fast_ar(self, pkv: Any, reserve_tokens: int, *, exclude_ctx_ids: Iterable[str] = (), raise_on_vmm_oom: bool = False) -> None:
        if not callable(getattr(pkv, "set_fast_ar_mode", None)):
            return
        try:
            pkv.set_fast_ar_mode(True, reserve_tokens=int(reserve_tokens))
        except BaseException as exc:
            if not is_oom_exception(exc):
                raise
            self._reclaim_for_oom(exclude_ctx_ids=exclude_ctx_ids, exc=exc)
            try:
                pkv.set_fast_ar_mode(True, reserve_tokens=int(reserve_tokens))
            except BaseException as exc2:
                if not is_oom_exception(exc2):
                    raise
                pkv.set_fast_ar_mode(False)
                if raise_on_vmm_oom and isinstance(exc2, VmmOutOfMemoryError):
                    raise

    def _ensure_scoped_vae_vmm_headroom(self, vae_need_bytes: int, *, is_decode: bool, exclude_ctx_ids: Iterable[str] = ()) -> int:
        """Proactively swap only the exact `super_handle_mib`-aligned idle-KV deficit before Scoped VAE."""
        if (
            self.vmm is None
            or self.pager is None
            or (not self.policy.use_scoped_vae)
            or (not self._auto_idle_kv_swap_enabled())
            or (self._should_scope_vae_fn is not None and not bool(self._should_scope_vae_fn(bool(is_decode))))
        ):
            return 0
        st = self.vmm.stats_dict()
        super_b = max(1, int(st.get("super_handle_bytes", int(self.policy.super_handle_mib) * MIB)))
        min_gran = max(1, int(st.get("min_granularity_bytes", 2 * MIB)))
        max_p_b = int(getattr(self.vmm, "max_pool_bytes", 0) or 0)
        allow_ovf = bool(getattr(self.vmm, "allow_overflow", getattr(self.policy, "allow_vmm_overflow", True)))
        drv_cap_b = getattr(self, "_scoped_vae_growth_cap_bytes", None)
        if allow_ovf and max_p_b > 0:
            grow_b = max(0, max_p_b - int(st.get("pool_total_bytes", 0)))
            if drv_cap_b is not None:
                grow_b = min(grow_b, max(0, int(drv_cap_b)))
        elif allow_ovf and drv_cap_b is not None:
            grow_b = max(0, int(drv_cap_b))
        else:
            grow_b = 0
        missing_exp = self._missing_expert_handles(st, super_b)
        if "super_pool_free_handles" in st and "fine_pool_free_pages" in st:
            free_slots = int(st.get("super_pool_free_handles", 0)) + int(st.get("fine_pool_free_pages", 0)) // max(1, super_b // min_gran)
        else:
            free_slots = int(st.get("pool_free_bytes", 0)) // super_b
        usable_free_b = max(0, free_slots + (grow_b // super_b) - missing_exp) * super_b
        need_b = ((max(0, int(vae_need_bytes)) + super_b - 1) // super_b) * super_b
        if usable_free_b >= need_b:
            return 0
        deficit_b = need_b - usable_free_b
        reclaimed = int(self.evict_idle_kv_to_host(self.available_kv_bytes(for_dit=True) + deficit_b, exclude_ctx_ids=exclude_ctx_ids, for_dit=True, reclaim_delta_bytes=deficit_b))
        self._flush_vmm_kv_swaps()
        return reclaimed

    def _ensure_cuda_driver_headroom_for_dit(self, needed_driver_bytes: int, *, exclude_ctx_ids: Iterable[str] = ()) -> int:
        """Ensure PyTorch + CUDA driver have real headroom before DiT/VAE/NCCL spikes without thrashing warm VMM pools."""
        import torch

        if self.vmm is None or not self._is_cuda_device():
            return 0
        needed, min_raw_drv, deadband = int(needed_driver_bytes), 256 * MIB, 256 * MIB
        free_drv = int(torch.cuda.mem_get_info(self.device)[0])
        unused_pt = self._cuda_unused_reserved_bytes()
        eff_free = free_drv + unused_pt
        if eff_free >= needed and free_drv >= min_raw_drv:
            return 0

        # Do NOT call `torch.cuda.empty_cache()` before checking VMM overflow release: dumping PyTorch's
        # warm 4-5 GiB VAE allocator cache into the driver before DiT causes Arena-1 KV to absorb it via
        # thousands of 2 MiB `cuMemCreate`s only to dump it back before the next 1024px VAE decode.
        trimmed = 0
        deficit = max(max(0, needed - eff_free), max(0, min_raw_drv - free_drv))
        if deficit >= deadband or free_drv < min_raw_drv:
            trimmed += self._release_vmm_overflow_to_driver(max(deficit, deadband))
            free_drv = int(torch.cuda.mem_get_info(self.device)[0])
            unused_pt = self._cuda_unused_reserved_bytes()
            eff_free = free_drv + unused_pt
        if (eff_free < needed or free_drv < min_raw_drv) and self._auto_idle_kv_swap_enabled():
            vmm_excess = max(0, int(self.vmm.stats_dict().get("pool_total_bytes", 0)) - int(round(float(self._vmm_initial_pool_mib) * MIB)))
            if vmm_excess > 0:
                rem_def = min(max(max(0, needed - eff_free), max(0, min_raw_drv - free_drv)), vmm_excess)
                if rem_def >= deadband or free_drv < min_raw_drv:
                    if self.evict_idle_kv_to_host(self.available_kv_bytes(for_dit=True) + rem_def, exclude_ctx_ids=exclude_ctx_ids, for_dit=True, reclaim_delta_bytes=rem_def) > 0:
                        self._flush_vmm_kv_swaps()
                        trimmed += self._release_vmm_overflow_to_driver(rem_def)
                        free_drv = int(torch.cuda.mem_get_info(self.device)[0])
                        unused_pt = self._cuda_unused_reserved_bytes()
                        eff_free = free_drv + unused_pt
        if (free_drv < min_raw_drv or eff_free < needed) and unused_pt >= 256 * MIB:
            self._update_hwm()
            torch.cuda.empty_cache()
        return trimmed

    def reclaim_driver_headroom(self, needed_bytes: int, exclude_ctx_ids: Iterable[str] = ()) -> int:
        import torch

        needed = max(0, int(needed_bytes))
        if needed <= 0 or not self._is_cuda_device():
            return 0
        reclaimed = 0
        if self.vmm is not None:
            reclaimed += self._ensure_cuda_driver_headroom_for_dit(needed, exclude_ctx_ids=exclude_ctx_ids)
        elif self._auto_idle_kv_swap_enabled():
            free_drv = int(torch.cuda.mem_get_info(self.device)[0])
            eff = free_drv + self._cuda_unused_reserved_bytes()
            if eff < needed:
                reclaimed += self.evict_idle_kv_to_host(max(needed, self.available_kv_bytes(for_dit=False) + (needed - eff)), exclude_ctx_ids=exclude_ctx_ids, for_dit=False)
        if int(torch.cuda.mem_get_info(self.device)[0]) < needed:
            self._update_hwm()
            torch.cuda.empty_cache()
        return reclaimed

    def _recompute_session_kv(self, ctx_id: str, session: BagelSessionContext) -> None:
        """Re-execute saved multi-turn text/image prefill history on GPU to rebuild dropped KV cache atomically."""
        import torch

        is_cuda = self._is_cuda_device()
        if is_cuda:
            torch.cuda.set_device(self.device)
            torch.cuda.synchronize(self.device)
        t_rec0 = time.perf_counter()

        events, cfg_snap, use_cow = list(session.replay_events), session._dropped_cfg_snapshot, self._eff_use_cow_cfg()
        split_idx = int(cfg_snap.get("split_idx", -1)) if isinstance(cfg_snap, dict) else -1
        dit_prompt = cfg_snap.get("prompt") if isinstance(cfg_snap, dict) else None
        orig = (session.main_ctx, session.cfg_text_ctx, session.cfg_img_ctx, session.cfg_text_prefix_len, session.is_dropped_for_recompute, session._recompute_dropped_bytes, session._dropped_cfg_snapshot)

        new_main = self._new_main_ctx()
        try:
            session.main_ctx, session.cfg_text_ctx, session.cfg_img_ctx, session.cfg_text_prefix_len = new_main, None, None, 0
            if self._active_ctx_pins.get(ctx_id, 0) > 0:
                self._sync_ctx_vmm_activity(ctx_id, active=True)

            has_cfg_hist = False
            for idx, ev in enumerate(events):
                if cfg_snap is not None and 0 <= split_idx == idx:
                    has_cfg_hist = session.fork_cfg_text(self._aux_cache_factory(), use_cow=use_cow) > 0
                kind = str(ev.get("kind", ""))
                if kind == "text" and ev.get("text"):
                    self._update_text_ctx(new_main, str(ev["text"]))
                elif kind in ("image_path", "image_cpu_u8", "image_pil"):
                    img = (
                        self._load_pil(str(ev["path"]))
                        if kind == "image_path"
                        else (ev["tensor"].to(self.device) if (kind == "image_cpu_u8" and torch.is_tensor(ev.get("tensor")) and ev["tensor"].device != self.device) else ev.get("tensor" if kind == "image_cpu_u8" else "pil"))
                    )
                    if img is not None:
                        self._update_image_ctx(new_main, img, update_vae=bool(ev.get("update_vae", False)), update_vit=bool(ev.get("update_vit", True)))

            if cfg_snap is not None:
                session.rebind_cow_branches(use_cow=use_cow)
                if (not has_cfg_hist) and session.main_seq_len() > 0:
                    session.fork_cfg_img_from_main(self._aux_cache_factory(), use_cow=use_cow)
                elif dit_prompt:
                    cfg_img_ctx = self._new_aux_ctx()
                    self._update_text_ctx(cfg_img_ctx, str(dit_prompt))
                    session.cfg_img_ctx = cfg_img_ctx
            if session.last_img_u8 is not None and torch.is_tensor(session.last_img_u8) and session.last_img_u8.device != self.device:
                session.last_img_u8 = session.last_img_u8.to(self.device)
        except BaseException:
            session.drop_cfg_branches()
            _close_ctx_vmm_if_any(new_main)
            (session.main_ctx, session.cfg_text_ctx, session.cfg_img_ctx, session.cfg_text_prefix_len, session.is_dropped_for_recompute, session._recompute_dropped_bytes, session._dropped_cfg_snapshot) = orig
            raise

        session.is_dropped_for_recompute, session._recompute_dropped_bytes, session._dropped_cfg_snapshot = False, 0, None
        if is_cuda:
            torch.cuda.synchronize(self.device)
        self._kv_recompute_restores += 1
        self._kv_recompute_total_ms += (time.perf_counter() - t_rec0) * 1000.0

    def ensure_ctx_resident(self, ctx_id: str) -> int:
        with self._pinned_ctx(ctx_id):
            return self._ensure_ctx_resident(ctx_id).logical_bytes() if ctx_id in self._ctx_store else 0

    def _ensure_ctx_resident(self, ctx_id: str, extra_needed_bytes: int = 0) -> BagelSessionContext:
        session = self._ctx_store[ctx_id]
        allow_auto_swap = self._auto_idle_kv_swap_enabled()
        if session.is_dropped_for_recompute:
            req_b = session.logical_bytes() + int(extra_needed_bytes) + 256 * MIB
            if allow_auto_swap and self.available_kv_bytes() < req_b:
                self.evict_idle_kv_to_host(req_b, exclude_ctx_ids=(ctx_id,))
            try:
                self._recompute_session_kv(ctx_id, session)
            except BaseException as exc:
                if is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=(ctx_id,), exc=exc):
                    self._recompute_session_kv(ctx_id, session)
                else:
                    raise
            return session
        if session.is_swapped:
            if allow_auto_swap:
                if self.vmm is None or self._quota_constrained:
                    req_b = session.logical_bytes() + int(extra_needed_bytes) + 256 * MIB
                    if self.available_kv_bytes() < req_b:
                        self.evict_idle_kv_to_host(req_b, exclude_ctx_ids=(ctx_id,))
                elif session._swapped_host_bundle is not None:
                    need_b, avail_dit = int(session.logical_bytes()), self.available_kv_bytes(for_dit=True)
                    if need_b > 0 and avail_dit < need_b:
                        self.evict_idle_kv_to_host(need_b, exclude_ctx_ids=(ctx_id,), for_dit=True, reclaim_delta_bytes=need_b - avail_dit)
            restore_kw = dict(device=self.device, main_cache_factory=self._main_cache_factory(), aux_cache_factory=self._aux_cache_factory(), use_cow_rebind=self._eff_use_cow_cfg(), vmm=self.vmm)
            try:
                restored_b, from_bundle = session.ensure_resident(**restore_kw)
            except BaseException as exc:
                if is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=(ctx_id,), exc=exc):
                    restored_b, from_bundle = session.ensure_resident(**restore_kw)
                else:
                    raise
            if from_bundle:
                self._kv_host_pinned_bytes = max(0, self._kv_host_pinned_bytes - restored_b)
                self._kv_host_swap_ins += 1
            if self._active_ctx_pins.get(ctx_id, 0) > 0:
                self._sync_ctx_vmm_activity(ctx_id, active=True)
            return session

        if allow_auto_swap and extra_needed_bytes > 0 and (self.vmm is None or self._quota_constrained):
            wm_b = int(extra_needed_bytes) + 512 * MIB
            if self.available_kv_bytes() < wm_b:
                self.evict_idle_kv_to_host(wm_b, exclude_ctx_ids=(ctx_id,))
            elif self.vmm is not None and self.pager is not None and self.available_kv_bytes(for_dit=True) < wm_b:
                self.evict_idle_kv_to_host(wm_b, exclude_ctx_ids=(ctx_id,), for_dit=True)
        return session

    def _aligned_pager_mirror_mib(self, handle_mib: int) -> int:
        if self.pager is None or int(getattr(self.pager, "total_mirror_bytes", 0)) <= 0:
            return 0
        mirror_mib = int((int(self.pager.total_mirror_bytes) + MIB - 1) // MIB)
        return ((mirror_mib + handle_mib - 1) // handle_mib) * handle_mib

    def bind_runtime_resources(self, pacer: Any | None = None) -> dict[str, Any]:
        import torch

        self.pacer = pacer
        is_cuda = self._is_cuda_device()
        if is_cuda:
            self._ensure_nvml_poller()
        gc.collect()
        if is_cuda:
            self._update_hwm()
            torch.cuda.empty_cache()

        raw_quota_mib = getattr(self.policy, "gpu_memory_quota_mib", None)
        raw_frac = getattr(self.policy, "gpu_memory_fraction", None)
        quota_mib = float(raw_quota_mib) if (raw_quota_mib is not None and float(raw_quota_mib) > 0.0) else None
        if is_cuda:
            free_drv, total_drv = torch.cuda.mem_get_info(self.device)
            total_dev_mib, base_pt_mib = float(total_drv) / MIB, float(torch.cuda.memory_allocated(self.device)) / MIB
        else:
            free_drv, total_drv, total_dev_mib, base_pt_mib = 0, 0, 40_960.0, 0.0
        if quota_mib is None and raw_frac is not None and float(raw_frac) < 0.999:
            quota_mib = total_dev_mib * float(raw_frac)
        self._quota_constrained = quota_mib is not None

        if self.policy.use_tripool_vmm:
            eff_super_mib, eff_fine_mib = int(self.policy.super_pool_mib), int(self.policy.fine_kv_pool_mib)
            eff_allow_overflow, max_pool_b = bool(self.policy.allow_vmm_overflow), 0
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
                cuda_reserve_mib = bagel_quota_cuda_reserve_mib(int(self.policy.num_gpus), use_tripool_vmm=True)
                if self.pager is not None:
                    aligned_m = self._aligned_pager_mirror_mib(handle_mib)
                    if aligned_m > 0:
                        eff_super_mib = aligned_m
                    min_pt_act = 2048.0 if int(self.policy.num_gpus) < 2 else 2560.0
                    rem_fine = max(256.0, quota_mib - base_pt_mib - min_pt_act - float(eff_super_mib) - cuda_reserve_mib)
                    eff_fine_mib = min(max(256, min(2048, eff_fine_mib)) if eff_fine_mib > 0 else 512, max(256, (int(rem_fine) // 64) * 64))
                    init_pool_mib = eff_super_mib + eff_fine_mib
                else:
                    eff_super_mib = 0
                    rem_fine = max(64.0, quota_mib - base_pt_mib - 1536.0 - cuda_reserve_mib)
                    eff_fine_mib = min(max(256, min(2048, eff_fine_mib)) if eff_fine_mib > 0 else 1024, max(64, (int(rem_fine) // 64) * 64))
                    init_pool_mib = eff_fine_mib
                pt_cap_mib = max(256.0, quota_mib - float(init_pool_mib) - cuda_reserve_mib)
                max_pool_b = int(init_pool_mib) * MIB
                if is_cuda and total_dev_mib > 0.0:
                    eff_pt_frac = min(1.0, max(0.05, pt_cap_mib / total_dev_mib))
                    torch.cuda.set_per_process_memory_fraction(eff_pt_frac, self.device)
                self._memory_plan = {
                    "quota_constrained": True, "quota_mib": round(quota_mib, 2), "super_pool_mib": int(eff_super_mib),
                    "fine_kv_pool_mib": int(eff_fine_mib), "vmm_physical_pool_mib": int(init_pool_mib),
                    "cuda_nccl_reserve_mib": round(cuda_reserve_mib, 2), "pytorch_cap_mib": round(pt_cap_mib, 2),
                    "allow_overflow": False, "prefer_kv_swap_over_expert_evict": False,
                }
            elif (self.pager is not None or bool(getattr(self.policy, "kv_vmm_only", False))) and eff_allow_overflow and is_cuda and int(total_drv) > 0:
                nccl_res = (768 + 64 * max(0, int(self.policy.num_gpus) - 8)) if (int(self.policy.num_gpus) >= 2 and str(self.policy.routing_mode) in ("dual_path", "static_nccl_fission")) else 0
                aligned_m = self._aligned_pager_mirror_mib(handle_mib)
                if aligned_m > 0:
                    eff_super_mib = min(eff_super_mib, aligned_m)
                enable_40gb_arena2_vae = (
                    ((os.environ.get("MORPHSERVE_40GB_ARENA2_VAE") or "").strip() or "0").lower() in ("1", "true", "yes")
                    and self.pager is not None
                    and bool(self.policy.use_scoped_vae)
                )
                if enable_40gb_arena2_vae:
                    pt_reserve_mib = max(2048, int(((os.environ.get("MORPHSERVE_40GB_PT_RESERVE_MIB") or "").strip() or "4608")))
                else:
                    pt_reserve_mib = (6912 if nccl_res > 0 else 7168) if self.pager is not None else 6656
                headroom_b = (nccl_res + pt_reserve_mib) * MIB
                avail_drv_b = int(free_drv) + self._cuda_unused_reserved_bytes() + unfreed_exp_b
                rem_safe = max(256, max(eff_super_mib + 256, int(max(0, avail_drv_b - headroom_b) // MIB)) - eff_super_mib)
                if self.pager is not None:
                    eff_fine_mib = min(rem_safe, min(8192, max(eff_fine_mib, max(256, (rem_safe // handle_mib) * handle_mib))))
                    init_pool_mib = eff_super_mib + eff_fine_mib
                    if enable_40gb_arena2_vae:
                        elastic_floor_mib = int(nccl_res + pt_reserve_mib)
                        max_pool_b = (init_pool_mib * MIB) if rem_safe <= 8192 else max(init_pool_mib * MIB, avail_drv_b - headroom_b)
                    else:
                        # Elastic 40 GB sharing: borrow idle PyTorch headroom for Arena-1 KV during AR/DiT
                        # (keeping a 2,816 MiB non-VAE PyTorch floor + NCCL) and release overflow before 1024px VAE decode.
                        elastic_floor_mib = int(nccl_res + 2816)
                        elastic_floor_b = elastic_floor_mib * MIB
                        max_pool_b = max(init_pool_mib * MIB, avail_drv_b - elastic_floor_b)
                else:
                    # Equalize `kv_vmm_only` (`Prism-WT` / `Prism+CoW`) with Crossfade's exact `2,816 MiB` elastic
                    # non-VAE PyTorch floor so both policies share identical elastic KV capacity on native 40 GB
                    # while releasing deficit overflow cleanly before 1024px VAE decode.
                    eff_fine_mib = min(max(eff_fine_mib, 1024), rem_safe)
                    init_pool_mib = eff_super_mib + eff_fine_mib
                    elastic_floor_mib = int(nccl_res + 2816)
                    elastic_floor_b = elastic_floor_mib * MIB
                    max_pool_b = max(init_pool_mib * MIB, avail_drv_b - elastic_floor_b)
                eff_kv_high_wm, eff_kv_low_wm, eff_kv_min_idle_s, eff_prefer_kv_swap = 1.0, 0.99, 2.0, bool(self.pager is not None)
                self._memory_plan = {
                    "quota_constrained": False, "super_pool_mib": int(eff_super_mib), "fine_kv_pool_mib": int(eff_fine_mib),
                    "vmm_physical_pool_mib": int(init_pool_mib), "pt_reserve_mib": int(pt_reserve_mib), "nccl_reserve_mib": int(nccl_res),
                    "elastic_floor_mib": int(elastic_floor_mib),
                    "max_pool_mib": round(float(max_pool_b) / MIB, 2), "allow_overflow": True,
                    "kv_swap_high_watermark": eff_kv_high_wm, "kv_swap_low_watermark": eff_kv_low_wm,
                    "kv_swap_min_idle_s": eff_kv_min_idle_s, "prefer_kv_swap_over_expert_evict": eff_prefer_kv_swap,
                    "arena2_40gb_scoped_vae": enable_40gb_arena2_vae, "lazy_host_mirror": bool(lazy_d2d),
                }
            else:
                init_pool_mib = eff_super_mib + eff_fine_mib

            self._vmm_initial_pool_mib = float(init_pool_mib)
            init_super_for_vmm = 0 if (lazy_d2d and eff_allow_overflow) else eff_super_mib
            self.vmm = TriPoolVMM(
                device=int(getattr(self, "cuda_device_index", self.rank)),
                super_pool_mib=init_super_for_vmm, fine_kv_pool_mib=eff_fine_mib, super_handle_mib=self.policy.super_handle_mib,
                transient_va_gib=self.policy.transient_va_gib, kv_va_gib=self.policy.kv_va_gib,
                allow_overflow=eff_allow_overflow, kv_swap_high_watermark=eff_kv_high_wm, kv_swap_low_watermark=eff_kv_low_wm,
                kv_swap_min_idle_s=eff_kv_min_idle_s, max_pool_bytes=max_pool_b, prefer_kv_swap_over_expert_evict=eff_prefer_kv_swap,
                kv_vmm_only=bool(getattr(self.policy, "kv_vmm_only", False)),
            )
            if hasattr(self.vmm, "set_scoped_torch_hooks"):
                self.vmm.set_scoped_torch_hooks(pt_quota_fraction=eff_pt_frac, pre_scope_hwm_cb=self._update_hwm)
            if self.pager is not None:
                self._initial_bound_alpha = float(self.policy.initial_alphas.get(self.rank, 1.0))
                self.pager.bind_vmm(self.vmm, initial_alpha=self._initial_bound_alpha)
                if lazy_d2d and callable(getattr(self.vmm, "reset_suite_stats", None)):
                    self.vmm.reset_suite_stats()
                if self.policy.use_scoped_vae and hasattr(self.pager, "set_scope_vae_gate"):
                    self._active_vae_resolution = 512
                    self._active_vae_batch_size = 1

                    def _should_scope_vae(
                        is_decode: bool,
                        *,
                        height: int | None = None,
                        width: int | None = None,
                        batch_size: int | None = None,
                    ) -> bool:
                        if enable_40gb_arena2_vae or not is_cuda or getattr(self, "_force_scoped_vae_once", False):
                            return True
                        eff_res = (
                            max(int(height or 0), int(width or 0))
                            if (height is not None or width is not None)
                            else int(getattr(self, "_active_vae_resolution", 512) or 512)
                        )
                        eff_batch = max(
                            1,
                            int(batch_size)
                            if batch_size is not None
                            else int(getattr(self, "_active_vae_batch_size", 1) or 1),
                        )
                        if self._quota_constrained:
                            if eff_batch >= 2:
                                return True
                            pt_cap_mib = float((getattr(self, "_memory_plan", None) or {}).get("pytorch_cap_mib") or 0.0)
                            if pt_cap_mib <= 0.0:
                                return True
                            pt_cap_b = int(pt_cap_mib * MIB)
                            if is_decode:
                                thresh_b = (4480 * MIB) if eff_res >= 1024 else (3584 * MIB)
                            else:
                                thresh_b = (3072 * MIB) if eff_res >= 1024 else (2304 * MIB)
                            res_b = int(torch.cuda.memory_reserved(self.device))
                            if (pt_cap_b - res_b) >= thresh_b:
                                return False
                            alloc_b = int(torch.cuda.memory_allocated(self.device))
                            if (pt_cap_b - alloc_b) >= thresh_b:
                                if (res_b - alloc_b) >= 128 * MIB:
                                    self._update_hwm()
                                    torch.cuda.empty_cache()
                                return (pt_cap_b - int(torch.cuda.memory_reserved(self.device))) < thresh_b
                            return True
                        if not is_decode:
                            thresh_b = 3072 * MIB
                        elif eff_batch >= 2:
                            thresh_b = 7680 * MIB
                        elif eff_res >= 1024:
                            thresh_b = 5632 * MIB
                        else:
                            thresh_b = 3584 * MIB
                        free_d = int(torch.cuda.mem_get_info(self.device)[0])
                        return (free_d + self._cuda_unused_reserved_bytes()) < thresh_b

                    _should_scope_vae._accepts_vae_shape = True  # type: ignore[attr-defined]
                    self._should_scope_vae_fn = _should_scope_vae
                    self.pager.set_scope_vae_gate(_should_scope_vae)
        elif quota_mib is not None and is_cuda and total_dev_mib > 0.0:
            cuda_reserve_mib = bagel_quota_cuda_reserve_mib(int(self.policy.num_gpus), use_tripool_vmm=False)
            pt_cap_mib = max(256.0, quota_mib - cuda_reserve_mib)
            torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.05, pt_cap_mib / total_dev_mib)), self.device)
            self._memory_plan = {
                "quota_constrained": True, "quota_mib": round(quota_mib, 2), "super_pool_mib": 0, "fine_kv_pool_mib": 0,
                "vmm_physical_pool_mib": 0, "cuda_nccl_reserve_mib": round(cuda_reserve_mib, 2), "pytorch_cap_mib": round(pt_cap_mib, 2), "allow_overflow": False,
            }

        if self._eff_use_cow_cfg():
            self.interceptor.enable_shared_prefix_cfg(min_shared_tokens=32, allow_cascade_split=bool(self.policy.allow_cascade_cfg_split))
        if bool(getattr(self.policy, "batch_invariant_decode", False)) or bool(getattr(self.policy, "strict_lossless", False)):
            self.interceptor.set_batch_invariant_decode(True)
        if self.policy.preemption_mode != "non_preemptive":
            init_ar_ms = max(51.0, float(self.policy.ar_tpot_slo_ms) / max(float(self.policy.slo_scale_k), 1.0))
            self.sched = UnifiedPreemptiveScheduler(
                self.pipeline, mode=self.policy.preemption_mode, tpot_slo_ms=self.policy.ar_tpot_slo_ms,
                guard_ms=22.0, init_layer_ms=10.5, init_ar_step_ms=init_ar_ms, pager=self.pager,
                max_microbatch_cap=max(1, int(getattr(self.policy, "max_ar_batch_size", 8))),
            )

        self._update_hwm()
        return {
            "resident_alpha": self.resident_alpha(), "reserved_mib": round(self._max_pytorch_reserved_mib, 2),
            "combined_physical_mib": round(self._max_reserved_mib, 2), "vmm_physical_pool_mib": round(self._vmm_physical_pool_mib(), 2),
            "kv_free_bytes": self.reported_kv_free_bytes(),
        }

    def warmup(self) -> None:
        if self.role != "gen":
            w_ctx = self._new_aux_ctx()
            self._update_text_ctx(w_ctx, "Warmup prompt.")
            self._ctx_store["__warm_ar__"] = BagelSessionContext(w_ctx)
            tpots = self.decode_ar("__warm_ar__", max_tokens=3).get("tpots_ms") or []
            if tpots:
                self._calibrated_ar_step_ms = max(51.0, min(66.0, float(tpots[-1])))
                if self.sched is not None:
                    self.sched.ema_ar_step_ms, self.sched.guard_ms = self._calibrated_ar_step_ms, 22.0
                    self.sched.last_effective_chunk_layers = self.sched.compute_adaptive_chunk_layers()
            self.release_context("__warm_ar__")

        if self.role != "und":
            w_main, w_img = self._new_aux_ctx(), self._new_aux_ctx()
            self._update_text_ctx(w_main, "Warmup.")
            self._update_text_ctx(w_img, "Warmup.")
            self._ctx_store["__warm_dit__"] = BagelSessionContext(w_main, cfg_img_ctx=w_img)
            self.generate_dit("__warm_dit__", {"ctx_id": "__warm_dit__", "height": 512, "width": 512, "dit_steps": 2, "seed": 1, "prompt": "Warmup.", "vae_batch_size": 1})
            self.release_context("__warm_dit__")
            if self.pager is not None and self.vmm is not None:
                self.pager.set_residency_alpha(self.policy.initial_alphas.get(self.rank, 1.0))
        self.reset_peak_memory_stats()

    def _load_pil(self, rel_path: str) -> Any:
        im = self._img_cache.get(rel_path)
        if im is None:
            im = self._load_pil_from_disk(rel_path)
            if len(self._img_cache) < 512:
                self._img_cache[rel_path] = im
        return im

    def _update_text_ctx(self, ctx: dict[str, Any], prompt: str) -> None:
        import torch

        clean = prompt.removeprefix("<|im_start|>").removesuffix("<|im_end|>")
        inp, nl, nr = self.pipeline.bagel.prepare_prompts(
            curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], prompts=[clean],
            tokenizer=self.pipeline.tokenizer, new_token_ids=self.pipeline.new_token_ids,
        )
        inp = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        dev_type = getattr(self.device, "type", "cuda")
        with torch.inference_mode(), torch.autocast(device_type=dev_type, enabled=(dev_type != "cpu"), dtype=torch.bfloat16):
            ctx["past_key_values"] = self.pipeline.bagel.forward_cache_update_text(ctx["past_key_values"], **inp)
        ctx["kv_lens"], ctx["ropes"] = nl, nr

    def _update_image_ctx(
        self,
        ctx: dict[str, Any],
        img_or_u8: Any,
        update_vae: bool = True,
        update_vit: bool = True,
        *,
        keep_naive_resident: bool = False,
        pacer_already_held: bool = False,
        timing_out: dict[str, float] | None = None,
        speculative_cache: SpeculativeLoopbackCache | None = None,
    ) -> None:
        """Unified PIL & GPU-uint8 image injection sharing VAE seed and running ViT prep outside autocast(bf16)."""
        import numpy as np
        import torch

        swapped = failed = False
        if update_vae and self.naive_offloader is not None:
            t_sw0 = time.perf_counter()
            swapped = self.naive_offloader.swap_in_sync()
            if swapped and timing_out is not None:
                timing_out["h2d_weight_ms"] = timing_out.get("h2d_weight_ms", 0.0) + (time.perf_counter() - t_sw0) * 1000.0
                timing_out["loaded_layers"] = int(timing_out.get("loaded_layers", 0)) + int(self.num_expert_layers)
                timing_out["h2d_weight_bytes"] = int(timing_out.get("h2d_weight_bytes", 0)) + int(getattr(self.naive_offloader, "total_bytes", 0))
        try:
            orig_img_obj = img_or_u8
            is_u8 = torch.is_tensor(img_or_u8)
            if is_u8 and img_or_u8.device != self.device:
                img_or_u8 = img_or_u8.to(self.device)
            dev_type = getattr(self.device, "type", "cuda")
            is_cuda, ac_enabled = self._is_cuda_device(), dev_type != "cpu"
            to_dev = lambda d: {k: (v.to(self.device) if (torch.is_tensor(v) and v.device != self.device) else v) for k, v in d.items()}
            with torch.inference_mode():
                if update_vae:
                    t_vae0 = time.perf_counter()
                    cur_rope0 = int(ctx["ropes"][0]) if ctx.get("ropes") else 0
                    cur_kv0 = int(ctx["kv_lens"][0]) if ctx.get("kv_lens") else 0
                    vae_seed = 10007 + cur_rope0
                    torch.manual_seed(vae_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(vae_seed)
                    vae_for_call = self.pipeline.vae
                    if is_u8 and speculative_cache is not None and speculative_cache.matches_vae(orig_img_obj, cur_rope0) and speculative_cache.vae_base_input is not None:
                        vi = dict(speculative_cache.vae_base_input)
                        n_vae_tok = int(speculative_cache.vae_num_tokens)
                        vi["packed_position_ids"] = torch.full((n_vae_tok,), cur_rope0, dtype=torch.long, device=self.device)
                        nl, nr = [cur_kv0 + n_vae_tok], [cur_rope0 + 1]
                        vae_for_call = _CachedVaeEncodeProxy(self.pipeline.vae, speculative_cache.vae_latent)
                        self._spec_loopback_vae_hits += 1
                    elif is_u8:
                        vi, nl, nr = prepare_vae_images_gpu(self.pipeline.bagel, [img_or_u8], ctx["kv_lens"], ctx["ropes"], self.pipeline.new_token_ids)
                    else:
                        vi, nl, nr = self.pipeline.bagel.prepare_vae_images(
                            curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], images=[img_or_u8],
                            transforms=lambda v: (torch.from_numpy(np.array(v.convert("RGB"), copy=True)).float() / 127.5 - 1.0).permute(2, 0, 1),
                            new_token_ids=self.pipeline.new_token_ids,
                        )
                    vi = to_dev(vi)
                    pkv_sid = int(getattr(ctx.get("past_key_values"), "session_id", 0) or 0)
                    vmm_vae0 = self.vmm.stats_dict() if (self.pager is not None and self.vmm is not None and timing_out is not None) else None
                    # Run `vae.encode()` BEFORE entering `generation_mode(prefetch_all=True)` so Arena-2
                    # VAE scratchpad never evicts DiT layers that `generation_mode` just reloaded!
                    pre_encoded_vae = False
                    if (
                        self.pager is not None
                        and self.vmm is not None
                        and (not isinstance(vae_for_call, _CachedVaeEncodeProxy))
                        and callable(getattr(vae_for_call, "encode", None))
                        and ("padded_images" in vi)
                    ):
                        prev_res = int(getattr(self, "_active_vae_resolution", 512) or 512)
                        prev_bs = int(getattr(self, "_active_vae_batch_size", 1) or 1)
                        pad_img = vi["padded_images"]
                        if hasattr(pad_img, "shape") and len(pad_img.shape) >= 2:
                            self._active_vae_resolution = max(int(pad_img.shape[-2]), int(pad_img.shape[-1]))
                            if len(pad_img.shape) >= 4:
                                self._active_vae_batch_size = max(1, int(pad_img.shape[0]))
                        try:
                            if is_cuda:
                                self._ensure_scoped_vae_vmm_headroom(2048 * MIB, is_decode=False)
                            suppress_fn = getattr(self.pager, "suppress_vae_encode_restore", None)
                            suppress_cm = suppress_fn() if callable(suppress_fn) else nullcontext()
                            with suppress_cm, torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                                pre_lat = vae_for_call.encode(pad_img)
                            vae_for_call = _CachedVaeEncodeProxy(vae_for_call, pre_lat)
                            pre_encoded_vae = True
                        finally:
                            self._active_vae_resolution = prev_res
                            self._active_vae_batch_size = prev_bs
                    if bool(getattr(self, "_quota_constrained", False)) and is_cuda:
                        self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
                    if self._is_strict_vmm_quota_mode() and self.pager is not None:
                        with self._ctx_lock:
                            owner_cids = tuple(
                                cid
                                for cid, sess in self._ctx_store.items()
                                if sess.main_ctx is ctx or sess.cfg_text_ctx is ctx or sess.cfg_img_ctx is ctx
                            )
                        self._ensure_expert_reload_vmm_headroom(exclude_ctx_ids=owner_cids, wait_for_pins_s=0.5)
                    gen_cm = (
                        self.pager.generation_mode(prefetch_all=True, pacer=(None if pacer_already_held else self.pacer), rank=self.rank, exclude_session_ids=((pkv_sid,) if pkv_sid > 0 else ()))
                        if (self.pager is not None and self.vmm is not None)
                        else nullcontext()
                    )
                    with gen_cm:
                        if (not pre_encoded_vae) and is_cuda and self.vmm is not None and self.pager is not None:
                            self._ensure_scoped_vae_vmm_headroom(2048 * MIB, is_decode=False)
                        with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                            ctx["past_key_values"] = self.pipeline.bagel.forward_cache_update_vae(vae_for_call, ctx["past_key_values"], **vi)
                    ctx["kv_lens"], ctx["ropes"] = nl, nr
                    if vmm_vae0 is not None and timing_out is not None:
                        _, d_lyrs, d_h2d_b = self._vmm_h2d_delta(vmm_vae0)
                        timing_out["loaded_layers"] = timing_out.get("loaded_layers", 0) + d_lyrs
                        timing_out["h2d_weight_bytes"] = timing_out.get("h2d_weight_bytes", 0) + d_h2d_b
                    if timing_out is not None:
                        timing_out["vae_ms"] = timing_out.get("vae_ms", 0.0) + (time.perf_counter() - t_vae0) * 1000.0

                if update_vit:
                    cur_rope_v = int(ctx["ropes"][0]) if ctx.get("ropes") else 0
                    cur_kv_v = int(ctx["kv_lens"][0]) if ctx.get("kv_lens") else 0
                    vit_cache_cm: Any = nullcontext()
                    if is_u8 and speculative_cache is not None and speculative_cache.matches_vit(orig_img_obj) and speculative_cache.vit_base_input is not None:
                        vti = dict(speculative_cache.vit_base_input)
                        n_vit_tok = int(speculative_cache.vit_num_tokens)
                        vti["packed_position_ids"] = torch.full((n_vit_tok,), cur_rope_v, dtype=torch.long, device=self.device)
                        nlv, nrv = [cur_kv_v + n_vit_tok], [cur_rope_v + 1]
                        vit_mod = getattr(self.pipeline.bagel, "vit_model", None)
                        if speculative_cache.vit_features is not None and vit_mod is not None:
                            vit_cache_cm = _one_shot_vit_cache(vit_mod, speculative_cache.vit_features)
                            self._spec_loopback_vit_hits += 1
                    elif is_u8:
                        vti, nlv, nrv = prepare_vit_images_gpu(self.pipeline.bagel, self.pipeline.image_processor, [img_or_u8], ctx["kv_lens"], ctx["ropes"], self.pipeline.new_token_ids)
                    else:
                        vti, nlv, nrv = self.pipeline.bagel.prepare_vit_images(
                            curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], images=[img_or_u8],
                            transforms=lambda v: self.pipeline.image_processor(images=v, return_tensors="pt").pixel_values[0],
                            new_token_ids=self.pipeline.new_token_ids,
                        )
                        for k in ("packed_indexes", "packed_key_value_indexes", "key_values_lens"):
                            vti.pop(k, None)
                    vti = to_dev(vti)
                    if update_vae and bool(getattr(self, "_quota_constrained", False)) and is_cuda:
                        self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
                    with vit_cache_cm:
                        with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                            ctx["past_key_values"] = self.pipeline.bagel.forward_cache_update_vit(ctx["past_key_values"], **vti)
                    ctx["kv_lens"], ctx["ropes"] = nlv, nrv
        except BaseException:
            failed = True
            raise
        finally:
            if swapped and self.naive_offloader is not None and (failed or not keep_naive_resident):
                self._update_hwm()
                self.naive_offloader.drop_from_gpu()

    def _inject_image(
        self,
        session: BagelSessionContext,
        ctx: dict[str, Any],
        img: Any,
        *,
        replay_ev: dict[str, Any] | None,
        update_vae: bool,
        update_vit: bool,
        keep_naive: bool,
        pacer_already_held: bool,
        timing_out: dict[str, float] | None,
    ) -> None:
        self._update_image_ctx(
            ctx, img, update_vae=update_vae, update_vit=update_vit,
            keep_naive_resident=keep_naive, pacer_already_held=pacer_already_held, timing_out=timing_out,
            speculative_cache=session.speculative_loopback,
        )
        if replay_ev is not None and self._kv_recompute_enabled():
            session.replay_events.append({**replay_ev, "update_vae": update_vae, "update_vit": update_vit})

    def _apply_dit_turn_images_and_prompt(
        self,
        session: BagelSessionContext,
        cmd: dict[str, Any],
        *,
        can_run_vae: bool,
        prep_dit: bool,
        pacer_already_held: bool = False,
        timing_out: dict[str, float] | None = None,
    ) -> None:
        assert session.main_ctx is not None
        main_ctx, use_cow, use_loopback = session.main_ctx, self._eff_use_cow_cfg(), self._eff_use_gpu_loopback()
        keep_naive, rec_replay = bool(prep_dit and self.naive_offloader is not None), self._kv_recompute_enabled()
        kw = dict(keep_naive=keep_naive, pacer_already_held=pacer_already_held, timing_out=timing_out)

        if cmd.get("use_prev_image"):
            if cmd.get("prev_image_path"):
                p_prev = str(cmd["prev_image_path"])
                self._inject_image(session, main_ctx, self._load_pil(p_prev), replay_ev={"kind": "image_path", "path": p_prev}, update_vae=can_run_vae, update_vit=True, **kw)
                if prep_dit and not can_run_vae:
                    session.ensure_deferral().vae_paths.append(p_prev)
            elif (use_loopback and session.last_img_u8 is not None) or (session.last_img_pil is None and session.last_img_u8 is not None):
                self._inject_image(session, main_ctx, session.last_img_u8, replay_ev={"kind": "image_cpu_u8", "tensor": session.last_img_u8.detach().cpu()}, update_vae=can_run_vae, update_vit=True, **kw)
                if prep_dit and not can_run_vae:
                    session.ensure_deferral().vae_u8 = True
            elif session.last_img_pil is not None:
                self._inject_image(session, main_ctx, session.last_img_pil, replay_ev={"kind": "image_pil", "pil": session.last_img_pil}, update_vae=can_run_vae, update_vit=True, **kw)
                if prep_dit and not can_run_vae:
                    session.ensure_deferral().vae_pil = True

        explicit_img_paths = list(cmd.get("image_paths") or [])
        for rel_img in explicit_img_paths:
            rel_s = str(rel_img)
            self._inject_image(session, main_ctx, self._load_pil(rel_s), replay_ev={"kind": "image_path", "path": rel_s}, update_vae=can_run_vae, update_vit=True, **kw)
            if not can_run_vae:
                if prep_dit:
                    session.ensure_deferral().vae_paths.append(rel_s)
                else:
                    session.pending_vae_only_paths.append(rel_s)

        has_prior_gen = bool(cmd.get("prev_image_path") or session.last_img_u8 is not None or session.last_img_pil is not None)
        if prep_dit and (not explicit_img_paths) and (not has_prior_gen) and session.pending_vae_only_paths:
            pending_vae_paths = list(session.pending_vae_only_paths)
            session.pending_vae_only_paths.clear()
            for vae_rel in pending_vae_paths:
                if can_run_vae:
                    self._inject_image(session, main_ctx, self._load_pil(vae_rel), replay_ev={"kind": "image_path", "path": str(vae_rel)}, update_vae=True, update_vit=False, **kw)
                else:
                    session.ensure_deferral().vae_paths.append(vae_rel)

        prompt = str(cmd["prompt"])
        if prep_dit:
            session.drop_cfg_branches()
            if rec_replay:
                session._last_dit_cfg_split_idx, session._last_dit_prompt = len(session.replay_events), prompt
            has_hist = session.fork_cfg_text(self._aux_cache_factory(), use_cow=use_cow) > 0
            self._update_text_ctx(main_ctx, prompt)
            if rec_replay:
                session.replay_events.append({"kind": "text", "text": prompt})
            session.rebind_cow_branches(use_cow=use_cow)
            if (not has_hist) and session.main_seq_len() > 0:
                session.fork_cfg_img_from_main(self._aux_cache_factory(), use_cow=use_cow)
            else:
                cfg_img_ctx = self._new_aux_ctx()
                self._update_text_ctx(cfg_img_ctx, prompt)
                session.cfg_img_ctx = cfg_img_ctx
        else:
            self._update_text_ctx(main_ctx, prompt)
            if rec_replay:
                session.replay_events.append({"kind": "text", "text": prompt})

    def _prepare_turn_inner(self, ctx_id: str, cmd: dict[str, Any]) -> int:
        self._drain_pending_releases()
        existing = self._ctx_store.get(ctx_id)
        has_images = bool(cmd.get("use_prev_image") or cmd.get("image_paths") or (existing is not None and bool(existing.pending_vae_only_paths)))
        if self.vmm is not None and not self._quota_constrained:
            est_delta, prep_margin = ((320 * MIB) if (has_images or cmd.get("prepare_for_dit")) else (96 * MIB)), 256 * MIB
        else:
            est_delta, prep_margin = ((768 * MIB) if (has_images or cmd.get("prepare_for_dit")) else (128 * MIB)), 512 * MIB

        if existing is None:
            if self._auto_idle_kv_swap_enabled() and (self.vmm is None or self._quota_constrained) and self.available_kv_bytes() < est_delta + prep_margin:
                self.evict_idle_kv_to_host(est_delta + prep_margin, exclude_ctx_ids=(ctx_id,))
            session = BagelSessionContext(self._new_main_ctx())
            self._ctx_store[ctx_id] = session
            if self._active_ctx_pins.get(ctx_id, 0) > 0:
                self._sync_ctx_vmm_activity(ctx_id, active=True)
        else:
            session = self._ensure_ctx_resident(ctx_id, extra_needed_bytes=est_delta)

        has_images = bool(cmd.get("use_prev_image") or cmd.get("image_paths") or session.pending_vae_only_paths)
        prep_dit = bool(cmd.get("prepare_for_dit", False))
        is_ar_cmd = bool(cmd.get("max_ar_tokens")) or (cmd.get("op") in ("EXEC_AR", "EXEC_AR_PREEMPT"))
        is_fission_und = self.policy.routing_mode in ("static_nccl_fission", "twostage_shm") and self.role == "und"
        pager_partial = self.pager is not None and self.vmm is not None and self.resident_alpha() < 0.999

        if prep_dit and (not is_ar_cmd) and has_images and pager_partial and (not is_fission_und):
            img_paths = [str(x) for x in cmd.get("image_paths", [])]
            session.ensure_deferral().turn_cmd = {"use_prev_image": bool(cmd.get("use_prev_image")), "prev_image_path": cmd.get("prev_image_path"), "image_paths": img_paths, "prompt": str(cmd["prompt"])}
            n_imgs = (1 if cmd.get("use_prev_image") else 0) + len(img_paths) + len(session.pending_vae_only_paths)
            self._update_hwm()
            return session.logical_bytes() + max(1, n_imgs) * (192 * MIB)

        can_run_vae_here = prep_dit and (not is_fission_und) and (not pager_partial)
        if prep_dit:
            rej_prep = self._check_graceful_admission_prep_dit(session, cmd, has_images=has_images)
            if rej_prep is not None:
                raise AdmissionRejectedError(rej_prep)
        if bool(getattr(self, "_quota_constrained", False)) and (has_images or prep_dit):
            self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
        elif has_images and can_run_vae_here and self.vmm is not None and self._is_cuda_device():
            import torch

            free_d_p = int(torch.cuda.mem_get_info(self.device)[0])
            unused_p = self._cuda_unused_reserved_bytes()
            if ((free_d_p + unused_p) < 3072 * MIB or free_d_p < 256 * MIB) and unused_p >= 512 * MIB:
                self._update_hwm()
                torch.cuda.empty_cache()
        timing_out: dict[str, float] = {"h2d_weight_ms": 0.0, "vae_ms": 0.0}
        try:
            with session.atomic_kv_update():
                self._apply_dit_turn_images_and_prompt(session, cmd, can_run_vae=can_run_vae_here, prep_dit=prep_dit, timing_out=timing_out)
        except BaseException:
            if prep_dit and self.naive_offloader is not None:
                self._release_naive_hold(ctx_id)
            raise

        if prep_dit:
            for key, store, cast in (
                ("h2d_weight_ms", self._pending_h2d_weight_ms, float),
                ("vae_ms", self._pending_vae_encode_ms, float),
                ("loaded_layers", self._pending_loaded_layers, int),
                ("h2d_weight_bytes", self._pending_h2d_weight_bytes, int),
            ):
                val = cast(timing_out.get(key, 0))
                if val > 0:
                    store[ctx_id] = store.get(ctx_id, cast(0)) + val
            if self.naive_offloader is not None and bool(getattr(self.naive_offloader, "_resident_on_gpu", False)):
                self._naive_offload_held_ctx_ids.add(ctx_id)

        if bool(getattr(self.policy, "enable_graceful_admission_control", False)) and bool(getattr(self, "_quota_constrained", False)):
            self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
        self._update_hwm()
        return session.logical_bytes()

    def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int:
        had_entry = ctx_id in self._ctx_store

        def _drop_new() -> None:
            if not had_entry:
                partial = self._ctx_store.pop(ctx_id, None)
                if partial is not None:
                    partial.close()

        with self._pinned_ctx(ctx_id):
            try:
                return self._prepare_turn_inner(ctx_id, cmd)
            except AdmissionRejectedError:
                _drop_new()
                raise
            except BaseException as exc:
                _drop_new()
                if is_oom_exception(exc):
                    prev_force_scoped = bool(getattr(self, "_force_scoped_vae_once", False))
                    if bool(getattr(self, "_quota_constrained", False)) and self.policy.use_scoped_vae and self.pager is not None:
                        self._force_scoped_vae_once = True
                    try:
                        reclaimed = self._reclaim_for_oom(exclude_ctx_ids=(ctx_id,), exc=exc)
                        if self._is_strict_vmm_quota_mode():
                            reclaimed = bool(
                                self._ensure_expert_reload_vmm_headroom(exclude_ctx_ids=(ctx_id,), wait_for_pins_s=1.0) > 0
                                or reclaimed
                            )
                        if reclaimed:
                            return self._prepare_turn_inner(ctx_id, cmd)
                    except BaseException:
                        _drop_new()
                        raise
                    finally:
                        self._force_scoped_vae_once = prev_force_scoped
                raise

    def decode_ar(self, ctx_id: str, max_tokens: int) -> dict[str, Any]:
        return self.decode_ar_batch([{"ctx_id": ctx_id, "max_ar_tokens": max_tokens, "_skip_prepare": True}])[0]

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """True `[B, D]` packed GEMM continuous batching across `B >= 1` concurrent BAGEL AR requests."""
        import torch

        if not batch_cmds:
            return []
        cids = [str(cmd["ctx_id"]) for cmd in batch_cmds]
        states: list[dict[str, Any]] = []
        end_id = self.pipeline.new_token_ids["eos_token_id"]
        dev_type = getattr(self.device, "type", "cuda")

        with self._pinned_ctx(*cids):
            for cmd in batch_cmds:
                cid, t_prep0 = str(cmd["ctx_id"]), time.perf_counter()
                enq_s = self.normalized_enqueue_time_s(cmd, default_s=t_prep0)
                if not cmd.get("_skip_prepare", False):
                    self.prepare_turn(cid, cmd)
                    if len(batch_cmds) > 1:
                        cmd["_skip_prepare"] = True
                else:
                    self._ensure_ctx_resident(cid, extra_needed_bytes=64 * MIB)
                session = self._ctx_store[cid]
                assert session.main_ctx is not None
                ctx = session.main_ctx
                start_inp = self.pipeline.bagel.prepare_start_tokens(ctx["kv_lens"], ctx["ropes"], self.pipeline.new_token_ids)
                states.append({
                    "ctx_id": cid, "session": session, "ctx": ctx,
                    "post_prep_len": session.main_seq_len(),
                    "curr_tokens": start_inp["packed_start_tokens"].to(self.device),
                    "curr_tok_id": int(start_inp["packed_start_tokens"].reshape(-1)[0].item()),
                    "pos_ids": start_inp["packed_query_position_ids"].to(self.device),
                    "max_tokens": max(1, int(cmd.get("max_ar_tokens", 32))),
                    "gen_ids": [], "stamps": [], "t0": enq_s, "done": False,
                })

            for st in states:
                self._try_enable_fast_ar(st["ctx"]["past_key_values"], reserve_tokens=st["max_tokens"] + 4, exclude_ctx_ids=cids)

            decode_ok = False
            try:
                with torch.inference_mode(), torch.autocast(device_type=dev_type, enabled=(dev_type != "cpu"), dtype=torch.bfloat16):
                    while True:
                        active = [st for st in states if not st["done"]]
                        if not active:
                            break
                        prev_lens = [st["session"].main_seq_len() for st in active]
                        try:
                            next_tokens, updated_caches = self.interceptor.forward_ar_step_batch(
                                [st["curr_tokens"] for st in active], [st["pos_ids"] for st in active], [st["ctx"]["past_key_values"] for st in active]
                            )
                        except BaseException as exc:
                            for st, plen in zip(active, prev_lens):
                                st["session"].rollback_main_kv(plen)
                            if not (is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=cids, exc=exc)):
                                raise
                            for st in active:
                                self._try_enable_fast_ar(st["ctx"]["past_key_values"], reserve_tokens=st["max_tokens"] + 4, exclude_ctx_ids=cids)
                            try:
                                next_tokens, updated_caches = self.interceptor.forward_ar_step_batch(
                                    [st["curr_tokens"] for st in active], [st["pos_ids"] for st in active], [st["ctx"]["past_key_values"] for st in active]
                                )
                            except BaseException:
                                for st, plen in zip(active, prev_lens):
                                    st["session"].rollback_main_kv(plen)
                                raise

                        next_ids, now_s = [int(x) for x in next_tokens.detach().cpu().tolist()], time.perf_counter()
                        for idx, st in enumerate(active):
                            nxt_id = next_ids[idx]
                            st["gen_ids"].append(st["curr_tok_id"])
                            st["ctx"]["past_key_values"] = updated_caches[idx]
                            st["curr_tokens"], st["curr_tok_id"], st["pos_ids"] = next_tokens[idx : idx + 1], nxt_id, st["pos_ids"] + 1
                            st["stamps"].append(now_s)
                            if len(st["gen_ids"]) >= st["max_tokens"] or (end_id is not None and nxt_id == int(end_id)):
                                st["done"] = True
                decode_ok = True
            finally:
                for st in states:
                    if not decode_ok:
                        st["session"].rollback_main_kv(st["post_prep_len"])
                    pkv_fin = st["ctx"].get("past_key_values")
                    if callable(getattr(pkv_fin, "set_fast_ar_mode", None)):
                        pkv_fin.set_fast_ar_mode(False)

            self._update_hwm()
            alpha_now, free_kv_now = self.resident_alpha(), self.reported_kv_free_bytes()
            outputs: list[dict[str, Any]] = []
            for st in states:
                ctx, session, gen_ids, stamps = st["ctx"], st["session"], st["gen_ids"], st["stamps"]
                n_tok = len(gen_ids)
                ctx["kv_lens"], ctx["ropes"] = [kl + n_tok for kl in ctx["kv_lens"]], [r + n_tok for r in ctx["ropes"]]
                session.rebind_cow_branches(use_cow=self._eff_use_cow_cfg())
                decoded = self.pipeline.tokenizer.decode(gen_ids) if gen_ids else ""
                clean_txt = decoded.split("<|im_end|>")[0].split("<|im_start|>")[-1]
                if self._kv_recompute_enabled() and clean_txt:
                    session.replay_events.append({"kind": "text", "text": clean_txt})
                outputs.append({
                    "text": clean_txt, "tokens": n_tok,
                    "ttft_ms": round(max(0.0, (stamps[0] - st["t0"]) * 1000.0) if stamps else 0.0, 2),
                    "tpots_ms": [round((stamps[i] - stamps[i - 1]) * 1000.0, 2) for i in range(1, len(stamps))],
                    "kv_bytes": session.logical_bytes(), "resident_alpha": alpha_now,
                    "kv_free_bytes": free_kv_now, "batched_width": len(states),
                })
            if bool(getattr(self.policy, "enable_graceful_admission_control", False)) and bool(getattr(self, "_quota_constrained", False)):
                self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
            return outputs

    def _apply_pending_deferral(self, session: BagelSessionContext, *, timing_out: dict[str, float] | None = None) -> None:
        """Execute deferred `[VAE, ViT, Prompt]` or VAE-only updates atomically before `EXEC_DIT`."""
        deferral = session.pending_deferral
        if deferral is None or deferral.is_empty:
            return
        keep_naive = self.naive_offloader is not None
        with session.atomic_kv_update(preserve_existing_cfg=(deferral.turn_cmd is None)):
            session.pending_deferral = None
            if deferral.turn_cmd is not None:
                self._apply_dit_turn_images_and_prompt(session, deferral.turn_cmd, can_run_vae=True, prep_dit=True, pacer_already_held=False, timing_out=timing_out)
            assert session.main_ctx is not None
            vae_items: list[tuple[Any, dict[str, Any]]] = []
            if deferral.vae_u8 and session.last_img_u8 is not None:
                vae_items.append((session.last_img_u8, {"kind": "image_cpu_u8", "tensor": session.last_img_u8.detach().cpu()}))
            if deferral.vae_pil and session.last_img_pil is not None:
                vae_items.append((session.last_img_pil, {"kind": "image_pil", "pil": session.last_img_pil}))
            for pend_img in deferral.vae_paths:
                vae_items.append((self._load_pil(pend_img), {"kind": "image_path", "path": str(pend_img)}))
            for img, rev in vae_items:
                self._inject_image(session, session.main_ctx, img, replay_ev=rev, update_vae=True, update_vit=False, keep_naive=keep_naive, pacer_already_held=False, timing_out=timing_out)
                if session.cfg_text_ctx is not None:
                    self._update_image_ctx(session.cfg_text_ctx, img, update_vae=True, update_vit=False, keep_naive_resident=keep_naive, pacer_already_held=False, timing_out=timing_out)

    def _prepare_dit_headroom(
        self,
        ctx_id: str,
        height: int,
        width: int,
        *,
        has_pending: bool,
        use_idle_kv_swap: bool,
        vae_batch_size: int = 1,
    ) -> None:
        import torch

        is_1024 = height >= 1024 or width >= 1024
        eff_vae_bs = max(1, int(vae_batch_size))
        est_dit_vae = (2048 * MIB if is_1024 else 1536 * MIB) if self.policy.use_scoped_vae else (5120 * MIB if is_1024 else 3072 * MIB)
        self._drain_pending_releases()
        if self.pager is not None and self.vmm is not None:
            if self._quota_constrained:
                extra_kv = ((640 * MIB if is_1024 else 256 * MIB) if has_pending else (64 * MIB))
                if self.available_kv_bytes(for_dit=True) < extra_kv:
                    self.evict_idle_kv_to_host(extra_kv, exclude_ctx_ids=(ctx_id,), for_dit=True)
                    self._flush_vmm_kv_swaps()
                self._ensure_expert_reload_vmm_headroom(exclude_ctx_ids=(ctx_id,), wait_for_pins_s=0.5)
            self._ensure_cuda_driver_headroom_for_dit(est_dit_vae, exclude_ctx_ids=(ctx_id,))
        elif use_idle_kv_swap:
            if self.vmm is not None:
                # For `kv_vmm_only` (`Prism-WT` / `Prism+CoW`), pre-DiT only needs DiT activation headroom
                # (~2 GiB for 1024px, since pre-1024px VAE headroom is reclaimed right before decode after
                # CFG branches drop); avoiding a premature 5.5 GiB flush eliminates overflow thrashing.
                est_base = (2048 * MIB) if is_1024 else ((4096 * MIB) if eff_vae_bs >= 2 else (3072 * MIB))
            elif eff_vae_bs >= 2:
                est_base = int(10.0 * GIB) if is_1024 else int(4.0 * GIB)
            else:
                est_base = int(5.5 * GIB) if is_1024 else int(3.5 * GIB)
            is_cuda = self._is_cuda_device()
            free_est = (int(torch.cuda.mem_get_info(self.device)[0]) + self._cuda_unused_reserved_bytes()) if is_cuda else self.available_kv_bytes(for_dit=False)
            if free_est < est_base:
                deficit = est_base - free_est
                if self.vmm is not None and self._release_vmm_overflow_to_driver(deficit) > 0 and is_cuda:
                    free_est = int(torch.cuda.mem_get_info(self.device)[0]) + self._cuda_unused_reserved_bytes()
                if free_est < est_base:
                    rem = est_base - free_est
                    reclaimed = self.evict_idle_kv_to_host(self.available_kv_bytes(for_dit=False) + rem, exclude_ctx_ids=(ctx_id,), for_dit=False)
                    if reclaimed > 0:
                        self._flush_vmm_kv_swaps()
                        if self.vmm is not None:
                            self._release_vmm_overflow_to_driver(rem)
                            if is_cuda and int(torch.cuda.mem_get_info(self.device)[0]) < 256 * MIB:
                                self._update_hwm()
                                torch.cuda.empty_cache()
                        elif is_cuda:
                            self._update_hwm()
                            torch.cuda.empty_cache()

    def _make_dit_preempt_session(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        hw_key: tuple[int, int],
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None,
    ) -> PreemptionSession:
        import torch

        dev_type, is_cuda = getattr(self.device, "type", "cuda"), self._is_cuda_device()
        strict_vmm_quota = self._is_strict_vmm_quota_mode()
        dit_slo_guard_on = bool(getattr(self.policy, "enable_dit_slo_preempt_guard", False))
        dit_slo_intact = dit_slo_guard_on and bool(cmd.get("dit_slo_intact", False))
        dit_slo_slack_ms = max(0.0, float(cmd.get("dit_slo_slack_ms", 0.0))) if dit_slo_intact else 0.0
        raw_live_slack = cmd.get("live_dit_slack_ms")
        live_dit_slack_init_ms: float | None = None
        if raw_live_slack is not None and not isinstance(raw_live_slack, bool):
            try:
                parsed_live_slack = float(raw_live_slack)
                if math.isfinite(parsed_live_slack):
                    live_dit_slack_init_ms = parsed_live_slack
            except (TypeError, ValueError):
                live_dit_slack_init_ms = None
        elif dit_slo_intact:
            live_dit_slack_init_ms = dit_slo_slack_ms
        dit_start_ms = time.perf_counter() * 1000.0
        raw_est_dit_ms = cmd.get("est_dit_ms")
        parsed_est_dit_ms = 0.0
        if raw_est_dit_ms not in (None, ""):
            try:
                parsed_est_dit_ms = float(raw_est_dit_ms)
            except (TypeError, ValueError):
                parsed_est_dit_ms = 0.0
        if parsed_est_dit_ms > 0.0:
            est_dit_ms = parsed_est_dit_ms
        elif max(int(hw_key[0]), int(hw_key[1])) >= 1024:
            est_dit_ms = 19000.0
        elif int(cmd.get("dit_steps", 0) or 0) > 0:
            est_dit_ms = max(0.0, float(int(cmd["dit_steps"])) * 245.0)
        else:
            est_dit_ms = 0.0
        total_dit_steps = max(0, int(cmd.get("dit_steps", 0) or 0))

        def _admit_preempt_cmd(ar_msg: dict[str, Any], now_s: float) -> tuple[ArDecodeTask, tuple[str, str, BagelSessionContext]]:
            ar_cid = str(ar_msg["ctx_id"])
            with self._ctx_lock:
                ex = self._ctx_store.get(ar_cid)
                had_entry = ex is not None
                was_dropped = bool(ex.is_dropped_for_recompute) if ex is not None else False
                pre_seq, pre_kv, pre_ropes = 0, None, None
                if ex is not None:
                    if ex.main_ctx is not None:
                        pre_seq, pre_kv, pre_ropes = ex.main_seq_len(), list(ex.main_ctx["kv_lens"]), list(ex.main_ctx["ropes"])
                    elif ex._swapped_host_bundle is not None:
                        mb = (ex._swapped_host_bundle.get("branches") or {}).get("main_ctx")
                        if mb is not None and isinstance(mb[0], dict):
                            pre_kv, pre_ropes = list(mb[0].get("kv_lens") or [0]), list(mb[0].get("ropes") or [0])
                            pre_seq = next((int(ls[0][0]) for ls in (mb[0].get("layers") or ()) if ls is not None and ls[0]), 0)
                pre_rep_len = len(ex.replay_events) if ex is not None else 0
                pre_vae_only = list(ex.pending_vae_only_paths) if ex is not None else []
                pre_split, pre_prompt = (int(ex._last_dit_cfg_split_idx), ex._last_dit_prompt) if ex is not None else (-1, None)
                pre_had_cfg = bool(ex is not None and (ex.cfg_text_ctx is not None or ex.cfg_img_ctx is not None))
            pinned = prepared_ok = False
            try:
                if bool(getattr(self, "_quota_constrained", False)) and is_cuda:
                    has_live_ar_adm = bool(
                        self.sched is not None and (self.sched.active_ar_tasks or getattr(self.sched, "_poll_has_live_ar", False))
                    )
                    self._quota_defrag_pytorch(
                        unused_thresh_bytes=(1 << 50) if has_live_ar_adm else (256 * MIB),
                        cap_headroom_bytes=1280 * MIB,
                    )
                self._pin_ctx_id(ar_cid)
                pinned = True
                t_pre0 = time.perf_counter()
                ev_pre0 = torch.cuda.Event(enable_timing=True) if is_cuda else None
                ev_pre1 = torch.cuda.Event(enable_timing=True) if is_cuda else None
                if ev_pre0 is not None:
                    ev_pre0.record(torch.cuda.current_stream(self.device))
                self.prepare_turn(ar_cid, ar_msg)
                prepared_ok = True
                ar_session = self._ctx_store[ar_cid]
                assert ar_session.main_ctx is not None
                ar_ctx = ar_session.main_ctx
                st = self.pipeline.bagel.prepare_start_tokens(ar_ctx["kv_lens"], ar_ctx["ropes"], self.pipeline.new_token_ids)
                max_ar_toks = max(1, int(ar_msg.get("max_ar_tokens", 32)))
                pkv_ar = ar_ctx["past_key_values"]
                self._try_enable_fast_ar(pkv_ar, reserve_tokens=max_ar_toks + 4, exclude_ctx_ids=(ctx_id, ar_cid), raise_on_vmm_oom=strict_vmm_quota)
                if ev_pre1 is not None:
                    ev_pre1.record(torch.cuda.current_stream(self.device))
                prefill_wall_ms = max(0.0, (time.perf_counter() - t_pre0) * 1000.0)
                task = ArDecodeTask(
                    req_id=str(ar_msg["cmd_id"]), kv_cache=pkv_ar,
                    curr_tokens=st["packed_start_tokens"].to(self.device), pos_ids=st["packed_query_position_ids"].to(self.device),
                    max_tokens=max_ar_toks, end_token_id=self.pipeline.new_token_ids["eos_token_id"],
                    tpot_slo_ms=float(ar_msg.get("tpot_slo_ms", self.policy.ar_tpot_slo_ms)),
                    arrival_time_s=self.normalized_enqueue_time_s(ar_msg, default_s=now_s),
                    dit_stall_charge_ms=prefill_wall_ms,
                    _curr_tok_int=int(st["packed_start_tokens"].reshape(-1)[0].item()),
                    _prefill_cuda_events=(
                        (ev_pre0, ev_pre1, prefill_wall_ms) if (ev_pre0 is not None and ev_pre1 is not None) else None
                    ),
                )
                task.last_step_time_s = task.arrival_time_s
                return task, (str(ar_msg["cmd_id"]), ar_cid, ar_session)
            except BaseException:
                if prepared_ok:
                    if not had_entry:
                        with self._ctx_lock:
                            part = self._ctx_store.pop(ar_cid, None)
                        if part is not None:
                            part.close()
                    else:
                        cur = self._ctx_store.get(ar_cid)
                        if cur is not None:
                            if cur.main_pkv is not None and callable(getattr(cur.main_pkv, "invalidate_fast_ar", None)):
                                try:
                                    cur.main_pkv.invalidate_fast_ar()
                                except Exception:
                                    pass
                            if bool(ar_msg.get("prepare_for_dit", False)) and not pre_had_cfg:
                                cur.drop_cfg_branches()
                            del cur.replay_events[pre_rep_len:]
                            cur.pending_vae_only_paths, cur._last_dit_cfg_split_idx, cur._last_dit_prompt = pre_vae_only, pre_split, pre_prompt
                            if pre_kv is not None and pre_ropes is not None and cur.main_ctx is not None:
                                cur.rollback_main_kv(pre_seq)
                                cur.main_ctx["kv_lens"], cur.main_ctx["ropes"] = pre_kv, pre_ropes
                            elif was_dropped and cur.main_ctx is not None:
                                cur.drop_for_recompute(device=self.device)
                if pinned:
                    self._unpin_ctx_id(ar_cid)
                raise

        def _complete_preempt_task(task: ArDecodeTask, handle: tuple[str, str, BagelSessionContext]) -> None:
            c_id, ar_cid, ar_sess = handle
            self._unpin_ctx_id(ar_cid)
            assert ar_sess.main_ctx is not None
            ar_ctx = ar_sess.main_ctx
            ar_ctx["past_key_values"] = task.kv_cache
            n_tok = len(task.generated_token_ids)
            ar_ctx["kv_lens"], ar_ctx["ropes"] = [kl + n_tok for kl in ar_ctx["kv_lens"]], [r + n_tok for r in ar_ctx["ropes"]]
            ar_sess.rebind_cow_branches(use_cow=self._eff_use_cow_cfg())
            has_other_ar = bool(self.sched is not None and self.sched.active_ar_tasks)
            if (not has_other_ar) and bool(getattr(self, "_quota_constrained", False)) and is_cuda:
                self._quota_defrag_pytorch(unused_thresh_bytes=384 * MIB, cap_headroom_bytes=1280 * MIB)
            if emit_preempt_ack is not None:
                decoded = self.pipeline.tokenizer.decode(task.generated_token_ids) if task.generated_token_ids else ""
                clean_txt = decoded.split("<|im_end|>")[0].split("<|im_start|>")[-1]
                if self._kv_recompute_enabled() and clean_txt:
                    ar_sess.replay_events.append({"kind": "text", "text": clean_txt})
                ar_compute_ms = (
                    float(task.resolved_dit_stall_charge_ms())
                    if callable(getattr(task, "resolved_dit_stall_charge_ms", None))
                    else float(getattr(task, "dit_stall_charge_ms", 0.0))
                )
                emit_preempt_ack({
                    "cmd_id": c_id, "rank": self.rank, "status": "ok", "ctx_id": ar_cid, "text": clean_txt, "tokens": n_tok,
                    "ttft_ms": round(task.ttft_ms(), 2), "tpots_ms": [round(x, 2) for x in task.inter_token_latencies_ms()],
                    "kv_bytes": ar_sess.logical_bytes(), "resident_alpha": self.resident_alpha(), "kv_free_bytes": self.reported_kv_free_bytes(),
                    "preempted_mid_dit": True, "batched_width": max(1, int(getattr(task, "max_batch_width", 1))),
                    "ar_compute_ms": round(ar_compute_ms, 2),
                })

        def _abort_handle(handle: tuple[str, str, BagelSessionContext], exc: BaseException | None) -> None:
            self._unpin_ctx_id(handle[1])
            self._emit_preempt_error_ack(emit_preempt_ack, handle[0], exc, default_error="aborted mid-dit")

        def _abort_cmd(d_msg: dict[str, Any], exc: BaseException | None = None) -> None:
            self._emit_preempt_error_ack(emit_preempt_ack, str(d_msg["cmd_id"]), exc, default_error="aborted deferred mid-dit")

        def _is_heavy(ar_msg: dict[str, Any]) -> bool:
            ar_cid = str(ar_msg.get("ctx_id", ""))
            ar_sess = self._ctx_store.get(ar_cid)
            if ar_msg.get("image_paths") or ar_msg.get("prev_image_path"):
                return True
            if ar_msg.get("use_prev_image"):
                spec_c = getattr(ar_sess, "speculative_loopback", None) if ar_sess is not None else None
                if not (
                    spec_c is not None
                    and spec_c.vit_features is not None
                    and spec_c.matches_vit(getattr(ar_sess, "last_img_u8", None))
                ):
                    return True
            if ar_sess is None:
                return False
            if ar_sess.is_dropped_for_recompute:
                return True
            if not ar_sess.is_swapped:
                return False
            has_live_ar = bool(
                self.sched is not None and (self.sched.active_ar_tasks or getattr(self.sched, "_poll_has_live_ar", False))
            )
            if has_live_ar:
                return True
            if ar_sess._swapped_host_bundle is not None:
                swapped_b = int(ar_sess._swapped_host_bundle.get("total_bytes", 0))
            else:
                pkv_ar = ar_sess.main_pkv
                raw_sw = int(getattr(pkv_ar, "swapped_bytes", 0)) if pkv_ar is not None else 0
                swapped_b = raw_sw if raw_sw > 0 else int(ar_sess.logical_bytes())
            return swapped_b > 128 * MIB

        def _reclaim_for_preempt(_tasks: list[ArDecodeTask]) -> int:
            freed = self.evict_idle_kv_to_host(self.available_kv_bytes(for_dit=False) + 2048 * MIB, exclude_ctx_ids=(ctx_id,))
            if freed == 0:
                freed = self.evict_idle_kv_to_host(1 << 50, exclude_ctx_ids=(ctx_id,))
            self._flush_vmm_kv_swaps()
            trimmed = 0
            if self.vmm is not None and is_cuda:
                free_d = int(torch.cuda.mem_get_info(self.device)[0])
                eff_d = free_d + self._cuda_unused_reserved_bytes()
                if eff_d < 1024 * MIB or free_d < 256 * MIB:
                    trimmed = self._release_vmm_overflow_to_driver(max(256 * MIB, 1024 * MIB - eff_d, 256 * MIB - free_d))
            return freed + trimmed

        def _rem_dit_wall_ms() -> float:
            if self.sched is not None and total_dit_steps > 0 and self.sched.step_times_ms:
                done = len(self.sched.step_times_ms)
                rem_steps = max(0, total_dit_steps - done)
                if rem_steps == 0:
                    return 0.0
                avg_step_ms = sum(max(0.0, float(x)) for x in self.sched.step_times_ms) / float(done)
                if avg_step_ms > 0.0:
                    return max(0.0, float(rem_steps) * avg_step_ms)
                if est_dit_ms > 0.0:
                    return max(0.0, float(rem_steps) * (est_dit_ms / float(total_dit_steps)))
            if est_dit_ms <= 0.0:
                return 0.0
            ar_stall_ms = float(self.sched.ar_compute_total_ms) if self.sched is not None else 0.0
            dit_elapsed_ms = max(0.0, (time.perf_counter() * 1000.0 - dit_start_ms) - ar_stall_ms)
            rem_ms = est_dit_ms - dit_elapsed_ms
            if total_dit_steps > 0:
                per_step_est = est_dit_ms / float(total_dit_steps)
                unstarted_floor = float(max(0, total_dit_steps - 1)) * per_step_est if self.sched is not None else 0.0
                if rem_ms <= 0.0:
                    return max(5001.0, float(max(1, total_dit_steps - 1)) * max(per_step_est, dit_elapsed_ms))
                return max(rem_ms, unstarted_floor)
            return max(0.0, rem_ms)

        def _rem_dit_slack() -> float:
            if self.sched is None:
                return dit_slo_slack_ms
            rem_toks = max((max(0, int(t.max_tokens) - len(t.generated_token_ids)) for t in self.sched.active_ar_tasks), default=0)
            return dit_slo_slack_ms - float(self.sched.ar_compute_total_ms) - float(rem_toks) * float(self.sched.ema_ar_step_ms)

        def _live_rem_dit_slack() -> float | None:
            if live_dit_slack_init_ms is None:
                return None
            if self.sched is None:
                return live_dit_slack_init_ms
            rem_toks = max((max(0, int(t.max_tokens) - len(t.generated_token_ids)) for t in self.sched.active_ar_tasks), default=0)
            return float(live_dit_slack_init_ms) - float(self.sched.ar_compute_total_ms) - float(rem_toks) * float(self.sched.ema_ar_step_ms)

        def _can_admit(ar_msg: dict[str, Any]) -> bool:
            if strict_vmm_quota and not self._has_mid_dit_vmm_headroom_for_ar(ar_msg, enclosing_ctx_id=ctx_id):
                return False
            if not dit_slo_intact:
                return True
            req_toks = max(1, int(ar_msg.get("max_ar_tokens", 32)))
            prefill_ms = 140.0 if _is_heavy(ar_msg) else 45.0
            ema_ar = float(self.sched.ema_ar_step_ms) if self.sched is not None else 51.0
            if self.sched is not None and self.sched.active_ar_tasks:
                rem_act = max(max(0, int(t.max_tokens) - len(t.generated_token_ids)) for t in self.sched.active_ar_tasks)
                est_ms = prefill_ms + min(req_toks, rem_act) * 14.0 + max(0, req_toks - rem_act) * ema_ar
            else:
                est_ms = prefill_ms + req_toks * ema_ar
            intact = bool(ar_msg.get("_slo_intact", True))
            if _rem_dit_slack() >= est_ms + (800.0 if intact else 2000.0):
                return True
            raw_budget = ar_msg.get("_slo_budget_ms", 6000.0)
            try:
                ar_budget_ms = max(0.0, float(6000.0 if raw_budget in (None, "") else raw_budget))
            except (TypeError, ValueError):
                ar_budget_ms = 6000.0
            max_defer_ms = min(3500.0, 0.50 * ar_budget_ms) if intact else min(5000.0, 0.80 * ar_budget_ms)
            if _rem_dit_wall_ms() > max_defer_ms:
                return True
            return False

        def _should_defer_oom(ar_msg: dict[str, Any], exc: BaseException) -> bool:
            if bool(ar_msg.get("_oom_failed_outside_dit", False)) or int(ar_msg.get("_preempt_oom_defer_count", 0)) >= 2:
                return False
            if (not isinstance(exc, VmmOutOfMemoryError)) and (not strict_vmm_quota):
                return False
            ar_msg["_preempt_oom_defer_count"] = int(ar_msg.get("_preempt_oom_defer_count", 0)) + 1
            ar_cid = str(ar_msg.get("ctx_id", ""))
            if strict_vmm_quota and self._auto_idle_kv_swap_enabled() and ar_cid and ar_cid != ctx_id:
                with self._ctx_lock:
                    cur, unpinned = self._ctx_store.get(ar_cid), self._active_ctx_pins.get(ar_cid, 0) <= 0
                if cur is not None and unpinned and cur.has_live_main_kv():
                    try:
                        if self._kv_recompute_enabled():
                            cur.drop_for_recompute(device=self.device)
                        elif isinstance(cur.main_pkv, VmmNaiveCache):
                            cur.swap_out(vmm=self.vmm, use_cow=self._eff_use_cow_cfg())
                    except Exception:
                        pass
            try:
                self._flush_vmm_kv_swaps()
            except Exception:
                pass
            if is_cuda:
                self._update_hwm()
                torch.cuda.empty_cache()
            return True

        def _on_dit_step_done() -> None:
            self._drain_pending_releases()
            if not (bool(getattr(self, "_quota_constrained", False)) and is_cuda):
                return
            has_live_ar = bool(self.sched is not None and self.sched.active_ar_tasks)
            self._quota_defrag_pytorch(
                unused_thresh_bytes=(1 << 50) if has_live_ar else (384 * MIB),
                cap_headroom_bytes=1280 * MIB,
            )

        return PreemptionSession(
            self.sched,
            poll_cmds=poll_preempt_cmds,
            admit_cmd=_admit_preempt_cmd if poll_preempt_cmds is not None else None,
            on_complete=_complete_preempt_task if emit_preempt_ack is not None else None,
            on_abort=_abort_handle,
            on_abort_deferred=_abort_cmd,
            on_abort_cmd=_abort_cmd,
            on_oom_reclaim=_reclaim_for_preempt if self._auto_idle_kv_swap_enabled() else None,
            on_dit_step_done=_on_dit_step_done,
            is_heavy_cmd=_is_heavy,
            can_poll_cmds=(
                (lambda: (not dit_slo_intact) or _rem_dit_slack() >= 900.0 or _rem_dit_wall_ms() > 125.0)
                if (dit_slo_intact or strict_vmm_quota)
                else None
            ),
            can_admit_cmd=_can_admit if (dit_slo_intact or strict_vmm_quota) else None,
            enforce_admit_gate_on_drain=strict_vmm_quota,
            should_defer_admit_oom=_should_defer_oom,
            drain_context_factory=lambda: torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16),
            init_layer_ms=self._calibrated_layer_ms_by_hw.get(hw_key, 37.0 if hw_key[0] >= 1024 else 10.5),
            preserve_layer_calibration=(hw_key in self._calibrated_layer_ms_by_hw),
            init_ar_step_ms=self._calibrated_ar_step_ms,
            rem_dit_slack_fn=(
                _live_rem_dit_slack
                if (self.sched is not None and self.sched.mode == "layer_chunk" and live_dit_slack_init_ms is not None)
                else None
            ),
        )

    def _decode_dit_latents(
        self,
        session: BagelSessionContext,
        latent: Any,
        img_shape: tuple[int, int],
        *,
        want_pil: bool,
        save_tmp_path: Any,
        vae_batch_size: int = 1,
    ) -> tuple[tuple[Any, Any] | None, float]:
        from PIL import Image
        import torch

        dev_type, is_cuda = getattr(self.device, "type", "cuda"), self._is_cuda_device()
        eff_vae_bs = max(1, int(vae_batch_size))
        ev0 = torch.cuda.Event(enable_timing=True) if is_cuda else None
        ev1 = torch.cuda.Event(enable_timing=True) if is_cuda else None
        t_vd0 = time.perf_counter()
        if ev0 is not None:
            ev0.record(torch.cuda.current_stream(self.device))
        prev_res = int(getattr(self, "_active_vae_resolution", 512) or 512)
        prev_bs = int(getattr(self, "_active_vae_batch_size", 1) or 1)
        self._active_vae_resolution = max(int(img_shape[0]), int(img_shape[1]))
        self._active_vae_batch_size = eff_vae_bs
        try:
            if eff_vae_bs >= 2:
                # Multi-candidate batch-`b` FLUX VAE decode (e.g., `b=2` candidate images per DiT turn):
                # construct a real contiguous `[B, C, H/8, W/8]` latent batch so the VAE runs genuine
                # batch-`b` convolutions/group-norms (routed through `LayerExpertPager` Arena-2 when scoped),
                # then keep candidate 0 bit-exact for multi-turn session loopback / PIL output.
                bagel = self.pipeline.bagel
                vae = self.pipeline.vae
                H, W = int(img_shape[0]), int(img_shape[1])
                h = H // int(getattr(bagel, "latent_downsample", 16))
                w = W // int(getattr(bagel, "latent_downsample", 16))
                p = int(getattr(bagel, "latent_patch_size", 2))
                c = int(getattr(bagel, "latent_channel", 16))
                vae_params = list(vae.parameters()) if callable(getattr(vae, "parameters", None)) else []
                vae_dtype = vae_params[0].dtype if vae_params else getattr(latent, "dtype", torch.bfloat16)
                with torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                    lat_1 = (
                        torch.einsum("nhwpqc->nchpwq", latent.reshape(1, h, w, p, p, c))
                        .reshape(1, c, h * p, w * p)
                        .to(vae_dtype)
                    )
                    lat_batch = lat_1.repeat(eff_vae_bs, 1, 1, 1).contiguous()
                    del lat_1
                    decoded = vae.decode(lat_batch)
                    del lat_batch
                    img_u8 = ((decoded * 0.5 + 0.5).clamp(0.0, 1.0)[0] * 255.0).to(torch.uint8)
                    del decoded
                if ev1 is not None:
                    ev1.record(torch.cuda.current_stream(self.device))
                wall_ms = (time.perf_counter() - t_vd0) * 1000.0
                session.clear_speculative_loopback()
                if self._eff_use_gpu_loopback():
                    if want_pil or save_tmp_path:
                        pil_img = Image.fromarray(img_u8.permute(1, 2, 0).contiguous().cpu().numpy())
                        session.last_img_pil = pil_img
                        self._save_pil_if_requested(pil_img, save_tmp_path)
                    else:
                        session.last_img_pil = None
                    session.last_img_u8 = (
                        img_u8.detach().cpu()
                        if (bool(getattr(self, "_quota_constrained", False)) and is_cuda and getattr(img_u8, "is_cuda", False))
                        else img_u8
                    )
                else:
                    pil_img = Image.fromarray(img_u8.permute(1, 2, 0).contiguous().cpu().numpy())
                    session.last_img_pil, session.last_img_u8 = pil_img, None
                    self._save_pil_if_requested(pil_img, save_tmp_path)
            elif self._eff_use_gpu_loopback():
                with torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                    img_u8 = decode_latent_to_u8_gpu(self.pipeline.bagel, self.pipeline.vae, latent, img_shape)
                if ev1 is not None:
                    ev1.record(torch.cuda.current_stream(self.device))
                wall_ms = (time.perf_counter() - t_vd0) * 1000.0
                session.clear_speculative_loopback()
                if want_pil or save_tmp_path:
                    pil_img = Image.fromarray(img_u8.permute(1, 2, 0).contiguous().cpu().numpy())
                    session.last_img_pil = pil_img
                    self._save_pil_if_requested(pil_img, save_tmp_path)
                else:
                    session.last_img_pil = None
                session.last_img_u8 = (
                    img_u8.detach().cpu()
                    if (bool(getattr(self, "_quota_constrained", False)) and is_cuda and getattr(img_u8, "is_cuda", False))
                    else img_u8
                )
            else:
                with torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                    pil_img = self.pipeline._decode_image_from_latent(self.pipeline.bagel, self.pipeline.vae, latent, img_shape)
                if ev1 is not None:
                    ev1.record(torch.cuda.current_stream(self.device))
                wall_ms = (time.perf_counter() - t_vd0) * 1000.0
                if isinstance(pil_img, (list, tuple)) and pil_img:
                    pil_img = pil_img[0]
                session.clear_speculative_loopback()
                session.last_img_pil, session.last_img_u8 = pil_img, None
                self._save_pil_if_requested(pil_img, save_tmp_path)
        finally:
            self._active_vae_resolution = prev_res
            self._active_vae_batch_size = prev_bs
        return ((ev0, ev1) if (ev0 is not None and ev1 is not None) else None), wall_ms

    def _check_graceful_admission_prep_dit(
        self,
        session: BagelSessionContext,
        cmd: dict[str, Any],
        *,
        has_images: bool,
    ) -> str | None:
        """Worker-side graceful admission gate BEFORE cloning `cfg_text_ctx` into PyTorch (`NaiveCache`)."""
        if not bool(getattr(self.policy, "enable_graceful_admission_control", False)):
            return None
        if not bool(getattr(self, "_quota_constrained", False)):
            return None
        is_1024 = max(int(cmd.get("height", 512)), int(cmd.get("width", 512))) >= 1024
        use_cow = self._eff_use_cow_cfg()
        img_delta_b = (384 * MIB) if has_images else 0
        if self._is_cuda_device():
            import torch

            self._quota_defrag_pytorch(unused_thresh_bytes=128 * MIB)
            pt_cap_mib = float((getattr(self, "_memory_plan", None) or {}).get("pytorch_cap_mib") or 0.0)
            if pt_cap_mib > 0.0:
                res_mib = float(torch.cuda.memory_reserved(self.device)) / MIB
                pt_headroom_mib = max(0.0, pt_cap_mib - res_mib)
                cfg_clone_mib = 0.0 if use_cow else ((float(session.logical_bytes() + img_delta_b) / MIB) + 128.0)
                req_pt_mib = (5632.0 if is_1024 else 1536.0) + cfg_clone_mib
                if pt_headroom_mib < req_pt_mib:
                    return (
                        f"admission_rejected_vram_quota: prep_dit_{max(int(cmd.get('height', 512)), int(cmd.get('width', 512)))}px "
                        f"req_pt={int(req_pt_mib)}MiB (cfg_clone={int(cfg_clone_mib)}MiB) > pt_headroom={int(pt_headroom_mib)}MiB"
                    )
        if self.vmm is not None:
            avail_kv_b = self.available_kv_bytes(for_dit=True)
            req_kv_b = img_delta_b + (256 * MIB if is_1024 else 128 * MIB)
            if avail_kv_b < req_kv_b:
                return (
                    f"admission_rejected_vram_quota: prep_dit req_kv={req_kv_b // MIB}MiB > avail_kv={avail_kv_b // MIB}MiB"
                )
        return None

    def _check_graceful_admission_dit(self, height: int, width: int, *, session: BagelSessionContext | None = None) -> str | None:
        if not bool(getattr(self.policy, "enable_graceful_admission_control", False)):
            return None
        is_1024 = max(int(height), int(width)) >= 1024
        use_cow = self._eff_use_cow_cfg()
        has_img_pending = bool(
            session is not None
            and (session.has_pending_deferral or session.pending_vae_only_paths)
        )
        img_delta_b = (384 * MIB) if has_img_pending else 0
        if self._is_cuda_device() and bool(getattr(self, "_quota_constrained", False)):
            import torch

            self._quota_defrag_pytorch(unused_thresh_bytes=128 * MIB)
            pt_cap_mib = float((getattr(self, "_memory_plan", None) or {}).get("pytorch_cap_mib") or 0.0)
            if pt_cap_mib > 0.0:
                res_mib = float(torch.cuda.memory_reserved(self.device)) / MIB
                pt_headroom_mib = max(0.0, pt_cap_mib - res_mib)
                needs_cfg_clone = bool(
                    (not use_cow)
                    and session is not None
                    and (session.cfg_text_ctx is None or session.has_pending_deferral)
                )
                cfg_clone_mib = ((float(session.logical_bytes()) / MIB) + 128.0) if needs_cfg_clone else 0.0
                req_pt_mib = (5632.0 if is_1024 else 1536.0) + cfg_clone_mib + (float(img_delta_b) / MIB)
                if pt_headroom_mib < req_pt_mib:
                    return (
                        f"admission_rejected_vram_quota: dit_{max(height, width)}px "
                        f"req_pt={int(req_pt_mib)}MiB > pt_headroom={int(pt_headroom_mib)}MiB"
                    )
        if self.vmm is not None and bool(getattr(self, "_quota_constrained", False)):
            avail_kv_b = self.available_kv_bytes(for_dit=True)
            sess_need_b = int(session.logical_bytes()) if (session is not None and (session.is_swapped or session.is_dropped_for_recompute)) else 0
            req_kv_b = sess_need_b + img_delta_b + ((512 if is_1024 else 256) * MIB)
            if avail_kv_b < req_kv_b:
                return (
                    f"admission_rejected_vram_quota: dit_{max(height, width)}px "
                    f"req_kv={req_kv_b // MIB}MiB > avail_kv={avail_kv_b // MIB}MiB"
                )
        return None

    def generate_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        import torch

        from .vllm_omni_quarantine import resolve_bagel_types

        OmniDiffusionSamplingParams = resolve_bagel_types().sampling_params_cls

        dev_type, is_cuda = getattr(self.device, "type", "cuda"), self._is_cuda_device()
        height, width = int(cmd.get("height", 512)), int(cmd.get("width", 512))
        steps, seed, prompt = int(cmd.get("dit_steps", 20)), int(cmd.get("seed", 52)), str(cmd.get("prompt", ""))
        want_pil, save_tmp_path = bool(cmd.get("return_pil", False)), cmd.get("save_tmp_image_path")
        use_idle_kv_swap = bool(getattr(self.policy, "use_idle_kv_swap", False))

        reject_reason = self._check_graceful_admission_dit(height, width, session=self._ctx_store.get(ctx_id))
        if reject_reason is not None:
            return {
                "status": "rejected",
                "ctx_id": ctx_id,
                "error": reject_reason,
                "resident_alpha": self.resident_alpha(),
                "kv_free_bytes": self.reported_kv_free_bytes(),
            }

        with self._pinned_ctx(ctx_id):
            h2d_weight_ms = float(self._pending_h2d_weight_ms.pop(ctx_id, 0.0))
            vae_ms = float(self._pending_vae_encode_ms.pop(ctx_id, 0.0))
            loaded_layers = int(self._pending_loaded_layers.pop(ctx_id, 0))
            h2d_weight_bytes = int(self._pending_h2d_weight_bytes.pop(ctx_id, 0))
            vmm_st0 = self.vmm.stats_dict() if (self.pager is not None and self.vmm is not None) else None

            vae_bs = self._resolve_vae_batch_size(cmd)
            session = self._ensure_ctx_resident(ctx_id)
            has_pending = session.has_pending_deferral
            self._prepare_dit_headroom(
                ctx_id, height, width, has_pending=has_pending, use_idle_kv_swap=use_idle_kv_swap, vae_batch_size=vae_bs
            )

            if has_pending:
                if is_cuda:
                    if bool(getattr(self, "_quota_constrained", False)):
                        self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
                    elif self.vmm is not None:
                        free_d_def = int(torch.cuda.mem_get_info(self.device)[0])
                        unused_def = self._cuda_unused_reserved_bytes()
                        if ((free_d_def + unused_def) < 3072 * MIB or free_d_def < 256 * MIB) and unused_def >= 512 * MIB:
                            self._update_hwm()
                            torch.cuda.empty_cache()
                prev_force_scoped_def = bool(getattr(self, "_force_scoped_vae_once", False))
                try:
                    for defer_attempt in range(3):
                        defer_timing: dict[str, float] = {"h2d_weight_ms": 0.0, "vae_ms": 0.0}
                        try:
                            self._apply_pending_deferral(session, timing_out=defer_timing)
                            h2d_weight_ms += defer_timing["h2d_weight_ms"]
                            vae_ms += defer_timing["vae_ms"]
                            loaded_layers += int(defer_timing.get("loaded_layers", 0))
                            h2d_weight_bytes += int(defer_timing.get("h2d_weight_bytes", 0))
                            break
                        except BaseException as exc:
                            if defer_attempt < 2 and is_oom_exception(exc):
                                if bool(getattr(self, "_quota_constrained", False)) and self.policy.use_scoped_vae and self.pager is not None:
                                    self._force_scoped_vae_once = True
                                reclaimed = self._reclaim_for_oom(exclude_ctx_ids=(ctx_id,), exc=exc)
                                if self._is_strict_vmm_quota_mode():
                                    reclaimed = bool(
                                        self._ensure_expert_reload_vmm_headroom(exclude_ctx_ids=(ctx_id,), wait_for_pins_s=1.5) > 0
                                        or reclaimed
                                    )
                                if reclaimed:
                                    continue
                            self._release_naive_hold(ctx_id)
                            raise
                finally:
                    self._force_scoped_vae_once = prev_force_scoped_def

            assert session.main_ctx is not None
            main_ctx, cfg_text_ctx, cfg_img_ctx = session.main_ctx, session.cfg_text_ctx, session.cfg_img_ctx
            sampling = OmniDiffusionSamplingParams(
                height=height, width=width, num_inference_steps=steps, seed=seed,
                extra_args={"cfg_text_scale": 4.0, "cfg_img_scale": 1.5, "cfg_interval": [0.4, 1.0], "cfg_renorm_type": "global", "cfg_renorm_min": 0.0, "timestep_shift": 3.0},
            )
            sampling.past_key_values = main_ctx["past_key_values"]
            sampling.kv_metadata = {"ropes": main_ctx["ropes"], "image_shape": [height, width]}
            if cfg_text_ctx is not None and _cache_seq_len(cfg_text_ctx.get("past_key_values"), 0) > 0:
                sampling.cfg_text_past_key_values = cfg_text_ctx["past_key_values"]
                sampling.cfg_text_kv_metadata = {"ropes": cfg_text_ctx["ropes"], "image_shape": [height, width]}
            if cfg_img_ctx is not None and _cache_seq_len(cfg_img_ctx.get("past_key_values"), 0) > 0:
                sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
                sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [height, width]}

            if self.naive_offloader is not None:
                t_sw0 = time.perf_counter()
                if self.naive_offloader.swap_in_sync():
                    h2d_weight_ms += (time.perf_counter() - t_sw0) * 1000.0
                    loaded_layers += int(self.num_expert_layers)
                    h2d_weight_bytes += int(getattr(self.naive_offloader, "total_bytes", 0))

            if is_cuda:
                torch.cuda.current_stream(self.device).synchronize()
            t0, hw_key, img_shape, latents = time.perf_counter(), (height, width), (height, width), None
            excl_sids = (session.main_session_id,) if session.main_session_id > 0 else ()
            total_yield_count, preempt_yield_ms, vae_decode_ev_pair, vae_decode_wall_ms = 0, 0.0, None, 0.0

            try:
                with torch.inference_mode():
                    for dit_attempt in range(3):
                        preempt_session = self._make_dit_preempt_session(ctx_id, cmd, hw_key, poll_preempt_cmds, emit_preempt_ack)
                        prep = gp = None
                        try:
                            with preempt_session:
                                if bool(getattr(self, "_quota_constrained", False)) and is_cuda:
                                    self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
                                prep = self.pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True)
                                gp, img_shape = prep["gen_params"], prep["image_shape"]
                                if is_cuda:
                                    if bool(getattr(self, "_quota_constrained", False)):
                                        self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
                                    elif int(img_shape[0]) >= 1024 or int(img_shape[1]) >= 1024:
                                        free_d_g = int(torch.cuda.mem_get_info(self.device)[0])
                                        unused_g = self._cuda_unused_reserved_bytes()
                                        if ((free_d_g + unused_g) < 2560 * MIB or free_d_g < 256 * MIB) and unused_g >= 512 * MIB:
                                            self._update_hwm()
                                            torch.cuda.empty_cache()
                                if self._is_strict_vmm_quota_mode():
                                    self._ensure_expert_reload_vmm_headroom(exclude_ctx_ids=(ctx_id,), wait_for_pins_s=0.5)
                                with self.interceptor.generation_session(
                                    pager=self.pager, use_cfg_patch=self._eff_use_cow_cfg(), scheduler=self.sched,
                                    pacer=self.pacer, rank=self.rank, prefetch_all=True, reset_cfg_stats=True, exclude_session_ids=excl_sids,
                                ):
                                    with torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                                        latents, *_ = self.pipeline.bagel.generate_image(
                                            past_key_values=prep["gen_context"]["past_key_values"],
                                            cfg_text_past_key_values=prep["cfg_text_context"]["past_key_values"],
                                            cfg_img_past_key_values=prep["cfg_img_context"]["past_key_values"],
                                            num_timesteps=gp.num_timesteps, timestep_shift=gp.timestep_shift,
                                            cfg_text_scale=gp.cfg_text_scale, cfg_img_scale=gp.cfg_img_scale,
                                            cfg_interval=gp.cfg_interval, cfg_renorm_min=gp.cfg_renorm_min, cfg_renorm_type=gp.cfg_renorm_type,
                                            **prep["generation_input"],
                                            cfg_text_packed_position_ids=prep["cfg_text_packed_position_ids"],
                                            cfg_img_packed_position_ids=prep["cfg_img_packed_position_ids"],
                                            return_trajectory_latents=False, scheduler=self.pipeline.scheduler, scheduler_kwargs=self.pipeline.scheduler_kwargs,
                                        )
                                if preempt_session.calibrated_layer_ms is not None:
                                    self._calibrated_layer_ms_by_hw[hw_key] = preempt_session.calibrated_layer_ms
                                if emit_preempt_ack is not None:
                                    preempt_session.drain(stop_polling_after=True)
                                total_yield_count += preempt_session.yield_count
                                if self.sched is not None:
                                    preempt_yield_ms += float(self.sched.ar_compute_total_ms)
                            break
                        except BaseException as exc:
                            prep = gp = latents = None
                            if dit_attempt < 2 and is_oom_exception(exc):
                                is_vmm_oom = isinstance(exc, VmmOutOfMemoryError)
                                prev_sup = bool(getattr(self, "_suppress_oom_overflow_trim", False))
                                if is_vmm_oom:
                                    self._suppress_oom_overflow_trim = True
                                try:
                                    reclaimed = self._reclaim_cuda_and_vmm_for_oom(
                                        (ctx_id,), exc=exc, allow_kv_swap=use_idle_kv_swap,
                                        kv_target_bytes=(self.available_kv_bytes(for_dit=False) + 2048 * MIB) if dit_attempt == 0 else (1 << 50),
                                        kv_fallback_full=(dit_attempt == 0),
                                        overflow_trim_bytes=(0 if is_vmm_oom else (2048 * MIB if dit_attempt == 0 else 0)),
                                    )
                                finally:
                                    self._suppress_oom_overflow_trim = prev_sup
                                if self._is_strict_vmm_quota_mode():
                                    exp_reclaimed = self._ensure_expert_reload_vmm_headroom(
                                        exclude_ctx_ids=(ctx_id,), wait_for_pins_s=2.0
                                    )
                                    reclaimed = bool(reclaimed or exp_reclaimed > 0)
                                if reclaimed:
                                    continue
                            raise

                    session.drop_cfg_branches()
                    is_1024_img = int(img_shape[0]) >= 1024 or int(img_shape[1]) >= 1024
                    prev_force_scoped = bool(getattr(self, "_force_scoped_vae_once", False))
                    try:
                        if self.vmm is not None and is_cuda and (is_1024_img or vae_bs >= 2):
                            is_quota = bool(getattr(self, "_quota_constrained", False))
                            b2_native_40gb_scope = False
                            if (not is_quota) and vae_bs >= 2 and self.policy.use_scoped_vae and self.pager is not None:
                                free_d_b2 = int(torch.cuda.mem_get_info(self.device)[0])
                                eff_pt_b2 = free_d_b2 + self._cuda_unused_reserved_bytes()
                                b2_pt_thresh = (10240 * MIB) if is_1024_img else (4096 * MIB)
                                if eff_pt_b2 < b2_pt_thresh:
                                    b2_native_40gb_scope = True
                                elif callable(getattr(self, "_should_scope_vae_fn", None)):
                                    pred_fn = self._should_scope_vae_fn
                                    if getattr(pred_fn, "_accepts_vae_shape", False):
                                        b2_native_40gb_scope = bool(
                                            pred_fn(True, height=int(img_shape[0]), width=int(img_shape[1]), batch_size=vae_bs)
                                        )
                                    else:
                                        b2_native_40gb_scope = bool(pred_fn(True))
                            use_arena2_direct = bool(
                                self.policy.use_scoped_vae
                                and (
                                    is_quota
                                    or bool(self._memory_plan.get("arena2_40gb_scoped_vae", False))
                                    or b2_native_40gb_scope
                                )
                            )
                            if use_arena2_direct:
                                if b2_native_40gb_scope:
                                    self._force_scoped_vae_once = True
                                prev_res_1024 = int(getattr(self, "_active_vae_resolution", 512) or 512)
                                prev_bs_1024 = int(getattr(self, "_active_vae_batch_size", 1) or 1)
                                self._active_vae_resolution = max(int(img_shape[0]), int(img_shape[1]))
                                self._active_vae_batch_size = vae_bs
                                try:
                                    if b2_native_40gb_scope and (not is_quota) and (not bool(self._memory_plan.get("arena2_40gb_scoped_vae", False))):
                                        # Native 40 GB `b>=2` Arena-2 Scoped-VAE: lazily materialize host mirror once if
                                        # still None so Arena-3 (`12,544 MiB` clean DiT experts) can be Drop-Clean evicted
                                        # with 0 D2H copy instead of swapping dirty Arena-1 KV to CPU.
                                        arena2_need_b = (9216 * MIB) if is_1024_img else (3584 * MIB)
                                        st_b2 = self.vmm.stats_dict()
                                        vmm_free_b2 = int(st_b2.get("pool_free_bytes", 0))
                                        drv_free_b2 = int(torch.cuda.mem_get_info(self.device)[0])
                                        max_p_b2 = int(getattr(self.vmm, "max_pool_bytes", 0) or 0)
                                        allow_ovf_b2 = bool(getattr(self.vmm, "allow_overflow", getattr(self.policy, "allow_vmm_overflow", True)))
                                        if not allow_ovf_b2:
                                            avail_b2 = vmm_free_b2
                                        elif max_p_b2 > 0:
                                            avail_b2 = vmm_free_b2 + min(max(0, max_p_b2 - int(st_b2.get("pool_total_bytes", 0))), drv_free_b2)
                                        else:
                                            avail_b2 = vmm_free_b2 + drv_free_b2
                                        if (
                                            getattr(self.pager, "mirror", None) is None
                                            and avail_b2 < arena2_need_b
                                            and callable(getattr(self.pager, "materialize_host_mirror_from_vmm", None))
                                        ):
                                            self.pager.materialize_host_mirror_from_vmm()
                                            st_b2 = self.vmm.stats_dict()
                                        evictable_exp_b = int(st_b2.get("expert_unpinned_bytes", 0)) if getattr(self.pager, "mirror", None) is not None else 0
                                        if (avail_b2 + evictable_exp_b) < arena2_need_b:
                                            self._ensure_scoped_vae_vmm_headroom(
                                                max(0, arena2_need_b - evictable_exp_b),
                                                is_decode=True,
                                                exclude_ctx_ids=(ctx_id,),
                                            )
                                    else:
                                        self._ensure_scoped_vae_vmm_headroom(6144 * MIB, is_decode=True, exclude_ctx_ids=(ctx_id,))
                                finally:
                                    self._active_vae_resolution = prev_res_1024
                                    self._active_vae_batch_size = prev_bs_1024
                                if is_quota:
                                    self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
                                else:
                                    free_drv_a2 = int(torch.cuda.mem_get_info(self.device)[0])
                                    unused_pt_a2 = self._cuda_unused_reserved_bytes()
                                    if (free_drv_a2 < 256 * MIB or (free_drv_a2 + unused_pt_a2) < 512 * MIB) and unused_pt_a2 >= 384 * MIB:
                                        self._update_hwm()
                                        torch.cuda.empty_cache()
                            else:
                                is_elastic_unconstrained = (not is_quota) and (
                                    bool(getattr(self.policy, "kv_vmm_only", False)) or (self.pager is not None)
                                )
                                if vae_bs >= 2:
                                    need_drv = (10240 * MIB) if is_1024_img else (4096 * MIB)
                                else:
                                    need_drv = (6144 * MIB) if (self.pager is not None and is_elastic_unconstrained) else ((5632 * MIB) if is_elastic_unconstrained else (5120 * MIB))
                                self._ensure_cuda_driver_headroom_for_dit(need_drv, exclude_ctx_ids=(ctx_id,))
                                if is_elastic_unconstrained:
                                    free_drv_now = int(torch.cuda.mem_get_info(self.device)[0])
                                    unused_pt_now = self._cuda_unused_reserved_bytes()
                                    if (need_drv - (free_drv_now + unused_pt_now)) >= 256 * MIB or free_drv_now < 256 * MIB:
                                        self._release_vmm_overflow_to_driver(max(0, need_drv - free_drv_now))
                                free_drv_post = int(torch.cuda.mem_get_info(self.device)[0])
                                unused_pt_post = self._cuda_unused_reserved_bytes()
                                if ((need_drv - (free_drv_post + unused_pt_post)) >= 256 * MIB or free_drv_post < 256 * MIB) and unused_pt_post >= 384 * MIB:
                                    self._update_hwm()
                                    torch.cuda.empty_cache()
                                # Under native 40 GB lazy host-mirror mode (`pager.mirror is None`), ONLY call
                                # `_ensure_scoped_vae_vmm_headroom` when `_should_scope_vae(True)` actually routes
                                # 1024px batch-1 decode into Arena-2 AND free VMM+driver headroom is genuinely below
                                # the 4,096 MiB batch-1 decode need (avoids spurious idle-KV swaps on 40 GB q=0.40).
                                if (
                                    self.policy.use_scoped_vae
                                    and self.pager is not None
                                    and getattr(self.pager, "mirror", None) is None
                                    and callable(getattr(self, "_should_scope_vae_fn", None))
                                ):
                                    prev_res_1024 = int(getattr(self, "_active_vae_resolution", 512) or 512)
                                    prev_bs_1024 = int(getattr(self, "_active_vae_batch_size", 1) or 1)
                                    self._active_vae_resolution = max(int(img_shape[0]), int(img_shape[1]))
                                    self._active_vae_batch_size = vae_bs
                                    try:
                                        if bool(self._should_scope_vae_fn(True)):
                                            lazy_1024_need_b = 4096 * MIB
                                            st_lazy = self.vmm.stats_dict() if self.vmm is not None else {}
                                            vmm_free_b = int(st_lazy.get("pool_free_bytes", 0))
                                            drv_free_b = int(torch.cuda.mem_get_info(self.device)[0])
                                            allow_ovf_lazy = bool(
                                                getattr(self.vmm, "allow_overflow", getattr(self.policy, "allow_vmm_overflow", True))
                                            )
                                            max_p_b = int(getattr(self.vmm, "max_pool_bytes", 0) or 0)
                                            if not allow_ovf_lazy:
                                                avail_vmm_drv_b = vmm_free_b
                                            elif max_p_b > 0:
                                                grow_b = max(0, max_p_b - int(st_lazy.get("pool_total_bytes", 0)))
                                                avail_vmm_drv_b = vmm_free_b + min(grow_b, drv_free_b)
                                            else:
                                                avail_vmm_drv_b = vmm_free_b + drv_free_b
                                            if avail_vmm_drv_b < lazy_1024_need_b:
                                                prev_cap = getattr(self, "_scoped_vae_growth_cap_bytes", None)
                                                self._scoped_vae_growth_cap_bytes = drv_free_b
                                                try:
                                                    self._ensure_scoped_vae_vmm_headroom(
                                                        lazy_1024_need_b, is_decode=True, exclude_ctx_ids=(ctx_id,)
                                                    )
                                                finally:
                                                    self._scoped_vae_growth_cap_bytes = prev_cap
                                    finally:
                                        self._active_vae_resolution = prev_res_1024
                                        self._active_vae_batch_size = prev_bs_1024
                        elif self.vmm is None and is_cuda and use_idle_kv_swap and vae_bs >= 2:
                            need_non_vmm = (10240 * MIB) if is_1024_img else (4096 * MIB)
                            eff_non_vmm = int(torch.cuda.mem_get_info(self.device)[0]) + self._cuda_unused_reserved_bytes()
                            if eff_non_vmm < need_non_vmm:
                                rem_non_vmm = need_non_vmm - eff_non_vmm
                                if self.evict_idle_kv_to_host(self.available_kv_bytes(for_dit=False) + rem_non_vmm, exclude_ctx_ids=(ctx_id,), for_dit=False) > 0:
                                    self._update_hwm()
                                    torch.cuda.empty_cache()

                        for vae_attempt in range(3):
                            try:
                                vae_decode_ev_pair, vae_decode_wall_ms = self._decode_dit_latents(
                                    session, latents[0], img_shape, want_pil=want_pil, save_tmp_path=save_tmp_path, vae_batch_size=vae_bs
                                )
                                break
                            except BaseException as exc:
                                if vae_attempt < 2 and is_oom_exception(exc):
                                    self._clear_exc_traceback(exc)
                                    gc.collect()
                                    self._drain_pending_releases()
                                    if (
                                        (bool(getattr(self, "_quota_constrained", False)) or vae_bs >= 2)
                                        and self.policy.use_scoped_vae
                                        and self.vmm is not None
                                        and self.pager is not None
                                        and not bool(getattr(self, "_force_scoped_vae_once", False))
                                    ):
                                        self._force_scoped_vae_once = True
                                        if is_cuda and self._cuda_unused_reserved_bytes() >= 128 * MIB:
                                            self._update_hwm()
                                            torch.cuda.empty_cache()
                                        if bool(getattr(self, "_quota_constrained", False)):
                                            self._ensure_scoped_vae_vmm_headroom(4096 * MIB, is_decode=True, exclude_ctx_ids=(ctx_id,))
                                        elif getattr(self.pager, "mirror", None) is None and callable(getattr(self.pager, "materialize_host_mirror_from_vmm", None)):
                                            self.pager.materialize_host_mirror_from_vmm()
                                        continue
                                    if self._reclaim_cuda_and_vmm_for_oom((ctx_id,), exc=exc, allow_kv_swap=use_idle_kv_swap):
                                        continue
                                raise
                    finally:
                        self._force_scoped_vae_once = prev_force_scoped
            finally:
                if is_cuda:
                    try:
                        torch.cuda.current_stream(self.device).synchronize()
                    except Exception:
                        pass
                self._update_hwm()
                self._release_naive_hold(ctx_id)

            d_h2d_ms, d_lyrs, d_h2d_b = self._vmm_h2d_delta(vmm_st0)
            h2d_weight_ms, loaded_layers, h2d_weight_bytes = h2d_weight_ms + d_h2d_ms, loaded_layers + d_lyrs, h2d_weight_bytes + d_h2d_b

            turn_transient_reloads = 0
            if self.pager is not None and self.vmm is not None:
                vmm_st1 = self.vmm.stats_dict()
                evict_tot = (
                    int((vmm_st0 or {}).get("expert_auto_evictions_for_transient", 0))
                    + int((vmm_st0 or {}).get("expert_auto_evictions_for_kv", 0))
                    + int(vmm_st1.get("expert_auto_evictions_for_transient", 0))
                    + int(vmm_st1.get("expert_auto_evictions_for_kv", 0))
                )
                if evict_tot > 0 and (d_lyrs > 0 or loaded_layers > 0):
                    self._transient_expert_reloads += 1
                    self._transient_expert_reload_layers += int(d_lyrs if d_lyrs > 0 else loaded_layers)
                    turn_transient_reloads += 1

            queued_restore = 0
            if self.pager is not None and self.vmm is not None and self.policy.use_scoped_vae and callable(getattr(self.pager, "restore_free_super_layers_async", None)):
                queued_restore = int(self.pager.restore_free_super_layers_async())
                if queued_restore > 0:
                    self._transient_expert_reloads += 1
                    self._transient_expert_reload_layers += int(queued_restore)
                    turn_transient_reloads += 1

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if vae_decode_ev_pair is not None:
                try:
                    vae_ms += float(vae_decode_ev_pair[0].elapsed_time(vae_decode_ev_pair[1]))
                except Exception:
                    vae_ms += vae_decode_wall_ms
            else:
                vae_ms += vae_decode_wall_ms

            if bool(getattr(self.policy, "enable_graceful_admission_control", False)) and bool(getattr(self, "_quota_constrained", False)):
                self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
            self._update_hwm()
            eff_alpha = self.resident_alpha()
            if queued_restore > 0 and self.pager is not None and self.pager.num_layers > 0:
                eff_alpha = min(1.0, eff_alpha + float(queued_restore) / float(self.pager.num_layers))
            return {
                "status": "ok", "ctx_id": ctx_id, "elapsed_ms": round(elapsed_ms, 2), "h2d_weight_ms": round(h2d_weight_ms, 2),
                "loaded_layers": int(loaded_layers), "h2d_weight_bytes": int(h2d_weight_bytes), "vae_ms": round(vae_ms, 2),
                "preempt_yield_ms": round(preempt_yield_ms, 2), "kv_bytes": session.logical_bytes(),
                "resident_alpha": eff_alpha, "kv_free_bytes": self.reported_kv_free_bytes(), "yield_count": total_yield_count,
                "transient_expert_reloads": int(turn_transient_reloads),
            }

    def prepare_stream_send(self, ctx_id: str, include_cfg_dup: bool = False) -> tuple[dict[str, Any], list[Any]]:
        """Pin `ctx_id` in VMM and return zero-copy flat uint8 views & metadata for bounded-chunk NCCL streaming."""
        import torch

        if self._is_cuda_device():
            torch.cuda.set_device(self.device)
        with self._ctx_lock:
            session = self._ctx_store.get(ctx_id)
            if session is not None and session.is_dropped_for_recompute:
                raise NeedsMainThreadRecomputeError(ctx_id)
            if session is not None and session.is_swapped:
                # `ADOPT-3` Direct Swapped-KV Migration (symmetric across all VMM policies, including `kv_vmm_only`):
                # Stream host-swapped VMM KV directly from Host Pinned DRAM -> `dst_gpu` without swap-in.
                allow_direct = bool(
                    getattr(self, "vmm", None) is not None
                    and session._swapped_host_bundle is None
                    and session.main_ctx is not None
                    and callable(getattr(session.main_pkv, "collect_direct_stream_views", None))
                    and callable(getattr(session.main_pkv, "pin_without_swap_in", None))
                )
                if allow_direct:
                    assert session.main_pkv is not None
                    prev_pin, prev_direct = self._active_ctx_pins.get(ctx_id, 0), self._direct_swapped_stream_pins.get(ctx_id, 0)
                    self._active_ctx_pins[ctx_id] = prev_pin + 1
                    self._direct_swapped_stream_pins[ctx_id] = prev_direct + 1
                    session.main_pkv.pin_without_swap_in(True)
                    try:
                        return collect_bagel_stream_views(session, include_cfg_text_dup=include_cfg_dup, device=self.device, allow_vmm_host_swapped=True)
                    except BaseException:
                        if prev_direct <= 0:
                            self._direct_swapped_stream_pins.pop(ctx_id, None)
                        else:
                            self._direct_swapped_stream_pins[ctx_id] = prev_direct
                        if prev_pin <= 0:
                            self._active_ctx_pins.pop(ctx_id, None)
                            session.main_pkv.pin_without_swap_in(False)
                        else:
                            self._active_ctx_pins[ctx_id] = prev_pin
                        raise
                raise NeedsMainThreadRecomputeError(ctx_id)
            self._pin_ctx_id(ctx_id)
            try:
                return collect_bagel_stream_views(self._ensure_ctx_resident(ctx_id), include_cfg_text_dup=include_cfg_dup, device=self.device)
            except BaseException:
                self._unpin_ctx_id(ctx_id)
                raise

    def finish_stream_send(self, ctx_id: str, *, release_ctx: bool = False, stream_ptr: int | None = None) -> None:
        old: BagelSessionContext | None = None
        direct_pins = getattr(self, "_direct_swapped_stream_pins", None)
        with self._ctx_lock:
            direct_cnt = direct_pins.get(ctx_id, 0) if direct_pins is not None else 0
            if direct_cnt > 0 and direct_pins is not None:
                if direct_cnt <= 1:
                    direct_pins.pop(ctx_id, None)
                else:
                    direct_pins[ctx_id] = direct_cnt - 1
                rem = self._active_ctx_pins.get(ctx_id, 1) - 1
                if rem <= 0:
                    self._active_ctx_pins.pop(ctx_id, None)
                    if not release_ctx:
                        sess = self._ctx_store.get(ctx_id)
                        if sess is not None and sess.main_pkv is not None and callable(getattr(sess.main_pkv, "pin_without_swap_in", None)):
                            sess.main_pkv.pin_without_swap_in(False)
                else:
                    self._active_ctx_pins[ctx_id] = rem
                if ctx_id in self._ctx_store:
                    self._ctx_last_used_s[ctx_id] = time.perf_counter()
            else:
                self._unpin_ctx_id(ctx_id)
            if release_ctx:
                self._active_ctx_pins.pop(ctx_id, None)
                if direct_pins is not None:
                    direct_pins.pop(ctx_id, None)
                self._ctx_last_used_s.pop(ctx_id, None)
                self._clear_pending_for_ctx(ctx_id)
                if ctx_id in self._naive_offload_held_ctx_ids:
                    self._release_naive_hold(ctx_id)
                old = self._ctx_store.pop(ctx_id, None)
        if old is not None:
            freed_host_b = old.close(stream_ptr=stream_ptr)
            if freed_host_b > 0:
                with self._ctx_lock:
                    self._kv_host_pinned_bytes = max(0, self._kv_host_pinned_bytes - freed_host_b)

    def _evict_for_incoming_ctx(self, new_ctx_id: str, meta: dict[str, Any]) -> None:
        est_b = int(meta.get("logical_bytes", meta.get("total_bytes", 0)))
        if not (self._auto_idle_kv_swap_enabled() and est_b > 0):
            return
        if self.vmm is not None and not self._quota_constrained:
            avail_dit = self.available_kv_bytes(for_dit=True)
            if avail_dit < est_b:
                self.evict_idle_kv_to_host(est_b, exclude_ctx_ids=(new_ctx_id,), for_dit=True, reclaim_delta_bytes=est_b - avail_dit)
        elif self.available_kv_bytes() < est_b + 512 * MIB:
            self.evict_idle_kv_to_host(est_b + 512 * MIB, exclude_ctx_ids=(new_ctx_id,))

    def prepare_stream_recv(self, new_ctx_id: str, meta: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
        self._drain_pending_releases()
        self.release_context(new_ctx_id)
        self._pin_ctx_id(new_ctx_id)
        try:
            self._evict_for_incoming_ctx(new_ctx_id, meta)
            if bool(getattr(self, "_quota_constrained", False)):
                self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
            main_f, aux_f = self._main_cache_factory(), self._aux_cache_factory()
            try:
                return prealloc_bagel_stream_recv(meta, main_f, aux_f, self.device)
            except BaseException as exc:
                if is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=(new_ctx_id,)):
                    return prealloc_bagel_stream_recv(meta, main_f, aux_f, self.device)
                raise
        except BaseException:
            self._unpin_ctx_id(new_ctx_id)
            raise

    def commit_stream_recv(self, new_ctx_id: str, partial: dict[str, Any], meta: dict[str, Any]) -> int:
        try:
            session = finalize_bagel_stream_recv(partial, meta, aux_cache_factory=self._aux_cache_factory(), use_cow_rebind=self._eff_use_cow_cfg())
            if bool(getattr(self, "_quota_constrained", False)) and session.last_img_u8 is not None and getattr(session.last_img_u8, "is_cuda", False):
                session.last_img_u8 = session.last_img_u8.detach().cpu()
            self._ctx_store[new_ctx_id] = session
            self._update_hwm()
            return session.logical_bytes()
        finally:
            self._unpin_ctx_id(new_ctx_id)

    def abort_stream_recv(self, new_ctx_id: str, partial: dict[str, Any] | None) -> None:
        if partial is not None:
            for k in ("main_ctx", "cfg_text_ctx", "cfg_img_ctx"):
                _close_ctx_vmm_if_any(partial.get(k))
        self._unpin_ctx_id(new_ctx_id)

    def pack_state(self, ctx_id: str, include_cfg_dup: bool = False) -> PackedTransferState:
        with self._pinned_ctx(ctx_id):
            session = self._ensure_ctx_resident(ctx_id)
            try:
                return pack_bagel_multi_context(session, include_cfg_text_dup=include_cfg_dup, device=self.device)
            except BaseException as exc:
                if is_oom_exception(exc):
                    self.reclaim_driver_headroom(max(1024 * MIB, int(session.logical_bytes()) + 512 * MIB), exclude_ctx_ids=(ctx_id,))
                    return pack_bagel_multi_context(session, include_cfg_text_dup=include_cfg_dup, device=self.device)
                raise

    def unpack_state(self, new_ctx_id: str, meta: dict[str, Any], raw_payload: Any) -> int:
        self._drain_pending_releases()
        self.release_context(new_ctx_id)
        with self._pinned_ctx(new_ctx_id):
            self._evict_for_incoming_ctx(new_ctx_id, meta)
            if bool(getattr(self, "_quota_constrained", False)):
                self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
            kw = dict(main_cache_factory=self._main_cache_factory(), aux_cache_factory=self._aux_cache_factory(), use_cow_rebind=self._eff_use_cow_cfg())
            try:
                session = unpack_bagel_multi_context(meta, raw_payload, **kw)
            except BaseException as exc:
                if is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=(new_ctx_id,)):
                    session = unpack_bagel_multi_context(meta, raw_payload, **kw)
                else:
                    raise
            if bool(getattr(self, "_quota_constrained", False)) and session.last_img_u8 is not None and getattr(session.last_img_u8, "is_cuda", False):
                session.last_img_u8 = session.last_img_u8.detach().cpu()
            self._ctx_store[new_ctx_id] = session
            if self._active_ctx_pins.get(new_ctx_id, 0) > 0:
                self._sync_ctx_vmm_activity(new_ctx_id, active=True)
            self._update_hwm()
            return session.logical_bytes()

    def release_context(self, ctx_id: str, *, defrag: bool = True) -> None:
        import torch

        with self._ctx_lock:
            self._active_ctx_pins.pop(ctx_id, None)
            direct_pins = getattr(self, "_direct_swapped_stream_pins", None)
            if direct_pins is not None:
                direct_pins.pop(ctx_id, None)
            self._ctx_last_used_s.pop(ctx_id, None)
            self._clear_pending_for_ctx(ctx_id)
            if ctx_id in self._naive_offload_held_ctx_ids:
                self._release_naive_hold(ctx_id)
            old = self._ctx_store.pop(ctx_id, None)
        if old is not None:
            freed_host_b = old.close()
            if freed_host_b > 0:
                with self._ctx_lock:
                    self._kv_host_pinned_bytes = max(0, self._kv_host_pinned_bytes - freed_host_b)
        if defrag and self._is_cuda_device():
            if self.vmm is None:
                self._update_hwm()
                torch.cuda.empty_cache()
            elif bool(getattr(self, "_quota_constrained", False)):
                self._quota_defrag_pytorch(unused_thresh_bytes=384 * MIB)
            elif self._cuda_unused_reserved_bytes() >= 1024 * MIB and int(torch.cuda.mem_get_info(self.device)[0]) < 512 * MIB:
                self._update_hwm()
                torch.cuda.empty_cache()

    def reset_peak_memory_stats(self) -> None:
        self._kv_host_swap_outs = self._kv_host_swap_ins = self._kv_recompute_evictions = self._kv_recompute_restores = 0
        self._kv_recompute_total_ms = 0.0
        self._spec_loopback_prewarms = self._spec_loopback_aborts = 0
        self._spec_loopback_vae_hits = self._spec_loopback_vit_hits = self._spec_loopback_evictions = 0
        self._transient_expert_reloads = 0
        self._transient_expert_reload_layers = 0
        super().reset_peak_memory_stats()

    def reset_for_new_suite(self) -> float:
        self._clear_all_pending()
        self._release_naive_hold(force=True)
        for cid in [k for k in list(self._ctx_store.keys()) if not k.startswith("__warm_")]:
            self.release_context(cid)
        if not any(s.is_swapped for s in self._ctx_store.values()):
            self._kv_host_pinned_bytes = 0
        self._prepare_vmm_for_suite_reset((self.pager,))
        alpha_now = super().reset_for_new_suite()
        self._finish_suite_reset_coalesce()
        return alpha_now

    def memory_and_vmm_stats(self) -> dict[str, Any]:
        stats = super().memory_and_vmm_stats()
        vmm_st = stats.get("vmm_stats") or {}
        stats["swapped_kv_contexts"] = sum(1 for s in self._ctx_store.values() if s.is_swapped)
        stats["kv_host_swap_outs"] = int(stats["kv_host_swap_outs"]) + self._kv_host_swap_outs
        stats["kv_host_swap_ins"] = int(stats["kv_host_swap_ins"]) + self._kv_host_swap_ins
        stats["kv_host_pinned_bytes"] = int(stats["kv_host_pinned_bytes"]) + self._kv_host_pinned_bytes
        stats["kv_recompute_evictions"] = int(self._kv_recompute_evictions)
        stats["kv_recompute_restores"] = int(self._kv_recompute_restores)
        stats["kv_recompute_total_ms"] = round(float(self._kv_recompute_total_ms), 2)
        stats["spec_loopback_prewarms"] = int(self._spec_loopback_prewarms)
        stats["spec_loopback_aborts"] = int(self._spec_loopback_aborts)
        stats["spec_loopback_vae_hits"] = int(self._spec_loopback_vae_hits)
        stats["spec_loopback_vit_hits"] = int(self._spec_loopback_vit_hits)
        stats["spec_loopback_evictions"] = int(self._spec_loopback_evictions)
        stats["transient_expert_reloads"] = int(self._transient_expert_reloads)
        stats["vmm_expert_reloads_after_eviction"] = int(self._transient_expert_reloads)
        stats["vmm_expert_reload_layers"] = max(
            int(self._transient_expert_reload_layers),
            int(vmm_st.get("expert_prefetch_layers_completed", 0)),
        )
        stats["vmm_expert_h2d_bytes"] = int(vmm_st.get("expert_h2d_bytes_total", 0))
        return stats

    def close(self) -> None:
        self._stop_nvml_poller()
        self._clear_all_pending()
        self._release_naive_hold(force=True)
        for cid in list(self._ctx_store.keys()):
            self.release_context(cid)
        if self.interceptor is not None:
            self.interceptor.uninstall()
        self._close_gpu_resources()


class VllmOmniBagelAdapter:
    """Narrow `ModelBackendAdapter` + `StreamTransferBackend` for `BAGEL-7B-MoT` plugged into `UnifiedModelRuntime`.

    Hot AR (`decode_ar_batch`) and DiT (`execute_dit`) paths bind directly to the underlying BAGEL execution
    methods with zero extra per-layer or per-token Python call frames.
    """

    def __init__(
        self,
        rank: int,
        policy: Any,
        model_dir: Path | str | None = None,
        bench_root: Path | str | None = None,
        numa_node: int = 0,
        *,
        pipeline: Any | None = None,
        naive_cache_cls: type | None = None,
        device: Any | None = None,
        device_index: int | None = None,
        cuda_probe: GpuDeviceProbe | None = None,
    ) -> None:
        self._inner = BagelCPTGAdapter(
            rank=rank,
            policy=policy,
            model_dir=model_dir,
            bench_root=bench_root,
            numa_node=numa_node,
            pipeline=pipeline,
            naive_cache_cls=naive_cache_cls,
            device=device,
            device_index=device_index,
            cuda_probe=cuda_probe,
            _skip_partition_init=True,
        )
        self._manifest = BackendManifest(
            architecture="tight_mot",
            model_family="bagel",
            num_expert_layers=int(self._inner.num_expert_layers),
            supports_vmm_kv_cache=True,
            supports_stream_transfer=True,
            supports_cow_cfg=True,
            supports_gpu_loopback=True,
            quota_reserve_kind="bagel",
        )
        self._hooks: RuntimeMemoryHooks | None = None

    @property
    def manifest(self) -> BackendManifest:
        return self._manifest

    @property
    def pipeline(self) -> Any:
        return self._inner.pipeline

    @property
    def interceptor(self) -> Any:
        return self._inner.interceptor

    def build_partition_specs(self, policy: Any, role: str) -> tuple[Any, ...]:
        if getattr(self._inner.pipeline.bagel, "language_model", None) is None:
            return ()
        gen_spec = build_bagel_expert_partition(
            self._inner.pipeline,
            role="generation",
            super_handle_mib=policy.super_handle_mib,
            wrap_vae=policy.use_scoped_vae,
            vae_encode_restore="sync",
        )
        is_static_fission = getattr(policy, "routing_mode", "") in ("static_nccl_fission", "twostage_shm")
        if is_static_fission and role == "gen":
            self._inner._drop_unused_gen_rank_modules()
        return (gen_spec,)

    def bind(self, hooks: RuntimeMemoryHooks, policy: Any) -> None:
        self._hooks = hooks
        inner = self._inner
        inner.policy = policy
        inner.device = hooks.device
        inner._cuda_probe = hooks.device_probe
        inner.vmm = hooks.vmm
        inner.pager = hooks.pager
        inner.naive_offloader = hooks.naive_offloader
        inner.pacer = hooks.pacer
        inner._quota_constrained = bool(hooks.quota_constrained)
        inner._memory_plan = dict(hooks.memory_plan)
        inner._vmm_initial_pool_mib = float(hooks.memory_plan.get("vmm_physical_pool_mib", 0.0) or 0.0)
        inner._release_drain_cb = hooks.drain_pending_releases

        if inner.interceptor is not None:
            if hooks.pager is not None:
                inner.interceptor.bind_pager(hooks.pager)
            if inner._eff_use_cow_cfg():
                inner.interceptor.enable_shared_prefix_cfg(
                    min_shared_tokens=32,
                    allow_cascade_split=bool(getattr(policy, "allow_cascade_cfg_split", False)),
                )
            if bool(getattr(policy, "batch_invariant_decode", False)) or bool(getattr(policy, "strict_lossless", False)):
                inner.interceptor.set_batch_invariant_decode(True)

        if getattr(policy, "preemption_mode", "non_preemptive") != "non_preemptive":
            init_ar_ms = max(51.0, float(policy.ar_tpot_slo_ms) / max(float(policy.slo_scale_k), 1.0))
            inner.sched = UnifiedPreemptiveScheduler(
                inner.pipeline,
                mode=policy.preemption_mode,
                tpot_slo_ms=policy.ar_tpot_slo_ms,
                guard_ms=22.0,
                init_layer_ms=10.5,
                init_ar_step_ms=init_ar_ms,
                pager=hooks.pager,
                max_microbatch_cap=max(1, int(getattr(policy, "max_ar_batch_size", 8))),
            )

        if hooks.pager is not None and hooks.vmm is not None and bool(getattr(policy, "use_scoped_vae", False)) and hasattr(hooks.pager, "set_scope_vae_gate"):
            inner._active_vae_resolution = 512
            inner._active_vae_batch_size = 1
            enable_40gb_arena2_vae = bool(hooks.memory_plan.get("arena2_40gb_scoped_vae", False))
            probe = hooks.device_probe

            def _should_scope_vae(
                is_decode: bool,
                *,
                height: int | None = None,
                width: int | None = None,
                batch_size: int | None = None,
            ) -> bool:
                if enable_40gb_arena2_vae or not probe.is_cuda or getattr(inner, "_force_scoped_vae_once", False):
                    return True
                eff_res = (
                    max(int(height or 0), int(width or 0))
                    if (height is not None or width is not None)
                    else int(getattr(inner, "_active_vae_resolution", 512) or 512)
                )
                eff_batch = max(
                    1,
                    int(batch_size) if batch_size is not None else int(getattr(inner, "_active_vae_batch_size", 1) or 1),
                )
                if inner._quota_constrained:
                    if eff_batch >= 2:
                        return True
                    pt_cap_mib = float(inner._memory_plan.get("pytorch_cap_mib") or 0.0)
                    if pt_cap_mib <= 0.0:
                        return True
                    pt_cap_b = int(pt_cap_mib * MIB)
                    thresh_b = ((4480 if eff_res >= 1024 else 3584) if is_decode else (3072 if eff_res >= 1024 else 2304)) * MIB
                    res_b = int(probe.memory_reserved())
                    if (pt_cap_b - res_b) >= thresh_b:
                        return False
                    alloc_b = int(probe.memory_allocated())
                    if (pt_cap_b - alloc_b) >= thresh_b:
                        if (res_b - alloc_b) >= 128 * MIB:
                            hooks.update_hwm()
                            probe.empty_cache()
                        return (pt_cap_b - int(probe.memory_reserved())) < thresh_b
                    return True
                thresh_b = (3072 if not is_decode else (7680 if eff_batch >= 2 else (5632 if eff_res >= 1024 else 3584))) * MIB
                free_d = int(probe.mem_get_info()[0])
                unused_b = max(0, int(probe.memory_reserved()) - int(probe.memory_allocated()))
                return (free_d + unused_b) < thresh_b

            _should_scope_vae._accepts_vae_shape = True  # type: ignore[attr-defined]
            inner._should_scope_vae_fn = _should_scope_vae
            hooks.pager.set_scope_vae_gate(_should_scope_vae)

    def warmup(self) -> None:
        self._inner.warmup()

    def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int:
        return self._inner.prepare_turn(ctx_id, cmd)

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._inner.decode_ar_batch(batch_cmds)

    def execute_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        *,
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        return self._inner.generate_dit(
            ctx_id,
            cmd,
            poll_preempt_cmds=poll_preempt_cmds,
            emit_preempt_ack=emit_preempt_ack,
        )

    def export_transfer_views(
        self,
        ctx_id: str,
        *,
        include_cfg_dup: bool,
        streaming: bool,
    ) -> TransferViewLease:
        inner = self._inner
        session = inner._ctx_store.get(ctx_id)
        if streaming:
            if session is not None and session.is_dropped_for_recompute:
                raise NeedsMainThreadRecomputeError(ctx_id)
            if session is not None and session.is_swapped:
                allow_direct = bool(
                    inner.vmm is not None
                    and session._swapped_host_bundle is None
                    and session.main_ctx is not None
                    and callable(getattr(session.main_pkv, "collect_direct_stream_views", None))
                    and callable(getattr(session.main_pkv, "pin_without_swap_in", None))
                )
                if not allow_direct:
                    raise NeedsMainThreadRecomputeError(ctx_id)
                assert session.main_pkv is not None
                pkv = session.main_pkv
                pkv.pin_without_swap_in(True)
                try:
                    meta, views = collect_bagel_stream_views(
                        session,
                        include_cfg_text_dup=bool(include_cfg_dup),
                        device=inner.device,
                        allow_vmm_host_swapped=True,
                    )
                except BaseException:
                    pkv.pin_without_swap_in(False)
                    raise
                return TransferViewLease(
                    meta=meta,
                    views=views,
                    is_host_swapped=True,
                    abort=lambda: pkv.pin_without_swap_in(False),
                )
        res_session = inner._ensure_ctx_resident(ctx_id)
        meta, views = collect_bagel_stream_views(
            res_session,
            include_cfg_text_dup=bool(include_cfg_dup),
            device=inner.device,
        )
        return TransferViewLease(meta=meta, views=views, is_host_swapped=False)

    def import_transfer_views(
        self,
        new_ctx_id: str,
        meta: dict[str, Any],
        raw_payload: Any = None,
        *,
        streaming: bool,
    ) -> TransferViewLease:
        inner = self._inner
        if streaming or raw_payload is None:
            partial, views = prealloc_bagel_stream_recv(
                meta,
                inner._main_cache_factory(),
                inner._aux_cache_factory(),
                inner.device,
            )

            def _commit_stream() -> int:
                session = finalize_bagel_stream_recv(
                    partial,
                    meta,
                    aux_cache_factory=inner._aux_cache_factory(),
                    use_cow_rebind=inner._eff_use_cow_cfg(),
                )
                if bool(getattr(inner, "_quota_constrained", False)) and session.last_img_u8 is not None and getattr(session.last_img_u8, "is_cuda", False):
                    session.last_img_u8 = session.last_img_u8.detach().cpu()
                inner._ctx_store[new_ctx_id] = session
                return int(session.logical_bytes())

            def _abort_stream() -> None:
                for k in ("main_ctx", "cfg_text_ctx", "cfg_img_ctx"):
                    _close_ctx_vmm_if_any(partial.get(k))

            return TransferViewLease(meta=dict(meta), views=views, commit=_commit_stream, abort=_abort_stream)

        session = unpack_bagel_multi_context(
            meta,
            raw_payload,
            main_cache_factory=inner._main_cache_factory(),
            aux_cache_factory=inner._aux_cache_factory(),
            use_cow_rebind=inner._eff_use_cow_cfg(),
        )

        def _commit_packed() -> int:
            if bool(getattr(inner, "_quota_constrained", False)) and session.last_img_u8 is not None and getattr(session.last_img_u8, "is_cuda", False):
                session.last_img_u8 = session.last_img_u8.detach().cpu()
            inner._ctx_store[new_ctx_id] = session
            return int(session.logical_bytes())

        def _abort_packed() -> None:
            session.close()

        return TransferViewLease(meta=dict(meta), views=[], commit=_commit_packed, abort=_abort_packed)

    def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]:
        inner = self._inner
        session = inner._ctx_store.get(ctx_id)
        if session is None or not session.has_live_main_kv():
            return 0, False
        if mode == "recompute":
            reclaimed = int(session.drop_for_recompute(device=inner.device))
            if reclaimed > 0:
                inner._kv_recompute_evictions += 1
            return reclaimed, False
        reclaimed, used_bundle = session.swap_out(vmm=inner.vmm, use_cow=inner._eff_use_cow_cfg())
        return int(reclaimed), bool(used_bundle)

    def restore_context(self, ctx_id: str) -> bool:
        inner = self._inner
        session = inner._ctx_store.get(ctx_id)
        if session is None or (not session.is_swapped and not session.is_dropped_for_recompute):
            return False
        inner._ensure_ctx_resident(ctx_id)
        return True

    def release_context(self, ctx_id: str, *, stream_ptr: int | None = None) -> int:
        inner = self._inner
        with inner._ctx_lock:
            inner._active_ctx_pins.pop(ctx_id, None)
            inner._direct_swapped_stream_pins.pop(ctx_id, None)
            inner._ctx_last_used_s.pop(ctx_id, None)
            inner._clear_pending_for_ctx(ctx_id)
            if ctx_id in inner._naive_offload_held_ctx_ids:
                inner._release_naive_hold(ctx_id)
            old = inner._ctx_store.pop(ctx_id, None)
        if old is None:
            return 0
        return int(old.close(stream_ptr=stream_ptr))

    def has_context(self, ctx_id: str) -> bool:
        return ctx_id in self._inner._ctx_store

    def context_ids(self) -> list[str]:
        return list(self._inner._ctx_store.keys())

    def context_logical_bytes(self, ctx_id: str) -> int:
        session = self._inner._ctx_store.get(ctx_id)
        return int(session.logical_bytes()) if session is not None else 0

    def context_is_swapped(self, ctx_id: str) -> bool:
        session = self._inner._ctx_store.get(ctx_id)
        return bool(session.is_swapped) if session is not None else False

    def clear_all_speculative_loopback_caches(self, exclude_ctx_ids: Iterable[str] = ()) -> int:
        return int(self._inner.clear_all_speculative_loopback_caches(exclude_ctx_ids=exclude_ctx_ids))

    def speculative_prewarm_loopback(
        self,
        ctx_id: str,
        *,
        abort_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        return self._inner.speculative_prewarm_loopback(ctx_id, abort_check=abort_check)

    def extra_stats(self) -> dict[str, Any]:
        inner = self._inner
        return {
            "kv_recompute_evictions": int(inner._kv_recompute_evictions),
            "kv_recompute_restores": int(inner._kv_recompute_restores),
            "kv_recompute_total_ms": round(float(inner._kv_recompute_total_ms), 2),
            "spec_loopback_prewarms": int(inner._spec_loopback_prewarms),
            "spec_loopback_aborts": int(inner._spec_loopback_aborts),
            "spec_loopback_vae_hits": int(inner._spec_loopback_vae_hits),
            "spec_loopback_vit_hits": int(inner._spec_loopback_vit_hits),
            "spec_loopback_evictions": int(inner._spec_loopback_evictions),
            "transient_expert_reloads": int(inner._transient_expert_reloads),
            "vmm_expert_reloads_after_eviction": int(inner._transient_expert_reloads),
            "vmm_expert_reload_layers": int(inner._transient_expert_reload_layers),
        }

    def reset_extra_stats(self) -> None:
        inner = self._inner
        inner._kv_host_swap_outs = inner._kv_host_swap_ins = 0
        inner._kv_recompute_evictions = inner._kv_recompute_restores = 0
        inner._kv_recompute_total_ms = 0.0
        inner._spec_loopback_prewarms = inner._spec_loopback_aborts = 0
        inner._spec_loopback_vae_hits = inner._spec_loopback_vit_hits = inner._spec_loopback_evictions = 0
        inner._transient_expert_reloads = 0
        inner._transient_expert_reload_layers = 0

    def close(self) -> None:
        inner = self._inner
        inner._clear_all_pending()
        inner._release_naive_hold(force=True)
        for cid in list(inner._ctx_store.keys()):
            self.release_context(cid)
        if inner.interceptor is not None:
            inner.interceptor.uninstall()
        inner.pager = None
        inner.naive_offloader = None
        inner.fission_dropper = None
        inner.vmm = None
