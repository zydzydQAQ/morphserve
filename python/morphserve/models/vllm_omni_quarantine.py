"""Quarantined `vllm-omni 0.30.0` compatibility, BAGEL loader, and runtime hook bridge.

This is the sole non-`bench/` module permitted to import `vllm` or `vllm_omni`
(enforced by `tests/python/test_vllm_omni_quarantine.py`). All upstream `vllm-omni 0.30.0`
types, ViT compatibility patches, and attention metadata providers are resolved once here
and injected into Layer 3/4 modules with zero per-layer import overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Sequence

from morphserve.kernels.cfg_prefix_attn import AttnKernelHooks, register_attn_kernel_hooks


class _FallbackNaiveCache:
    """Minimal pure-Python `NaiveCache` fallback used when `vllm_omni` is absent (offline CPU TDD)."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = int(num_layers)
        self.key_cache: dict[int, Any] = {lidx: None for lidx in range(self.num_layers)}
        self.value_cache: dict[int, Any] = {lidx: None for lidx in range(self.num_layers)}
        self.key_values_lens: list[int] | None = None

    @staticmethod
    def merge(caches: Sequence[Any]) -> Any:
        return list(caches)

    @classmethod
    def from_object(cls, obj: Any) -> Any:
        return obj


@dataclass
class _FallbackNavitOutput:
    packed_query_sequence: Any
    past_key_values: Any


class _FallbackSamplingParams:
    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


@dataclass(frozen=True, slots=True)
class KvCacheCompat:
    """Compat bridge injected into Layer 4 `VmmNaiveCache` (zero `vllm_omni` imports in `vmm/`)."""

    base_cls: type
    merge_fn: Callable[[Sequence[Any]], Any]
    from_object_fn: Callable[[Any], Any]


@dataclass(frozen=True, slots=True)
class BagelVllmOmniTypes:
    naive_cache_cls: type
    navit_output_cls: type
    sampling_params_cls: type
    attn_metadata_cls: type | None
    has_vllm_omni: bool


@dataclass(frozen=True, slots=True)
class BagelCompatHooks:
    kv_compat: KvCacheCompat
    attn_hooks: AttnKernelHooks
    make_navit_output: Callable[[Any, Any], Any]
    make_sampling_params: Callable[..., Any]
    install_merge_hook: Callable[[Callable[[Sequence[Any], Callable[[Sequence[Any]], Any]], Any]], None]


_CACHED_TYPES: BagelVllmOmniTypes | None = None
_CFG_PROVIDERS_REGISTERED: bool = False
_ORIG_NAIVE_MERGE: Callable[[Sequence[Any]], Any] | None = None
_KV_COMPAT_BY_BASE_CLS: dict[type, KvCacheCompat] = {}


def build_kv_compat(base_cls: type) -> KvCacheCompat:
    """Build a cached `KvCacheCompat` whose `merge_fn` dynamically resolves `base_cls.merge` (survives late merge hooks)."""
    cached = _KV_COMPAT_BY_BASE_CLS.get(base_cls)
    if cached is not None:
        return cached

    def _dynamic_merge(caches: Sequence[Any]) -> Any:
        fn = getattr(base_cls, "merge", _FallbackNaiveCache.merge)
        return fn(caches)

    def _dynamic_from_object(obj: Any) -> Any:
        fn = getattr(base_cls, "from_object", _FallbackNaiveCache.from_object)
        return fn(obj)

    compat = KvCacheCompat(base_cls=base_cls, merge_fn=_dynamic_merge, from_object_fn=_dynamic_from_object)
    _KV_COMPAT_BY_BASE_CLS[base_cls] = compat
    return compat


def resolve_bagel_types(*, fallback_only: bool = False) -> BagelVllmOmniTypes:
    """Resolve `vllm-omni 0.30.0` BAGEL types once, falling back cleanly when `vllm_omni` is absent."""
    global _CACHED_TYPES
    if fallback_only:
        return BagelVllmOmniTypes(
            naive_cache_cls=_FallbackNaiveCache,
            navit_output_cls=_FallbackNavitOutput,
            sampling_params_cls=_FallbackSamplingParams,
            attn_metadata_cls=None,
            has_vllm_omni=False,
        )
    if _CACHED_TYPES is not None:
        return _CACHED_TYPES

    has_omni = False
    try:
        from vllm_omni.diffusion.models.bagel.bagel_transformer import (
            BaseNavitOutputWithPast,
            NaiveCache,
        )

        naive_cls: type = NaiveCache
        navit_cls: type = BaseNavitOutputWithPast
        has_omni = True
    except ImportError:
        naive_cls = _FallbackNaiveCache
        navit_cls = _FallbackNavitOutput

    try:
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams

        sp_cls: type = OmniDiffusionSamplingParams
    except ImportError:
        sp_cls = _FallbackSamplingParams

    try:
        from vllm_omni.diffusion.attention.backends.abstract import (
            AttentionMetadata as DiffusionAttentionMetadata,
        )

        attn_meta_cls: type | None = DiffusionAttentionMetadata
    except ImportError:
        attn_meta_cls = None

    _CACHED_TYPES = BagelVllmOmniTypes(
        naive_cache_cls=naive_cls,
        navit_output_cls=navit_cls,
        sampling_params_cls=sp_cls,
        attn_metadata_cls=attn_meta_cls,
        has_vllm_omni=has_omni,
    )
    return _CACHED_TYPES


def register_cfg_attn_providers() -> AttnKernelHooks:
    """Register pre-bound `vllm_omni` FA2 provider and `AttentionMetadata` factory in `cfg_prefix_attn`."""
    global _CFG_PROVIDERS_REGISTERED
    types = resolve_bagel_types()
    meta_cls = types.attn_metadata_cls
    meta_factory = (lambda **kwargs: meta_cls(**kwargs)) if meta_cls is not None else None
    fa2_mods = ("vllm_omni.diffusion.attention.backends.utils.fa", "flash_attn", "vllm.vllm_flash_attn")
    register_attn_kernel_hooks(attn_meta_factory=meta_factory, fa2_module_names=fa2_mods)
    _CFG_PROVIDERS_REGISTERED = True
    return AttnKernelHooks(attn_meta_factory=meta_factory, fa2_module_names=fa2_mods)


def ensure_cfg_attn_providers_registered() -> None:
    if not _CFG_PROVIDERS_REGISTERED:
        register_cfg_attn_providers()


def install_naive_cache_merge_hook(
    dispatcher: Callable[[Sequence[Any], Callable[[Sequence[Any]], Any]], Any],
) -> None:
    """Install one idempotent merge hook on `NaiveCache` (no cross-instance clobber)."""
    global _ORIG_NAIVE_MERGE
    if _ORIG_NAIVE_MERGE is not None:
        return
    types = resolve_bagel_types()
    if not types.has_vllm_omni:
        return
    naive_cls = types.naive_cache_cls
    orig = naive_cls.merge
    _ORIG_NAIVE_MERGE = orig

    def _dispatched_merge(caches: Sequence[Any]) -> Any:
        return dispatcher(caches, orig)

    naive_cls.merge = staticmethod(_dispatched_merge)


def build_bagel_compat_hooks(fallback_cache_cls: type | None = None) -> BagelCompatHooks:
    """Resolve and pre-bind all `vllm-omni` BAGEL runtime hooks once (zero per-layer import overhead)."""
    ensure_cfg_attn_providers_registered()
    types = resolve_bagel_types()
    base_cls = types.naive_cache_cls if types.has_vllm_omni else (fallback_cache_cls or types.naive_cache_cls)
    kv_compat = build_kv_compat(base_cls)

    meta_cls = types.attn_metadata_cls
    attn_hooks = AttnKernelHooks(
        attn_meta_factory=(lambda **kwargs: meta_cls(**kwargs)) if meta_cls is not None else None,
        fa2_module_names=("vllm_omni.diffusion.attention.backends.utils.fa", "flash_attn", "vllm.vllm_flash_attn"),
    )
    navit_cls = types.navit_output_cls
    sp_cls = types.sampling_params_cls
    return BagelCompatHooks(
        kv_compat=kv_compat,
        attn_hooks=attn_hooks,
        make_navit_output=lambda seq, pkv: navit_cls(packed_query_sequence=seq, past_key_values=pkv),
        make_sampling_params=lambda **kwargs: sp_cls(**kwargs),
        install_merge_hook=install_naive_cache_merge_hook,
    )


def patch_bagel_vit(pipeline: Any) -> None:
    """Fix upstream `vllm-omni 0.30.0` `BagelPipeline` ViT patchify (`nhwpqc`) and missing `post_layernorm`."""
    try:
        import vllm_omni.diffusion.models.bagel.bagel_transformer as bt
    except ImportError:
        bt = None

    if bt is not None and not getattr(bt, "_morphserve_patchify_pqc_patched", False):
        import torch

        def _bagel_patchify_pqc(imgs: Any, p: int) -> Any:
            is_batch = imgs.ndim == 4
            if not is_batch:
                imgs = imgs.unsqueeze(0)
            x = imgs.reshape(imgs.shape[0], 3, imgs.shape[2] // p, p, imgs.shape[3] // p, p)
            x = torch.einsum("nchpwq->nhwpqc", x).reshape(imgs.shape[0], -1, 3 * p * p)
            return x if is_batch else x.squeeze(0)

        bt.patchify = _bagel_patchify_pqc
        bt._morphserve_patchify_pqc_patched = True

    bagel = getattr(pipeline, "bagel", None)
    vit_model = getattr(bagel, "vit_model", None) if bagel is not None else None
    post_ln = getattr(getattr(vit_model, "vision_model", None), "post_layernorm", None) if vit_model is not None else None
    if vit_model is not None and post_ln is not None and not getattr(vit_model, "_morphserve_post_ln_patched", False):
        orig_fwd = vit_model.forward
        vit_model.forward = lambda *args, **kwargs: post_ln(orig_fwd(*args, **kwargs))
        vit_model._morphserve_post_ln_patched = True


def load_bagel_pipeline(model_dir: Path, device_index: int = 0) -> Any:
    """Canonical BAGEL-7B-MoT single-GPU `vllm-omni 0.30.0` pipeline loader."""
    import torch

    device = torch.device(f"cuda:{device_index}")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    from vllm.config import set_current_vllm_config
    from vllm.config.load import LoadConfig
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
    from vllm_omni.platforms import current_omni_platform

    current_omni_platform.set_device(device)
    od_config = OmniDiffusionConfig(
        model=str(model_dir),
        model_class_name="BagelPipeline",
        dtype=torch.bfloat16,
        num_gpus=1,
        distributed_executor_backend="uni",
        trust_remote_code=True,
        enforce_eager=True,
    )
    vllm_config = create_diffusion_vllm_config(device, od_config)
    current_omni_platform.init_diffusion_worker_vllm_config(vllm_config)
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    init_file = Path(tempfile.gettempdir()) / f"morphserve-bagel-{os.getpid()}-{time.time_ns()}"
    try:
        with set_forward_context(vllm_config=vllm_config, omni_diffusion_config=od_config), set_current_vllm_config(vllm_config):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{init_file.as_posix()}",
                local_rank=device_index,
            )
            current_omni_platform.set_device(device)
            pc = od_config.parallel_config
            initialize_model_parallel(
                data_parallel_size=pc.data_parallel_size,
                cfg_parallel_size=pc.cfg_parallel_size,
                sequence_parallel_size=pc.sequence_parallel_size,
                ulysses_degree=pc.ulysses_degree,
                ring_degree=pc.ring_degree,
                allgather_degree=pc.allgather_degree,
                tensor_parallel_size=pc.tensor_parallel_size,
                pipeline_parallel_size=pc.pipeline_parallel_size,
                fully_shard_degree=pc.hsdp_shard_size if pc.use_hsdp else 1,
                enable_expert_parallel=pc.enable_expert_parallel,
                use_hsdp=pc.use_hsdp,
            )
            pipeline = loader.load_model(load_device=f"cuda:{device_index}")
    finally:
        try:
            init_file.unlink(missing_ok=True)
        except OSError:
            pass
    patch_bagel_vit(pipeline)
    ensure_cfg_attn_providers_registered()
    pipeline.eval()
    return pipeline


__all__ = [
    "BagelCompatHooks",
    "BagelVllmOmniTypes",
    "KvCacheCompat",
    "_FallbackNaiveCache",
    "_FallbackNavitOutput",
    "_FallbackSamplingParams",
    "build_bagel_compat_hooks",
    "build_kv_compat",
    "ensure_cfg_attn_providers_registered",
    "install_naive_cache_merge_hook",
    "load_bagel_pipeline",
    "patch_bagel_vit",
    "register_cfg_attn_providers",
    "resolve_bagel_types",
]
