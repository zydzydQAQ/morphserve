"""Quarantined `vllm-omni 0.30.0` compatibility & BAGEL loader bridge.

Sole module inside `python/crossfade/` permitted to import `vllm` or `vllm_omni`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import atexit
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import time
from typing import Any

from ..kernels.cfg_prefix_attn import AttnKernelHooks, register_attn_kernel_hooks


class FallbackNaiveCache:
    """Minimal pure-Python `NaiveCache` fallback when `vllm_omni` is absent."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = int(num_layers)
        self.key_cache: dict[int, Any] = {l: None for l in range(self.num_layers)}
        self.value_cache: dict[int, Any] = {l: None for l in range(self.num_layers)}
        self.key_values_lens: list[int] | None = None

    @staticmethod
    def merge(caches: Sequence[Any]) -> Any:
        return list(caches)

    @classmethod
    def from_object(cls, obj: Any) -> Any:
        return obj


@dataclass
class FallbackNavitOutput:
    """Pure-Python fallback for `vllm_omni`'s `BaseNavitOutputWithPast`."""

    packed_query_sequence: Any
    past_key_values: Any


class FallbackSamplingParams:
    """Pure-Python fallback for `OmniDiffusionSamplingParams`."""

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


@dataclass(frozen=True)
class BagelOmniTypes:
    naive_cache_cls: type
    navit_output_cls: type
    sampling_params_cls: type
    attn_metadata_cls: type | None
    has_vllm_omni: bool


_CACHED_TYPES: BagelOmniTypes | None = None
_CFG_PROVIDERS_REGISTERED: bool = False
_ORIG_MERGE: Callable[[Sequence[Any]], Any] | None = None


def resolve_bagel_types(*, fallback_only: bool = False) -> BagelOmniTypes:
    """Resolve `vllm_omni` BAGEL types once with clean offline fallback."""
    global _CACHED_TYPES
    if fallback_only:
        return BagelOmniTypes(
            naive_cache_cls=FallbackNaiveCache,
            navit_output_cls=FallbackNavitOutput,
            sampling_params_cls=FallbackSamplingParams,
            attn_metadata_cls=None,
            has_vllm_omni=False,
        )
    if _CACHED_TYPES is not None:
        return _CACHED_TYPES

    has_omni = False
    try:
        from vllm_omni.diffusion.models.bagel.bagel_transformer import (  # type: ignore
            BaseNavitOutputWithPast,
            NaiveCache,
        )

        naive_cls: type = NaiveCache
        navit_cls: type = BaseNavitOutputWithPast
        has_omni = True
    except ImportError:
        naive_cls = FallbackNaiveCache
        navit_cls = FallbackNavitOutput

    try:
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams  # type: ignore

        sp_cls: type = OmniDiffusionSamplingParams
    except ImportError:
        sp_cls = FallbackSamplingParams

    try:
        from vllm_omni.diffusion.attention.backends.abstract import (  # type: ignore
            AttentionMetadata as DiffusionAttentionMetadata,
        )

        attn_meta_cls: type | None = DiffusionAttentionMetadata
    except ImportError:
        attn_meta_cls = None

    _CACHED_TYPES = BagelOmniTypes(
        naive_cache_cls=naive_cls,
        navit_output_cls=navit_cls,
        sampling_params_cls=sp_cls,
        attn_metadata_cls=attn_meta_cls,
        has_vllm_omni=has_omni,
    )
    return _CACHED_TYPES


def register_cfg_attn_providers() -> AttnKernelHooks:
    """Register `vllm_omni` FA2 provider and `AttentionMetadata` factory in `cfg_prefix_attn`."""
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


def make_navit_output(packed_query_sequence: Any, past_key_values: Any) -> Any:
    cls = resolve_bagel_types().navit_output_cls
    return cls(packed_query_sequence=packed_query_sequence, past_key_values=past_key_values)


def make_sampling_params(**kwargs: Any) -> Any:
    cls = resolve_bagel_types().sampling_params_cls
    return cls(**kwargs)


def install_naive_cache_merge_hook(
    dispatcher: Callable[[Sequence[Any], Callable[[Sequence[Any]], Any]], Any],
) -> None:
    """Install one idempotent merge hook on `NaiveCache.merge` for E1 LECP CoW CFG sharing."""
    global _ORIG_MERGE
    if _ORIG_MERGE is not None:
        return
    types = resolve_bagel_types()
    if not types.has_vllm_omni:
        return
    orig = types.naive_cache_cls.merge
    _ORIG_MERGE = orig
    types.naive_cache_cls.merge = staticmethod(lambda caches: dispatcher(caches, orig))


def patch_bagel_vit(pipeline: Any) -> None:
    """Fix upstream `vllm-omni 0.30.0` ViT `nhwpqc` patchify and missing `post_layernorm`."""
    try:
        import vllm_omni.diffusion.models.bagel.bagel_transformer as bt  # type: ignore
    except ImportError:
        bt = None

    if bt is not None and not getattr(bt, "_cf_patchify_fixed", False):
        import torch

        def _patchify_pqc(imgs: Any, p: int) -> Any:
            is_batch = imgs.ndim == 4
            if not is_batch:
                imgs = imgs.unsqueeze(0)
            x = imgs.reshape(imgs.shape[0], 3, imgs.shape[2] // p, p, imgs.shape[3] // p, p)
            x = torch.einsum("nchpwq->nhwpqc", x).reshape(imgs.shape[0], -1, 3 * p * p)
            return x if is_batch else x.squeeze(0)

        bt.patchify = _patchify_pqc
        bt._cf_patchify_fixed = True

    vit = getattr(getattr(pipeline, "bagel", None), "vit_model", None)
    post_ln = getattr(getattr(vit, "vision_model", None), "post_layernorm", None) if vit is not None else None
    if vit is not None and post_ln is not None and not getattr(vit, "_cf_post_ln_fixed", False):
        orig_fwd = vit.forward
        vit.forward = lambda *args, **kwargs: post_ln(orig_fwd(*args, **kwargs))
        vit._cf_post_ln_fixed = True


def load_bagel_pipeline(model_dir: Path, device_index: int = 0) -> Any:
    """Load BAGEL-7B-MoT single-GPU pipeline via quarantined `vllm-omni 0.30.0` loader."""
    import torch
    from vllm.config import set_current_vllm_config  # type: ignore
    from vllm.config.load import LoadConfig  # type: ignore
    from vllm_omni.diffusion.data import OmniDiffusionConfig  # type: ignore
    from vllm_omni.diffusion.distributed.parallel_state import (  # type: ignore
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context  # type: ignore
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader  # type: ignore
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config  # type: ignore
    from vllm_omni.platforms import current_omni_platform  # type: ignore

    device = torch.device(f"cuda:{device_index}")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    current_omni_platform.set_device(device)
    od_cfg = OmniDiffusionConfig(
        model=str(model_dir),
        model_class_name="BagelPipeline",
        dtype=torch.bfloat16,
        num_gpus=1,
        distributed_executor_backend="uni",
        trust_remote_code=True,
        enforce_eager=True,
    )
    vllm_cfg = create_diffusion_vllm_config(device, od_cfg)
    current_omni_platform.init_diffusion_worker_vllm_config(vllm_cfg)
    loader = DiffusersPipelineLoader(LoadConfig(), od_cfg)
    init_file = Path(tempfile.gettempdir()) / f"cf-bagel-{os.getpid()}-{time.time_ns()}"
    # Keep `init_file` intact for the lifetime of the `FileStore` ProcessGroup; unlink only at process exit.
    atexit.register(lambda p=init_file: p.unlink(missing_ok=True))
    with set_forward_context(vllm_config=vllm_cfg, omni_diffusion_config=od_cfg), set_current_vllm_config(vllm_cfg):
        init_distributed_environment(
            world_size=1, rank=0, distributed_init_method=f"file://{init_file.as_posix()}", local_rank=device_index
        )
        current_omni_platform.set_device(device)
        pc = od_cfg.parallel_config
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
        pipe = loader.load_model(load_device=f"cuda:{device_index}")
    patch_bagel_vit(pipe)
    ensure_cfg_attn_providers_registered()
    pipe.eval()
    pipe.device = device
    return pipe
