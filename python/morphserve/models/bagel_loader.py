"""Vendored `vllm-omni` BAGEL-7B-MoT pipeline loader, compatibility patches, and expert partition builder."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

from morphserve.vmm import ExpertPartitionSpec, build_layer_pack_plans


class _FallbackNaiveCache:
    """Minimal pure-Python `NaiveCache` fallback used only when offline tests inject a stub pipeline."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = int(num_layers)
        self.key_cache: dict[int, Any] = {lidx: None for lidx in range(self.num_layers)}
        self.value_cache: dict[int, Any] = {lidx: None for lidx in range(self.num_layers)}
        self.key_values_lens: list[int] | None = None


def apply_vllm_omni_mm_limit() -> None:
    from vllm_omni.model_executor.models.bagel.bagel import OmniBagelProcessingInfo

    max_images = int(os.environ.get("MORPHSERVE_MAX_IMAGE_ITEMS", "16"))
    if max_images < 1:
        raise ValueError("MORPHSERVE_MAX_IMAGE_ITEMS must be positive")

    def get_supported_mm_limits(self: Any) -> dict[str, int]:  # noqa: ARG001
        return {"image": max_images, "img2img": 1}

    OmniBagelProcessingInfo.get_supported_mm_limits = get_supported_mm_limits
    print(json.dumps({"morphserve_bagel_mm_adapter": True, "supported_mm_limits": {"image": max_images, "img2img": 1}}), flush=True)


def _patch_vllm_omni_bagel_vit(pipeline: Any) -> None:
    """Fix upstream `vllm-omni 0.30.0` `BagelPipeline` ViT patchify (`nhwpqc`) and missing `post_layernorm`."""
    import torch

    try:
        import vllm_omni.diffusion.models.bagel.bagel_transformer as bt
    except ImportError:
        bt = None

    if bt is not None and not getattr(bt, "_morphserve_patchify_pqc_patched", False):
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
    """Canonical BAGEL-7B-MoT single-GPU `vllm_omni` pipeline loader."""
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
    with set_forward_context(vllm_config=vllm_config, omni_diffusion_config=od_config), set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file:///tmp/morphserve-bagel-{os.getpid()}-{time.time_ns()}",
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
    _patch_vllm_omni_bagel_vit(pipeline)
    pipeline.eval()
    return pipeline


def build_bagel_expert_partition(
    pipeline: Any,
    role: str = "generation",
    super_handle_mib: int = 64,
    wrap_vae: bool = True,
    install_module_hooks: bool = True,
    vae_encode_restore: str = "sync",
) -> ExpertPartitionSpec:
    """Build declarative `ExpertPartitionSpec` for `BAGEL-7B-MoT` generation or understanding MoT layers."""
    layers = list(pipeline.bagel.language_model.model.layers)
    plans, stride_bytes = build_layer_pack_plans(layers, role=role, super_handle_mib=super_handle_mib)
    return ExpertPartitionSpec(
        name=f"bagel_{role}",
        plans=plans,
        layer_stride_bytes=stride_bytes,
        hook_modules=layers,
        vae_module=pipeline.vae if wrap_vae else None,
        extra_hook_methods=("forward_inference", "forward_train"),
        install_module_hooks=install_module_hooks,
        vae_encode_restore=vae_encode_restore,
    )


__all__ = [
    "_FallbackNaiveCache",
    "_patch_vllm_omni_bagel_vit",
    "apply_vllm_omni_mm_limit",
    "build_bagel_expert_partition",
    "load_bagel_pipeline",
]
