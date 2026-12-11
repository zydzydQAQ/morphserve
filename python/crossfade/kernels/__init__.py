"""Lossless system-level kernels: CoW 3-way CFG KV, float64 GPU Loopback, and Batch-Invariant Decode."""

from __future__ import annotations

from .batch_invariant import (
    MAX_BATCH_INVARIANT_M,
    batch_invariant_linear,
    batch_invariant_rmsnorm,
    extract_linear_weight_bias,
    extract_rmsnorm_weight_eps,
    has_triton_cuda_backend,
)
from .cfg_prefix_attn import (
    AttnKernelHooks,
    register_attn_kernel_hooks,
    shared_prefix_cfg_attention,
    shared_prefix_cfg_attention_ref,
)
from .gpu_loopback import (
    decode_latent_to_u8_gpu,
    patchify_gpu,
    pil_bicubic_resize_gpu,
    prepare_vae_images_gpu,
    prepare_vit_images_gpu,
)
from .lecp_cache import (
    CoWBranchSpec,
    SharedPrefixCache,
    cow_fork_context,
    detect_lecp_prefix_len,
)

__all__ = [
    "AttnKernelHooks",
    "CoWBranchSpec",
    "MAX_BATCH_INVARIANT_M",
    "SharedPrefixCache",
    "batch_invariant_linear",
    "batch_invariant_rmsnorm",
    "cow_fork_context",
    "decode_latent_to_u8_gpu",
    "detect_lecp_prefix_len",
    "extract_linear_weight_bias",
    "extract_rmsnorm_weight_eps",
    "has_triton_cuda_backend",
    "patchify_gpu",
    "pil_bicubic_resize_gpu",
    "prepare_vae_images_gpu",
    "prepare_vit_images_gpu",
    "register_attn_kernel_hooks",
    "shared_prefix_cfg_attention",
    "shared_prefix_cfg_attention_ref",
]
