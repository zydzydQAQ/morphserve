"""Lossless system-level enablers: E1 LECP CoW KV + FlashPrefix-CFG, E2 GPU Loopback, E3 Batch-Invariant Decode."""

from __future__ import annotations

from .batch_invariant import (
    MAX_BATCH_INVARIANT_M,
    apply_batch_invariant_linear,
    apply_batch_invariant_mlp,
    apply_batch_invariant_rmsnorm,
    batch_invariant_linear,
    batch_invariant_rmsnorm,
    batch_invariant_sdpa,
    extract_linear_weight_bias,
    extract_rmsnorm_weight_eps,
    has_triton_cuda_backend,
)
from .cfg_prefix_attn import (
    AttnKernelHooks,
    get_fa2_backend_status,
    register_attn_kernel_hooks,
    shared_prefix_cfg_attention,
    shared_prefix_cfg_attention_ref,
    should_use_cascade_cfg_split,
)
from .gpu_loopback import (
    clear_loopback_caches,
    decode_latent_to_u8_gpu,
    pil_bicubic_resize_gpu,
    pil_bicubic_resize_np,
    prepare_vae_images_gpu,
    prepare_vit_images_gpu,
    tv_bicubic_u8_resize_gpu,
)
from .lecp_cache import (
    CoWBranchSpec,
    SharedPrefixCache,
    cow_fork_context,
    detect_lecp_prefix_len,
    rebind_cow_prefix,
)

__all__ = [
    "AttnKernelHooks",
    "CoWBranchSpec",
    "MAX_BATCH_INVARIANT_M",
    "SharedPrefixCache",
    "apply_batch_invariant_linear",
    "apply_batch_invariant_mlp",
    "apply_batch_invariant_rmsnorm",
    "batch_invariant_linear",
    "batch_invariant_rmsnorm",
    "batch_invariant_sdpa",
    "clear_loopback_caches",
    "cow_fork_context",
    "decode_latent_to_u8_gpu",
    "detect_lecp_prefix_len",
    "extract_linear_weight_bias",
    "extract_rmsnorm_weight_eps",
    "get_fa2_backend_status",
    "has_triton_cuda_backend",
    "pil_bicubic_resize_gpu",
    "pil_bicubic_resize_np",
    "prepare_vae_images_gpu",
    "prepare_vit_images_gpu",
    "rebind_cow_prefix",
    "register_attn_kernel_hooks",
    "shared_prefix_cfg_attention",
    "shared_prefix_cfg_attention_ref",
    "should_use_cascade_cfg_split",
    "tv_bicubic_u8_resize_gpu",
]
