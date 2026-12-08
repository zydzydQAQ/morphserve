"""Lossless system-level enablers: E1 LECP CoW KV, E2 GPU Loopback, E3 Batch-Invariant Decode."""

from __future__ import annotations

from .batch_invariant import (
    batch_invariant_linear,
    batch_invariant_rmsnorm,
    batch_invariant_sdpa,
    has_triton_cuda_backend,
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
    "CoWBranchSpec",
    "SharedPrefixCache",
    "batch_invariant_linear",
    "batch_invariant_rmsnorm",
    "batch_invariant_sdpa",
    "clear_loopback_caches",
    "cow_fork_context",
    "decode_latent_to_u8_gpu",
    "detect_lecp_prefix_len",
    "has_triton_cuda_backend",
    "pil_bicubic_resize_gpu",
    "pil_bicubic_resize_np",
    "prepare_vae_images_gpu",
    "prepare_vit_images_gpu",
    "rebind_cow_prefix",
    "tv_bicubic_u8_resize_gpu",
]
