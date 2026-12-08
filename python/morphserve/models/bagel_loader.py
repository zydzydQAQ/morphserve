"""BAGEL-7B-MoT pipeline loader facade (delegating to quarantined `vllm_omni_quarantine`) & expert partition builder."""

from __future__ import annotations

from typing import Any

from morphserve.vmm import ExpertPartitionSpec, build_layer_pack_plans

from .vllm_omni_quarantine import (
    _FallbackNaiveCache,
    load_bagel_pipeline,
    patch_bagel_vit as _patch_vllm_omni_bagel_vit,
)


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
    "build_bagel_expert_partition",
    "load_bagel_pipeline",
]
