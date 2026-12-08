"""BAGEL-7B-MoT pipeline loader facade (delegating to quarantined `vllm_omni_quarantine`) & expert partition builder."""

from __future__ import annotations

from typing import Any

from morphserve.vmm import (
    ExpertPartitionSpec,
    ParamFilterSpec,
    VaeScopePolicy,
    build_layer_pack_plans,
)

from .vllm_omni_quarantine import (
    _FallbackNaiveCache,
    load_bagel_pipeline,
    patch_bagel_vit as _patch_vllm_omni_bagel_vit,
)

BAGEL_GENERATION_PARAM_FILTER = ParamFilterSpec(
    contains_any=("moe_gen", ".gen_exp."),
    suffixes_any=(".gen_weight",),
    exact_any=("gen_weight",),
)

BAGEL_VAE_SCOPE_POLICY = VaeScopePolicy(
    force_always_scope=False,
    quota_force_scope_batch_ge=2,
    quota_decode_1024_mib=4480,
    quota_decode_small_mib=3584,
    quota_encode_1024_mib=3072,
    quota_encode_small_mib=2304,
    quota_defrag_min_unused_mib=128,
    unconstrained_encode_mib=3072,
    unconstrained_decode_b2_mib=7680,
    unconstrained_decode_1024_mib=5632,
    unconstrained_decode_small_mib=3584,
    b2_pt_thresh_1024_mib=10240,
    b2_pt_thresh_small_mib=4096,
    b2_arena2_need_1024_mib=9216,
    b2_arena2_need_small_mib=3584,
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
    if role not in ("generation", "understanding"):
        raise ValueError(f"unsupported role: {role}")
    layers = list(pipeline.bagel.language_model.model.layers)
    param_filter = (
        BAGEL_GENERATION_PARAM_FILTER
        if role == "generation"
        else BAGEL_GENERATION_PARAM_FILTER.inverted()
    )
    plans, stride_bytes = build_layer_pack_plans(
        layers,
        param_filter=param_filter,
        super_handle_mib=super_handle_mib,
    )
    return ExpertPartitionSpec(
        name=f"bagel_{role}",
        plans=plans,
        layer_stride_bytes=stride_bytes,
        hook_modules=layers,
        vae_module=pipeline.vae if wrap_vae else None,
        extra_hook_methods=("forward_inference", "forward_train"),
        install_module_hooks=install_module_hooks,
        vae_encode_restore=vae_encode_restore,
        vae_scope_policy=BAGEL_VAE_SCOPE_POLICY,
    )


__all__ = [
    "BAGEL_GENERATION_PARAM_FILTER",
    "BAGEL_VAE_SCOPE_POLICY",
    "_FallbackNaiveCache",
    "_patch_vllm_omni_bagel_vit",
    "build_bagel_expert_partition",
    "load_bagel_pipeline",
]
