"""Strictly isolated faithful baseline implementations (zero Crossfade optimization sharing).

Every baseline in this package executes independent orchestration, memory management,
and stock upstream model pipelines without importing Crossfade's Orchestrator, Router,
TriPool-VMM, ExpertPager, PreemptionController, or BagelExecutionInterceptor.
"""

from __future__ import annotations

BASELINE_POLICIES: tuple[str, ...] = (
    "vllm_omni",
    "vllm_omni_twostage",
    "prism",
    "tetriserve",
    "mono_dp",
    "mono_kvswap",
    "static_fission",
    "static_fission_kvswap",
    "static_2u6g_kvswap",
    "static_4u4g_kvswap",
    "static_6u2g_kvswap",
    "naive_offload",
    "graceful_adm",
)

POLICY_ALIASES: dict[str, str] = {
    "vllm_omni_dp": "vllm_omni",
    "vllm_omni_single_stage": "vllm_omni",
    "monolithic_dp": "mono_dp",
    "monolithic_kv_swap": "mono_kvswap",
    "static_nccl_fission": "static_fission",
    "static_nccl_fission_kvswap": "static_fission_kvswap",
    "static_4und_4gen": "static_fission",
    "static_2und_6gen": "static_2u6g_kvswap",
    "static_6und_2gen": "static_6u2g_kvswap",
    "naive_host_offload": "naive_offload",
    "graceful_admission_coloc": "graceful_adm",
}


def canonical_baseline_name(name: str) -> str:
    key = str(name).strip().lower()
    resolved = POLICY_ALIASES.get(key, key)
    if resolved not in BASELINE_POLICIES:
        raise ValueError(f"unknown baseline policy {name!r}; expected one of {BASELINE_POLICIES}")
    return resolved


__all__ = ["BASELINE_POLICIES", "POLICY_ALIASES", "canonical_baseline_name"]
