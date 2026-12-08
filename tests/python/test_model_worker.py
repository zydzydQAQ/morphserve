"""End-to-end interface tests for `ModelWorker` + `SyntheticBackend` + `InMemoryFleet` + `CrossfadeOrchestrator`."""

from __future__ import annotations

import asyncio

from crossfade.config import ClusterConfig, PreemptConfig, TopologySpec, VmmConfig
from crossfade.fleet import InMemoryFleet
from crossfade.orchestrator import CrossfadeOrchestrator
from crossfade.protocol import SessionSpec, TurnSpec
from eval.metrics import aggregate_run_report
from eval.workloads import build_synthetic_interleaved_suite


def test_full_stack_synthetic_sessions_with_vmm_and_mem_bus() -> None:
    cfg = ClusterConfig(
        name="crossfade_e2e",
        num_gpus=2,
        gpus_per_node=2,
        model_family="synthetic",
        routing_mode="dual_path",
        initial_alphas=((0, 0.0), (1, 1.0)),
        vmm=VmmConfig(super_pool_mib=32, fine_kv_pool_mib=16, super_handle_mib=2, allow_overflow=True),
        preempt=PreemptConfig(mode="layer_chunk", tpot_slo_ms=50.0),
    )
    fleet = InMemoryFleet(cfg, use_mem_bus=True)
    orch = CrossfadeOrchestrator(cfg, fleet, topology=TopologySpec.a100_default(2, 2))
    orch.start()
    try:
        suite = build_synthetic_interleaved_suite(num_sessions=8, offered_qps=4.0, dit_steps=3, max_ar_tokens=4)
        outcomes, meta = asyncio.run(orch.run_sessions(suite.sessions, respect_arrivals=False))
        assert len(outcomes) == 8
        assert all(o.status == "ok" for o in outcomes)
        rep = aggregate_run_report(
            outcomes, policy_name=cfg.name, suite_name=suite.name, num_gpus=2, offered_qps=4.0, meta=meta, model_family="synthetic"
        )
        assert rep.completed_sessions == 8
        assert rep.survival_rate_pct == 100.0
    finally:
        orch.shutdown()


def test_shm_static_fission_transfer_e2e() -> None:
    cfg = ClusterConfig(
        name="twostage_shm_e2e",
        num_gpus=2,
        gpus_per_node=2,
        model_family="synthetic",
        routing_mode="twostage_shm",
        static_und_ranks=(0,),
        static_gen_ranks=(1,),
        initial_alphas=((0, 0.0), (1, 1.0)),
        vmm=VmmConfig(use_vmm=False, use_expert_pager=False),
        preempt=PreemptConfig(mode="non_preemptive"),
    )
    fleet = InMemoryFleet(cfg, use_mem_bus=False)
    orch = CrossfadeOrchestrator(cfg, fleet, topology=TopologySpec.a100_default(2, 2))
    orch.start()
    try:
        sessions = [
            SessionSpec("shm_s0", "visual_cot_highres", turns=(TurnSpec(0, "cot_then_dit", "forest river", dit_steps=2, max_ar_tokens=3),))
        ]
        outcomes, _meta = asyncio.run(orch.run_sessions(sessions, respect_arrivals=False))
        assert outcomes[0].status == "ok"
        assert outcomes[0].path_a_ships == 1
    finally:
        orch.shutdown()
