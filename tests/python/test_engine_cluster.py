"""Seam tests for `MorphServeClusterEngine`, `WorkerFleet`, `DualPathMorphRouter`, `PeerByteTransport`, and `EnginePolicyConfig`."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from morphserve.engine import (
    ClusterRunReport,
    EnginePolicyConfig,
    InProcessWorkerFleet,
    InterleavedSession,
    InterleavedTurn,
    LocalNodeWorkerHost,
    MAIN_QPS_POLICIES,
    MorphServeClusterEngine,
    MultinodeCoordinatorHub,
    RunWindowOptions,
    STATIC_SPLIT_POLICIES,
    TcpMultinodeWorkerFleet,
    VALID_POLICIES,
    WorkerBudgetPlanner,
    WorkerFleet,
    WorkerRuntime,
    WorkloadSuite,
    build_ablation_configs,
    build_static_split_configs,
    hamilton_apportion,
    run_multinode_worker_daemon,
)
from morphserve.engine.cluster_engine import MemorySlackGpuLock
from morphserve.models import SyntheticCPTGAdapter
from morphserve.router import (
    CPTGRequestSpec,
    DualPathMorphRouter,
    WorkerState,
    default_operator_profile,
    default_topology_for,
)
from morphserve.runtime import (
    InMemoryByteBus,
    InMemoryPeerMesh,
    TcpByteMesh,
    find_free_tcp_port,
)


def _make_multiturn_suite(name: str = "unit_multiturn") -> WorkloadSuite:
    return WorkloadSuite(
        name=name,
        trace_source="unit_synthetic",
        base_qps=2.0,
        sessions=[
            InterleavedSession(
                session_id="sess_interleaved_0",
                quadrant="interleaved_co_creation",
                source_dataset="unit",
                arrival_offset_s=0.0,
                turns=[
                    InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="plan alpine cabin", max_ar_tokens=4),
                    InterleavedTurn(turn_idx=1, modality_plan="dit_t2i", prompt="alpine cabin", height=512, width=512, dit_steps=2),
                    InterleavedTurn(
                        turn_idx=2,
                        modality_plan="ar_only",
                        prompt="inspect cabin",
                        max_ar_tokens=4,
                        use_prev_image=True,
                    ),
                    InterleavedTurn(
                        turn_idx=3,
                        modality_plan="dit_edit",
                        prompt="add warm lantern",
                        height=512,
                        width=512,
                        dit_steps=2,
                        use_prev_image=True,
                    ),
                ],
            ),
            InterleavedSession(
                session_id="sess_vqa_1",
                quadrant="multi_image_vqa",
                source_dataset="unit",
                arrival_offset_s=0.02,
                turns=[
                    InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="describe scene", max_ar_tokens=4),
                    InterleavedTurn(turn_idx=1, modality_plan="ar_only", prompt="follow up question", max_ar_tokens=4),
                ],
            ),
            InterleavedSession(
                session_id="sess_cot_2",
                quadrant="visual_cot_highres",
                source_dataset="unit",
                arrival_offset_s=0.04,
                turns=[
                    InterleavedTurn(
                        turn_idx=0,
                        modality_plan="cot_then_dit",
                        prompt="reason and draw lighthouse",
                        max_ar_tokens=4,
                        height=1024,
                        width=1024,
                        dit_steps=2,
                    ),
                ],
            ),
        ],
    )


# ==================== 1. Policy Config, RunWindowOptions, BudgetPlanner & Apportionment ====================


def test_policy_config_presets_serialization_ablations_and_run_window_options(tmp_path: Path) -> None:
    assert len(VALID_POLICIES) == 7
    assert "monolithic_kv_swap" in VALID_POLICIES
    assert len(MAIN_QPS_POLICIES) == 5
    assert "monolithic_kv_swap" in MAIN_QPS_POLICIES

    for pname in VALID_POLICIES + STATIC_SPLIT_POLICIES:
        cfg = EnginePolicyConfig.from_preset(pname, num_gpus=8)
        assert cfg.policy_name == pname
        rebuilt = EnginePolicyConfig.from_dict(cfg.to_dict())
        assert rebuilt == cfg
        rebuilt_json = EnginePolicyConfig.from_json(cfg.to_json())
        assert rebuilt_json == cfg

    # Verify unified SLO & window defaults + `monolithic_kv_swap` fairness preset
    p_ms = EnginePolicyConfig.from_preset("morphserve", num_gpus=8)
    p_mono = EnginePolicyConfig.from_preset("monolithic_dp", num_gpus=8)
    p_mono_swap = EnginePolicyConfig.from_preset("monolithic_kv_swap", num_gpus=8)
    assert p_ms.ar_tpot_slo_ms == pytest.approx(101.40, abs=1e-2)
    assert p_ms.dit_512_slo_ms == pytest.approx(14916.30, abs=1e-2)
    assert p_ms.dit_1024_slo_ms == pytest.approx(57219.60, abs=1e-2)
    assert p_ms.warmup_window_s == pytest.approx(60.0)
    assert p_ms.steady_window_s == pytest.approx(150.0)
    assert p_ms.cooldown_s == pytest.approx(30.0)
    assert p_ms.ar_ttft_slo_for(False, 0, 512) == pytest.approx(250.0, abs=1e-2)
    assert p_ms.ar_ttft_slo_for(True, 1, 512) == pytest.approx(2800.0, abs=1e-2)
    assert p_ms.ar_ttft_slo_for(True, 1, 1024) > p_ms.ar_ttft_slo_for(True, 1, 512)
    assert p_ms.use_idle_kv_swap is True
    assert p_mono.use_idle_kv_swap is False
    assert p_mono_swap.use_idle_kv_swap is True
    assert p_mono_swap.use_tripool_vmm is False
    assert p_mono_swap.use_scoped_vae is False
    assert p_mono_swap.routing_mode == p_mono.routing_mode

    ablations = dict(build_ablation_configs(num_gpus=8))
    assert set(ablations) == {
        "full_morphserve",
        "no_m1_tripool_vmm",
        "no_m1_scoped_vae",
        "no_m2_dual_path",
        "no_m2_pacer_numa",
        "no_m3_cow_loopback",
        "no_m4_layer_chunk",
        "no_queue_sched",
        "no_work_stealing",
        "no_cow_only",
        "no_loopback_only",
        "no_ar_coalesce",
        "no_substep_preempt",
    }
    assert ablations["full_morphserve"].use_tripool_vmm is True
    assert ablations["no_m1_tripool_vmm"].use_tripool_vmm is False
    assert ablations["no_m1_tripool_vmm"].use_expert_pager is False
    assert ablations["no_m1_tripool_vmm"].use_scoped_vae is True
    assert ablations["no_m1_scoped_vae"].use_tripool_vmm is True
    assert ablations["no_m1_scoped_vae"].use_scoped_vae is False
    assert ablations["no_m2_dual_path"].routing_mode == "sticky_least_loaded"
    assert ablations["no_m2_dual_path"].use_h2d_pacer is True
    assert ablations["no_m2_pacer_numa"].routing_mode == "dual_path"
    assert ablations["no_m2_pacer_numa"].use_h2d_pacer is False
    assert ablations["no_m2_pacer_numa"].use_shared_numa_mirror is False
    assert ablations["no_m3_cow_loopback"].use_module3_cow_loopback is False
    assert ablations["no_m4_layer_chunk"].preemption_mode != "layer_chunk"
    assert ablations["no_queue_sched"].gpu_queue_mode == "fcfs"
    assert ablations["no_work_stealing"].enable_work_stealing is False
    assert ablations["no_work_stealing"].routing_mode == "dual_path"
    assert ablations["no_cow_only"].eff_use_cow_cfg is False and ablations["no_cow_only"].eff_use_gpu_loopback is True
    assert ablations["no_loopback_only"].eff_use_cow_cfg is True and ablations["no_loopback_only"].eff_use_gpu_loopback is False
    assert ablations["no_ar_coalesce"].max_ar_batch_size == 1
    assert ablations["no_substep_preempt"].preemption_mode == "step_preemptive_whole_turn"
    assert ablations["no_substep_preempt"].use_tripool_vmm is True
    assert ablations["no_substep_preempt"].gpu_queue_mode == "memory_slack"
    assert ablations["no_substep_preempt"].enable_dit_slo_preempt_guard is False

    p_wt = EnginePolicyConfig.from_preset("prism_tetriserve_whole_turn", num_gpus=8)
    p_wt_g = EnginePolicyConfig.from_preset("prism_tetriserve_wt_guard", num_gpus=8)
    p_wt_q = EnginePolicyConfig.from_preset("prism_tetriserve_wt_queue", num_gpus=8)
    p_no_g = EnginePolicyConfig.from_preset("no_dit_slo_guard", num_gpus=8)
    p_cow = EnginePolicyConfig.from_preset("prism_tetriserve_cow", num_gpus=8)
    p_no_sub = EnginePolicyConfig.from_preset("no_substep_preempt", num_gpus=8)
    p_no_q = EnginePolicyConfig.from_preset("no_queue_sched", num_gpus=8)
    p_ms_g = EnginePolicyConfig.from_preset("morphserve", num_gpus=8, enable_dit_slo_preempt_guard=True)
    assert p_wt.preemption_mode == "step_preemptive_whole_turn" and p_wt.eff_use_cow_cfg is False and p_wt.enable_dit_slo_preempt_guard is False and p_wt.gpu_queue_mode == "fcfs"
    assert p_wt_g.preemption_mode == "step_preemptive_whole_turn" and p_wt_g.eff_use_cow_cfg is False and p_wt_g.enable_dit_slo_preempt_guard is True
    assert p_wt_q.preemption_mode == "step_preemptive_whole_turn" and p_wt_q.kv_vmm_only is True and p_wt_q.use_idle_kv_swap is True and p_wt_q.enable_dit_slo_preempt_guard is False and p_wt_q.gpu_queue_mode == "memory_slack"
    assert p_no_sub == ablations["no_substep_preempt"]
    assert p_no_q == ablations["no_queue_sched"]
    assert p_no_g.preemption_mode == "layer_chunk" and p_no_g.enable_dit_slo_preempt_guard is False and p_ms.enable_dit_slo_preempt_guard is False
    assert p_ms_g.enable_dit_slo_preempt_guard is True
    assert p_cow.preemption_mode == "step_preemptive_whole_turn" and p_cow.eff_use_cow_cfg is True and p_cow.eff_use_gpu_loopback is True and p_cow.enable_dit_slo_preempt_guard is False

    # Fixed-split +KVSwap presets and selectable Pillar-2 ablations round-trip through JSON cleanly.
    for pname, und_n, gen_n in (
        ("static_2u6g_kvswap", 2, 6),
        ("static_4u4g_kvswap", 4, 4),
        ("static_6u2g_kvswap", 6, 2),
    ):
        ps = EnginePolicyConfig.from_preset(pname, num_gpus=8)
        assert ps.routing_mode == "static_nccl_fission" and ps.use_idle_kv_swap is True
        assert len(ps.static_und_ranks) == und_n and len(ps.static_gen_ranks) == gen_n
        assert EnginePolicyConfig.from_json(ps.to_json()) == ps
    for pname in ("no_m2_dual_path", "no_m2_dualpath", "no_m2_pacer_numa", "no_pacer_only", "no_numa_only", "no_dit_slo_guard", "prism_tetriserve_wt_guard", "prism_tetriserve_wt_queue", "no_substep_preempt", "no_queue_sched"):
        pc = EnginePolicyConfig.from_preset(pname, num_gpus=8)
        assert EnginePolicyConfig.from_json(pc.to_json()) == pc
    assert EnginePolicyConfig.from_preset("no_m2_dualpath", num_gpus=8).routing_mode == "sticky_least_loaded"

    from morphserve.engine.cluster_engine import _compute_dit_slo_flags

    sl_on, in_on, cr_on = _compute_dit_slo_flags(time.perf_counter() * 1000.0 + 10000.0, 4000.0, 512, True, guard_enabled=True)
    assert in_on is True and cr_on is True and sl_on > 0.0
    sl_off, in_off, cr_off = _compute_dit_slo_flags(time.perf_counter() * 1000.0 + 10000.0, 4000.0, 512, True, guard_enabled=False)
    assert (sl_off, in_off, cr_off) == (0.0, False, False)

    splits = dict(build_static_split_configs(num_gpus=8))
    assert len(splits["static_2und_6gen"].static_und_ranks) == 2
    assert len(splits["static_2und_6gen"].static_gen_ranks) == 6
    assert len(splits["static_6und_2gen"].static_und_ranks) == 6
    assert len(splits["static_6und_2gen"].static_gen_ranks) == 2

    # RunWindowOptions must return a modified copy without mutating the source policy.
    base = EnginePolicyConfig.from_preset("morphserve", num_gpus=8)
    orig_ttft = base.ar_ttft_slo_ms
    orig_warmup = base.warmup_window_s
    orig_cooldown = base.cooldown_s
    opts = RunWindowOptions(
        inter_turn_think_s_range=(0.5, 2.5),
        think_time_dist="uniform",
        steady_window_mode="time",
        warmup_window_s=15.0,
        steady_window_s=60.0,
        cooldown_s=20.0,
        slo_scale_k=4.0,
        dit_slo_scale_k=6.0,
        ar_tpot_slo_mode="turn_mean",
    )
    eff = opts.apply_to_policy(base)
    assert base.ar_ttft_slo_ms == orig_ttft
    assert base.warmup_window_s == orig_warmup
    assert base.cooldown_s == orig_cooldown
    assert eff.inter_turn_think_s_range == (0.5, 2.5)
    assert eff.think_time_dist == "uniform"
    assert eff.steady_window_mode == "time"
    assert eff.warmup_window_s == 15.0
    assert eff.steady_window_s == 60.0
    assert eff.cooldown_s == 20.0
    assert eff.ar_tpot_slo_mode == "turn_mean"
    assert eff.slo_scale_k == 4.0
    assert eff.dit_slo_scale_k == 6.0
    assert eff.ar_ttft_slo_ms > orig_ttft or eff.ar_ttft_slo_ms != orig_ttft

    # Public WorkerBudgetPlanner seam
    plan = WorkerBudgetPlanner.compute_internvlu_memory_plan(
        total_dev_mib=40960.0,
        free_dev_mib=36000.0,
        base_pytorch_alloc_mib=4200.0,
        mirror_bytes=4 * (1024**3),
        policy_super_pool_mib=4864,
        policy_fine_kv_pool_mib=512,
        gpu_memory_quota_mib=12288.0,
    )
    assert plan["allow_overflow"] is False
    assert plan["super_pool_mib"] > 0 and plan["pytorch_cap_mib"] > 0
    ov, budget = WorkerBudgetPlanner.compute_internvlu_quota_overrides(
        "morphserve",
        num_gpus=8,
        vendor_dir=tmp_path,
        constrained_gib=12.0,
        total_gpu_gib=40.0,
    )
    assert ov["allow_vmm_overflow"] is False
    assert budget["runtime_combined_budget_mib"] <= budget["quota_limit_mib"] + 1e-3
    pol_ivlu = EnginePolicyConfig.from_preset("morphserve", num_gpus=8, **ov)
    pass_audit = WorkerBudgetPlanner.verify_internvlu_memory_quota(
        {
            "peak_pytorch_reserved_mib": 4500.0,
            "vmm_physical_pool_mib": 6000.0,
            "peak_gpu_reserved_mib": 10500.0,
            "vmm_overflow_creates": 0,
        },
        pol_ivlu,
        constrained_gib=12.0,
    )
    assert pass_audit["within_quota"] is True


def test_hamilton_apportion_invariants() -> None:
    res = hamilton_apportion(10, {"a": 0.34, "b": 0.33, "c": 0.33})
    assert sum(res.values()) == 10
    assert res == {"a": 4, "b": 3, "c": 3}

    capped = hamilton_apportion(10, {"a": 0.8, "b": 0.2}, caps={"a": 5, "b": 10})
    assert capped == {"a": 5, "b": 5}

    assert hamilton_apportion(0, {"a": 1.0, "b": 2.0}) == {"a": 0, "b": 0}
    with pytest.raises(ValueError):
        hamilton_apportion(-1, {"a": 1.0})


# ==================== 2. Topology & DualPathMorphRouter C++ Write-Through ====================


def test_topology_defaults_and_router_operator_profile_readonly_and_telemetry_seq() -> None:
    op_default = default_operator_profile()
    assert op_default.bagel_expert_bytes > 0
    assert op_default.ar_tpot_ms == pytest.approx(50.70, abs=1e-2)
    assert op_default.internvlu_ar_tpot_ms == pytest.approx(44.0, abs=1e-2)
    assert op_default.ar_text_unloaded_ttft_ms == pytest.approx(125.0, abs=1e-2)
    assert op_default.ar_img_512_unloaded_ttft_ms == pytest.approx(1400.0, abs=1e-2)
    slos_bagel = op_default.slo_thresholds_ms(k=2.0, model_family="bagel")
    assert slos_bagel["ar_ttft_slo_text_ms"] == pytest.approx(250.0, abs=1e-2)
    assert slos_bagel["ar_ttft_slo_img512_ms"] == pytest.approx(2800.0, abs=1e-2)
    assert slos_bagel["ar_ttft_slo_img1024_ms"] > slos_bagel["ar_ttft_slo_img512_ms"]
    slos_ivlu = op_default.slo_thresholds_ms(k=2.0, model_family="internvl_u")
    assert slos_ivlu["ar_tpot_slo_ms"] == pytest.approx(88.0, abs=1e-2)

    topo_4 = default_topology_for(4)
    assert topo_4.num_gpus == 4
    topo_8 = default_topology_for(8)
    assert topo_8.num_gpus == 8
    topo_16 = default_topology_for(16, gpus_per_node=8)
    assert topo_16.num_gpus == 16
    assert topo_16.same_node(0, 7) is True
    assert topo_16.same_node(0, 8) is False
    # Inter-node default bandwidth must be canonical 11.5 GB/s (no 1.15 GB/s drift).
    assert topo_16.effective_p2p_gbps(0, 8) >= 10.0

    # Custom OperatorLatencyProfile must be honored by C++ DualPathMorphRouter!
    op_heavy = replace(op_default, bagel_expert_bytes=op_default.bagel_expert_bytes * 2)
    r_default = DualPathMorphRouter(topo_8, operator_profile=op_default)
    r_heavy = DualPathMorphRouter(topo_8, operator_profile=op_heavy)
    try:
        x_default = r_default.analytical_crossover_kv_mib(alpha=0.5, src_gpu=0, dst_gpu=1)
        x_heavy = r_heavy.analytical_crossover_kv_mib(alpha=0.5, src_gpu=0, dst_gpu=1)
        assert x_heavy > x_default

        r_default.init_workers(8, lambda _g: "hybrid", initial_alphas={g: 0.5 for g in range(8)})
        # AR queue reserve & release mutate C++ directly and clamp at 0.
        r_default.reserve_ar_queue(0, 250.0)
        assert abs(r_default.get_worker_state(0).queue_wait_ms - 250.0) < 1e-6
        r_default.release_ar_queue(0, 100.0)
        assert abs(r_default.get_worker_state(0).queue_wait_ms - 150.0) < 1e-6
        r_default.release_ar_queue(0, 999.0)
        assert r_default.get_worker_state(0).queue_wait_ms == 0.0

        # Explicit write-through via set_worker_state_fields + monotonic telemetry_seq enforcement.
        r_default.set_worker_state_fields(1, expert_alpha=1.0, queue_wait_ms=0.0, kv_free_bytes=20 * (1024**3))
        assert r_default.get_worker_state(1).expert_alpha == 1.0
        r_default.update_worker_telemetry(1, kv_free_bytes=12 * (1024**3), telemetry_seq=10)
        assert r_default.get_worker_state(1).kv_free_bytes == 12 * (1024**3)
        # Stale telemetry_seq must be ignored!
        r_default.update_worker_telemetry(1, kv_free_bytes=1 * (1024**3), telemetry_seq=5)
        assert r_default.get_worker_state(1).kv_free_bytes == 12 * (1024**3)
        # Newer telemetry_seq updates C++ state.
        r_default.update_worker_telemetry(1, kv_free_bytes=15 * (1024**3), telemetry_seq=11)
        assert r_default.get_worker_state(1).kv_free_bytes == 15 * (1024**3)

        # Mutating plan_and_reserve must pick a valid path and reserve queue wait.
        snap_before = r_default.worker_states_snapshot()
        req = CPTGRequestSpec(
            req_id="reserve_test",
            src_gpu=0,
            kv_bytes=16 * (1024**2),
            dit_step1_ms=280.0,
            dit_total_steps=20,
            resolution=512,
        )
        dec_mut, ship_mut = r_default.plan_and_reserve_transition(
            routing_mode="dual_path",
            static_und_ranks=(),
            static_gen_ranks=(),
            req=req,
            est_dit_ms=5000.0,
            now_ms=0.0,
        )
        assert dec_mut.path in ("state_ship", "in_place_morph")
        assert ship_mut in ("none", "nccl_dual")
        assert r_default.get_worker_state(dec_mut.dst_gpu).queue_wait_ms >= snap_before[dec_mut.dst_gpu].queue_wait_ms + 4999.0

        # Fair load-balanced `twostage_shm` gen selection (no rigid 2k -> 2k+1 pairing bottleneck)
        p_shm = EnginePolicyConfig.from_preset("twostage_shm", num_gpus=8)
        shm_workers = {
            g: WorkerState(
                gpu_id=g,
                role=p_shm.role_of(g),
                expert_alpha=1.0 if g in p_shm.static_gen_ranks else 0.0,
                queue_wait_ms=9000.0 if g == p_shm.static_gen_ranks[0] else 0.0,
                kv_free_bytes=16 * (1024**3),
            )
            for g in range(8)
        }
        chosen_gen = r_default.select_static_gen_gpu(
            routing_mode="twostage_shm",
            static_und_ranks=p_shm.static_und_ranks,
            static_gen_ranks=p_shm.static_gen_ranks,
            src_und_gpu=p_shm.static_und_ranks[0],
            workers=shm_workers,
            gpu_busy={p_shm.static_gen_ranks[0]: True},
        )
        assert chosen_gen in p_shm.static_gen_ranks
        assert chosen_gen != p_shm.static_gen_ranks[0]

        # Fair 2x8 multi-node `static_nccl_fission` must prefer same-node gen rank over remote-node gen rank.
        r16 = DualPathMorphRouter(topo_16, operator_profile=op_default)
        try:
            p_fis16 = EnginePolicyConfig.from_preset("static_nccl_fission", num_gpus=16)
            w16 = {
                g: WorkerState(
                    gpu_id=g,
                    role=p_fis16.role_of(g),
                    expert_alpha=1.0 if g in p_fis16.static_gen_ranks else 0.0,
                    queue_wait_ms=1500.0 if topo_16.same_node(0, g) else 0.0,
                    kv_free_bytes=16 * (1024**3),
                )
                for g in range(16)
            }
            chosen_fis16 = r16.select_static_gen_gpu(
                routing_mode="static_nccl_fission",
                static_und_ranks=p_fis16.static_und_ranks,
                static_gen_ranks=p_fis16.static_gen_ranks,
                src_und_gpu=0,
                workers=w16,
                gpu_busy={},
            )
            assert chosen_fis16 in p_fis16.static_gen_ranks
            assert topo_16.same_node(0, chosen_fis16) is True
        finally:
            r16.close()
    finally:
        r_default.close()
        r_heavy.close()


# ==================== 3. Unified PeerByteTransport (InMemory & TCP) ====================


def test_peer_byte_transport_bidirectional_inmemory_and_tcp() -> None:
    port = find_free_tcp_port()
    assert 1024 <= port <= 65535

    payload_01 = bytes((i * 13 + 7) % 256 for i in range(65536))
    payload_10 = bytes((i * 29 + 3) % 256 for i in range(49152))

    # 1. InMemoryByteBus + InMemoryPeerMesh bidirectional exchange + SHM put/pop
    bus = InMemoryByteBus(world_size=2)
    with InMemoryPeerMesh(bus, 0) as ep0, InMemoryPeerMesh(bus, 1) as ep1:
        got: dict[str, bytes] = {}

        def _r0() -> None:
            ep0.send_u8(payload_01, dst_rank=1)
            data, _ = ep0.recv_u8(len(payload_10), src_rank=1)
            got["r0"] = bytes(data)

        def _r1() -> None:
            ep1.send_u8(payload_10, dst_rank=0)
            data, _ = ep1.recv_u8(len(payload_01), src_rank=0)
            got["r1"] = bytes(data)

        t0 = threading.Thread(target=_r0)
        t1 = threading.Thread(target=_r1)
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        assert not t0.is_alive() and not t1.is_alive()
        assert got["r0"] == payload_10
        assert got["r1"] == payload_01

        bus.put_shm("k0", b"shared-payload")
        assert bus.pop_shm("k0") == b"shared-payload"
    bus.close()

    # 2. Full-duplex TcpByteMesh concurrent bidirectional exchange without deadlock
    with TcpByteMesh(world_size=2, bind_host="127.0.0.1") as mesh:
        ep0 = mesh.endpoint_for(0)
        ep1 = mesh.endpoint_for(1)
        got_tcp: dict[str, bytes] = {}
        errs: list[BaseException] = []

        def _t0_send() -> None:
            try:
                ep0.send_u8(payload_01, dst_rank=1)
            except BaseException as exc:
                errs.append(exc)

        def _t0_recv() -> None:
            try:
                data, _ = ep0.recv_u8(len(payload_10), src_rank=1)
                got_tcp["r0"] = bytes(data)
            except BaseException as exc:
                errs.append(exc)

        def _t1_send() -> None:
            try:
                ep1.send_u8(payload_10, dst_rank=0)
            except BaseException as exc:
                errs.append(exc)

        def _t1_recv() -> None:
            try:
                data, _ = ep1.recv_u8(len(payload_01), src_rank=0)
                got_tcp["r1"] = bytes(data)
            except BaseException as exc:
                errs.append(exc)

        threads = [threading.Thread(target=fn) for fn in (_t0_send, _t0_recv, _t1_send, _t1_recv)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10.0)
        assert not errs
        assert all(not th.is_alive() for th in threads)
        assert got_tcp["r0"] == payload_10
        assert got_tcp["r1"] == payload_01


# ==================== 4. Deterministic WorkerRuntime Public Step Seam & Clock Skew ====================


def test_worker_runtime_step_once_batching_and_clock_skew_immunity() -> None:
    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=1, model_family="synthetic")
    adapter = SyntheticCPTGAdapter(rank=0, policy=pol)
    bus = InMemoryByteBus(world_size=1)
    mesh = InMemoryPeerMesh(bus, rank=0)
    acks: list[dict[str, Any]] = []
    rt = WorkerRuntime(rank=0, policy=pol, adapter=adapter, peer_mesh=mesh, ack_sink=acks.append, shm_bus=bus)
    try:
        # Enqueue two concurrent EXEC_AR commands with extreme remote clock skew (+3600s).
        skewed_wall = time.perf_counter() + 3600.0
        rt.enqueue_command(
            {
                "cmd_id": "c1",
                "op": "EXEC_AR",
                "ctx_id": "ctx_a",
                "prompt": "first prompt",
                "max_ar_tokens": 3,
                "enqueued_wall_s": skewed_wall,
            }
        )
        rt.enqueue_command(
            {
                "cmd_id": "c2",
                "op": "EXEC_AR",
                "ctx_id": "ctx_b",
                "prompt": "second prompt",
                "max_ar_tokens": 3,
                "enqueued_wall_s": skewed_wall,
            }
        )
        assert rt.step_once(timeout_s=0.1) is True
        assert {a["cmd_id"] for a in acks} == {"c1", "c2"}
        for ack in acks:
            assert ack["status"] == "ok"
            # Skewed wall clock must NOT inflate TTFT by 3,600,000 ms!
            assert 0.0 <= float(ack["ttft_ms"]) < 500.0
            assert int(ack["kv_free_bytes"]) == adapter.available_kv_bytes()

        # Direct handle_command seam for PREP_DIT -> EXEC_DIT -> GET_STATS -> RELEASE_CTX
        prep = rt.handle_command(
            {"cmd_id": "c3", "op": "PREP_DIT", "ctx_id": "ctx_a", "prompt": "draw", "height": 512, "width": 512}
        )
        assert prep is not None and prep["status"] == "ok"
        dit = rt.handle_command(
            {"cmd_id": "c4", "op": "EXEC_DIT", "ctx_id": "ctx_a", "prompt": "draw", "height": 512, "width": 512, "dit_steps": 2}
        )
        assert dit is not None and dit["status"] == "ok"
        stats = rt.handle_command({"cmd_id": "c5", "op": "GET_STATS"})
        assert stats is not None and stats["status"] == "ok"
        rel = rt.handle_command({"cmd_id": "c6", "op": "RELEASE_CTX", "ctx_id": "ctx_a"})
        assert rel is not None and rel["status"] == "ok"
    finally:
        rt.handle_command({"cmd_id": "c_shutdown", "op": "SHUTDOWN"})
        mesh.close()
        bus.close()


# ==================== 5. MorphServeClusterEngine E2E, RunWindowOptions & OOM Retry ====================


def test_cluster_engine_multiturn_continuity_run_options_and_canonical_report(tmp_path: Path) -> None:
    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=2, model_family="synthetic", inter_turn_think_s_range=(0.0, 0.0))
    suite = _make_multiturn_suite()
    save_dir = tmp_path / "outputs"
    fleet = InProcessWorkerFleet(pol)
    engine = MorphServeClusterEngine(policy=pol, fleet=fleet, tmp_root=tmp_path / "tmp")
    engine.start()
    try:
        orig_think = engine.policy.inter_turn_think_s_range
        orig_mode = engine.policy.steady_window_mode
        opts = RunWindowOptions(
            inter_turn_think_s_range=(0.0, 0.01),
            think_time_dist="uniform",
            steady_window_mode="session_trim",
            steady_state_trim_frac=0.0,
        )
        rep = engine.run_suite(suite, target_qps=4.0, save_outputs_dir=save_dir, run_options=opts)
        assert isinstance(rep, ClusterRunReport)
        # Running with RunWindowOptions must NEVER mutate engine.policy.
        assert engine.policy.inter_turn_think_s_range == orig_think
        assert engine.policy.steady_window_mode == orig_mode

        assert rep.total_sessions == len(suite.sessions)
        assert rep.completed_sessions == len(suite.sessions)
        assert rep.oom_sessions == 0
        assert rep.error_sessions == 0
        assert all(isinstance(lk, MemorySlackGpuLock) for lk in engine._gpu_locks)
        # Canonical report schema invariants
        assert rep.joint_slo_goodput_rps == rep.steady_joint_slo_goodput_rps
        assert rep.joint_slo_attainment_pct == rep.steady_joint_slo_attainment_pct
        rep_dict = rep.to_dict()
        assert "full_trace_goodput_rps" in rep_dict
        assert "full_trace_joint_slo_attainment_pct" in rep_dict
        assert "vmm_physical_pool_mib" in rep_dict
        assert "kv_host_swap_ins" in rep_dict
        assert "alpha_timeline" in rep_dict
        assert "latency_breakdown_ms" in rep_dict
        assert "nvml_sm_util_mean_pct" in rep_dict
        assert "actual_steady_arrival_qps" in rep_dict
        assert "steady_turn_slo_goodput_rps" in rep_dict
        assert set(rep_dict["latency_breakdown_ms"]).issuperset(
            {"queue_ms", "h2d_weight_ms", "kv_transfer_ms", "vae_ms", "preempt_yield_ms"}
        )
        # Verify multi-turn image outputs were saved cleanly
        assert (save_dir / "sess_interleaved_0_t1.png").is_file()
        assert (save_dir / "sess_interleaved_0_t3.png").is_file()
    finally:
        engine.shutdown()


def test_cluster_engine_oom_retry_and_exhaustion(tmp_path: Path) -> None:
    pol = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=2, model_family="synthetic", inter_turn_think_s_range=(0.0, 0.0)
    )
    # 1. Rank 0 OOMs transiently while rank 1 succeeds -> session recovers via OOM retry!
    fleet_recover = InProcessWorkerFleet(
        pol,
        adapter_factory=lambda rank, policy: SyntheticCPTGAdapter(
            rank=rank,
            policy=policy,
            oom_ranks=(0,),
        ),
    )
    suite_one = WorkloadSuite(
        name="oom_retry_suite",
        trace_source="unit",
        base_qps=1.0,
        sessions=[
            InterleavedSession(
                session_id="s_oom_0",
                quadrant="multi_image_vqa",
                source_dataset="unit",
                arrival_offset_s=0.0,
                turns=[InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="oom_trigger", max_ar_tokens=3)],
            )
        ],
    )
    engine = MorphServeClusterEngine(policy=pol, fleet=fleet_recover, tmp_root=tmp_path / "recover")
    engine.start()
    try:
        rep = engine.run_suite(suite_one, target_qps=1.0)
        assert rep.completed_sessions == 1
        assert rep.oom_sessions == 0
    finally:
        engine.shutdown()

    # 2. Both ranks OOM -> cleanly reported as oom_sessions == 1 with no hang.
    fleet_all_oom = InProcessWorkerFleet(
        pol,
        adapter_factory=lambda rank, policy: SyntheticCPTGAdapter(
            rank=rank,
            policy=policy,
            oom_prompts=("oom_trigger",),
            oom_ranks=(0, 1),
        ),
    )
    engine2 = MorphServeClusterEngine(policy=pol, fleet=fleet_all_oom, tmp_root=tmp_path / "all_oom")
    engine2.start()
    try:
        rep2 = engine2.run_suite(suite_one, target_qps=1.0)
        assert rep2.oom_sessions == 1
        assert rep2.completed_sessions == 0
    finally:
        engine2.shutdown()


# ==================== 6. Worker Fault Fail-Fast & Multinode Fleet End-to-End ====================


class _FaultInjectingFleet(WorkerFleet):
    """Minimal public `WorkerFleet` implementation that triggers `on_worker_fault` on the first AR command."""

    def __init__(self, num_gpus: int = 1) -> None:
        self.num_gpus = int(num_gpus)
        self._on_ack: Callable[[dict[str, Any]], None] | None = None
        self._on_fault: Callable[[list[int], str], None] | None = None

    def start(
        self,
        on_ack: Callable[[dict[str, Any]], None],
        on_worker_fault: Callable[[list[int], str], None] | None = None,
    ) -> dict[str, Any]:
        self._on_ack = on_ack
        self._on_fault = on_worker_fault
        return {
            "host_shmem_delta_gib": 0.0,
            "workers": {
                r: {
                    "role": "hybrid",
                    "resident_alpha": 1.0,
                    "kv_free_bytes": 16 * (1024**3),
                }
                for r in range(self.num_gpus)
            },
        }

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        op = payload.get("op")
        if op in ("RESET_SUITE", "GET_STATS", "RELEASE_CTX"):
            if self._on_ack is not None:
                self._on_ack({"cmd_id": payload.get("cmd_id"), "rank": rank, "status": "ok", "stats": {}})
            return
        # Simulate abrupt worker death on first workload RPC.
        if self._on_fault is not None:
            threading.Thread(
                target=self._on_fault,
                args=([rank], "simulated child SIGKILL"),
                daemon=True,
            ).start()

    def shutdown(self) -> None:
        return None


def test_cluster_engine_worker_fault_fails_fast_without_hanging(tmp_path: Path) -> None:
    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=1, model_family="synthetic", inter_turn_think_s_range=(0.0, 0.0))
    fleet = _FaultInjectingFleet(num_gpus=1)
    engine = MorphServeClusterEngine(policy=pol, fleet=fleet, tmp_root=tmp_path / "fault")
    engine.start()
    try:
        suite = WorkloadSuite(
            name="fault_suite",
            trace_source="unit",
            base_qps=1.0,
            sessions=[
                InterleavedSession(
                    session_id="s_fault_0",
                    quadrant="multi_image_vqa",
                    source_dataset="unit",
                    arrival_offset_s=0.0,
                    turns=[InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="hello", max_ar_tokens=4)],
                )
            ],
        )
        t0 = time.perf_counter()
        rep = engine.run_suite(suite, target_qps=1.0)
        elapsed = time.perf_counter() - t0
        assert elapsed < 5.0
        assert rep.error_sessions == 1
        assert rep.completed_sessions == 0
    finally:
        engine.shutdown()


def test_local_node_worker_host_and_multinode_tcp_fleet_end_to_end_and_disconnect(tmp_path: Path) -> None:
    # 1. Single-node LocalNodeWorkerHost direct public lifecycle check
    pol1 = EnginePolicyConfig.from_preset("morphserve", num_gpus=2, model_family="synthetic")
    host_acks: list[dict[str, Any]] = []
    host = LocalNodeWorkerHost(
        node_rank=0,
        gpus_per_node=2,
        policy=pol1,
        model_dir=tmp_path,
        bench_root=tmp_path,
        backend="inproc_mem",
        on_ack=host_acks.append,
    )
    host.prepare_until_mesh()
    ready = host.finalize_mesh_and_start()
    try:
        assert len(ready["workers"]) == 2
        assert host.check_worker_liveness() == []
    finally:
        host.shutdown()

    # 2. 2-node x 2-GPU (4 ranks) TcpMultinodeWorkerFleet + run_multinode_worker_daemon end-to-end
    pol4 = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=4,
        model_family="synthetic",
        inter_turn_think_s_range=(0.0, 0.0),
    )
    topo4 = default_topology_for(4, gpus_per_node=2)
    port = find_free_tcp_port()
    hub = MultinodeCoordinatorHub(
        num_nodes=2,
        gpus_per_node=2,
        port=port,
        bind_host="127.0.0.1",
        advertise_host="127.0.0.1",
        backend="inproc_tcp",
        connect_timeout_s=30.0,
    )

    daemon_errs: list[BaseException] = []

    def _run_remote_daemon() -> None:
        try:
            run_multinode_worker_daemon(
                master_addr="127.0.0.1",
                port=hub.bound_port,
                node_rank=1,
                num_nodes=2,
                gpus_per_node=2,
                advertise_host="127.0.0.1",
                connect_timeout_s=30.0,
            )
        except BaseException as exc:
            daemon_errs.append(exc)

    d1 = threading.Thread(target=_run_remote_daemon, daemon=True)
    d1.start()

    fleet = TcpMultinodeWorkerFleet(policy=pol4, model_dir=tmp_path, bench_root=tmp_path, hub=hub)
    engine = MorphServeClusterEngine(policy=pol4, topology=topo4, fleet=fleet, tmp_root=tmp_path / "mn")
    try:
        engine.start()
        rep = engine.run_suite(_make_multiturn_suite("mn_2x2"), target_qps=4.0)
        assert rep.completed_sessions == 3
        assert rep.oom_sessions == 0
        assert rep.error_sessions == 0
    finally:
        engine.shutdown()
        hub.close()
        d1.join(timeout=10.0)
    assert not daemon_errs


def test_worker_runtime_recv_ready_event_and_normal_dit_requeues_leftover_preempt() -> None:
    """Verify ALLOC_RECV_BUF -> RECV_NCCL passes `ready_event` and EXEC_DIT never orphans polled AR cmds."""
    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=2, model_family="synthetic")

    class _FakeCudaBuf:
        is_cuda = False

        def __init__(self, n: int) -> None:
            self.n = n

    seen_ready_events: list[Any] = []

    class _MockMesh:
        def alloc_recv_u8(self, nbytes: int) -> Any:
            return bytearray(nbytes)

        def recv_u8(
            self,
            nbytes: int,
            src_rank: int,
            sync_stream: bool = True,
            *,
            out_tensor: Any = None,
            ready_event: Any = None,
            cuda_stream: int | None = None,
        ) -> tuple[Any, float]:
            seen_ready_events.append((out_tensor, ready_event))
            return b"x" * nbytes, 0.1

    class _OrphaningAdapter(SyntheticCPTGAdapter):
        def generate_dit(self, ctx_id: str, cmd: dict[str, Any], poll_preempt_cmds=None, emit_preempt_ack=None):
            if poll_preempt_cmds is not None:
                _ = poll_preempt_cmds()  # Polls cmd but intentionally returns without ACKing it!
            return super().generate_dit(ctx_id, cmd, poll_preempt_cmds=None, emit_preempt_ack=None)

    acks: list[dict[str, Any]] = []
    adapter = _OrphaningAdapter(rank=0, policy=pol)
    rt = WorkerRuntime(rank=0, policy=pol, adapter=adapter, peer_mesh=_MockMesh(), ack_sink=acks.append)
    try:
        # 1. ALLOC_RECV_BUF -> RECV_NCCL unpacks `(buf, alloc_ev)` and forwards `ready_event` into `recv_u8`.
        a_ack = rt._dispatch_xfer_cmd({"cmd_id": "a1", "op": "ALLOC_RECV_BUF", "nbytes": 16})
        assert a_ack is not None and a_ack["status"] == "ok"
        r_ack = rt._dispatch_xfer_cmd(
            {
                "cmd_id": "r1",
                "op": "RECV_NCCL",
                "src_rank": 1,
                "recv_id": a_ack["recv_id"],
                "meta": {"total_bytes": 16, "logical_bytes": 16},
            }
        )
        assert r_ack is not None and r_ack["status"] == "ok"
        assert len(seen_ready_events) == 1
        assert isinstance(seen_ready_events[0][0], bytearray)

        # 2. If `generate_dit` polls a preempted AR command and returns normally without ACKing it,
        # WorkerRuntime defensively re-enqueues it onto `ar_preempt_q` so coordinator never hangs 600s!
        rt.handle_command({"cmd_id": "p0", "op": "PREP_DIT", "ctx_id": "c_dit", "prompt": "draw", "height": 512, "width": 512})
        rt.enqueue_command({"cmd_id": "ar_orphan", "op": "EXEC_AR_PREEMPT", "ctx_id": "c_ar", "prompt": "hi", "max_ar_tokens": 2})
        dit_ack = rt.handle_command({"cmd_id": "d0", "op": "EXEC_DIT", "ctx_id": "c_dit", "prompt": "draw", "height": 512, "width": 512, "dit_steps": 1})
        assert dit_ack is not None and dit_ack["status"] == "ok"
        requeued = rt._poll_preempt_cmds()
        assert [m["cmd_id"] for m in requeued] == ["ar_orphan"]
    finally:
        rt.handle_command({"cmd_id": "sh", "op": "SHUTDOWN"})


def test_cluster_engine_concurrent_ar_waiters_no_livelock_and_batch_before_dit(tmp_path: Path) -> None:
    """Regression test for direct-handoff `MemorySlackGpuLock`: multiple queued `EXEC_AR` turns must
    wake atomically without livelocking, batch concurrently, and drain before the next exclusive DiT."""
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=1,
        model_family="synthetic",
        preemption_mode="non_preemptive",
        gpu_queue_mode="memory_slack",
    )

    fleet = InProcessWorkerFleet(pol)
    eng = MorphServeClusterEngine(policy=pol, fleet=fleet, tmp_root=tmp_path / "ar_livelock")
    eng.start()

    async def _run() -> tuple[list[dict[str, Any]], int, bool]:
        eng._ensure_async_primitives()
        # Hold GPU 0 lock exclusively as if a DiT is in progress.
        await eng._gpu_locks[0].acquire(est_mem_bytes=0, est_exec_ms=100.0, slo_deadline_ms=0.0, op_priority=1)
        turn = InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="hello", max_ar_tokens=2)

        ar_tasks = [
            asyncio.create_task(
                eng._execute_ar_phase(pol, 0, f"ar_ctx_{i}", turn, prepare_for_dit=False)
            )
            for i in range(3)
        ]
        # Wait until all 3 AR tasks are queued behind GPU 0 lock, then also queue an exclusive DiT waiter.
        await asyncio.sleep(0.02)
        assert eng._gpu_locks[0].has_waiters()

        dit_entered_while_ar_active = {"bad": False}

        async def _dit_waiter() -> None:
            await eng._acquire_exclusive_gpu(0, est_mem_bytes=0, est_exec_ms=100.0, slo_deadline_ms=0.0, op_priority=1)
            try:
                if eng._inflight_ar_on_gpu.get(0, 0) > 0:
                    dit_entered_while_ar_active["bad"] = True
            finally:
                eng._gpu_locks[0].release()

        dit_task = asyncio.create_task(_dit_waiter())
        await asyncio.sleep(0.01)

        # Release initial lock: all 3 AR tasks must complete cleanly with zero livelock!
        eng._gpu_locks[0].release()
        res_list = await asyncio.wait_for(asyncio.gather(*ar_tasks), timeout=5.0)
        await asyncio.wait_for(dit_task, timeout=5.0)
        return [r[0] for r in res_list], eng._inflight_ar_on_gpu.get(0, 0), dit_entered_while_ar_active["bad"]

    try:
        outs, inflight_after, bad_overlap = asyncio.run(_run())
    finally:
        eng.shutdown()
    assert len(outs) == 3
    assert all(o.get("status") == "ok" for o in outs)
    assert inflight_after == 0
    assert bad_overlap is False


def test_cluster_engine_mid_dit_preemption_gate_for_internvlu_regimes() -> None:
    """Mid-DiT preemption is enabled symmetrically whenever `preemption_mode != 'non_preemptive'` (including 12 GiB Prism+TetriServe)."""
    pol_bagel = EnginePolicyConfig.from_preset("morphserve", num_gpus=2, model_family="bagel")
    pol_ivlu_a = EnginePolicyConfig.from_preset("morphserve", num_gpus=2, model_family="internvl_u")
    pol_ivlu_b_quota = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=2, model_family="internvl_u", gpu_memory_quota_mib=12288.0
    )
    pol_ivlu_b_frac = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=2, model_family="internvl_u", gpu_memory_fraction=0.30
    )
    pol_ivlu_b_no_pager = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=2, model_family="internvl_u", gpu_memory_quota_mib=12288.0, use_expert_pager=False
    )
    pol_prism_b = EnginePolicyConfig.from_preset(
        "prism_tetriserve_coloc", num_gpus=2, model_family="internvl_u", gpu_memory_quota_mib=12288.0
    )
    pol_nonpre = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=2, model_family="internvl_u", preemption_mode="non_preemptive"
    )
    assert MorphServeClusterEngine._supports_mid_dit_preemption(pol_bagel) is True
    assert MorphServeClusterEngine._supports_mid_dit_preemption(pol_ivlu_a) is True
    assert MorphServeClusterEngine._supports_mid_dit_preemption(pol_ivlu_b_quota) is True
    assert MorphServeClusterEngine._supports_mid_dit_preemption(pol_ivlu_b_frac) is True
    assert MorphServeClusterEngine._supports_mid_dit_preemption(pol_ivlu_b_no_pager) is True
    assert MorphServeClusterEngine._supports_mid_dit_preemption(pol_prism_b) is True
    assert MorphServeClusterEngine._supports_mid_dit_preemption(pol_nonpre) is False


def test_nccl_transfer_guard_reclaims_dst_headroom_after_probe_oom(tmp_path: Path) -> None:
    """When `ALLOC_RECV_BUF(probe_only=True)` OOMs, `_nccl_transfer_guard` locks dst, runs `RECLAIM_HEADROOM`, and succeeds."""
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=2,
        model_family="synthetic",
        inter_turn_think_s_range=(0.0, 0.0),
    )
    fleet = InProcessWorkerFleet(pol)
    eng = MorphServeClusterEngine(
        policy=pol,
        fleet=fleet,
        tmp_root=tmp_path / "tmp_nccl_reclaim",
    )
    eng.start()
    ops_on_dst: list[tuple[str, bool]] = []
    reclaimed = {"done": False}
    orig_rpc = eng._rpc

    async def _intercept_rpc(rank: int, payload: dict[str, Any]) -> dict[str, Any]:
        op = str(payload.get("op", ""))
        if rank == 1:
            ops_on_dst.append((op, eng._gpu_locks[1].locked()))
            if op == "ALLOC_RECV_BUF" and payload.get("probe_only", False) and not reclaimed["done"]:
                return {"status": "oom", "probe_only": True, "error": "injected probe oom"}
            if op == "RECLAIM_HEADROOM":
                assert eng._gpu_locks[1].locked() is True
                reclaimed["done"] = True
        return await orig_rpc(rank, payload)

    eng._rpc = _intercept_rpc  # type: ignore[method-assign]

    async def _run() -> dict[str, Any]:
        eng._ensure_async_primitives()
        # Seed a context on rank 0 so PACK_CTX has state to ship.
        await orig_rpc(
            0,
            {
                "op": "EXEC_AR",
                "ctx_id": "ctx_reclaim",
                "prompt": "seed context",
                "image_paths": [],
                "use_prev_image": False,
                "max_ar_tokens": 2,
                "prepare_for_dit": False,
            },
        )
        async with eng._nccl_transfer_guard(
            0,
            1,
            "ctx_reclaim",
            "ctx_reclaim_dst",
            include_cfg_dup=False,
            release_src_ctx=True,
        ) as ship:
            assert eng._gpu_locks[1].locked() is True
            return dict(ship)

    try:
        ship_res = asyncio.run(_run())
    finally:
        eng.shutdown()

    assert ship_res.get("status") == "ok"
    assert reclaimed["done"] is True
    dst_op_names = [op for op, _ in ops_on_dst]
    assert "RECLAIM_HEADROOM" in dst_op_names
    idx_reclaim = dst_op_names.index("RECLAIM_HEADROOM")
    assert dst_op_names[idx_reclaim - 1] == "ALLOC_RECV_BUF"
    assert dst_op_names[idx_reclaim + 1] == "ALLOC_RECV_BUF"
    assert ops_on_dst[idx_reclaim][1] is True


def test_nccl_dual_oom_preserves_src_ctx_and_falls_back_to_in_place_path_b(tmp_path: Path) -> None:
    """When `nccl_dual` Path-A hits `PACK_CTX` or `ALLOC_RECV_BUF` OOM on Turn 0, `src_ctx` stays intact
    and falls back to Path B consuming the single symmetric Turn-0 OOM retry budget (no extra Turn>0 retry)."""
    for fail_mode in ("pack_oom", "recv_oom", "turn1_no_asymmetric_retry"):
        pol = EnginePolicyConfig.from_preset(
            "morphserve",
            num_gpus=2,
            model_family="synthetic",
            inter_turn_think_s_range=(0.0, 0.0),
        )
        fleet = InProcessWorkerFleet(pol)
        eng = MorphServeClusterEngine(
            policy=pol,
            fleet=fleet,
            tmp_root=tmp_path / f"tmp_nccl_fb_{fail_mode}",
        )
        eng.start()
        seen_ops: list[tuple[int, str, dict[str, Any]]] = []
        orig_rpc = eng._rpc
        orig_plan = eng._plan_turn_transition

        def _force_nccl_dual(ctrl_handle: int, **kwargs: Any) -> dict[str, Any]:
            res = orig_plan(ctrl_handle, **kwargs)
            src_g = int(kwargs["src_gpu"])
            other_g = 1 - src_g
            res["ship_mode"] = "nccl_dual"
            res["dst_gpu"] = other_g
            res["reserved_kv_bytes"] = 0
            res["release_src_on_fwd"] = True
            res["ephemeral_gen_ctx"] = False
            res["needs_return_ship"] = False
            res["dit_ctx_id"] = str(kwargs["base_ctx_id"])
            return res

        async def _intercept_rpc(rank: int, payload: dict[str, Any]) -> dict[str, Any]:
            op = str(payload.get("op", ""))
            seen_ops.append((rank, op, dict(payload)))
            if fail_mode in ("pack_oom", "turn1_no_asymmetric_retry") and op == "PACK_CTX":
                return {"status": "oom", "error": "injected pack_ctx oom"}
            if fail_mode == "recv_oom" and op == "ALLOC_RECV_BUF":
                return {"status": "oom", "probe_only": bool(payload.get("probe_only", False)), "error": "injected recv oom"}
            return await orig_rpc(rank, payload)

        eng._plan_turn_transition = _force_nccl_dual  # type: ignore[method-assign]
        eng._rpc = _intercept_rpc  # type: ignore[method-assign]
        try:
            turns = (
                [
                    InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="plan scene", max_ar_tokens=2),
                    InterleavedTurn(
                        turn_idx=1,
                        modality_plan="dit_t2i",
                        prompt="render scene",
                        height=512,
                        width=512,
                        dit_steps=2,
                    ),
                ]
                if fail_mode == "turn1_no_asymmetric_retry"
                else [
                    InterleavedTurn(
                        turn_idx=0,
                        modality_plan="cot_then_dit",
                        prompt="plan and render scene",
                        max_ar_tokens=2,
                        height=512,
                        width=512,
                        dit_steps=2,
                    ),
                ]
            )
            suite = WorkloadSuite(
                name=f"fb_{fail_mode}",
                trace_source="unit",
                base_qps=1.0,
                sessions=[
                    InterleavedSession(
                        session_id=f"s_fb_{fail_mode}",
                        quadrant="interleaved_co_creation",
                        source_dataset="unit",
                        arrival_offset_s=0.0,
                        turns=turns,
                    )
                ],
            )
            rep = eng.run_suite(suite, target_qps=1.0)
        finally:
            eng.shutdown()

        if fail_mode == "turn1_no_asymmetric_retry":
            assert rep.completed_sessions == 0
            assert rep.oom_sessions == 1
            assert rep.oom_retry_count == 0
            continue

        assert rep.completed_sessions == 1
        assert rep.oom_sessions == 0
        assert rep.error_sessions == 0
        assert rep.oom_retry_count == 1
        assert rep.path_a_ships == 0
        assert rep.path_b_morphs == 0
        assert rep.path_b_weight_morphs == 0
        assert rep.path_b_local_hot == 1
        pack_calls = [p for _, op, p in seen_ops if op == "PACK_CTX"]
        assert pack_calls and pack_calls[0].get("release_after_pack") is False
        if fail_mode == "recv_oom":
            assert any(op == "DROP_PACKED_CTX" for _, op, _ in seen_ops)
            assert any(op == "RECLAIM_HEADROOM" for _, op, _ in seen_ops)


def test_bagel_chunked_stream_views_bit_exact_across_odd_chunk_boundaries() -> None:
    """Verify zero-OOM chunked BAGEL KV view scatter/gather matches pack/unpack bit-exactly across small odd chunks."""
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_context import (
        BagelSessionContext,
        collect_bagel_stream_views,
        finalize_bagel_stream_recv,
        prealloc_bagel_stream_recv,
    )
    from morphserve.models.base import copy_chunk_to_views, copy_views_to_chunk

    class _SimpleCache:
        def __init__(self, n_layers: int) -> None:
            self.num_layers = n_layers
            self.key_cache: dict[int, Any] = {i: None for i in range(n_layers)}
            self.value_cache: dict[int, Any] = {i: None for i in range(n_layers)}

    torch.manual_seed(42)
    n_layers = 4
    main_pkv = _SimpleCache(n_layers)
    cfg_img_pkv = _SimpleCache(n_layers)
    for lidx in range(n_layers):
        main_pkv.key_cache[lidx] = torch.randn((19, 4, 32), dtype=torch.bfloat16)
        main_pkv.value_cache[lidx] = torch.randn((19, 4, 32), dtype=torch.bfloat16)
        cfg_img_pkv.key_cache[lidx] = torch.randn((7, 4, 32), dtype=torch.bfloat16)
        cfg_img_pkv.value_cache[lidx] = torch.randn((7, 4, 32), dtype=torch.bfloat16)

    last_u8 = torch.randint(0, 256, (3, 17, 23), dtype=torch.uint8)
    sess = BagelSessionContext(
        main_ctx={"kv_lens": [19], "ropes": [19], "past_key_values": main_pkv},
        cfg_img_ctx={"kv_lens": [7], "ropes": [7], "past_key_values": cfg_img_pkv},
        cfg_text_prefix_len=11,
        last_img_u8=last_u8,
    )
    sess.cfg_text_ctx = {
        "kv_lens": [11],
        "ropes": [11],
        "past_key_values": _SimpleCache(n_layers),
    }
    for lidx in range(n_layers):
        sess.cfg_text_ctx["past_key_values"].key_cache[lidx] = main_pkv.key_cache[lidx][:11]
        sess.cfg_text_ctx["past_key_values"].value_cache[lidx] = main_pkv.value_cache[lidx][:11]

    meta, src_views = collect_bagel_stream_views(sess, include_cfg_text_dup=False, device=torch.device("cpu"))
    total_b = int(meta["total_bytes"])
    assert total_b > 4096

    partial, dst_views = prealloc_bagel_stream_recv(meta, _SimpleCache, _SimpleCache, device=torch.device("cpu"))
    chunk_b = 1537  # Intentionally odd non-aligned chunk size straddling multiple K/V tensors!
    stage = torch.empty((chunk_b,), dtype=torch.uint8)
    off = 0
    while off < total_b:
        n = min(chunk_b, total_b - off)
        assert copy_views_to_chunk(src_views, off, stage[:n]) == n
        assert copy_chunk_to_views(dst_views, off, stage[:n]) == n
        off += n

    restored = finalize_bagel_stream_recv(partial, meta, _SimpleCache, use_cow_rebind=True)
    assert restored.main_ctx is not None and restored.cfg_img_ctx is not None and restored.cfg_text_ctx is not None
    assert restored.last_img_u8 is not None and torch.equal(restored.last_img_u8, last_u8)
    for lidx in range(n_layers):
        assert torch.equal(restored.main_ctx["past_key_values"].key_cache[lidx], main_pkv.key_cache[lidx])
        assert torch.equal(restored.main_ctx["past_key_values"].value_cache[lidx], main_pkv.value_cache[lidx])
        assert torch.equal(restored.cfg_img_ctx["past_key_values"].key_cache[lidx], cfg_img_pkv.key_cache[lidx])
        assert torch.equal(restored.cfg_img_ctx["past_key_values"].value_cache[lidx], cfg_img_pkv.value_cache[lidx])
        assert torch.equal(restored.cfg_text_ctx["past_key_values"].key_cache[lidx], main_pkv.key_cache[lidx][:11])


def test_bridge_mllm_dit_quota_constrained_decouples_vlm_from_decoder_ranks(tmp_path: Path) -> None:
    """Under quota-constrained `bridge_mllm_dit`, Turn > 0 VLM turns re-route to VLM-hot ranks with exact `vlm_history`."""
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=2,
        model_family="synthetic",
        cptg_arch_override="bridge_mllm_dit",
        gpu_memory_quota_mib=12288.0,
        inter_turn_think_s_range=(0.0, 0.0),
    )
    eng = MorphServeClusterEngine(
        pol,
        tmp_root=tmp_path / "bridge_decouple",
        fleet=InProcessWorkerFleet(pol),
    )
    eng.start()
    eng.router.set_worker_state_fields(0, expert_alpha=0.0, kv_free_bytes=8 * 1024**3)
    eng.router.set_worker_state_fields(1, expert_alpha=1.0, kv_free_bytes=8 * 1024**3)

    vlm_ops: list[tuple[int, str, Any]] = []
    orig_rpc = eng._rpc
    orig_sync = eng._sync_worker_telemetry

    def _pinned_sync(rank: int, ack: dict[str, Any]) -> None:
        patched = dict(ack)
        if "resident_alpha" in patched:
            patched["resident_alpha"] = 0.0 if int(rank) == 0 else 1.0
        orig_sync(rank, patched)

    async def _intercept_rpc(rank: int, payload: dict[str, Any]) -> dict[str, Any]:
        op = str(payload.get("op", ""))
        if op in ("EXEC_AR", "PREP_DIT"):
            vlm_ops.append((int(rank), op, payload.get("vlm_history")))
        return await orig_rpc(rank, payload)

    eng._sync_worker_telemetry = _pinned_sync  # type: ignore[method-assign]
    eng._rpc = _intercept_rpc  # type: ignore[method-assign]
    try:
        suite = WorkloadSuite(
            name="bridge_decouple_2turn",
            trace_source="unit",
            base_qps=1.0,
            sessions=[
                InterleavedSession(
                    session_id="s_bridge_decouple",
                    quadrant="interleaved_co_creation",
                    source_dataset="unit",
                    arrival_offset_s=0.0,
                    turns=[
                        InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="describe apple", max_ar_tokens=2),
                        InterleavedTurn(
                            turn_idx=1,
                            modality_plan="dit_t2i",
                            prompt="draw red apple",
                            height=512,
                            width=512,
                            dit_steps=2,
                        ),
                        InterleavedTurn(turn_idx=2, modality_plan="ar_only", prompt="review image", max_ar_tokens=2),
                    ],
                )
            ],
        )
        rep = eng.run_suite(suite, target_qps=1.0)
    finally:
        eng.shutdown()

    assert rep.completed_sessions == 1
    assert rep.oom_sessions == 0
    assert rep.error_sessions == 0
    # Every VLM op (`EXEC_AR`, `PREP_DIT`) MUST execute on VLM-hot rank 0 (never thrash Decoder-hot rank 1)!
    assert len(vlm_ops) == 3
    assert all(rank == 0 for rank, _, _ in vlm_ops)
    # Turn 2 (`EXEC_AR` after Turn 1 shipped to rank 1) MUST carry Turn 0's exact `vlm_history`!
    assert vlm_ops[2][2] is not None and len(vlm_ops[2][2]) == 1 and vlm_ops[2][2][0][0] == "describe apple"


def test_chunked_nccl_stream_acquires_dst_lock_before_pinning_src_ctx(tmp_path: Path) -> None:
    """Chunked NCCL streaming must acquire `_gpu_locks[dst]` BEFORE sending `PIN_STREAM_CTX` to `src`."""
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=2,
        model_family="synthetic",
        inter_turn_think_s_range=(0.0, 0.0),
    )
    eng = MorphServeClusterEngine(
        pol,
        tmp_root=tmp_path / "chunked_dst_before_pin",
        fleet=InProcessWorkerFleet(pol),
    )
    eng._force_chunked_stream_for_test = True  # type: ignore[attr-defined]
    eng.start()
    pin_seen_with_dst_locked: list[bool] = []
    orig_rpc = eng._rpc

    async def _intercept_rpc(rank: int, payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("op") == "PIN_STREAM_CTX":
            pin_seen_with_dst_locked.append(bool(eng._gpu_locks[1].locked()))
        return await orig_rpc(rank, payload)

    eng._rpc = _intercept_rpc  # type: ignore[method-assign]

    async def _run() -> dict[str, Any]:
        eng._ensure_async_primitives()
        await orig_rpc(
            0,
            {
                "op": "EXEC_AR",
                "ctx_id": "ctx_pin_order",
                "prompt": "seed",
                "image_paths": [],
                "use_prev_image": False,
                "max_ar_tokens": 2,
                "prepare_for_dit": False,
            },
        )
        # Hold dst lock briefly so `_nccl_transfer_guard` must queue on dst BEFORE pinning src.
        await eng._gpu_locks[1].acquire(est_mem_bytes=0, est_exec_ms=10.0, slo_deadline_ms=0.0, op_priority=1)

        async def _release_soon() -> None:
            await asyncio.sleep(0.03)
            # While dst lock is held by another DiT turn, src MUST NOT have received PIN_STREAM_CTX yet!
            assert pin_seen_with_dst_locked == []
            eng._gpu_locks[1].release()

        rel_task = asyncio.create_task(_release_soon())
        async with eng._nccl_transfer_guard(
            0,
            1,
            "ctx_pin_order",
            "ctx_pin_order_dst",
            include_cfg_dup=False,
            est_state_bytes=128 * 1024 * 1024,
        ) as ship:
            out = dict(ship)
        await rel_task
        return out

    try:
        res = asyncio.run(_run())
    finally:
        eng.shutdown()

    assert res.get("status") == "ok"
    assert pin_seen_with_dst_locked == [True]


def test_worker_collect_ar_batch_session_srpt_and_barrier_isolation() -> None:
    """`WorkerRuntime._collect_ar_batch` prioritizes intact low-rem ARs, separates text/image batches, and respects barriers."""
    from morphserve.engine.worker_runtime import WorkerRuntime

    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=1, model_family="synthetic")
    rt = WorkerRuntime(
        rank=0,
        policy=pol,
        adapter=SyntheticCPTGAdapter(rank=0, policy=pol),
        peer_mesh=None,
        ack_sink=lambda _a: None,
        max_ar_batch_size=4,
    )
    now_s = time.perf_counter()

    # Enqueue: dead text -> intact image -> intact text -> intact text -> EXEC_DIT barrier -> post-barrier AR.
    # Purely causal ordering: intact text batches first, then intact serial image, then broken-SLO text (no `_rem_turns` oracle).
    rt.main_cmd_q.put({"op": "EXEC_AR", "ctx_id": "dead4", "_slo_intact": False, "_slo_budget_ms": 5000.0, "_worker_recv_s": now_s})
    rt.main_cmd_q.put({"op": "EXEC_AR", "ctx_id": "img3", "image_paths": ["a.png"], "_slo_intact": True, "_slo_budget_ms": 5000.0, "_worker_recv_s": now_s})
    rt.main_cmd_q.put({"op": "EXEC_AR", "ctx_id": "txt1a", "_slo_intact": True, "_slo_budget_ms": 5000.0, "_worker_recv_s": now_s})
    rt.main_cmd_q.put({"op": "EXEC_AR", "ctx_id": "txt1b", "_slo_intact": True, "_slo_budget_ms": 5000.0, "_worker_recv_s": now_s})
    rt.main_cmd_q.put({"op": "EXEC_DIT", "ctx_id": "dit_barrier"})
    rt.main_cmd_q.put({"op": "EXEC_AR", "ctx_id": "after_dit", "_slo_intact": True, "_slo_budget_ms": 5000.0, "_worker_recv_s": now_s})

    # Wave 1: ONLY intact rem=1 text ARs batch together (no img3 poisoning, no dead4 hitchhiking!).
    first = rt._pop_next_main_cmd(timeout=0.01)
    assert first is not None and first["op"] == "EXEC_AR"
    b1 = rt._collect_ar_batch(first)
    assert [c["ctx_id"] for c in b1] == ["txt1a", "txt1b"]

    # Wave 2: img3 (intact) runs alone BEFORE dead4 and BEFORE dit_barrier!
    second = rt._pop_next_main_cmd(timeout=0.01)
    assert second is not None and second["ctx_id"] == "img3"
    b2 = rt._collect_ar_batch(second)
    assert [c["ctx_id"] for c in b2] == ["img3"]

    # Wave 3: dead4 runs before EXEC_DIT barrier.
    third = rt._pop_next_main_cmd(timeout=0.01)
    assert third is not None and third["ctx_id"] == "dead4"
    b3 = rt._collect_ar_batch(third)
    assert [c["ctx_id"] for c in b3] == ["dead4"]

    # Next popped command MUST be the EXEC_DIT barrier (after_dit NEVER crossed it!).
    fourth = rt._pop_next_main_cmd(timeout=0.01)
    assert fourth is not None and fourth["op"] == "EXEC_DIT" and fourth["ctx_id"] == "dit_barrier"
    fifth = rt._pop_next_main_cmd(timeout=0.01)
    assert fifth is not None and fifth["ctx_id"] == "after_dit"


def test_worker_runtime_compact_recv_pool_reuses_and_reclaims() -> None:
    """Compact `ALLOC_RECV_BUF` (`<= 16 MiB`) recycles buffers after `UNPACK_CTX` and drops on `RECLAIM_HEADROOM`."""
    from morphserve.engine.worker_runtime import WorkerRuntime

    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=2, model_family="synthetic")
    alloc_calls: list[int] = []

    class _StubMesh:
        def alloc_recv_u8(self, nbytes: int) -> bytearray:
            alloc_calls.append(int(nbytes))
            return bytearray(int(nbytes))

        def recv_u8(
            self,
            nbytes: int,
            src_rank: int,
            *,
            out_tensor: Any = None,
            ready_event: Any = None,
        ) -> tuple[Any, float]:
            del src_rank, ready_event
            buf = out_tensor if out_tensor is not None else bytearray(int(nbytes))
            return buf[: int(nbytes)], 0.5

    ad = SyntheticCPTGAdapter(rank=1, policy=pol)
    ad.unpack_state = lambda new_ctx_id, meta, raw: int(meta["total_bytes"])  # type: ignore[method-assign]
    acks: list[dict[str, Any]] = []
    rt = WorkerRuntime(rank=1, policy=pol, adapter=ad, peer_mesh=_StubMesh(), ack_sink=acks.append)
    rt._pool_cpu_for_test = True

    meta = {"total_bytes": 4096, "logical_bytes": 4096}
    a1 = rt.handle_command({"op": "ALLOC_RECV_BUF", "cmd_id": "a1", "nbytes": 4096})
    assert a1 is not None and a1["status"] == "ok" and len(alloc_calls) == 1
    r1 = rt.handle_command({"op": "RECV_NCCL", "cmd_id": "r1", "src_rank": 0, "recv_id": a1["recv_id"], "meta": meta})
    assert r1 is not None and r1["status"] == "ok"
    u1 = rt.handle_command(
        {"op": "UNPACK_CTX", "cmd_id": "u1", "recv_id": a1["recv_id"], "new_ctx_id": "c1", "meta": meta}
    )
    assert u1 is not None and u1["status"] == "ok"
    assert len(rt._compact_recv_pool) == 1

    # Second compact recv MUST hit `_compact_recv_pool` (zero new `alloc_recv_u8` calls!).
    a2 = rt.handle_command({"op": "ALLOC_RECV_BUF", "cmd_id": "a2", "nbytes": 4096})
    assert a2 is not None and a2["status"] == "ok" and len(alloc_calls) == 1
    r2 = rt.handle_command({"op": "RECV_NCCL", "cmd_id": "r2", "src_rank": 0, "recv_id": a2["recv_id"], "meta": meta})
    assert r2 is not None and r2["status"] == "ok"
    u2 = rt.handle_command(
        {"op": "UNPACK_CTX", "cmd_id": "u2", "recv_id": a2["recv_id"], "new_ctx_id": "c2", "meta": meta}
    )
    assert u2 is not None and u2["status"] == "ok"
    assert len(rt._compact_recv_pool) == 1

    # `RECLAIM_HEADROOM` MUST release pooled buffers cleanly.
    rec = rt.handle_command({"op": "RECLAIM_HEADROOM", "cmd_id": "rec1", "needed_bytes": 4096})
    assert rec is not None and rec["status"] == "ok"
    assert len(rt._compact_recv_pool) == 0


def test_memory_slack_gpu_lock_feasible_wait_floor_and_hard_starvation() -> None:
    """`feasible_wait_ms` keeps a non-zero locked-holder floor and counts imminent hard-starving waiters."""
    import asyncio
    from morphserve.engine.cluster_engine import MemorySlackGpuLock

    async def _run() -> None:
        lk = MemorySlackGpuLock(0, mode="memory_slack", max_wait_aging_ms=45000.0)
        try:
            await lk.acquire(est_exec_ms=1000.0, slo_deadline_ms=0.0, op_priority=1)
            # Even after elapsed exceeds est_exec_ms (e.g. preemption stretch), locked GPU MUST NOT report <= 1 ms.
            lk._holder_start_ms = float(time.perf_counter() * 1000.0) - 5000.0
            now_ms = float(time.perf_counter() * 1000.0)
            assert lk.feasible_wait_ms(now_ms) >= 250.0

            # Add an expired waiter whose age >= 1.85 * max_wait_aging_ms: it WILL promote ahead of Bucket-0.
            w_task = asyncio.create_task(
                lk.acquire(
                    est_exec_ms=7000.0,
                    slo_deadline_ms=now_ms - 10000.0,
                    op_priority=1,
                    session_slo_intact=False,
                )
            )
            await asyncio.sleep(0)
            assert len(lk._waiters) == 1
            lk._waiters[0][0]["enqueue_ms"] = now_ms - 86000.0
            assert lk.feasible_wait_ms(now_ms) >= 7250.0
            lk.release()
            await w_task
            lk.release()
        finally:
            lk.close()

    asyncio.run(_run())


def test_causal_roundtrip_gamma_online_adaptation(tmp_path: Path) -> None:
    """Verify causal online sliding-window edit-continuation estimator adapts `gamma = 1 + p_edit` without future peeks."""
    from morphserve._core import ctrl_op

    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=2, model_family="synthetic")
    fleet = InProcessWorkerFleet(pol)
    eng = MorphServeClusterEngine(policy=pol, fleet=fleet, tmp_root=tmp_path / "causal_gamma")
    eng.start()
    try:
        # Cold start Laplace prior: (1 + 0) / (2 + 0) = 0.5 -> gamma = 1.5
        g0 = float(ctrl_op(eng._ctrl_handle, "causal_roundtrip_gamma")["gamma"])
        assert abs(g0 - 1.5) < 1e-6

        # Observe 10 single-turn DiT sessions (no follow-up edit -> gamma drops below 1.3)
        for i in range(10):
            eng._plan_turn_transition(
                eng._ctrl_handle,
                session_id=f"s_noedit_{i}",
                base_ctx_id=f"ctx_noedit_{i}",
                turn_idx=0,
                attempt=0,
                src_gpu=0,
                state_bytes=0,
                modality_plan="dit_t2i",
                height=512,
                dit_steps=20,
                now_ms=float(i * 100),
            )
            ctrl_op(eng._ctrl_handle, "observe_session_end", {"session_id": f"s_noedit_{i}"})
        g_low = float(ctrl_op(eng._ctrl_handle, "causal_roundtrip_gamma")["gamma"])
        assert 1.0 < g_low < 1.3

        # Now observe 20 4-turn chained editing sessions (3 edit continuations + 1 end per session -> gamma > 1.5)
        for i in range(20):
            for ti in (0, 1, 2, 3):
                eng._plan_turn_transition(
                    eng._ctrl_handle,
                    session_id=f"s_edit_{i}",
                    base_ctx_id=f"ctx_edit_{i}",
                    turn_idx=ti,
                    attempt=0,
                    src_gpu=0,
                    state_bytes=16 * 1024 * 1024 if ti > 0 else 0,
                    modality_plan="dit_t2i" if ti == 0 else "dit_edit",
                    height=512,
                    dit_steps=20,
                    now_ms=float(2000 + i * 100 + ti * 10),
                )
            ctrl_op(eng._ctrl_handle, "observe_session_end", {"session_id": f"s_edit_{i}"})
        g_hi = float(ctrl_op(eng._ctrl_handle, "causal_roundtrip_gamma")["gamma"])
        assert g_hi > g_low and g_hi > 1.5
    finally:
        eng.shutdown()


def test_honest_path_b_morphs_and_bagel_quota_planner(tmp_path: Path) -> None:
    """Verify strict separation of real H2D weight morphs (`loaded_layers > 0`) vs. local-hot execution (`0 bytes`),
    and validate `WorkerBudgetPlanner.compute_bagel_quota_overrides` / `verify_bagel_memory_quota`."""
    from morphserve.engine.config import WorkerBudgetPlanner

    # 1. Partial initial residency (`alpha=0.25`) -> real H2D weight morph (`path_b_morphs == path_b_weight_morphs == 1`, `local_hot == 0`)
    pol_cold = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=2,
        model_family="synthetic",
        initial_alphas={0: 0.25, 1: 0.25},
        inter_turn_think_s_range=(0.0, 0.0),
    )
    fleet_cold = InProcessWorkerFleet(pol_cold)
    eng_cold = MorphServeClusterEngine(policy=pol_cold, fleet=fleet_cold, tmp_root=tmp_path / "cold_morph")
    eng_cold.start()
    try:
        suite = WorkloadSuite(
            name="honest_morph_cold",
            trace_source="unit",
            base_qps=1.0,
            sessions=[
                InterleavedSession(
                    session_id="s_cold",
                    quadrant="interleaved_co_creation",
                    source_dataset="unit",
                    arrival_offset_s=0.0,
                    turns=[
                        InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="plan", max_ar_tokens=2),
                        InterleavedTurn(
                            turn_idx=1, modality_plan="dit_edit", prompt="render", height=512, width=512, dit_steps=2
                        ),
                    ],
                )
            ],
        )
        rep_cold = eng_cold.run_suite(suite, target_qps=1.0)
        assert rep_cold.completed_sessions == 1
        assert rep_cold.path_b_morphs == 1
        assert rep_cold.path_b_weight_morphs == 1
        assert rep_cold.path_b_local_hot == 0
        dit_rec = [r for r in rep_cold.sessions[0]["turn_records"] if r["modality_plan"] == "dit_edit"][0]
        assert dit_rec["morphed"] is True
        assert dit_rec["local_hot"] is False
        assert dit_rec["loaded_layers"] > 0 and dit_rec["h2d_weight_bytes"] > 0
    finally:
        eng_cold.shutdown()

    # 2. Full initial residency (`alpha=1.0`) -> already-hot local execution (`path_b_morphs == 0`, `local_hot == 1`)
    pol_hot = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=2,
        model_family="synthetic",
        initial_alphas={0: 1.0, 1: 1.0},
        inter_turn_think_s_range=(0.0, 0.0),
    )
    fleet_hot = InProcessWorkerFleet(pol_hot)
    eng_hot = MorphServeClusterEngine(policy=pol_hot, fleet=fleet_hot, tmp_root=tmp_path / "hot_local")
    eng_hot.start()
    try:
        rep_hot = eng_hot.run_suite(suite, target_qps=1.0)
        assert rep_hot.completed_sessions == 1
        assert rep_hot.path_b_morphs == 0
        assert rep_hot.path_b_weight_morphs == 0
        assert rep_hot.path_b_local_hot == 1
        dit_rec_hot = [r for r in rep_hot.sessions[0]["turn_records"] if r["modality_plan"] == "dit_edit"][0]
        assert dit_rec_hot["morphed"] is False
        assert dit_rec_hot["local_hot"] is True
        assert dit_rec_hot["loaded_layers"] == 0 and dit_rec_hot["h2d_weight_bytes"] == 0
    finally:
        eng_hot.shutdown()

    # 3. `WorkerBudgetPlanner` BAGEL constrained-memory quota contract (including hardware NVML enforcement
    #    and 33-35 GiB fine-KV allocation preventing single-session 1024px 4-turn KV starvation).
    ov_ms, bud_ms = WorkerBudgetPlanner.compute_bagel_quota_overrides("morphserve", num_gpus=8, constrained_gib=32.0)
    assert ov_ms["gpu_memory_quota_mib"] == 32768.0
    assert ov_ms["super_pool_mib"] == 12544
    assert ov_ms["fine_kv_pool_mib"] == 512
    assert ov_ms["allow_vmm_overflow"] is False
    assert bud_ms["cuda_nccl_reserve_mib"] == 1408.0
    assert (
        abs(
            (bud_ms["vmm_physical_pool_mib"] + bud_ms["runtime_pytorch_budget_mib"] + bud_ms["cuda_nccl_reserve_mib"])
            - 32768.0
        )
        < 1e-3
    )

    for q_gib, ngpus, exp_fine, exp_res, exp_pt in (
        (33.0, 1, 1024, 1216.0, 19008.0),
        (33.0, 8, 1024, 1408.0, 18816.0),
        (34.0, 1, 1408, 1216.0, 19648.0),
        (34.0, 8, 1408, 1408.0, 19456.0),
        (35.0, 1, 1920, 1216.0, 20160.0),
        (35.0, 8, 1920, 1408.0, 19968.0),
    ):
        ov_q, bud_q = WorkerBudgetPlanner.compute_bagel_quota_overrides("morphserve", num_gpus=ngpus, constrained_gib=q_gib)
        assert ov_q["super_pool_mib"] == 12544
        assert ov_q["fine_kv_pool_mib"] == exp_fine
        assert ov_q["allow_vmm_overflow"] is False
        assert bud_q["vmm_physical_pool_mib"] == float(12544 + exp_fine)
        assert bud_q["cuda_nccl_reserve_mib"] == exp_res
        assert bud_q["runtime_pytorch_budget_mib"] == exp_pt
        assert (
            abs(
                (bud_q["vmm_physical_pool_mib"] + bud_q["runtime_pytorch_budget_mib"] + bud_q["cuda_nccl_reserve_mib"])
                - q_gib * 1024.0
            )
            < 1e-3
        )
    _, bud_mono35 = WorkerBudgetPlanner.compute_bagel_quota_overrides("monolithic_dp", num_gpus=8, constrained_gib=35.0)
    assert bud_mono35["vmm_physical_pool_mib"] == 0.0
    assert bud_mono35["cuda_nccl_reserve_mib"] == 1344.0
    assert bud_mono35["runtime_pytorch_budget_mib"] == 34496.0
    pol_q = EnginePolicyConfig.from_preset("morphserve", num_gpus=8, **ov_ms)
    ver = WorkerBudgetPlanner.verify_bagel_memory_quota(
        {
            "peak_pytorch_reserved_mib": 16500.0,
            "vmm_physical_pool_mib": bud_ms["vmm_physical_pool_mib"],
            "peak_reserved_mib": 16500.0 + bud_ms["vmm_physical_pool_mib"],
            "peak_nvml_used_mib": 31900.0,
        },
        pol_q,
        constrained_gib=32.0,
    )
    assert ver["within_quota"] is True
    assert ver["nvml_within_quota"] is True
    assert ver["peak_nvml_used_mib"] == 31900.0

    # Even when PyTorch+VMM stays below quota, an NVML breach MUST fail `within_quota`.
    ver_nvml_bad = WorkerBudgetPlanner.verify_bagel_memory_quota(
        {
            "peak_pytorch_reserved_mib": 16500.0,
            "vmm_physical_pool_mib": bud_ms["vmm_physical_pool_mib"],
            "peak_reserved_mib": 16500.0 + bud_ms["vmm_physical_pool_mib"],
            "peak_nvml_used_mib": 34000.0,
        },
        pol_q,
        constrained_gib=32.0,
    )
    assert ver_nvml_bad["within_quota"] is False
    assert ver_nvml_bad["nvml_within_quota"] is False
    assert ver_nvml_bad["peak_nvml_used_mib"] == 34000.0


def test_nccl_stream_needs_recompute_serializes_on_main_thread(tmp_path: Path) -> None:
    """Verify `PIN_STREAM_CTX` returning `needs_recompute` releases `dst_gpu`, acquires `src_gpu`,
    runs `ENSURE_CTX_RESIDENT` on `src_gpu`'s main thread, re-acquires `dst_gpu`, and completes cleanly."""
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=2,
        model_family="synthetic",
        inter_turn_think_s_range=(0.0, 0.0),
    )
    eng = MorphServeClusterEngine(
        pol,
        tmp_root=tmp_path / "needs_recomp_stream",
        fleet=InProcessWorkerFleet(pol),
    )
    eng._force_chunked_stream_for_test = True  # type: ignore[attr-defined]
    eng.start()
    trace: list[tuple[int, str, bool, bool]] = []
    injected = {"recomp_needed": True}
    orig_rpc = eng._rpc

    async def _intercept_rpc(rank: int, payload: dict[str, Any]) -> dict[str, Any]:
        op = str(payload.get("op", ""))
        src_locked = bool(eng._gpu_locks[0].locked())
        dst_locked = bool(eng._gpu_locks[1].locked())
        trace.append((rank, op, src_locked, dst_locked))
        if op == "PIN_STREAM_CTX" and injected["recomp_needed"]:
            injected["recomp_needed"] = False
            return {"status": "needs_recompute", "ctx_id": payload.get("ctx_id")}
        if op == "ENSURE_CTX_RESIDENT":
            return {"status": "ok", "kv_bytes": 1024}
        return await orig_rpc(rank, payload)

    eng._rpc = _intercept_rpc  # type: ignore[method-assign]

    async def _run() -> dict[str, Any]:
        eng._ensure_async_primitives()
        await orig_rpc(
            0,
            {
                "op": "EXEC_AR",
                "ctx_id": "ctx_recomp_src",
                "prompt": "seed",
                "image_paths": [],
                "use_prev_image": False,
                "max_ar_tokens": 2,
                "prepare_for_dit": False,
            },
        )
        async with eng._nccl_transfer_guard(
            0,
            1,
            "ctx_recomp_src",
            "ctx_recomp_dst",
            include_cfg_dup=False,
            est_state_bytes=128 * 1024 * 1024,
        ) as ship:
            return dict(ship)

    try:
        out = asyncio.run(_run())
        assert out.get("status") == "ok"
        ops = [(r, op) for r, op, _, _ in trace]
        pin_indices = [i for i, (_, op) in enumerate(ops) if op == "PIN_STREAM_CTX"]
        ensure_indices = [i for i, (_, op) in enumerate(ops) if op == "ENSURE_CTX_RESIDENT"]
        assert len(pin_indices) == 2
        assert len(ensure_indices) == 1
        assert pin_indices[0] < ensure_indices[0] < pin_indices[1]
        # Verify lock discipline during ENSURE_CTX_RESIDENT: src_gpu=0 locked, dst_gpu=1 released (no AB-BA deadlock).
        rk, _, src_lk, dst_lk = trace[ensure_indices[0]]
        assert rk == 0 and src_lk is True and dst_lk is False
    finally:
        eng.shutdown()


def test_compute_phase_breakdown_turn_slo_attainment_pct_and_vllm_omni_priority_inbox() -> None:
    """P2-Code-3 + P1-Code-4 regressions: `turn_slo_attainment_pct` in `compute_phase_breakdown` and priority `release_q`."""
    import queue

    from morphserve.bench.harness import compute_phase_breakdown
    from morphserve.bench.run_vllm_omni_baseline_8gpu import _PriorityWorkerInbox

    sessions = [
        # Phase A: 4-turn ok session with 3/4 turns meeting explicit `slo_met` -> session SLO 0%, Turn SLO 75%
        {
            "session_id": "s_a0",
            "phase_label": "ar80_dit20",
            "status": "ok",
            "joint_slo_met": False,
            "ar_slo_met": True,
            "dit_slo_met": False,
            "planned_turns": 4,
            "turn_records": [
                {"turn_idx": 0, "modality_plan": "ar_only", "status": "ok", "slo_met": True},
                {"turn_idx": 1, "modality_plan": "dit_t2i", "status": "ok", "slo_met": True},
                {"turn_idx": 2, "modality_plan": "ar_only", "status": "ok", "slo_met": True},
                {"turn_idx": 3, "modality_plan": "dit_edit", "status": "ok", "slo_met": False},
            ],
        },
        # Phase B: 4-turn session that OOMs on Turn 1 (Turn 0 ok + met SLO; Turns 2-3 unreached) -> Turn SLO 25%
        {
            "session_id": "s_b0",
            "phase_label": "ar20_dit80",
            "status": "oom",
            "joint_slo_met": False,
            "ar_slo_met": False,
            "dit_slo_met": False,
            "planned_turns": 4,
            "turn_records": [
                {"turn_idx": 0, "modality_plan": "ar_only", "status": "ok", "ar_ttft_ms": 50.0, "ar_tpot_p95_ms": 50.0},
                {"turn_idx": 1, "modality_plan": "dit_t2i", "status": "oom"},
            ],
        },
        # Phase C: legacy compact session record without `turn_records` -> falls back to `joint_slo_met`
        {
            "session_id": "s_c0",
            "phase_label": "ar50_dit50",
            "status": "ok",
            "joint_slo_met": True,
            "ar_slo_met": True,
            "dit_slo_met": True,
        },
    ]
    pb = compute_phase_breakdown(sessions)
    assert pb["ar80_dit20"]["joint_slo_attainment_pct"] == 0.0
    assert pb["ar80_dit20"]["turn_slo_attainment_pct"] == 75.0
    assert pb["ar20_dit80"]["oom_sessions"] == 1
    assert pb["ar20_dit80"]["turn_slo_attainment_pct"] == 25.0
    assert pb["ar50_dit50"]["turn_slo_attainment_pct"] == 100.0

    # Priority `release_q` drains strictly before `RUN_TURN` in `_PriorityWorkerInbox`
    cmd_q: queue.Queue[Any] = queue.Queue()
    rel_q: queue.Queue[Any] = queue.Queue()
    cmd_q.put({"op": "RUN_TURN", "cmd_id": "turn_1"})
    rel_q.put({"op": "RELEASE", "cmd_id": "rel_1", "session_id": "s_done"})
    inbox = _PriorityWorkerInbox(cmd_q, rel_q)
    time.sleep(0.02)
    seen_order: list[str] = []
    while len(seen_order) < 2:
        rels, has_cmd, cmd = inbox.get_next()
        for r in rels:
            seen_order.append(str(r["cmd_id"]))
        if has_cmd and cmd is not None:
            seen_order.append(str(cmd["cmd_id"]))
    assert seen_order == ["rel_1", "turn_1"]
    cmd_q.put(None)
    rel_q.put(None)


def test_router_get_worker_single_op_inf_tmorph_and_unpaced_mode() -> None:
    """Workstream 5: `get_worker_state` calls single-worker C++ op `get_worker`, `t_morph_ms=-1.0` parses as `inf`,
    `use_pacer=False` configures contention-mode pacer, and closed `HalfNodeH2DPacer` raises RuntimeError."""
    from morphserve.router import HalfNodeH2DPacer, RouteDecision

    topo = default_topology_for(4, gpus_per_node=4)
    router = DualPathMorphRouter(topo, pacer=None, use_pacer=False)
    try:
        router.init_workers(num_gpus=4, role_of=lambda _g: "unified", initial_alphas={i: 1.0 for i in range(4)})
        # 1. use_pacer=False must NOT create a serialized max_concurrent_per_half=1 pacer
        assert router.pacer.max_concurrent_per_half >= 2

        # 2. get_worker_state invokes single-worker op "get_worker" instead of full "snapshot"
        ops_called: list[tuple[str, Any]] = []
        orig_op = router._op

        def _spy_op(op: str, payload: Any = None) -> dict[str, Any]:
            ops_called.append((op, payload))
            return orig_op(op, payload)

        router._op = _spy_op  # type: ignore[method-assign]
        ws = router.get_worker_state(2)
        assert ws.gpu_id == 2
        assert ops_called == [("get_worker", {"gpu_id": 2})]

        with pytest.raises(KeyError):
            router.get_worker_state(999)
    finally:
        router.close()

    # 3. C++ `-1.0` sentinel for +inf `t_morph_ms` maps to float("inf")
    dec = RouteDecision.from_dict(
        {
            "req_id": "req_inf",
            "path": "state_ship",
            "src_gpu": 0,
            "dst_gpu": 1,
            "t_ship_ms": 10.0,
            "t_morph_ms": -1.0,
            "chosen_cost_ms": 10.0,
            "selected_bw_gbps": 19.0,
            "effective_state_mib": 128.0,
            "reason": "infeasible_morph",
            "hop_tier": "intra_half",
        }
    )
    assert dec.t_morph_ms == float("inf")

    # 4. Closed HalfNodeH2DPacer raises RuntimeError on acquire_thread_slot
    pacer = HalfNodeH2DPacer(topo, max_concurrent_per_half=1)
    pacer.close()
    with pytest.raises(RuntimeError, match="closed"):
        with pacer.acquire_thread_slot(0):
            pass


def test_multinode_partial_start_failure_cleanup_and_asymmetric_5gpu_mirror_handshake(tmp_path: Path) -> None:
    """Workstream 5 (BUG-10): `TcpMultinodeWorkerFleet.start()` cleans up partial startup on mid-start failure,
    and 5-GPU asymmetric half-groups `[(0,1,2,3), (4,)]` complete mirror/NCCL barrier cleanly."""
    import queue as _q
    from types import SimpleNamespace
    from morphserve.router import ClusterTopologyProfile, PcieHalfGroup

    # 1. Partial startup failure cleanup in TcpMultinodeWorkerFleet
    pol4 = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=4,
        model_family="synthetic",
        use_shared_numa_mirror=False,
    )
    sent_to_remotes: list[tuple[int, dict[str, Any]]] = []
    drained_remotes: list[int] = []

    class _FakeHub:
        num_nodes = 2
        gpus_per_node = 2
        world_size = 4
        backend = "inproc_tcp"
        advertise_host = "127.0.0.1"
        adapter_factory = None

        def wait_for_remote_nodes(self) -> None:
            return None

        def set_ack_callback(self, cb: Any) -> None:
            del cb

        def set_fault_callback(self, cb: Any) -> None:
            del cb

        def send_to_remote(self, nr: int, msg: dict[str, Any]) -> None:
            sent_to_remotes.append((nr, dict(msg)))

        def recv_ctrl_from_remote(self, nr: int, expected_op: str, timeout_s: float | None = None) -> dict[str, Any]:
            del nr, expected_op, timeout_s
            raise RuntimeError("remote_node_1_failed_prepare")

        def drain_ctrl_until(self, nr: int, target_op: str, timeout_s: float = 15.0) -> dict[str, Any] | None:
            del target_op, timeout_s
            drained_remotes.append(nr)
            return {"op": "STOP_FLEET_DONE", "node_rank": nr}

    fleet = TcpMultinodeWorkerFleet(
        pol4,
        tmp_path,
        tmp_path,
        hub=_FakeHub(),  # type: ignore[arg-type]
        lazy_host_mirror=False,
    )
    with pytest.raises(RuntimeError, match="remote_node_1_failed_prepare"):
        fleet.start(on_ack=lambda _a: None)

    assert fleet._local_host is None
    assert fleet._started is False
    assert fleet._started_local is False
    assert fleet._started_remotes == set()
    ops_sent = [m["op"] for _, m in sent_to_remotes]
    assert ops_sent == ["START_FLEET", "STOP_FLEET"]
    assert sent_to_remotes[0][1]["lazy_host_mirror"] is False
    assert "topology" in sent_to_remotes[0][1]
    assert drained_remotes == [1]

    # 2. Asymmetric 5-GPU half-group `[(0,1,2,3), (4,)]` shared mirror + READY_FOR_NCCL handshake
    p2p5 = [[0.0 if i == j else 15.0 for j in range(5)] for i in range(5)]
    topo5 = ClusterTopologyProfile(
        num_gpus=5,
        gpu_names=["A100"] * 5,
        half_groups=[
            PcieHalfGroup(0, 0, (0, 1, 2, 3), 10.35, 8.75),
            PcieHalfGroup(1, 1, (4,), 10.35, 8.75),
        ],
        p2p_bw_gbps=p2p5,
        gpus_per_node=5,
    )
    pol5 = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=5,
        model_family="bagel",
        use_expert_pager=True,
        use_shared_numa_mirror=True,
    )
    host5 = LocalNodeWorkerHost(
        node_rank=0,
        gpus_per_node=5,
        policy=pol5,
        model_dir=tmp_path,
        bench_root=tmp_path,
        backend="mp_gpu",
        on_ack=lambda _a: None,
        topology=topo5,
        lazy_host_mirror=False,
    )
    host5._ack_q = _q.Queue()
    host5._cmd_qs = {r: _q.Queue() for r in range(5)}
    host5._procs = {r: SimpleNamespace(is_alive=lambda: True, exitcode=None) for r in range(5)}

    # Solo rank 4 sends READY_FOR_NCCL early; ranks 0..3 perform shared mirror handshake first!
    host5._ack_q.put({"op": "READY_FOR_NCCL", "rank": 4})
    host5._ack_q.put({"op": "INIT_LEADER_MIRROR", "rank": 0, "group_id": 0, "numa_node": 0, "pid": 111, "fd": 5, "nbytes": 4096, "inode": 99})
    for r in (1, 2, 3):
        host5._ack_q.put({"op": "INIT_FOLLOWER_READY", "rank": r, "group_id": 0, "numa_node": 0})
    for r in (0, 1, 2, 3):
        host5._ack_q.put({"op": "READY_FOR_NCCL", "rank": r})

    ready_map = host5._run_mp_shared_mirror_and_nccl_barrier()
    assert sorted(ready_map.keys()) == [0, 1, 2, 3, 4]
    for r in (0, 1, 2, 3):
        attach_msg = host5._cmd_qs[r].get_nowait()
        assert attach_msg["op"] == "ATTACH_SHARED_MIRROR"
    # Solo rank 4 MUST NOT receive ATTACH_SHARED_MIRROR!
    assert host5._cmd_qs[4].empty()


def test_state_shipper_paired_nccl_waits_for_recv_settle_and_shm_failure_unlinks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Workstream 5 (BUG-09): Paired NCCL failure waits for `recv_rpc` settle before `DROP_STREAM_RECV`,
    skips `DROP_STREAM_RECV` & faults hanging peer on timeout, and `ship_shm` unlinks shm on failure."""
    from morphserve.engine.state_transfer import ClusterStateShipper, MIB

    # 1. Send fails immediately while recv finishes 30ms later -> DROP_STREAM_RECV runs strictly AFTER recv_done
    events: list[str] = []

    async def _rpc_settle(rank: int, cmd: dict[str, Any]) -> dict[str, Any]:
        op = str(cmd["op"])
        if op == "PIN_STREAM_CTX":
            return {"status": "ok", "stream_id": "st_1", "meta": {"total_bytes": 96 * MIB, "logical_bytes": 96 * MIB}}
        if op == "PREP_STREAM_RECV":
            return {"status": "ok", "recv_id": "rv_1"}
        if op == "STREAM_SEND_NCCL":
            events.append("send_fail")
            raise RuntimeError("send_rank_error")
        if op == "STREAM_RECV_NCCL":
            await asyncio.sleep(0.03)
            events.append("recv_done")
            return {"status": "ok", "ship_ms": 1.0}
        if op == "DROP_STREAM_RECV":
            events.append("drop_recv")
            return {"status": "ok"}
        return {"status": "ok"}

    async def _run_settle() -> None:
        locks = [MemorySlackGpuLock(0, mode="fcfs", use_cpp=False), MemorySlackGpuLock(1, mode="fcfs", use_cpp=False)]
        shipper = ClusterStateShipper(
            rpc=_rpc_settle,
            acquire_exclusive_gpu=lambda g, **kw: locks[g].acquire(),
            gpu_locks=locks,
            xfer_locks=[asyncio.Lock(), asyncio.Lock()],
            staging_sems=[asyncio.Semaphore(1), asyncio.Semaphore(1)],
            await_bg_release_ctx=lambda _g, _c: asyncio.sleep(0),
            schedule_bg_release_ctx=lambda _g, _c: None,
            supports_stream_transfer_fn=lambda _s, _d: True,
            cptg_architecture="tight_mot",
            routing_mode="dual_path",
            peer_settle_timeout_s=1.0,
        )
        with pytest.raises(RuntimeError, match="send_rank_error"):
            async with shipper.nccl_transfer_guard(0, 1, "c0", "c1", False, est_state_bytes=96 * MIB):
                pass

    asyncio.run(_run_settle())
    assert events.index("recv_done") < events.index("drop_recv")

    # 2. Hanging recv peer exceeds peer_settle_timeout_s -> marks rank 1 faulted & skips DROP_STREAM_RECV
    hung_drops: list[str] = []
    faulted_calls: list[tuple[list[int], str]] = []

    async def _rpc_hang(rank: int, cmd: dict[str, Any]) -> dict[str, Any]:
        del rank
        op = str(cmd["op"])
        if op == "PIN_STREAM_CTX":
            return {"status": "ok", "stream_id": "st_h", "meta": {"total_bytes": 96 * MIB, "logical_bytes": 96 * MIB}}
        if op == "PREP_STREAM_RECV":
            return {"status": "ok", "recv_id": "rv_h"}
        if op == "STREAM_SEND_NCCL":
            raise RuntimeError("send_boom")
        if op == "STREAM_RECV_NCCL":
            await asyncio.sleep(10.0)
            return {"status": "ok"}
        if op == "DROP_STREAM_RECV":
            hung_drops.append(op)
            return {"status": "ok"}
        return {"status": "ok"}

    async def _run_hang() -> None:
        locks = [MemorySlackGpuLock(0, mode="fcfs", use_cpp=False), MemorySlackGpuLock(1, mode="fcfs", use_cpp=False)]
        shipper = ClusterStateShipper(
            rpc=_rpc_hang,
            acquire_exclusive_gpu=lambda g, **kw: locks[g].acquire(),
            gpu_locks=locks,
            xfer_locks=[asyncio.Lock(), asyncio.Lock()],
            staging_sems=[asyncio.Semaphore(1), asyncio.Semaphore(1)],
            await_bg_release_ctx=lambda _g, _c: asyncio.sleep(0),
            schedule_bg_release_ctx=lambda _g, _c: None,
            supports_stream_transfer_fn=lambda _s, _d: True,
            cptg_architecture="tight_mot",
            routing_mode="dual_path",
            on_rank_fault=lambda ranks, reason: faulted_calls.append((ranks, reason)),
            peer_settle_timeout_s=0.06,
        )
        with pytest.raises(RuntimeError, match="send_boom"):
            async with shipper.nccl_transfer_guard(0, 1, "c0", "c1", False, est_state_bytes=96 * MIB):
                pass

    asyncio.run(_run_hang())
    assert hung_drops == []
    assert faulted_calls and faulted_calls[0][0] == [1]

    # 3. ship_shm unlinks created shm segment if RECV_SHM fails
    unlinked_names: list[str] = []
    monkeypatch.setattr(ClusterStateShipper, "_unlink_shm_best_effort", staticmethod(unlinked_names.append))

    async def _rpc_shm_fail(rank: int, cmd: dict[str, Any]) -> dict[str, Any]:
        del rank
        if cmd["op"] == "SEND_SHM":
            return {"status": "ok", "meta": {"total_bytes": 16}, "bytes": 16}
        if cmd["op"] == "RECV_SHM":
            raise RuntimeError("dst_died")
        return {"status": "ok"}

    async def _run_shm_fail() -> None:
        locks = [MemorySlackGpuLock(0, mode="fcfs", use_cpp=False), MemorySlackGpuLock(1, mode="fcfs", use_cpp=False)]
        shipper = ClusterStateShipper(
            rpc=_rpc_shm_fail,
            acquire_exclusive_gpu=lambda g, **kw: locks[g].acquire(),
            gpu_locks=locks,
            xfer_locks=[asyncio.Lock(), asyncio.Lock()],
            staging_sems=[asyncio.Semaphore(1), asyncio.Semaphore(1)],
            await_bg_release_ctx=lambda _g, _c: asyncio.sleep(0),
            schedule_bg_release_ctx=lambda _g, _c: None,
            topo=default_topology_for(2, gpus_per_node=2),
        )
        with pytest.raises(RuntimeError, match="dst_died"):
            await shipper.ship_shm(0, 1, "c0", "c1")

    asyncio.run(_run_shm_fail())
    assert len(unlinked_names) == 1 and unlinked_names[0].startswith("ms_shm_")

