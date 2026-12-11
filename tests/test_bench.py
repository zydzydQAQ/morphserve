"""Interface tests for `bench/` policies, workloads, metrics, exactness, CLI, T1 robustness, and `scripts/` tools."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import pytest

from bench.cli import verify_cross_node_routing
from bench.exactness import (
    compute_ssim_rgb,
    extract_final_number,
    is_degenerate_output,
    pil_sha256,
    score_mmvet_answer,
)
from bench.metrics import OperatorSloProfile, aggregate_run_report, compute_sustainable_qps, evaluate_session_slos
from bench.policies import (
    ALL_POLICIES,
    build_ablation_suite,
    build_policy,
    compute_quota_config,
    verify_quota_budget,
)
from bench.t1_robustness import main as t1_robustness_main
from bench.workloads import (
    WorkloadSuite,
    build_internvlu_suite,
    build_synthetic_interleaved_suite,
    build_time_window_suite,
    compute_arrival_cv,
    deterministic_think_s,
    generate_gamma_arrivals,
    hamilton_apportion,
)
from crossfade.protocol import SessionResult, TurnMetrics


@pytest.mark.parametrize("policy_name", ALL_POLICIES)
def test_all_crossfade_policies_construct_cleanly(policy_name: str) -> None:
    cfg = build_policy(policy_name, num_gpus=8)
    assert cfg.num_gpus == 8 and cfg.name == policy_name


def test_quota_budgets_and_ablation_presets() -> None:
    bagel_cfg, b_budget = compute_quota_config(build_policy("crossfade", num_gpus=8), constrained_gib=35.0)
    assert bagel_cfg.vmm.super_handle_mib == 0 and bagel_cfg.vmm.super_pool_mib == 0 and bagel_cfg.vmm.fine_kv_pool_mib == 0
    assert bagel_cfg.vmm.gpu_memory_quota_mib == 35840.0 and b_budget["quota_mib"] == 35840.0 and not bagel_cfg.vmm.allow_overflow
    assert verify_quota_budget({"peak_pytorch_reserved_mib": 17000.0, "vmm_physical_pool_mib": 13568.0}, b_budget)["within_quota"]

    ivlu_cfg, i_budget = compute_quota_config(build_policy("crossfade", num_gpus=8, model_family="internvl_u"), constrained_gib=12.0)
    assert ivlu_cfg.vmm.super_handle_mib == 0 and ivlu_cfg.vmm.gpu_memory_quota_mib == 12288.0
    assert len(build_ablation_suite(num_gpus=8)) == 7
    assert verify_quota_budget({"peak_pytorch_reserved_mib": 3000.0, "vmm_physical_pool_mib": 8224.0}, i_budget)["within_quota"]

    u2_cfg, _ = compute_quota_config(build_policy("uniform_2mib", num_gpus=8, model_family="internvl_u"), constrained_gib=12.0)
    assert u2_cfg.vmm.super_handle_mib == 2 and u2_cfg.vmm.gpu_memory_quota_mib == 12288.0

    nv_bagel, _ = compute_quota_config(build_policy("no_vmm", num_gpus=8), constrained_gib=35.0)
    assert not nv_bagel.vmm.use_vmm and nv_bagel.vmm.gpu_memory_quota_mib == 35840.0 and not nv_bagel.vmm.allow_overflow

    assert build_policy("kv_always_swap", num_gpus=8).vmm.kv_eviction_mode == "swap"
    assert build_policy("no_live_contention", num_gpus=8).use_live_contention is False

    with pytest.raises(ValueError, match="banned from CrossfadeOrchestrator"):
        build_policy("monolithic_dp", num_gpus=8)

    prof = OperatorSloProfile()
    assert prof.ar_ttft_text_ms == 125.0 and prof.internvlu_dit_512_step_ms == 145.0


def test_workloads_hamilton_gamma_cv_internvlu_and_think_time() -> None:
    counts = hamilton_apportion(10, {"a": 1.0, "b": 2.0, "c": 3.0})
    assert sum(counts.values()) == 10 and counts["c"] >= counts["b"] >= counts["a"]

    even = generate_gamma_arrivals(1.0, 20, cv=0.0, target_span_s=19.0)
    assert compute_arrival_cv(even) == pytest.approx(0.0, abs=1e-6)
    bursty = generate_gamma_arrivals(1.0, 200, cv=2.5, seed=2026, target_span_s=200.0)
    assert bursty[-1] == pytest.approx(200.0, abs=1e-4) and compute_arrival_cv(bursty) > 1.5

    t1 = deterministic_think_s("sess_1", 1, 2.0, 25.0, dist="lognormal", median_s=6.0, sigma=0.75)
    t2 = deterministic_think_s("sess_1", 1, 2.0, 25.0, dist="lognormal", median_s=6.0, sigma=0.75)
    assert t1 == t2 and 2.0 <= t1 <= 25.0

    base = build_synthetic_interleaved_suite(num_sessions=16, offered_qps=0.5)
    win = build_time_window_suite(base, target_qps=0.5, arrival_duration_s=60.0, min_sessions=20, arrival_pattern="gamma", arrival_cv=1.5)
    assert len(win.sessions) == 30 and WorkloadSuite.from_dict(win.to_dict()).name == win.name

    ivlu_suite = build_internvlu_suite(num_sessions=12, offered_qps=1.2)
    assert len(ivlu_suite.sessions) == 12


def test_metrics_slo_aggregation_sustainable_qps_and_multi_image_scale() -> None:
    prof = OperatorSloProfile()
    good = SessionResult(
        session_id="s0", quadrant="interleaved_co_creation", status="ok", e2e_ms=1200.0, arrival_offset_s=10.0,
        turns=[TurnMetrics(0, "cot_then_dit", ar_ttft_ms=200.0, ar_tpots_ms=[40.0, 45.0], dit_ms=4000.0, height=512, dit_steps=20)],
    )
    slow = SessionResult(
        session_id="s1", quadrant="interleaved_co_creation", status="ok", e2e_ms=9000.0, arrival_offset_s=20.0,
        turns=[TurnMetrics(0, "ar_only", ar_ttft_ms=200.0, ar_tpots_ms=[250.0, 260.0])],
    )
    assert evaluate_session_slos(good, profile=prof).joint_slo_met
    assert not evaluate_session_slos(slow, profile=prof).ar_slo_met

    rep_hi = aggregate_run_report(
        [good] * 10, policy_name="crossfade", suite_name="s", num_gpus=8, offered_qps=0.40,
        meta={"wall_seconds": 10.0, "worker_stats": [{"peak_reserved_mib": 15000.0, "peak_nvml_mib": 16000.0, "vmm_pool_mib": 2048.0}]},
        profile=prof, warmup_s=0.0, steady_s=0.0,
    )
    rep_lo = aggregate_run_report(
        [good] * 5 + [slow] * 5, policy_name="crossfade", suite_name="s", num_gpus=8, offered_qps=0.80,
        meta={"wall_seconds": 10.0, "worker_stats": []}, profile=prof,
    )
    assert rep_hi.joint_slo_attainment_pct == 100.0 and rep_lo.joint_slo_attainment_pct == 50.0
    assert compute_sustainable_qps([rep_hi, rep_lo], slo_threshold_pct=90.0) == {"crossfade": 0.40}

    assert prof.ar_ttft_slo_ms(has_image=True, num_images=2, image_res=512, k=2.0) > prof.ar_ttft_slo_ms(
        has_image=True, num_images=1, image_res=512, k=2.0
    )
    sess = SessionResult(
        session_id="hi_res_inspect", quadrant="multiturn_edit", status="ok", e2e_ms=10000.0,
        turns=[
            TurnMetrics(turn_idx=0, modality_plan="dit_t2i", dit_ms=18000.0, height=1024, dit_steps=20),
            TurnMetrics(turn_idx=1, modality_plan="ar_only", has_image=True, num_images=1, image_res=0, ar_ttft_ms=4200.0, ar_tpots_ms=[55.0, 56.0]),
        ],
    )
    v = evaluate_session_slos(sess, profile=prof, ar_k=2.0, dit_k=3.0)
    assert v.ar_slo_met and v.dit_slo_met and v.joint_slo_met


def test_exactness_routing_check_and_t1_robustness_synthetic(tmp_path: Path) -> None:
    img_a = Image.new("RGB", (32, 32), color=(120, 80, 40))
    img_b = Image.new("RGB", (32, 32), color=(120, 80, 40))
    assert pil_sha256(img_a) == pil_sha256(img_b)
    metrics = compute_ssim_rgb(img_a, img_b)
    assert metrics["ssim"] == 1.0 and metrics["mae_u8"] == 0.0

    assert is_degenerate_output("00000000000000000000")
    assert extract_final_number(r"Therefore the answer is \boxed{42}.") == "42"
    assert score_mmvet_answer("The total count is 7 apples.", "7") == 1.0
    assert score_mmvet_answer("A red lantern hangs near the window.", "red lantern") == 1.0

    chk = verify_cross_node_routing(world_size=16, gpus_per_node=8)
    assert chk["routing_pass"]

    out_rob = tmp_path / "t1_rob.json"
    assert t1_robustness_main(["--synthetic", "--out-json", str(out_rob)]) == 0
    rob = json.loads(out_rob.read_text(encoding="utf-8"))
    assert rob["group_d_tier1_sublayer"]["bit_exact"] is True
    assert rob["group_d_tier1_sublayer"]["eliminates_1024_floor"] is True
    # 15/16 offsets phase-lock on first yield; the 1 offset in [51.0, 54.5) ms is
    # intentionally protected by Rule-2 leader safety (solo 51.0 ms beats 2-batch 54.5 ms).
    assert rob["group_e_uniform_antiphase"]["deadline_precedence_coalesced"]["phase_lock_rate_pct"] == 93.75
    assert rob["group_e_uniform_antiphase"]["uncoalesced_b1"]["phase_lock_rate_pct"] == 0.0
