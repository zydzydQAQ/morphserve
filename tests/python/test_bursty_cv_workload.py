"""Pure-Python unit tests for synthetic Gamma(CV) arrival generation, CLI wiring, and CV telemetry."""

from __future__ import annotations

import math

from pathlib import Path

import pytest

from morphserve.bench import run_phase2_bagel_main
from morphserve.engine.config import (
    EnginePolicyConfig,
    RunWindowOptions,
    SELECTABLE_POLICIES,
    VARIANT_POLICIES,
    build_ablation_configs,
    is_valid_policy_name,
)
from morphserve.engine.workload import (
    InterleavedSession,
    InterleavedTurn,
    WorkloadSuite,
    build_time_window_suite,
    compute_arrival_cv,
    generate_gamma_arrivals,
)


def _make_base_suite(num_per_quad: int = 10) -> WorkloadSuite:
    sessions: list[InterleavedSession] = []
    quad_plans = (
        ("multi_image_vqa", "ar_only"),
        ("visual_cot", "cot_then_dit"),
        ("multiturn_edit", "dit_edit"),
        ("interleaved_co_creation", "ar_only"),
    )
    for q_name, plan in quad_plans:
        for i in range(num_per_quad):
            sessions.append(
                InterleavedSession(
                    session_id=f"{q_name}_{i}",
                    quadrant=q_name,
                    source_dataset="unit_test",
                    arrival_offset_s=float(i),
                    turns=[InterleavedTurn(turn_idx=0, modality_plan=plan, prompt=f"p_{i}")],
                )
            )
    return WorkloadSuite(
        name="unit_main_mix",
        trace_source="burstgpt+gentd26",
        base_qps=0.25,
        sessions=sessions,
    )


def test_generate_gamma_arrivals_empirical_cv_accuracy() -> None:
    """Synthetic Gamma(CV) generator matches target CV across {0.0, 0.5, 1.0, 2.0, 4.0, 6.0}."""
    # Deterministic CV=0.0 -> evenly spaced, empirical CV exactly 0.0.
    zero_offsets = generate_gamma_arrivals(0.25, 100, 0.0, seed=2026)
    assert len(zero_offsets) == 100
    assert zero_offsets[0] == 0.0
    assert compute_arrival_cv(zero_offsets) == pytest.approx(0.0, abs=1e-9)

    measured: list[float] = []
    specs = (
        (0.5, 4000, 0.08),
        (1.0, 4000, 0.10),
        (2.0, 6000, 0.12),
        (4.0, 20000, 0.15),
        (6.0, 40000, 0.20),
    )
    for target_cv, n_pts, rel_tol in specs:
        offsets = generate_gamma_arrivals(0.25, n_pts, target_cv, seed=2026)
        assert len(offsets) == n_pts
        assert offsets[0] == 0.0
        assert all(offsets[i] >= offsets[i - 1] for i in range(1, n_pts))
        emp_cv = compute_arrival_cv(offsets)
        measured.append(emp_cv)
        assert emp_cv == pytest.approx(target_cv, rel=rel_tol), (
            f"target_cv={target_cv}: empirical CV={emp_cv:.4f} outside rel_tol={rel_tol}"
        )
    # Strictly increasing empirical burstiness across the CV ladder.
    assert all(measured[i] < measured[i + 1] for i in range(len(measured) - 1))


def test_generate_gamma_arrivals_global_span_scaling_is_cv_invariant() -> None:
    """Scaling by a single global `target_span_s` preserves empirical inter-arrival CV with 0.0% distortion."""
    for target_cv in (0.5, 1.0, 2.0, 4.0, 6.0):
        unscaled = generate_gamma_arrivals(0.25, 120, target_cv, seed=2026, target_span_s=None)
        scaled = generate_gamma_arrivals(0.25, 120, target_cv, seed=2026, target_span_s=480.0)
        assert scaled[0] == 0.0
        assert scaled[-1] == pytest.approx(480.0, abs=1e-6)
        assert all(scaled[i] >= scaled[i - 1] for i in range(1, len(scaled)))
        cv_unscaled = compute_arrival_cv(unscaled)
        cv_scaled = compute_arrival_cv(scaled)
        assert cv_scaled == pytest.approx(cv_unscaled, abs=1e-4)


def test_generate_gamma_arrivals_determinism_and_edge_cases() -> None:
    """Same seed is bit-identical, different seeds diverge, and edge counts / invalid CVs are handled safely."""
    a = generate_gamma_arrivals(0.25, 60, 2.0, seed=2026, target_span_s=240.0)
    b = generate_gamma_arrivals(0.25, 60, 2.0, seed=2026, target_span_s=240.0)
    c = generate_gamma_arrivals(0.25, 60, 2.0, seed=2027, target_span_s=240.0)
    assert a == b
    assert a != c

    assert generate_gamma_arrivals(0.25, 0, 2.0) == []
    assert generate_gamma_arrivals(0.25, 1, 2.0) == [0.0]
    assert compute_arrival_cv([]) == 0.0
    assert compute_arrival_cv([0.0]) == 0.0
    assert compute_arrival_cv([0.0, 4.0]) == 0.0
    assert compute_arrival_cv([5.0, 5.0, 5.0, 5.0]) == 0.0

    for bad_cv in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            generate_gamma_arrivals(0.25, 10, bad_cv)


def test_build_time_window_suite_gamma_and_dual_trace_backward_compat() -> None:
    """Default `dual_trace` stays bit-identical; `gamma` sets `trace_source=gamma_cv<cv>` and preserves window geometry."""
    base = _make_base_suite(num_per_quad=12)
    burst_deltas = [0.2, 1.5, 0.4, 2.1, 0.8, 0.3, 1.1, 0.6, 3.0, 0.5] * 5
    gentd_deltas = [0.5, 0.9, 1.8, 0.3, 1.2, 2.4, 0.7, 0.4, 1.5, 0.6] * 5

    # Default vs explicit `dual_trace` is 100% bit-identical.
    s_default = build_time_window_suite(base, 0.25, burst_deltas, gentd_deltas, arrival_duration_s=240.0)
    s_explicit = build_time_window_suite(
        base, 0.25, burst_deltas, gentd_deltas, arrival_duration_s=240.0, arrival_pattern="dual_trace"
    )
    assert s_default.trace_source == "burstgpt+gentd26"
    assert s_default.to_dict() == s_explicit.to_dict()

    # Synthetic Gamma(CV=4.0) preserves window bounds, sets trace_source, and preserves un-winsorized CV.
    s_gamma = build_time_window_suite(
        base,
        0.25,
        None,
        None,
        arrival_duration_s=480.0,
        warmup_s=60.0,
        steady_s=390.0,
        cooldown_s=30.0,
        arrival_pattern="gamma",
        arrival_cv=4.0,
        arrival_seed=2026,
    )
    assert s_gamma.trace_source == "gamma_cv4"
    assert s_gamma.warmup_s == pytest.approx(60.0)
    assert s_gamma.cooldown_s == pytest.approx(30.0)
    assert s_gamma.steady_s == pytest.approx(s_gamma.arrival_duration_s - 90.0, abs=1e-2)
    offsets = [s.arrival_offset_s for s in s_gamma.sessions]
    assert offsets[0] == 0.0
    assert offsets[-1] == pytest.approx(s_gamma.arrival_duration_s, abs=1e-3)
    direct = generate_gamma_arrivals(0.25, len(offsets), 4.0, seed=2026, target_span_s=s_gamma.arrival_duration_s)
    assert offsets == direct

    with pytest.raises(ValueError):
        build_time_window_suite(base, 0.25, None, None, arrival_pattern="unknown_pattern")

    # Seed determinism and divergence for un-smoothed `dual_trace`, plus legacy `dual_trace_paced` alias.
    s_seed26 = build_time_window_suite(base, 0.40, burst_deltas, gentd_deltas, arrival_duration_s=240.0, arrival_seed=2026)
    s_seed26_dup = build_time_window_suite(base, 0.40, burst_deltas, gentd_deltas, arrival_duration_s=240.0, arrival_seed=2026)
    s_seed27 = build_time_window_suite(base, 0.40, burst_deltas, gentd_deltas, arrival_duration_s=240.0, arrival_seed=2027)
    s_paced = build_time_window_suite(base, 0.40, burst_deltas, gentd_deltas, arrival_duration_s=240.0, arrival_pattern="dual_trace_paced")
    assert [s.arrival_offset_s for s in s_seed26.sessions] == [s.arrival_offset_s for s in s_seed26_dup.sessions]
    assert [s.arrival_offset_s for s in s_seed26.sessions] != [s.arrival_offset_s for s in s_seed27.sessions]
    assert len(s_paced.sessions) == len(s_seed26.sessions)


def test_unsmoothed_dual_trace_preserves_empirical_burstiness_and_steady_counts() -> None:
    """Default `dual_trace` preserves true heavy-tailed burstiness (steady CV > 1.5) while hitting
    target steady session counts cleanly and deterministically across seeds and QPS rates."""
    # Construct a 65% AR / 35% DiT base suite matching Interleaved-Bench v2 (`main_mix_v2_80`).
    v2_sessions: list[InterleavedSession] = []
    idx = 0
    for quad, cnt in (
        ("interleaved_co_creation", 24),
        ("multiturn_edit", 20),
        ("multi_image_vqa", 20),
        ("visual_cot_highres", 16),
    ):
        for i in range(cnt):
            plan = (
                "ar_only"
                if quad in ("interleaved_co_creation", "multi_image_vqa")
                else ("dit_edit" if quad == "multiturn_edit" else ("cot_then_dit" if i % 2 == 0 else "dit_t2i"))
            )
            v2_sessions.append(
                InterleavedSession(
                    session_id=f"{quad}_{idx:03d}",
                    quadrant=quad,
                    source_dataset="unit_v2",
                    arrival_offset_s=0.0,
                    turns=[InterleavedTurn(turn_idx=0, modality_plan=plan, prompt=f"p_{idx}")],
                )
            )
            idx += 1
    v2_base = WorkloadSuite(name="unit_v2_65_35", trace_source="burstgpt+gentd26", base_qps=0.6, sessions=v2_sessions)

    # Synthetic heavy-tailed trace (CV ~ 2.6 AR / 4.5 DiT) always available offline.
    syn_ar = [0.25] * 140 + [0.75] * 40 + [2.5] * 14 + [10.0] * 5 + [22.0]
    syn_dit = [0.10] * 150 + [0.40] * 35 + [2.0] * 10 + [15.0] * 4 + [35.0]
    m_ar, m_dit = sum(syn_ar) / len(syn_ar), sum(syn_dit) / len(syn_dit)
    syn_ar = [d / m_ar for d in syn_ar]
    syn_dit = [d / m_dit for d in syn_dit]

    unsmoothed = build_time_window_suite(
        v2_base, 0.80, syn_ar, syn_dit, arrival_duration_s=240.0, min_sessions=40, min_steady_sessions=80, arrival_seed=2026
    )
    paced = build_time_window_suite(
        v2_base, 0.80, syn_ar, syn_dit, arrival_duration_s=240.0, min_sessions=40, min_steady_sessions=80, arrival_pattern="dual_trace_paced"
    )
    ws, we = unsmoothed.warmup_s, unsmoothed.warmup_s + unsmoothed.steady_s
    st_unsmoothed = [s.arrival_offset_s for s in unsmoothed.sessions if ws - 1e-6 <= s.arrival_offset_s <= we + 1e-6]
    st_paced = [s.arrival_offset_s for s in paced.sessions if ws - 1e-6 <= s.arrival_offset_s <= we + 1e-6]
    assert len(st_unsmoothed) >= 119
    assert compute_arrival_cv(st_unsmoothed) > 1.5
    assert compute_arrival_cv(st_unsmoothed) > compute_arrival_cv(st_paced) + 0.5

    # When real BurstGPT + GenTD26 traces exist in the repo, verify all 6 QPS points x 3 seeds directly.
    sources_dir = Path(__file__).resolve().parents[2] / "data" / "bench_sources"
    b_csv = sources_dir / "burstgpt_1_sample.csv"
    g_csv = sources_dir / "gentd26_lora_request_trace.csv"
    if b_csv.is_file() and g_csv.is_file():
        from morphserve.bench.interleaved_bench import load_burstgpt_interarrivals, load_gentd26_interarrivals

        b_real = load_burstgpt_interarrivals(b_csv, max_events=2000)
        g_real = load_gentd26_interarrivals(g_csv, max_events=2000)
        for seed in (2026, 2027, 2028):
            for qps in (0.15, 0.20, 0.25, 0.40, 0.80, 1.10):
                tw = build_time_window_suite(
                    v2_base,
                    qps,
                    b_real,
                    g_real,
                    arrival_duration_s=240.0,
                    min_sessions=40,
                    min_steady_sessions=80,
                    warmup_s=60.0,
                    steady_s=150.0,
                    cooldown_s=30.0,
                    arrival_seed=seed,
                )
                all_offs = [s.arrival_offset_s for s in tw.sessions]
                w0, w1 = tw.warmup_s, tw.warmup_s + tw.steady_s
                st_offs = [t for t in all_offs if w0 - 1e-6 <= t <= w1 + 1e-6]
                assert len(st_offs) >= 79, f"seed={seed} q={qps}: steady_sessions={len(st_offs)} < 79"
                assert compute_arrival_cv(all_offs) > 1.5, f"seed={seed} q={qps}: actual_cv <= 1.5"
                assert compute_arrival_cv(st_offs) > 1.5, f"seed={seed} q={qps}: steady_cv <= 1.5"


def test_new_evaluation_and_ablation_presets_python_registry() -> None:
    """Verify `prism_tetriserve_wt_queue`, `no_substep_preempt`, and `no_queue_sched` are registered
    in Python `config.py` and match C++ preset/ablation semantics when `libmorphserve_core.so` is present."""
    for name in ("prism_tetriserve_wt_queue", "no_substep_preempt", "no_queue_sched"):
        assert name in VARIANT_POLICIES
        assert name in SELECTABLE_POLICIES
        assert is_valid_policy_name(name) is True

    from morphserve._core import resolve_core_so

    try:
        resolve_core_so(auto_build=False)
    except FileNotFoundError:
        return

    p_ms = EnginePolicyConfig.from_preset("morphserve", num_gpus=8)
    p_wt = EnginePolicyConfig.from_preset("prism_tetriserve_whole_turn", num_gpus=8)
    p_wt_q = EnginePolicyConfig.from_preset("prism_tetriserve_wt_queue", num_gpus=8)
    p_no_sub = EnginePolicyConfig.from_preset("no_substep_preempt", num_gpus=8)
    p_no_q = EnginePolicyConfig.from_preset("no_queue_sched", num_gpus=8)

    # `prism_tetriserve_wt_queue` matches `prism_tetriserve_whole_turn` except `gpu_queue_mode="memory_slack"`.
    assert p_wt.gpu_queue_mode == "fcfs"
    assert p_wt_q.gpu_queue_mode == "memory_slack"
    assert p_wt_q.enable_dit_slo_preempt_guard is False
    assert p_wt_q.kv_vmm_only is True
    assert p_wt_q.preemption_mode == "step_preemptive_whole_turn"
    assert p_wt_q.use_idle_kv_swap is True
    assert p_wt_q.with_overrides(policy_name="prism_tetriserve_whole_turn", gpu_queue_mode="fcfs") == p_wt

    # `no_substep_preempt` matches `morphserve` except `preemption_mode="step_preemptive_whole_turn"`.
    assert p_no_sub.preemption_mode == "step_preemptive_whole_turn"
    assert p_no_sub.enable_dit_slo_preempt_guard is False
    assert p_no_sub.with_overrides(policy_name="morphserve", preemption_mode="layer_chunk") == p_ms

    # `no_queue_sched` works identically via `from_preset` and `build_ablation_configs`.
    assert p_no_q.gpu_queue_mode == "fcfs"
    assert p_no_q.enable_dit_slo_preempt_guard is False
    assert p_no_q.with_overrides(policy_name="morphserve", gpu_queue_mode="memory_slack") == p_ms

    abl = dict(build_ablation_configs(num_gpus=8))
    assert "no_substep_preempt" in abl
    assert abl["no_substep_preempt"] == p_no_sub
    assert abl["no_queue_sched"] == p_no_q
    assert abl["no_m4_layer_chunk"].preemption_mode == "non_preemptive"


def test_cli_flags_and_global_guard5_default_off() -> None:
    """CLI exposes Gamma CV & SLO scale flags backward-compatibly, and `EnginePolicyConfig` defaults Guard (5) OFF."""
    assert EnginePolicyConfig(policy_name="morphserve").enable_dit_slo_preempt_guard is False

    parser = run_phase2_bagel_main.build_arg_parser()
    # Existing CLI invocation without new flags parses cleanly with backward-compatible defaults.
    base_args = parser.parse_args(
        ["--mode", "suite_a", "--model-dir", "/m", "--bench-root", "/b", "--output-dir", "/o"]
    )
    assert base_args.arrival_pattern == "dual_trace"
    assert base_args.arrival_cv is None
    assert base_args.arrival_seed == 2026
    assert base_args.slo_scale_k is None
    assert base_args.dit_slo_scale_k is None

    # New flags parse cleanly.
    ext_args = parser.parse_args(
        [
            "--mode", "suite_a", "--model-dir", "/m", "--bench-root", "/b", "--output-dir", "/o",
            "--arrival-pattern", "gamma", "--arrival-cv", "4.0", "--arrival-seed", "2027",
            "--slo-scale-k", "2.5", "--dit-slo-scale-k", "3.5",
        ]
    )
    assert ext_args.arrival_pattern == "gamma"
    assert ext_args.arrival_cv == pytest.approx(4.0)
    assert ext_args.arrival_seed == 2027
    assert ext_args.slo_scale_k == pytest.approx(2.5)
    assert ext_args.dit_slo_scale_k == pytest.approx(3.5)

    opts = RunWindowOptions(slo_scale_k=2.5, dit_slo_scale_k=3.5)
    assert opts.slo_scale_k == pytest.approx(2.5)
    assert opts.dit_slo_scale_k == pytest.approx(3.5)


def test_report_aggregator_arrival_cv_when_core_built() -> None:
    """When `libmorphserve_core.so` is present (e.g. Kairos Stage-1), verify C++ `ReportAggregator`
    emits exact `actual_arrival_cv` and `steady_arrival_cv` on unsorted outcomes."""
    from morphserve._core import control_rpc, resolve_core_so

    try:
        resolve_core_so(auto_build=False)
    except FileNotFoundError:
        pytest.skip("libmorphserve_core.so not built locally on WSL; validated on Kairos Stage-1")

    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=8)
    assert pol.enable_dit_slo_preempt_guard is False

    # Construct outcomes with known unsorted arrival offsets spanning [0, 240] (steady window [60, 210]).
    all_offsets = [0.0, 20.0, 50.0, 62.0, 63.0, 90.0, 91.0, 150.0, 205.0, 220.0, 240.0]
    unsorted_offsets = list(reversed(all_offsets))
    outcomes = [
        {
            "session_id": f"s{i}",
            "quadrant": "visual_cot",
            "arrival_offset_s": off,
            "status": "ok",
            "e2e_ms": 6000.0,
            "active_jct_ms": 6000.0,
            "planned_turns": 1,
            "ar_ttfts_ms": [150.0],
            "ar_tpots_ms": [50.0, 51.0],
            "dit_turns_ms": [5000.0],
            "dit_turn_heights": [512],
            "dit_turn_steps": [20],
            "ar_slo_met": True,
            "dit_slo_met": True,
            "joint_slo_met": True,
        }
        for i, off in enumerate(unsorted_offsets)
    ]
    agg = control_rpc(
        "ctrl.aggregate_report",
        {
            "policy": pol.to_dict(),
            "suite_name": "gamma_cv_unit",
            "offered_qps": 0.25,
            "wall_seconds": 250.0,
            "host_shmem_delta_gib": 0.0,
            "outcomes": outcomes,
            "worker_stats": [],
        },
    )
    expected_all_cv = compute_arrival_cv(all_offsets)
    steady_offsets = [x for x in all_offsets if 60.0 <= x <= 210.0]
    expected_steady_cv = compute_arrival_cv(steady_offsets)
    assert math.isfinite(agg["actual_arrival_cv"]) and math.isfinite(agg["steady_arrival_cv"])
    assert agg["actual_arrival_cv"] == pytest.approx(expected_all_cv, abs=1e-3)
    assert agg["steady_arrival_cv"] == pytest.approx(expected_steady_cv, abs=1e-3)
