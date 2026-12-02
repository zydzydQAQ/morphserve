"""Pure-Python lightweight unit tests for Branch 2 & Branch 3 probes.

Validates without CUDA or heavy PyTorch imports:
  (a) Branch 2 additive Eager projection physics (asserting CPU dispatch overhead is NEVER
      multiplied by GPU SM slowdown ratio) and combined spatial-vs-temporal normalized throughput,
  (b) Branch 2 SM-split parser for `"92:16,88:20,76:32,64:44,54:54"` across GPU SM counts,
  (c) Branch 3 Eq. (3) M4 preemption feasibility under both `D_ar = 50 ms` and `D_ar = 2 * T_0`,
  (d) CLI `--help`, default argument parsing, and `--synthetic` end-to-end JSON generation
      for both probe scripts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from morphserve.bench import probe_innov2_green_ctx_piggyback as b2
from morphserve.bench import probe_m4_cudagraph_sensitivity as b3


# ==================== (a) Branch 2 Additive Eager Projection & Physics ====================


def test_additive_eager_projection_never_multiplies_cpu_overhead() -> None:
    """Real A100 88:20 B=1 measurements: CPU overhead must add linearly, NEVER multiply by GPU ratio."""
    # Ground-truth A100 88:20 B=1 numbers from prior innov2 probe:
    # solo GPU ring = 11.18 ms, concurrent GPU ring = 27.27 ms -> slowdown = 2.4393x.
    # Old buggy formula produced 51.2 * 2.4393 = 124.89 ms; correct additive model = 51.2 + 16.09 = 67.29 ms.
    phys = b2.compute_green_ctx_physics_metrics(
        gpu_kernel_ar_solo_ms=11.18,
        gpu_kernel_ar_iso_green_ms=24.94,
        gpu_kernel_ar_concurrent_ms=27.27,
        dit_solo_ms_per_layer=7.702,
        dit_iso_green_ms_per_layer=8.735,
        dit_concurrent_ms_per_layer=8.723,
        baseline_eager_tpot_ms=51.2,
    )

    assert phys["gpu_kernel_ar_solo_ms"] == pytest.approx(11.18, abs=1e-3)
    assert phys["gpu_kernel_ar_concurrent_ms"] == pytest.approx(27.27, abs=1e-3)
    assert phys["gpu_kernel_ar_delta_ms"] == pytest.approx(16.09, abs=1e-3)
    assert phys["gpu_kernel_ar_slowdown_x"] == pytest.approx(27.27 / 11.18, abs=1e-3)
    assert phys["gpu_kernel_exceeds_2x_slo"] is True

    # Additive Eager model: 51.2 + (27.27 - 11.18) = 67.29 ms (NOT 124.89 ms!)
    assert phys["additive_eager_tpot_ms"] == pytest.approx(67.29, abs=1e-2)
    buggy_multiplicative = 51.2 * (27.27 / 11.18)
    assert abs(phys["additive_eager_tpot_ms"] - buggy_multiplicative) > 50.0
    assert phys["additive_eager_meets_k15_slo"] is True

    # Invariance proof: adding +100 ms of pure host CPU overhead MUST shift additive_eager_tpot_ms
    # by EXACTLY +100.0 ms (derivative d(tpot)/d(cpu_overhead) == 1.0, NEVER gpu_slowdown_x!).
    phys_plus_cpu = b2.compute_green_ctx_physics_metrics(
        gpu_kernel_ar_solo_ms=11.18,
        gpu_kernel_ar_iso_green_ms=24.94,
        gpu_kernel_ar_concurrent_ms=27.27,
        dit_solo_ms_per_layer=7.702,
        dit_iso_green_ms_per_layer=8.735,
        dit_concurrent_ms_per_layer=8.723,
        baseline_eager_tpot_ms=151.2,
    )
    assert (phys_plus_cpu["additive_eager_tpot_ms"] - phys["additive_eager_tpot_ms"]) == pytest.approx(100.0, abs=1e-3)

    # DiT slowdown & combined normalized throughput vs 1.0 temporal M4 time-sharing baseline
    expected_dit_slow = 8.723 / 7.702
    expected_ar_slow = 27.27 / 11.18
    expected_comb_tp = (1.0 / expected_ar_slow) + (1.0 / expected_dit_slow)
    assert phys["dit_solo_ms_per_layer"] == pytest.approx(7.702, abs=1e-3)
    assert phys["dit_concurrent_ms_per_layer"] == pytest.approx(8.723, abs=1e-3)
    assert phys["dit_concurrent_slowdown_x"] == pytest.approx(expected_dit_slow, abs=1e-3)
    assert phys["combined_normalized_throughput"] == pytest.approx(expected_comb_tp, abs=1e-3)
    assert phys["temporal_m4_normalized_throughput_baseline"] == 1.0


def test_recompute_report_physics_replaces_buggy_multiplicative_projection() -> None:
    legacy_payload = {
        "check2_sm_l2_hbm_curve": {
            "partitions": [
                {
                    "initialized": True,
                    "total_sm_count": 108,
                    "dit_sm_count": 88,
                    "ar_sm_count": 20,
                    "curve": [
                        {
                            "batch_size": 1,
                            "ar_solo_28l_ms": 11.18,
                            "ar_iso_green_28l_ms": 24.94,
                            "ar_concurrent_28l_ms": 27.27,
                            "projected_bagel_ar_tpot_ms": 124.89,
                            "dit_solo_layer_ms": 7.702,
                            "dit_iso_green_layer_ms": 8.735,
                            "dit_concurrent_layer_ms": 8.723,
                        }
                    ],
                }
            ]
        }
    }
    recomputed = b2.recompute_report_physics(legacy_payload, baseline_eager_tpot_ms=51.2)
    row = recomputed["partitions"][0]["curve"][0]
    assert row["additive_eager_tpot_ms"] == pytest.approx(67.29, abs=1e-2)
    assert row["legacy_buggy_multiplicative_tpot_ms"] == pytest.approx(124.89, abs=1e-2)
    assert row["gpu_kernel_exceeds_2x_slo"] is True
    assert "sm_pareto_summary" in recomputed


def test_branch2_synthetic_sm_pareto_curve_shows_monotone_tradeoff() -> None:
    rep = b2.run_synthetic_sm_pareto_probe()
    assert rep["status"] == "ok"
    assert rep["resolved_sm_splits"] == ["92:16", "88:20", "76:32", "64:44", "54:54"]
    b1_points = rep["sm_pareto_summary"]["by_batch_size"]["B=1"]["pareto_points"]
    assert [p["ar_sm_count"] for p in b1_points] == [16, 20, 32, 44, 54]
    ar_slowdowns = [p["gpu_kernel_ar_slowdown_x"] for p in b1_points]
    dit_slowdowns = [p["dit_concurrent_slowdown_x"] for p in b1_points]
    # More AR SMs => monotonically lower AR slowdown & monotonically higher DiT slowdown
    assert ar_slowdowns == sorted(ar_slowdowns, reverse=True)
    assert dit_slowdowns == sorted(dit_slowdowns)


# ==================== (b) Branch 2 SM-Split Parser ====================


def test_parse_sm_splits_default_108sm_a100() -> None:
    splits = b2.parse_sm_splits(b2.DEFAULT_SM_SPLITS, total_sm_count=108, min_partition_sm=4, sm_alignment=2)
    assert splits == [(92, 16), (88, 20), (76, 32), (64, 44), (54, 54)]
    assert all(d + a == 108 for d, a in splits)


def test_parse_sm_splits_gracefully_adjusts_for_other_gpu_sm_counts() -> None:
    # H100 (132 SMs, min=8, align=8)
    h100_splits = b2.parse_sm_splits(b2.DEFAULT_SM_SPLITS, total_sm_count=132, min_partition_sm=8, sm_alignment=8)
    assert len(h100_splits) >= 4
    for dit_sm, ar_sm in h100_splits:
        assert dit_sm + ar_sm == 132
        assert dit_sm >= 8 and ar_sm >= 8
        assert ar_sm % 8 == 0

    # Smaller 64-SM GPU (min=4, align=2)
    small_splits = b2.parse_sm_splits(b2.DEFAULT_SM_SPLITS, total_sm_count=64, min_partition_sm=4, sm_alignment=2)
    assert len(small_splits) >= 4
    for dit_sm, ar_sm in small_splits:
        assert dit_sm + ar_sm == 64
        assert dit_sm >= 4 and ar_sm >= 4
        assert ar_sm % 2 == 0


def test_parse_sm_splits_legacy_format_and_validation() -> None:
    assert b2.parse_sm_splits("20,16", total_sm_count=108) == [(88, 20), (92, 16)]
    # Deduplication preserves first occurrence order
    assert b2.parse_sm_splits("88:20,88:20,92:16", total_sm_count=108) == [(88, 20), (92, 16)]
    for bad in ("", "   ", "abc", "92:0", "-4:16", "10:20:30"):
        with pytest.raises(ValueError):
            b2.parse_sm_splits(bad, total_sm_count=108)


# ==================== (c) Branch 3 Eq. (3) Feasibility Helper ====================


def test_eq3_interactive_50ms_sla_feasible_at_512x512() -> None:
    # CUDA-Graphed BAGEL AR T_0 = 13.4 ms, 512x512 DiT t_lay = 10.32 ms (28-layer step = 288.96 ms)
    res = b3.evaluate_eq3_feasibility(
        regime_name="interactive_sla_50ms",
        d_ar_ms=50.0,
        t_ar_ms=13.4,
        t_lay_ms=10.32,
        t_grd_ms=2.0,
        num_layers=28,
    )
    assert res.budget_ms == pytest.approx(34.6, abs=1e-3)
    assert res.raw_k_floor == 3
    assert res.feasible_layer_boundary is True
    assert res.k_clamped == 3
    assert res.predicted_meets_slo is True
    assert res.predicted_worst_case_tpot_ms <= 50.0
    # Step-level preemption (~302 ms) misses 50 ms interactive SLA by > 5.8x
    assert res.step_level_tpot_ms > 289.0
    assert res.step_level_slo_miss_ratio_x > 5.8
    assert res.boundary_shortfall_ms == 0.0
    assert res.infeasibility_reason == ""


def test_eq3_strict_2x_t0_infeasible_boundary_at_1024x1024() -> None:
    # Strict D_ar = 2.0 * T_0_cudagraph = 26.8 ms; 1024x1024 DiT t_lay = 38.4 ms >> budget (11.4 ms)
    res = b3.evaluate_eq3_feasibility(
        regime_name="strict_2x_cudagraph_t0",
        d_ar_ms=2.0 * 13.4,
        t_ar_ms=13.4,
        t_lay_ms=38.4,
        t_grd_ms=2.0,
        num_layers=28,
    )
    assert res.budget_ms == pytest.approx(11.4, abs=1e-3)
    assert res.raw_k_floor == 0
    assert res.feasible_layer_boundary is False
    assert res.k_clamped == 1
    assert res.predicted_meets_slo is False
    assert res.boundary_shortfall_ms == pytest.approx(38.4 - 11.4, abs=1e-2)
    assert res.infeasibility_reason == "t_lay_exceeds_d_ar_minus_t_ar_minus_t_grd"
    assert res.recommended_execution_strategy == "intra_layer_preemption_or_disaggregated_execution"


def test_eq3_dual_slo_regimes_and_synthetic_branch3_probe() -> None:
    reg_512 = b3.evaluate_dual_slo_regimes(t0_cudagraph_ms=13.4, t_lay_ms=10.32, guard_ms=2.0)
    assert reg_512["interactive_sla_50ms"]["feasible_layer_boundary"] is True
    assert reg_512["strict_2x_cudagraph_t0"]["feasible_layer_boundary"] is True
    assert reg_512["strict_2x_cudagraph_t0"]["k_clamped"] == 1

    reg_1024 = b3.evaluate_dual_slo_regimes(t0_cudagraph_ms=13.4, t_lay_ms=38.4, guard_ms=2.0)
    assert reg_1024["strict_2x_cudagraph_t0"]["feasible_layer_boundary"] is False
    assert reg_1024["strict_2x_cudagraph_t0_zero_guard"]["feasible_layer_boundary"] is False

    rep = b3.run_synthetic_m4_cudagraph_probe()
    assert rep["status"] == "ok"
    a_b = rep["check_a_ar_decode_cudagraph_vs_eager"]["by_batch_size"]
    assert a_b["B=1"]["python_dispatch_tax_ms"] > 30.0
    assert a_b["B=8"]["cudagraph_microbatch_speedup_vs_b1_x"] > 5.0
    assert rep["check_b_m4_dit_interleaving"]["512x512"]["eq3_feasibility"]["interactive_sla_50ms"]["feasible_layer_boundary"] is True
    assert rep["check_b_m4_dit_interleaving"]["1024x1024"]["eq3_feasibility"]["strict_2x_cudagraph_t0"]["feasible_layer_boundary"] is False
    c = rep["check_c_batch_invariant_triton_overhead"]
    assert c["attempted"] is True
    assert c["all_b_triton_full28l_bit_exact"] is True
    assert "b1_triton_vs_cublas_logits_max_abs_diff" in c


# ==================== (d) CLI --help & Argument Parsing ====================


def test_branch2_cli_help_defaults_and_synthetic_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = b2.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.sm_splits == "92:16,88:20,76:32,64:44,54:54"
    assert defaults.batch_sizes == "1,2,4"
    assert defaults.baseline_eager_tpot_ms == pytest.approx(51.2)
    assert defaults.synthetic is False

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])
    assert exc_info.value.code == 0
    help_txt = capsys.readouterr().out
    assert "--sm-splits" in help_txt
    assert "--baseline-eager-tpot-ms" in help_txt
    assert "--synthetic" in help_txt

    out_json = tmp_path / "branch2_synth.json"
    rc = b2.main(["--synthetic", "--sm-splits", "92:16,88:20,54:54", "--output-json", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "synthetic_cpu"
    assert payload["resolved_sm_splits"] == ["92:16", "88:20", "54:54"]


def test_branch3_cli_help_defaults_and_synthetic_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = b3.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.batch_sizes == "1,2,4,8"
    assert defaults.ctx_len == 1024
    assert defaults.resolutions == "512,1024"
    assert defaults.interactive_sla_ms == pytest.approx(50.0)
    assert defaults.guard_ms == pytest.approx(2.0)
    assert defaults.synthetic is False

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])
    assert exc_info.value.code == 0
    help_txt = capsys.readouterr().out
    assert "--ctx-len" in help_txt
    assert "--resolutions" in help_txt
    assert "--interactive-sla-ms" in help_txt
    assert "--synthetic" in help_txt

    out_json = tmp_path / "branch3_synth.json"
    rc = b3.main(["--synthetic", "--batch-sizes", "1,2,4,8", "--output-json", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "synthetic_cpu"
    assert sorted(payload["check_a_ar_decode_cudagraph_vs_eager"]["by_batch_size"].keys()) == [
        "B=1",
        "B=2",
        "B=4",
        "B=8",
    ]
