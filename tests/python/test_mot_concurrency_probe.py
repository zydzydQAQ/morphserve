"""Lightweight offline unit tests for OSDI '27 Motivation profilers (zero GPU / zero heavy torch).

Validates:
  1. `probe_mot_concurrency_hbm.py --dry-run` / `--synthetic` schema, static weight classification,
     exact HBM wall crossing-point math (A100-40GB 39.49 GiB & A800-80GB 79.15 GiB),
     `live_measured` vs `measured_unit_extrapolated` provenance tagging, and clean OOM handling.
  2. `probe_mot_hw_contrast.py --dry-run` schema, interconnect parsing (A100 PHB vs A800 NV8),
     bandwidth ratios, `--skip-multi-gpu` 1-GPU smoke mode, and DiT-vs-AR step-to-SLO ratios & CV.
  3. Kairos 1x1 A100 runner script (`20_osdi27_mot_concurrency_1gpu.sh`) `bash -n` syntax & guards.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

import pytest

from morphserve.bench import probe_mot_concurrency_hbm as mot_hbm
from morphserve.bench import probe_mot_hw_contrast as mot_hw

REPO_ROOT = Path(__file__).resolve().parents[2]
KAIROS_MOT_SCRIPT = REPO_ROOT / "deploy" / "kairos" / "scripts" / "20_osdi27_mot_concurrency_1gpu.sh"


# ==================== 1. probe_mot_concurrency_hbm Tests ====================


def test_parse_concurrency_list_and_weight_classification() -> None:
    assert mot_hbm.parse_concurrency_list("24,1,4,2,4,8,12,16") == [1, 2, 4, 8, 12, 16, 24]
    for bad in ("", "   ", "0,2", "-1,4", "abc"):
        with pytest.raises(ValueError):
            mot_hbm.parse_concurrency_list(bad)

    # Real BAGEL-7B-MoT parameter names across all 4 categories
    assert mot_hbm.classify_bagel_param_name("decoder.conv_in.weight", is_vae=True) == "vae"
    assert mot_hbm.classify_bagel_param_name("vit_model.vision_model.embeddings.patch_embedding.weight") == "vit"
    assert mot_hbm.classify_bagel_param_name("connector.fc1.weight") == "vit"
    assert mot_hbm.classify_bagel_param_name("language_model.model.layers.0.mlp_moe_gen.down_proj.weight") == "generation"
    assert mot_hbm.classify_bagel_param_name("language_model.model.layers.0.self_attn.q_proj_moe_gen.weight") == "generation"
    assert mot_hbm.classify_bagel_param_name("latent_pos_embed.pos_embed") == "generation"
    assert mot_hbm.classify_bagel_param_name("llm2vae.weight") == "generation"
    assert mot_hbm.classify_bagel_param_name("language_model.model.layers.0.mlp.down_proj.weight") == "understanding"
    assert mot_hbm.classify_bagel_param_name("language_model.lm_head.weight") == "understanding"


def test_concurrency_hbm_dry_run_schema_and_crossing_math(tmp_path: Path) -> None:
    out_json = tmp_path / "mot-concurrency-hbm.json"
    rc = mot_hbm.main(["--dry-run", "--output-json", str(out_json)])
    assert rc == 0
    assert out_json.is_file()

    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["schema"] == "morphserve.motivation.concurrency_hbm.v1"
    assert rep["mode"] == "dry_run_synthetic"
    assert rep["status"] == "ok"

    for req_key in (
        "gpu_metadata",
        "static_weights",
        "single_session_kv",
        "vae_decode_profile",
        "live_concurrency_sweep",
        "capacity_continuum",
    ):
        assert req_key in rep

    # Static weights sum consistently
    sw = rep["static_weights"]
    assert sw["total_gib"] == pytest.approx(
        sw["understanding_gib"] + sw["generation_gib"] + sw["vit_gib"] + sw["vae_gib"],
        abs=1e-3,
    )

    # Single-session 4-turn CoW saves ~50% vs unshared 3-way CFG
    kv = rep["single_session_kv"]
    assert kv["turns"] == 4
    assert len(kv["turn_progression"]) == 4
    assert kv["no_cow_kv_mib"] > kv["cow_kv_mib"] * 1.9
    assert kv["cow_savings_pct"] == pytest.approx(49.9, abs=0.5)

    # Verify exact crossing-point math against BOTH 40 GB (39.49 GiB) and 80 GB (79.15 GiB)
    cont = rep["capacity_continuum"]
    assert cont["hbm_walls_gib"]["a100_40gb"] == pytest.approx(39.49, abs=1e-3)
    assert cont["hbm_walls_gib"]["a800_80gb"] == pytest.approx(79.15, abs=1e-3)

    w = float(sw["total_gib"])
    vae = float(rep["vae_decode_profile"]["vae_spike_alloc_gib"])
    kv_nc = float(kv["no_cow_kv_gib"])
    kv_cw = float(kv["cow_kv_gib"])

    for wall_key, limit_gib in (("a100_40gb", 39.49), ("a800_80gb", 79.15)):
        cp = cont["crossing_points"][wall_key]
        for mode_name, per_kv in (("no_cow", kv_nc), ("cow", kv_cw)):
            row = cp[mode_name]
            expected_exact = (limit_gib - w - vae) / per_kv
            expected_max_fit = math.floor(expected_exact)
            assert row["exact_crossing_concurrency"] == pytest.approx(expected_exact, abs=1e-2)
            assert row["max_fitting_concurrency"] == expected_max_fit
            assert row["first_oom_concurrency"] == expected_max_fit + 1
            assert row["projected_at_max_fitting_gib"] <= limit_gib + 1e-6
            assert row["projected_at_first_oom_gib"] > limit_gib
        assert cp["cow_capacity_gain_x"] == pytest.approx(kv_nc / kv_cw, abs=1e-2)

    # Physical sanity: A100-40GB crosses under C=3 for no_cow; A800-80GB crosses before C=24 for no_cow!
    assert cont["crossing_points"]["a100_40gb"]["no_cow"]["first_oom_concurrency"] <= 3
    assert cont["crossing_points"]["a800_80gb"]["no_cow"]["first_oom_concurrency"] <= 24
    assert cont["crossing_points"]["a800_80gb"]["cow"]["max_fitting_concurrency"] >= 40

    # Dry-run never falsely labels continuum entries as `live_measured`
    for mode_name in ("no_cow", "cow"):
        series = cont["series"][mode_name]
        assert [r["concurrency"] for r in series] == list(range(1, 25))
        assert all(r["source"] == "measured_unit_extrapolated" for r in series)


def test_provenance_tagging_distinguishes_live_measured_vs_extrapolated() -> None:
    """Live non-OOM points get `source='live_measured'`; unattempted & OOM points get `'measured_unit_extrapolated'`."""
    # Simulate an A100-40GB live GPU run over C=[1, 2, 4, 8, 12, 16, 24]
    live_sweep = mot_hbm.simulate_concurrency_sweep(
        concurrency_list=[1, 2, 4, 8, 12, 16, 24],
        usable_hbm_gib=39.49,
        weights_gib=27.52,
        reserved_weights_gib=27.61,
        cuda_context_overhead_gib=0.42,
        no_cow_kv_gib=1.907,
        cow_kv_gib=0.955,
        vae_spike_alloc_gib=7.002,
        vae_spike_reserved_gib=8.36,
        vae_decode_ms=488.05,
        mark_live_measured=True,
    )

    # Verify OOM handling: script records OOM cleanly without aborting and keeps evaluating all C
    nc_rows = {r["concurrency"]: r for r in live_sweep["no_cow"]}
    cw_rows = {r["concurrency"]: r for r in live_sweep["cow"]}
    assert len(nc_rows) == 7 and len(cw_rows) == 7
    assert nc_rows[1]["oom"] is False and nc_rows[1]["vae_decode_ms"] == pytest.approx(488.05)
    assert nc_rows[2]["oom"] is True and nc_rows[2]["oom_phase"] == "vae_decode"
    assert nc_rows[8]["oom"] is True and nc_rows[8]["oom_phase"] == "kv_allocation"
    assert nc_rows[8]["sessions_allocated"] < 8
    assert cw_rows[1]["oom"] is False and cw_rows[2]["oom"] is False
    assert cw_rows[4]["oom"] is True

    cont = mot_hbm.build_capacity_continuum(
        weights_gib=27.52,
        reserved_weights_gib=27.61,
        no_cow_kv_per_session_gib=1.907,
        cow_kv_per_session_gib=0.955,
        vae_spike_alloc_gib=7.002,
        vae_spike_reserved_gib=8.36,
        current_gpu_usable_gib=39.49,
        live_sweep=live_sweep,
        max_concurrency=24,
    )

    nc_series = {r["concurrency"]: r for r in cont["series"]["no_cow"]}
    cw_series = {r["concurrency"]: r for r in cont["series"]["cow"]}

    # Live non-OOM points -> "live_measured"
    assert nc_series[1]["source"] == "live_measured"
    assert nc_series[1]["live_oom"] is False
    assert cw_series[1]["source"] == "live_measured"
    assert cw_series[2]["source"] == "live_measured"

    # Live OOM points -> "measured_unit_extrapolated" with `live_oom=True` preserved
    assert nc_series[4]["source"] == "measured_unit_extrapolated"
    assert nc_series[4]["live_attempted"] is True
    assert nc_series[4]["live_oom"] is True

    # Unattempted intermediate points (e.g., C=3, 5, 6, 7) -> "measured_unit_extrapolated" with `live_oom=None`
    assert nc_series[3]["source"] == "measured_unit_extrapolated"
    assert nc_series[3]["live_attempted"] is False
    assert nc_series[3]["live_oom"] is None


def test_concurrency_hbm_a800_dry_run_and_oom_classifier() -> None:
    rep_a800 = mot_hbm.run_dry_run_concurrency_probe(synthetic_gpu="a800_80gb")
    assert rep_a800["gpu_metadata"]["usable_hbm_gib"] == pytest.approx(79.15, abs=1e-3)
    nc_sweep = {r["concurrency"]: r for r in rep_a800["live_concurrency_sweep"]["no_cow"]}
    cw_sweep = {r["concurrency"]: r for r in rep_a800["live_concurrency_sweep"]["cow"]}
    # On A800-80GB, unshared CFG fits at C=16 but OOMs at C=24, whereas CoW fits through C=24!
    assert nc_sweep[16]["oom"] is False
    assert nc_sweep[24]["oom"] is True
    assert cw_sweep[24]["oom"] is False

    # OOM exception classifier only matches CUDA OOM errors
    assert mot_hbm._is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")) is True
    assert mot_hbm._is_cuda_oom(ValueError("unrelated shape mismatch")) is False


# ==================== 2. probe_mot_hw_contrast Tests ====================


def test_parse_interconnect_from_topo_text() -> None:
    # Real A100 Kairos nvidia-smi topo -m snippet (with ANSI escape sequences)
    a100_topo = (
        "\x1b[4mGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\x1b[0m\n"
        "GPU0\t X \tPHB\tPHB\tPHB\t0-79\n"
        "GPU1\tPHB\t X \tPHB\tPHB\t0-79\n"
    )
    a100_ic = mot_hw.parse_interconnect_from_topo_text(a100_topo, p2p_median_gbps=9.55, gpu_count=8)
    assert a100_ic["is_nvlink"] is False
    assert a100_ic["interconnect_type"] == "PCIe (PHB)"

    # A800-SXM4-80GB full-mesh NV8 topology
    a800_topo = (
        "GPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\n"
        "GPU0\t X \tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\n"
        "GPU1\tNV8\t X \tNV8\tNV8\tNV8\tNV8\tNV8\tNV8\n"
    )
    a800_ic = mot_hw.parse_interconnect_from_topo_text(a800_topo, p2p_median_gbps=165.0, gpu_count=8)
    assert a800_ic["is_nvlink"] is True
    assert a800_ic["nvlink_bond_width"] == 8
    assert a800_ic["interconnect_type"] == "NVLink (NV8)"

    single_ic = mot_hw.parse_interconnect_from_topo_text("", p2p_median_gbps=0.0, gpu_count=1)
    assert single_ic["interconnect_type"] == "single_gpu"
    assert single_ic["is_nvlink"] is False


def test_hw_contrast_dry_run_schema_and_ratios(tmp_path: Path) -> None:
    out_json = tmp_path / "mot-hw-contrast.json"
    rc = mot_hw.main(["--dry-run", "--synthetic-hw", "a800_nvlink", "--output-json", str(out_json)])
    assert rc == 0
    assert out_json.is_file()

    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["schema"] == "morphserve.motivation.hw_contrast.v1"
    assert rep["mode"] == "dry_run_synthetic"
    assert rep["status"] == "ok"

    meta = rep["gpu_topology_metadata"]
    assert meta["gpu_count"] == 8
    assert meta["hbm_gib"] == pytest.approx(79.15, abs=1e-2)
    assert meta["is_nvlink"] is True
    assert "NV8" in meta["interconnect_type"]

    bw = rep["bandwidth_contrast"]
    assert bw["multi_gpu_skipped"] is False
    assert bw["h2d_contention_drop_x"] == pytest.approx(
        bw["solo_h2d_gbps"] / bw["concurrent_4way_h2d_per_gpu_gbps"], abs=1e-2
    )
    assert bw["p2p_vs_4way_h2d_ratio_x"] == pytest.approx(
        bw["p2p_intra_half_median_gbps"] / bw["concurrent_4way_h2d_per_gpu_gbps"], abs=1e-2
    )
    assert bw["p2p_vs_solo_h2d_ratio_x"] == pytest.approx(
        bw["p2p_intra_half_median_gbps"] / bw["solo_h2d_gbps"], abs=1e-2
    )
    assert "0->1" in bw["nccl_p2p"]["pairs"]
    assert "0->4" in bw["nccl_p2p"]["pairs"]

    # Temporal granularity contrast ratios & per-layer CV
    temp = rep["temporal_granularity_contrast"]
    ar = temp["ar_tpot_b1"]
    eager_p50 = ar["eager_ar_tpot"]["p50_ms"]
    cg_p50 = ar["cudagraph_ar_tpot"]["p50_ms"]
    eager_slo = ar["eager_ar_tpot"]["slo_2x_ms"]
    cg_slo = ar["cudagraph_ar_tpot"]["slo_2x_ms"]
    assert eager_slo == pytest.approx(2.0 * eager_p50, abs=1e-3)
    assert cg_slo == pytest.approx(2.0 * cg_p50, abs=1e-3)
    assert ar["python_dispatch_tax_ms"] == pytest.approx(eager_p50 - cg_p50, abs=1e-3)

    for res_key in ("512x512", "1024x1024"):
        dit = temp["dit_3way_cfg_by_resolution"][res_key]
        assert dit["num_layers"] == 28
        assert dit["layer_median_ms"] > 0.0
        assert dit["layer_cv"] == pytest.approx(dit["layer_std_ms"] / dit["layer_mean_ms"], abs=1e-3)
        assert dit["layer_cv_pct"] == pytest.approx(dit["layer_cv"] * 100.0, abs=0.05)

        ratios = dit["ratios"]
        assert ratios == temp["step_to_slo_ratios"][res_key]
        assert ratios["step_to_eager_2x_slo_ratio"] == pytest.approx(dit["step_median_ms"] / eager_slo, abs=1e-2)
        assert ratios["step_to_cudagraph_2x_slo_ratio"] == pytest.approx(dit["step_median_ms"] / cg_slo, abs=1e-2)
        assert ratios["step_to_interactive_50ms_slo_ratio"] == pytest.approx(dit["step_median_ms"] / 50.0, abs=1e-2)
        assert ratios["layer_to_cudagraph_2x_slo_ratio"] == pytest.approx(dit["layer_median_ms"] / cg_slo, abs=1e-3)


def test_hw_contrast_skip_multi_gpu_and_a100_profile() -> None:
    rep_1g = mot_hw.run_dry_run_hw_contrast(skip_multi_gpu=True, synthetic_hw="a100_pcie")
    assert rep_1g["gpu_topology_metadata"]["gpu_count"] == 1
    assert rep_1g["gpu_topology_metadata"]["interconnect_type"] == "single_gpu"
    assert rep_1g["bandwidth_contrast"]["multi_gpu_skipped"] is True
    assert rep_1g["bandwidth_contrast"]["solo_h2d_gbps"] > 0.0
    assert rep_1g["bandwidth_contrast"]["p2p_0_1_gbps"] is None
    assert rep_1g["bandwidth_contrast"]["concurrent_4way_h2d_per_gpu_gbps"] is None

    # On A100-40GB, 1024x1024 3-way CFG step (~1149 ms) exceeds 2x CUDA-Graph SLO (~28.62 ms) by ~40x
    r_1024 = rep_1g["temporal_granularity_contrast"]["step_to_slo_ratios"]["1024x1024"]
    assert r_1024["step_to_cudagraph_2x_slo_ratio"] == pytest.approx(40.14, abs=1.0)
    assert r_1024["step_to_eager_2x_slo_ratio"] == pytest.approx(11.05, abs=0.5)


# ==================== 3. Kairos 1x1 A100 Runner Script Contract ====================


def test_kairos_mot_concurrency_script_syntax_and_guards() -> None:
    assert KAIROS_MOT_SCRIPT.is_file(), f"missing {KAIROS_MOT_SCRIPT}"
    proc = subprocess.run(["bash", "-n", str(KAIROS_MOT_SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    body = KAIROS_MOT_SCRIPT.read_text(encoding="utf-8")
    assert "morphserve_common.sh" in body
    assert "kairos_check_shared_storage" in body
    assert "KAIROS_MAX_USED_GIB" in body and "805" in body
    assert "KAIROS_MAX_PERCENT" in body and "80" in body
    assert "mot_concurrency_1gpu_" in body
    assert "mot-concurrency-hbm.json" in body
    assert "BUILD_INFO.json" in body
    assert "runtime-facts.json" in body
    assert "memory-summary.json" in body
    assert "probe_mot_concurrency_hbm" in body
