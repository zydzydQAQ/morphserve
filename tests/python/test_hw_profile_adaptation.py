"""Offline unit tests for hardware-adaptive NVLink topology and solo-calibrated SLO anchor loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from morphserve.engine.config import (
    EnginePolicyConfig,
    build_ablation_configs,
    build_static_split_configs,
)
from morphserve.router.topology import (
    ClusterTopologyProfile,
    PcieHalfGroup,
    _derive_p2p_caps,
    default_operator_profile,
    load_topology_json,
    resolve_runtime_topology,
    slice_topology,
)
from morphserve.tools.calibrate_hw_profile import build_calibrated_operator_profile


def _make_nvlink_8gpu_topo() -> ClusterTopologyProfile:
    n = 8
    p2p = [[0.0 if i == j else 172.5 for j in range(n)] for i in range(n)]
    groups = [
        PcieHalfGroup(0, 0, (0, 1, 2, 3), aggregate_h2d_gbps=44.0, solo_h2d_gbps=22.5),
        PcieHalfGroup(1, 1, (4, 5, 6, 7), aggregate_h2d_gbps=44.0, solo_h2d_gbps=22.5),
    ]
    intra_cap, cross_cap = _derive_p2p_caps(p2p, groups, base_intra_cap=19.67, base_cross_cap=9.98)
    return ClusterTopologyProfile(
        num_gpus=n,
        gpu_names=["NVIDIA A800-SXM4-80GB"] * n,
        half_groups=groups,
        p2p_bw_gbps=p2p,
        intra_half_p2p_cap_gbps=intra_cap,
        cross_half_p2p_cap_gbps=cross_cap,
        inter_node_p2p_cap_gbps=25.0,
        gpus_per_node=8,
        intra_node_handoff_ms=3.0,
        inter_node_handoff_ms=8.0,
    )


def test_derive_p2p_caps_preserves_pcie_and_scales_nvlink() -> None:
    groups = [
        PcieHalfGroup(0, 0, (0, 1, 2, 3), 10.35, 8.75),
        PcieHalfGroup(1, 1, (4, 5, 6, 7), 10.35, 8.75),
    ]
    pcie_mat = [[0.0 if i == j else (10.5 if (i < 4) == (j < 4) else 8.2) for j in range(8)] for i in range(8)]
    intra_pcie, cross_pcie = _derive_p2p_caps(pcie_mat, groups, base_intra_cap=19.67, base_cross_cap=9.98)
    assert intra_pcie == pytest.approx(19.67)
    assert cross_pcie == pytest.approx(9.98)

    nv_mat = [[0.0 if i == j else 170.0 for j in range(8)] for i in range(8)]
    intra_nv, cross_nv = _derive_p2p_caps(nv_mat, groups, base_intra_cap=19.67, base_cross_cap=9.98)
    assert intra_nv == pytest.approx(680.0)
    assert cross_nv == pytest.approx(680.0)


def test_resolve_runtime_topology_loads_module2_report_and_slices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nv_topo = _make_nvlink_8gpu_topo()
    rep_path = tmp_path / "module2-report.json"
    rep_path.write_text(json.dumps({"schema": "morphserve.phase1.module2.v1", "live_topology": nv_topo.to_dict()}), encoding="utf-8")

    monkeypatch.setenv("MORPHSERVE_TOPOLOGY_JSON", str(rep_path))
    loaded8 = resolve_runtime_topology(8)
    assert loaded8.num_gpus == 8
    assert loaded8.effective_p2p_gbps(0, 1) == pytest.approx(172.5)
    assert loaded8.effective_p2p_gbps(0, 5) == pytest.approx(172.5)
    assert loaded8.effective_p2p_gbps(0, 5, concurrent_cross_half=4) == pytest.approx(172.5)

    loaded4 = resolve_runtime_topology(4)
    assert loaded4.num_gpus == 4
    assert loaded4.effective_p2p_gbps(0, 3) == pytest.approx(172.5)

    sliced = slice_topology(load_topology_json(rep_path), num_gpus=2)
    assert sliced.num_gpus == 2
    assert sliced.gpu_names == ["NVIDIA A800-SXM4-80GB", "NVIDIA A800-SXM4-80GB"]


def test_op_profile_env_override_and_policy_slo_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MORPHSERVE_OP_PROFILE_JSON", raising=False)
    base_prof = default_operator_profile()
    base_pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=8)
    assert base_pol.ar_tpot_slo_ms == pytest.approx(101.40, abs=0.5)

    cal_prof, prov = build_calibrated_operator_profile(
        module1_report={
            "steps": 20,
            "baseline_reference": {"ref_gen_ms": 3800.0},
            "test1b_1024_overlap_sweep": [{"alpha": 1.0, "dit_only_ms": 14000.0, "vae_only_ms": 320.0}],
        },
        module4_report={"solo_baselines": {"unloaded_ar_tpot_p50_ms": 39.5}},
        base_profile=base_prof,
    )
    assert cal_prof.ar_tpot_ms == pytest.approx(39.5)
    assert cal_prof.bagel_dit_1024_step_ms == pytest.approx(700.0)
    assert cal_prof.bagel_vae_1024_ms == pytest.approx(320.0)
    assert "ar_tpot_ms" in prov["applied_overrides"]

    op_path = tmp_path / "hw_op_profile.json"
    op_path.write_text(json.dumps({"operator_profile": cal_prof.to_dict()}), encoding="utf-8")
    monkeypatch.setenv("MORPHSERVE_OP_PROFILE_JSON", str(op_path))

    active_prof = default_operator_profile()
    assert active_prof.ar_tpot_ms == pytest.approx(39.5)

    pol_a800 = EnginePolicyConfig.from_preset("morphserve", num_gpus=8)
    assert pol_a800.ar_tpot_slo_ms == pytest.approx(79.0)
    assert pol_a800.dit_1024_slo_ms == pytest.approx(cal_prof.dit_turn_slo_ms(1024, k=3.0, model_family="bagel"))

    # Explicit override still wins over env calibration.
    pol_explicit = EnginePolicyConfig.from_preset("morphserve", num_gpus=8, ar_tpot_slo_ms=101.4)
    assert pol_explicit.ar_tpot_slo_ms == pytest.approx(101.4)

    abls = build_ablation_configs(num_gpus=8)
    assert all(cfg.ar_tpot_slo_ms == pytest.approx(79.0) for _, cfg in abls)

    splits = build_static_split_configs(num_gpus=8)
    assert all(cfg.ar_tpot_slo_ms == pytest.approx(79.0) for _, cfg in splits)


def test_bagel_main_cli_supports_ablations_only_and_skip_accuracy() -> None:
    from morphserve.bench.run_phase2_bagel_main import build_arg_parser

    parser = build_arg_parser()
    args_a = parser.parse_args([
        "--mode", "suite_a", "--model-dir", "/tmp/m", "--bench-root", "/tmp/b", "--output-dir", "/tmp/o",
        "--ablations-only", "--ablation-qps", "1.4",
    ])
    assert args_a.ablations_only is True
    assert args_a.ablation_qps == pytest.approx(1.4)

    args_b = parser.parse_args([
        "--mode", "suite_b", "--model-dir", "/tmp/m", "--bench-root", "/tmp/b", "--output-dir", "/tmp/o",
        "--skip-accuracy", "--phase-shift-qps", "1.2",
    ])
    assert args_b.skip_accuracy is True
    assert args_b.phase_shift_qps == pytest.approx(1.2)


def test_default_operator_profile_stat_cache_and_vllm_omni_topology_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workstream 5: `default_operator_profile()` performs 0 syscalls when env is unset, 1 stat when set,
    invalidates immediately on file update, and `VllmOmniUnifiedBackend.from_omni_config` honors `MORPHSERVE_TOPOLOGY_JSON`."""
    import os
    from types import SimpleNamespace
    from morphserve.engine.vllm_omni_backend import VllmOmniUnifiedBackend
    from morphserve.router import topology as topo_mod

    stat_calls: list[Any] = []
    real_stat = os.stat

    def _spy_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        stat_calls.append(path)
        return real_stat(path, *args, **kwargs)

    # 1. Env unset -> 0 os.stat syscalls
    monkeypatch.delenv("MORPHSERVE_OP_PROFILE_JSON", raising=False)
    _ = default_operator_profile()
    monkeypatch.setattr(topo_mod.os, "stat", _spy_stat)
    stat_calls.clear()
    for _ in range(5):
        _ = default_operator_profile()
    assert stat_calls == []

    # 2. Env set -> 1 os.stat per call, LRU caches JSON parse, immediately reflects file updates
    op_path = tmp_path / "cached_op.json"
    op_path.write_text(json.dumps({"ar_tpot_ms": 33.5}), encoding="utf-8")
    monkeypatch.setenv("MORPHSERVE_OP_PROFILE_JSON", str(op_path))

    read_calls = 0
    real_read_text = Path.read_text

    def _spy_read_text(self_p: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal read_calls
        if str(self_p) == str(op_path):
            read_calls += 1
        return real_read_text(self_p, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _spy_read_text)
    stat_calls.clear()
    p1 = default_operator_profile()
    p2 = default_operator_profile()
    assert p1.ar_tpot_ms == pytest.approx(33.5)
    assert p2 is p1
    assert len(stat_calls) == 2
    assert read_calls == 1

    # Mutate file content/size -> cache immediately refreshes
    op_path.write_text(json.dumps({"ar_tpot_ms": 41.25, "ar_prefill_ms": 111.0}), encoding="utf-8")
    p3 = default_operator_profile()
    assert p3.ar_tpot_ms == pytest.approx(41.25)
    assert read_calls == 2

    # 3. VllmOmniUnifiedBackend.from_omni_config resolves topology via MORPHSERVE_TOPOLOGY_JSON
    nv_topo = _make_nvlink_8gpu_topo()
    topo_path = tmp_path / "nvlink_topo.json"
    topo_path.write_text(json.dumps(nv_topo.to_dict()), encoding="utf-8")
    monkeypatch.setenv("MORPHSERVE_TOPOLOGY_JSON", str(topo_path))

    backend = VllmOmniUnifiedBackend.from_omni_config(
        SimpleNamespace(model=str(tmp_path / "BAGEL-7B-MoT"), num_gpus=4, model_class_name="BagelPipeline"),
        tmp_root=tmp_path / "omni_topo_tmp",
    )
    assert backend.engine.topo.num_gpus == 4
    assert backend.engine.topo.effective_p2p_gbps(0, 3) == pytest.approx(172.5)

