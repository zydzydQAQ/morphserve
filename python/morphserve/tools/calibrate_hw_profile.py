"""Calibrate hardware-specific `OperatorLatencyProfile` (SLO anchors) and `ClusterTopologyProfile` from Stage-1 reports."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any

from morphserve.router.topology import (
    ClusterTopologyProfile,
    OperatorLatencyProfile,
    _base_cpp_operator_profile,
    load_topology_json,
    probe_live_topology,
)


def _load_json(path: Path | None) -> Mapping[str, Any] | None:
    if path is None or not Path(path).exists():
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return raw if isinstance(raw, Mapping) else None


def build_calibrated_operator_profile(
    *,
    module1_report: Mapping[str, Any] | None = None,
    module4_report: Mapping[str, Any] | None = None,
    steps: int = 20,
    manual_overrides: Mapping[str, float] | None = None,
    base_profile: OperatorLatencyProfile | None = None,
) -> tuple[OperatorLatencyProfile, dict[str, Any]]:
    """Derive a calibrated `OperatorLatencyProfile` from live Stage-1 M1/M4 reports."""
    base = base_profile if base_profile is not None else _base_cpp_operator_profile()
    updates: dict[str, float] = {}
    provenance: dict[str, Any] = {"base": "cpp_a100_pcie_default", "sources": {}}

    if module4_report is not None:
        sb = module4_report.get("solo_baselines")
        if isinstance(sb, Mapping):
            ar_p50 = sb.get("unloaded_ar_tpot_p50_ms")
            if ar_p50 is not None and float(ar_p50) > 0.0:
                updates["ar_tpot_ms"] = round(float(ar_p50), 3)
                provenance["sources"]["ar_tpot_ms"] = "module4.solo_baselines.unloaded_ar_tpot_p50_ms"

    if module1_report is not None:
        eff_steps = max(1, int(module1_report.get("steps") or steps))
        hires = module1_report.get("test1b_1024_overlap_sweep")
        if isinstance(hires, list) and hires:
            row_a1 = next((r for r in hires if isinstance(r, Mapping) and float(r.get("alpha", -1.0)) == 1.0), hires[0])
            if isinstance(row_a1, Mapping):
                vae_1024 = row_a1.get("vae_only_ms")
                dit_1024 = row_a1.get("dit_only_ms")
                if vae_1024 is not None and float(vae_1024) > 0.0:
                    updates["bagel_vae_1024_ms"] = round(float(vae_1024), 3)
                    provenance["sources"]["bagel_vae_1024_ms"] = "module1.test1b_1024_overlap_sweep[alpha=1].vae_only_ms"
                    vae_scale = float(vae_1024) / max(float(base.bagel_vae_1024_ms), 1.0)
                    updates["bagel_vae_512_ms"] = round(float(base.bagel_vae_512_ms) * vae_scale, 3)
                    provenance["sources"]["bagel_vae_512_ms"] = "scaled_from_bagel_vae_1024_ms"
                if dit_1024 is not None and float(dit_1024) > 0.0:
                    updates["bagel_dit_1024_step_ms"] = round(float(dit_1024) / float(eff_steps), 3)
                    provenance["sources"]["bagel_dit_1024_step_ms"] = f"module1.test1b_1024_overlap_sweep[alpha=1].dit_only_ms/{eff_steps}"
        bref = module1_report.get("baseline_reference")
        if isinstance(bref, Mapping):
            ref_512_ms = bref.get("ref_gen_ms")
            if ref_512_ms is not None and float(ref_512_ms) > 0.0:
                vae_512_est = float(updates.get("bagel_vae_512_ms", base.bagel_vae_512_ms))
                dit_512_total = max(1.0, float(ref_512_ms) - vae_512_est)
                updates["bagel_dit_512_step_ms"] = round(dit_512_total / float(eff_steps), 3)
                provenance["sources"]["bagel_dit_512_step_ms"] = f"(module1.baseline_reference.ref_gen_ms-vae512)/{eff_steps}"

    if manual_overrides:
        for k, v in manual_overrides.items():
            if v is not None and float(v) > 0.0:
                updates[str(k)] = round(float(v), 3)
                provenance["sources"][str(k)] = "cli_override"

    calibrated = replace(base, **updates) if updates else base
    provenance["applied_overrides"] = updates
    return calibrated, provenance


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate MorphServe OperatorLatencyProfile (2x AR / 3x DiT SLOs) and ClusterTopologyProfile for A800/custom GPUs."
    )
    parser.add_argument("--module1-report", type=Path, default=None, help="Path to Stage-1 module1-report.json")
    parser.add_argument("--module2-report", type=Path, default=None, help="Path to Stage-1 module2-report.json")
    parser.add_argument("--module4-report", type=Path, default=None, help="Path to Stage-1 module4-report.json")
    parser.add_argument("--live-topo", action="store_true", help="Probe live CUDA P2P/NVLink topology when --module2-report is omitted")
    parser.add_argument("--quick-p2p-mib", type=int, default=128, help="Buffer size in MiB for --live-topo P2P probe")
    parser.add_argument("--steps", type=int, default=20, help="BAGEL DiT denoising step count used in Module 1")
    parser.add_argument("--internvlu-ar-tpot-ms", type=float, default=None)
    parser.add_argument("--internvlu-dit-512-step-ms", type=float, default=None)
    parser.add_argument("--internvlu-dit-1024-step-ms", type=float, default=None)
    parser.add_argument("--internvlu-vae-512-ms", type=float, default=None)
    parser.add_argument("--internvlu-vae-1024-ms", type=float, default=None)
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write hw_op_profile.json and hw_topology.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    m1 = _load_json(args.module1_report)
    m4 = _load_json(args.module4_report)
    manual = {
        "internvlu_ar_tpot_ms": args.internvlu_ar_tpot_ms,
        "internvlu_dit_512_step_ms": args.internvlu_dit_512_step_ms,
        "internvlu_dit_1024_step_ms": args.internvlu_dit_1024_step_ms,
        "internvlu_vae_512_ms": args.internvlu_vae_512_ms,
        "internvlu_vae_1024_ms": args.internvlu_vae_1024_ms,
    }
    base_prof = _base_cpp_operator_profile()
    cal_prof, prov = build_calibrated_operator_profile(
        module1_report=m1,
        module4_report=m4,
        steps=int(args.steps),
        manual_overrides={k: v for k, v in manual.items() if v is not None},
        base_profile=base_prof,
    )

    topo: ClusterTopologyProfile | None = None
    topo_source = "none"
    if args.module2_report is not None and args.module2_report.exists():
        topo = load_topology_json(args.module2_report)
        topo_source = str(args.module2_report)
    elif args.live_topo:
        topo = probe_live_topology(quick_p2p_mib=int(args.quick_p2p_mib))
        topo_source = f"probe_live_topology(quick_p2p_mib={int(args.quick_p2p_mib)})"

    op_payload = {
        "schema": "morphserve.hw_op_profile.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "operator_profile": cal_prof.to_dict(),
        "derived_slos": {
            "bagel_ar_2x": cal_prof.slo_thresholds_ms(k=2.0, model_family="bagel"),
            "bagel_dit_3x": cal_prof.slo_thresholds_ms(k=3.0, model_family="bagel"),
            "internvlu_ar_2x": cal_prof.slo_thresholds_ms(k=2.0, model_family="internvl_u"),
            "internvlu_dit_3x": cal_prof.slo_thresholds_ms(k=3.0, model_family="internvl_u"),
        },
        "a100_default_slos_ref": {
            "bagel_ar_2x": base_prof.slo_thresholds_ms(k=2.0, model_family="bagel"),
            "bagel_dit_3x": base_prof.slo_thresholds_ms(k=3.0, model_family="bagel"),
        },
        "provenance": prov,
    }
    op_path = args.out_dir / "hw_op_profile.json"
    op_path.write_text(json.dumps(op_payload, indent=2) + "\n", encoding="utf-8")

    topo_path: Path | None = None
    if topo is not None:
        topo_path = args.out_dir / "hw_topology.json"
        topo_path.write_text(json.dumps(topo.to_dict(), indent=2) + "\n", encoding="utf-8")

    summary = {
        "op_profile_path": str(op_path),
        "topology_path": str(topo_path) if topo_path is not None else None,
        "topology_source": topo_source,
        "bagel_ar_tpot_slo_2x_ms": op_payload["derived_slos"]["bagel_ar_2x"]["ar_tpot_slo_ms"],
        "bagel_dit_512_slo_3x_ms": op_payload["derived_slos"]["bagel_dit_3x"]["dit_512_slo_ms"],
        "bagel_dit_1024_slo_3x_ms": op_payload["derived_slos"]["bagel_dit_3x"]["dit_1024_slo_ms"],
        "a100_ref_ar_tpot_slo_2x_ms": op_payload["a100_default_slos_ref"]["bagel_ar_2x"]["ar_tpot_slo_ms"],
        "a100_ref_dit_1024_slo_3x_ms": op_payload["a100_default_slos_ref"]["bagel_dit_3x"]["dit_1024_slo_ms"],
    }
    if topo is not None and topo.num_gpus >= 2:
        summary["p2p_0_1_gbps"] = float(topo.p2p_bw_gbps[0][1])
        summary["intra_half_p2p_cap_gbps"] = float(topo.intra_half_p2p_cap_gbps)
        summary["cross_half_p2p_cap_gbps"] = float(topo.cross_half_p2p_cap_gbps)
    print("HW_CALIBRATION_SUMMARY=" + json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
