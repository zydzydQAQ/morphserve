#!/usr/bin/env python3
"""Calibrate hardware-specific `OperatorSloProfile` and `TopologySpec` from measured reports."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any

import bench  # noqa: F401  (installs source-checkout `crossfade` -> `runtime/` finder)
from bench.metrics import OperatorSloProfile
from crossfade.config import TopologySpec


def _load_json(path: Path | None) -> Mapping[str, Any] | None:
    if path is None or not Path(path).is_file():
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return raw if isinstance(raw, Mapping) else None


def calibrate_operator_profile(
    *,
    module1_report: Mapping[str, Any] | None = None,
    module4_report: Mapping[str, Any] | None = None,
    steps: int = 20,
    manual_overrides: Mapping[str, float] | None = None,
    base: OperatorSloProfile | None = None,
) -> tuple[OperatorSloProfile, dict[str, Any]]:
    """Derive a calibrated `OperatorSloProfile` from solo benchmark reports."""
    prof = base or OperatorSloProfile()
    updates: dict[str, float] = {}
    sources: dict[str, str] = {}

    if module4_report and isinstance(sb := module4_report.get("solo_baselines"), Mapping):
        ar_p50 = sb.get("unloaded_ar_tpot_p50_ms")
        if ar_p50 and float(ar_p50) > 0.0:
            updates["ar_tpot_ms"] = round(float(ar_p50), 3)
            sources["ar_tpot_ms"] = "module4.solo_baselines.unloaded_ar_tpot_p50_ms"

    if module1_report:
        eff_steps = max(1, int(module1_report.get("steps") or steps))
        hires = module1_report.get("test1b_1024_overlap_sweep")
        if isinstance(hires, list) and hires:
            row = next((r for r in hires if isinstance(r, Mapping) and float(r.get("alpha", -1.0)) == 1.0), hires[0])
            if isinstance(row, Mapping):
                if (vae_1024 := row.get("vae_only_ms")) and float(vae_1024) > 0.0:
                    updates["bagel_vae_1024_ms"] = round(float(vae_1024), 3)
                    updates["bagel_vae_512_ms"] = round(prof.bagel_vae_512_ms * float(vae_1024) / max(prof.bagel_vae_1024_ms, 1.0), 3)
                    sources["bagel_vae_1024_ms"] = "module1.test1b.vae_only_ms"
                if (dit_1024 := row.get("dit_only_ms")) and float(dit_1024) > 0.0:
                    updates["bagel_dit_1024_step_ms"] = round(float(dit_1024) / float(eff_steps), 3)
                    sources["bagel_dit_1024_step_ms"] = f"module1.test1b.dit_only_ms/{eff_steps}"
        if isinstance(bref := module1_report.get("baseline_reference"), Mapping) and (ref_512 := bref.get("ref_gen_ms")):
            vae_512 = float(updates.get("bagel_vae_512_ms", prof.bagel_vae_512_ms))
            updates["bagel_dit_512_step_ms"] = round(max(1.0, float(ref_512) - vae_512) / float(eff_steps), 3)
            sources["bagel_dit_512_step_ms"] = "module1.baseline_reference.ref_gen_ms"

    for k, v in (manual_overrides or {}).items():
        if v is not None and float(v) > 0.0:
            updates[str(k)] = round(float(v), 3)
            sources[str(k)] = "cli_override"

    return (replace(prof, **updates) if updates else prof), {"applied": updates, "sources": sources}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate Crossfade operator SLOs & topology")
    ap.add_argument("--module1-report", type=Path, default=None)
    ap.add_argument("--module4-report", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    cal_prof, prov = calibrate_operator_profile(
        module1_report=_load_json(args.module1_report),
        module4_report=_load_json(args.module4_report),
        steps=args.steps,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    op_path = args.out_dir / "hw_op_profile.json"
    op_path.write_text(
        json.dumps(
            {
                "schema": "crossfade.hw_op_profile.v2",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "operator_profile": cal_prof.to_dict(),
                "derived_slos": {
                    "bagel_ar_tpot_2x_ms": cal_prof.ar_tpot_slo_ms(k=2.0, model_family="bagel"),
                    "bagel_dit_512_3x_ms": cal_prof.dit_turn_slo_ms(height=512, k=3.0, model_family="bagel"),
                    "bagel_dit_1024_3x_ms": cal_prof.dit_turn_slo_ms(height=1024, k=3.0, model_family="bagel"),
                },
                "provenance": prov,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    topo_path = args.out_dir / "hw_topology.json"
    topo_path.write_text(json.dumps(TopologySpec.a100_default(args.num_gpus).to_dict(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {op_path} and {topo_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
