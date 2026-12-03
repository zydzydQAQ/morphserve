#!/usr/bin/env python3
"""Wave-2 Group 3A helper: 360s continuous online phase-shift at moderate load q=0.40."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
from typing import Any

from morphserve.bench.harness import BenchmarkRunner, SuiteRunSpec, compute_phase_breakdown, local_tmp_base, write_json_report
from morphserve.bench.run_phase2_bagel_main import (
    DEFAULT_PHASE_SHIFT_POLICIES,
    _load_dual_traces,
    _load_or_build_phase_shift_suite,
    _policy_with_optional_bagel_quota,
    _v2_time_window_policy_overrides,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--qps", type=float, default=0.40)
    ap.add_argument("--num-gpus", type=int, default=8)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    burst_deltas, gentd_deltas = _load_dual_traces(args.bench_root)
    phase_suite = _load_or_build_phase_shift_suite(args.bench_root, burst_deltas, gentd_deltas, target_qps=args.qps, phase_duration_s=120.0)
    phase_ov = _v2_time_window_policy_overrides(
        warmup_s=float(phase_suite.warmup_s), steady_s=float(phase_suite.steady_s), cooldown_s=float(getattr(phase_suite, "cooldown_s", 0.0)),
    )
    runner = BenchmarkRunner(model_dir=args.model_dir, bench_root=args.bench_root, tmp_root_base=local_tmp_base())
    rows: list[dict[str, Any]] = []
    for preset in DEFAULT_PHASE_SHIFT_POLICIES:
        policy, _ = _policy_with_optional_bagel_quota(preset, num_gpus=args.num_gpus, base_ov=phase_ov, gpu_memory_quota_mib=None)
        def _on_phase(spec: SuiteRunSpec, rep: Any, compact: dict[str, Any], _p: str = preset) -> None:
            compact["per_phase"] = compute_phase_breakdown(rep.sessions, suite_sessions=spec.suite.sessions)
            compact["time_series_10s"] = list(rep.time_series_10s)
            print(
                f"[W2.3-PS-040] pol={_p} n={len(spec.suite.sessions)} q={args.qps} "
                f"turn_slo={rep.steady_turn_slo_attainment_pct}% sess_slo={rep.joint_slo_attainment_pct}% "
                f"ship={rep.path_a_ships} morph={rep.path_b_morphs} oom={rep.oom_sessions} err={rep.error_sessions}",
                flush=True,
            )
        rows.extend(runner.run_policy_sweep(policy, [SuiteRunSpec(suite=phase_suite, target_qps=None)], tmp_tag=f"ms_w23ps40_{preset}", max_error_samples=5, include_cdf_outcomes=False, on_result=_on_phase))

    rep = {
        "schema": "morphserve.osdi27.w23_phase_shift_q040.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_gpus": args.num_gpus, "phase_shift_qps": float(args.qps),
        "phase_shift_results": rows,
        "status": "ok" if all(int(r.get("error_sessions", 1)) == 0 for r in rows) else "check_failed",
    }
    print(f"wrote {write_json_report(args.output_dir / 'm23-phase-shift-q040-report.json', rep)}", flush=True)
    return 0 if rep["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
