#!/usr/bin/env python3
"""Wave-2 Group 3B: 3-seed variance (2026, 2027, 2028) at knee QPS points."""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

from morphserve.bench.harness import (
    BenchmarkRunner,
    SuiteRunSpec,
    effective_steady_window_s,
    load_main_mix_suite,
    local_tmp_base,
    write_json_report,
)
from morphserve.bench.interleaved_bench import WorkloadSuite
from morphserve.bench.run_phase2_bagel_main import (
    DEFAULT_ARRIVAL_DURATION_S,
    DEFAULT_COOLDOWN_S,
    DEFAULT_MIN_SESSIONS,
    DEFAULT_STEADY_S,
    DEFAULT_WARMUP_S,
    _load_dual_traces,
    _v2_time_window_policy_overrides,
    _window_run_opts,
)
from morphserve.engine.config import EnginePolicyConfig
from morphserve.engine.workload import build_time_window_suite


def _build_seeded_suite(
    raw_main: WorkloadSuite,
    qps: float,
    burst_deltas: list[float],
    gentd_deltas: list[float],
    seed: int,
    min_steady_sessions: int,
) -> WorkloadSuite:
    if seed == 2026:
        return build_time_window_suite(
            raw_main, float(qps), burst_deltas, gentd_deltas,
            arrival_duration_s=DEFAULT_ARRIVAL_DURATION_S, min_sessions=DEFAULT_MIN_SESSIONS,
            min_steady_sessions=min_steady_sessions,
            warmup_s=DEFAULT_WARMUP_S, steady_s=DEFAULT_STEADY_S, cooldown_s=DEFAULT_COOLDOWN_S,
        )
    rng = random.Random(int(seed))
    by_q: dict[str, list[Any]] = {}
    for s in raw_main.sessions:
        by_q.setdefault(s.quadrant, []).append(deepcopy(s))
    shuffled = []
    for qk in sorted(by_q.keys()):
        rng.shuffle(by_q[qk])
        shuffled.extend(by_q[qk])
    raw_s = WorkloadSuite(
        name=f"{raw_main.name}_s{seed}", trace_source=raw_main.trace_source,
        base_qps=raw_main.base_qps, sessions=shuffled, schema=raw_main.schema,
    )
    off_b = (int(seed) * 137) % max(1, len(burst_deltas))
    off_g = (int(seed) * 251) % max(1, len(gentd_deltas))
    b_rot = burst_deltas[off_b:] + burst_deltas[:off_b]
    g_rot = gentd_deltas[off_g:] + gentd_deltas[:off_g]
    suite = build_time_window_suite(
        raw_s, float(qps), b_rot, g_rot,
        arrival_duration_s=DEFAULT_ARRIVAL_DURATION_S, min_sessions=DEFAULT_MIN_SESSIONS,
        min_steady_sessions=min_steady_sessions,
        warmup_s=DEFAULT_WARMUP_S, steady_s=DEFAULT_STEADY_S, cooldown_s=DEFAULT_COOLDOWN_S,
    )
    for s in suite.sessions:
        s.session_id = f"{s.session_id}__s{seed}"
    return suite


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--qps-points", type=str, default="0.20,0.25")
    ap.add_argument("--seeds", type=str, default="2026,2027,2028")
    ap.add_argument("--policies", type=str, default="morphserve,prism_tetriserve_coloc")
    ap.add_argument("--min-steady-sessions", type=int, default=80)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    qps_list = [float(x) for x in args.qps_points.split(",") if x.strip()]
    seed_list = [int(x) for x in args.seeds.split(",") if x.strip()]
    pol_list = [x.strip() for x in args.policies.split(",") if x.strip()]

    raw_main = load_main_mix_suite(args.bench_root)
    burst_deltas, gentd_deltas = _load_dual_traces(args.bench_root)
    suites = {
        (q, s): _build_seeded_suite(raw_main, q, burst_deltas, gentd_deltas, s, args.min_steady_sessions)
        for q in qps_list for s in seed_list
    }
    runner = BenchmarkRunner(model_dir=args.model_dir, bench_root=args.bench_root, tmp_root_base=local_tmp_base())
    all_rows: list[dict[str, Any]] = []
    ckpt_dir = args.output_dir / "per_policy"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for pol in pol_list:
        v2_ov = _v2_time_window_policy_overrides(warmup_s=DEFAULT_WARMUP_S, steady_s=DEFAULT_STEADY_S, cooldown_s=DEFAULT_COOLDOWN_S)
        cfg = EnginePolicyConfig.from_preset(pol, num_gpus=args.num_gpus, **v2_ov)
        specs = [
            SuiteRunSpec(
                suite=suites[(q, s)], target_qps=q, run_options=_window_run_opts(suites[(q, s)]),
                extra_fields={"seed": s},
            )
            for q in qps_list for s in seed_list
        ]
        def _log(spec: SuiteRunSpec, rep: Any, compact: dict[str, Any], _p: str = pol) -> None:
            print(
                f"[W2.3-3SEED] pol={_p} q={spec.target_qps} seed={spec.extra_fields['seed']} "
                f"n={len(spec.suite.sessions)} turn_slo={rep.steady_turn_slo_attainment_pct}% "
                f"sess_slo={rep.joint_slo_attainment_pct}% ttft_p95={rep.ar_ttft_p95_ms}ms "
                f"dit_p95={rep.dit_turn_p95_ms}ms oom={rep.oom_sessions} err={rep.error_sessions}",
                flush=True,
            )
        rows = runner.run_policy_sweep(cfg, specs, tmp_tag=f"ms_w23s_{pol}", max_error_samples=5, include_cdf_outcomes=False, on_result=_log)
        write_json_report(ckpt_dir / f"{pol}.json", {"policy": pol, "rows": rows})
        all_rows.extend(rows)

    summary = {}
    for pol in pol_list:
        for q in qps_list:
            sub = [r for r in all_rows if r.get("policy_name") == pol and abs(float(r.get("offered_qps", 0)) - q) < 1e-6]
            turns = [float(r.get("steady_turn_slo_attainment_pct", 0.0)) for r in sub]
            sess = [float(r.get("joint_slo_attainment_pct", 0.0)) for r in sub]
            summary[f"{pol}@q={q}"] = {
                "n_seeds": len(sub),
                "turn_slo_mean": round(statistics.mean(turns), 2) if turns else 0.0,
                "turn_slo_std": round(statistics.stdev(turns), 2) if len(turns) > 1 else 0.0,
                "sess_slo_mean": round(statistics.mean(sess), 2) if sess else 0.0,
                "sess_slo_std": round(statistics.stdev(sess), 2) if len(sess) > 1 else 0.0,
            }

    rep = {
        "schema": "morphserve.osdi27.w23_3seed_variance.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_gpus": args.num_gpus, "qps_points": qps_list, "seeds": seed_list, "policies": pol_list,
        "summary": summary, "rows": all_rows,
        "status": "ok" if all(int(r.get("error_sessions", 1)) == 0 for r in all_rows) else "check_failed",
    }
    print(f"wrote {write_json_report(args.output_dir / 'm23-3seed-variance-report.json', rep)}", flush=True)
    return 0 if rep["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
