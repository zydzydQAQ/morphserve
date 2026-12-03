#!/usr/bin/env python3
"""Wave-2 Group 5 (P1-1): InternVL-U 12 GiB Regime B at moderate load q=0.50 across all 6 fair policies."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
from typing import Any

from morphserve.bench.harness import BenchmarkRunner, effective_steady_window_s, local_tmp_base, write_json_report
from morphserve.bench.validate_phase2_internvl_u import (
    DEFAULT_INTERNVLU_ARRIVAL_DURATION_S,
    DEFAULT_INTERNVLU_COOLDOWN_S,
    DEFAULT_INTERNVLU_STEADY_S,
    DEFAULT_INTERNVLU_WARMUP_S,
    _build_windowed_internvlu_suite,
    _detect_gpu_total_gib,
    _think_time_overrides,
    build_internvlu_suite,
    compute_internvlu_memory_quota_overrides,
    verify_internvlu_memory_quota,
)
from morphserve.engine.config import EnginePolicyConfig, RunWindowOptions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--vendor-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--qps", type=float, default=0.50)
    ap.add_argument("--constrained-gib", type=float, default=12.0)
    ap.add_argument("--min-steady-sessions", type=int, default=80)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    eff_total_gib = _detect_gpu_total_gib(40.0)
    base_b = build_internvlu_suite(num_sessions=48, offered_qps=args.qps, highres_size=1024, bench_root=args.bench_root)
    suite_b = _build_windowed_internvlu_suite(
        base_b, offered_qps=args.qps, bench_root=args.bench_root,
        arrival_duration_s=DEFAULT_INTERNVLU_ARRIVAL_DURATION_S,
        warmup_s=DEFAULT_INTERNVLU_WARMUP_S, steady_s=DEFAULT_INTERNVLU_STEADY_S, cooldown_s=DEFAULT_INTERNVLU_COOLDOWN_S,
        min_sessions=48, min_steady_sessions=args.min_steady_sessions,
    )
    eff_steady_b_s = effective_steady_window_s(suite_b)
    eff_cool_b = float(getattr(suite_b, "cooldown_s", DEFAULT_INTERNVLU_COOLDOWN_S))
    run_opts_b = RunWindowOptions(steady_window_mode="time", warmup_window_s=float(suite_b.warmup_s), steady_window_s=eff_steady_b_s, cooldown_s=eff_cool_b)
    think_ov = _think_time_overrides(False)
    runner = BenchmarkRunner(model_dir=args.model_dir, bench_root=args.bench_root, tmp_root_base=local_tmp_base())

    policies = ("morphserve", "monolithic_dp", "static_nccl_fission", "prism_tetriserve_coloc", "graceful_admission_coloc", "naive_host_offload")
    rows: list[dict[str, Any]] = []
    ckpt_dir = args.output_dir / "per_policy"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for pol_name in policies:
        overrides, budget_plan = compute_internvlu_memory_quota_overrides(
            pol_name, num_gpus=args.num_gpus, vendor_dir=args.vendor_dir, constrained_gib=args.constrained_gib, total_gpu_gib=eff_total_gib,
        )
        overrides.update({**think_ov, "steady_window_mode": "time", "warmup_window_s": float(suite_b.warmup_s), "steady_window_s": eff_steady_b_s, "cooldown_s": eff_cool_b})
        cfg = EnginePolicyConfig.from_preset(pol_name, num_gpus=args.num_gpus, **overrides)
        with runner.session(cfg, tmp_tag=f"ms_ivlu_q50_{pol_name}") as sess:
            rep, d = sess.run_compact(suite_b, target_qps=args.qps, run_options=run_opts_b, include_failed_sessions=True, attach_init_shmem=False)
            d.update({
                "peak_pytorch_reserved_mib": round(float(rep.peak_pytorch_reserved_mib), 2),
                "vmm_physical_pool_mib": round(float(rep.vmm_physical_pool_mib), 2),
                "regime": f"regime_b_{int(args.constrained_gib)}gib_moderate_q{args.qps}",
                "effective_steady_window_s": eff_steady_b_s, "quota_budget_plan": budget_plan,
            })
            audit = verify_internvlu_memory_quota(d, cfg, constrained_gib=args.constrained_gib)
            d["memory_quota_audit"] = audit
            print(
                f"[W2.4-IVLU-12G-Q50] pol={pol_name} n={len(suite_b.sessions)} q={args.qps} "
                f"turn_slo={rep.steady_turn_slo_attainment_pct}% sess_slo={rep.joint_slo_attainment_pct}% "
                f"surv={rep.steady_state_survival_pct}% ttft_p95={rep.ar_ttft_p95_ms}ms dit_p95={rep.dit_turn_p95_ms}ms "
                f"nvml={rep.peak_nvml_used_mib}MiB within={audit['within_quota']} oom={rep.oom_sessions} "
                f"rej={getattr(rep, 'rejected_sessions', 0)} err={rep.error_sessions}",
                flush=True,
            )
            write_json_report(ckpt_dir / f"{pol_name}.json", d)
            rows.append(d)

    ms_row = next((r for r in rows if r.get("policy_name") == "morphserve"), None)
    ok = bool(
        ms_row and ms_row["memory_quota_audit"]["within_quota"] and int(ms_row.get("oom_sessions", 1)) == 0
        and all(int(r.get("error_sessions", 1)) == 0 for r in rows)
    )
    report = {
        "schema": "morphserve.osdi27.w24_internvlu_12g_q050.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_gpus": args.num_gpus, "constrained_quota_gib": args.constrained_gib,
        "offered_qps": float(args.qps), "num_sessions": len(suite_b.sessions),
        "regime_b_results": rows,
        "status": "ok" if ok else "check_failed",
    }
    print(f"wrote {write_json_report(args.output_dir / 'm24-internvlu-12g-q050-report.json', report)}", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
