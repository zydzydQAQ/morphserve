#!/usr/bin/env python3
"""Wave-2 Group 2: Decoupled 9-config LOO ablations + naive_host_offload at a target QPS."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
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
from morphserve.bench.run_phase2_bagel_main import (
    DEFAULT_ARRIVAL_DURATION_S,
    DEFAULT_COOLDOWN_S,
    DEFAULT_MIN_SESSIONS,
    DEFAULT_STEADY_S,
    DEFAULT_WARMUP_S,
    _attach_quota_verification,
    _load_dual_traces,
    _v2_time_window_policy_overrides,
    _window_run_opts,
)
from morphserve.engine.config import EnginePolicyConfig, WorkerBudgetPlanner, build_ablation_configs
from morphserve.engine.workload import build_time_window_suite


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--qps", type=float, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--min-steady-sessions", type=int, default=80)
    ap.add_argument("--include-refs", type=str, default="naive_host_offload")
    ap.add_argument("--gpu-memory-quota-mib", type=float, default=None)
    ap.add_argument("--only-names", type=str, default="")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_main = load_main_mix_suite(args.bench_root)
    burst_deltas, gentd_deltas = _load_dual_traces(args.bench_root)
    ab_suite = build_time_window_suite(
        raw_main, float(args.qps), burst_deltas, gentd_deltas,
        arrival_duration_s=DEFAULT_ARRIVAL_DURATION_S, min_sessions=DEFAULT_MIN_SESSIONS,
        min_steady_sessions=int(args.min_steady_sessions),
        warmup_s=DEFAULT_WARMUP_S, steady_s=DEFAULT_STEADY_S, cooldown_s=DEFAULT_COOLDOWN_S,
    )
    eff_steady = effective_steady_window_s(ab_suite)
    ab_ov = _v2_time_window_policy_overrides(
        warmup_s=float(ab_suite.warmup_s), steady_s=eff_steady, cooldown_s=float(ab_suite.cooldown_s),
    )
    ab_run_opts = _window_run_opts(ab_suite)
    ab_specs: list[tuple[str, EnginePolicyConfig]] = list(build_ablation_configs(num_gpus=args.num_gpus, **ab_ov))
    seen = {n for n, _ in ab_specs}
    for ref in [x.strip() for x in args.include_refs.split(",") if x.strip()]:
        if ref not in seen:
            ab_specs.append((ref, EnginePolicyConfig.from_preset(ref, num_gpus=args.num_gpus, **ab_ov)))
            seen.add(ref)
    if args.only_names.strip():
        keep = {x.strip() for x in args.only_names.split(",") if x.strip()}
        ab_specs = [(n, c) for n, c in ab_specs if n in keep]
    if args.gpu_memory_quota_mib is not None and float(args.gpu_memory_quota_mib) > 0.0:
        ab_specs = [
            (
                n,
                c.with_overrides(**WorkerBudgetPlanner.compute_bagel_quota_overrides(
                    "morphserve" if (c.use_tripool_vmm and c.use_expert_pager) else ("prism_tetriserve_coloc" if c.kv_vmm_only else c.policy_name),
                    num_gpus=args.num_gpus, constrained_gib=float(args.gpu_memory_quota_mib) / 1024.0,
                )[0]),
            )
            for n, c in ab_specs
        ]

    runner = BenchmarkRunner(model_dir=args.model_dir, bench_root=args.bench_root, tmp_root_base=local_tmp_base())
    all_rows: list[dict[str, Any]] = []
    ckpt_dir = args.output_dir / "per_ablation"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for ab_name, ab_cfg in ab_specs:
        ckpt_path = ckpt_dir / f"{ab_name}.json"
        if ckpt_path.is_file():
            prev = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if int(prev.get("error_sessions", 1)) == 0:
                print(f"[W2.2-AB] SKIP cached ok {ab_name} qps={args.qps}", flush=True)
                all_rows.append(prev)
                continue

        def _log_ab(spec: SuiteRunSpec, rep: Any, compact: dict[str, Any], _n: str = ab_name, _c: EnginePolicyConfig = ab_cfg) -> None:
            _attach_quota_verification(compact, _c, args.gpu_memory_quota_mib)
            errs = compact.get("error_samples") or ()
            print(
                f"[W2.2-AB] {_n} n={len(spec.suite.sessions)} qps={args.qps} "
                f"turn_slo={rep.steady_turn_slo_attainment_pct}% sess_slo={rep.joint_slo_attainment_pct}% "
                f"surv={rep.steady_state_survival_pct}% ttft_p95={rep.ar_ttft_p95_ms}ms dit_p95={rep.dit_turn_p95_ms}ms "
                f"nvml={rep.peak_nvml_used_mib}MiB stray={getattr(rep, 'nvml_max_stray_pid_count', 0)} "
                f"morph={rep.path_b_morphs} reloads={getattr(rep, 'transient_expert_reloads', 0)} "
                f"swaps={rep.kv_host_swap_outs} oom={rep.oom_sessions} err={rep.error_sessions}"
                + (f" sample_err={errs[0]!r}" if errs else ""),
                flush=True,
            )

        rows = runner.run_policy_sweep(
            ab_cfg,
            [SuiteRunSpec(suite=ab_suite, target_qps=float(args.qps), run_options=ab_run_opts, extra_fields={"ablation_name": ab_name})],
            tmp_tag=f"ms_w22ab_{ab_name}", max_error_samples=5, include_cdf_outcomes=False, attach_init_shmem=True, on_result=_log_ab,
        )
        if rows:
            write_json_report(ckpt_path, rows[0])
            all_rows.append(rows[0])

    rep = {
        "schema": "morphserve.osdi27.w22_ablations.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_gpus": args.num_gpus,
        "ablation_qps": float(args.qps),
        "gpu_memory_quota_mib": args.gpu_memory_quota_mib,
        "num_sessions": len(ab_suite.sessions),
        "ablation_names": [r.get("ablation_name") for r in all_rows],
        "ablations": all_rows,
        "status": "ok" if all(int(r.get("error_sessions", 1)) == 0 for r in all_rows) else "check_failed",
    }
    out_json = args.output_dir / f"ablations_q{str(args.qps).replace('.', 'p')}.json"
    print(f"wrote {write_json_report(out_json, rep)}", flush=True)
    return 0 if rep["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
