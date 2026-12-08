#!/usr/bin/env python3
"""8xA100 BAGEL-7B-MoT QPS sweep, static splits, think-time sweep, and M1-M4 ablation runner."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from crossfade.config import ClusterConfig, TopologySpec
from crossfade.fleet import InMemoryFleet, LocalMpFleet
from crossfade.orchestrator import CrossfadeOrchestrator
from eval.baselines import (
    ABLATION_POLICIES,
    MAIN_QPS_POLICIES,
    STATIC_SPLIT_POLICIES,
    build_policy,
    compute_bagel_quota_config,
    verify_quota_budget,
)
from eval.metrics import OperatorSloProfile, RunReport, aggregate_run_report, compute_sustainable_qps
from eval.workloads import (
    WorkloadSuite,
    build_synthetic_interleaved_suite,
    build_time_window_suite,
    deterministic_think_s,
    load_burstgpt_interarrivals,
    load_gentd26_interarrivals,
)


def _load_traces(bench_root: Path | None) -> tuple[list[float] | None, list[float] | None]:
    if bench_root is None:
        return None, None
    for sub in (bench_root / "sources", bench_root):
        bg, gt = sub / "burstgpt_1_sample.csv", sub / "gentd26_lora_request_trace.csv"
        if bg.is_file() and gt.is_file():
            return load_burstgpt_interarrivals(bg), load_gentd26_interarrivals(gt)
    return None, None


def run_single_experiment(
    cfg: ClusterConfig,
    suite: WorkloadSuite,
    *,
    model_dir: Path,
    bench_root: Path,
    topology: TopologySpec | None = None,
    use_in_memory: bool = False,
    think_range: tuple[float, float] = (2.0, 25.0),
    think_dist: str = "lognormal",
    think_median_s: float = 6.0,
    think_sigma: float = 0.75,
    profile: OperatorSloProfile | None = None,
) -> RunReport:
    """Start fleet, execute `suite` through `CrossfadeOrchestrator`, and return `RunReport`."""
    topo = topology or TopologySpec.a100_default(cfg.num_gpus, cfg.gpus_per_node)
    fleet = (
        InMemoryFleet(cfg, model_dir=model_dir, bench_root=bench_root)
        if use_in_memory or cfg.model_family == "synthetic"
        else LocalMpFleet(cfg, model_dir=model_dir, bench_root=bench_root, topology=topo)
    )
    think_fn = (
        (lambda sid, ti: deterministic_think_s(sid, ti, think_range[0], think_range[1], dist=think_dist, median_s=think_median_s, sigma=think_sigma))
        if think_range[1] > 0.0
        else None
    )
    orch = CrossfadeOrchestrator(cfg, fleet, topology=topo, think_time_fn=think_fn)
    orch.start()
    try:
        outcomes, meta = asyncio.run(orch.run_sessions(suite.sessions))
    finally:
        orch.shutdown()

    return aggregate_run_report(
        outcomes,
        policy_name=cfg.name,
        suite_name=suite.name,
        num_gpus=cfg.num_gpus,
        offered_qps=suite.base_qps,
        meta=meta,
        profile=profile,
        model_family=cfg.model_family,
        warmup_s=suite.warmup_s,
        steady_s=suite.steady_s,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Crossfade BAGEL-7B-MoT OSDI '27 evaluation runner")
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--bench-root", type=Path, default=Path("."))
    ap.add_argument("--suite-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("qps_sweep", "static_splits", "ablation"), default="qps_sweep")
    ap.add_argument("--policies", type=str, default="")
    ap.add_argument("--qps-list", type=str, default="0.20,0.40,0.80")
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--quota-gib", type=float, default=None)
    ap.add_argument("--duration-s", type=float, default=240.0)
    ap.add_argument("--warmup-s", type=float, default=60.0)
    ap.add_argument("--steady-s", type=float, default=150.0)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args(argv)

    if args.policies:
        policies = tuple(p.strip() for p in args.policies.split(",") if p.strip())
    elif args.mode == "static_splits":
        policies = ("crossfade", *STATIC_SPLIT_POLICIES)
    elif args.mode == "ablation":
        policies = ("crossfade", *ABLATION_POLICIES)
    else:
        policies = MAIN_QPS_POLICIES

    qps_list = [float(x) for x in args.qps_list.split(",") if x.strip()]
    base_suite = (
        WorkloadSuite.load_json(args.suite_json)
        if args.suite_json is not None and args.suite_json.is_file()
        else build_synthetic_interleaved_suite(num_sessions=32, offered_qps=qps_list[0])
    )
    burst_d, gentd_d = _load_traces(args.bench_root)

    reports: list[RunReport] = []
    quota_checks: list[dict[str, Any]] = []
    for qps in qps_list:
        suite = build_time_window_suite(
            base_suite,
            qps,
            burst_d,
            gentd_d,
            arrival_duration_s=args.duration_s,
            warmup_s=args.warmup_s,
            steady_s=args.steady_s,
        )
        for pname in policies:
            cfg = build_policy(pname, num_gpus=args.num_gpus, model_family="synthetic" if args.synthetic else "bagel")
            budget = None
            if args.quota_gib is not None:
                cfg, budget = compute_bagel_quota_config(cfg, constrained_gib=args.quota_gib)
            rep = run_single_experiment(
                cfg,
                suite,
                model_dir=args.model_dir,
                bench_root=args.bench_root,
                use_in_memory=args.synthetic,
                think_range=(0.0, 0.0) if args.synthetic else (2.0, 25.0),
            )
            reports.append(rep)
            if budget is not None:
                quota_checks.append({"policy": pname, "qps": qps, **verify_quota_budget(rep.to_dict(), budget)})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema": "crossfade.eval.bagel.v2",
        "mode": args.mode,
        "sustainable_qps": compute_sustainable_qps(reports),
        "quota_checks": quota_checks,
        "runs": [r.to_dict() for r in reports],
    }
    out_path = args.out_dir / f"bagel_{args.mode}_report.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
