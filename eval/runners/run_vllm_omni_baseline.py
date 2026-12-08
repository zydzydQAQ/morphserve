#!/usr/bin/env python3
"""Thin CLI wrapper delegating to strictly isolated `baselines.vllm_omni.driver` (Decision 3)."""

from __future__ import annotations

import argparse
from pathlib import Path

from baselines.common.cluster_harness import BaselineRunConfig
from baselines.vllm_omni.driver import run_vllm_omni_baseline, run_vllm_omni_twostage_baseline
from eval.workloads import WorkloadSuite, build_time_window_suite


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Official upstream vLLM-Omni serving baseline runner")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, default=Path("."))
    ap.add_argument("--suite-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--qps", type=float, default=0.40)
    ap.add_argument("--twostage", action="store_true", help="Use official 2-stage bagel.yaml (4x2-GPU SHM)")
    ap.add_argument("--quota-gib", type=float, default=None)
    args = ap.parse_args(argv)

    raw = WorkloadSuite.load_json(args.suite_json)
    suite = build_time_window_suite(raw, args.qps)
    policy = "vllm_omni_twostage" if args.twostage else "vllm_omni"
    cfg = BaselineRunConfig(
        policy_name=policy,
        model_family="bagel",
        num_gpus=args.num_gpus,
        model_dir=str(args.model_dir),
        bench_root=str(args.bench_root),
        gpu_memory_quota_mib=round(args.quota_gib * 1024.0, 2) if args.quota_gib else None,
        extra={"vllm_log_dir": str(args.out_dir / f"vllm_logs_{policy}_qps{args.qps:.2f}")},
    )
    rep = run_vllm_omni_twostage_baseline(cfg, suite) if args.twostage else run_vllm_omni_baseline(cfg, suite)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = rep.save_json(args.out_dir / f"{policy}_qps{args.qps:.2f}.json")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
