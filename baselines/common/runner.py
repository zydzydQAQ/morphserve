#!/usr/bin/env python3
"""Unified CLI & programmatic dispatcher for all strictly isolated baselines (`baselines/`).

Routes every canonical baseline policy in `baselines.BASELINE_POLICIES` to its standalone
upstream/paper-faithful driver with ZERO `crossfade.orchestrator` or `crossfade.runtime` imports.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable

from eval.metrics import OperatorSloProfile, RunReport, compute_sustainable_qps
from eval.workloads import (
    WorkloadSuite,
    build_synthetic_interleaved_suite,
    build_time_window_suite,
    load_burstgpt_interarrivals,
    load_gentd26_interarrivals,
)

from .. import BASELINE_POLICIES, canonical_baseline_name
from ..monolithic.driver import run_monolithic_baseline
from ..prism.driver import run_prism_baseline
from ..static_fission.driver import run_static_fission_baseline
from ..tetriserve.driver import run_tetriserve_baseline
from ..vllm_omni.driver import run_vllm_omni_baseline, run_vllm_omni_twostage_baseline
from .cluster_harness import BaselineRunConfig
from .multinode_pool import BaselineMultinodeHub, run_baseline_worker_daemon


def run_isolated_baseline(
    cfg: BaselineRunConfig,
    suite: WorkloadSuite,
    *,
    in_memory: bool = False,
    pipeline_factory: Callable[[int], Any] | None = None,
    mock_request_fn: Callable[[str, dict[str, Any], bool], dict[str, Any]] | None = None,
    profile: OperatorSloProfile | None = None,
    multinode_hub: BaselineMultinodeHub | None = None,
) -> RunReport:
    """Dispatch `cfg.policy_name` to its strictly isolated baseline driver."""
    canon = canonical_baseline_name(cfg.policy_name)
    eff_cfg = BaselineRunConfig(
        policy_name=canon,
        model_family=cfg.model_family,
        num_gpus=cfg.num_gpus,
        gpus_per_node=cfg.gpus_per_node,
        model_dir=cfg.model_dir,
        bench_root=cfg.bench_root,
        vendor_dir=cfg.vendor_dir,
        gpu_memory_quota_mib=cfg.gpu_memory_quota_mib,
        max_oom_retries=cfg.max_oom_retries,
        think_range_s=cfg.think_range_s,
        think_dist=cfg.think_dist,
        think_median_s=cfg.think_median_s,
        think_sigma=cfg.think_sigma,
        ar_k=cfg.ar_k,
        dit_k=cfg.dit_k,
        extra=dict(cfg.extra),
    )

    if canon == "vllm_omni":
        return run_vllm_omni_baseline(eff_cfg, suite, profile=profile, mock_request_fn=mock_request_fn)
    if canon == "vllm_omni_twostage":
        return run_vllm_omni_twostage_baseline(eff_cfg, suite, profile=profile, mock_request_fn=mock_request_fn)
    if canon == "prism":
        return run_prism_baseline(
            eff_cfg,
            suite,
            in_memory=in_memory,
            pipeline_factory=pipeline_factory,
            profile=profile,
            multinode_hub=multinode_hub,
        )
    if canon == "tetriserve":
        return run_tetriserve_baseline(
            eff_cfg,
            suite,
            in_memory=in_memory,
            pipeline_factory=pipeline_factory,
            profile=profile,
            multinode_hub=multinode_hub,
        )
    if canon in ("mono_dp", "mono_kvswap", "naive_offload", "graceful_adm"):
        return run_monolithic_baseline(
            eff_cfg,
            suite,
            mode=canon,
            in_memory=in_memory,
            pipeline_factory=pipeline_factory,
            profile=profile,
            multinode_hub=multinode_hub,
        )
    if canon in (
        "static_fission",
        "static_fission_kvswap",
        "static_2u6g_kvswap",
        "static_4u4g_kvswap",
        "static_6u2g_kvswap",
    ):
        return run_static_fission_baseline(
            eff_cfg,
            suite,
            enable_cpu_swap=(canon != "static_fission"),
            in_memory=in_memory,
            pipeline_factory=pipeline_factory,
            profile=profile,
            multinode_hub=multinode_hub,
        )
    raise ValueError(f"unhandled canonical baseline policy: {canon!r}")


def _load_traces(bench_root: Path | None) -> tuple[list[float] | None, list[float] | None]:
    if bench_root is None:
        return None, None
    for sub in (bench_root / "sources", bench_root):
        bg, gt = sub / "burstgpt_1_sample.csv", sub / "gentd26_lora_request_trace.csv"
        if bg.is_file() and gt.is_file():
            return load_burstgpt_interarrivals(bg), load_gentd26_interarrivals(gt)
    return None, None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strictly isolated faithful baseline evaluation runner")
    ap.add_argument("--role", choices=("single", "master", "worker"), default="single")
    ap.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("MASTER_PORT", "29525")))
    ap.add_argument("--node-rank", type=int, default=int(os.environ.get("RANK", "0")))
    ap.add_argument("--num-nodes", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    ap.add_argument("--policies", type=str, default="", help=f"Comma-separated subset of {BASELINE_POLICIES}")
    ap.add_argument("--model-family", choices=("bagel", "internvl_u", "synthetic"), default="bagel")
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--bench-root", type=Path, default=Path("."))
    ap.add_argument("--vendor-dir", type=Path, default=None)
    ap.add_argument("--suite-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("out_baselines"))
    ap.add_argument("--qps-list", type=str, default="0.40")
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--gpus-per-node", type=int, default=8)
    ap.add_argument("--quota-gib", type=float, default=None)
    ap.add_argument("--duration-s", type=float, default=240.0)
    ap.add_argument("--warmup-s", type=float, default=60.0)
    ap.add_argument("--steady-s", type=float, default=150.0)
    ap.add_argument("--arrival-pattern", choices=("trace", "gamma"), default="trace")
    ap.add_argument("--arrival-cv", type=float, default=1.0)
    ap.add_argument("--ar-k", type=float, default=2.0)
    ap.add_argument("--dit-k", type=float, default=3.0)
    ap.add_argument("--think-lo", type=float, default=2.0)
    ap.add_argument("--think-hi", type=float, default=25.0)
    ap.add_argument("--think-median", type=float, default=6.0)
    ap.add_argument("--think-sigma", type=float, default=0.75)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--use-suite-as-is", action="store_true")
    ap.add_argument("--scaling-json", type=Path, default=None, help="TetriServe empirical e2e_scaling_efficiency.json")
    ap.add_argument("--vllm-deploy-config", type=Path, default=None, help="Override deploy YAML for vllm_omni")
    ap.add_argument("--tag", type=str, default="baselines")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)

    if args.role == "worker":
        res = run_baseline_worker_daemon(
            master_addr=args.master_addr,
            port=args.port,
            node_rank=args.node_rank,
            num_nodes=max(2, args.num_nodes),
            gpus_per_node=args.gpus_per_node,
        )
        print(json.dumps(res), flush=True)
        return 0

    if not args.policies.strip():
        ap.error("--policies is required unless --role=worker")

    hub: BaselineMultinodeHub | None = None
    if args.role == "master":
        num_nodes = max(2, int(args.num_nodes))
        args.num_gpus = num_nodes * int(args.gpus_per_node)
        hub = BaselineMultinodeHub(
            num_nodes=num_nodes,
            gpus_per_node=args.gpus_per_node,
            port=args.port,
            advertise_host=args.master_addr,
        )

    policies = [canonical_baseline_name(p) for p in args.policies.split(",") if p.strip()]
    qps_list = [float(x) for x in args.qps_list.split(",") if x.strip()]
    base_suite = (
        WorkloadSuite.load_json(args.suite_json)
        if args.suite_json is not None and args.suite_json.is_file()
        else build_synthetic_interleaved_suite(num_sessions=32, offered_qps=qps_list[0])
    )
    burst_d, gentd_d = _load_traces(args.bench_root)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[RunReport] = []
    quota_mib = round(float(args.quota_gib) * 1024.0, 2) if args.quota_gib is not None else None
    think_range = (0.0, 0.0) if (args.no_think or args.model_family == "synthetic") else (args.think_lo, args.think_hi)

    extra: dict[str, Any] = {}
    if args.scaling_json is not None:
        extra["e2e_scaling_efficiency_path"] = str(args.scaling_json)
    if args.vllm_deploy_config is not None:
        extra["deploy_config"] = str(args.vllm_deploy_config)

    try:
        if hub is not None:
            hub.wait_for_remote_nodes()
        for qps in qps_list:
            suite = (
                base_suite
                if args.use_suite_as_is
                else build_time_window_suite(
                    base_suite,
                    qps,
                    burst_d if args.arrival_pattern == "trace" else None,
                    gentd_d if args.arrival_pattern == "trace" else None,
                    arrival_duration_s=args.duration_s,
                    warmup_s=args.warmup_s,
                    steady_s=args.steady_s,
                    arrival_pattern=args.arrival_pattern,
                    arrival_cv=args.arrival_cv,
                )
            )
            for pname in policies:
                indiv = args.out_dir / f"{pname}_qps{qps:.2f}.json"
                if args.skip_existing and indiv.is_file():
                    print(f"[baselines.runner] SKIP  existing {indiv}", flush=True)
                    continue
                run_extra = dict(extra)
                run_extra["vllm_log_dir"] = str(args.out_dir / f"vllm_logs_{pname}_qps{qps:.2f}")
                cfg = BaselineRunConfig(
                    policy_name=pname,
                    model_family=args.model_family,
                    num_gpus=args.num_gpus,
                    gpus_per_node=min(args.num_gpus, args.gpus_per_node),
                    model_dir=str(args.model_dir),
                    bench_root=str(args.bench_root),
                    vendor_dir=str(args.vendor_dir) if args.vendor_dir else None,
                    gpu_memory_quota_mib=quota_mib,
                    think_range_s=think_range,
                    think_median_s=args.think_median,
                    think_sigma=args.think_sigma,
                    ar_k=args.ar_k,
                    dit_k=args.dit_k,
                    extra=run_extra,
                )
                print(
                    f"[baselines.runner] START policy={pname} model={args.model_family} "
                    f"qps={qps:.2f} gpus={args.num_gpus} quota_gib={args.quota_gib}",
                    flush=True,
                )
                rep = run_isolated_baseline(
                    cfg, suite, in_memory=(args.model_family == "synthetic"), multinode_hub=hub
                )
                reports.append(rep)
                rep.save_json(indiv)
                print(
                    f"[baselines.runner] DONE  policy={pname} qps={qps:.2f} "
                    f"joint_slo={rep.joint_slo_attainment_pct:.1f}% oom={rep.oom_sessions} "
                    f"rejected={rep.meta.get('rejected_sessions', 0)} -> {indiv}",
                    flush=True,
                )
    finally:
        if hub is not None:
            hub.close()

    summary_path = args.out_dir / f"{args.tag}_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "schema": "baselines.isolated.eval.v1",
                "policies": policies,
                "model_family": args.model_family,
                "quota_gib": args.quota_gib,
                "sustainable_qps": compute_sustainable_qps(reports),
                "runs": [r.to_dict() for r in reports],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
