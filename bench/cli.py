#!/usr/bin/env python3
"""Unified Crossfade benchmark CLI (`bagel` / `internvl_u` / `synthetic`, single-node & 2x8 multi-node)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from crossfade import control_ext
from crossfade.config import GIB, MIB, ClusterConfig, TopologySpec, to_cpp_arch, to_cpp_model_family
from crossfade.fleet import InMemoryFleet, LocalMpFleet, MultiNodeTcpFleet, MultinodeHub, run_worker_daemon
from crossfade.orchestrator import CrossfadeOrchestrator

from .metrics import OperatorSloProfile, RunReport, aggregate_run_report, compute_sustainable_qps
from .policies import CORE_ABLATION_POLICIES, build_policy, compute_quota_config, verify_quota_budget
from .workloads import (
    WorkloadSuite,
    build_internvlu_suite,
    build_synthetic_interleaved_suite,
    build_time_window_suite,
    deterministic_think_s,
    load_traces,
)


def verify_cross_node_routing(
    *, world_size: int = 16, gpus_per_node: int = 8, intra_bw: float = 10.6, socket_bw: float = 9.55, inter_bw: float = 1.12
) -> dict[str, Any]:
    """Verify C++ `ClusterRouter` ships 24 MiB InternVL-U bridges cross-node while suppressing 1.5 GiB BAGEL KV."""
    c = control_ext()
    topo = TopologySpec(
        num_gpus=world_size,
        gpus_per_node=gpus_per_node,
        intra_half_bw_gbps=intra_bw,
        inter_socket_bw_gbps=socket_bw,
        inter_node_bw_gbps=inter_bw,
    )
    cfg = build_policy("crossfade", num_gpus=world_size, gpus_per_node=gpus_per_node)
    router = c.ClusterRouter(topo.to_cpp(), cfg.to_cpp_router_config())
    alphas = [0.0 if g == 0 else 1.0 for g in range(world_size)]
    kv_free = [20 * GIB for _ in range(world_size)]
    router.init_workers(alphas, kv_free)
    for g in range(1, world_size):
        if g != gpus_per_node:
            router.reserve_queue(g, 4500.0)

    busy = [0] * world_size
    bridge_req = c.TransitionRequest(
        src_gpu=0, arch=to_cpp_arch("bridge_mllm_dit"), model_family=to_cpp_model_family("internvl_u"),
        kv_bytes=24 * MIB, bridge_bytes=24 * MIB, gen_expert_bytes=4352 * MIB,
        dit_step1_ms=190.0, dit_total_steps=20, num_layers=20, resolution=1024, est_dit_ms=3800.0,
        gpu_busy=busy,
    )
    bagel_req = c.TransitionRequest(
        src_gpu=0, arch=to_cpp_arch("tight_mot"), model_family=to_cpp_model_family("bagel"),
        kv_bytes=1536 * MIB, bridge_bytes=0, gen_expert_bytes=12446 * MIB,
        dit_step1_ms=287.0, dit_total_steps=20, num_layers=28, resolution=1024, est_dit_ms=5740.0,
        gpu_busy=busy,
    )
    dec_bridge = router.plan_transition(bridge_req)
    dec_bagel = router.plan_transition(bagel_req)
    p_bridge = "state_ship" if dec_bridge.path == c.RoutePath.STATE_SHIP else "in_place_morph"
    p_bagel = "state_ship" if dec_bagel.path == c.RoutePath.STATE_SHIP else "in_place_morph"
    return {
        "bridge_24mib_path": p_bridge,
        "bridge_24mib_dst": int(dec_bridge.dst_gpu),
        "bagel_1536mib_path": p_bagel,
        "bagel_1536mib_dst": int(dec_bagel.dst_gpu),
        "routing_pass": p_bridge == "state_ship" and p_bagel == "in_place_morph",
    }


def run_single_experiment(
    cfg: ClusterConfig,
    suite: WorkloadSuite,
    *,
    model_dir: Path,
    bench_root: Path,
    topology: TopologySpec | None = None,
    use_in_memory: bool = False,
    multinode_hub: MultinodeHub | None = None,
    think_range: tuple[float, float] = (2.0, 25.0),
    think_dist: str = "lognormal",
    think_median_s: float = 6.0,
    think_sigma: float = 0.75,
    ar_k: float = 2.0,
    dit_k: float = 3.0,
    profile: OperatorSloProfile | None = None,
) -> RunReport:
    """Start fleet (InMemory / LocalMp / MultiNodeTcp), execute `suite`, and return `RunReport`."""
    topo = topology or TopologySpec.a100_default(cfg.num_gpus, cfg.gpus_per_node)
    if multinode_hub is not None:
        fleet: Any = MultiNodeTcpFleet(cfg, hub=multinode_hub, model_dir=model_dir, bench_root=bench_root, topology=topo)
    elif use_in_memory or cfg.model_family == "synthetic":
        fleet = InMemoryFleet(cfg, model_dir=model_dir, bench_root=bench_root)
    else:
        fleet = LocalMpFleet(cfg, model_dir=model_dir, bench_root=bench_root, topology=topo)

    think_fn = (
        (
            lambda sid, ti: deterministic_think_s(
                sid, ti, think_range[0], think_range[1], dist=think_dist, median_s=think_median_s, sigma=think_sigma
            )
        )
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
        ar_k=ar_k,
        dit_k=dit_k,
        warmup_s=suite.warmup_s,
        steady_s=suite.steady_s,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Crossfade unified OSDI '27 benchmark runner")
    ap.add_argument("--model", choices=("bagel", "internvl_u", "synthetic"), default="bagel")
    ap.add_argument("--role", choices=("single", "master", "worker", "routing_check"), default="single")
    ap.add_argument("--mode", choices=("qps_sweep", "ablation"), default="qps_sweep")
    ap.add_argument("--policies", type=str, default="")
    ap.add_argument("--qps-list", type=str, default="0.40")
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--num-nodes", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    ap.add_argument("--gpus-per-node", type=int, default=8)
    ap.add_argument("--node-rank", type=int, default=int(os.environ.get("RANK", "0")))
    ap.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("MASTER_PORT", "29521")))
    ap.add_argument("--backend", choices=("mp_gpu", "inproc_tcp"), default="mp_gpu")
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--bench-root", type=Path, default=Path("."))
    ap.add_argument("--vendor-dir", type=Path, default=None)
    ap.add_argument("--suite-json", type=Path, default=None)
    ap.add_argument("--export-suite-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("out_bench"))
    ap.add_argument("--num-sessions", type=int, default=48)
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
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)

    if args.role == "routing_check":
        num_nodes = max(2, int(args.num_nodes))
        res = verify_cross_node_routing(world_size=num_nodes * args.gpus_per_node, gpus_per_node=args.gpus_per_node)
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["routing_pass"] else 1

    if args.role == "worker":
        res = run_worker_daemon(
            master_addr=args.master_addr,
            port=args.port,
            node_rank=args.node_rank,
            num_nodes=max(2, int(args.num_nodes)),
            gpus_per_node=args.gpus_per_node,
        )
        print(json.dumps(res), flush=True)
        return 0

    if args.policies:
        policies = tuple(p.strip() for p in args.policies.split(",") if p.strip())
    elif args.mode == "ablation":
        policies = ("crossfade", *CORE_ABLATION_POLICIES)
    else:
        policies = ("crossfade",)

    qps_list = [float(x) for x in args.qps_list.split(",") if x.strip()]
    hub: MultinodeHub | None = None
    eff_num_gpus = int(args.num_gpus)
    eff_gpn = min(eff_num_gpus, int(args.gpus_per_node))
    if args.role == "master":
        num_nodes = max(2, int(args.num_nodes))
        eff_num_gpus = num_nodes * int(args.gpus_per_node)
        eff_gpn = int(args.gpus_per_node)
        hub = MultinodeHub(
            num_nodes=num_nodes,
            gpus_per_node=eff_gpn,
            port=args.port,
            advertise_host=args.master_addr,
            backend=args.backend,
        )

    eff_model = "synthetic" if (args.model == "synthetic" or args.backend == "inproc_tcp") else args.model
    base_suite = (
        WorkloadSuite.load_json(args.suite_json)
        if args.suite_json is not None and args.suite_json.is_file()
        else None
    )
    burst_d, gentd_d = load_traces(args.bench_root)
    prof = OperatorSloProfile()
    think_range = (0.0, 0.0) if (eff_model == "synthetic" or args.no_think) else (args.think_lo, args.think_hi)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[RunReport] = []
    quota_checks: list[dict[str, Any]] = []
    try:
        for qps in qps_list:
            if base_suite is not None:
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
            elif args.model == "internvl_u":
                suite = build_internvlu_suite(args.num_sessions, qps)
            else:
                suite = build_synthetic_interleaved_suite(args.num_sessions, qps)

            if args.export_suite_json is not None:
                suite.save_json(args.export_suite_json)

            for pname in policies:
                indiv = args.out_dir / f"{pname}_qps{qps:.2f}.json"
                if args.skip_existing and indiv.is_file():
                    print(f"[bench.cli] SKIP  existing {indiv}", flush=True)
                    continue
                cfg = build_policy(
                    pname,
                    num_gpus=eff_num_gpus,
                    gpus_per_node=eff_gpn,
                    model_family=eff_model,
                    vendor_dir=str(args.vendor_dir) if args.vendor_dir else None,
                    tpot_slo_ms=prof.ar_tpot_slo_ms(k=args.ar_k, model_family=args.model),
                    dit_slo_multiplier=float(args.dit_k),
                )
                budget = None
                if args.quota_gib is not None:
                    cfg, budget = compute_quota_config(cfg, constrained_gib=args.quota_gib)
                print(
                    f"[bench.cli] START model={eff_model} role={args.role} policy={pname} qps={qps:.2f} "
                    f"gpus={eff_num_gpus} quota_gib={args.quota_gib}",
                    flush=True,
                )
                rep = run_single_experiment(
                    cfg,
                    suite,
                    model_dir=args.model_dir,
                    bench_root=args.bench_root,
                    use_in_memory=(eff_model == "synthetic" and hub is None),
                    multinode_hub=hub,
                    think_range=think_range,
                    think_median_s=args.think_median,
                    think_sigma=args.think_sigma,
                    ar_k=args.ar_k,
                    dit_k=args.dit_k,
                    profile=prof,
                )
                reports.append(rep)
                rep.save_json(indiv)
                print(
                    f"[bench.cli] DONE  policy={pname} qps={qps:.2f} "
                    f"joint_slo={rep.joint_slo_attainment_pct:.1f}% oom={rep.oom_sessions} -> {indiv}",
                    flush=True,
                )
                if budget is not None:
                    quota_checks.append({"policy": pname, "qps": qps, **verify_quota_budget(rep.to_dict(), budget)})
    finally:
        if hub is not None:
            hub.close()

    stem = args.tag or f"{args.model}_{args.role}_{args.mode}"
    out_path = args.out_dir / f"{stem}_report.json"
    out_path.write_text(
        json.dumps(
            {
                "schema": "crossfade.bench.v2",
                "model": args.model,
                "role": args.role,
                "mode": args.mode,
                "sustainable_qps": compute_sustainable_qps(reports),
                "quota_checks": quota_checks,
                "runs": [r.to_dict() for r in reports],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
