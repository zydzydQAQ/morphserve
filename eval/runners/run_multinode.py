#!/usr/bin/env python3
"""2x8 (16-GPU) Multi-Node Cross-Node Routing Verification & Distributed Serving Runner."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from crossfade._ffi import CfRouteRequestC
from crossfade.config import CPTG_ARCH_IDS, GIB, MIB, MODEL_FAMILY_IDS, TopologySpec
from crossfade.fleet import MultiNodeTcpFleet, MultinodeHub, run_worker_daemon
from crossfade.orchestrator import ControlRouter, CrossfadeOrchestrator
from eval.baselines import build_policy, compute_bagel_quota_config
from eval.metrics import OperatorSloProfile, aggregate_run_report
from eval.runners.run_bagel import _load_traces
from eval.workloads import (
    WorkloadSuite,
    build_synthetic_interleaved_suite,
    build_time_window_suite,
    deterministic_think_s,
)


def verify_cross_node_routing(
    *, world_size: int = 16, gpus_per_node: int = 8, intra_bw: float = 10.6, socket_bw: float = 9.55, inter_bw: float = 1.12
) -> dict[str, Any]:
    """Verify C++ `ClusterRouter` ships 24 MiB InternVL-U bridges cross-node while suppressing 1.5 GiB BAGEL KV."""
    topo = TopologySpec(
        num_gpus=world_size,
        gpus_per_node=gpus_per_node,
        intra_half_bw_gbps=intra_bw,
        inter_socket_bw_gbps=socket_bw,
        inter_node_bw_gbps=inter_bw,
    )
    cfg = build_policy("crossfade", num_gpus=world_size, gpus_per_node=gpus_per_node)
    router = ControlRouter(topo, cfg)
    try:
        roles = ["hybrid" if g == 0 else "gen" for g in range(world_size)]
        alphas = [0.0 if g == 0 else 1.0 for g in range(world_size)]
        kv_free = [20 * GIB for _ in range(world_size)]
        router.init_workers(roles, alphas, kv_free)
        for g in range(1, world_size):
            if g != gpus_per_node:
                router.reserve_queue(g, 4500.0)

        busy = [0] * world_size
        bridge_req = CfRouteRequestC(
            src_gpu=0, arch=CPTG_ARCH_IDS["bridge_mllm_dit"], model_family=MODEL_FAMILY_IDS["internvl_u"],
            kv_bytes=24 * MIB, bridge_bytes=24 * MIB, gen_expert_bytes=4352 * MIB,
            dit_step1_ms=190.0, dit_total_steps=20, num_layers=20, resolution=1024, est_dit_ms=3800.0,
        )
        bagel_req = CfRouteRequestC(
            src_gpu=0, arch=CPTG_ARCH_IDS["tight_mot"], model_family=MODEL_FAMILY_IDS["bagel"],
            kv_bytes=1536 * MIB, bridge_bytes=0, gen_expert_bytes=12446 * MIB,
            dit_step1_ms=287.0, dit_total_steps=20, num_layers=28, resolution=1024, est_dit_ms=5740.0,
        )
        dec_bridge = router.plan_transition(bridge_req, gpu_busy=busy)
        dec_bagel = router.plan_transition(bagel_req, gpu_busy=busy)
        return {
            "bridge_24mib_path": dec_bridge.path,
            "bridge_24mib_dst": dec_bridge.dst_gpu,
            "bagel_1536mib_path": dec_bagel.path,
            "bagel_1536mib_dst": dec_bagel.dst_gpu,
            "routing_pass": dec_bridge.path == "state_ship" and dec_bagel.path == "in_place_morph",
        }
    finally:
        router.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Crossfade 2x8 multi-node evaluation runner")
    ap.add_argument("--role", choices=("master", "worker", "routing_check"), default="routing_check")
    ap.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("MASTER_PORT", "29521")))
    ap.add_argument("--node-rank", type=int, default=int(os.environ.get("RANK", "0")))
    ap.add_argument("--num-nodes", type=int, default=int(os.environ.get("WORLD_SIZE", "2")))
    ap.add_argument("--gpus-per-node", type=int, default=8)
    ap.add_argument("--backend", choices=("mp_gpu", "inproc_tcp"), default="mp_gpu")
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--bench-root", type=Path, default=Path("."))
    ap.add_argument("--suite-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("out_multinode"))
    ap.add_argument("--policies", type=str, default="crossfade")
    ap.add_argument("--qps", type=float, default=0.8)
    ap.add_argument("--qps-list", type=str, default="")
    ap.add_argument("--num-sessions", type=int, default=32)
    ap.add_argument("--duration-s", type=float, default=240.0)
    ap.add_argument("--warmup-s", type=float, default=60.0)
    ap.add_argument("--steady-s", type=float, default=150.0)
    ap.add_argument("--arrival-pattern", choices=("trace", "gamma"), default="trace")
    ap.add_argument("--arrival-cv", type=float, default=1.0)
    ap.add_argument("--quota-gib", type=float, default=None)
    ap.add_argument("--dit-k", type=float, default=3.0)
    ap.add_argument("--think-lo", type=float, default=2.0)
    ap.add_argument("--think-hi", type=float, default=25.0)
    ap.add_argument("--think-median", type=float, default=6.0)
    ap.add_argument("--think-sigma", type=float, default=0.75)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--use-suite-as-is", action="store_true")
    ap.add_argument("--tag", type=str, default="multinode_2x8")
    args = ap.parse_args(argv)

    if args.role == "routing_check":
        res = verify_cross_node_routing(world_size=args.num_nodes * args.gpus_per_node, gpus_per_node=args.gpus_per_node)
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["routing_pass"] else 1

    if args.role == "worker":
        res = run_worker_daemon(
            master_addr=args.master_addr,
            port=args.port,
            node_rank=args.node_rank,
            num_nodes=args.num_nodes,
            gpus_per_node=args.gpus_per_node,
        )
        print(json.dumps(res), flush=True)
        return 0

    world_size = args.num_nodes * args.gpus_per_node
    hub = MultinodeHub(
        num_nodes=args.num_nodes,
        gpus_per_node=args.gpus_per_node,
        port=args.port,
        advertise_host=args.master_addr,
        backend=args.backend,
    )
    qps_list = [float(x) for x in args.qps_list.split(",") if x.strip()] if args.qps_list else [float(args.qps)]
    base_suite = (
        WorkloadSuite.load_json(args.suite_json)
        if args.suite_json is not None and args.suite_json.is_file()
        else None
    )
    burst_d, gentd_d = _load_traces(args.bench_root)
    prof = OperatorSloProfile()
    think_range = (0.0, 0.0) if (args.backend == "inproc_tcp" or args.no_think) else (args.think_lo, args.think_hi)
    think_fn = (
        (
            lambda sid, ti: deterministic_think_s(
                sid, ti, think_range[0], think_range[1], dist="lognormal", median_s=args.think_median, sigma=args.think_sigma
            )
        )
        if think_range[1] > 0.0
        else None
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    try:
        for qps in qps_list:
            if base_suite is None:
                suite = build_synthetic_interleaved_suite(args.num_sessions, qps)
            elif args.use_suite_as_is:
                suite = base_suite
            else:
                suite = build_time_window_suite(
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
            for pname in (p.strip() for p in args.policies.split(",") if p.strip()):
                cfg = build_policy(
                    pname,
                    num_gpus=world_size,
                    gpus_per_node=args.gpus_per_node,
                    model_family="synthetic" if args.backend == "inproc_tcp" else "bagel",
                    dit_slo_multiplier=float(args.dit_k),
                )
                if args.quota_gib is not None:
                    cfg, _ = compute_bagel_quota_config(cfg, constrained_gib=args.quota_gib)
                topo = TopologySpec.a100_default(world_size, args.gpus_per_node)
                fleet = MultiNodeTcpFleet(
                    cfg, hub=hub, model_dir=args.model_dir, bench_root=args.bench_root, topology=topo
                )
                orch = CrossfadeOrchestrator(cfg, fleet, topology=topo, think_time_fn=think_fn)
                print(
                    f"[eval.run_multinode] START policy={pname} qps={qps:.2f} world={world_size}",
                    flush=True,
                )
                orch.start()
                try:
                    outcomes, meta = asyncio.run(orch.run_sessions(suite.sessions))
                finally:
                    orch.shutdown()
                rep = aggregate_run_report(
                    outcomes,
                    policy_name=pname,
                    suite_name=suite.name,
                    num_gpus=world_size,
                    offered_qps=suite.base_qps,
                    meta=meta,
                    profile=prof,
                    model_family=cfg.model_family,
                    warmup_s=suite.warmup_s,
                    steady_s=suite.steady_s,
                )
                reports.append(rep)
                indiv = args.out_dir / f"{pname}_qps{qps:.2f}.json"
                rep.save_json(indiv)
                print(
                    f"[eval.run_multinode] DONE  policy={pname} qps={qps:.2f} "
                    f"joint_slo={rep.joint_slo_attainment_pct:.1f}% oom={rep.oom_sessions} -> {indiv}",
                    flush=True,
                )
    finally:
        hub.close()

    out = args.out_dir / f"{args.tag}_report.json"
    out.write_text(json.dumps({"schema": "crossfade.eval.multinode.v2", "runs": [r.to_dict() for r in reports]}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
