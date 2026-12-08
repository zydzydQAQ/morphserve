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
from eval.baselines import build_policy
from eval.metrics import aggregate_run_report
from eval.workloads import build_synthetic_interleaved_suite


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
            dit_step1_ms=190.0, dit_total_steps=20, resolution=1024, est_dit_ms=3800.0,
        )
        bagel_req = CfRouteRequestC(
            src_gpu=0, arch=CPTG_ARCH_IDS["tight_mot"], model_family=MODEL_FAMILY_IDS["bagel"],
            kv_bytes=1536 * MIB, bridge_bytes=0, gen_expert_bytes=12446 * MIB,
            dit_step1_ms=287.0, dit_total_steps=20, resolution=1024, est_dit_ms=5740.0,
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
    ap.add_argument("--out-dir", type=Path, default=Path("out_multinode"))
    ap.add_argument("--policies", type=str, default="crossfade,monolithic_dp,static_nccl_fission")
    ap.add_argument("--qps", type=float, default=0.8)
    ap.add_argument("--num-sessions", type=int, default=32)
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
    suite = build_synthetic_interleaved_suite(args.num_sessions, args.qps)
    reports = []
    try:
        for pname in (p.strip() for p in args.policies.split(",") if p.strip()):
            cfg = build_policy(
                pname,
                num_gpus=world_size,
                gpus_per_node=args.gpus_per_node,
                model_family="synthetic" if args.backend == "inproc_tcp" else "bagel",
            )
            topo = TopologySpec.a100_default(world_size, args.gpus_per_node)
            fleet = MultiNodeTcpFleet(cfg, hub=hub, model_dir=args.model_dir, bench_root=args.model_dir, topology=topo)
            orch = CrossfadeOrchestrator(cfg, fleet, topology=topo)
            orch.start()
            try:
                outcomes, meta = asyncio.run(orch.run_sessions(suite.sessions))
            finally:
                orch.shutdown()
            reports.append(
                aggregate_run_report(
                    outcomes,
                    policy_name=pname,
                    suite_name=suite.name,
                    num_gpus=world_size,
                    offered_qps=suite.base_qps,
                    meta=meta,
                    model_family=cfg.model_family,
                )
            )
    finally:
        hub.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "multinode_2x8_report.json"
    out.write_text(json.dumps({"schema": "crossfade.eval.multinode.v2", "runs": [r.to_dict() for r in reports]}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
