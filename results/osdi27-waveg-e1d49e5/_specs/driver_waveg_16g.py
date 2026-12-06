#!/usr/bin/env python3
"""Wave G Job G3: 2x8 (16-GPU) Multi-Node Ethernet symmetric guard controls (Fig. 9b, q=1.60, seed=2026).

Runs two symmetric controls matching Wave D B3 verbatim (KAIROS_BUILD=e1d49e5):
  1. morphserve_guard_off : policy=morphserve, enable_dit_slo_preempt_guard=False (default guard-OFF)
  2. prism_wt_guard_on    : policy=prism_tetriserve_whole_turn, enable_dit_slo_preempt_guard=True (symmetric guard-ON)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import traceback
from typing import Any

from morphserve.bench.harness import (
    BenchmarkRunner,
    effective_steady_window_s,
    local_tmp_base,
)
from morphserve.bench.validate_phase2_multinode_2x8 import (
    _prepare_e2e_suite,
    run_multinode_spotcheck,
)
from morphserve.engine import (
    EnginePolicyConfig,
    MultinodeCoordinatorHub,
    RunWindowOptions,
    TcpMultinodeWorkerFleet,
    run_multinode_worker_daemon,
)
from morphserve.engine.config import is_valid_policy_name
from morphserve.router import ClusterTopologyProfile

MIB = 1024**2
DEFAULT_MAX_USED_GIB = 850
DEFAULT_MAX_PCT = 85

# (tag, preset_name, enable_dit_slo_preempt_guard)
CASES: tuple[tuple[str, str, bool], ...] = (
    ("morphserve_guard_off", "morphserve", False),
    ("prism_wt_guard_on", "prism_tetriserve_whole_turn", True),
)

THINK_OVERRIDES: dict[str, Any] = {
    "inter_turn_think_s_range": (2.0, 25.0),
    "think_time_dist": "lognormal",
    "think_time_median_s": 6.0,
    "think_time_sigma": 0.75,
}


class StorageStopLineError(RuntimeError):
    """Hard shared-storage stop line breach."""


def check_shared_storage(
    shared_root: str = "/shared",
    max_used_gib: int = DEFAULT_MAX_USED_GIB,
    max_pct: int = DEFAULT_MAX_PCT,
) -> tuple[int, int]:
    out = subprocess.check_output(["df", "-BG", shared_root], text=True).splitlines()[-1].split()
    used = int(out[2].rstrip("G"))
    pct = int(out[4].rstrip("%"))
    if used > int(max_used_gib) or pct >= int(max_pct):
        raise StorageStopLineError(
            f"shared storage stop line reached on {shared_root}: used={used}G pct={pct}% "
            f"(limit <= {max_used_gib}G and < {max_pct}%)"
        )
    return used, pct


def atomic_write_json(path: Path, data: dict[str, Any]) -> Path:
    check_shared_storage()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def post_policy_cleanup(tag: str, *, node_rank: int, max_wait_s: float = 30.0) -> None:
    gc.collect()
    shutil.rmtree(local_tmp_base() / tag, ignore_errors=True)
    shm_root = Path("/dev/shm")
    if shm_root.is_dir():
        for entry in shm_root.glob("ms_shm_*"):
            try:
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
            except OSError:
                pass
    deadline = time.monotonic() + float(max_wait_s)
    last_mem, last_apps = "", ""
    while True:
        try:
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                text=True,
            ).strip()
            mem = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader"],
                text=True,
            ).strip()
            last_apps, last_mem = apps, mem
            mibs = []
            for ln in mem.splitlines():
                parts = ln.split(",")
                if len(parts) >= 2:
                    try:
                        mibs.append(int(parts[1].strip().split()[0]))
                    except ValueError:
                        pass
            if not apps and mibs and max(mibs) <= 10:
                break
        except Exception as exc:
            print(f"[WAVEG-16G-CLEAN node={node_rank}] nvidia-smi check failed after {tag}: {exc}", flush=True)
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(1.0)
    joined = " | ".join(line.strip() for line in last_mem.splitlines())
    app_note = f" apps={last_apps!r}" if last_apps else " apps=none"
    print(f"[WAVEG-16G-CLEAN node={node_rank}] after {tag}: {joined}{app_note}", flush=True)


def build_case_cfg(
    *,
    preset: str,
    dit_guard: bool,
    world_size: int,
    warmup_s: float,
    steady_s: float,
    cooldown_s: float,
) -> EnginePolicyConfig:
    if not is_valid_policy_name(preset):
        raise ValueError(f"Invalid policy preset: {preset}")
    cfg = EnginePolicyConfig.from_preset(
        preset,
        num_gpus=world_size,
        model_family="bagel",
        ar_tpot_slo_mode="turn_p95",
        steady_window_mode="time",
        warmup_window_s=float(warmup_s),
        steady_window_s=float(steady_s),
        cooldown_s=float(cooldown_s),
        enable_dit_slo_preempt_guard=bool(dit_guard),
        **THINK_OVERRIDES,
    ).with_overrides(enable_dit_slo_preempt_guard=bool(dit_guard))
    if cfg.enable_dit_slo_preempt_guard is not bool(dit_guard):
        raise AssertionError(
            f"dit_guard assertion failed for {preset}: got {cfg.enable_dit_slo_preempt_guard}, expected {dit_guard}"
        )
    if cfg.gpu_memory_quota_mib is not None or cfg.gpu_memory_fraction is not None:
        raise AssertionError(f"Unexpected quota on 40GB 16-GPU run: {cfg.gpu_memory_quota_mib}")
    return cfg


def build_summary_entry(q_val: float, rep: Any, compact: dict[str, Any], dit_guard: bool) -> dict[str, Any]:
    return {
        "offered_qps": float(q_val),
        "enable_dit_slo_preempt_guard": bool(dit_guard),
        "actual_steady_arrival_qps": float(rep.actual_steady_arrival_qps),
        "steady_state_window_mode": str(rep.steady_state_window_mode),
        "steady_window_start_s": float(rep.steady_window_start_s),
        "steady_window_end_s": float(rep.steady_window_end_s),
        "steady_state_sessions": int(rep.steady_state_sessions),
        "steady_oom_sessions": int(rep.steady_oom_sessions),
        "oom_sessions": int(rep.oom_sessions),
        "steady_turn_slo_attainment_pct": float(rep.steady_turn_slo_attainment_pct),
        "steady_turn_slo_goodput_rps": float(rep.steady_turn_slo_goodput_rps),
        "joint_slo_goodput_rps": float(rep.joint_slo_goodput_rps),
        "full_trace_goodput_rps": float(rep.full_trace_goodput_rps),
        "joint_slo_attainment_pct": float(rep.joint_slo_attainment_pct),
        "steady_ar_slo_attainment_pct": float(compact.get("steady_ar_slo_attainment_pct", 0.0)),
        "steady_turn_ar_slo_attainment_pct": float(compact.get("steady_turn_ar_slo_attainment_pct", 0.0)),
        "steady_dit_slo_attainment_pct": float(compact.get("steady_dit_slo_attainment_pct", 0.0)),
        "steady_turn_dit_slo_attainment_pct": float(compact.get("steady_turn_dit_slo_attainment_pct", 0.0)),
        "steady_state_survival_pct": float(rep.steady_state_survival_pct),
        "ar_ttft_p95_ms": float(compact.get("ar_ttft_p95_ms", 0.0)),
        "ar_tpot_p95_ms": float(compact.get("ar_tpot_p95_ms", 0.0)),
        "dit_turn_p95_ms": float(compact.get("dit_turn_p95_ms", 0.0)),
        "active_jct_p50_ms": float(rep.active_jct_p50_ms),
        "active_jct_p95_ms": float(rep.active_jct_p95_ms),
        "active_jct_p99_ms": float(rep.active_jct_p99_ms),
        "all_session_active_jct_p95_ms": rep.all_session_active_jct_p95_ms,
        "kv_host_swap_outs": int(rep.kv_host_swap_outs),
        "kv_host_swap_ins": int(rep.kv_host_swap_ins),
        "vmm_physical_pool_mib": float(rep.vmm_physical_pool_mib),
        "vmm_fine_to_super_coalesces": int(compact.get("vmm_fine_to_super_coalesces", 0)),
        "per_turn_stats": rep.per_turn_stats,
        "path_a_ships": int(rep.path_a_ships),
        "path_b_morphs": int(rep.path_b_morphs),
        "path_b_weight_morphs": int(rep.path_b_weight_morphs),
        "path_b_local_hot": int(rep.path_b_local_hot),
        "cross_node_ships": int(rep.cross_node_ships),
        "max_cross_node_ship_bytes": int(rep.max_cross_node_ship_bytes),
        "peak_nvml_used_mib": float(rep.peak_nvml_used_mib),
        "wall_seconds": float(compact.get("wall_seconds", 0.0)),
    }


def make_e2e_report(
    *,
    num_nodes: int,
    gpus_per_node: int,
    offered_qps: float,
    suite: Any,
    eff_steady_s: float,
    eff_cool_s: float,
    quadrant_counts: dict[str, int],
    calibrated_gbps: dict[str, float],
    ms_max_inter_ship_bytes: int,
    summary_by_case: dict[str, dict[str, Any]],
    results: list[dict[str, Any]],
    spotcheck_summary: dict[str, Any] | None,
    status_override: str | None = None,
    error_detail: str | None = None,
) -> dict[str, Any]:
    suppressed = ms_max_inter_ship_bytes <= 128 * MIB
    if status_override is not None:
        status = status_override
    else:
        all_ok = bool(results) and all(
            r.get("status") == "ok" and int(r.get("error_sessions", 1)) == 0 for r in results
        )
        status = "ok" if (all_ok and suppressed) else "check_failed"
    rep: dict[str, Any] = {
        "schema": "morphserve.osdi27.m25_multinode_2x8_e2e.v3",
        "waveg_job": "g3_multinode_16g_q160_guard_controls",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname_node0": socket.gethostname(),
        "num_nodes": int(num_nodes),
        "gpus_per_node": int(gpus_per_node),
        "world_size": int(num_nodes * gpus_per_node),
        "backend": "mp_gpu",
        "model_family": "bagel",
        "offered_qps": float(offered_qps),
        "qps_points": [float(offered_qps)],
        "sessions_by_qps": {str(float(offered_qps)): len(suite.sessions)},
        "steady_state_window_mode": "time",
        "arrival_duration_s": float(suite.arrival_duration_s),
        "warmup_s": float(suite.warmup_s),
        "steady_s": float(eff_steady_s),
        "cooldown_s": float(eff_cool_s),
        "num_sessions": len(suite.sessions),
        "seed": 2026,
        "quadrant_counts": dict(sorted(quadrant_counts.items())),
        "calibrated_gbps": dict(calibrated_gbps),
        "suppressed_cross_node_multigib_kv": bool(suppressed),
        "morphserve_max_cross_node_ship_bytes": int(ms_max_inter_ship_bytes),
        "summary_by_policy": dict(summary_by_case),
        "summary_by_qps_and_policy": {str(float(offered_qps)): dict(summary_by_case)},
        "results": list(results),
        "status": status,
    }
    if spotcheck_summary is not None:
        rep["fabric_spotcheck"] = spotcheck_summary
    if error_detail is not None:
        rep["error"] = error_detail
    return rep


def log_summary(tag: str, dit_guard: bool, c: dict[str, Any]) -> None:
    print(
        f"[WAVEG-16G-SUMMARY] tag={tag} policy={c.get('policy_name')} guard={dit_guard} "
        f"n={c.get('total_sessions')} steady_n={c.get('steady_state_sessions')} "
        f"sess_slo={c.get('joint_slo_attainment_pct')}% turn_slo={c.get('steady_turn_slo_attainment_pct')}% "
        f"tps={c.get('steady_turn_slo_goodput_rps')} "
        f"ar_slo={c.get('steady_ar_slo_attainment_pct')}%/{c.get('steady_turn_ar_slo_attainment_pct')}% "
        f"dit_slo={c.get('steady_dit_slo_attainment_pct')}%/{c.get('steady_turn_dit_slo_attainment_pct')}% "
        f"ttft_p95={c.get('ar_ttft_p95_ms')}ms tpot_p95={c.get('ar_tpot_p95_ms')}ms "
        f"dit_p95={c.get('dit_turn_p95_ms')}ms jct_p95={c.get('active_jct_p95_ms')}ms "
        f"oom={c.get('steady_oom_sessions')}/{c.get('oom_sessions')} err={c.get('error_sessions')} "
        f"xships={c.get('cross_node_ships')} max_xbytes={c.get('max_cross_node_ship_bytes')} "
        f"swaps={c.get('kv_host_swap_outs')} nvml_peak={c.get('peak_nvml_used_mib')}MiB "
        f"wall_s={c.get('wall_seconds')}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gpus-per-node", type=int, default=8)
    ap.add_argument("--qps", type=float, default=1.60)
    args = ap.parse_args()

    node_rank = int(os.environ.get("RANK", "0"))
    num_nodes = int(os.environ.get("WORLD_SIZE", "2"))
    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    master_port = int(os.environ.get("MASTER_PORT", "29500"))
    world_size = num_nodes * int(args.gpus_per_node)

    print(
        f"==== [WAVEG-16G] START node_rank={node_rank}/{num_nodes} host={socket.gethostname()} "
        f"master={master_addr}:{master_port} world_size={world_size} qps={args.qps:.2f} "
        f"NCCL_IB_DISABLE={os.environ.get('NCCL_IB_DISABLE', '')} ====",
        flush=True,
    )

    if node_rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        check_shared_storage()

    print(f"==== [WAVEG-16G node={node_rank}] STEP 1: Live 2x8 fabric spotcheck ====", flush=True)
    spot_rep = run_multinode_spotcheck(args.out_dir, gpus_per_node=int(args.gpus_per_node))
    post_policy_cleanup("spotcheck", node_rank=node_rank)

    if node_rank == 0:
        print(
            f"[WAVEG-16G-SPOTCHECK] status={spot_rep.get('status')} ranks={spot_rep.get('ranks_verified')} "
            f"calibrated_gbps={spot_rep.get('calibrated_gbps')}",
            flush=True,
        )
        if spot_rep.get("status") != "ok":
            raise RuntimeError(f"2x8 fabric spotcheck failed: {spot_rep}")

    if node_rank >= 1:
        node1_errors = 0
        for idx, (tag, pol, dit_guard) in enumerate(CASES):
            coord_port = master_port + 30 + idx * 10
            print(
                f"==== [WAVEG-16G NODE{node_rank} {idx + 1}/{len(CASES)}] "
                f"WAIT tag={tag} policy={pol} guard={dit_guard} coord={master_addr}:{coord_port} ====",
                flush=True,
            )
            try:
                res = run_multinode_worker_daemon(
                    master_addr=master_addr,
                    port=coord_port,
                    node_rank=node_rank,
                    num_nodes=num_nodes,
                    gpus_per_node=int(args.gpus_per_node),
                    connect_timeout_s=360.0,
                )
                print(
                    f"[WAVEG-16G-NODE{node_rank}] DONE tag={tag} fleets_served={res.get('fleets_served')} "
                    f"status={res.get('status')}",
                    flush=True,
                )
            except Exception as exc:
                node1_errors += 1
                print(
                    f"[WAVEG-16G-NODE{node_rank}-ERROR] tag={tag} exc={exc!r}\n{traceback.format_exc()}",
                    flush=True,
                )
            finally:
                post_policy_cleanup(f"ms_waveg_16g_{tag}", node_rank=node_rank)
        print(f"==== [WAVEG-16G NODE{node_rank}] ALL CASES FINISHED errors={node1_errors} ====", flush=True)
        return 0 if node1_errors == 0 else 2

    calib = spot_rep.get("calibrated_gbps") or {}
    intra_bw = float(calib.get("intra_half_pcie", 8.37))
    socket_bw = float(calib.get("intra_node_cross_socket", 8.59))
    inter_bw = float(calib.get("inter_node_fabric", 1.11))
    calibrated_gbps = {
        "intra_half_pcie": intra_bw,
        "intra_node_cross_socket": socket_bw,
        "inter_node_fabric": inter_bw,
    }
    topo = ClusterTopologyProfile.from_multinode_measurements(
        world_size=world_size,
        gpus_per_node=int(args.gpus_per_node),
        intra_bw=intra_bw,
        socket_bw=socket_bw,
        inter_bw=inter_bw,
    )

    suite = _prepare_e2e_suite(
        args.bench_root,
        suite_json=None,
        num_sessions=None,
        offered_qps=float(args.qps),
        synthetic_e2e=False,
        arrival_duration_s=240.0,
        warmup_s=60.0,
        steady_s=150.0,
        cooldown_s=30.0,
        min_sessions=40,
        min_steady_sessions=80,
    )
    eff_steady_s = effective_steady_window_s(suite)
    eff_cool_s = float(getattr(suite, "cooldown_s", 30.0))
    quadrant_counts: dict[str, int] = defaultdict(int)
    for s in suite.sessions:
        quadrant_counts[s.quadrant] += 1

    print(
        f"[WAVEG-16G-SUITE] name={suite.name} qps={suite.base_qps} n={len(suite.sessions)} "
        f"warmup={suite.warmup_s} steady={eff_steady_s} cooldown={eff_cool_s} "
        f"quadrants={dict(sorted(quadrant_counts.items()))}",
        flush=True,
    )
    if len(suite.sessions) != 384 or abs(float(suite.base_qps) - 1.6) > 1e-6:
        raise RuntimeError(f"Unexpected Fig 9b q=1.60 suite: n={len(suite.sessions)} qps={suite.base_qps}")

    # Pre-verify all case configs before opening hubs
    for tag, pol, dit_guard in CASES:
        c_chk = build_case_cfg(
            preset=pol,
            dit_guard=dit_guard,
            world_size=world_size,
            warmup_s=float(suite.warmup_s),
            steady_s=eff_steady_s,
            cooldown_s=eff_cool_s,
        )
        print(
            f"[WAVEG-16G-PRESET] tag={tag} policy={c_chk.policy_name} guard={c_chk.enable_dit_slo_preempt_guard} "
            f"routing={c_chk.routing_mode} preempt={c_chk.preemption_mode} vmm={c_chk.use_tripool_vmm} "
            f"cow_loop={c_chk.use_module3_cow_loopback}",
            flush=True,
        )

    all_results: list[dict[str, Any]] = []
    summary_by_case: dict[str, dict[str, Any]] = {}
    completed_tags: list[str] = []
    ms_max_inter_ship_bytes = 0
    failures = 0

    for idx, (tag, pol, dit_guard) in enumerate(CASES):
        coord_port = master_port + 30 + idx * 10
        tmp_tag = f"ms_waveg_16g_{tag}"
        per_case_out = args.out_dir / tag / "m25-multinode-2x8-e2e-report.json"

        hub: MultinodeCoordinatorHub | None = None
        try:
            used, pct = check_shared_storage()
            print(
                f"==== [WAVEG-16G NODE0 {idx + 1}/{len(CASES)}] START tag={tag} policy={pol} guard={dit_guard} "
                f"coord_port={coord_port} /shared={used}G({pct}%) ====",
                flush=True,
            )
            hub = MultinodeCoordinatorHub(
                num_nodes=num_nodes,
                gpus_per_node=int(args.gpus_per_node),
                bind_host="0.0.0.0",
                port=coord_port,
                advertise_host=master_addr,
                backend="mp_gpu",
                connect_timeout_s=360.0,
            )
            hub.wait_for_remote_nodes()

            runner = BenchmarkRunner(
                model_dir=args.model_dir,
                bench_root=args.bench_root,
                tmp_root_base=local_tmp_base(),
                fleet_factory=lambda c, _h=hub: TcpMultinodeWorkerFleet(
                    c, model_dir=args.model_dir, bench_root=args.bench_root, hub=_h
                ),
                topology=topo,
            )
            cfg = build_case_cfg(
                preset=pol,
                dit_guard=dit_guard,
                world_size=world_size,
                warmup_s=float(suite.warmup_s),
                steady_s=eff_steady_s,
                cooldown_s=eff_cool_s,
            )
            run_opts = RunWindowOptions(
                steady_window_mode="time",
                warmup_window_s=float(suite.warmup_s),
                steady_window_s=eff_steady_s,
                cooldown_s=eff_cool_s,
            )
            with runner.session(cfg, tmp_tag=tmp_tag) as sess:
                rep, compact = sess.run_compact(
                    suite,
                    target_qps=float(args.qps),
                    run_options=run_opts,
                    max_error_samples=5,
                    include_cdf_outcomes=False,
                    include_failed_sessions=True,
                    attach_init_shmem=True,
                )

            compact["seed"] = 2026
            compact["waveg_tag"] = tag
            compact["enable_dit_slo_preempt_guard"] = bool(dit_guard)
            pol_max_ship = int(compact.get("max_cross_node_ship_bytes", 0))
            if pol == "morphserve":
                ms_max_inter_ship_bytes = max(ms_max_inter_ship_bytes, pol_max_ship)
                for s_row in rep.sessions:
                    for b in s_row.get("cross_node_ship_bytes_list") or ():
                        ms_max_inter_ship_bytes = max(ms_max_inter_ship_bytes, int(b))

            entry = build_summary_entry(float(args.qps), rep, compact, dit_guard)
            per_case_rep = make_e2e_report(
                num_nodes=num_nodes,
                gpus_per_node=int(args.gpus_per_node),
                offered_qps=float(args.qps),
                suite=suite,
                eff_steady_s=eff_steady_s,
                eff_cool_s=eff_cool_s,
                quadrant_counts=quadrant_counts,
                calibrated_gbps=calibrated_gbps,
                ms_max_inter_ship_bytes=ms_max_inter_ship_bytes if pol == "morphserve" else 0,
                summary_by_case={tag: entry},
                results=[compact],
                spotcheck_summary=spot_rep,
            )
            atomic_write_json(per_case_out, per_case_rep)

            all_results.append(compact)
            summary_by_case[tag] = entry
            completed_tags.append(tag)

            merged_rep = make_e2e_report(
                num_nodes=num_nodes,
                gpus_per_node=int(args.gpus_per_node),
                offered_qps=float(args.qps),
                suite=suite,
                eff_steady_s=eff_steady_s,
                eff_cool_s=eff_cool_s,
                quadrant_counts=quadrant_counts,
                calibrated_gbps=calibrated_gbps,
                ms_max_inter_ship_bytes=ms_max_inter_ship_bytes,
                summary_by_case=summary_by_case,
                results=all_results,
                spotcheck_summary=spot_rep,
            )
            atomic_write_json(args.out_dir / "m25-multinode-2x8-e2e-report.json", merged_rep)
            log_summary(tag, dit_guard, compact)
            if int(compact.get("error_sessions", 0)) != 0:
                failures += 1
        except StorageStopLineError:
            raise
        except Exception as exc:
            failures += 1
            print(f"[WAVEG-16G-ERROR] tag={tag} exc={exc!r}\n{traceback.format_exc()}", flush=True)
            err_rep = make_e2e_report(
                num_nodes=num_nodes,
                gpus_per_node=int(args.gpus_per_node),
                offered_qps=float(args.qps),
                suite=suite,
                eff_steady_s=eff_steady_s,
                eff_cool_s=eff_cool_s,
                quadrant_counts=quadrant_counts,
                calibrated_gbps=calibrated_gbps,
                ms_max_inter_ship_bytes=ms_max_inter_ship_bytes,
                summary_by_case={},
                results=[],
                spotcheck_summary=spot_rep,
                status_override="exception",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
            atomic_write_json(per_case_out, err_rep)
        finally:
            if hub is not None:
                try:
                    hub.close()
                except Exception:
                    pass
            post_policy_cleanup(tmp_tag, node_rank=0)

    final_ok = (
        failures == 0
        and len(completed_tags) == len(CASES)
        and (ms_max_inter_ship_bytes <= 128 * MIB)
    )
    final_rep = make_e2e_report(
        num_nodes=num_nodes,
        gpus_per_node=int(args.gpus_per_node),
        offered_qps=float(args.qps),
        suite=suite,
        eff_steady_s=eff_steady_s,
        eff_cool_s=eff_cool_s,
        quadrant_counts=quadrant_counts,
        calibrated_gbps=calibrated_gbps,
        ms_max_inter_ship_bytes=ms_max_inter_ship_bytes,
        summary_by_case=summary_by_case,
        results=all_results,
        spotcheck_summary=spot_rep,
        status_override="ok" if final_ok else "check_failed",
    )
    atomic_write_json(args.out_dir / "m25-multinode-2x8-e2e-report.json", final_rep)
    print(
        f"==== [WAVEG-16G NODE0] FINISHED completed={len(completed_tags)}/{len(CASES)} "
        f"failures={failures} ms_max_xship_bytes={ms_max_inter_ship_bytes} status={final_rep['status']} ====",
        flush=True,
    )
    return 0 if final_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
