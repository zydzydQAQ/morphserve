#!/usr/bin/env python3
"""Wave D Batch 1 controlled same-node benchmark driver (Suite-A v2 exact parity)."""

from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import time
import traceback
from typing import Any

from morphserve.bench.harness import (
    BenchmarkRunner,
    compute_sustainable_qps_summary,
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
    SINGLE_POINT_REFERENCE_POLICIES,
    _load_dual_traces,
    _v2_time_window_policy_overrides,
    _window_run_opts,
)
from morphserve.engine.config import EnginePolicyConfig, is_valid_policy_name
from morphserve.engine.workload import build_time_window_suite


def check_shared_storage(shared_root: str = "/shared", max_used_gib: int = 805, max_pct: int = 80) -> tuple[int, int]:
    out = subprocess.check_output(["df", "-BG", shared_root], text=True).splitlines()[-1].split()
    used = int(out[2].rstrip("G"))
    pct = int(out[4].rstrip("%"))
    if used > max_used_gib or pct >= max_pct:
        raise RuntimeError(
            f"shared storage stop line reached on {shared_root}: used={used}G pct={pct}% "
            f"(limit <= {max_used_gib}G and < {max_pct}%)"
        )
    return used, pct


def build_seeded_suite(
    raw_main: WorkloadSuite,
    qps: float,
    burst_deltas: list[float],
    gentd_deltas: list[float],
    seed: int,
    min_steady_sessions: int = 80,
) -> WorkloadSuite:
    """Construct Suite-A v2 time-window suite matching wave_c1 / run_w23_3seed.py exactly."""
    if int(seed) == 2026:
        return build_time_window_suite(
            raw_main,
            float(qps),
            burst_deltas,
            gentd_deltas,
            arrival_duration_s=DEFAULT_ARRIVAL_DURATION_S,
            min_sessions=DEFAULT_MIN_SESSIONS,
            min_steady_sessions=int(min_steady_sessions),
            warmup_s=DEFAULT_WARMUP_S,
            steady_s=DEFAULT_STEADY_S,
            cooldown_s=DEFAULT_COOLDOWN_S,
        )
    rng = random.Random(int(seed))
    by_q: dict[str, list[Any]] = {}
    for s in raw_main.sessions:
        by_q.setdefault(s.quadrant, []).append(deepcopy(s))
    shuffled: list[Any] = []
    for qk in sorted(by_q.keys()):
        rng.shuffle(by_q[qk])
        shuffled.extend(by_q[qk])
    raw_s = WorkloadSuite(
        name=f"{raw_main.name}_s{seed}",
        trace_source=raw_main.trace_source,
        base_qps=raw_main.base_qps,
        sessions=shuffled,
        schema=raw_main.schema,
    )
    off_b = (int(seed) * 137) % max(1, len(burst_deltas))
    off_g = (int(seed) * 251) % max(1, len(gentd_deltas))
    b_rot = burst_deltas[off_b:] + burst_deltas[:off_b]
    g_rot = gentd_deltas[off_g:] + gentd_deltas[:off_g]
    suite = build_time_window_suite(
        raw_s,
        float(qps),
        b_rot,
        g_rot,
        arrival_duration_s=DEFAULT_ARRIVAL_DURATION_S,
        min_sessions=DEFAULT_MIN_SESSIONS,
        min_steady_sessions=int(min_steady_sessions),
        warmup_s=DEFAULT_WARMUP_S,
        steady_s=DEFAULT_STEADY_S,
        cooldown_s=DEFAULT_COOLDOWN_S,
    )
    for s in suite.sessions:
        s.session_id = f"{s.session_id}__s{seed}"
    return suite


def make_suite_a_report(
    *,
    num_gpus: int,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
    qps_points: list[float],
    sessions_by_qps: dict[str, int],
    qps_sweep_results: list[dict[str, Any]],
    seed: int,
    status_override: str | None = None,
    error_detail: str | None = None,
) -> dict[str, Any]:
    ok_rows = [r for r in qps_sweep_results if "policy_name" in r and "offered_qps" in r]
    if status_override is not None:
        status = status_override
    else:
        status = "ok" if (ok_rows and all(int(r.get("error_sessions", 1)) == 0 for r in ok_rows)) else "check_failed"
    rep: dict[str, Any] = {
        "schema": "morphserve.osdi27.m23_suite_a.v3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "num_gpus": int(num_gpus),
        "steady_window_mode": "time",
        "arrival_duration_s": float(DEFAULT_ARRIVAL_DURATION_S),
        "warmup_s": float(DEFAULT_WARMUP_S),
        "steady_s": float(DEFAULT_STEADY_S),
        "cooldown_s": float(DEFAULT_COOLDOWN_S),
        "min_sessions": int(DEFAULT_MIN_SESSIONS),
        "min_steady_sessions": int(min_steady_sessions),
        "max_sessions_cap": None,
        "gpu_memory_quota_mib": None,
        "seed": int(seed),
        "sessions_by_qps": sessions_by_qps,
        "ablation_sessions_per_point": 0,
        "ablation_design": "leave_one_out_vs_full_morphserve",
        "single_point_references": list(SINGLE_POINT_REFERENCE_POLICIES),
        "think_time_config": {
            "dist": v2_ov["think_time_dist"],
            "range_s": list(v2_ov["inter_turn_think_s_range"]),
            "median_s": v2_ov["think_time_median_s"],
            "sigma": v2_ov["think_time_sigma"],
        },
        "qps_points": [float(q) for q in qps_points],
        "ablation_qps": 1.1,
        "sustainable_qps_summary": compute_sustainable_qps_summary(ok_rows) if ok_rows else {},
        "qps_sweep": qps_sweep_results,
        "ablations": [],
        "ablation_all_off_ref": None,
        "status": status,
    }
    if error_detail is not None:
        rep["error"] = error_detail
    return rep


def log_summary_line(tag: str, policy: str, seed: int, qps: float, c: dict[str, Any]) -> None:
    print(
        f"[WAVED-SUMMARY] tag={tag} policy={policy} seed={seed} qps={qps:.2f} "
        f"sess_slo={c.get('joint_slo_attainment_pct')}% "
        f"turn_slo={c.get('steady_turn_slo_attainment_pct')}% "
        f"ar_slo={c.get('steady_ar_slo_attainment_pct')}%/{c.get('steady_turn_ar_slo_attainment_pct')}% "
        f"dit_slo={c.get('steady_dit_slo_attainment_pct')}%/{c.get('steady_turn_dit_slo_attainment_pct')}% "
        f"ttft_p95={c.get('ar_ttft_p95_ms')}ms ttft_p99={c.get('ar_ttft_p99_ms')}ms "
        f"tpot_p95={c.get('ar_tpot_p95_ms')}ms jct_p95={c.get('active_jct_p95_ms')}ms "
        f"swaps={c.get('kv_host_swap_outs')} coalesces={c.get('vmm_fine_to_super_coalesces')} "
        f"oom={c.get('steady_oom_sessions')}/{c.get('oom_sessions')} err={c.get('error_sessions')} "
        f"steady_n={c.get('steady_state_sessions')} "
        f"win=[{c.get('steady_window_start_s')},{c.get('steady_window_end_s')}] "
        f"wall_s={c.get('wall_seconds')}",
        flush=True,
    )


def post_policy_cleanup(tmp_tag: str) -> None:
    gc.collect()
    shutil.rmtree(local_tmp_base() / tmp_tag, ignore_errors=True)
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
    try:
        mem = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"[WAVED-GPU-CLEAN] after {tmp_tag}: " + " | ".join(line.strip() for line in mem.splitlines()), flush=True)
    except Exception as exc:
        print(f"[WAVED-GPU-CLEAN] nvidia-smi check failed: {exc}", flush=True)


def run_3seed_group(
    *,
    tag: str,
    runner: BenchmarkRunner,
    raw_main: WorkloadSuite,
    burst_deltas: list[float],
    gentd_deltas: list[float],
    out_dir: Path,
    policies: list[str],
    qps: float,
    seeds: list[int],
    num_gpus: int,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
) -> int:
    """Run all policies symmetrically on ONE node across seeds (1 warm engine per policy)."""
    failures = 0
    suites_by_seed = {
        s: build_seeded_suite(raw_main, qps, burst_deltas, gentd_deltas, s, min_steady_sessions)
        for s in seeds
    }
    for s in seeds:
        su = suites_by_seed[s]
        print(
            f"[WAVED-SUITE] tag={tag} qps={qps:.2f} seed={s} name={su.name} "
            f"n={len(su.sessions)} warmup={su.warmup_s} steady={su.steady_s} cooldown={su.cooldown_s} "
            f"span={su.arrival_duration_s}",
            flush=True,
        )

    for pol in policies:
        used, pct = check_shared_storage()
        print(f"==== [{tag}] START policy={pol} qps={qps:.2f} seeds={seeds} /shared={used}G({pct}%) ====", flush=True)
        cfg = EnginePolicyConfig.from_preset(pol, num_gpus=num_gpus, **v2_ov)
        pending = list(seeds)
        attempt = 0
        while pending:
            attempt += 1
            tmp_tag = f"ms_waved_{tag}_{pol}_a{attempt}"
            batch_failed_mid = False
            try:
                with runner.session(cfg, tmp_tag=tmp_tag) as sess:
                    while pending:
                        seed = pending[0]
                        suite = suites_by_seed[seed]
                        out_path = out_dir / pol / f"seed_{seed}" / "m23-suite-a-report.json"
                        try:
                            rep, compact = sess.run_compact(
                                suite,
                                target_qps=float(qps),
                                run_options=_window_run_opts(suite),
                                max_error_samples=5,
                                include_cdf_outcomes=True,
                                attach_init_shmem=True,
                            )
                            compact["seed"] = int(seed)
                            report = make_suite_a_report(
                                num_gpus=num_gpus,
                                min_steady_sessions=min_steady_sessions,
                                v2_ov=v2_ov,
                                qps_points=[float(qps)],
                                sessions_by_qps={str(float(qps)): len(suite.sessions)},
                                qps_sweep_results=[compact],
                                seed=seed,
                            )
                            write_json_report(out_path, report)
                            log_summary_line(tag, pol, seed, qps, compact)
                            if int(compact.get("error_sessions", 0)) != 0:
                                failures += 1
                            pending.pop(0)
                        except Exception as exc:
                            failures += 1
                            tb = traceback.format_exc()
                            print(f"[WAVED-ERROR] tag={tag} policy={pol} seed={seed} qps={qps:.2f} exc={exc!r}\n{tb}", flush=True)
                            err_report = make_suite_a_report(
                                num_gpus=num_gpus,
                                min_steady_sessions=min_steady_sessions,
                                v2_ov=v2_ov,
                                qps_points=[float(qps)],
                                sessions_by_qps={str(float(qps)): len(suite.sessions)},
                                qps_sweep_results=[],
                                seed=seed,
                                status_override="exception",
                                error_detail=f"{type(exc).__name__}: {exc}",
                            )
                            write_json_report(out_path, err_report)
                            pending.pop(0)
                            batch_failed_mid = True
                            break
            except Exception as exc:
                failures += 1
                tb = traceback.format_exc()
                print(f"[WAVED-ERROR] tag={tag} policy={pol} session_init_or_teardown exc={exc!r}\n{tb}", flush=True)
                for seed in pending:
                    suite = suites_by_seed[seed]
                    out_path = out_dir / pol / f"seed_{seed}" / "m23-suite-a-report.json"
                    if not out_path.is_file():
                        err_report = make_suite_a_report(
                            num_gpus=num_gpus,
                            min_steady_sessions=min_steady_sessions,
                            v2_ov=v2_ov,
                            qps_points=[float(qps)],
                            sessions_by_qps={str(float(qps)): len(suite.sessions)},
                            qps_sweep_results=[],
                            seed=seed,
                            status_override="exception",
                            error_detail=f"session_error: {type(exc).__name__}: {exc}",
                        )
                        write_json_report(out_path, err_report)
                pending.clear()
            finally:
                post_policy_cleanup(tmp_tag)
            if not batch_failed_mid:
                break
    return failures


def run_guard_ablation_group(
    *,
    tag: str,
    runner: BenchmarkRunner,
    raw_main: WorkloadSuite,
    burst_deltas: list[float],
    gentd_deltas: list[float],
    out_dir: Path,
    policies: list[str],
    qps_points: list[float],
    seed: int,
    num_gpus: int,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
) -> int:
    """Run 2x2 DiT-SLO preemption guard ablation symmetrically on the SAME node."""
    failures = 0
    suites_by_qps = {
        float(q): build_seeded_suite(raw_main, float(q), burst_deltas, gentd_deltas, seed, min_steady_sessions)
        for q in qps_points
    }
    sessions_by_qps = {str(float(q)): len(suites_by_qps[float(q)].sessions) for q in qps_points}
    for q in qps_points:
        su = suites_by_qps[float(q)]
        print(
            f"[WAVED-SUITE] tag={tag} qps={q:.2f} seed={seed} name={su.name} "
            f"n={len(su.sessions)} warmup={su.warmup_s} steady={su.steady_s} cooldown={su.cooldown_s} "
            f"span={su.arrival_duration_s}",
            flush=True,
        )

    for pol in policies:
        used, pct = check_shared_storage()
        print(f"==== [{tag}] START policy={pol} qps_points={qps_points} seed={seed} /shared={used}G({pct}%) ====", flush=True)
        cfg = EnginePolicyConfig.from_preset(pol, num_gpus=num_gpus, **v2_ov)
        out_path = out_dir / pol / "m23-suite-a-report.json"
        collected: list[dict[str, Any]] = []
        errors: list[str] = []
        pending_q = [float(q) for q in qps_points]
        attempt = 0
        while pending_q:
            attempt += 1
            tmp_tag = f"ms_waved_{tag}_{pol}_a{attempt}"
            batch_failed_mid = False
            try:
                with runner.session(cfg, tmp_tag=tmp_tag) as sess:
                    while pending_q:
                        q = pending_q[0]
                        suite = suites_by_qps[q]
                        try:
                            rep, compact = sess.run_compact(
                                suite,
                                target_qps=float(q),
                                run_options=_window_run_opts(suite),
                                max_error_samples=5,
                                include_cdf_outcomes=True,
                                attach_init_shmem=True,
                            )
                            compact["seed"] = int(seed)
                            collected.append(compact)
                            if int(compact.get("error_sessions", 0)) != 0:
                                failures += 1
                            report = make_suite_a_report(
                                num_gpus=num_gpus,
                                min_steady_sessions=min_steady_sessions,
                                v2_ov=v2_ov,
                                qps_points=[float(x) for x in qps_points],
                                sessions_by_qps=sessions_by_qps,
                                qps_sweep_results=collected,
                                seed=seed,
                                status_override=("check_failed" if errors else None),
                                error_detail=("; ".join(errors) if errors else None),
                            )
                            write_json_report(out_path, report)
                            log_summary_line(tag, pol, seed, q, compact)
                            pending_q.pop(0)
                        except Exception as exc:
                            failures += 1
                            tb = traceback.format_exc()
                            print(f"[WAVED-ERROR] tag={tag} policy={pol} seed={seed} qps={q:.2f} exc={exc!r}\n{tb}", flush=True)
                            errors.append(f"q={q}: {type(exc).__name__}: {exc}")
                            report = make_suite_a_report(
                                num_gpus=num_gpus,
                                min_steady_sessions=min_steady_sessions,
                                v2_ov=v2_ov,
                                qps_points=[float(x) for x in qps_points],
                                sessions_by_qps=sessions_by_qps,
                                qps_sweep_results=collected,
                                seed=seed,
                                status_override="exception",
                                error_detail="; ".join(errors),
                            )
                            write_json_report(out_path, report)
                            pending_q.pop(0)
                            batch_failed_mid = True
                            break
            except Exception as exc:
                failures += 1
                tb = traceback.format_exc()
                print(f"[WAVED-ERROR] tag={tag} policy={pol} session_init_or_teardown exc={exc!r}\n{tb}", flush=True)
                errors.append(f"session_error: {type(exc).__name__}: {exc}")
                report = make_suite_a_report(
                    num_gpus=num_gpus,
                    min_steady_sessions=min_steady_sessions,
                    v2_ov=v2_ov,
                    qps_points=[float(x) for x in qps_points],
                    sessions_by_qps=sessions_by_qps,
                    qps_sweep_results=collected,
                    seed=seed,
                    status_override="exception",
                    error_detail="; ".join(errors),
                )
                write_json_report(out_path, report)
                pending_q.clear()
            finally:
                post_policy_cleanup(tmp_tag)
            if not batch_failed_mid:
                break
    return failures


def verify_presets(policies: list[str], num_gpus: int, v2_ov: dict[str, Any]) -> None:
    seen: set[str] = set()
    for p in policies:
        if p in seen:
            continue
        seen.add(p)
        if not is_valid_policy_name(p):
            raise ValueError(f"Invalid policy preset: {p}")
        cfg = EnginePolicyConfig.from_preset(p, num_gpus=num_gpus, **v2_ov)
        print(
            f"[WAVED-PRESET] policy={cfg.policy_name} routing={cfg.routing_mode} "
            f"preempt={cfg.preemption_mode} dit_guard={cfg.enable_dit_slo_preempt_guard} "
            f"vmm={cfg.use_tripool_vmm} kv_vmm_only={cfg.kv_vmm_only} pager={cfg.use_expert_pager} "
            f"cow_loop={cfg.use_module3_cow_loopback} idle_swap={cfg.use_idle_kv_swap} "
            f"k_ar={cfg.slo_scale_k} k_dit={cfg.dit_slo_scale_k} tpot_slo={cfg.ar_tpot_slo_ms}",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=("b1a", "b1b"), required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--min-steady-sessions", type=int, default=80)
    args = ap.parse_args()

    v2_ov = _v2_time_window_policy_overrides(
        warmup_s=DEFAULT_WARMUP_S,
        steady_s=DEFAULT_STEADY_S,
        cooldown_s=DEFAULT_COOLDOWN_S,
    )
    h2h_policies = [
        "morphserve",
        "prism_tetriserve_whole_turn",
        "prism_tetriserve_cow",
        "monolithic_kv_swap",
    ]
    guard_policies = [
        "morphserve",
        "no_dit_slo_guard",
        "prism_tetriserve_whole_turn",
        "prism_tetriserve_wt_guard",
    ]
    all_policies = h2h_policies + (guard_policies if args.job == "b1a" else [])
    verify_presets(all_policies, args.num_gpus, v2_ov)

    raw_main = load_main_mix_suite(args.bench_root)
    burst_deltas, gentd_deltas = _load_dual_traces(args.bench_root)
    runner = BenchmarkRunner(
        model_dir=args.model_dir,
        bench_root=args.bench_root,
        tmp_root_base=local_tmp_base(),
    )

    total_failures = 0
    if args.job == "b1a":
        total_failures += run_3seed_group(
            tag="b1a_q020_3seed",
            runner=runner,
            raw_main=raw_main,
            burst_deltas=burst_deltas,
            gentd_deltas=gentd_deltas,
            out_dir=args.out_root / "b1a_q020_3seed",
            policies=h2h_policies,
            qps=0.20,
            seeds=[2026, 2027, 2028],
            num_gpus=args.num_gpus,
            min_steady_sessions=args.min_steady_sessions,
            v2_ov=v2_ov,
        )
        total_failures += run_guard_ablation_group(
            tag="b1a_guard_ablation",
            runner=runner,
            raw_main=raw_main,
            burst_deltas=burst_deltas,
            gentd_deltas=gentd_deltas,
            out_dir=args.out_root / "b1a_guard_ablation",
            policies=guard_policies,
            qps_points=[0.40, 1.10],
            seed=2026,
            num_gpus=args.num_gpus,
            min_steady_sessions=args.min_steady_sessions,
            v2_ov=v2_ov,
        )
    else:
        total_failures += run_3seed_group(
            tag="b1b_q040_3seed",
            runner=runner,
            raw_main=raw_main,
            burst_deltas=burst_deltas,
            gentd_deltas=gentd_deltas,
            out_dir=args.out_root / "b1b_q040_3seed",
            policies=h2h_policies,
            qps=0.40,
            seeds=[2026, 2027, 2028],
            num_gpus=args.num_gpus,
            min_steady_sessions=args.min_steady_sessions,
            v2_ov=v2_ov,
        )

    print(f"==== [WAVED-{args.job.upper()}] FINISHED total_failures={total_failures} ====", flush=True)
    return 0 if total_failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
