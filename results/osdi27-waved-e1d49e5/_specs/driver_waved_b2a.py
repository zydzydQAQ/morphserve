#!/usr/bin/env python3
"""Wave D Batch 2A controlled same-node benchmark driver (Fig. 7a & Fig. 7b: 360s Online Phase-Shift q=0.80 x6 policies)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import socket
import subprocess
import time
import traceback
from typing import Any

from morphserve.bench.harness import (
    BenchmarkRunner,
    compute_phase_breakdown,
    local_tmp_base,
    write_json_report,
)
from morphserve.bench.interleaved_bench import WorkloadSuite
from morphserve.bench.run_phase2_bagel_main import (
    _load_dual_traces,
    _load_or_build_phase_shift_suite,
    _v2_time_window_policy_overrides,
)
from morphserve.engine.config import EnginePolicyConfig, is_valid_policy_name
from morphserve.telemetry import percentile as _pct

FIG7_POLICIES: tuple[str, ...] = (
    "morphserve",
    "prism_tetriserve_whole_turn",
    "prism_tetriserve_cow",
    "static_2u6g_kvswap",
    "static_4u4g_kvswap",
    "static_6u2g_kvswap",
)

PHASE_ORDER: tuple[str, ...] = ("ar80_dit20", "ar20_dit80", "ar50_dit50")


def check_shared_storage(shared_root: str = "/shared", max_used_gib: int = 815, max_pct: int = 85) -> tuple[int, int]:
    out = subprocess.check_output(["df", "-BG", shared_root], text=True).splitlines()[-1].split()
    used = int(out[2].rstrip("G"))
    pct = int(out[4].rstrip("%"))
    if used > max_used_gib or pct >= max_pct:
        raise RuntimeError(
            f"shared storage stop line reached on {shared_root}: used={used}G pct={pct}% "
            f"(limit <= {max_used_gib}G and < {max_pct}%)"
        )
    return used, pct


def failure_aware_quantile(survivors: list[float], total_units: int, q_pct: float) -> float | None:
    """Exact parity with C++ ReportAggregator::failure_aware_quantile."""
    if total_units <= 0 or not survivors:
        return None
    surv_frac = float(len(survivors)) / float(total_units)
    q_frac = float(q_pct) / 100.0
    if q_frac > surv_frac + 1e-9:
        return None
    return _pct(survivors, min(100.0, (q_frac / max(1e-9, surv_frac)) * 100.0))


def enrich_per_phase_metrics(
    per_phase: dict[str, dict[str, Any]],
    sessions: list[dict[str, Any]],
    phase_suite: WorkloadSuite,
    policy: EnginePolicyConfig,
    steady_window_start_s: float,
) -> dict[str, dict[str, Any]]:
    """Preserve all canonical `compute_phase_breakdown` keys and add OOM-aware & warmup-free steady per-phase stats."""
    phase_by_sid = {s.session_id: (s.phase_label or "unlabeled") for s in phase_suite.sessions}
    arr_by_sid = {s.session_id: float(s.arrival_offset_s) for s in phase_suite.sessions}

    steady_sessions = [
        r
        for r in sessions
        if float(r.get("arrival_offset_s", arr_by_sid.get(str(r.get("session_id", "")), 0.0)))
        >= float(steady_window_start_s) - 1e-9
    ]
    steady_breakdown = compute_phase_breakdown(
        steady_sessions,
        suite_sessions=[
            s for s in phase_suite.sessions if float(s.arrival_offset_s) >= float(steady_window_start_s) - 1e-9
        ],
        policy=policy,
    )

    by_ph: dict[str, list[dict[str, Any]]] = {}
    st_by_ph: dict[str, list[dict[str, Any]]] = {}
    for r in sessions:
        sid = str(r.get("session_id", ""))
        pl = str(r.get("phase_label") or phase_by_sid.get(sid, "unlabeled"))
        by_ph.setdefault(pl, []).append(r)
        arr = float(r.get("arrival_offset_s", arr_by_sid.get(sid, 0.0)))
        if arr >= float(steady_window_start_s) - 1e-9:
            st_by_ph.setdefault(pl, []).append(r)

    enriched: dict[str, dict[str, Any]] = {}
    for pl, base in per_phase.items():
        entry = dict(base)
        rows = by_ph.get(pl, [])
        ok_rows = [r for r in rows if r.get("status") == "ok"]
        act_jcts = [float(r.get("active_jct_ms", r.get("e2e_ms", 0.0))) for r in ok_rows]
        e2es = [float(r.get("e2e_ms", 0.0)) for r in ok_rows]
        entry["all_session_active_jct_p95_ms"] = failure_aware_quantile(act_jcts, len(rows), 95.0)
        entry["all_session_e2e_p95_ms"] = failure_aware_quantile(e2es, len(rows), 95.0)

        st_rows = st_by_ph.get(pl, [])
        st_ok = [r for r in st_rows if r.get("status") == "ok"]
        st_act_jcts = [float(r.get("active_jct_ms", r.get("e2e_ms", 0.0))) for r in st_ok]
        st_sub = steady_breakdown.get(pl, {})
        st_denom = max(1, len(st_rows))
        entry["steady_sessions"] = len(st_rows)
        entry["steady_completed_sessions"] = len(st_ok)
        entry["steady_oom_sessions"] = sum(1 for r in st_rows if r.get("status") == "oom")
        entry["steady_survival_pct"] = round(100.0 * len(st_ok) / st_denom, 1)
        entry["steady_turn_slo_attainment_pct"] = st_sub.get("turn_slo_attainment_pct")
        entry["steady_joint_slo_attainment_pct"] = round(
            100.0 * sum(1 for r in st_ok if r.get("joint_slo_met")) / st_denom, 1
        )
        entry["steady_ar_slo_attainment_pct"] = round(
            100.0 * sum(1 for r in st_ok if r.get("ar_slo_met")) / st_denom, 1
        )
        entry["steady_dit_slo_attainment_pct"] = round(
            100.0 * sum(1 for r in st_ok if r.get("dit_slo_met")) / st_denom, 1
        )
        entry["steady_active_jct_p95_ms"] = _pct(st_act_jcts, 95.0)
        entry["steady_all_session_active_jct_p95_ms"] = failure_aware_quantile(st_act_jcts, len(st_rows), 95.0)
        entry["steady_ar_ttft_p95_ms"] = st_sub.get("ar_ttft_p95_ms")
        entry["steady_ar_tpot_p95_ms"] = st_sub.get("ar_tpot_p95_ms")
        entry["steady_dit_turn_p95_ms"] = st_sub.get("dit_turn_p95_ms")
        enriched[pl] = entry
    return enriched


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
        print(f"[WAVED-B2A-GPU-CLEAN] after {tmp_tag}: " + " | ".join(line.strip() for line in mem.splitlines()), flush=True)
    except Exception as exc:
        print(f"[WAVED-B2A-GPU-CLEAN] nvidia-smi check failed: {exc}", flush=True)


def make_suite_b_report(
    *,
    num_gpus: int,
    phase_suite: WorkloadSuite,
    policies: list[str],
    results: list[dict[str, Any]],
    status_override: str | None = None,
    error_detail: str | None = None,
) -> dict[str, Any]:
    if status_override is not None:
        status = status_override
    else:
        status = (
            "ok"
            if (results and all(int(r.get("error_sessions", 1)) == 0 for r in results))
            else "check_failed"
        )
    rep: dict[str, Any] = {
        "schema": "morphserve.osdi27.m23_suite_b.v3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "num_gpus": int(num_gpus),
        "phase_shift_360s": {
            "suite_name": phase_suite.name,
            "offered_qps": float(phase_suite.base_qps),
            "arrival_duration_s": float(phase_suite.arrival_duration_s),
            "warmup_s": float(phase_suite.warmup_s),
            "steady_s": float(phase_suite.steady_s),
            "cooldown_s": float(getattr(phase_suite, "cooldown_s", 0.0)),
            "num_sessions": len(phase_suite.sessions),
            "phase_schedule": list(phase_suite.phase_schedule),
            "policies": list(policies),
            "results": results,
        },
        "include_static_skews": False,
        "skew_qps": float(phase_suite.base_qps),
        "skew_sessions_per_point": 0,
        "skew_sweep": [],
        "skip_accuracy": True,
        "lossless_parity": None,
        "two_tier_accuracy": None,
        "status": status,
    }
    if error_detail is not None:
        rep["error"] = error_detail
    return rep


def log_policy_summary(pol: str, c: dict[str, Any]) -> None:
    print(
        f"[WAVED-B2A-SUMMARY] policy={pol} n={c.get('total_sessions')} steady_n={c.get('steady_state_sessions')} "
        f"qps={c.get('offered_qps')} sess_slo={c.get('joint_slo_attainment_pct')}% "
        f"turn_slo={c.get('steady_turn_slo_attainment_pct')}% "
        f"ar_slo={c.get('steady_ar_slo_attainment_pct')}%/{c.get('steady_turn_ar_slo_attainment_pct')}% "
        f"dit_slo={c.get('steady_dit_slo_attainment_pct')}%/{c.get('steady_turn_dit_slo_attainment_pct')}% "
        f"ttft_p95={c.get('ar_ttft_p95_ms')}ms tpot_p95={c.get('ar_tpot_p95_ms')}ms "
        f"dit_p95={c.get('dit_turn_p95_ms')}ms jct_p95={c.get('active_jct_p95_ms')}ms "
        f"all_jct_p95={c.get('all_session_active_jct_p95_ms')}ms "
        f"surv={c.get('steady_state_survival_pct')}%/{c.get('survival_rate_pct')}% "
        f"oom={c.get('steady_oom_sessions')}/{c.get('oom_sessions')} err={c.get('error_sessions')} "
        f"swaps={c.get('kv_host_swap_outs')} ships={c.get('path_a_ships')} "
        f"local_hot={c.get('path_b_local_hot')} morphs={c.get('path_b_morphs')} "
        f"coalesces={c.get('vmm_fine_to_super_coalesces')} shmem_gib={c.get('host_shmem_delta_gib')} "
        f"wall_s={c.get('wall_seconds')}",
        flush=True,
    )
    pp = c.get("per_phase") or {}
    for ph in PHASE_ORDER:
        if ph not in pp:
            continue
        pr = pp[ph]
        print(
            f"[WAVED-B2A-PHASE] policy={pol} phase={ph} n={pr.get('total_sessions')}(st={pr.get('steady_sessions')}) "
            f"st_sess_slo={pr.get('steady_joint_slo_attainment_pct')}% raw_sess_slo={pr.get('joint_slo_attainment_pct')}% "
            f"turn_slo={pr.get('turn_slo_attainment_pct')}%(st={pr.get('steady_turn_slo_attainment_pct')}%) "
            f"ar_slo={pr.get('ar_slo_attainment_pct')}% dit_slo={pr.get('dit_slo_attainment_pct')}% "
            f"ttft_p95={pr.get('ar_ttft_p95_ms')}ms tpot_p95={pr.get('ar_tpot_p95_ms')}ms "
            f"dit_p95={pr.get('dit_turn_p95_ms')}ms jct_p95={pr.get('active_jct_p95_ms')}ms "
            f"all_jct_p95={pr.get('all_session_active_jct_p95_ms')}ms "
            f"oom={pr.get('steady_oom_sessions')}/{pr.get('oom_sessions')} surv={pr.get('survival_rate_pct')}%",
            flush=True,
        )


def verify_all_presets(num_gpus: int, phase_ov: dict[str, Any]) -> None:
    for pol in FIG7_POLICIES:
        if not is_valid_policy_name(pol):
            raise ValueError(f"Invalid policy preset: {pol}")
        cfg = EnginePolicyConfig.from_preset(pol, num_gpus=num_gpus, **phase_ov)
        print(
            f"[WAVED-B2A-PRESET] policy={cfg.policy_name} routing={cfg.routing_mode} "
            f"und={cfg.static_und_ranks} gen={cfg.static_gen_ranks} "
            f"ws={cfg.enable_work_stealing} pacer={cfg.use_h2d_pacer} numa={cfg.use_shared_numa_mirror} "
            f"preempt={cfg.preemption_mode} guard={cfg.enable_dit_slo_preempt_guard} "
            f"vmm={cfg.use_tripool_vmm} kv_vmm_only={cfg.kv_vmm_only} pager={cfg.use_expert_pager} "
            f"cow_loop={cfg.use_module3_cow_loopback} idle_swap={cfg.use_idle_kv_swap} "
            f"win=({cfg.warmup_window_s},{cfg.steady_window_s},{cfg.cooldown_s})",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--phase-shift-qps", type=float, default=0.80)
    ap.add_argument("--phase-duration-s", type=float, default=120.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    burst_deltas, gentd_deltas = _load_dual_traces(args.bench_root)
    phase_suite = _load_or_build_phase_shift_suite(
        args.bench_root,
        burst_deltas,
        gentd_deltas,
        target_qps=float(args.phase_shift_qps),
        phase_duration_s=float(args.phase_duration_s),
    )
    print(
        f"[WAVED-B2A-SUITE] name={phase_suite.name} qps={phase_suite.base_qps} "
        f"n={len(phase_suite.sessions)} warmup={phase_suite.warmup_s} "
        f"steady={phase_suite.steady_s} cooldown={getattr(phase_suite, 'cooldown_s', 0.0)} "
        f"span={phase_suite.arrival_duration_s} "
        f"phases={[p.get('phase_label') for p in phase_suite.phase_schedule]}",
        flush=True,
    )
    if len(phase_suite.sessions) != 288 or abs(float(phase_suite.base_qps) - 0.80) > 1e-6:
        raise RuntimeError(
            f"Unexpected phase_shift_360s suite: n={len(phase_suite.sessions)} qps={phase_suite.base_qps}"
        )

    phase_ov = _v2_time_window_policy_overrides(
        warmup_s=float(phase_suite.warmup_s),
        steady_s=float(phase_suite.steady_s),
        cooldown_s=float(getattr(phase_suite, "cooldown_s", 0.0)),
    )
    verify_all_presets(args.num_gpus, phase_ov)

    runner = BenchmarkRunner(
        model_dir=args.model_dir,
        bench_root=args.bench_root,
        tmp_root_base=local_tmp_base(),
    )

    all_results: list[dict[str, Any]] = []
    completed_policies: list[str] = []
    failures = 0

    for idx, pol in enumerate(FIG7_POLICIES, 1):
        used, pct = check_shared_storage()
        print(
            f"==== [WAVED-B2A {idx}/{len(FIG7_POLICIES)}] START policy={pol} "
            f"suite=phase_shift_360s qps={phase_suite.base_qps:.2f} /shared={used}G({pct}%) ====",
            flush=True,
        )
        per_pol_out = args.out_dir / pol / "m23-suite-b-report.json"
        tmp_tag = f"ms_waved_b2a_ps_{pol}"
        try:
            cfg = EnginePolicyConfig.from_preset(pol, num_gpus=args.num_gpus, **phase_ov)
            with runner.session(cfg, tmp_tag=tmp_tag) as sess:
                rep, compact = sess.run_compact(
                    phase_suite,
                    target_qps=None,
                    max_error_samples=5,
                    include_cdf_outcomes=False,
                    include_failed_sessions=True,
                    attach_init_shmem=True,
                )
            raw_pp = compute_phase_breakdown(rep.sessions, suite_sessions=phase_suite.sessions, policy=cfg)
            sw_start = float(compact.get("steady_window_start_s", phase_suite.warmup_s))
            compact["per_phase"] = enrich_per_phase_metrics(
                raw_pp, list(rep.sessions), phase_suite, cfg, steady_window_start_s=sw_start
            )
            compact["time_series_10s"] = list(rep.time_series_10s)
            compact["seed"] = 2026

            per_pol_report = make_suite_b_report(
                num_gpus=args.num_gpus,
                phase_suite=phase_suite,
                policies=[pol],
                results=[compact],
            )
            write_json_report(per_pol_out, per_pol_report)
            all_results.append(compact)
            completed_policies.append(pol)

            # Atomically refresh merged report after each policy so partial progress is always queryable
            merged_report = make_suite_b_report(
                num_gpus=args.num_gpus,
                phase_suite=phase_suite,
                policies=list(FIG7_POLICIES),
                results=all_results,
            )
            write_json_report(args.out_dir / "m23-suite-b-report.json", merged_report)

            log_policy_summary(pol, compact)
            if int(compact.get("error_sessions", 0)) != 0:
                failures += 1
        except Exception as exc:
            failures += 1
            tb = traceback.format_exc()
            print(f"[WAVED-B2A-ERROR] policy={pol} exc={exc!r}\n{tb}", flush=True)
            err_report = make_suite_b_report(
                num_gpus=args.num_gpus,
                phase_suite=phase_suite,
                policies=[pol],
                results=[],
                status_override="exception",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
            write_json_report(per_pol_out, err_report)
        finally:
            post_policy_cleanup(tmp_tag)

    final_report = make_suite_b_report(
        num_gpus=args.num_gpus,
        phase_suite=phase_suite,
        policies=list(FIG7_POLICIES),
        results=all_results,
        status_override=("ok" if (failures == 0 and len(completed_policies) == len(FIG7_POLICIES)) else "check_failed"),
    )
    write_json_report(args.out_dir / "m23-suite-b-report.json", final_report)
    print(
        f"==== [WAVED-B2A] FINISHED completed={len(completed_policies)}/{len(FIG7_POLICIES)} failures={failures} ====",
        flush=True,
    )
    return 0 if (failures == 0 and len(completed_policies) == len(FIG7_POLICIES)) else 2


if __name__ == "__main__":
    raise SystemExit(main())
