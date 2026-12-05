#!/usr/bin/env python3
"""Programmatic invariant-enforcing audit of Wave D Batch 1 results (KAIROS_BUILD=e1d49e5)."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import statistics
from typing import Any

ROOT = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-waved-e1d49e5")
H2H_POLS = ["morphserve", "prism_tetriserve_whole_turn", "prism_tetriserve_cow", "monolithic_kv_swap"]
GUARD_POLS = ["morphserve", "no_dit_slo_guard", "prism_tetriserve_whole_turn", "prism_tetriserve_wt_guard"]
SEEDS = [2026, 2027, 2028]
EXPECTED_COMMIT = "e1d49e567ae25c1a89493b58d50de3c75333349a"
EXPECTED_SHORT_COMMIT = "e1d49e5"
EXPECTED_IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"

EXPECTED_THINK_TIME = {
    "dist": "lognormal",
    "median_s": 6.0,
    "range_s": [2.0, 25.0],
    "sigma": 0.75,
}

EXPECTED_SLO_COMMON = {
    "ar_tpot_slo_mode": "turn_p95",
    "ar_tpot_slo_ms": 101.4,
    "ar_ttft_modality_normalized": True,
    "ar_ttft_slo_img1024_ms": 5350.0,
    "ar_ttft_slo_img512_ms": 2800.0,
    "ar_ttft_slo_ms": 1500.0,
    "ar_ttft_slo_text_ms": 250.0,
    "cot_dit_decoupled": True,
    "dit_1024_slo_ms": 57219.6,
    "dit_512_slo_ms": 14916.3,
    "gpu_queue_mode": "memory_slack",
    "k_ar": 2.0,
    "k_dit": 3.0,
    "kv_eviction_mode": "swap",
    "primary_granularity": "turn_level",
    "turn_oom_accounting": "planned_turns_denominator",
}

MORPHSERVE_FAMILY = {"morphserve", "no_dit_slo_guard"}

POLICY_PRESET_FLAGS = {
    "morphserve": {"dit_guard": True, "cow_loop": True, "preempt": "layer_chunk", "routing": "dual_path"},
    "no_dit_slo_guard": {"dit_guard": False, "cow_loop": True, "preempt": "layer_chunk", "routing": "dual_path"},
    "prism_tetriserve_whole_turn": {
        "dit_guard": False,
        "cow_loop": False,
        "preempt": "step_preemptive_whole_turn",
        "routing": "sticky_least_loaded",
    },
    "prism_tetriserve_wt_guard": {
        "dit_guard": True,
        "cow_loop": False,
        "preempt": "step_preemptive_whole_turn",
        "routing": "sticky_least_loaded",
    },
    "prism_tetriserve_cow": {
        "dit_guard": True,
        "cow_loop": True,
        "preempt": "step_preemptive_whole_turn",
        "routing": "sticky_least_loaded",
    },
    "monolithic_kv_swap": {
        "dit_guard": False,
        "cow_loop": False,
        "preempt": "non_preemptive",
        "routing": "sticky_least_loaded",
    },
}


def ms(vals: list[float], dec: int = 2) -> str:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.{dec}f} ± {s:.{dec}f}"


def mean_std_dict(vals: list[float], dec: int = 2) -> dict[str, Any]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, dec), "std": round(s, dec), "values": [round(v, dec) for v in vals]}


def workload_signature(r: dict[str, Any]) -> tuple[Any, ...]:
    return (
        r.get("suite_name"),
        int(r.get("total_sessions", -1)),
        int(r.get("steady_state_sessions", -1)),
        float(r.get("steady_window_start_s", -1.0)),
        float(r.get("steady_window_end_s", -1.0)),
        int(r.get("total_planned_turns", -1)),
        int(r.get("steady_planned_turns", -1)),
        int(r.get("steady_sessions_with_ar", -1)),
        int(r.get("steady_sessions_with_dit", -1)),
        tuple((x.get("quadrant"), x.get("phase_label")) for x in (r.get("cdf_outcomes") or [])),
    )


def check_parity(
    path: Path | str,
    r: dict[str, Any],
    top: dict[str, Any],
    *,
    exp_pol: str,
    exp_seed: int,
    exp_q: float,
    exp_tot: int,
    exp_steady: int,
    exp_end: float,
) -> list[str]:
    issues: list[str] = []
    if top.get("schema") != "morphserve.osdi27.m23_suite_a.v3":
        issues.append(f"{path}: schema={top.get('schema')}")
    if top.get("status") != "ok":
        issues.append(f"{path}: top status={top.get('status')}")
    if int(top.get("num_gpus", -1)) != 8 or int(r.get("num_gpus", -1)) != 8:
        issues.append(f"{path}: num_gpus top={top.get('num_gpus')} row={r.get('num_gpus')}")
    if top.get("steady_window_mode") != "time" or r.get("steady_state_window_mode") != "time":
        issues.append(f"{path}: steady_window_mode top={top.get('steady_window_mode')} row={r.get('steady_state_window_mode')}")
    for k, v in (
        ("arrival_duration_s", 240.0),
        ("warmup_s", 60.0),
        ("steady_s", 150.0),
        ("cooldown_s", 30.0),
        ("min_sessions", 40),
        ("min_steady_sessions", 80),
        ("max_sessions_cap", None),
        ("gpu_memory_quota_mib", None),
    ):
        if top.get(k) != v:
            issues.append(f"{path}: top[{k}]={top.get(k)!r} != {v!r}")
    if top.get("think_time_config") != EXPECTED_THINK_TIME:
        issues.append(f"{path}: think_time_config={top.get('think_time_config')} != {EXPECTED_THINK_TIME}")
    if int(top.get("seed", -1)) != exp_seed or int(r.get("seed", -1)) != exp_seed:
        issues.append(f"{path}: seed top={top.get('seed')} row={r.get('seed')} != {exp_seed}")
    if r.get("policy_name") != exp_pol:
        issues.append(f"{path}: policy_name={r.get('policy_name')} != {exp_pol}")
    exp_suite = "main_mix_v2_80" if exp_seed == 2026 else f"main_mix_v2_80_s{exp_seed}"
    if r.get("suite_name") != exp_suite:
        issues.append(f"{path}: suite_name={r.get('suite_name')} != {exp_suite}")
    if int(r.get("error_sessions", -1)) != 0:
        issues.append(f"{path}: error_sessions={r.get('error_sessions')}")
    if int(r.get("rejected_sessions", -1)) != 0 or int(r.get("steady_rejected_sessions", -1)) != 0:
        issues.append(f"{path}: rejected={r.get('rejected_sessions')}/{r.get('steady_rejected_sessions')}")
    if int(r.get("completed_sessions", -1)) + int(r.get("oom_sessions", -1)) != int(r.get("total_sessions", -2)):
        issues.append(
            f"{path}: completed({r.get('completed_sessions')})+oom({r.get('oom_sessions')})!=total({r.get('total_sessions')})"
        )
    if abs(float(r.get("offered_qps", -1.0)) - exp_q) > 1e-6:
        issues.append(f"{path}: offered_qps={r.get('offered_qps')} != {exp_q}")
    if abs(float(r.get("actual_steady_arrival_qps", -1.0)) - exp_q) > 0.02:
        issues.append(f"{path}: actual_steady_arrival_qps={r.get('actual_steady_arrival_qps')} vs {exp_q}")
    if int(r.get("total_sessions", -1)) != exp_tot:
        issues.append(f"{path}: total_sessions={r.get('total_sessions')} != {exp_tot}")
    if int(r.get("steady_state_sessions", -1)) != exp_steady:
        issues.append(f"{path}: steady_state_sessions={r.get('steady_state_sessions')} != {exp_steady}")
    if len(r.get("cdf_outcomes") or []) != exp_tot:
        issues.append(f"{path}: len(cdf_outcomes)={len(r.get('cdf_outcomes') or [])} != {exp_tot}")
    if float(r.get("steady_window_start_s", -1.0)) != 60.0 or float(r.get("steady_window_end_s", -1.0)) != exp_end:
        issues.append(f"{path}: window=[{r.get('steady_window_start_s')},{r.get('steady_window_end_s')}] != [60.0,{exp_end}]")
    if int(r.get("nvml_max_stray_pid_count", 0)) != 0 or float(r.get("nvml_max_stray_used_mib", 0.0)) != 0.0:
        issues.append(f"{path}: stray_gpu pids={r.get('nvml_max_stray_pid_count')} mib={r.get('nvml_max_stray_used_mib')}")

    slo = r.get("slo_config") or {}
    expected_slo = dict(EXPECTED_SLO_COMMON)
    expected_slo["cost_model_mode"] = "atlas_3d" if exp_pol in MORPHSERVE_FAMILY else "legacy_analytical"
    for k, v in expected_slo.items():
        if slo.get(k) != v:
            issues.append(f"{path}: slo_config[{k}]={slo.get(k)!r} != {v!r}")

    sqs = top.get("sustainable_qps_summary") or {}
    if exp_pol not in sqs:
        issues.append(f"{path}: sustainable_qps_summary missing {exp_pol}")
    else:
        curve = sqs[exp_pol].get("slo_attainment_curve") or []
        match = [c for c in curve if abs(float(c.get("offered_qps", -1.0)) - exp_q) < 1e-6]
        if len(match) != 1:
            issues.append(f"{path}: sustainable_qps_summary curve count={len(match)} for q={exp_q}")
        else:
            c = match[0]
            for k in (
                "steady_turn_slo_attainment_pct",
                "joint_slo_attainment_pct",
                "steady_oom_sessions",
                "oom_sessions",
                "active_jct_p95_ms",
                "all_session_active_jct_p95_ms",
                "kv_host_swap_outs",
            ):
                if c.get(k) != r.get(k):
                    issues.append(f"{path}: sustainable_qps_summary[{k}]={c.get(k)} != qps_sweep[{k}]={r.get(k)}")
    return issues


def audit_3seed(
    subdir: str,
    qps: float,
    exp_tot: int,
    exp_steady: int,
    exp_end: float,
    *,
    quiet: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    if not quiet:
        print(f"\n==================== {subdir} (q={qps:.2f}) ====================")
    issues: list[str] = []
    sigs_by_seed: dict[int, dict[str, tuple[Any, ...]]] = {s: {} for s in SEEDS}
    summary_out: dict[str, Any] = {
        "subdir": subdir,
        "offered_qps": qps,
        "total_sessions": exp_tot,
        "steady_state_sessions": exp_steady,
        "steady_window_s": [60.0, exp_end],
        "policies": {},
    }
    for pol in H2H_POLS:
        rows: list[tuple[int, dict[str, Any]]] = []
        for s in SEEDS:
            p = ROOT / subdir / pol / f"seed_{s}" / "m23-suite-a-report.json"
            assert p.is_file(), f"MISSING {p}"
            top = json.loads(p.read_text(encoding="utf-8"))
            assert len(top["qps_sweep"]) == 1, f"{p}: len(qps_sweep)={len(top['qps_sweep'])}"
            r = top["qps_sweep"][0]
            issues.extend(
                check_parity(
                    p.relative_to(ROOT),
                    r,
                    top,
                    exp_pol=pol,
                    exp_seed=s,
                    exp_q=qps,
                    exp_tot=exp_tot,
                    exp_steady=exp_steady,
                    exp_end=exp_end,
                )
            )
            sigs_by_seed[s][pol] = workload_signature(r)
            rows.append((s, r))

        def col(k: str) -> list[float]:
            return [float(r[k]) for _, r in rows]

        summary_out["policies"][pol] = {
            "preset_flags": POLICY_PRESET_FLAGS[pol],
            "mean_std": {
                "session_slo_pct": mean_std_dict(col("joint_slo_attainment_pct"), 2),
                "turn_slo_pct": mean_std_dict(col("steady_turn_slo_attainment_pct"), 2),
                "ar_session_slo_pct": mean_std_dict(col("steady_ar_slo_attainment_pct"), 2),
                "ar_turn_slo_pct": mean_std_dict(col("steady_turn_ar_slo_attainment_pct"), 2),
                "dit_session_slo_pct": mean_std_dict(col("steady_dit_slo_attainment_pct"), 2),
                "dit_turn_slo_pct": mean_std_dict(col("steady_turn_dit_slo_attainment_pct"), 2),
                "ar_ttft_p95_ms": mean_std_dict(col("ar_ttft_p95_ms"), 2),
                "ar_ttft_p99_ms": mean_std_dict(col("ar_ttft_p99_ms"), 2),
                "ar_tpot_p95_ms": mean_std_dict(col("ar_tpot_p95_ms"), 2),
                "active_jct_p95_ms": mean_std_dict(col("active_jct_p95_ms"), 2),
                "all_session_active_jct_p95_ms": mean_std_dict(col("all_session_active_jct_p95_ms"), 2),
                "dit_turn_p95_ms": mean_std_dict(col("dit_turn_p95_ms"), 2),
                "kv_host_swap_outs": mean_std_dict(col("kv_host_swap_outs"), 1),
                "kv_host_swap_ins": mean_std_dict(col("kv_host_swap_ins"), 1),
                "steady_oom_sessions": mean_std_dict(col("steady_oom_sessions"), 1),
                "oom_sessions": mean_std_dict(col("oom_sessions"), 1),
                "vmm_super_to_fine_carves": mean_std_dict(col("vmm_super_to_fine_carves"), 1),
                "vmm_fine_to_super_coalesces": mean_std_dict(col("vmm_fine_to_super_coalesces"), 1),
                "wall_seconds": mean_std_dict(col("wall_seconds"), 2),
                "peak_nvml_used_mib": mean_std_dict(col("peak_nvml_used_mib"), 1),
            },
            "per_seed": {
                str(s): {
                    "suite_name": r["suite_name"],
                    "steady_planned_turns": r["steady_planned_turns"],
                    "session_slo_pct": r["joint_slo_attainment_pct"],
                    "turn_slo_pct": r["steady_turn_slo_attainment_pct"],
                    "ar_session_slo_pct": r["steady_ar_slo_attainment_pct"],
                    "ar_turn_slo_pct": r["steady_turn_ar_slo_attainment_pct"],
                    "dit_session_slo_pct": r["steady_dit_slo_attainment_pct"],
                    "dit_turn_slo_pct": r["steady_turn_dit_slo_attainment_pct"],
                    "ar_ttft_p95_ms": r["ar_ttft_p95_ms"],
                    "ar_ttft_p99_ms": r["ar_ttft_p99_ms"],
                    "ar_tpot_p95_ms": r["ar_tpot_p95_ms"],
                    "active_jct_p95_ms": r["active_jct_p95_ms"],
                    "all_session_active_jct_p95_ms": r["all_session_active_jct_p95_ms"],
                    "steady_state_survival_pct": r["steady_state_survival_pct"],
                    "kv_host_swap_outs": r["kv_host_swap_outs"],
                    "kv_host_swap_ins": r["kv_host_swap_ins"],
                    "steady_oom_sessions": r["steady_oom_sessions"],
                    "oom_sessions": r["oom_sessions"],
                    "vmm_super_to_fine_carves": r["vmm_super_to_fine_carves"],
                    "vmm_fine_to_super_coalesces": r["vmm_fine_to_super_coalesces"],
                    "wall_seconds": r["wall_seconds"],
                    "peak_nvml_used_mib": r["peak_nvml_used_mib"],
                }
                for s, r in rows
            },
        }
        if not quiet:
            print(f"\n--- Policy: {pol} (dit_guard={POLICY_PRESET_FLAGS[pol]['dit_guard']}, cow_loop={POLICY_PRESET_FLAGS[pol]['cow_loop']}) ---")
            print(
                f"  MEAN±STD: sess_slo={ms(col('joint_slo_attainment_pct'))}% | "
                f"turn_slo={ms(col('steady_turn_slo_attainment_pct'))}% | "
                f"ar_sess={ms(col('steady_ar_slo_attainment_pct'))}% | "
                f"ar_turn={ms(col('steady_turn_ar_slo_attainment_pct'))}% | "
                f"dit_sess={ms(col('steady_dit_slo_attainment_pct'))}% | "
                f"dit_turn={ms(col('steady_turn_dit_slo_attainment_pct'))}%"
            )
            print(
                f"  LAT/MEM:  ttft_p95={ms(col('ar_ttft_p95_ms'))}ms | "
                f"ttft_p99={ms(col('ar_ttft_p99_ms'))}ms | "
                f"tpot_p95={ms(col('ar_tpot_p95_ms'))}ms | "
                f"jct_p95={ms(col('active_jct_p95_ms'))}ms | "
                f"all_jct_p95={ms(col('all_session_active_jct_p95_ms'))}ms"
            )
            print(
                f"  SYS/OPS:  swaps_out={ms(col('kv_host_swap_outs'), 1)} | "
                f"oom={ms(col('steady_oom_sessions'), 1)}/{ms(col('oom_sessions'), 1)} | "
                f"carves={ms(col('vmm_super_to_fine_carves'), 1)} | "
                f"coalesces={ms(col('vmm_fine_to_super_coalesces'), 1)} | "
                f"wall={ms(col('wall_seconds'))}s | nvml_pk={ms(col('peak_nvml_used_mib'), 1)}MiB"
            )
            for s, r in rows:
                print(
                    f"    seed={s} ({r.get('suite_name')}): sess={r['joint_slo_attainment_pct']}% "
                    f"turn={r['steady_turn_slo_attainment_pct']}% "
                    f"ar={r['steady_ar_slo_attainment_pct']}%/{r['steady_turn_ar_slo_attainment_pct']}% "
                    f"dit={r['steady_dit_slo_attainment_pct']}%/{r['steady_turn_dit_slo_attainment_pct']}% "
                    f"ttft95={r['ar_ttft_p95_ms']} ttft99={r['ar_ttft_p99_ms']} "
                    f"tpot95={r['ar_tpot_p95_ms']} jct95={r['active_jct_p95_ms']} "
                    f"swaps={r['kv_host_swap_outs']} oom={r['steady_oom_sessions']}/{r['oom_sessions']} "
                    f"carves={r['vmm_super_to_fine_carves']} coal={r['vmm_fine_to_super_coalesces']} "
                    f"wall={r['wall_seconds']}s"
                )

    for s in SEEDS:
        ref = sigs_by_seed[s][H2H_POLS[0]]
        for pol in H2H_POLS[1:]:
            if sigs_by_seed[s][pol] != ref:
                issues.append(f"{subdir} seed={s}: workload mismatch between {H2H_POLS[0]} and {pol}")
    return issues, summary_out


def audit_guard(*, quiet: bool = False) -> tuple[list[str], dict[str, Any]]:
    if not quiet:
        print("\n==================== b1a_guard_ablation (2x2, seed=2026) ====================")
    issues: list[str] = []
    out: dict[str, Any] = {"subdir": "b1a_guard_ablation", "seed": 2026, "qps_points": {}}
    for q, exp_tot, exp_steady, exp_end in ((0.40, 116, 80, 260.0), (1.10, 264, 165, 210.0)):
        if not quiet:
            print(f"\n--- q = {q:.2f} ---")
        q_key = f"{q:.2f}"
        out["qps_points"][q_key] = {}
        sigs: dict[str, tuple[Any, ...]] = {}
        for pol in GUARD_POLS:
            p = ROOT / "b1a_guard_ablation" / pol / "m23-suite-a-report.json"
            assert p.is_file(), f"MISSING {p}"
            top = json.loads(p.read_text(encoding="utf-8"))
            assert len(top["qps_sweep"]) == 2, f"{p}: len(qps_sweep)={len(top['qps_sweep'])}"
            r = next(x for x in top["qps_sweep"] if abs(float(x["offered_qps"]) - q) < 1e-6)
            issues.extend(
                check_parity(
                    p.relative_to(ROOT),
                    r,
                    top,
                    exp_pol=pol,
                    exp_seed=2026,
                    exp_q=q,
                    exp_tot=exp_tot,
                    exp_steady=exp_steady,
                    exp_end=exp_end,
                )
            )
            sigs[pol] = workload_signature(r)
            out["qps_points"][q_key][pol] = {
                "dit_guard": POLICY_PRESET_FLAGS[pol]["dit_guard"],
                "session_slo_pct": r["joint_slo_attainment_pct"],
                "turn_slo_pct": r["steady_turn_slo_attainment_pct"],
                "ar_session_slo_pct": r["steady_ar_slo_attainment_pct"],
                "ar_turn_slo_pct": r["steady_turn_ar_slo_attainment_pct"],
                "dit_session_slo_pct": r["steady_dit_slo_attainment_pct"],
                "dit_turn_slo_pct": r["steady_turn_dit_slo_attainment_pct"],
                "ar_ttft_p95_ms": r["ar_ttft_p95_ms"],
                "ar_ttft_p99_ms": r["ar_ttft_p99_ms"],
                "ar_tpot_p95_ms": r["ar_tpot_p95_ms"],
                "active_jct_p95_ms": r["active_jct_p95_ms"],
                "all_session_active_jct_p95_ms": r["all_session_active_jct_p95_ms"],
                "steady_state_survival_pct": r["steady_state_survival_pct"],
                "kv_host_swap_outs": r["kv_host_swap_outs"],
                "kv_host_swap_ins": r["kv_host_swap_ins"],
                "steady_oom_sessions": r["steady_oom_sessions"],
                "oom_sessions": r["oom_sessions"],
                "vmm_super_to_fine_carves": r["vmm_super_to_fine_carves"],
                "vmm_fine_to_super_coalesces": r["vmm_fine_to_super_coalesces"],
                "wall_seconds": r["wall_seconds"],
                "peak_nvml_used_mib": r["peak_nvml_used_mib"],
            }
            if not quiet:
                jct_note = (
                    f"{r['active_jct_p95_ms']:9.2f} (all={r['all_session_active_jct_p95_ms']:9.2f})"
                    if r["active_jct_p95_ms"] != r["all_session_active_jct_p95_ms"]
                    else f"{r['active_jct_p95_ms']:9.2f}"
                )
                print(
                    f"  {pol:28s} | guard={'ON ' if POLICY_PRESET_FLAGS[pol]['dit_guard'] else 'OFF'} | "
                    f"sess={r['joint_slo_attainment_pct']:5.1f}% | turn={r['steady_turn_slo_attainment_pct']:5.1f}% | "
                    f"ar={r['steady_ar_slo_attainment_pct']:5.1f}%/{r['steady_turn_ar_slo_attainment_pct']:5.1f}% | "
                    f"dit={r['steady_dit_slo_attainment_pct']:5.1f}%/{r['steady_turn_dit_slo_attainment_pct']:5.1f}% | "
                    f"ttft95={r['ar_ttft_p95_ms']:8.2f} ttft99={r['ar_ttft_p99_ms']:8.2f} | "
                    f"tpot95={r['ar_tpot_p95_ms']:6.2f} | jct95={jct_note} | "
                    f"swaps={r['kv_host_swap_outs']:5d} | oom={r['steady_oom_sessions']}/{r['oom_sessions']} "
                    f"(surv={r['steady_state_survival_pct']:.1f}%) | carves={r['vmm_super_to_fine_carves']:2d} | "
                    f"coal={r['vmm_fine_to_super_coalesces']} | wall={r['wall_seconds']:7.2f}s"
                )
        ref = sigs[GUARD_POLS[0]]
        for pol in GUARD_POLS[1:]:
            if sigs[pol] != ref:
                issues.append(f"b1a_guard_ablation q={q}: workload mismatch between {GUARD_POLS[0]} and {pol}")
    return issues, out


def audit_provenance_and_logs(*, quiet: bool = False) -> tuple[list[str], dict[str, Any]]:
    if not quiet:
        print("\n==================== PROVENANCE & LOG AUDIT ====================")
    issues: list[str] = []
    prov_out: dict[str, Any] = {"directories": {}, "logs": {}}

    uuids_by_dir: dict[str, list[str]] = {}
    for d in ("b1a_q020_3seed", "b1a_guard_ablation", "b1b_q040_3seed", "waved_b1a_e1d49e5", "waved_b1b_e1d49e5"):
        b = json.loads((ROOT / d / "BUILD_INFO.json").read_text(encoding="utf-8"))
        rf = json.loads((ROOT / d / "runtime-facts.json").read_text(encoding="utf-8"))
        if b.get("short_commit") != EXPECTED_SHORT_COMMIT or b.get("commit") != EXPECTED_COMMIT:
            issues.append(f"{d}/BUILD_INFO.json: commit mismatch {b.get('short_commit')}/{b.get('commit')}")
        uuids = [ln.split(",")[1].strip() for ln in rf.get("nvidia_smi", [])]
        if len(uuids) != 8:
            issues.append(f"{d}/runtime-facts.json: expected 8 GPUs, got {len(uuids)}")
        uuids_by_dir[d] = uuids
        node = None
        kprov_path = ROOT / d / "kairos-job-provenance.json"
        if kprov_path.is_file():
            kp = json.loads(kprov_path.read_text(encoding="utf-8"))
            node = kp.get("physical_node")
            if kp.get("pod_name") != rf.get("hostname"):
                issues.append(f"{d}/kairos-job-provenance.json: pod_name mismatch")
            if kp.get("gpu_uuids") != uuids:
                issues.append(f"{d}/kairos-job-provenance.json: gpu_uuids mismatch")
            if kp.get("state") != "Succeeded" or int(kp.get("restarts", -1)) != 0:
                issues.append(f"{d}/kairos-job-provenance.json: state={kp.get('state')} restarts={kp.get('restarts')}")
            if kp.get("image") != EXPECTED_IMAGE:
                issues.append(f"{d}/kairos-job-provenance.json: image={kp.get('image')}")
        elif d in ("b1a_q020_3seed", "b1a_guard_ablation", "b1b_q040_3seed"):
            issues.append(f"{d}: missing kairos-job-provenance.json (physical node provenance)")
        prov_out["directories"][d] = {
            "short_commit": b.get("short_commit"),
            "commit": b.get("commit"),
            "built_utc": b.get("built_utc"),
            "pod_hostname": rf.get("hostname"),
            "physical_node": node,
            "gpu_count": len(uuids),
            "gpu_uuids": uuids,
        }
        if not quiet:
            print(
                f"  {d:20s}: commit={b['short_commit']} node={node or 'n/a':5s} "
                f"host={rf.get('hostname')} gpus={len(uuids)} gpu0={uuids[0] if uuids else ''}"
            )

    if uuids_by_dir["b1a_q020_3seed"] != uuids_by_dir["b1a_guard_ablation"]:
        issues.append("b1a_q020_3seed and b1a_guard_ablation GPU UUIDs differ (not same node!)")
    if uuids_by_dir["b1a_q020_3seed"] != uuids_by_dir["waved_b1a_e1d49e5"]:
        issues.append("b1a_q020_3seed and waved_b1a_e1d49e5 GPU UUIDs differ")
    if uuids_by_dir["b1b_q040_3seed"] != uuids_by_dir["waved_b1b_e1d49e5"]:
        issues.append("b1b_q040_3seed and waved_b1b_e1d49e5 GPU UUIDs differ")
    if set(uuids_by_dir["b1a_q020_3seed"]) & set(uuids_by_dir["b1b_q040_3seed"]):
        issues.append("Job 1A and Job 1B GPU UUIDs overlap!")

    log_expectations = [
        ("waved_b1a_e1d49e5/run_waved_b1a.log", 20, 8),
        ("waved_b1b_e1d49e5/run_waved_b1b.log", 12, 4),
    ]
    for log_rel, exp_summaries, exp_cleanups in log_expectations:
        raw = (ROOT / log_rel).read_bytes().decode("utf-8", errors="replace")
        # True `\n`-delimited lines (matches `wc -l`, avoids universal-newline `\r` tqdm splitting)
        lines = raw.split("\n")
        if lines and lines[-1] == "":
            lines = lines[:-1]
        oom_lines = [ln for ln in lines if "memory allocation failed with OOM" in ln]
        tb_lines = [ln for ln in lines if "Traceback" in ln or "[WAVED-ERROR]" in ln]
        err_lines = [
            ln
            for ln in lines
            if re.search(r"\b(ERROR|RuntimeError|AssertionError|FATAL|CRITICAL)\b", ln)
            and "error_sessions" not in ln
        ]
        summaries = [ln for ln in lines if "[WAVED-SUMMARY]" in ln]
        cleanups = [ln for ln in lines if "[WAVED-GPU-CLEAN]" in ln]
        bad_cleanups: list[str] = []
        for cl in cleanups:
            mibs = [int(m) for m in re.findall(r"(\d+)\s+MiB", cl)]
            if len(mibs) != 8 or any(m > 64 for m in mibs):
                bad_cleanups.append(cl)
        finished_ok = any("FINISHED total_failures=0" in ln for ln in lines)
        rc_ok = any("ALL DONE rc=0" in ln for ln in lines)

        if tb_lines:
            issues.append(f"{log_rel}: {len(tb_lines)} traceback/WAVED-ERROR lines")
        if err_lines:
            issues.append(f"{log_rel}: {len(err_lines)} ERROR/RuntimeError/FATAL lines")
        if len(summaries) != exp_summaries:
            issues.append(f"{log_rel}: expected {exp_summaries} [WAVED-SUMMARY] lines, got {len(summaries)}")
        if len(cleanups) != exp_cleanups:
            issues.append(f"{log_rel}: expected {exp_cleanups} [WAVED-GPU-CLEAN] lines, got {len(cleanups)}")
        if bad_cleanups:
            issues.append(f"{log_rel}: {len(bad_cleanups)} GPU cleanup lines exceeded 64 MiB idle")
        if not finished_ok or not rc_ok:
            issues.append(f"{log_rel}: finished_ok={finished_ok} rc_ok={rc_ok}")

        prov_out["logs"][log_rel] = {
            "newline_lines": len(lines),
            "summaries": len(summaries),
            "gpu_cleanups": len(cleanups),
            "tracebacks_or_waved_errors": len(tb_lines),
            "errors": len(err_lines),
            "cuda_alloc_oom_warnings": len(oom_lines),
            "finished_zero_failures": finished_ok,
            "all_done_rc0": rc_ok,
        }
        if not quiet:
            print(
                f"  LOG {log_rel}: lines={len(lines)} summaries={len(summaries)}/{exp_summaries} "
                f"cleanups={len(cleanups)}/{exp_cleanups} tb={len(tb_lines)} err={len(err_lines)} "
                f"oom_warns={len(oom_lines)} rc0={rc_ok}"
            )
    return issues, prov_out


def run_self_test() -> None:
    """Inject synthetic faults in-memory to prove check_parity & workload_signature catch real defects."""
    sample_path = ROOT / "b1b_q040_3seed/morphserve/seed_2026/m23-suite-a-report.json"
    top = json.loads(sample_path.read_text(encoding="utf-8"))
    r = top["qps_sweep"][0]
    base_issues = check_parity(
        "clean", r, top, exp_pol="morphserve", exp_seed=2026, exp_q=0.40, exp_tot=116, exp_steady=80, exp_end=260.0
    )
    assert not base_issues, f"unexpected baseline issues: {base_issues}"

    # 1. Wrong policy_name
    t1, r1 = deepcopy(top), deepcopy(r)
    r1["policy_name"] = "prism_tetriserve_cow"
    assert check_parity("bad_pol", r1, t1, exp_pol="morphserve", exp_seed=2026, exp_q=0.40, exp_tot=116, exp_steady=80, exp_end=260.0)

    # 2. Wrong think_time_config
    t2, r2 = deepcopy(top), deepcopy(r)
    t2["think_time_config"]["median_s"] = 5.0
    assert check_parity("bad_think", r2, t2, exp_pol="morphserve", exp_seed=2026, exp_q=0.40, exp_tot=116, exp_steady=80, exp_end=260.0)

    # 3. Corrupted sustainable_qps_summary
    t3, r3 = deepcopy(top), deepcopy(r)
    t3["sustainable_qps_summary"]["morphserve"]["slo_attainment_curve"][0]["all_session_active_jct_p95_ms"] += 1.0
    assert check_parity("bad_sqs", r3, t3, exp_pol="morphserve", exp_seed=2026, exp_q=0.40, exp_tot=116, exp_steady=80, exp_end=260.0)

    # 4. Wrong cost_model_mode in slo_config
    t4, r4 = deepcopy(top), deepcopy(r)
    r4["slo_config"]["cost_model_mode"] = "legacy_analytical"
    assert check_parity("bad_cost", r4, t4, exp_pol="morphserve", exp_seed=2026, exp_q=0.40, exp_tot=116, exp_steady=80, exp_end=260.0)

    # 5. Workload signature mutation
    r5 = deepcopy(r)
    r5["steady_planned_turns"] += 1
    assert workload_signature(r5) != workload_signature(r)

    print("SELF-TEST PASSED: all 5 injected fault classes detected!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-summary", type=Path, default=ROOT / "waved_b1_audit_summary.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()

    issues: list[str] = []
    iss_q020, sum_q020 = audit_3seed("b1a_q020_3seed", 0.20, 98, 80, 460.0)
    iss_q040, sum_q040 = audit_3seed("b1b_q040_3seed", 0.40, 116, 80, 260.0)
    iss_guard, sum_guard = audit_guard()
    iss_prov, sum_prov = audit_provenance_and_logs()
    issues.extend(iss_q020 + iss_q040 + iss_guard + iss_prov)

    summary_payload = {
        "schema": "morphserve.waved.batch1_audit_summary.v1",
        "build_short_commit": EXPECTED_SHORT_COMMIT,
        "build_commit": EXPECTED_COMMIT,
        "image": EXPECTED_IMAGE,
        "b1a_q020_3seed": sum_q020,
        "b1b_q040_3seed": sum_q040,
        "b1a_guard_ablation": sum_guard,
        "provenance_and_logs": sum_prov,
        "parity_issues": issues,
        "status": "ok" if not issues else "failed",
    }
    if args.write_summary is not None:
        args.write_summary.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote audit summary: {args.write_summary}")

    print(f"\n==================== PARITY ISSUES ({len(issues)}) ====================")
    for iss in issues:
        print("  ISSUE:", iss)
    if issues:
        raise SystemExit(1)
    print("ALL 28 REPORTS + 5 PROVENANCE DIRS + 2 LOGS PASSED STRICT AUDIT!")


if __name__ == "__main__":
    main()
