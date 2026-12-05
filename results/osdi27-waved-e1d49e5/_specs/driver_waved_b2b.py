#!/usr/bin/env python3
"""Wave D Batch 2B controlled same-node benchmark driver (35 GiB BAGEL q=0.80 x7 + 40 GB InternVL-U q=1.60 x2)."""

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
    compute_sustainable_qps_summary,
    effective_steady_window_s,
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
    _attach_quota_verification,
    _load_dual_traces,
    _policy_with_optional_bagel_quota,
    _v2_time_window_policy_overrides,
    _window_run_opts,
)
from morphserve.bench.validate_phase2_internvl_u import (
    DEFAULT_INTERNVLU_ARRIVAL_DURATION_S,
    DEFAULT_INTERNVLU_COOLDOWN_S,
    DEFAULT_INTERNVLU_STEADY_S,
    DEFAULT_INTERNVLU_WARMUP_S,
    _build_windowed_internvlu_suite,
    _think_time_overrides,
    build_internvlu_suite,
)
from morphserve.engine.config import EnginePolicyConfig, RunWindowOptions, is_valid_policy_name
from morphserve.engine.workload import build_time_window_suite

BAGEL_35G_POLICIES: tuple[str, ...] = (
    "morphserve",
    "prism_tetriserve_whole_turn",
    "prism_tetriserve_cow",
    "static_nccl_fission_kvswap",
    "no_m2_dualpath",
    "no_pacer_only",
    "no_numa_only",
)
INTERNVLU_40G_POLICIES: tuple[str, ...] = (
    "morphserve",
    "no_m2_dualpath",
)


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
        print(f"[WAVED-B2B-GPU-CLEAN] after {tmp_tag}: " + " | ".join(line.strip() for line in mem.splitlines()), flush=True)
    except Exception as exc:
        print(f"[WAVED-B2B-GPU-CLEAN] nvidia-smi check failed: {exc}", flush=True)


def make_suite_a_report(
    *,
    num_gpus: int,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
    gpu_memory_quota_mib: float | None,
    qps_points: list[float],
    sessions_by_qps: dict[str, int],
    qps_sweep_results: list[dict[str, Any]],
    seed: int = 2026,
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
        "gpu_memory_quota_mib": None if gpu_memory_quota_mib is None else float(gpu_memory_quota_mib),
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


def make_internvlu_report(
    *,
    num_gpus: int,
    bench_root: Path,
    think_ov: dict[str, Any],
    suite_a: WorkloadSuite,
    eff_steady_a_s: float,
    regime_a_results: list[dict[str, Any]],
    status_override: str | None = None,
    error_detail: str | None = None,
) -> dict[str, Any]:
    if status_override is not None:
        status = status_override
    else:
        ok = bool(
            regime_a_results
            and all(
                int(r.get("error_sessions", 1)) == 0
                and int(r.get("oom_sessions", 1)) == 0
                and int(r.get("completed_sessions", -1)) == int(r.get("total_sessions", 0))
                for r in regime_a_results
            )
        )
        status = "ok" if ok else "check_failed"
    rep: dict[str, Any] = {
        "schema": "morphserve.osdi27.m24_internvlu.v5",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "num_gpus": int(num_gpus),
        "constrained_quota_gib": None,
        "steady_window_config": {
            "arrival_duration_s": float(DEFAULT_INTERNVLU_ARRIVAL_DURATION_S),
            "warmup_s": float(DEFAULT_INTERNVLU_WARMUP_S),
            "steady_s": float(DEFAULT_INTERNVLU_STEADY_S),
            "cooldown_s": float(DEFAULT_INTERNVLU_COOLDOWN_S),
            "regime_a_effective_steady_s": float(eff_steady_a_s),
            "regime_b_effective_steady_s": None,
            "regime_a_sessions": len(suite_a.sessions),
            "regime_b_sessions": 0,
        },
        "regime_a_framing": "unconstrained_40gb_routing_ablation",
        "regime_a_morphserve_vs_monolithic_p50_overhead_pct": None,
        "think_time_config": {
            "inter_turn_think_s_range": list(think_ov["inter_turn_think_s_range"]),
            "think_time_dist": think_ov["think_time_dist"],
            "think_time_median_s": think_ov["think_time_median_s"],
            "think_time_sigma": think_ov["think_time_sigma"],
        },
        "bench_root_used": str(bench_root),
        "morphserve_12gib_quota_verified": None,
        "regime_a_morphserve_ok": (status == "ok"),
        "regime_a_40gb_burst": regime_a_results,
        "regime_b_memory_capped": [],
        "lossless_parity": None,
        "status": status,
    }
    if error_detail is not None:
        rep["error"] = error_detail
    return rep


def log_bagel_summary_line(policy: str, qps: float, c: dict[str, Any]) -> None:
    qv = c.get("quota_verification") if isinstance(c.get("quota_verification"), dict) else {}
    print(
        f"[WAVED-B2B-BAGEL35G] policy={policy} qps={qps:.2f} "
        f"sess_slo={c.get('joint_slo_attainment_pct')}% "
        f"turn_slo={c.get('steady_turn_slo_attainment_pct')}% "
        f"ar_slo={c.get('steady_ar_slo_attainment_pct')}%/{c.get('steady_turn_ar_slo_attainment_pct')}% "
        f"dit_slo={c.get('steady_dit_slo_attainment_pct')}%/{c.get('steady_turn_dit_slo_attainment_pct')}% "
        f"ttft_p95={c.get('ar_ttft_p95_ms')}ms tpot_p95={c.get('ar_tpot_p95_ms')}ms "
        f"dit_p95={c.get('dit_turn_p95_ms')}ms jct_p95={c.get('active_jct_p95_ms')}ms "
        f"oom={c.get('steady_oom_sessions')}/{c.get('oom_sessions')} err={c.get('error_sessions')} "
        f"swaps={c.get('kv_host_swap_outs')} ships={c.get('path_a_ships')} morphs={c.get('path_b_morphs')} "
        f"evict_kv={c.get('vmm_expert_evictions_for_kv')} evict_tr={c.get('vmm_expert_evictions_for_transient')} "
        f"reload_layers={c.get('vmm_expert_reload_layers')} h2d_bytes={c.get('vmm_expert_h2d_bytes')} "
        f"carves={c.get('vmm_super_to_fine_carves')} coalesces={c.get('vmm_fine_to_super_coalesces')} "
        f"shmem_gib={c.get('host_shmem_delta_gib')} quota_ok={qv.get('within_quota')} "
        f"nvml_peak={c.get('peak_nvml_used_mib')}MiB wall_s={c.get('wall_seconds')}",
        flush=True,
    )


def log_ivlu_summary_line(policy: str, qps: float, c: dict[str, Any]) -> None:
    print(
        f"[WAVED-B2B-IVLU40G] policy={policy} qps={qps:.2f} "
        f"sess_slo={c.get('joint_slo_attainment_pct')}% "
        f"turn_slo={c.get('steady_turn_slo_attainment_pct')}% "
        f"ar_slo={c.get('steady_ar_slo_attainment_pct')}%/{c.get('steady_turn_ar_slo_attainment_pct')}% "
        f"dit_slo={c.get('steady_dit_slo_attainment_pct')}%/{c.get('steady_turn_dit_slo_attainment_pct')}% "
        f"ttft_p95={c.get('ar_ttft_p95_ms')}ms tpot_p95={c.get('ar_tpot_p95_ms')}ms "
        f"dit_p95={c.get('dit_turn_p95_ms')}ms jct_p95={c.get('active_jct_p95_ms')}ms "
        f"ships={c.get('path_a_ships')} local_hot={c.get('path_b_local_hot')} morphs={c.get('path_b_morphs')} "
        f"yields={c.get('total_yields')} oom={c.get('steady_oom_sessions')}/{c.get('oom_sessions')} "
        f"err={c.get('error_sessions')} wall_s={c.get('wall_seconds')}",
        flush=True,
    )


def verify_all_presets(
    *,
    num_gpus: int,
    v2_ov: dict[str, Any],
    bagel_quota_mib: float,
    vendor_dir: Path,
    think_ov_ivlu: dict[str, Any],
) -> None:
    for pol in BAGEL_35G_POLICIES:
        if not is_valid_policy_name(pol):
            raise ValueError(f"Invalid BAGEL preset: {pol}")
        cfg, budget = _policy_with_optional_bagel_quota(
            pol, num_gpus=num_gpus, base_ov=v2_ov, gpu_memory_quota_mib=bagel_quota_mib
        )
        print(
            f"[WAVED-B2B-PRESET-BAGEL35G] policy={cfg.policy_name} routing={cfg.routing_mode} "
            f"ws={cfg.enable_work_stealing} pacer={cfg.use_h2d_pacer} numa={cfg.use_shared_numa_mirror} "
            f"preempt={cfg.preemption_mode} guard={cfg.enable_dit_slo_preempt_guard} "
            f"vmm={cfg.use_tripool_vmm} kv_vmm_only={cfg.kv_vmm_only} pager={cfg.use_expert_pager} "
            f"cow_loop={cfg.use_module3_cow_loopback} idle_swap={cfg.use_idle_kv_swap} "
            f"super={cfg.super_pool_mib} fine={cfg.fine_kv_pool_mib} ovf={cfg.allow_vmm_overflow} "
            f"quota={cfg.gpu_memory_quota_mib} pt_budget={budget.get('runtime_pytorch_budget_mib') if budget else None}",
            flush=True,
        )

    for pol in INTERNVLU_40G_POLICIES:
        if not is_valid_policy_name(pol):
            raise ValueError(f"Invalid InternVL-U preset: {pol}")
        cfg = EnginePolicyConfig.from_preset(
            pol,
            num_gpus=num_gpus,
            model_family="internvl_u",
            vendor_dir=str(vendor_dir),
            steady_window_mode="time",
            warmup_window_s=float(DEFAULT_INTERNVLU_WARMUP_S),
            steady_window_s=float(DEFAULT_INTERNVLU_STEADY_S),
            cooldown_s=float(DEFAULT_INTERNVLU_COOLDOWN_S),
            **think_ov_ivlu,
        )
        print(
            f"[WAVED-B2B-PRESET-IVLU40G] policy={cfg.policy_name} arch={cfg.cptg_architecture} "
            f"routing={cfg.routing_mode} ws={cfg.enable_work_stealing} "
            f"preempt={cfg.preemption_mode} guard={cfg.enable_dit_slo_preempt_guard} "
            f"vmm={cfg.use_tripool_vmm} pager={cfg.use_expert_pager} "
            f"super={cfg.super_pool_mib} fine={cfg.fine_kv_pool_mib} ovf={cfg.allow_vmm_overflow}",
            flush=True,
        )


def run_part1_bagel_35g(
    *,
    model_dir: Path,
    bench_root: Path,
    out_dir: Path,
    num_gpus: int,
    qps: float,
    quota_mib: float,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
) -> int:
    failures = 0
    raw_main = load_main_mix_suite(bench_root)
    burst_deltas, gentd_deltas = _load_dual_traces(bench_root)
    suite = build_time_window_suite(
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
    print(
        f"[WAVED-B2B-SUITE-BAGEL35G] name={suite.name} qps={qps:.2f} quota_mib={quota_mib:.1f} "
        f"n={len(suite.sessions)} warmup={suite.warmup_s} steady={suite.steady_s} "
        f"cooldown={suite.cooldown_s} span={suite.arrival_duration_s}",
        flush=True,
    )
    runner = BenchmarkRunner(
        model_dir=model_dir,
        bench_root=bench_root,
        tmp_root_base=local_tmp_base(),
    )

    for idx, pol in enumerate(BAGEL_35G_POLICIES, 1):
        used, pct = check_shared_storage()
        print(
            f"==== [PART1 {idx}/{len(BAGEL_35G_POLICIES)}] START policy={pol} "
            f"qps={qps:.2f} quota_mib={quota_mib:.1f} /shared={used}G({pct}%) ====",
            flush=True,
        )
        out_path = out_dir / pol / "m23-suite-a-report.json"
        tmp_tag = f"ms_waved_b2b_bagel35g_{pol}"
        try:
            cfg, q_budget = _policy_with_optional_bagel_quota(
                pol, num_gpus=num_gpus, base_ov=v2_ov, gpu_memory_quota_mib=quota_mib
            )
            with runner.session(cfg, tmp_tag=tmp_tag) as sess:
                _, compact = sess.run_compact(
                    suite,
                    target_qps=float(qps),
                    run_options=_window_run_opts(suite),
                    max_error_samples=5,
                    include_cdf_outcomes=True,
                    include_failed_sessions=True,
                    attach_init_shmem=True,
                )
            compact["seed"] = 2026
            _attach_quota_verification(compact, cfg, quota_mib, q_budget)
            report = make_suite_a_report(
                num_gpus=num_gpus,
                min_steady_sessions=min_steady_sessions,
                v2_ov=v2_ov,
                gpu_memory_quota_mib=quota_mib,
                qps_points=[float(qps)],
                sessions_by_qps={str(float(qps)): len(suite.sessions)},
                qps_sweep_results=[compact],
                seed=2026,
            )
            write_json_report(out_path, report)
            log_bagel_summary_line(pol, qps, compact)
            if int(compact.get("error_sessions", 0)) != 0:
                failures += 1
        except Exception as exc:
            failures += 1
            tb = traceback.format_exc()
            print(f"[WAVED-B2B-ERROR] part=bagel35g policy={pol} exc={exc!r}\n{tb}", flush=True)
            err_report = make_suite_a_report(
                num_gpus=num_gpus,
                min_steady_sessions=min_steady_sessions,
                v2_ov=v2_ov,
                gpu_memory_quota_mib=quota_mib,
                qps_points=[float(qps)],
                sessions_by_qps={str(float(qps)): len(suite.sessions)},
                qps_sweep_results=[],
                seed=2026,
                status_override="exception",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
            write_json_report(out_path, err_report)
        finally:
            post_policy_cleanup(tmp_tag)
    return failures


def run_part2_internvlu_40g(
    *,
    model_dir: Path,
    vendor_dir: Path,
    bench_root: Path,
    out_dir: Path,
    num_gpus: int,
    qps: float,
    think_ov: dict[str, Any],
) -> int:
    failures = 0
    base_a = build_internvlu_suite(num_sessions=48, offered_qps=float(qps), highres_size=1024, bench_root=bench_root)
    suite_a = _build_windowed_internvlu_suite(
        base_a,
        offered_qps=float(qps),
        bench_root=bench_root,
        arrival_duration_s=DEFAULT_INTERNVLU_ARRIVAL_DURATION_S,
        warmup_s=DEFAULT_INTERNVLU_WARMUP_S,
        steady_s=DEFAULT_INTERNVLU_STEADY_S,
        cooldown_s=DEFAULT_INTERNVLU_COOLDOWN_S,
        min_sessions=48,
        min_steady_sessions=0,
    )
    eff_steady_a_s = effective_steady_window_s(suite_a)
    eff_cool_a = float(getattr(suite_a, "cooldown_s", DEFAULT_INTERNVLU_COOLDOWN_S))
    print(
        f"[WAVED-B2B-SUITE-IVLU40G] name={suite_a.name} qps={qps:.2f} "
        f"n={len(suite_a.sessions)} warmup={suite_a.warmup_s} steady={eff_steady_a_s} "
        f"cooldown={eff_cool_a} span={suite_a.arrival_duration_s}",
        flush=True,
    )
    runner = BenchmarkRunner(
        model_dir=model_dir,
        bench_root=bench_root,
        tmp_root_base=local_tmp_base(),
    )

    for idx, pol in enumerate(INTERNVLU_40G_POLICIES, 1):
        used, pct = check_shared_storage()
        print(
            f"==== [PART2 {idx}/{len(INTERNVLU_40G_POLICIES)}] START internvl_u policy={pol} "
            f"qps={qps:.2f} 40GB_unconstrained /shared={used}G({pct}%) ====",
            flush=True,
        )
        out_path = out_dir / pol / "m24-internvlu-report.json"
        tmp_tag = f"ms_waved_b2b_ivlu40g_{pol}"
        try:
            cfg = EnginePolicyConfig.from_preset(
                pol,
                num_gpus=num_gpus,
                model_family="internvl_u",
                vendor_dir=str(vendor_dir),
                steady_window_mode="time",
                warmup_window_s=float(suite_a.warmup_s),
                steady_window_s=float(eff_steady_a_s),
                cooldown_s=float(eff_cool_a),
                **think_ov,
            )
            run_opts = RunWindowOptions(
                steady_window_mode="time",
                warmup_window_s=float(suite_a.warmup_s),
                steady_window_s=float(eff_steady_a_s),
                cooldown_s=float(eff_cool_a),
            )
            with runner.session(cfg, tmp_tag=tmp_tag) as sess:
                _, compact = sess.run_compact(
                    suite_a,
                    target_qps=float(qps),
                    run_options=run_opts,
                    max_error_samples=5,
                    include_cdf_outcomes=True,
                    include_failed_sessions=True,
                    attach_init_shmem=True,
                )
            compact.update(
                {
                    "regime": "regime_a_40gb_unconstrained_overhead_check",
                    "effective_steady_window_s": float(eff_steady_a_s),
                }
            )
            report = make_internvlu_report(
                num_gpus=num_gpus,
                bench_root=bench_root,
                think_ov=think_ov,
                suite_a=suite_a,
                eff_steady_a_s=eff_steady_a_s,
                regime_a_results=[compact],
            )
            write_json_report(out_path, report)
            log_ivlu_summary_line(pol, qps, compact)
            if int(compact.get("error_sessions", 0)) != 0:
                failures += 1
        except Exception as exc:
            failures += 1
            tb = traceback.format_exc()
            print(f"[WAVED-B2B-ERROR] part=internvlu40g policy={pol} exc={exc!r}\n{tb}", flush=True)
            err_report = make_internvlu_report(
                num_gpus=num_gpus,
                bench_root=bench_root,
                think_ov=think_ov,
                suite_a=suite_a,
                eff_steady_a_s=eff_steady_a_s,
                regime_a_results=[],
                status_override="exception",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
            write_json_report(out_path, err_report)
        finally:
            post_policy_cleanup(tmp_tag)
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bagel-model-dir", type=Path, required=True)
    ap.add_argument("--ivlu-model-dir", type=Path, required=True)
    ap.add_argument("--ivlu-vendor-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--min-steady-sessions", type=int, default=80)
    ap.add_argument("--bagel-qps", type=float, default=0.80)
    ap.add_argument("--bagel-quota-mib", type=float, default=35840.0)
    ap.add_argument("--ivlu-qps", type=float, default=1.60)
    args = ap.parse_args()

    v2_ov = _v2_time_window_policy_overrides(
        warmup_s=DEFAULT_WARMUP_S,
        steady_s=DEFAULT_STEADY_S,
        cooldown_s=DEFAULT_COOLDOWN_S,
    )
    think_ov_ivlu = _think_time_overrides(False)

    verify_all_presets(
        num_gpus=args.num_gpus,
        v2_ov=v2_ov,
        bagel_quota_mib=args.bagel_quota_mib,
        vendor_dir=args.ivlu_vendor_dir,
        think_ov_ivlu=think_ov_ivlu,
    )

    f1 = run_part1_bagel_35g(
        model_dir=args.bagel_model_dir,
        bench_root=args.bench_root,
        out_dir=args.out_root / "b2b_bagel35g_q080",
        num_gpus=args.num_gpus,
        qps=args.bagel_qps,
        quota_mib=args.bagel_quota_mib,
        min_steady_sessions=args.min_steady_sessions,
        v2_ov=v2_ov,
    )
    f2 = run_part2_internvlu_40g(
        model_dir=args.ivlu_model_dir,
        vendor_dir=args.ivlu_vendor_dir,
        bench_root=args.bench_root,
        out_dir=args.out_root / "b2b_internvlu_q160",
        num_gpus=args.num_gpus,
        qps=args.ivlu_qps,
        think_ov=think_ov_ivlu,
    )
    total_failures = f1 + f2
    print(
        f"==== [WAVED-B2B] FINISHED part1_failures={f1} part2_failures={f2} total_failures={total_failures} ====",
        flush=True,
    )
    return 0 if total_failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
