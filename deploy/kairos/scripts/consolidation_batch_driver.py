#!/usr/bin/env python3
"""Tier-1 Consolidation Batch Driver (8xA100, same-node paired, Guard=OFF).

Executes 4 balanced, resumable, same-node paired batches on jjjkairos:
  - b1_rate40_and_ps    : 40 GB rate_scale (Crossfade + Prism-WT x 6 QPS) + 40 GB q=0.40 ablations + Phase-Shift q=0.80
  - b2_rate35_and_abl35 : 35 GiB rate_scale (4 QPS x 4 core policies) + 35 GiB q=0.80 LOO ablations
  - b3_slo_scale        : 40 GB q=0.40 online live slo_scale (synced k_ar/k_dit x 4 core policies + same-node 2x/3x anchor)
  - b4_bursty_cv        : 40 GB q=0.25 synthetic Gamma(CV in {1,2,4,6}) x 4 core policies (bypassing 30s block & winsorize)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from morphserve.bench.harness import BenchmarkRunner, SuiteRunSpec, local_tmp_base, write_json_report
from morphserve.bench.run_phase2_bagel_main import (
    _attach_arrival_cv_telemetry,
    _attach_quota_verification,
    _engine_factory_with_vae_bs,
    _load_dual_traces,
    _v2_time_window_policy_overrides,
    _window_run_opts,
    effective_steady_window_s,
    load_main_mix_suite,
    run_suite_a_qps_and_ablations,
    run_suite_b_skews_and_parity,
)
from morphserve.engine.config import EnginePolicyConfig, WorkerBudgetPlanner, build_ablation_configs, is_valid_policy_name
from morphserve.engine.workload import build_time_window_suite


CORE_4_POLICIES: tuple[str, ...] = (
    "morphserve",
    "prism_tetriserve_whole_turn",
    "monolithic_kv_swap",
    "static_nccl_fission_kvswap",
)
PAIRED_2_POLICIES: tuple[str, ...] = (
    "morphserve",
    "prism_tetriserve_whole_turn",
)


def _check_shared_storage(shared_root: str = "/shared", max_used_gib: int = 850, max_pct: int = 85) -> tuple[int, int]:
    out = subprocess.check_output(["df", "-BG", shared_root], text=True).splitlines()[-1].split()
    used_gib = int(out[2].rstrip("G"))
    pct = int(out[4].rstrip("%"))
    if used_gib > max_used_gib or pct >= max_pct:
        raise RuntimeError(
            f"shared storage hard stop reached on {shared_root}: used={used_gib}G pct={pct}% "
            f"(limit <= {max_used_gib}G and < {max_pct}%)"
        )
    return used_gib, pct


def _clean_ephemeral() -> None:
    for pat in ("/tmp/ms_m23*", "/tmp/ms_cons_*", "/tmp/morphserve_h2d_locks", "/dev/shm/ms_shm_*"):
        subprocess.run(["bash", "-lc", f"rm -rf {pat} 2>/dev/null || true"], check=False)
    gc.collect()


def _is_done(report_path: Path) -> bool:
    if not report_path.is_file() or report_path.stat().st_size <= 0:
        return False
    try:
        doc = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if doc.get("status") == "ok":
        return True
    # Allow completed OOM/DNF baseline runs that wrote qps_sweep cleanly with 0 unhandled python errors
    if isinstance(doc.get("qps_sweep"), list) and len(doc["qps_sweep"]) > 0:
        return all(int(r.get("error_sessions", 0)) == 0 for r in doc["qps_sweep"])
    return False


def _run_single_ablation_variant(
    *,
    variant_name: str,
    model_dir: Path,
    bench_root: Path,
    out_dir: Path,
    num_gpus: int,
    qps: float,
    gpu_memory_quota_mib: float | None = None,
    min_steady_sessions: int = 80,
    vae_batch_size: int = 1,
    extra_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report_path = out_dir / "m23-suite-a-report.json"
    if _is_done(report_path):
        print(f"[SKIP-DONE] {variant_name} -> {report_path}", flush=True)
        return json.loads(report_path.read_text(encoding="utf-8"))

    _check_shared_storage(
        os.environ.get("KAIROS_SHARED_ROOT", "/shared"),
        int(os.environ.get("KAIROS_MAX_USED_GIB", "850")),
        int(os.environ.get("KAIROS_MAX_PERCENT", "85")),
    )
    _clean_ephemeral()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_main = load_main_mix_suite(bench_root)
    burst_deltas, gentd_deltas = _load_dual_traces(bench_root)
    suite = build_time_window_suite(
        raw_main,
        float(qps),
        burst_deltas,
        gentd_deltas,
        arrival_duration_s=240.0,
        min_sessions=40,
        min_steady_sessions=int(min_steady_sessions),
        warmup_s=60.0,
        steady_s=150.0,
        cooldown_s=30.0,
    )
    ab_ov = _v2_time_window_policy_overrides(
        warmup_s=float(suite.warmup_s),
        steady_s=effective_steady_window_s(suite),
        cooldown_s=float(suite.cooldown_s),
    )
    ab_ov["enable_dit_slo_preempt_guard"] = False
    ab_map = dict(build_ablation_configs(num_gpus=num_gpus, **ab_ov))
    if variant_name == "uniform_2mib":
        ab_cfg = EnginePolicyConfig.from_preset("morphserve", num_gpus=num_gpus, **ab_ov)
    elif variant_name in ab_map:
        ab_cfg = ab_map[variant_name]
    elif is_valid_policy_name(variant_name):
        ab_cfg = EnginePolicyConfig.from_preset(variant_name, num_gpus=num_gpus, **ab_ov)
    else:
        raise ValueError(f"Unknown ablation variant '{variant_name}'; valid={sorted(ab_map)}")
    if gpu_memory_quota_mib is not None and float(gpu_memory_quota_mib) > 0.0:
        q_key = "morphserve" if (ab_cfg.use_tripool_vmm and ab_cfg.use_expert_pager) else ab_cfg.policy_name
        ab_cfg = ab_cfg.with_overrides(
            **WorkerBudgetPlanner.compute_bagel_quota_overrides(
                q_key, num_gpus=num_gpus, constrained_gib=float(gpu_memory_quota_mib) / 1024.0
            )[0]
        )
    if variant_name == "uniform_2mib":
        ab_cfg = ab_cfg.with_overrides(super_handle_mib=2)
    if extra_overrides:
        ab_cfg = ab_cfg.with_overrides(**extra_overrides)

    runner = BenchmarkRunner(
        model_dir=model_dir,
        bench_root=bench_root,
        tmp_root_base=local_tmp_base(),
        engine_factory=_engine_factory_with_vae_bs(None, int(vae_batch_size)),
    )
    run_opts = _window_run_opts(suite)
    spec = SuiteRunSpec(suite=suite, target_qps=float(qps), run_options=run_opts)

    def _on_res(sp: SuiteRunSpec, rep: Any, compact: dict[str, Any]) -> None:
        _attach_quota_verification(compact, ab_cfg, gpu_memory_quota_mib)
        _attach_arrival_cv_telemetry(compact, sp.suite)
        compact["vae_batch_size"] = int(vae_batch_size)
        print(
            f"[CONS-ABL] {variant_name} q={qps} quota={gpu_memory_quota_mib} b={vae_batch_size} "
            f"turn={rep.steady_turn_slo_attainment_pct}% sess={rep.joint_slo_attainment_pct}% "
            f"ttft95={rep.ar_ttft_p95_ms}ms tpot95={rep.ar_tpot_p95_ms}ms jct95={rep.active_jct_p95_ms}ms "
            f"oom={rep.steady_oom_sessions}/{rep.oom_sessions} err={rep.error_sessions}",
            flush=True,
        )

    rows = runner.run_policy_sweep(
        ab_cfg,
        [spec],
        tmp_tag=f"ms_cons_abl_{variant_name}_b{int(vae_batch_size)}",
        max_error_samples=5,
        include_cdf_outcomes=True,
        on_result=_on_res,
    )
    report = {
        "schema": "morphserve.osdi27.m23_suite_a.v3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": os.uname().nodename,
        "consolidation_variant": variant_name,
        "enable_dit_slo_preempt_guard": bool(ab_cfg.enable_dit_slo_preempt_guard),
        "effective_policy_config": ab_cfg.to_dict(),
        "num_gpus": num_gpus,
        "gpu_memory_quota_mib": gpu_memory_quota_mib,
        "vae_batch_size": int(vae_batch_size),
        "qps_points": [float(qps)],
        "qps_sweep": rows,
        "status": "ok" if all(int(r.get("error_sessions", 0)) == 0 for r in rows) else "check_failed",
    }
    write_json_report(report_path, report)
    _clean_ephemeral()
    return report


def _run_suite_a_cell(
    *,
    tag: str,
    policy: str,
    qps: float,
    model_dir: Path,
    bench_root: Path,
    out_dir: Path,
    num_gpus: int = 8,
    gpu_memory_quota_mib: float | None = None,
    min_steady_sessions: int = 80,
    arrival_pattern: str = "dual_trace",
    arrival_cv: float | None = None,
    arrival_seed: int = 2026,
    slo_scale_k: float | None = None,
    dit_slo_scale_k: float | None = None,
    vae_batch_size: int = 1,
) -> dict[str, Any]:
    report_path = out_dir / "m23-suite-a-report.json"
    if _is_done(report_path):
        print(f"[SKIP-DONE] {tag} -> {report_path}", flush=True)
        return json.loads(report_path.read_text(encoding="utf-8"))

    used_g, pct = _check_shared_storage(
        os.environ.get("KAIROS_SHARED_ROOT", "/shared"),
        int(os.environ.get("KAIROS_MAX_USED_GIB", "850")),
        int(os.environ.get("KAIROS_MAX_PERCENT", "85")),
    )
    _clean_ephemeral()
    print(
        f"\n== [START] {tag} | pol={policy} q={qps} quota={gpu_memory_quota_mib} b={vae_batch_size} "
        f"arr={arrival_pattern} cv={arrival_cv} seed={arrival_seed} k_ar={slo_scale_k} k_dit={dit_slo_scale_k} "
        f"min_steady={min_steady_sessions} | /shared={used_g}G ({pct}%)",
        flush=True,
    )
    rep = run_suite_a_qps_and_ablations(
        model_dir=model_dir,
        bench_root=bench_root,
        output_dir=out_dir,
        num_gpus=num_gpus,
        min_sessions=40,
        min_steady_sessions=int(min_steady_sessions),
        qps_points=(float(qps),),
        policies=(policy,),
        gpu_memory_quota_mib=gpu_memory_quota_mib,
        skip_ablations=True,
        arrival_pattern=arrival_pattern,
        arrival_cv=arrival_cv,
        arrival_seed=arrival_seed,
        slo_scale_k=slo_scale_k,
        dit_slo_scale_k=dit_slo_scale_k,
        vae_batch_size=int(vae_batch_size),
    )
    _clean_ephemeral()
    return rep


def _run_phase_shift_cell(
    *,
    tag: str,
    policy: str,
    qps: float,
    model_dir: Path,
    bench_root: Path,
    out_dir: Path,
    num_gpus: int = 8,
) -> dict[str, Any]:
    report_path = out_dir / "m23-suite-b-report.json"
    if _is_done(report_path):
        print(f"[SKIP-DONE] {tag} -> {report_path}", flush=True)
        return json.loads(report_path.read_text(encoding="utf-8"))

    used_g, pct = _check_shared_storage(
        os.environ.get("KAIROS_SHARED_ROOT", "/shared"),
        int(os.environ.get("KAIROS_MAX_USED_GIB", "850")),
        int(os.environ.get("KAIROS_MAX_PERCENT", "85")),
    )
    _clean_ephemeral()
    print(f"\n== [START] {tag} | phase_shift pol={policy} q={qps} | /shared={used_g}G ({pct}%)", flush=True)
    rep = run_suite_b_skews_and_parity(
        model_dir=model_dir,
        bench_root=bench_root,
        output_dir=out_dir,
        num_gpus=num_gpus,
        phase_shift_qps=float(qps),
        phase_shift_policies=(policy,),
        include_static_skews=False,
        skip_accuracy=True,
    )
    _clean_ephemeral()
    return rep


def run_batch(batch_name: str, *, model_dir: Path, bench_root: Path, output_root: Path, num_gpus: int = 8) -> None:
    t0 = time.monotonic()
    summary: dict[str, Any] = {
        "batch": batch_name,
        "hostname": os.uname().nodename,
        "kairos_build": os.environ.get("KAIROS_BUILD", "unknown"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "completed_cells": [],
    }

    if batch_name == "b1_rate40_and_ps":
        # 1) 40 GB rate_scale paired Crossfade + Prism-WT across 6 canonical QPS points (12 runs)
        for q in (0.15, 0.20, 0.25, 0.40, 0.80, 1.10):
            q_tag = f"q{q:.2f}".replace(".", "p")
            for pol in PAIRED_2_POLICIES:
                tag = f"rate40/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)
        # 2) 40 GB q=0.40 missing/affected LOO ablations on SAME node as rate40/q0p40/morphserve (2 runs)
        for ab_var in ("no_queue_sched", "no_m2_dual_path"):
            tag = f"abl40_q040/{ab_var}"
            _run_single_ablation_variant(
                variant_name=ab_var, model_dir=model_dir, bench_root=bench_root,
                out_dir=output_root / tag, num_gpus=num_gpus, qps=0.40,
            )
            summary["completed_cells"].append(tag)
        # 3) 360s Phase-Shift q=0.80 same-node paired Crossfade + Prism-WT (2 runs)
        for pol in PAIRED_2_POLICIES:
            tag = f"phase_shift_q080/{pol}"
            _run_phase_shift_cell(
                tag=tag, policy=pol, qps=0.80, model_dir=model_dir, bench_root=bench_root,
                out_dir=output_root / tag, num_gpus=num_gpus,
            )
            summary["completed_cells"].append(tag)

    elif batch_name == "b2_rate35_and_abl35":
        quota_mib = 35.0 * 1024.0
        # 1) 35 GiB rate_scale across 4 aligned QPS points x 4 internal core policies (16 runs)
        for q in (0.20, 0.40, 0.80, 1.10):
            q_tag = f"q{q:.2f}".replace(".", "p")
            for pol in CORE_4_POLICIES:
                tag = f"rate35/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    gpu_memory_quota_mib=quota_mib, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)
        # 2) 35 GiB q=0.80 Guard=OFF LOO ablations paired on SAME node as rate35/q0p80/morphserve (5 runs)
        for ab_var in ("no_m1_tripool_vmm", "no_m1_scoped_vae", "no_m2_dual_path", "no_pacer_only", "no_numa_only"):
            tag = f"abl35_q080/{ab_var}"
            _run_single_ablation_variant(
                variant_name=ab_var, model_dir=model_dir, bench_root=bench_root,
                out_dir=output_root / tag, num_gpus=num_gpus, qps=0.80,
                gpu_memory_quota_mib=quota_mib,
            )
            summary["completed_cells"].append(tag)

    elif batch_name == "b3_slo_scale":
        # 40 GB q=0.40 online live slo_scale across synchronized (k_ar, k_dit) grid
        # Include same-node (2.0, 3.0) anchor for Crossfade + Prism-WT + all 4 new points x 4 policies (18 runs)
        for k_ar, k_dit, pols in (
            (1.8, 2.0, CORE_4_POLICIES),
            (2.0, 2.5, CORE_4_POLICIES),
            (2.0, 3.0, PAIRED_2_POLICIES),
            (2.5, 3.5, CORE_4_POLICIES),
            (3.0, 4.0, CORE_4_POLICIES),
        ):
            k_tag = f"kar{k_ar:.1f}_kdit{k_dit:.1f}".replace(".", "p")
            for pol in pols:
                tag = f"slo_scale_q040/{k_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=0.40, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    min_steady_sessions=80, slo_scale_k=k_ar, dit_slo_scale_k=k_dit,
                )
                summary["completed_cells"].append(tag)

    elif batch_name == "b4_bursty_cv":
        # 40 GB q=0.25 synthetic Gamma(CV) sweep bypassing 30s block pacing & winsorize (16 runs)
        for cv, min_st in ((1.0, 80), (2.0, 80), (4.0, 120), (6.0, 120)):
            cv_tag = f"cv{cv:.1f}".replace(".", "p")
            for pol in CORE_4_POLICIES:
                tag = f"bursty_cv_q025/{cv_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=0.25, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    min_steady_sessions=min_st,
                    arrival_pattern="gamma", arrival_cv=cv, arrival_seed=2026,
                )
                summary["completed_cells"].append(tag)

    elif batch_name == "r1_rate40_and_ps":
        # Route-A Batch R1 (14 runs): 40 GB rate_scale paired Crossfade + FCFS Prism-WT across 6 QPS + 360s Phase-Shift
        for q in (0.15, 0.20, 0.25, 0.40, 0.80, 1.10):
            q_tag = f"q{q:.2f}".replace(".", "p")
            for pol in PAIRED_2_POLICIES:
                tag = f"rate40/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)
        for pol in PAIRED_2_POLICIES:
            tag = f"phase_shift_q080/{pol}"
            _run_phase_shift_cell(
                tag=tag, policy=pol, qps=0.80, model_dir=model_dir, bench_root=bench_root,
                out_dir=output_root / tag, num_gpus=num_gpus,
            )
            summary["completed_cells"].append(tag)

    elif batch_name == "r2_rate35_and_abl35":
        # Route-A Batch R2 (14 runs): 35 GiB Fix-A2 Headroom-Gated Scoped-VAE + FCFS baselines + same-node 35 GiB ablations
        quota_mib = 35.0 * 1024.0
        for q, pols in (
            (0.20, PAIRED_2_POLICIES),
            (0.40, PAIRED_2_POLICIES),
            (0.80, CORE_4_POLICIES),
            (1.10, PAIRED_2_POLICIES),
        ):
            q_tag = f"q{q:.2f}".replace(".", "p")
            for pol in pols:
                tag = f"rate35/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    gpu_memory_quota_mib=quota_mib, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)
        for ab_var in ("no_m1_tripool_vmm", "no_m1_scoped_vae", "no_m2_dual_path", "no_pacer_only", "no_numa_only"):
            tag = f"abl35_q080/{ab_var}"
            _run_single_ablation_variant(
                variant_name=ab_var, model_dir=model_dir, bench_root=bench_root,
                out_dir=output_root / tag, num_gpus=num_gpus, qps=0.80,
                gpu_memory_quota_mib=quota_mib,
            )
            summary["completed_cells"].append(tag)

    elif batch_name == "r3_slo_and_bursty":
        # Route-A Batch R3 (18 runs): Fix-A3 slo_scale (5 pts x 2) + FCFS bursty_cv (4 CVs x 2)
        for k_ar, k_dit in ((1.8, 2.0), (2.0, 2.5), (2.0, 3.0), (2.5, 3.5), (3.0, 4.0)):
            k_tag = f"kar{k_ar:.1f}_kdit{k_dit:.1f}".replace(".", "p")
            for pol in PAIRED_2_POLICIES:
                tag = f"slo_scale_q040/{k_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=0.40, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    min_steady_sessions=80, slo_scale_k=k_ar, dit_slo_scale_k=k_dit,
                )
                summary["completed_cells"].append(tag)
        for cv, min_st in ((1.0, 80), (2.0, 80), (4.0, 120), (6.0, 120)):
            cv_tag = f"cv{cv:.1f}".replace(".", "p")
            for pol in PAIRED_2_POLICIES:
                tag = f"bursty_cv_q025/{cv_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=0.25, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    min_steady_sessions=min_st,
                    arrival_pattern="gamma", arrival_cv=cv, arrival_seed=2026,
                )
                summary["completed_cells"].append(tag)

    elif batch_name == "osdi_w1a_rate40_paired":
        # OSDI '27 Final W1a (15 runs): Same-node 40 GB un-smoothed dual_trace Crossfade + Prism-WT (6 QPS)
        # + symmetric Prism-WT+Queue at key points (0.20, 0.40, 0.80)
        for q in (0.15, 0.20, 0.25, 0.40, 0.80, 1.10):
            q_tag = f"q{q:.2f}".replace(".", "p")
            pols = ("morphserve", "prism_tetriserve_whole_turn", "prism_tetriserve_wt_queue") if q in (0.20, 0.40, 0.80) else PAIRED_2_POLICIES
            for pol in pols:
                tag = f"rate40/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)

    elif batch_name == "osdi_w1b_rate40_sec":
        # OSDI '27 Final W1b (12 runs): Secondary baselines Mono-KVSwap + Static-Fis.+Swap across 6 QPS (un-smoothed dual_trace)
        for q in (0.15, 0.20, 0.25, 0.40, 0.80, 1.10):
            q_tag = f"q{q:.2f}".replace(".", "p")
            for pol in ("monolithic_kv_swap", "static_nccl_fission_kvswap"):
                tag = f"rate40/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)

    elif batch_name == "osdi_w2_abl40_and_ps":
        # OSDI '27 Final W2 (15 runs): Same-node 40 GB q=0.40 full LOO (9 variants incl. -SubStep, -AllPreempt, -Queue)
        # + Same-node 360s Phase-Shift q=0.80 (6 policies incl. Prism-WT+Queue and 3 static +KVSwap splits)
        for ab_var in (
            "full_morphserve",
            "no_substep_preempt",
            "no_m4_layer_chunk",
            "no_ar_coalesce",
            "no_queue_sched",
            "no_m1_tripool_vmm",
            "no_m2_dual_path",
            "no_cow_only",
            "no_loopback_only",
        ):
            tag = f"abl40_q040/{ab_var}"
            _run_single_ablation_variant(
                variant_name=ab_var, model_dir=model_dir, bench_root=bench_root,
                out_dir=output_root / tag, num_gpus=num_gpus, qps=0.40,
            )
            summary["completed_cells"].append(tag)
        for pol in (
            "morphserve",
            "prism_tetriserve_whole_turn",
            "prism_tetriserve_wt_queue",
            "static_nccl_fission_kvswap",
            "static_2u6g_kvswap",
            "static_6u2g_kvswap",
        ):
            tag = f"phase_shift_q080/{pol}"
            _run_phase_shift_cell(
                tag=tag, policy=pol, qps=0.80, model_dir=model_dir, bench_root=bench_root,
                out_dir=output_root / tag, num_gpus=num_gpus,
            )
            summary["completed_cells"].append(tag)

    elif batch_name == "osdi_w3_rate35_and_abl35":
        # OSDI '27 Final W3 (22 runs): Same-node 35 GiB rate_scale (4 QPS x 4 core) + uniform 2 MiB + 5 LOO ablations
        quota_mib = 35.0 * 1024.0
        for q in (0.20, 0.40, 0.80, 1.10):
            q_tag = f"q{q:.2f}".replace(".", "p")
            for pol in CORE_4_POLICIES:
                tag = f"rate35/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    gpu_memory_quota_mib=quota_mib, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)
        for ab_var in ("uniform_2mib", "no_m1_tripool_vmm", "no_m1_scoped_vae", "no_m2_dual_path", "no_pacer_only", "no_numa_only"):
            tag = f"abl35_q080/{ab_var}"
            _run_single_ablation_variant(
                variant_name=ab_var, model_dir=model_dir, bench_root=bench_root,
                out_dir=output_root / tag, num_gpus=num_gpus, qps=0.80,
                gpu_memory_quota_mib=quota_mib,
            )
            summary["completed_cells"].append(tag)

    elif batch_name == "osdi_w4a_b2_and_slo":
        # OSDI '27 Final W4a (18 runs): Native 40 GB b=2 batch-2 VAE real HBM wall (8 runs) + online slo_scale (10 runs)
        for q in (0.20, 0.40):
            q_tag = f"q{q:.2f}".replace(".", "p")
            for pol in ("morphserve", "prism_tetriserve_whole_turn", "monolithic_kv_swap"):
                tag = f"b2_vae_40gb/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    min_steady_sessions=80, vae_batch_size=2,
                )
                summary["completed_cells"].append(tag)
            tag_nv = f"b2_vae_40gb/{q_tag}/no_m1_tripool_vmm"
            _run_single_ablation_variant(
                variant_name="no_m1_tripool_vmm", model_dir=model_dir, bench_root=bench_root,
                out_dir=output_root / tag_nv, num_gpus=num_gpus, qps=q, vae_batch_size=2,
            )
            summary["completed_cells"].append(tag_nv)
        for k_ar, k_dit in ((1.8, 2.0), (2.0, 2.5), (2.0, 3.0), (2.5, 3.5), (3.0, 4.0)):
            k_tag = f"kar{k_ar:.1f}_kdit{k_dit:.1f}".replace(".", "p")
            for pol in PAIRED_2_POLICIES:
                tag = f"slo_scale_q040/{k_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=0.40, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    min_steady_sessions=80, slo_scale_k=k_ar, dit_slo_scale_k=k_dit,
                )
                summary["completed_cells"].append(tag)

    elif batch_name == "osdi_w4b_bursty_and_seeds":
        # OSDI '27 Final W4b (20 runs): Gamma(CV=1..6) x {Crossfade, Prism-WT, Prism-WT+Queue} (12 runs)
        # + 40 GB seeds {2027, 2028} at q={0.20, 0.40} x {Crossfade, Prism-WT} (8 runs)
        for cv, min_st in ((1.0, 80), (2.0, 80), (4.0, 120), (6.0, 120)):
            cv_tag = f"cv{cv:.1f}".replace(".", "p")
            for pol in ("morphserve", "prism_tetriserve_whole_turn", "prism_tetriserve_wt_queue"):
                tag = f"bursty_cv_q025/{cv_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=0.25, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    min_steady_sessions=min_st,
                    arrival_pattern="gamma", arrival_cv=cv, arrival_seed=2026,
                )
                summary["completed_cells"].append(tag)
        for seed in (2027, 2028):
            for q in (0.20, 0.40):
                q_tag = f"q{q:.2f}".replace(".", "p")
                for pol in PAIRED_2_POLICIES:
                    tag = f"rate40_seeds/s{seed}/{q_tag}/{pol}"
                    _run_suite_a_cell(
                        tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                        out_dir=output_root / tag, num_gpus=num_gpus,
                        min_steady_sessions=80, arrival_seed=seed,
                    )
                    summary["completed_cells"].append(tag)

    elif batch_name == "osdi_ab_hard_points":
        # Targeted same-node paired A/B verification ordered fastest-first for early quantitative signal:
        #   1) 40 GB rate_scale q in {1.10, 0.40} x {Crossfade, Prism-WT, Prism-WT+Queue} (6 runs, ~22 min)
        #   2) 40 GB slo_scale q=0.40 (k_ar=1.8, k_dit=2.0) x {Crossfade, Prism-WT, Prism-WT+Queue} (3 runs, ~14 min)
        #   3) 40 GB bursty_cv q=0.25 Gamma CV in {2.0, 4.0} x {Crossfade, Prism-WT, Prism-WT+Queue} (6 runs, ~42 min)
        #   4) 40 GB rate_scale q in {0.20, 0.15} x {Crossfade, Prism-WT, Prism-WT+Queue} (6 runs, ~60 min)
        tri_pols = ("morphserve", "prism_tetriserve_whole_turn", "prism_tetriserve_wt_queue")
        for q in (1.10, 0.40):
            q_tag = f"q{q:.2f}".replace(".", "p")
            for pol in tri_pols:
                tag = f"rate40/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)
        for pol in tri_pols:
            tag = f"slo_scale_q040/kar1p8_kdit2p0/{pol}"
            _run_suite_a_cell(
                tag=tag, policy=pol, qps=0.40, model_dir=model_dir, bench_root=bench_root,
                out_dir=output_root / tag, num_gpus=num_gpus,
                min_steady_sessions=80, slo_scale_k=1.8, dit_slo_scale_k=2.0,
            )
            summary["completed_cells"].append(tag)
        for cv, min_st in ((2.0, 80), (4.0, 120)):
            cv_tag = f"cv{cv:.1f}".replace(".", "p")
            for pol in tri_pols:
                tag = f"bursty_cv_q025/{cv_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=0.25, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus,
                    min_steady_sessions=min_st,
                    arrival_pattern="gamma", arrival_cv=cv, arrival_seed=2026,
                )
                summary["completed_cells"].append(tag)
        for q in (0.20, 0.15):
            q_tag = f"q{q:.2f}".replace(".", "p")
            for pol in tri_pols:
                tag = f"rate40/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)

    elif batch_name == "osdi_ab_lowq_verify":
        # Fast same-node paired verification of low-QPS points q in {0.20, 0.15} x {Crossfade, Prism-WT, Prism-WT+Queue}
        tri_pols = ("morphserve", "prism_tetriserve_whole_turn", "prism_tetriserve_wt_queue")
        for q in (0.20, 0.15):
            q_tag = f"q{q:.2f}".replace(".", "p")
            for pol in tri_pols:
                tag = f"rate40/{q_tag}/{pol}"
                _run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=output_root / tag, num_gpus=num_gpus, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)
    else:
        raise ValueError(f"Unsupported batch '{batch_name}'")

    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    summary["status"] = "ok"
    write_json_report(output_root / f"{batch_name}_batch_summary.json", summary)
    print(f"== [BATCH DONE] {batch_name}: {len(summary['completed_cells'])} cells in {summary['elapsed_seconds']}s", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MorphServe Tier-1 Consolidation Batch Driver")
    ap.add_argument(
        "--batch",
        required=True,
        choices=(
            "b1_rate40_and_ps",
            "b2_rate35_and_abl35",
            "b3_slo_scale",
            "b4_bursty_cv",
            "r1_rate40_and_ps",
            "r2_rate35_and_abl35",
            "r3_slo_and_bursty",
            "osdi_w1a_rate40_paired",
            "osdi_w1b_rate40_sec",
            "osdi_w2_abl40_and_ps",
            "osdi_w3_rate35_and_abl35",
            "osdi_w4a_b2_and_slo",
            "osdi_w4b_bursty_and_seeds",
            "osdi_ab_hard_points",
            "osdi_ab_lowq_verify",
        ),
    )
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    args = ap.parse_args(argv)
    run_batch(args.batch, model_dir=args.model_dir, bench_root=args.bench_root, output_root=args.output_root, num_gpus=args.num_gpus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
