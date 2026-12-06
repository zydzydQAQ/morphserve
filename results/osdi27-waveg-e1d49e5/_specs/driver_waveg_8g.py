#!/usr/bin/env python3
"""Wave G 1x8 GPU symmetric controls driver (KAIROS_BUILD=e1d49e5).

Jobs:
  - `--job g1` (1x8 GPU, 35.0 GiB BAGEL quota, q=0.80, seed=2026, n=192/120):
      1. morphserve_guard_off : Crossfade default guard-OFF at 35 GiB
      2. prism_cow_guard_off  : Prism+CoW symmetric guard-OFF at 35 GiB
      3. prism_wt_guard_on    : Prism (WT) symmetric guard-ON at 35 GiB
  - `--job g2` (1x8 GPU, 40 GB BAGEL unconstrained, q=1.10, seed=2026, guard=OFF, n=264/165):
      1. full_morphserve_q110   : same-node Full Crossfade anchor (guard-OFF)
      2. no_m1_tripool_vmm_q110 : same-node canonical -VMM ablation (guard-OFF)
"""

from __future__ import annotations

import argparse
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
    compute_sustainable_qps_summary,
    load_main_mix_suite,
    local_tmp_base,
)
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
from morphserve.engine.config import (
    EnginePolicyConfig,
    build_ablation_configs,
    is_valid_policy_name,
)
from morphserve.engine.workload import build_time_window_suite

DEFAULT_MAX_USED_GIB = 850
DEFAULT_MAX_PCT = 85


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


def atomic_write_json(path: Path, data: dict[str, Any], *, max_used_gib: int, max_pct: int) -> Path:
    check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def copy_part_metadata(out_dir: Path, run_dir: Path, *, max_used_gib: int, max_pct: int) -> None:
    check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("BUILD_INFO.json", "runtime-facts.json"):
        src = run_dir / fn
        if src.is_file():
            shutil.copy2(src, out_dir / fn)


def post_policy_cleanup(tmp_tag: str, max_wait_s: float = 30.0) -> None:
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
            print(f"[WAVEG-8G-CLEAN] nvidia-smi check failed after {tmp_tag}: {exc}", flush=True)
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(1.0)
    joined = " | ".join(line.strip() for line in last_mem.splitlines())
    app_note = f" apps={last_apps!r}" if last_apps else " apps=none"
    print(f"[WAVEG-8G-CLEAN] after {tmp_tag}: {joined}{app_note}", flush=True)


def make_report(
    *,
    waveg_part: str,
    waveg_tag: str,
    cfg: EnginePolicyConfig,
    num_gpus: int,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
    gpu_memory_quota_mib: float | None,
    qps: float,
    total_sessions: int,
    compact_rows: list[dict[str, Any]],
    run_id: str,
    status_override: str | None = None,
    error_detail: str | None = None,
) -> dict[str, Any]:
    if status_override is not None:
        status = status_override
    else:
        status = (
            "ok"
            if (compact_rows and all(int(r.get("error_sessions", 1)) == 0 for r in compact_rows))
            else "check_failed"
        )
    rep: dict[str, Any] = {
        "schema": "morphserve.osdi27.m23_suite_a.v3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "waveg_part": waveg_part,
        "waveg_tag": waveg_tag,
        "kairos_run_id": run_id,
        "enable_dit_slo_preempt_guard": bool(cfg.enable_dit_slo_preempt_guard),
        "effective_policy_config": cfg.to_dict(),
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
        "seed": 2026,
        "sessions_by_qps": {str(float(qps)): int(total_sessions)},
        "ablation_sessions_per_point": 0,
        "ablation_design": "leave_one_out_vs_full_morphserve",
        "single_point_references": list(SINGLE_POINT_REFERENCE_POLICIES),
        "think_time_config": {
            "dist": v2_ov["think_time_dist"],
            "range_s": list(v2_ov["inter_turn_think_s_range"]),
            "median_s": v2_ov["think_time_median_s"],
            "sigma": v2_ov["think_time_sigma"],
        },
        "qps_points": [float(qps)],
        "ablation_qps": float(qps),
        "sustainable_qps_summary": compute_sustainable_qps_summary(compact_rows) if compact_rows else {},
        "qps_sweep": compact_rows,
        "ablations": [],
        "ablation_all_off_ref": None,
        "status": status,
    }
    if error_detail is not None:
        rep["error"] = error_detail
    return rep


def log_summary(part: str, tag: str, cfg: EnginePolicyConfig, qps: float, c: dict[str, Any]) -> None:
    qv = c.get("quota_verification") if isinstance(c.get("quota_verification"), dict) else {}
    print(
        f"[WAVEG-8G-SUMMARY] part={part} tag={tag} policy={cfg.policy_name} "
        f"guard={cfg.enable_dit_slo_preempt_guard} vmm={cfg.use_tripool_vmm} qps={qps:.2f} "
        f"sess_slo={c.get('joint_slo_attainment_pct')}% turn_slo={c.get('steady_turn_slo_attainment_pct')}% "
        f"tps={c.get('steady_turn_slo_goodput_rps')} "
        f"ar_slo={c.get('steady_ar_slo_attainment_pct')}%/{c.get('steady_turn_ar_slo_attainment_pct')}% "
        f"dit_slo={c.get('steady_dit_slo_attainment_pct')}%/{c.get('steady_turn_dit_slo_attainment_pct')}% "
        f"ttft_p95={c.get('ar_ttft_p95_ms')}ms tpot_p95={c.get('ar_tpot_p95_ms')}ms "
        f"dit_p95={c.get('dit_turn_p95_ms')}ms jct_p95={c.get('active_jct_p95_ms')}ms "
        f"all_jct_p95={c.get('all_session_active_jct_p95_ms')}ms "
        f"surv={c.get('steady_state_survival_pct')}% oom={c.get('steady_oom_sessions')}/{c.get('oom_sessions')} "
        f"err={c.get('error_sessions')} swaps={c.get('kv_host_swap_outs')} "
        f"carves={c.get('vmm_super_to_fine_carves')} coalesces={c.get('vmm_fine_to_super_coalesces')} "
        f"evict_kv={c.get('vmm_expert_evictions_for_kv')} evict_tr={c.get('vmm_expert_evictions_for_transient')} "
        f"reload_layers={c.get('vmm_expert_reload_layers')} "
        f"nvml_peak={c.get('peak_nvml_used_mib')}MiB quota_ok={qv.get('within_quota')} wall_s={c.get('wall_seconds')}",
        flush=True,
    )


def run_entries(
    *,
    part: str,
    model_dir: Path,
    bench_root: Path,
    out_dir: Path,
    run_dir: Path,
    run_id: str,
    num_gpus: int,
    min_steady_sessions: int,
    qps: float,
    quota_mib: float | None,
    v2_ov: dict[str, Any],
    entries: list[tuple[str, EnginePolicyConfig, dict[str, float] | None]],
    max_used_gib: int,
    max_pct: int,
) -> int:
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
        f"[WAVEG-8G-SUITE] part={part} name={suite.name} qps={qps:.2f} quota_mib={quota_mib} "
        f"n={len(suite.sessions)} warmup={suite.warmup_s} steady={suite.steady_s} cooldown={suite.cooldown_s}",
        flush=True,
    )
    copy_part_metadata(out_dir, run_dir, max_used_gib=max_used_gib, max_pct=max_pct)
    runner = BenchmarkRunner(model_dir=model_dir, bench_root=bench_root, tmp_root_base=local_tmp_base())
    failures = 0

    for idx, (tag, cfg, q_budget) in enumerate(entries, 1):
        used, pct = check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
        out_path = out_dir / tag / "m23-suite-a-report.json"
        tmp_tag = f"ms_waveg_{part}_{tag}"
        print(
            f"==== [{part} {idx}/{len(entries)}] START tag={tag} policy={cfg.policy_name} "
            f"guard={cfg.enable_dit_slo_preempt_guard} vmm={cfg.use_tripool_vmm} "
            f"quota={cfg.gpu_memory_quota_mib} /shared={used}G({pct}%) ====",
            flush=True,
        )
        try:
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
            compact["waveg_tag"] = tag
            compact["enable_dit_slo_preempt_guard"] = bool(cfg.enable_dit_slo_preempt_guard)
            compact["kairos_run_id"] = run_id
            if quota_mib is not None:
                _attach_quota_verification(compact, cfg, quota_mib, q_budget)
            rep = make_report(
                waveg_part=part,
                waveg_tag=tag,
                cfg=cfg,
                num_gpus=num_gpus,
                min_steady_sessions=min_steady_sessions,
                v2_ov=v2_ov,
                gpu_memory_quota_mib=quota_mib,
                qps=qps,
                total_sessions=len(suite.sessions),
                compact_rows=[compact],
                run_id=run_id,
            )
            atomic_write_json(out_path, rep, max_used_gib=max_used_gib, max_pct=max_pct)
            log_summary(part, tag, cfg, qps, compact)
            if int(compact.get("error_sessions", 0)) != 0:
                failures += 1
        except StorageStopLineError:
            raise
        except Exception as exc:
            failures += 1
            print(f"[WAVEG-8G-ERROR] part={part} tag={tag} exc={exc!r}\n{traceback.format_exc()}", flush=True)
            err_rep = make_report(
                waveg_part=part,
                waveg_tag=tag,
                cfg=cfg,
                num_gpus=num_gpus,
                min_steady_sessions=min_steady_sessions,
                v2_ov=v2_ov,
                gpu_memory_quota_mib=quota_mib,
                qps=qps,
                total_sessions=len(suite.sessions),
                compact_rows=[],
                run_id=run_id,
                status_override="exception",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
            atomic_write_json(out_path, err_rep, max_used_gib=max_used_gib, max_pct=max_pct)
        finally:
            post_policy_cleanup(tmp_tag)
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=("g1", "g2"), required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--min-steady-sessions", type=int, default=80)
    ap.add_argument("--max-used-gib", type=int, default=DEFAULT_MAX_USED_GIB)
    ap.add_argument("--max-pct", type=int, default=DEFAULT_MAX_PCT)
    args = ap.parse_args()

    v2_ov = _v2_time_window_policy_overrides(
        warmup_s=DEFAULT_WARMUP_S,
        steady_s=DEFAULT_STEADY_S,
        cooldown_s=DEFAULT_COOLDOWN_S,
    )

    if args.job == "g1":
        quota_mib = 35840.0
        qps = 0.80
        part = "g1_bagel35g_q080_guard_controls"
        specs = [
            ("morphserve_guard_off", "morphserve", False),
            ("prism_cow_guard_off", "prism_tetriserve_cow", False),
            ("prism_wt_guard_on", "prism_tetriserve_whole_turn", True),
        ]
        entries: list[tuple[str, EnginePolicyConfig, dict[str, float] | None]] = []
        for tag, pol, dit_guard in specs:
            if not is_valid_policy_name(pol):
                raise ValueError(f"Invalid preset: {pol}")
            cfg, q_budget = _policy_with_optional_bagel_quota(
                pol, num_gpus=args.num_gpus, base_ov=v2_ov, gpu_memory_quota_mib=quota_mib
            )
            cfg = cfg.with_overrides(enable_dit_slo_preempt_guard=bool(dit_guard))
            assert cfg.enable_dit_slo_preempt_guard is bool(dit_guard), f"guard mismatch on {tag}"
            assert cfg.gpu_memory_quota_mib == quota_mib, f"quota mismatch on {tag}"
            print(
                f"[WAVEG-8G-PRESET] part={part} tag={tag} policy={cfg.policy_name} "
                f"guard={cfg.enable_dit_slo_preempt_guard} vmm={cfg.use_tripool_vmm} "
                f"super={cfg.super_pool_mib} fine={cfg.fine_kv_pool_mib} ovf={cfg.allow_vmm_overflow} "
                f"quota={cfg.gpu_memory_quota_mib} pt_budget={q_budget.get('runtime_pytorch_budget_mib') if q_budget else None}",
                flush=True,
            )
            entries.append((tag, cfg, q_budget))
        failures = run_entries(
            part=part,
            model_dir=args.model_dir,
            bench_root=args.bench_root,
            out_dir=args.out_root / part,
            run_dir=args.run_dir,
            run_id=args.run_id,
            num_gpus=args.num_gpus,
            min_steady_sessions=args.min_steady_sessions,
            qps=qps,
            quota_mib=quota_mib,
            v2_ov=v2_ov,
            entries=entries,
            max_used_gib=args.max_used_gib,
            max_pct=args.max_pct,
        )
    else:
        qps = 1.10
        part = "g2_q110_vmm_ablation"
        full_cfg = EnginePolicyConfig.from_preset(
            "morphserve",
            num_gpus=args.num_gpus,
            enable_dit_slo_preempt_guard=False,
            **v2_ov,
        ).with_overrides(enable_dit_slo_preempt_guard=False)
        ab_map = dict(
            build_ablation_configs(
                num_gpus=args.num_gpus,
                enable_dit_slo_preempt_guard=False,
                **v2_ov,
            )
        )
        no_vmm_cfg = ab_map["no_m1_tripool_vmm"].with_overrides(enable_dit_slo_preempt_guard=False)
        diff = {k for k in full_cfg.to_dict() if full_cfg.to_dict()[k] != no_vmm_cfg.to_dict()[k]}
        assert diff == {"policy_name", "use_tripool_vmm", "use_expert_pager"}, f"unexpected diff: {sorted(diff)}"
        assert full_cfg.enable_dit_slo_preempt_guard is False and no_vmm_cfg.enable_dit_slo_preempt_guard is False
        assert full_cfg.gpu_memory_quota_mib is None and no_vmm_cfg.gpu_memory_quota_mib is None
        entries = [
            ("full_morphserve_q110", full_cfg, None),
            ("no_m1_tripool_vmm_q110", no_vmm_cfg, None),
        ]
        for tag, cfg, _ in entries:
            print(
                f"[WAVEG-8G-PRESET] part={part} tag={tag} policy={cfg.policy_name} "
                f"guard={cfg.enable_dit_slo_preempt_guard} vmm={cfg.use_tripool_vmm} "
                f"pager={cfg.use_expert_pager} quota={cfg.gpu_memory_quota_mib}",
                flush=True,
            )
        failures = run_entries(
            part=part,
            model_dir=args.model_dir,
            bench_root=args.bench_root,
            out_dir=args.out_root / part,
            run_dir=args.run_dir,
            run_id=args.run_id,
            num_gpus=args.num_gpus,
            min_steady_sessions=args.min_steady_sessions,
            qps=qps,
            quota_mib=None,
            v2_ov=v2_ov,
            entries=entries,
            max_used_gib=args.max_used_gib,
            max_pct=args.max_pct,
        )

    print(f"==== [WAVEG-8G job={args.job}] FINISHED total_failures={failures} ====", flush=True)
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
