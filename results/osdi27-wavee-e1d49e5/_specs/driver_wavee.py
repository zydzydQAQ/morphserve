#!/usr/bin/env python3
"""Wave E Single-Build Reconciliation benchmark driver (Suite-A v2 exact parity, KAIROS_BUILD=e1d49e5).

Jobs & Parts:
  - `--job e1` (1x8 GPU):
      e1_q080_40gb (x6 policies, q=0.80, seed=2026)
      e1_guard_3x2 (prism_cow guard OFF & ON, q=[0.40, 1.10], seed=2026)
      e1_q015_025  (morphserve/prism_wt/prism_cow guard=OFF, q=[0.15, 0.25], seed=2026)
  - `--job e2` (1x8 GPU):
      e2_q040_guard_off_3seed (morphserve x3, prism_cow x3, prism_wt seed=2026, q=0.40, guard=OFF)
      e2_loo_q040             (6 LOO ablations at q=0.40, seed=2026, guard=OFF)
  - `--job e1_resume` (1x8 GPU, balanced resume after mid-wave storage stop):
      e1_q080_40gb (--resume skips verified 5/6 on gpu06, runs static_nccl_fission_kvswap)
      e1_q015_025  (all 3 policies x 2 QPS on the same physical node, ~61 min)
  - `--job e2_resume` (1x8 GPU, balanced resume in parallel with e1_resume):
      e2_loo_q040  (same-node full_morphserve anchor + all 6 LOO ablations at q=0.40, seed=2026, guard=OFF)
      e1_guard_3x2 (prism_cow guard OFF & ON at q=[0.40, 1.10], seed=2026, on the same node)
"""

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
from morphserve.engine.config import (
    EnginePolicyConfig,
    build_ablation_configs,
    is_valid_policy_name,
)
from morphserve.engine.workload import build_time_window_suite

DEFAULT_MAX_USED_GIB = 850
DEFAULT_MAX_PCT = 85


class StorageStopLineError(RuntimeError):
    """Hard storage stop-line breach; must never be swallowed by per-policy error handlers."""


def check_shared_storage(
    shared_root: str = "/shared",
    max_used_gib: int = DEFAULT_MAX_USED_GIB,
    max_pct: int = DEFAULT_MAX_PCT,
) -> tuple[int, int]:
    """Fail closed when shared storage exceeds max_used_gib or reaches max_pct (matches kairos_queue.py)."""
    out = subprocess.check_output(["df", "-BG", shared_root], text=True).splitlines()[-1].split()
    used = int(out[2].rstrip("G"))
    pct = int(out[4].rstrip("%"))
    if used > int(max_used_gib) or pct >= int(max_pct):
        raise StorageStopLineError(
            f"shared storage stop line reached on {shared_root}: used={used}G pct={pct}% "
            f"(limit <= {max_used_gib}G and < {max_pct}%)"
        )
    return used, pct


def _is_under_shared(path: Path, shared_root: str = "/shared") -> bool:
    try:
        path.resolve().relative_to(Path(shared_root).resolve())
        return True
    except ValueError:
        return str(path).startswith(shared_root.rstrip("/") + "/")


def atomic_write_json(
    path: Path,
    data: dict[str, Any],
    *,
    shared_root: str = "/shared",
    max_used_gib: int = DEFAULT_MAX_USED_GIB,
    max_pct: int = DEFAULT_MAX_PCT,
) -> Path:
    if _is_under_shared(path, shared_root):
        check_shared_storage(shared_root=shared_root, max_used_gib=max_used_gib, max_pct=max_pct)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def write_part_metadata(
    out_dir: Path,
    *,
    run_dir: Path | None,
    run_id: str | None,
    shared_root: str = "/shared",
    max_used_gib: int = DEFAULT_MAX_USED_GIB,
    max_pct: int = DEFAULT_MAX_PCT,
) -> None:
    """Lazily persist BUILD_INFO.json and runtime-facts.json ONLY when a part actually executes.

    - If `out_dir` has NO prior `m23-suite-a-report.json` reports (e.g., an earlier job aborted
      before executing this part), atomically overwrite stale `BUILD_INFO.json`/`runtime-facts.json`
      so the directory reflects the job that actually produced its results.
    - If `out_dir` ALREADY has prior reports (e.g., `e1_q080_40gb` with 5/6 completed on gpu06),
      preserve existing `runtime-facts.json` intact and write job-scoped `runtime-facts-<run_id>.json`.
    """
    if run_dir is None:
        return
    if _is_under_shared(out_dir, shared_root):
        check_shared_storage(shared_root=shared_root, max_used_gib=max_used_gib, max_pct=max_pct)
    out_dir.mkdir(parents=True, exist_ok=True)
    has_prior_reports = any(out_dir.rglob("m23-suite-a-report.json"))
    src_build = run_dir / "BUILD_INFO.json"
    if src_build.is_file():
        dst_build = out_dir / "BUILD_INFO.json"
        if not has_prior_reports or not dst_build.is_file():
            shutil.copy2(src_build, dst_build)
    src_rf = run_dir / "runtime-facts.json"
    if src_rf.is_file():
        dst_rf = out_dir / "runtime-facts.json"
        if not has_prior_reports or not dst_rf.is_file():
            shutil.copy2(src_rf, dst_rf)
        elif run_id:
            dst_rf_scoped = out_dir / f"runtime-facts-{run_id}.json"
            shutil.copy2(src_rf, dst_rf_scoped)


def _qps_key(q: float) -> float:
    return round(float(q), 4)


def load_existing_valid_qps_rows(
    out_path: Path,
    *,
    expected_qps: list[float],
    expected_seed: int,
    expected_dit_guard: bool,
    expected_policy_name: str,
) -> dict[float, dict[str, Any]]:
    """Return validated already-completed QPS rows from an existing report (empty dict if missing/invalid)."""
    if not out_path.is_file():
        return {}
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    if data.get("schema") != "morphserve.osdi27.m23_suite_a.v3":
        return {}
    if int(data.get("seed", -1)) != int(expected_seed):
        return {}
    if bool(data.get("enable_dit_slo_preempt_guard")) is not bool(expected_dit_guard):
        return {}
    wanted = {_qps_key(q) for q in expected_qps}
    valid_by_q: dict[float, dict[str, Any]] = {}
    for row in data.get("qps_sweep") or []:
        if not isinstance(row, dict):
            continue
        if row.get("policy_name") != expected_policy_name:
            continue
        if int(row.get("error_sessions", 1)) != 0:
            continue
        if row.get("offered_qps") is None:
            continue
        if int(row.get("seed", expected_seed)) != int(expected_seed):
            continue
        if "enable_dit_slo_preempt_guard" in row and bool(row["enable_dit_slo_preempt_guard"]) is not bool(expected_dit_guard):
            continue
        qk = _qps_key(float(row["offered_qps"]))
        if qk in wanted:
            valid_by_q[qk] = row
    return valid_by_q


def is_existing_seeded_report_valid(
    out_path: Path,
    *,
    expected_qps: float,
    expected_seed: int,
    expected_dit_guard: bool,
    expected_policy_name: str,
) -> bool:
    if not out_path.is_file():
        return False
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, dict) or data.get("status") != "ok":
        return False
    valid = load_existing_valid_qps_rows(
        out_path,
        expected_qps=[expected_qps],
        expected_seed=expected_seed,
        expected_dit_guard=expected_dit_guard,
        expected_policy_name=expected_policy_name,
    )
    return _qps_key(expected_qps) in valid


def build_seeded_suite(
    raw_main: WorkloadSuite,
    qps: float,
    burst_deltas: list[float],
    gentd_deltas: list[float],
    seed: int,
    min_steady_sessions: int = 80,
) -> WorkloadSuite:
    """Construct Suite-A v2 time-window suite matching Wave D / wave_c1 / run_w23_3seed.py verbatim."""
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


def build_preset_policy(
    preset: str,
    *,
    num_gpus: int,
    v2_ov: dict[str, Any],
    dit_guard: bool | None,
) -> EnginePolicyConfig:
    if not is_valid_policy_name(preset):
        raise ValueError(f"Invalid policy preset: {preset}")
    if dit_guard is not None:
        cfg = EnginePolicyConfig.from_preset(
            preset,
            num_gpus=num_gpus,
            enable_dit_slo_preempt_guard=bool(dit_guard),
            **v2_ov,
        ).with_overrides(enable_dit_slo_preempt_guard=bool(dit_guard))
        if cfg.enable_dit_slo_preempt_guard is not bool(dit_guard):
            raise AssertionError(
                f"dit_guard override failed for preset={preset}: got {cfg.enable_dit_slo_preempt_guard}, expected {dit_guard}"
            )
    else:
        cfg = EnginePolicyConfig.from_preset(preset, num_gpus=num_gpus, **v2_ov)
    if cfg.gpu_memory_quota_mib is not None or cfg.gpu_memory_fraction is not None:
        raise AssertionError(
            f"Unexpected memory cap on 40GB run for preset={preset}: "
            f"quota={cfg.gpu_memory_quota_mib} frac={cfg.gpu_memory_fraction}"
        )
    return cfg


def build_loo_policies(
    *,
    num_gpus: int,
    v2_ov: dict[str, Any],
    include_full_anchor: bool = False,
) -> list[tuple[str, str, EnginePolicyConfig]]:
    """Build exact 6 Fig. 8 LOO ablations (and optional same-node Full anchor) from canonical C++ `build_ablation_configs` with guard=OFF."""
    full_ref = build_preset_policy("morphserve", num_gpus=num_gpus, v2_ov=v2_ov, dit_guard=False)
    full_dict = full_ref.to_dict()
    ab_map = dict(
        build_ablation_configs(
            num_gpus=num_gpus,
            enable_dit_slo_preempt_guard=False,
            **v2_ov,
        )
    )
    specs: list[tuple[str, str, set[str], dict[str, Any]]] = [
        (
            "no_m4_preemption",
            "no_m4_layer_chunk",
            {"policy_name", "preemption_mode"},
            {"preemption_mode": "non_preemptive"},
        ),
        (
            "no_cow_only",
            "no_cow_only",
            {"policy_name", "use_cow_cfg", "use_gpu_loopback"},
            {"use_cow_cfg": False, "use_gpu_loopback": True},
        ),
        (
            "no_loopback_only",
            "no_loopback_only",
            {"policy_name", "use_cow_cfg", "use_gpu_loopback"},
            {"use_cow_cfg": True, "use_gpu_loopback": False},
        ),
        (
            "no_ar_coalesce",
            "no_ar_coalesce",
            {"policy_name", "max_ar_batch_size"},
            {"max_ar_batch_size": 1},
        ),
        (
            "no_m2_dualpath",
            "no_m2_dual_path",
            {"policy_name", "routing_mode", "enable_work_stealing"},
            {"routing_mode": "sticky_least_loaded", "enable_work_stealing": False},
        ),
        (
            "no_m1_tripool_vmm",
            "no_m1_tripool_vmm",
            {"policy_name", "use_tripool_vmm", "use_expert_pager"},
            {"use_tripool_vmm": False, "use_expert_pager": False},
        ),
    ]
    out: list[tuple[str, str, EnginePolicyConfig]] = []
    if include_full_anchor:
        if "full_morphserve" in ab_map:
            full_ab = ab_map["full_morphserve"].with_overrides(enable_dit_slo_preempt_guard=False)
            if full_ab.to_dict() != full_dict:
                raise AssertionError("full_morphserve from build_ablation_configs differs from morphserve(guard=OFF)")
        out.append(("full_morphserve", "full_morphserve", full_ref))
    for tag, canonical_key, exp_diff_keys, exp_vals in specs:
        if canonical_key not in ab_map:
            raise KeyError(f"Missing canonical ablation key {canonical_key!r} in build_ablation_configs")
        cfg = ab_map[canonical_key].with_overrides(enable_dit_slo_preempt_guard=False)
        if cfg.enable_dit_slo_preempt_guard is not False:
            raise AssertionError(f"LOO ablation {tag} failed guard=False assertion")
        if cfg.gpu_memory_quota_mib is not None or cfg.gpu_memory_fraction is not None:
            raise AssertionError(f"LOO ablation {tag} has unexpected memory cap")
        cfg_dict = cfg.to_dict()
        diff_keys = {k for k in full_dict if full_dict[k] != cfg_dict[k]}
        if diff_keys != exp_diff_keys:
            raise AssertionError(
                f"LOO ablation {tag} ({canonical_key}) diff mismatch vs full_morphserve(guard=OFF): "
                f"got {sorted(diff_keys)} expected {sorted(exp_diff_keys)}"
            )
        for k, v in exp_vals.items():
            if getattr(cfg, k) != v:
                raise AssertionError(f"LOO ablation {tag}: {k}={getattr(cfg, k)!r} != {v!r}")
        if tag == "no_cow_only":
            assert (cfg.eff_use_cow_cfg, cfg.eff_use_gpu_loopback) == (False, True)
        elif tag == "no_loopback_only":
            assert (cfg.eff_use_cow_cfg, cfg.eff_use_gpu_loopback, cfg.enable_speculative_loopback) == (
                True,
                False,
                False,
            )
        out.append((tag, canonical_key, cfg))
    return out


def log_preset(part: str, tag: str, cfg: EnginePolicyConfig) -> None:
    print(
        f"[WAVEE-PRESET] part={part} tag={tag} policy={cfg.policy_name} routing={cfg.routing_mode} "
        f"ws={cfg.enable_work_stealing} preempt={cfg.preemption_mode} "
        f"dit_guard={cfg.enable_dit_slo_preempt_guard} vmm={cfg.use_tripool_vmm} "
        f"kv_vmm_only={cfg.kv_vmm_only} pager={cfg.use_expert_pager} "
        f"cow_loop={cfg.use_module3_cow_loopback} eff_cow={cfg.eff_use_cow_cfg} "
        f"eff_loopback={cfg.eff_use_gpu_loopback} max_ar_batch={cfg.max_ar_batch_size} "
        f"idle_swap={cfg.use_idle_kv_swap} pacer={cfg.use_h2d_pacer} numa={cfg.use_shared_numa_mirror} "
        f"cost={cfg.cost_model_mode} k_ar={cfg.slo_scale_k} k_dit={cfg.dit_slo_scale_k} "
        f"tpot_slo={cfg.ar_tpot_slo_ms} quota={cfg.gpu_memory_quota_mib}",
        flush=True,
    )


def assert_only_guard_diff(label: str, cfg_off: EnginePolicyConfig, cfg_on: EnginePolicyConfig) -> None:
    d_off, d_on = cfg_off.to_dict(), cfg_on.to_dict()
    diff = {k for k in d_off if d_off[k] != d_on[k]}
    if diff != {"enable_dit_slo_preempt_guard"} or d_off["enable_dit_slo_preempt_guard"] is not False or d_on["enable_dit_slo_preempt_guard"] is not True:
        raise AssertionError(f"Guard pair check failed for {label}: diff={sorted(diff)}")


def make_suite_a_report(
    *,
    wavee_part: str,
    wavee_tag: str,
    cfg: EnginePolicyConfig,
    num_gpus: int,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
    qps_points: list[float],
    sessions_by_qps: dict[str, int],
    qps_sweep_results: list[dict[str, Any]],
    seed: int,
    canonical_ablation_key: str | None = None,
    kairos_run_id: str | None = None,
    status_override: str | None = None,
    error_detail: str | None = None,
) -> dict[str, Any]:
    ok_rows = [r for r in qps_sweep_results if "policy_name" in r and "offered_qps" in r]
    if status_override is not None:
        status = status_override
    else:
        have_all_qps = {_qps_key(float(r["offered_qps"])) for r in ok_rows} >= {_qps_key(q) for q in qps_points}
        status = (
            "ok"
            if (ok_rows and have_all_qps and all(int(r.get("error_sessions", 1)) == 0 for r in ok_rows))
            else "check_failed"
        )
    rep: dict[str, Any] = {
        "schema": "morphserve.osdi27.m23_suite_a.v3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "wavee_part": wavee_part,
        "wavee_tag": wavee_tag,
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
        "ablation_qps": 0.4,
        "sustainable_qps_summary": compute_sustainable_qps_summary(ok_rows) if ok_rows else {},
        "qps_sweep": qps_sweep_results,
        "ablations": [],
        "ablation_all_off_ref": None,
        "status": status,
    }
    if canonical_ablation_key is not None:
        rep["canonical_ablation_key"] = canonical_ablation_key
    if kairos_run_id:
        rep["kairos_run_id"] = kairos_run_id
    if error_detail is not None:
        rep["error"] = error_detail
    return rep


def log_summary_line(part: str, tag: str, cfg: EnginePolicyConfig, seed: int, qps: float, c: dict[str, Any]) -> None:
    print(
        f"[WAVEE-SUMMARY] part={part} tag={tag} policy={cfg.policy_name} "
        f"dit_guard={cfg.enable_dit_slo_preempt_guard} seed={seed} qps={qps:.2f} "
        f"sess_slo={c.get('joint_slo_attainment_pct')}% "
        f"turn_slo={c.get('steady_turn_slo_attainment_pct')}% "
        f"turn_tps={c.get('steady_turn_goodput_tps')} "
        f"ar_slo={c.get('steady_ar_slo_attainment_pct')}%/{c.get('steady_turn_ar_slo_attainment_pct')}% "
        f"dit_slo={c.get('steady_dit_slo_attainment_pct')}%/{c.get('steady_turn_dit_slo_attainment_pct')}% "
        f"ttft_p95={c.get('ar_ttft_p95_ms')}ms ttft_p99={c.get('ar_ttft_p99_ms')}ms "
        f"tpot_p95={c.get('ar_tpot_p95_ms')}ms dit_p95={c.get('dit_turn_p95_ms')}ms "
        f"jct_p95={c.get('active_jct_p95_ms')}ms all_jct_p95={c.get('all_session_active_jct_p95_ms')}ms "
        f"swaps={c.get('kv_host_swap_outs')} coalesces={c.get('vmm_fine_to_super_coalesces')} "
        f"oom={c.get('steady_oom_sessions')}/{c.get('oom_sessions')} err={c.get('error_sessions')} "
        f"steady_n={c.get('steady_state_sessions')} shmem_gib={c.get('host_shmem_delta_gib')} "
        f"win=[{c.get('steady_window_start_s')},{c.get('steady_window_end_s')}] "
        f"wall_s={c.get('wall_seconds')}",
        flush=True,
    )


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
    last_mem = ""
    last_apps = ""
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
            mibs: list[int] = []
            for ln in mem.splitlines():
                parts = ln.split(",")
                if len(parts) >= 2:
                    tok = parts[1].strip().split()[0]
                    try:
                        mibs.append(int(tok))
                    except ValueError:
                        pass
            if not apps and mibs and max(mibs) <= 10:
                break
        except Exception as exc:
            print(f"[WAVEE-GPU-CLEAN] nvidia-smi check failed after {tmp_tag}: {exc}", flush=True)
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(1.0)

    joined = " | ".join(line.strip() for line in last_mem.splitlines())
    app_note = f" apps={last_apps!r}" if last_apps else " apps=none"
    print(f"[WAVEE-GPU-CLEAN] after {tmp_tag}: {joined}{app_note}", flush=True)


def run_qps_sweep_group(
    *,
    part: str,
    runner: BenchmarkRunner,
    raw_main: WorkloadSuite,
    burst_deltas: list[float],
    gentd_deltas: list[float],
    out_dir: Path,
    entries: list[tuple[str, EnginePolicyConfig, str | None]],
    qps_points: list[float],
    seed: int,
    num_gpus: int,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
    resume: bool = False,
    run_dir: Path | None = None,
    run_id: str | None = None,
    max_used_gib: int = DEFAULT_MAX_USED_GIB,
    max_pct: int = DEFAULT_MAX_PCT,
) -> int:
    """Run policies sequentially on ONE node across `qps_points` (1 warm engine per policy, full failure isolation)."""
    failures = 0
    suites_by_qps = {
        float(q): build_seeded_suite(raw_main, float(q), burst_deltas, gentd_deltas, seed, min_steady_sessions)
        for q in qps_points
    }
    sessions_by_qps = {str(float(q)): len(suites_by_qps[float(q)].sessions) for q in qps_points}
    for q in qps_points:
        su = suites_by_qps[float(q)]
        print(
            f"[WAVEE-SUITE] part={part} qps={q:.2f} seed={seed} name={su.name} "
            f"n={len(su.sessions)} warmup={su.warmup_s} steady={su.steady_s} cooldown={su.cooldown_s} "
            f"span={su.arrival_duration_s}",
            flush=True,
        )

    part_meta_written = False
    for idx, (tag, cfg, canonical_ab_key) in enumerate(entries, 1):
        out_path = out_dir / tag / "m23-suite-a-report.json"
        existing_by_q: dict[float, dict[str, Any]] = {}
        if resume:
            existing_by_q = load_existing_valid_qps_rows(
                out_path,
                expected_qps=qps_points,
                expected_seed=seed,
                expected_dit_guard=bool(cfg.enable_dit_slo_preempt_guard),
                expected_policy_name=cfg.policy_name,
            )
        pending_q = [float(q) for q in qps_points if _qps_key(q) not in existing_by_q]
        if not pending_q:
            print(
                f"==== [{part} {idx}/{len(entries)}] SKIP-OK tag={tag} policy={cfg.policy_name} "
                f"dit_guard={cfg.enable_dit_slo_preempt_guard} qps_points={qps_points} seed={seed} ====",
                flush=True,
            )
            continue

        used, pct = check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
        if not part_meta_written:
            write_part_metadata(
                out_dir,
                run_dir=run_dir,
                run_id=run_id,
                max_used_gib=max_used_gib,
                max_pct=max_pct,
            )
            part_meta_written = True

        print(
            f"==== [{part} {idx}/{len(entries)}] START tag={tag} policy={cfg.policy_name} "
            f"dit_guard={cfg.enable_dit_slo_preempt_guard} pending_qps={pending_q} "
            f"cached_qps={sorted(existing_by_q.keys())} seed={seed} /shared={used}G({pct}%) ====",
            flush=True,
        )
        collected_by_q: dict[float, dict[str, Any]] = dict(existing_by_q)

        def _ordered_collected() -> list[dict[str, Any]]:
            return [collected_by_q[_qps_key(q)] for q in qps_points if _qps_key(q) in collected_by_q]

        errors: list[str] = []
        attempt = 0
        while pending_q:
            check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
            attempt += 1
            tmp_tag = f"ms_wavee_{part}_{tag}_a{attempt}"
            batch_failed_mid = False
            try:
                with runner.session(cfg, tmp_tag=tmp_tag) as sess:
                    while pending_q:
                        used_q, pct_q = check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
                        q = pending_q[0]
                        suite = suites_by_qps[q]
                        print(
                            f"[WAVEE-SUBRUN] part={part} tag={tag} qps={q:.2f} seed={seed} "
                            f"/shared={used_q}G({pct_q}%)",
                            flush=True,
                        )
                        try:
                            _, compact = sess.run_compact(
                                suite,
                                target_qps=float(q),
                                run_options=_window_run_opts(suite),
                                max_error_samples=5,
                                include_cdf_outcomes=True,
                                include_failed_sessions=True,
                                attach_init_shmem=True,
                            )
                            compact["seed"] = int(seed)
                            compact["wavee_tag"] = tag
                            compact["enable_dit_slo_preempt_guard"] = bool(cfg.enable_dit_slo_preempt_guard)
                            if run_id:
                                compact["kairos_run_id"] = run_id
                            if canonical_ab_key is not None:
                                compact["ablation_name"] = tag
                                compact["canonical_ablation_key"] = canonical_ab_key
                            collected_by_q[_qps_key(q)] = compact
                            if int(compact.get("error_sessions", 0)) != 0:
                                failures += 1
                            report = make_suite_a_report(
                                wavee_part=part,
                                wavee_tag=tag,
                                cfg=cfg,
                                num_gpus=num_gpus,
                                min_steady_sessions=min_steady_sessions,
                                v2_ov=v2_ov,
                                qps_points=[float(x) for x in qps_points],
                                sessions_by_qps=sessions_by_qps,
                                qps_sweep_results=_ordered_collected(),
                                seed=seed,
                                canonical_ablation_key=canonical_ab_key,
                                kairos_run_id=run_id,
                                status_override=("check_failed" if errors else None),
                                error_detail=("; ".join(errors) if errors else None),
                            )
                            atomic_write_json(out_path, report, max_used_gib=max_used_gib, max_pct=max_pct)
                            log_summary_line(part, tag, cfg, seed, q, compact)
                            pending_q.pop(0)
                        except StorageStopLineError:
                            raise
                        except Exception as exc:
                            failures += 1
                            tb = traceback.format_exc()
                            print(
                                f"[WAVEE-ERROR] part={part} tag={tag} policy={cfg.policy_name} "
                                f"seed={seed} qps={q:.2f} exc={exc!r}\n{tb}",
                                flush=True,
                            )
                            errors.append(f"q={q}: {type(exc).__name__}: {exc}")
                            report = make_suite_a_report(
                                wavee_part=part,
                                wavee_tag=tag,
                                cfg=cfg,
                                num_gpus=num_gpus,
                                min_steady_sessions=min_steady_sessions,
                                v2_ov=v2_ov,
                                qps_points=[float(x) for x in qps_points],
                                sessions_by_qps=sessions_by_qps,
                                qps_sweep_results=_ordered_collected(),
                                seed=seed,
                                canonical_ablation_key=canonical_ab_key,
                                status_override="exception",
                                error_detail="; ".join(errors),
                            )
                            atomic_write_json(out_path, report, max_used_gib=max_used_gib, max_pct=max_pct)
                            pending_q.pop(0)
                            batch_failed_mid = True
                            break
            except StorageStopLineError:
                raise
            except Exception as exc:
                failures += 1
                tb = traceback.format_exc()
                print(
                    f"[WAVEE-ERROR] part={part} tag={tag} policy={cfg.policy_name} "
                    f"session_init_or_teardown exc={exc!r}\n{tb}",
                    flush=True,
                )
                errors.append(f"session_error: {type(exc).__name__}: {exc}")
                report = make_suite_a_report(
                    wavee_part=part,
                    wavee_tag=tag,
                    cfg=cfg,
                    num_gpus=num_gpus,
                    min_steady_sessions=min_steady_sessions,
                    v2_ov=v2_ov,
                    qps_points=[float(x) for x in qps_points],
                    sessions_by_qps=sessions_by_qps,
                    qps_sweep_results=_ordered_collected(),
                    seed=seed,
                    canonical_ablation_key=canonical_ab_key,
                    status_override="exception",
                    error_detail="; ".join(errors),
                )
                atomic_write_json(out_path, report, max_used_gib=max_used_gib, max_pct=max_pct)
                pending_q.clear()
            finally:
                post_policy_cleanup(tmp_tag)
            if not batch_failed_mid:
                break
    return failures


def run_seeded_group(
    *,
    part: str,
    runner: BenchmarkRunner,
    raw_main: WorkloadSuite,
    burst_deltas: list[float],
    gentd_deltas: list[float],
    out_dir: Path,
    entries: list[tuple[str, EnginePolicyConfig, list[int]]],
    qps: float,
    num_gpus: int,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
    resume: bool = False,
    run_dir: Path | None = None,
    run_id: str | None = None,
    max_used_gib: int = DEFAULT_MAX_USED_GIB,
    max_pct: int = DEFAULT_MAX_PCT,
) -> int:
    """Run policies sequentially across specified seeds (1 warm engine per policy, full failure isolation)."""
    failures = 0
    all_seeds = sorted({s for _, _, sl in entries for s in sl})
    suites_by_seed = {
        s: build_seeded_suite(raw_main, qps, burst_deltas, gentd_deltas, s, min_steady_sessions)
        for s in all_seeds
    }
    for s in all_seeds:
        su = suites_by_seed[s]
        print(
            f"[WAVEE-SUITE] part={part} qps={qps:.2f} seed={s} name={su.name} "
            f"n={len(su.sessions)} warmup={su.warmup_s} steady={su.steady_s} cooldown={su.cooldown_s} "
            f"span={su.arrival_duration_s}",
            flush=True,
        )

    part_meta_written = False
    for idx, (tag, cfg, seeds) in enumerate(entries, 1):
        pending = [
            s
            for s in seeds
            if not (
                resume
                and is_existing_seeded_report_valid(
                    out_dir / tag / f"seed_{s}" / "m23-suite-a-report.json",
                    expected_qps=qps,
                    expected_seed=s,
                    expected_dit_guard=bool(cfg.enable_dit_slo_preempt_guard),
                    expected_policy_name=cfg.policy_name,
                )
            )
        ]
        if not pending:
            print(
                f"==== [{part} {idx}/{len(entries)}] SKIP-OK tag={tag} policy={cfg.policy_name} "
                f"dit_guard={cfg.enable_dit_slo_preempt_guard} qps={qps:.2f} seeds={seeds} ====",
                flush=True,
            )
            continue

        used, pct = check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
        if not part_meta_written:
            write_part_metadata(
                out_dir,
                run_dir=run_dir,
                run_id=run_id,
                max_used_gib=max_used_gib,
                max_pct=max_pct,
            )
            part_meta_written = True

        print(
            f"==== [{part} {idx}/{len(entries)}] START tag={tag} policy={cfg.policy_name} "
            f"dit_guard={cfg.enable_dit_slo_preempt_guard} qps={qps:.2f} pending_seeds={pending} "
            f"/shared={used}G({pct}%) ====",
            flush=True,
        )
        attempt = 0
        while pending:
            check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
            attempt += 1
            tmp_tag = f"ms_wavee_{part}_{tag}_a{attempt}"
            batch_failed_mid = False
            try:
                with runner.session(cfg, tmp_tag=tmp_tag) as sess:
                    while pending:
                        used_s, pct_s = check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
                        seed = pending[0]
                        suite = suites_by_seed[seed]
                        out_path = out_dir / tag / f"seed_{seed}" / "m23-suite-a-report.json"
                        print(
                            f"[WAVEE-SUBRUN] part={part} tag={tag} qps={qps:.2f} seed={seed} "
                            f"/shared={used_s}G({pct_s}%)",
                            flush=True,
                        )
                        try:
                            _, compact = sess.run_compact(
                                suite,
                                target_qps=float(qps),
                                run_options=_window_run_opts(suite),
                                max_error_samples=5,
                                include_cdf_outcomes=True,
                                include_failed_sessions=True,
                                attach_init_shmem=True,
                            )
                            compact["seed"] = int(seed)
                            compact["wavee_tag"] = tag
                            compact["enable_dit_slo_preempt_guard"] = bool(cfg.enable_dit_slo_preempt_guard)
                            if run_id:
                                compact["kairos_run_id"] = run_id
                            report = make_suite_a_report(
                                wavee_part=part,
                                wavee_tag=tag,
                                cfg=cfg,
                                num_gpus=num_gpus,
                                min_steady_sessions=min_steady_sessions,
                                v2_ov=v2_ov,
                                qps_points=[float(qps)],
                                sessions_by_qps={str(float(qps)): len(suite.sessions)},
                                qps_sweep_results=[compact],
                                seed=seed,
                                kairos_run_id=run_id,
                            )
                            atomic_write_json(out_path, report, max_used_gib=max_used_gib, max_pct=max_pct)
                            log_summary_line(part, tag, cfg, seed, qps, compact)
                            if int(compact.get("error_sessions", 0)) != 0:
                                failures += 1
                            pending.pop(0)
                        except StorageStopLineError:
                            raise
                        except Exception as exc:
                            failures += 1
                            tb = traceback.format_exc()
                            print(
                                f"[WAVEE-ERROR] part={part} tag={tag} policy={cfg.policy_name} "
                                f"seed={seed} qps={qps:.2f} exc={exc!r}\n{tb}",
                                flush=True,
                            )
                            err_report = make_suite_a_report(
                                wavee_part=part,
                                wavee_tag=tag,
                                cfg=cfg,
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
                            atomic_write_json(out_path, err_report, max_used_gib=max_used_gib, max_pct=max_pct)
                            pending.pop(0)
                            batch_failed_mid = True
                            break
            except StorageStopLineError:
                raise
            except Exception as exc:
                failures += 1
                tb = traceback.format_exc()
                print(
                    f"[WAVEE-ERROR] part={part} tag={tag} policy={cfg.policy_name} "
                    f"session_init_or_teardown exc={exc!r}\n{tb}",
                    flush=True,
                )
                for seed in pending:
                    suite = suites_by_seed[seed]
                    out_path = out_dir / tag / f"seed_{seed}" / "m23-suite-a-report.json"
                    if not out_path.is_file():
                        err_report = make_suite_a_report(
                            wavee_part=part,
                            wavee_tag=tag,
                            cfg=cfg,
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
                        atomic_write_json(out_path, err_report, max_used_gib=max_used_gib, max_pct=max_pct)
                pending.clear()
            finally:
                post_policy_cleanup(tmp_tag)
            if not batch_failed_mid:
                break
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=("e1", "e2", "e1_resume", "e2_resume"), required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--min-steady-sessions", type=int, default=80)
    ap.add_argument("--resume", action="store_true", help="Skip already-verified ok sub-runs under out-root")
    ap.add_argument("--parts", type=str, default="", help="Optional comma-separated subset of parts to run")
    ap.add_argument("--max-used-gib", type=int, default=DEFAULT_MAX_USED_GIB)
    ap.add_argument("--max-pct", type=int, default=DEFAULT_MAX_PCT)
    args = ap.parse_args()

    effective_resume = bool(args.resume or args.job in ("e1_resume", "e2_resume"))
    selected_parts = {p.strip() for p in args.parts.split(",") if p.strip()} if args.parts else None

    v2_ov = _v2_time_window_policy_overrides(
        warmup_s=DEFAULT_WARMUP_S,
        steady_s=DEFAULT_STEADY_S,
        cooldown_s=DEFAULT_COOLDOWN_S,
    )

    raw_main = load_main_mix_suite(args.bench_root)
    burst_deltas, gentd_deltas = _load_dual_traces(args.bench_root)
    runner = BenchmarkRunner(
        model_dir=args.model_dir,
        bench_root=args.bench_root,
        tmp_root_base=local_tmp_base(),
    )

    # Construct and strictly verify canonical presets once up front.
    ms_off = build_preset_policy("morphserve", num_gpus=args.num_gpus, v2_ov=v2_ov, dit_guard=False)
    ms_on = build_preset_policy("morphserve", num_gpus=args.num_gpus, v2_ov=v2_ov, dit_guard=True)
    pwt_off = build_preset_policy("prism_tetriserve_whole_turn", num_gpus=args.num_gpus, v2_ov=v2_ov, dit_guard=False)
    pcow_off = build_preset_policy("prism_tetriserve_cow", num_gpus=args.num_gpus, v2_ov=v2_ov, dit_guard=False)
    pcow_on = build_preset_policy("prism_tetriserve_cow", num_gpus=args.num_gpus, v2_ov=v2_ov, dit_guard=True)
    mono = build_preset_policy("monolithic_kv_swap", num_gpus=args.num_gpus, v2_ov=v2_ov, dit_guard=None)
    fiss = build_preset_policy("static_nccl_fission_kvswap", num_gpus=args.num_gpus, v2_ov=v2_ov, dit_guard=None)

    assert_only_guard_diff("morphserve", ms_off, ms_on)
    assert_only_guard_diff("prism_tetriserve_cow", pcow_off, pcow_on)
    assert mono.enable_dit_slo_preempt_guard is False
    assert fiss.enable_dit_slo_preempt_guard is False

    e1a_entries: list[tuple[str, EnginePolicyConfig, str | None]] = [
        ("morphserve_guard_off", ms_off, None),
        ("morphserve_guard_on", ms_on, None),
        ("prism_wt_guard_off", pwt_off, None),
        ("prism_cow_guard_off", pcow_off, None),
        ("monolithic_kv_swap", mono, None),
        ("static_nccl_fission_kvswap", fiss, None),
    ]
    e1b_entries: list[tuple[str, EnginePolicyConfig, str | None]] = [
        ("prism_cow_guard_off", pcow_off, None),
        ("prism_cow_guard_on", pcow_on, None),
    ]
    e1c_entries: list[tuple[str, EnginePolicyConfig, str | None]] = [
        ("morphserve_guard_off", ms_off, None),
        ("prism_wt_guard_off", pwt_off, None),
        ("prism_cow_guard_off", pcow_off, None),
    ]
    e2a_entries: list[tuple[str, EnginePolicyConfig, list[int]]] = [
        ("morphserve_guard_off", ms_off, [2026, 2027, 2028]),
        ("prism_cow_guard_off", pcow_off, [2026, 2027, 2028]),
        ("prism_wt_guard_off", pwt_off, [2026]),
    ]
    loo_include_full = args.job == "e2_resume"
    loo_list = build_loo_policies(num_gpus=args.num_gpus, v2_ov=v2_ov, include_full_anchor=loo_include_full)
    e2b_entries: list[tuple[str, EnginePolicyConfig, str | None]] = [
        (tag, cfg, canonical_key) for tag, canonical_key, cfg in loo_list
    ]

    job_parts_map: dict[str, list[str]] = {
        "e1": ["e1_q080_40gb", "e1_guard_3x2", "e1_q015_025"],
        "e2": ["e2_q040_guard_off_3seed", "e2_loo_q040"],
        # Balanced 2x8 resume (~72 min vs ~102 min) keeping every same-node comparison group intact:
        "e1_resume": ["e1_q080_40gb", "e1_q015_025"],
        "e2_resume": ["e2_loo_q040", "e1_guard_3x2"],
    }
    plan = [p for p in job_parts_map[args.job] if selected_parts is None or p in selected_parts]
    if not plan:
        raise ValueError(f"Empty execution plan for job={args.job} parts={args.parts!r}")

    for part in plan:
        if part == "e1_q080_40gb":
            for tag, cfg, _ in e1a_entries:
                log_preset(part, tag, cfg)
        elif part == "e1_guard_3x2":
            for tag, cfg, _ in e1b_entries:
                log_preset(part, tag, cfg)
        elif part == "e1_q015_025":
            for tag, cfg, _ in e1c_entries:
                log_preset(part, tag, cfg)
        elif part == "e2_q040_guard_off_3seed":
            for tag, cfg, _ in e2a_entries:
                log_preset(part, tag, cfg)
        elif part == "e2_loo_q040":
            for tag, cfg, _ in e2b_entries:
                log_preset(part, tag, cfg)

    common_kw: dict[str, Any] = {
        "runner": runner,
        "raw_main": raw_main,
        "burst_deltas": burst_deltas,
        "gentd_deltas": gentd_deltas,
        "num_gpus": args.num_gpus,
        "min_steady_sessions": args.min_steady_sessions,
        "v2_ov": v2_ov,
        "resume": effective_resume,
        "run_dir": args.run_dir,
        "run_id": args.run_id,
        "max_used_gib": args.max_used_gib,
        "max_pct": args.max_pct,
    }

    total_failures = 0
    for part in plan:
        if part == "e1_q080_40gb":
            total_failures += run_qps_sweep_group(
                part=part,
                out_dir=args.out_root / part,
                entries=e1a_entries,
                qps_points=[0.80],
                seed=2026,
                **common_kw,
            )
        elif part == "e1_guard_3x2":
            total_failures += run_qps_sweep_group(
                part=part,
                out_dir=args.out_root / part,
                entries=e1b_entries,
                qps_points=[0.40, 1.10],
                seed=2026,
                **common_kw,
            )
        elif part == "e1_q015_025":
            total_failures += run_qps_sweep_group(
                part=part,
                out_dir=args.out_root / part,
                entries=e1c_entries,
                qps_points=[0.15, 0.25],
                seed=2026,
                **common_kw,
            )
        elif part == "e2_q040_guard_off_3seed":
            total_failures += run_seeded_group(
                part=part,
                out_dir=args.out_root / part,
                entries=e2a_entries,
                qps=0.40,
                **common_kw,
            )
        elif part == "e2_loo_q040":
            total_failures += run_qps_sweep_group(
                part=part,
                out_dir=args.out_root / part,
                entries=e2b_entries,
                qps_points=[0.40],
                seed=2026,
                **common_kw,
            )

    print(f"==== [WAVEE-{args.job.upper()}] FINISHED total_failures={total_failures} ====", flush=True)
    return 0 if total_failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
