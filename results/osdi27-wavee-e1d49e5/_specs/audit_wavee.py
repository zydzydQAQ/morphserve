#!/usr/bin/env python3
"""Programmatic audit & provenance manager for Wave E Single-Build Reconciliation (KAIROS_BUILD=e1d49e5).

Modes:
  - `--mode logs`: Read-only HTTP API audit of container logs (`ms-wavee-e1/e2`, plus optional resume jobs),
    persisting accurate provenance ONLY for executed parts and writing numeric `wavee_partial_log_audit.json`
    with exact 3-seed mean +/- std stats, CUDACachingAllocator OOM retry counts, and Wave D cross-checks.
  - `--mode full`: Strict local JSON schema, workload-signature, CDF, guard-override, provenance, monotonicity,
    weak-scaling, 3x2 guard factorial, 3-seed, and LOO delta audit writing `wavee_audit_summary.json` after sync.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import re
import statistics
import sys
from typing import Any

sys.path.insert(0, "/mnt/e/000_code/zyd-2026/kairos-toolkit/tools")

ROOT = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-wavee-e1d49e5")
WAVED_ROOT = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-waved-e1d49e5")
NS = "user-jjjkairos"
EXPECTED_SHORT = "e1d49e5"
EXPECTED_COMMIT = "e1d49e567ae25c1a89493b58d50de3c75333349a"
EXPECTED_IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
EXPECTED_THINK_TIME = {"dist": "lognormal", "median_s": 6.0, "range_s": [2.0, 25.0], "sigma": 0.75}

EXPECTED_PARTS = {
    "e1_q080_40gb": [
        ("morphserve_guard_off", "morphserve", False, [0.80]),
        ("morphserve_guard_on", "morphserve", True, [0.80]),
        ("prism_wt_guard_off", "prism_tetriserve_whole_turn", False, [0.80]),
        ("prism_cow_guard_off", "prism_tetriserve_cow", False, [0.80]),
        ("monolithic_kv_swap", "monolithic_kv_swap", False, [0.80]),
        ("static_nccl_fission_kvswap", "static_nccl_fission_kvswap", False, [0.80]),
    ],
    "e1_guard_3x2": [
        ("prism_cow_guard_off", "prism_tetriserve_cow", False, [0.40, 1.10]),
        ("prism_cow_guard_on", "prism_tetriserve_cow", True, [0.40, 1.10]),
    ],
    "e1_q015_025": [
        ("morphserve_guard_off", "morphserve", False, [0.15, 0.25]),
        ("prism_wt_guard_off", "prism_tetriserve_whole_turn", False, [0.15, 0.25]),
        ("prism_cow_guard_off", "prism_tetriserve_cow", False, [0.15, 0.25]),
    ],
    "e2_loo_q040": [
        ("no_m4_preemption", "no_m4_layer_chunk", False, [0.40]),
        ("no_cow_only", "no_cow_only", False, [0.40]),
        ("no_loopback_only", "no_loopback_only", False, [0.40]),
        ("no_ar_coalesce", "no_ar_coalesce", False, [0.40]),
        ("no_m2_dualpath", "no_m2_dual_path", False, [0.40]),
        ("no_m1_tripool_vmm", "no_m1_tripool_vmm", False, [0.40]),
    ],
}
EXPECTED_E2A = [
    ("morphserve_guard_off", "morphserve", False, [2026, 2027, 2028]),
    ("prism_cow_guard_off", "prism_tetriserve_cow", False, [2026, 2027, 2028]),
    ("prism_wt_guard_off", "prism_tetriserve_whole_turn", False, [2026]),
]


def mean_std_dict(vals: list[float], dec: int = 4) -> dict[str, Any]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "n": len(vals),
        "mean": round(m, dec),
        "std": round(s, dec),
        "values": [round(v, dec) for v in vals],
    }


def _parse_float(raw: str, suffix: str = "") -> float | None:
    s = raw.strip()
    if suffix and s.endswith(suffix):
        s = s[: -len(suffix)]
    if s in ("None", "null", ""):
        return None
    return float(s)


def parse_summary_line(line: str) -> dict[str, Any]:
    """Parse a `[WAVEE-SUMMARY] ...` line into strictly typed numeric fields."""
    if not line.startswith("[WAVEE-SUMMARY] "):
        raise ValueError(f"Not a WAVEE-SUMMARY line: {line!r}")
    kv: dict[str, str] = {}
    for tok in line[len("[WAVEE-SUMMARY] ") :].split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        kv[k] = v

    ar_s, ar_t = kv["ar_slo"].split("/")
    dit_s, dit_t = kv["dit_slo"].split("/")
    oom_s, oom_t = kv["oom"].split("/")
    win_parts = kv["win"].strip("[]").split(",")

    return {
        "part": kv["part"],
        "tag": kv["tag"],
        "policy_name": kv["policy"],
        "enable_dit_slo_preempt_guard": kv["dit_guard"] == "True",
        "seed": int(kv["seed"]),
        "offered_qps": float(kv["qps"]),
        "joint_slo_attainment_pct": _parse_float(kv["sess_slo"], "%"),
        "steady_turn_slo_attainment_pct": _parse_float(kv["turn_slo"], "%"),
        "steady_turn_goodput_tps": float(kv["turn_tps"]),
        "steady_ar_slo_attainment_pct": _parse_float(ar_s, "%"),
        "steady_turn_ar_slo_attainment_pct": _parse_float(ar_t, "%"),
        "steady_dit_slo_attainment_pct": _parse_float(dit_s, "%"),
        "steady_turn_dit_slo_attainment_pct": _parse_float(dit_t, "%"),
        "ar_ttft_p95_ms": _parse_float(kv["ttft_p95"], "ms"),
        "ar_ttft_p99_ms": _parse_float(kv["ttft_p99"], "ms"),
        "ar_tpot_p95_ms": _parse_float(kv["tpot_p95"], "ms"),
        "dit_turn_p95_ms": _parse_float(kv["dit_p95"], "ms"),
        "active_jct_p95_ms": _parse_float(kv["jct_p95"], "ms"),
        "all_session_active_jct_p95_ms": _parse_float(kv["all_jct_p95"], "ms"),
        "kv_host_swap_outs": int(kv["swaps"]),
        "vmm_fine_to_super_coalesces": int(kv["coalesces"]),
        "steady_oom_sessions": int(oom_s),
        "oom_sessions": int(oom_t),
        "error_sessions": int(kv["err"]),
        "steady_state_sessions": int(kv["steady_n"]),
        "host_shmem_delta_gib": float(kv["shmem_gib"]),
        "steady_window_start_s": float(win_parts[0]),
        "steady_window_end_s": float(win_parts[1]),
        "wall_seconds": float(kv["wall_s"]),
    }


def extract_gpu_uuids_from_logs(lines: list[str]) -> list[str]:
    uuids: list[str] = []
    seen: set[str] = set()
    for ln in lines:
        m = re.search(r"(GPU-[0-9a-f-]{36})", ln)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            uuids.append(m.group(1))
    return uuids


def extract_build_utc_from_logs(lines: list[str]) -> str | None:
    for ln in lines:
        if "BUILD_INFO_VERIFIED" in ln and "built_utc=" in ln:
            return ln.split("built_utc=", 1)[1].split()[0]
    return None


def parse_job_logs(job_name: str, lines: list[str]) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    presets: list[str] = []
    clean_lines: list[str] = []
    error_lines: list[str] = []
    stop_line_event: dict[str, Any] | None = None
    cur_part = "init"
    cur_tag = "init"
    cur_qps = ""
    oom_retries_by_tag: dict[str, int] = {}
    oom_retries_by_subrun: dict[str, int] = {}
    du_sizes: dict[str, str] = {}

    for ln in lines:
        if "==== [" in ln and "START tag=" in ln:
            m_part = re.search(r"==== \[([^\s\]]+)", ln)
            if m_part:
                cur_part = m_part.group(1)
            cur_tag = ln.split("START tag=", 1)[1].split()[0]
            cur_qps = ""
        elif ln.startswith("[WAVEE-SUBRUN] "):
            toks = dict(t.split("=", 1) for t in ln[len("[WAVEE-SUBRUN] ") :].split() if "=" in t)
            cur_part = toks.get("part", cur_part)
            cur_tag = toks.get("tag", cur_tag)
            cur_qps = toks.get("qps", cur_qps)
        if ln.startswith("[WAVEE-PRESET] "):
            presets.append(ln)
        elif ln.startswith("[WAVEE-SUMMARY] "):
            row = parse_summary_line(ln)
            row["kairos_job_name"] = job_name
            summaries.append(row)
        elif ln.startswith("[WAVEE-GPU-CLEAN] "):
            clean_lines.append(ln)
        elif ln.startswith("[WAVEE-ERROR]") or "AssertionError" in ln:
            error_lines.append(ln)
        elif "memory allocation failed with OOM" in ln:
            oom_retries_by_tag[cur_tag] = oom_retries_by_tag.get(cur_tag, 0) + 1
            sub_key = f"{cur_part}/{cur_tag}" + (f"@q{cur_qps}" if cur_qps else "")
            oom_retries_by_subrun[sub_key] = oom_retries_by_subrun.get(sub_key, 0) + 1
        elif "shared storage stop line reached on /shared:" in ln:
            m = re.search(r"used=(\d+)G pct=(\d+)%", ln)
            if m:
                stop_line_event = {"used_gib": int(m.group(1)), "percent": int(m.group(2)), "line": ln}
        elif "STORAGE SUMMARY" in ln:
            m_ts = re.search(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)", ln)
            if m_ts and stop_line_event is not None:
                stop_line_event["summary_utc"] = m_ts.group(1)
        elif "\t/shared/output/MORPHSERVE/osdi27-wavee-e1d49e5/" in ln:
            sz, path = ln.split("\t", 1)
            du_sizes[path.rsplit("/", 1)[-1]] = sz.strip()

    return {
        "job_name": job_name,
        "lines_fetched": len(lines),
        "truncated_at_10k": len(lines) >= 10000,
        "build_verified": any(
            f"BUILD_INFO_VERIFIED short_commit={EXPECTED_SHORT} commit={EXPECTED_COMMIT}" in ln for ln in lines
        ),
        "build_utc": extract_build_utc_from_logs(lines),
        "gpu_uuids": extract_gpu_uuids_from_logs(lines),
        "preset_count": len(presets),
        "summaries": summaries,
        "gpu_clean_count": len(clean_lines),
        "all_gpu_clean_apps_none": bool(clean_lines) and all("apps=none" in ln for ln in clean_lines),
        "wavee_error_lines": error_lines,
        "cuda_allocator_oom_retries_total": sum(oom_retries_by_tag.values()),
        "cuda_allocator_oom_retries_by_tag": oom_retries_by_tag,
        "cuda_allocator_oom_retries_by_subrun": oom_retries_by_subrun,
        "stop_line_event": stop_line_event,
        "du_sizes_on_shared": du_sizes,
    }


def _safe_mean_std_dict(raw_vals: list[Any], dec: int = 4) -> dict[str, Any]:
    vals = [float(v) for v in raw_vals if v is not None]
    null_count = len(raw_vals) - len(vals)
    if not vals:
        return {"n": 0, "null_count": null_count, "mean": None, "std": None, "values": [None] * len(raw_vals)}
    out = mean_std_dict(vals, dec=dec)
    if null_count:
        out["null_count"] = null_count
    return out


def compute_e2a_3seed_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    metrics = (
        ("joint_slo_attainment_pct", 2),
        ("steady_turn_slo_attainment_pct", 2),
        ("steady_turn_goodput_tps", 4),
        ("steady_ar_slo_attainment_pct", 2),
        ("steady_turn_ar_slo_attainment_pct", 2),
        ("steady_dit_slo_attainment_pct", 2),
        ("steady_turn_dit_slo_attainment_pct", 2),
        ("ar_ttft_p95_ms", 2),
        ("ar_ttft_p99_ms", 2),
        ("ar_tpot_p95_ms", 2),
        ("dit_turn_p95_ms", 2),
        ("active_jct_p95_ms", 2),
        ("all_session_active_jct_p95_ms", 2),
        ("kv_host_swap_outs", 2),
        ("host_shmem_delta_gib", 2),
        ("wall_seconds", 2),
    )
    for tag in ("morphserve_guard_off", "prism_cow_guard_off"):
        tag_rows = sorted(
            [r for r in rows if r["part"] == "e2_q040_guard_off_3seed" and r["tag"] == tag],
            key=lambda x: int(x["seed"]),
        )
        if not tag_rows:
            continue
        out[tag] = {
            "seeds": [int(r["seed"]) for r in tag_rows],
            "metrics": {m: _safe_mean_std_dict([r.get(m) for r in tag_rows], dec=dec) for m, dec in metrics},
            "tpot_p95_below_101_4_all_seeds": all(
                r.get("ar_tpot_p95_ms") is not None and float(r["ar_tpot_p95_ms"]) <= 101.4 for r in tag_rows
            ),
            "zero_swaps_all_seeds": all(int(r["kv_host_swap_outs"]) == 0 for r in tag_rows),
            "zero_oom_all_seeds": all(int(r["oom_sessions"]) == 0 and int(r["steady_oom_sessions"]) == 0 for r in tag_rows),
        }
    return out


def load_waved_cross_checks(e1_rows: list[dict[str, Any]], e2_rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # 1. Monotonicity vs Wave D B2B 35 GiB q=0.80
    b2b_ms = WAVED_ROOT / "b2b_bagel35g_q080" / "morphserve" / "m23-suite-a-report.json"
    e1_ms_on = next((r for r in e1_rows if r["part"] == "e1_q080_40gb" and r["tag"] == "morphserve_guard_on"), None)
    e1_ms_off = next((r for r in e1_rows if r["part"] == "e1_q080_40gb" and r["tag"] == "morphserve_guard_off"), None)
    if b2b_ms.is_file() and e1_ms_on:
        r35 = json.loads(b2b_ms.read_text(encoding="utf-8"))["qps_sweep"][0]
        out["monotonicity_40gb_vs_35gib_q080_guard_on"] = {
            "build": EXPECTED_SHORT,
            "qps": 0.80,
            "bagel_35gib_turn_slo_pct": r35["steady_turn_slo_attainment_pct"],
            "bagel_35gib_sess_slo_pct": r35["joint_slo_attainment_pct"],
            "bagel_35gib_swaps": r35["kv_host_swap_outs"],
            "bagel_40gb_turn_slo_pct": e1_ms_on["steady_turn_slo_attainment_pct"],
            "bagel_40gb_sess_slo_pct": e1_ms_on["joint_slo_attainment_pct"],
            "bagel_40gb_swaps": e1_ms_on["kv_host_swap_outs"],
            "delta_turn_pp": round(e1_ms_on["steady_turn_slo_attainment_pct"] - r35["steady_turn_slo_attainment_pct"], 2),
            "delta_sess_pp": round(e1_ms_on["joint_slo_attainment_pct"] - r35["joint_slo_attainment_pct"], 2),
            "monotonic_turn_and_sess": (
                e1_ms_on["steady_turn_slo_attainment_pct"] > r35["steady_turn_slo_attainment_pct"]
                and e1_ms_on["joint_slo_attainment_pct"] > r35["joint_slo_attainment_pct"]
            ),
        }

    # 2. Single-build 8->16 GPU weak scaling vs Wave D B3 (exact 2.2067 tps)
    b3_rep = WAVED_ROOT / "b3_multinode_16g_q160" / "m25-multinode-2x8-e2e-report.json"
    if b3_rep.is_file() and e1_ms_on:
        b3_json = json.loads(b3_rep.read_text(encoding="utf-8"))
        b3_rows = {
            r["policy_name"]: r
            for r in (b3_json.get("results") or b3_json.get("qps_sweep") or [])
            if isinstance(r, dict) and "policy_name" in r
        }
        if "morphserve" in b3_rows:
            tps_16g = float(b3_rows["morphserve"]["steady_turn_goodput_tps"])
            tps_8g_on = float(e1_ms_on["steady_turn_goodput_tps"])
            ratio_on = tps_16g / tps_8g_on
            ws: dict[str, Any] = {
                "build": EXPECTED_SHORT,
                "morphserve_guard_on_8g_tps": tps_8g_on,
                "morphserve_guard_on_16g_tps": tps_16g,
                "weak_scaling_ratio_guard_on": round(ratio_on, 4),
                "weak_scaling_efficiency_pct_guard_on": round(ratio_on / 2.0 * 100.0, 2),
            }
            if e1_ms_off:
                tps_8g_off = float(e1_ms_off["steady_turn_goodput_tps"])
                ws["morphserve_guard_off_8g_tps"] = tps_8g_off
                ws["weak_scaling_ratio_off_to_16g_on"] = round(tps_16g / tps_8g_off, 4)
            e1_pwt = next((r for r in e1_rows if r["part"] == "e1_q080_40gb" and r["tag"] == "prism_wt_guard_off"), None)
            if e1_pwt and "prism_tetriserve_whole_turn" in b3_rows:
                pwt_16 = float(b3_rows["prism_tetriserve_whole_turn"]["steady_turn_goodput_tps"])
                pwt_8 = float(e1_pwt["steady_turn_goodput_tps"])
                ws["prism_wt_guard_off_8g_tps"] = pwt_8
                ws["prism_wt_16g_tps"] = pwt_16
                ws["prism_wt_weak_scaling_ratio"] = round(pwt_16 / pwt_8, 4)
                ws["prism_wt_weak_scaling_efficiency_pct"] = round((pwt_16 / pwt_8) / 2.0 * 100.0, 2)
            out["single_build_weak_scaling_8g_to_16g"] = ws

    # 3. Same-seed (2026, q=0.40, guard=OFF) cross-run variance vs Wave D B1A/B1B across all 3 physical nodes
    b1a_ndg = WAVED_ROOT / "b1a_guard_ablation" / "no_dit_slo_guard" / "m23-suite-a-report.json"
    b1b_pwt = WAVED_ROOT / "b1b_q040_3seed" / "prism_tetriserve_whole_turn" / "seed_2026" / "m23-suite-a-report.json"
    e2_ms26 = next(
        (r for r in e2_rows if r.get("part") == "e2_q040_guard_off_3seed" and r["tag"] == "morphserve_guard_off" and int(r["seed"]) == 2026),
        None,
    )
    e2_loo_full = next(
        (r for r in e2_rows if r.get("part") == "e2_loo_q040" and r["tag"] == "full_morphserve" and int(r["seed"]) == 2026),
        None,
    )
    e2_pwt26 = next(
        (r for r in e2_rows if r.get("part") == "e2_q040_guard_off_3seed" and r["tag"] == "prism_wt_guard_off" and int(r["seed"]) == 2026),
        None,
    )
    var_cmp: dict[str, Any] = {}
    if b1a_ndg.is_file() and e2_ms26:
        r_b1a = next(r for r in json.loads(b1a_ndg.read_text(encoding="utf-8"))["qps_sweep"] if abs(r["offered_qps"] - 0.4) < 1e-6)
        ms_cmp: dict[str, Any] = {
            "waved_b1a_gpu06": {
                "turn_slo_pct": r_b1a["steady_turn_slo_attainment_pct"],
                "sess_slo_pct": r_b1a["joint_slo_attainment_pct"],
                "tpot_p95_ms": r_b1a["ar_tpot_p95_ms"],
                "ttft_p95_ms": r_b1a["ar_ttft_p95_ms"],
                "swaps": r_b1a["kv_host_swap_outs"],
            },
            "wavee_e2_gpu05": {
                "turn_slo_pct": e2_ms26["steady_turn_slo_attainment_pct"],
                "sess_slo_pct": e2_ms26["joint_slo_attainment_pct"],
                "tpot_p95_ms": e2_ms26["ar_tpot_p95_ms"],
                "ttft_p95_ms": e2_ms26["ar_ttft_p95_ms"],
                "swaps": e2_ms26["kv_host_swap_outs"],
            },
        }
        if e2_loo_full:
            ms_cmp["wavee_e2r_gpu02"] = {
                "turn_slo_pct": e2_loo_full["steady_turn_slo_attainment_pct"],
                "sess_slo_pct": e2_loo_full["joint_slo_attainment_pct"],
                "tpot_p95_ms": e2_loo_full["ar_tpot_p95_ms"],
                "ttft_p95_ms": e2_loo_full["ar_ttft_p95_ms"],
                "swaps": e2_loo_full["kv_host_swap_outs"],
            }
        var_cmp["morphserve_guard_off_q040_seed2026"] = ms_cmp
    if b1b_pwt.is_file() and e2_pwt26:
        r_b1b = json.loads(b1b_pwt.read_text(encoding="utf-8"))["qps_sweep"][0]
        var_cmp["prism_wt_guard_off_q040_seed2026_same_node_gpu05"] = {
            "waved_b1b_gpu05": {
                "turn_slo_pct": r_b1b["steady_turn_slo_attainment_pct"],
                "sess_slo_pct": r_b1b["joint_slo_attainment_pct"],
                "tpot_p95_ms": r_b1b["ar_tpot_p95_ms"],
                "swaps": r_b1b["kv_host_swap_outs"],
            },
            "wavee_e2_gpu05": {
                "turn_slo_pct": e2_pwt26["steady_turn_slo_attainment_pct"],
                "sess_slo_pct": e2_pwt26["joint_slo_attainment_pct"],
                "tpot_p95_ms": e2_pwt26["ar_tpot_p95_ms"],
                "swaps": e2_pwt26["kv_host_swap_outs"],
            },
        }
    if var_cmp:
        out["same_build_cross_run_variance_checks"] = var_cmp
    return out


def _all_expected_local_reports_present() -> bool:
    for part, specs in EXPECTED_PARTS.items():
        for tag, _pol, _g, _qlist in specs:
            if not (ROOT / part / tag / "m23-suite-a-report.json").is_file():
                return False
    if not (ROOT / "e2_loo_q040" / "full_morphserve" / "m23-suite-a-report.json").is_file():
        return False
    for tag, _pol, _g, slist in EXPECTED_E2A:
        for s in slist:
            if not (ROOT / "e2_q040_guard_off_3seed" / tag / f"seed_{s}" / "m23-suite-a-report.json").is_file():
                return False
    return True


def run_logs_audit(jobs: list[str], update_provenance: bool) -> int:
    import kairos_api  # noqa: E402

    kairos_api.login()
    job_records: dict[str, Any] = {}
    all_summaries: list[dict[str, Any]] = []

    for jname in jobs:
        st, meta = kairos_api.req("GET", f"/api/jobs/{NS}/{jname}")
        if st != 200 or not isinstance(meta, dict):
            continue
        lst, lbody = kairos_api.req("GET", f"/api/jobs/{NS}/{jname}/logs?tail=10000")
        lines = lbody.get("lines", []) if (lst == 200 and isinstance(lbody, dict)) else []
        parsed = parse_job_logs(jname, lines)
        pods = meta.get("pods") or []
        node = pods[0].get("node") if pods else None
        phase = pods[0].get("phase") if pods else None
        restarts = pods[0].get("restarts") if pods else None
        pod_name = pods[0].get("name") if pods else None
        job_records[jname] = {
            "meta": {
                "name": jname,
                "namespace": NS,
                "state": meta.get("state"),
                "created_at": meta.get("created_at"),
                "image": meta.get("image"),
                "replicas": meta.get("replicas"),
                "gpus_per_replica": meta.get("gpus_per_replica"),
                "total_gpus": meta.get("total_gpus"),
                "physical_node": node,
                "pod_name": pod_name,
                "pod_phase": phase,
                "restarts": restarts,
                "pods": pods,
            },
            "log_audit": parsed,
        }
        all_summaries.extend(parsed["summaries"])

    e1_rows = [r for r in all_summaries if r["part"].startswith("e1_")]
    e2_rows = [r for r in all_summaries if r["part"].startswith("e2_")]
    e2a_stats = compute_e2a_3seed_stats(e2_rows)
    cross_checks = load_waved_cross_checks(e1_rows, e2_rows)

    # Identify completed vs remaining runs strictly (29 core + optional same-node full_morphserve anchor = 30)
    done_keys = {(r["part"], r["tag"], round(r["offered_qps"], 2), r["seed"]) for r in all_summaries}
    expected_core_keys: set[tuple[str, str, float, int]] = set()
    remaining: dict[str, list[str]] = {}
    for part, specs in EXPECTED_PARTS.items():
        miss = []
        for tag, _pol, _g, qlist in specs:
            for q in qlist:
                expected_core_keys.add((part, tag, round(q, 2), 2026))
            miss_q = [q for q in qlist if (part, tag, round(q, 2), 2026) not in done_keys]
            if miss_q:
                miss.append(f"{tag} (q={','.join(f'{q:.2f}' for q in miss_q)})")
        if miss:
            remaining[part] = miss
    miss_e2a = []
    for tag, _pol, _g, slist in EXPECTED_E2A:
        for s in slist:
            expected_core_keys.add(("e2_q040_guard_off_3seed", tag, 0.40, s))
        ms = [s for s in slist if ("e2_q040_guard_off_3seed", tag, 0.40, s) not in done_keys]
        if ms:
            miss_e2a.append(f"{tag} (seeds={ms})")
    if miss_e2a:
        remaining["e2_q040_guard_off_3seed"] = miss_e2a
    completed_core_count = len(expected_core_keys & done_keys)
    remaining_core_count = len(expected_core_keys) - completed_core_count
    has_full_loo_anchor = ("e2_loo_q040", "full_morphserve", 0.40, 2026) in done_keys

    # Persist provenance ONLY to directories that ACTUALLY have completed runs, and delete stale provenance from unexecuted dirs!
    if update_provenance:
        parts_with_runs = {r["part"] for r in all_summaries}
        for part in ("e1_q080_40gb", "e1_guard_3x2", "e1_q015_025", "e2_q040_guard_off_3seed", "e2_loo_q040"):
            pfile = ROOT / part / "kairos-job-provenance.json"
            if part not in parts_with_runs:
                if pfile.is_file():
                    pfile.unlink()
                continue
            part_rows = [r for r in all_summaries if r["part"] == part]
            part_jobs = sorted(
                {r["kairos_job_name"] for r in part_rows},
                key=lambda jn: (job_records[jn]["meta"].get("created_at") or "", jn),
            )
            primary_job = part_jobs[0]
            final_job = part_jobs[-1]
            jrec = job_records[primary_job]
            frec = job_records[final_job]
            jm = jrec["meta"]
            jl = jrec["log_audit"]
            fm = frec["meta"]
            contributing = [
                {
                    "kairos_job_name": jn,
                    "state": job_records[jn]["meta"]["state"],
                    "created_at": job_records[jn]["meta"]["created_at"],
                    "physical_node": job_records[jn]["meta"]["physical_node"],
                    "pod_name": job_records[jn]["meta"]["pod_name"],
                    "pod_phase": job_records[jn]["meta"]["pod_phase"],
                    "restarts": job_records[jn]["meta"]["restarts"],
                    "gpu_uuids": job_records[jn]["log_audit"]["gpu_uuids"],
                    "run_count": sum(1 for r in part_rows if r["kairos_job_name"] == jn),
                }
                for jn in part_jobs
            ]
            all_pods = [p for jn in part_jobs for p in (job_records[jn]["meta"]["pods"] or [])]
            gpu_uuids_by_node: dict[str, list[str]] = {}
            all_gpu_uuids: list[str] = []
            seen_uuids: set[str] = set()
            for c in contributing:
                if c["physical_node"]:
                    gpu_uuids_by_node[c["physical_node"]] = list(c["gpu_uuids"])
                for u in c["gpu_uuids"]:
                    if u not in seen_uuids:
                        seen_uuids.add(u)
                        all_gpu_uuids.append(u)
            part_complete = not remaining.get(part)
            rf_files = sorted(p.name for p in (ROOT / part).glob("runtime-facts*.json")) if (ROOT / part).is_dir() else []
            prov: dict[str, Any] = {
                "schema": "morphserve.wavee.kairos_job_provenance.v2",
                "subdir": part,
                "namespace": NS,
                "part_status": "completed" if part_complete else "incomplete",
                "kairos_job_name": primary_job,
                "final_job_name": final_job,
                "contributing_jobs": contributing,
                "state": fm["state"] if len(contributing) > 1 else jm["state"],
                "primary_job_state": jm["state"],
                "final_job_state": fm["state"],
                "created_at": jm["created_at"],
                "image": jm["image"],
                "build_short_commit": EXPECTED_SHORT,
                "build_commit": EXPECTED_COMMIT,
                "build_utc": jl["build_utc"],
                "replicas": jm["replicas"],
                "gpus_per_replica": jm["gpus_per_replica"],
                "total_gpus": jm["total_gpus"],
                "physical_node": jm["physical_node"] if len(contributing) == 1 else None,
                "physical_nodes": [c["physical_node"] for c in contributing],
                "pod_name": fm["pod_name"] if len(contributing) > 1 else jm["pod_name"],
                "pod_phase": fm["pod_phase"] if len(contributing) > 1 else jm["pod_phase"],
                "restarts": sum(int(c["restarts"] or 0) for c in contributing),
                "pods": all_pods,
                "gpu_uuids": all_gpu_uuids,
                "gpu_uuids_by_node": gpu_uuids_by_node,
                "runtime_facts_files": rf_files,
                "completed_runs": [
                    {
                        "tag": r["tag"],
                        "qps": r["offered_qps"],
                        "seed": r["seed"],
                        "job": r["kairos_job_name"],
                        "physical_node": job_records[r["kairos_job_name"]]["meta"]["physical_node"],
                    }
                    for r in part_rows
                ],
                "missing_runs": remaining.get(part, []),
            }
            if part_complete and jm["state"] == "Failed" and len(contributing) == 1:
                prov["part_completion_note"] = (
                    f"all_{len(part_rows)}_runs_in_{part}_completed_cleanly_before_job_stopped_on_subsequent_part"
                )
            if jl["stop_line_event"] is not None:
                key = "prior_job_stop_reason" if part_complete else "stop_reason"
                prov[key] = (
                    f"shared_storage_stop_line_reached_{jl['stop_line_event']['used_gib']}GiB_"
                    f"{jl['stop_line_event']['percent']}pct"
                )
            pfile.parent.mkdir(parents=True, exist_ok=True)
            pfile.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")

    synced_locally = _all_expected_local_reports_present()
    out = {
        "schema": "morphserve.wavee.partial_log_audit.v2",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "status": (
            ("complete_logs_and_synced" if synced_locally else "complete_logs_only")
            if remaining_core_count == 0
            else "stopped_storage_threshold_reached"
        ),
        "synced_from_shared": synced_locally,
        "completed_count": completed_core_count,
        "expected_total_count": len(expected_core_keys),
        "remaining_count": remaining_core_count,
        "completed_total_including_anchor": len(all_summaries),
        "has_full_loo_anchor": has_full_loo_anchor,
        "jobs": {
            jname: {
                "meta": rec["meta"],
                "lines_fetched": rec["log_audit"]["lines_fetched"],
                "truncated_at_10k": rec["log_audit"]["truncated_at_10k"],
                "build_verified": rec["log_audit"]["build_verified"],
                "build_utc": rec["log_audit"]["build_utc"],
                "preset_count": rec["log_audit"]["preset_count"],
                "completed_summaries_count": len(rec["log_audit"]["summaries"]),
                "gpu_clean_count": rec["log_audit"]["gpu_clean_count"],
                "all_gpu_clean_apps_none": rec["log_audit"]["all_gpu_clean_apps_none"],
                "wavee_error_lines": rec["log_audit"]["wavee_error_lines"],
                "cuda_allocator_oom_retries_total": rec["log_audit"]["cuda_allocator_oom_retries_total"],
                "cuda_allocator_oom_retries_by_tag": rec["log_audit"]["cuda_allocator_oom_retries_by_tag"],
                "cuda_allocator_oom_retries_by_subrun": rec["log_audit"]["cuda_allocator_oom_retries_by_subrun"],
                "stop_line_event": rec["log_audit"]["stop_line_event"],
                "du_sizes_on_shared": rec["log_audit"]["du_sizes_on_shared"],
            }
            for jname, rec in job_records.items()
        },
        "completed_e1_summaries": e1_rows,
        "completed_e2_summaries": e2_rows,
        "e2_q040_guard_off_3seed_stats": e2a_stats,
        "waved_cross_checks": cross_checks,
        "remaining_runs": remaining,
    }
    out_path = ROOT / "wavee_partial_log_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"WROTE {out_path} completed_core={completed_core_count}/{len(expected_core_keys)} "
        f"total_incl_anchor={len(all_summaries)} remaining={remaining_core_count} "
        f"synced={synced_locally} errors={sum(len(r['log_audit']['wavee_error_lines']) for r in job_records.values())}"
    )
    return 0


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


EXPECTED_LOO_DIFFS: dict[str, tuple[set[str], dict[str, Any]]] = {
    "no_m4_preemption": ({"policy_name", "preemption_mode"}, {"preemption_mode": "non_preemptive"}),
    "no_cow_only": ({"policy_name", "use_cow_cfg", "use_gpu_loopback"}, {"use_cow_cfg": False, "use_gpu_loopback": True}),
    "no_loopback_only": (
        {"policy_name", "use_cow_cfg", "use_gpu_loopback"},
        {"use_cow_cfg": True, "use_gpu_loopback": False},
    ),
    "no_ar_coalesce": ({"policy_name", "max_ar_batch_size"}, {"max_ar_batch_size": 1}),
    "no_m2_dualpath": (
        {"policy_name", "routing_mode", "enable_work_stealing"},
        {"routing_mode": "sticky_least_loaded", "enable_work_stealing": False},
    ),
    "no_m1_tripool_vmm": (
        {"policy_name", "use_tripool_vmm", "use_expert_pager"},
        {"use_tripool_vmm": False, "use_expert_pager": False},
    ),
}

SYNCED_LOG_FILES: dict[str, Path] = {
    "ms-wavee-e1-e1d49e5-8g": ROOT / "wavee_e1_e1d49e5" / "run_wavee_e1.log",
    "ms-wavee-e2-e1d49e5-8g": ROOT / "wavee_e2_e1d49e5" / "run_wavee_e2.log",
    "ms-wavee-e1r-e1d49e5-8g": ROOT / "wavee_e1r_e1d49e5" / "run_wavee_e1r.log",
    "ms-wavee-e2r-e1d49e5-8g": ROOT / "wavee_e2r_e1d49e5" / "run_wavee_e2r.log",
}

LOG_VS_JSON_FIELDS = (
    "policy_name",
    "enable_dit_slo_preempt_guard",
    "seed",
    "offered_qps",
    "joint_slo_attainment_pct",
    "steady_turn_slo_attainment_pct",
    "steady_turn_goodput_tps",
    "steady_ar_slo_attainment_pct",
    "steady_turn_ar_slo_attainment_pct",
    "steady_dit_slo_attainment_pct",
    "steady_turn_dit_slo_attainment_pct",
    "ar_ttft_p95_ms",
    "ar_ttft_p99_ms",
    "ar_tpot_p95_ms",
    "dit_turn_p95_ms",
    "active_jct_p95_ms",
    "all_session_active_jct_p95_ms",
    "kv_host_swap_outs",
    "vmm_fine_to_super_coalesces",
    "steady_oom_sessions",
    "oom_sessions",
    "error_sessions",
    "steady_state_sessions",
    "host_shmem_delta_gib",
    "steady_window_start_s",
    "steady_window_end_s",
    "wall_seconds",
)


def _compact_table_row(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "tag": r.get("tag"),
        "policy_name": r.get("policy_name"),
        "enable_dit_slo_preempt_guard": r.get("enable_dit_slo_preempt_guard"),
        "offered_qps": r.get("offered_qps"),
        "seed": r.get("seed"),
        "joint_slo_attainment_pct": r.get("joint_slo_attainment_pct"),
        "steady_turn_slo_attainment_pct": r.get("steady_turn_slo_attainment_pct"),
        "steady_turn_goodput_tps": r.get("steady_turn_goodput_tps"),
        "steady_ar_slo_attainment_pct": r.get("steady_ar_slo_attainment_pct"),
        "steady_turn_ar_slo_attainment_pct": r.get("steady_turn_ar_slo_attainment_pct"),
        "steady_dit_slo_attainment_pct": r.get("steady_dit_slo_attainment_pct"),
        "steady_turn_dit_slo_attainment_pct": r.get("steady_turn_dit_slo_attainment_pct"),
        "ar_ttft_p95_ms": r.get("ar_ttft_p95_ms"),
        "ar_ttft_p99_ms": r.get("ar_ttft_p99_ms"),
        "ar_tpot_p95_ms": r.get("ar_tpot_p95_ms"),
        "dit_turn_p95_ms": r.get("dit_turn_p95_ms"),
        "all_session_dit_p95_ms": r.get("all_session_dit_p95_ms"),
        "active_jct_p95_ms": r.get("active_jct_p95_ms"),
        "all_session_active_jct_p95_ms": r.get("all_session_active_jct_p95_ms"),
        "kv_host_swap_outs": r.get("kv_host_swap_outs"),
        "vmm_fine_to_super_coalesces": r.get("vmm_fine_to_super_coalesces"),
        "vmm_physical_pool_mib": r.get("vmm_physical_pool_mib"),
        "vmm_overflow_creates": r.get("vmm_overflow_creates"),
        "peak_pytorch_reserved_mib": r.get("peak_pytorch_reserved_mib"),
        "steady_state_survival_pct": r.get("steady_state_survival_pct"),
        "steady_turn_survival_pct": r.get("steady_turn_survival_pct"),
        "steady_oom_sessions": r.get("steady_oom_sessions"),
        "oom_sessions": r.get("oom_sessions"),
        "error_sessions": r.get("error_sessions"),
        "steady_state_sessions": r.get("steady_state_sessions"),
        "nvml_max_stray_pid_count": r.get("nvml_max_stray_pid_count"),
        "host_shmem_delta_gib": r.get("host_shmem_delta_gib"),
        "wall_seconds": r.get("wall_seconds"),
        "hostname": r.get("hostname"),
        "kairos_job_name": r.get("kairos_job_name"),
        "physical_node": r.get("physical_node"),
        "kairos_run_id": r.get("kairos_run_id"),
    }


def _cfg_diff_keys(a: dict[str, Any], b: dict[str, Any]) -> set[str]:
    return {k for k in (set(a) | set(b)) if a.get(k) != b.get(k)}


def run_full_synced_audit() -> int:
    """Strict invariant audit over synced local Wave E JSON reports, provenance, runtime-facts, and logs."""
    issues: list[str] = []
    checks = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        if cond:
            checks += 1
        else:
            issues.append(msg)

    # 1. Verify BUILD_INFO.json, runtime-facts*.json, kairos-job-provenance.json in all 5 part dirs
    pod_to_job_node: dict[str, tuple[str, str]] = {}
    jobs_provenance: dict[str, dict[str, Any]] = {}
    prov_by_part: dict[str, dict[str, Any]] = {}
    for part in ("e1_q080_40gb", "e1_guard_3x2", "e1_q015_025", "e2_q040_guard_off_3seed", "e2_loo_q040"):
        pdir = ROOT / part
        bi = pdir / "BUILD_INFO.json"
        rf = pdir / "runtime-facts.json"
        pr = pdir / "kairos-job-provenance.json"
        check(bi.is_file(), f"missing {bi}")
        check(rf.is_file(), f"missing {rf}")
        check(pr.is_file(), f"missing {pr}")
        if bi.is_file():
            b = json.loads(bi.read_text(encoding="utf-8"))
            check(
                b.get("short_commit") == EXPECTED_SHORT and b.get("commit") == EXPECTED_COMMIT,
                f"{bi}: commit mismatch {b.get('short_commit')}/{b.get('commit')}",
            )
        prov_pods: set[str] = set()
        prov_uuids: set[str] = set()
        if pr.is_file():
            prov = json.loads(pr.read_text(encoding="utf-8"))
            prov_by_part[part] = prov
            check(prov.get("build_short_commit") == EXPECTED_SHORT, f"{pr}: build_short_commit mismatch")
            check(prov.get("build_commit") == EXPECTED_COMMIT, f"{pr}: build_commit mismatch")
            check(prov.get("image") == EXPECTED_IMAGE, f"{pr}: image mismatch")
            check(prov.get("part_status") == "completed", f"{pr}: part_status={prov.get('part_status')} != completed")
            check(prov.get("missing_runs") == [], f"{pr}: missing_runs={prov.get('missing_runs')}")
            contribs = prov.get("contributing_jobs") or []
            check(bool(contribs), f"{pr}: empty contributing_jobs")
            for c in contribs:
                check(int(c.get("restarts", -1)) == 0, f"{pr}: job {c.get('kairos_job_name')} restarts={c.get('restarts')}")
                check(bool(c.get("physical_node")), f"{pr}: missing physical_node on {c.get('kairos_job_name')}")
                if c.get("pod_name"):
                    prov_pods.add(c["pod_name"])
                    pod_to_job_node[c["pod_name"]] = (c["kairos_job_name"], c["physical_node"])
                prov_uuids.update(c.get("gpu_uuids") or [])
                jobs_provenance[c["kairos_job_name"]] = {
                    "kairos_job_name": c["kairos_job_name"],
                    "state": c["state"],
                    "created_at": c["created_at"],
                    "physical_node": c["physical_node"],
                    "pod_name": c["pod_name"],
                    "pod_phase": c["pod_phase"],
                    "restarts": c["restarts"],
                    "gpu_uuids": c["gpu_uuids"],
                }
            if part == "e1_q080_40gb":
                rf_e1r = pdir / "runtime-facts-wavee_e1r_e1d49e5.json"
                check(rf_e1r.is_file(), f"missing multi-job {rf_e1r}")
        for rf_path in sorted(pdir.glob("runtime-facts*.json")):
            rfd = json.loads(rf_path.read_text(encoding="utf-8"))
            snap = rfd.get("initial_gpu_snapshot") or []
            check(len(snap) == 8, f"{rf_path}: expected 8 GPUs in initial_gpu_snapshot, got {len(snap)}")
            check(bool(rfd.get("models")), f"{rf_path}: missing models manifest")
            if prov_pods:
                check(
                    rfd.get("hostname") in prov_pods,
                    f"{rf_path}: hostname={rfd.get('hostname')} not in provenance pods={sorted(prov_pods)}",
                )
            rf_uuids = {ln.split(",")[1].strip() for ln in snap if "," in ln}
            if prov_uuids:
                check(rf_uuids.issubset(prov_uuids), f"{rf_path}: GPU UUIDs not in provenance")

    rows_by_part: dict[str, list[dict[str, Any]]] = {}
    sigs_by_key: dict[tuple[str, float, int], tuple[str, tuple[Any, ...]]] = {}
    eff_cfg_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    json_rows_by_run_key: dict[tuple[str, str, float, int], dict[str, Any]] = {}

    def verify_report(part: str, tag: str, pol: str, guard: bool, qps_list: list[float], seed: int, rpath: Path) -> None:
        check(rpath.is_file(), f"missing report {rpath}")
        if not rpath.is_file():
            return
        top = json.loads(rpath.read_text(encoding="utf-8"))
        check(top.get("schema") == "morphserve.osdi27.m23_suite_a.v3", f"{rpath}: schema={top.get('schema')}")
        check(top.get("status") == "ok", f"{rpath}: status={top.get('status')}")
        check(int(top.get("num_gpus", -1)) == 8, f"{rpath}: num_gpus={top.get('num_gpus')}")
        check(top.get("gpu_memory_quota_mib") is None, f"{rpath}: quota={top.get('gpu_memory_quota_mib')}")
        check(top.get("steady_window_mode") == "time", f"{rpath}: steady_window_mode={top.get('steady_window_mode')}")
        check(float(top.get("arrival_duration_s", -1)) == 240.0, f"{rpath}: arrival_duration_s={top.get('arrival_duration_s')}")
        check(float(top.get("warmup_s", -1)) == 60.0, f"{rpath}: warmup_s={top.get('warmup_s')}")
        check(float(top.get("steady_s", -1)) == 150.0, f"{rpath}: steady_s={top.get('steady_s')}")
        check(float(top.get("cooldown_s", -1)) == 30.0, f"{rpath}: cooldown_s={top.get('cooldown_s')}")
        check(int(top.get("min_steady_sessions", -1)) == 80, f"{rpath}: min_steady_sessions={top.get('min_steady_sessions')}")
        check(top.get("think_time_config") == EXPECTED_THINK_TIME, f"{rpath}: think_time mismatch")
        check(bool(top.get("enable_dit_slo_preempt_guard")) is bool(guard), f"{rpath}: top dit_guard mismatch")
        check(int(top.get("seed", -1)) == int(seed), f"{rpath}: seed={top.get('seed')} != {seed}")
        ec = top.get("effective_policy_config")
        check(isinstance(ec, dict) and bool(ec), f"{rpath}: missing effective_policy_config")
        if isinstance(ec, dict) and ec:
            check(ec.get("policy_name") == pol, f"{rpath}: eff_cfg policy_name={ec.get('policy_name')} != {pol}")
            check(
                bool(ec.get("enable_dit_slo_preempt_guard")) is bool(guard),
                f"{rpath}: eff_cfg dit_guard={ec.get('enable_dit_slo_preempt_guard')} != {guard}",
            )
            check(
                ec.get("gpu_memory_quota_mib") is None and ec.get("gpu_memory_fraction") is None,
                f"{rpath}: eff_cfg unexpected memory cap",
            )
            eff_cfg_by_key[(part, tag, int(seed))] = ec

        host = top.get("hostname")
        job_name, phys_node = pod_to_job_node.get(host, (None, None))
        check(job_name is not None and phys_node is not None, f"{rpath}: hostname={host!r} unresolved in provenance")

        by_q = {round(float(r["offered_qps"]), 2): r for r in top.get("qps_sweep", [])}
        for q in qps_list:
            qk = round(float(q), 2)
            check(qk in by_q, f"{rpath}: missing qps={qk}")
            if qk not in by_q:
                continue
            r = by_q[qk]
            check(r.get("policy_name") == pol, f"{rpath} q={qk}: policy_name={r.get('policy_name')} != {pol}")
            check(int(r.get("seed", -1)) == int(seed), f"{rpath} q={qk}: row seed={r.get('seed')} != {seed}")
            check(
                bool(r.get("enable_dit_slo_preempt_guard")) is bool(guard),
                f"{rpath} q={qk}: row dit_guard={r.get('enable_dit_slo_preempt_guard')} != {guard}",
            )
            check(int(r.get("error_sessions", -1)) == 0, f"{rpath} q={qk}: error_sessions={r.get('error_sessions')}")
            check(int(r.get("steady_state_sessions", 0)) >= 80, f"{rpath} q={qk}: steady_state_sessions={r.get('steady_state_sessions')} < 80")
            check(int(r.get("nvml_max_stray_pid_count", -1)) == 0, f"{rpath} q={qk}: stray GPU PIDs={r.get('nvml_max_stray_pid_count')}")
            check(bool(r.get("cdf_outcomes")), f"{rpath} q={qk}: missing cdf_outcomes")
            sig = workload_signature(r)
            skey = (part, qk, seed)
            if skey not in sigs_by_key:
                sigs_by_key[skey] = (tag, sig)
            else:
                ref_tag, ref_sig = sigs_by_key[skey]
                check(sig == ref_sig, f"{part} q={qk} seed={seed}: workload_signature {tag} != {ref_tag}")
            rec = dict(r)
            rec["part"] = part
            rec["tag"] = tag
            rec["hostname"] = host
            rec["kairos_job_name"] = job_name
            rec["physical_node"] = phys_node
            rows_by_part.setdefault(part, []).append(rec)
            json_rows_by_run_key[(part, tag, qk, int(seed))] = rec

    # Verify required same-node full_morphserve anchor FIRST in e2_loo_q040 for clean table ordering
    full_loo = ROOT / "e2_loo_q040" / "full_morphserve" / "m23-suite-a-report.json"
    verify_report("e2_loo_q040", "full_morphserve", "morphserve", False, [0.40], 2026, full_loo)

    for part, specs in EXPECTED_PARTS.items():
        for tag, pol, guard, qlist in specs:
            verify_report(part, tag, pol, guard, qlist, 2026, ROOT / part / tag / "m23-suite-a-report.json")

    for tag, pol, guard, seeds in EXPECTED_E2A:
        for s in seeds:
            verify_report(
                "e2_q040_guard_off_3seed",
                tag,
                pol,
                guard,
                [0.40],
                s,
                ROOT / "e2_q040_guard_off_3seed" / tag / f"seed_{s}" / "m23-suite-a-report.json",
            )

    # 2. Verify exact effective_policy_config diffs (guard pairs & all 6 LOO ablations)
    ms_off_cfg = eff_cfg_by_key.get(("e1_q080_40gb", "morphserve_guard_off", 2026))
    ms_on_cfg = eff_cfg_by_key.get(("e1_q080_40gb", "morphserve_guard_on", 2026))
    if ms_off_cfg and ms_on_cfg:
        check(
            _cfg_diff_keys(ms_off_cfg, ms_on_cfg) == {"enable_dit_slo_preempt_guard"},
            f"e1_q080_40gb morphserve guard diff != {{enable_dit_slo_preempt_guard}}: {sorted(_cfg_diff_keys(ms_off_cfg, ms_on_cfg))}",
        )
    pc_off_cfg = eff_cfg_by_key.get(("e1_guard_3x2", "prism_cow_guard_off", 2026))
    pc_on_cfg = eff_cfg_by_key.get(("e1_guard_3x2", "prism_cow_guard_on", 2026))
    if pc_off_cfg and pc_on_cfg:
        check(
            _cfg_diff_keys(pc_off_cfg, pc_on_cfg) == {"enable_dit_slo_preempt_guard"},
            f"e1_guard_3x2 prism_cow guard diff != {{enable_dit_slo_preempt_guard}}: {sorted(_cfg_diff_keys(pc_off_cfg, pc_on_cfg))}",
        )
    loo_full_cfg = eff_cfg_by_key.get(("e2_loo_q040", "full_morphserve", 2026))
    e2a_ms26_cfg = eff_cfg_by_key.get(("e2_q040_guard_off_3seed", "morphserve_guard_off", 2026))
    if loo_full_cfg and e2a_ms26_cfg:
        check(
            loo_full_cfg == e2a_ms26_cfg,
            f"e2_loo full_morphserve != e2_3seed morphserve_guard_off: {sorted(_cfg_diff_keys(loo_full_cfg, e2a_ms26_cfg))}",
        )
    if loo_full_cfg:
        for ab_tag, (exp_keys, exp_vals) in EXPECTED_LOO_DIFFS.items():
            ab_cfg = eff_cfg_by_key.get(("e2_loo_q040", ab_tag, 2026))
            if ab_cfg:
                dk = _cfg_diff_keys(loo_full_cfg, ab_cfg)
                check(dk == exp_keys, f"LOO {ab_tag} diff keys={sorted(dk)} != {sorted(exp_keys)}")
                for k, v in exp_vals.items():
                    check(ab_cfg.get(k) == v, f"LOO {ab_tag}: {k}={ab_cfg.get(k)!r} != {v!r}")

    # 3. Verify provenance completed_runs count matches local JSONs per part
    for part, prov in prov_by_part.items():
        check(
            len(prov.get("completed_runs") or []) == len(rows_by_part.get(part, [])),
            f"{part}: provenance completed_runs={len(prov.get('completed_runs') or [])} != local JSON rows={len(rows_by_part.get(part, []))}",
        )

    # 4. Verify synced container logs (BUILD_INFO, GPU cleanup, zero driver errors, and exact 30/30 log-vs-JSON parity)
    log_summaries_by_key: dict[tuple[str, str, float, int], dict[str, Any]] = {}
    for jn, lf in SYNCED_LOG_FILES.items():
        check(lf.is_file(), f"missing synced log {lf}")
        if not lf.is_file():
            continue
        parsed = parse_job_logs(jn, lf.read_text(encoding="utf-8", errors="replace").splitlines())
        check(parsed["build_verified"], f"{lf}: BUILD_INFO_VERIFIED not found")
        check(parsed["all_gpu_clean_apps_none"], f"{lf}: GPU cleanup apps=none check failed")
        check(len(parsed["wavee_error_lines"]) == 0, f"{lf}: wavee_error_lines={parsed['wavee_error_lines']}")
        if jn in jobs_provenance:
            jobs_provenance[jn]["synced_log_lines"] = parsed["lines_fetched"]
            jobs_provenance[jn]["build_verified"] = parsed["build_verified"]
            jobs_provenance[jn]["gpu_clean_count"] = parsed["gpu_clean_count"]
            jobs_provenance[jn]["all_gpu_clean_apps_none"] = parsed["all_gpu_clean_apps_none"]
            jobs_provenance[jn]["cuda_allocator_oom_retries_total"] = parsed["cuda_allocator_oom_retries_total"]
            jobs_provenance[jn]["cuda_allocator_oom_retries_by_subrun"] = parsed["cuda_allocator_oom_retries_by_subrun"]
            jobs_provenance[jn]["completed_summaries_count"] = len(parsed["summaries"])
        for s in parsed["summaries"]:
            rkey = (s["part"], s["tag"], round(float(s["offered_qps"]), 2), int(s["seed"]))
            check(rkey not in log_summaries_by_key, f"duplicate log summary for {rkey}")
            log_summaries_by_key[rkey] = s

    log_json_matched = 0
    log_json_mismatches: list[str] = []
    for rkey, jrow in sorted(json_rows_by_run_key.items()):
        lrow = log_summaries_by_key.get(rkey)
        check(lrow is not None, f"missing synced log summary for {rkey}")
        if lrow is None:
            continue
        row_ok = True
        for f in LOG_VS_JSON_FIELDS:
            if jrow.get(f) != lrow.get(f):
                row_ok = False
                log_json_mismatches.append(f"{rkey}.{f}: json={jrow.get(f)!r} != log={lrow.get(f)!r}")
        check(row_ok, f"log vs JSON mismatch on {rkey}")
        if row_ok:
            log_json_matched += 1
    check(len(log_summaries_by_key) == len(json_rows_by_run_key), f"log count={len(log_summaries_by_key)} != json count={len(json_rows_by_run_key)}")

    # 5. Cross-part and cross-wave workload signature checks (q=0.40 seed=2026, Wave D b2b & b1b)
    if ("e1_guard_3x2", 0.40, 2026) in sigs_by_key and ("e2_loo_q040", 0.40, 2026) in sigs_by_key:
        check(
            sigs_by_key[("e1_guard_3x2", 0.40, 2026)][1] == sigs_by_key[("e2_loo_q040", 0.40, 2026)][1],
            "e1_guard_3x2 vs e2_loo_q040 q=0.40 seed=2026 workload_signature mismatch",
        )
    if ("e2_q040_guard_off_3seed", 0.40, 2026) in sigs_by_key and ("e2_loo_q040", 0.40, 2026) in sigs_by_key:
        check(
            sigs_by_key[("e2_q040_guard_off_3seed", 0.40, 2026)][1] == sigs_by_key[("e2_loo_q040", 0.40, 2026)][1],
            "e2_q040_guard_off_3seed vs e2_loo_q040 q=0.40 seed=2026 workload_signature mismatch",
        )
    b2b_ms = WAVED_ROOT / "b2b_bagel35g_q080" / "morphserve" / "m23-suite-a-report.json"
    check(b2b_ms.is_file(), f"missing Wave D cross-check file {b2b_ms}")
    if b2b_ms.is_file() and ("e1_q080_40gb", 0.80, 2026) in sigs_by_key:
        b2b_r = json.loads(b2b_ms.read_text(encoding="utf-8"))["qps_sweep"][0]
        check(
            workload_signature(b2b_r) == sigs_by_key[("e1_q080_40gb", 0.80, 2026)][1],
            "Wave D b2b vs Wave E e1_q080_40gb workload_signature mismatch",
        )
    b3_rep = WAVED_ROOT / "b3_multinode_16g_q160" / "m25-multinode-2x8-e2e-report.json"
    check(b3_rep.is_file(), f"missing Wave D cross-check file {b3_rep}")
    for s in (2026, 2027, 2028):
        b1b_ms = WAVED_ROOT / "b1b_q040_3seed" / "morphserve" / f"seed_{s}" / "m23-suite-a-report.json"
        check(b1b_ms.is_file(), f"missing Wave D b1b file {b1b_ms}")
        if b1b_ms.is_file() and ("e2_q040_guard_off_3seed", 0.40, s) in sigs_by_key:
            b1b_r = json.loads(b1b_ms.read_text(encoding="utf-8"))["qps_sweep"][0]
            check(
                workload_signature(b1b_r) == sigs_by_key[("e2_q040_guard_off_3seed", 0.40, s)][1],
                f"Wave D b1b vs Wave E e2a seed={s} workload_signature mismatch",
            )

    e1_all = rows_by_part.get("e1_q080_40gb", []) + rows_by_part.get("e1_guard_3x2", []) + rows_by_part.get("e1_q015_025", [])
    e2_all = rows_by_part.get("e2_q040_guard_off_3seed", []) + rows_by_part.get("e2_loo_q040", [])

    # LOO deltas vs same-node Full anchor (require e2_loo_q040/full_morphserve)
    loo_rows = {r["tag"]: r for r in rows_by_part.get("e2_loo_q040", [])}
    full_anchor_source = "e2_loo_q040/full_morphserve" if "full_morphserve" in loo_rows else "e2_q040_guard_off_3seed/morphserve_guard_off/seed_2026"
    full_ref = loo_rows.get("full_morphserve") or next(
        (r for r in rows_by_part.get("e2_q040_guard_off_3seed", []) if r["tag"] == "morphserve_guard_off" and int(r["seed"]) == 2026),
        None,
    )
    loo_deltas: dict[str, Any] = {}
    if full_ref:
        for tag, _pol, _g, _q in EXPECTED_PARTS["e2_loo_q040"]:
            if tag in loo_rows:
                r = loo_rows[tag]
                loo_deltas[tag] = {
                    "turn_slo_pct": r["steady_turn_slo_attainment_pct"],
                    "delta_turn_pp": round(r["steady_turn_slo_attainment_pct"] - full_ref["steady_turn_slo_attainment_pct"], 2),
                    "sess_slo_pct": r["joint_slo_attainment_pct"],
                    "delta_sess_pp": round(r["joint_slo_attainment_pct"] - full_ref["joint_slo_attainment_pct"], 2),
                    "steady_turn_goodput_tps": r["steady_turn_goodput_tps"],
                    "ar_ttft_p95_ms": r["ar_ttft_p95_ms"],
                    "ar_tpot_p95_ms": r["ar_tpot_p95_ms"],
                    "dit_turn_p95_ms": r["dit_turn_p95_ms"],
                    "all_session_dit_p95_ms": r.get("all_session_dit_p95_ms"),
                    "active_jct_p95_ms": r["active_jct_p95_ms"],
                    "all_session_active_jct_p95_ms": r.get("all_session_active_jct_p95_ms"),
                    "kv_host_swap_outs": r["kv_host_swap_outs"],
                    "steady_oom_sessions": r.get("steady_oom_sessions"),
                    "oom_sessions": r.get("oom_sessions"),
                    "steady_state_survival_pct": r.get("steady_state_survival_pct"),
                    "vmm_physical_pool_mib": r.get("vmm_physical_pool_mib"),
                    "vmm_overflow_creates": r.get("vmm_overflow_creates"),
                    "peak_pytorch_reserved_mib": r.get("peak_pytorch_reserved_mib"),
                    "host_shmem_delta_gib": r.get("host_shmem_delta_gib"),
                }

    # Complete 3x2 guard factorial pairing Wave D b1a (MorphServe, Prism+WT) with Wave E e1_guard_3x2 (Prism+CoW)
    guard_3x2_rows: list[dict[str, Any]] = []
    guard_3x2_deltas: dict[str, Any] = {}
    b1a_root = WAVED_ROOT / "b1a_guard_ablation"
    b1a_prov_path = b1a_root / "kairos-job-provenance.json"
    check(b1a_prov_path.is_file(), f"missing Wave D b1a provenance {b1a_prov_path}")
    b1a_prov = json.loads(b1a_prov_path.read_text(encoding="utf-8")) if b1a_prov_path.is_file() else {}
    b1a_node = b1a_prov.get("physical_node")
    b1a_job = b1a_prov.get("kairos_job_name")
    b1a_specs = [
        ("morphserve", "morphserve_guard_off", "no_dit_slo_guard", False, "waved_b1a", b1a_root / "no_dit_slo_guard" / "m23-suite-a-report.json"),
        ("morphserve", "morphserve_guard_on", "morphserve", True, "waved_b1a", b1a_root / "morphserve" / "m23-suite-a-report.json"),
        ("prism_wt", "prism_wt_guard_off", "prism_tetriserve_whole_turn", False, "waved_b1a", b1a_root / "prism_tetriserve_whole_turn" / "m23-suite-a-report.json"),
        ("prism_wt", "prism_wt_guard_on", "prism_tetriserve_wt_guard", True, "waved_b1a", b1a_root / "prism_tetriserve_wt_guard" / "m23-suite-a-report.json"),
    ]
    gmap: dict[tuple[str, float, bool], dict[str, Any]] = {}
    for family, canonical_tag, exp_pol, guard_val, src, rpath in b1a_specs:
        check(rpath.is_file(), f"missing Wave D b1a report {rpath}")
        if rpath.is_file():
            d = json.loads(rpath.read_text(encoding="utf-8"))
            check(d.get("status") == "ok", f"{rpath}: status={d.get('status')}")
            check(int(d.get("seed", -1)) == 2026, f"{rpath}: seed={d.get('seed')} != 2026")
            b1a_by_q = {round(float(row["offered_qps"]), 2): row for row in d.get("qps_sweep", [])}
            for qk in (0.40, 1.10):
                check(qk in b1a_by_q, f"{rpath}: missing qps={qk}")
                if qk not in b1a_by_q:
                    continue
                row = b1a_by_q[qk]
                check(row.get("policy_name") == exp_pol, f"{rpath} q={qk}: policy_name={row.get('policy_name')} != {exp_pol}")
                if ("e1_guard_3x2", qk, 2026) in sigs_by_key:
                    ref_tag, ref_sig = sigs_by_key[("e1_guard_3x2", qk, 2026)]
                    check(
                        workload_signature(row) == ref_sig,
                        f"e1_guard_3x2 vs waved_b1a {family} guard={guard_val} q={qk}: workload_signature != {ref_tag}",
                    )
                entry = _compact_table_row(row)
                entry["tag"] = canonical_tag
                entry["family"] = family
                entry["enable_dit_slo_preempt_guard"] = guard_val
                entry["source"] = src
                entry["seed"] = 2026
                entry["hostname"] = d.get("hostname")
                entry["kairos_job_name"] = b1a_job
                entry["physical_node"] = b1a_node
                guard_3x2_rows.append(entry)
                gmap[(family, qk, guard_val)] = entry
    for row in rows_by_part.get("e1_guard_3x2", []):
        qk = round(float(row["offered_qps"]), 2)
        guard_val = bool(row["enable_dit_slo_preempt_guard"])
        entry = _compact_table_row(row)
        entry["family"] = "prism_cow"
        entry["source"] = "wavee_e1_guard_3x2"
        guard_3x2_rows.append(entry)
        gmap[("prism_cow", qk, guard_val)] = entry
    for family in ("morphserve", "prism_wt", "prism_cow"):
        for qk in (0.40, 1.10):
            r_off = gmap.get((family, qk, False))
            r_on = gmap.get((family, qk, True))
            check(r_off is not None and r_on is not None, f"3x2 guard factorial incomplete for {family} q={qk}")
            if r_off and r_on:
                guard_3x2_deltas[f"{family}_q{qk:.2f}"] = {
                    "delta_turn_slo_pp_on_minus_off": round(
                        r_on["steady_turn_slo_attainment_pct"] - r_off["steady_turn_slo_attainment_pct"], 2
                    ),
                    "delta_sess_slo_pp_on_minus_off": round(
                        r_on["joint_slo_attainment_pct"] - r_off["joint_slo_attainment_pct"], 2
                    ),
                    "delta_steady_turn_goodput_tps_on_minus_off": round(
                        r_on["steady_turn_goodput_tps"] - r_off["steady_turn_goodput_tps"], 4
                    ),
                    "delta_ar_tpot_p95_ms_on_minus_off": round(r_on["ar_tpot_p95_ms"] - r_off["ar_tpot_p95_ms"], 2),
                    "delta_dit_turn_p95_ms_on_minus_off": round(r_on["dit_turn_p95_ms"] - r_off["dit_turn_p95_ms"], 2),
                }

    summary = {
        "schema": "morphserve.wavee.audit_summary.v1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "status": "ok" if not issues else "failed",
        "checks_passed": checks,
        "issues_count": len(issues),
        "issues": issues,
        "jobs_provenance": jobs_provenance,
        "log_vs_json_crosscheck": {
            "matched": log_json_matched,
            "expected": len(json_rows_by_run_key),
            "mismatches_count": len(log_json_mismatches),
            "mismatches": log_json_mismatches,
        },
        "verified_counts": {
            "e1_q080_40gb": len(rows_by_part.get("e1_q080_40gb", [])),
            "e1_guard_3x2": len(rows_by_part.get("e1_guard_3x2", [])),
            "e1_q015_025": len(rows_by_part.get("e1_q015_025", [])),
            "e2_q040_guard_off_3seed": len(rows_by_part.get("e2_q040_guard_off_3seed", [])),
            "e2_loo_q040": len(rows_by_part.get("e2_loo_q040", [])),
            "total_verified": sum(len(v) for v in rows_by_part.values()),
        },
        "tables": {
            "e1_q080_40gb": [_compact_table_row(r) for r in rows_by_part.get("e1_q080_40gb", [])],
            "e1_guard_3x2_complete_3x2": guard_3x2_rows,
            "e1_guard_3x2_deltas_on_minus_off": guard_3x2_deltas,
            "e1_q015_025": [_compact_table_row(r) for r in rows_by_part.get("e1_q015_025", [])],
            "e2_q040_guard_off_3seed": [_compact_table_row(r) for r in rows_by_part.get("e2_q040_guard_off_3seed", [])],
            "e2_loo_q040": [_compact_table_row(r) for r in rows_by_part.get("e2_loo_q040", [])],
        },
        "e2_q040_guard_off_3seed_stats": compute_e2a_3seed_stats(e2_all),
        "loo_full_anchor_source": full_anchor_source,
        "loo_full_anchor": _compact_table_row(full_ref) if full_ref else None,
        "loo_deltas_vs_full": loo_deltas,
        "waved_cross_checks": load_waved_cross_checks(e1_all, e2_all),
    }
    out_path = ROOT / "wavee_audit_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_path} status={summary['status']} checks_passed={checks} issues={len(issues)}")
    return 0 if not issues else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("logs", "full"), required=True)
    ap.add_argument(
        "--jobs",
        nargs="+",
        default=[
            "ms-wavee-e1-e1d49e5-8g",
            "ms-wavee-e2-e1d49e5-8g",
            "ms-wavee-e1r-e1d49e5-8g",
            "ms-wavee-e2r-e1d49e5-8g",
        ],
        help="Kairos job names for --mode logs",
    )
    ap.add_argument("--update-provenance", action="store_true", help="Sync provenance files to executed parts only")
    args = ap.parse_args()
    if args.mode == "logs":
        return run_logs_audit(args.jobs, update_provenance=args.update_provenance)
    return run_full_synced_audit()


if __name__ == "__main__":
    raise SystemExit(main())
