#!/usr/bin/env python3
"""Programmatic provenance persistence, full pod log audit, and parity check for Wave D Batch 3 (2x8 16-GPU, Fig. 9b)."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, "/mnt/e/000_code/zyd-2026/kairos-toolkit/tools")
import kairos_api  # noqa: E402

BASE = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-waved-e1d49e5")
SPEC_DIR = BASE / "_specs"
OUT_DIR = BASE / "b3_multinode_16g_q160"
REF_E2E = Path(
    "/mnt/e/000_code/zyd-2026/morphserve/results/06_generality_quotas_and_multinode/multinode_2x8_16gpu/m25-multinode-2x8-e2e-report.json"
)
REF_MKV = Path(
    "/mnt/e/000_code/zyd-2026/morphserve/results/06_generality_quotas_and_multinode/multinode_2x8_16gpu/pre_wave2_mono_kvswap_b856dca/m25-multinode-2x8-e2e-report.json"
)

NS = "user-jjjkairos"
JOB_NAME = "ms-waved-b3-16g-e1d49e5"
RUN_ID = "waved_b3_16g_e1d49e5"
EXPECTED_SHORT = "e1d49e5"
EXPECTED_COMMIT = "e1d49e567ae25c1a89493b58d50de3c75333349a"
EXPECTED_IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"

POLICIES = (
    "morphserve",
    "prism_tetriserve_whole_turn",
    "prism_tetriserve_cow",
    "static_nccl_fission_kvswap",
    "monolithic_kv_swap",
)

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


def extract_uuids(rf: dict[str, Any]) -> list[str]:
    return [ln.split(",")[1].strip() for ln in (rf.get("nvidia_smi") or [])]


def audit_pod_logs(pod_name: str, lines: list[str], node_rank: int) -> dict[str, Any]:
    fatal_tokens = (
        "Traceback (most recent call last)",
        "RuntimeError:",
        "[WAVED-B3-ERROR]",
        f"[WAVED-B3-NODE{node_rank}-ERROR]",
        "NODE_ERROR",
        "WORKER_FATAL",
        "WORKER_FAULT",
    )
    fatal_lines = [ln for ln in lines if any(t in ln for t in fatal_tokens)]
    cur_stage = "init"
    oom_warns_by_stage: dict[str, int] = {}
    clean_lines: list[str] = []
    for ln in lines:
        if "STEP 1: Live 2x8 fabric spotcheck" in ln:
            cur_stage = "spotcheck"
        elif f"START policy=" in ln or f"WAIT policy=" in ln:
            for pol in POLICIES:
                if f"policy={pol}" in ln:
                    cur_stage = pol
                    break
        if "CUDACachingAllocator.cpp" in ln and "OOM" in ln:
            oom_warns_by_stage[cur_stage] = oom_warns_by_stage.get(cur_stage, 0) + 1
        if "[WAVED-B3-GPU-CLEAN" in ln:
            clean_lines.append(ln)
    has_build_ok = any(f"BUILD_INFO_VERIFIED node_rank={node_rank} short_commit={EXPECTED_SHORT}" in ln for ln in lines)
    has_rf_ok = any(f"RUNTIME_FACTS_AUGMENTED node_rank={node_rank}" in ln for ln in lines)
    has_done_ok = any(f"ALL DONE node_rank={node_rank} rc=0" in ln for ln in lines)
    return {
        "pod_name": pod_name,
        "node_rank": node_rank,
        "total_lines": len(lines),
        "truncated_at_10k": len(lines) >= 10000,
        "fatal_error_lines": fatal_lines,
        "cuda_alloc_oom_warnings_total": sum(oom_warns_by_stage.values()),
        "cuda_alloc_oom_warnings_by_stage": oom_warns_by_stage,
        "gpu_clean_checks_count": len(clean_lines),
        "all_gpu_clean_apps_none": all("apps=none" in ln for ln in clean_lines) and len(clean_lines) == 6,
        "has_build_verified": has_build_ok,
        "has_runtime_facts_augmented": has_rf_ok,
        "has_all_done_rc0": has_done_ok,
    }


def main() -> int:
    issues: list[str] = []
    checks_passed = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal checks_passed
        if cond:
            checks_passed += 1
        else:
            issues.append(msg)

    # 1. Load local artifacts + fetch live Kairos job provenance & full logs
    binfo = json.loads((OUT_DIR / "BUILD_INFO.json").read_text(encoding="utf-8"))
    rf0 = json.loads((OUT_DIR / "runtime-facts-node0.json").read_text(encoding="utf-8"))
    rf1 = json.loads((OUT_DIR / "runtime-facts-node1.json").read_text(encoding="utf-8"))

    kairos_api.login()
    jst, job_detail = kairos_api.req("GET", f"/api/jobs/{NS}/{JOB_NAME}")
    check(jst == 200 and isinstance(job_detail, dict), f"Kairos job GET failed: status={jst}")

    pods = sorted(job_detail.get("pods") or [], key=lambda p: (0 if "master" in str(p.get("name", "")) else 1, str(p.get("name", ""))))
    check(len(pods) == 2, f"Expected 2 pods, got {len(pods)}")

    master_pod = next((p for p in pods if "master" in str(p.get("name", ""))), pods[0])
    worker_pod = next((p for p in pods if "worker" in str(p.get("name", ""))), pods[-1])

    uuids_n0 = extract_uuids(rf0)
    uuids_n1 = extract_uuids(rf1)
    all_16_uuids = uuids_n0 + uuids_n1
    node0_name = str(master_pod.get("node"))
    node1_name = str(worker_pod.get("node"))

    provenance = {
        "schema": "morphserve.waved.kairos_job_provenance.v2_multinode",
        "subdir": "b3_multinode_16g_q160",
        "namespace": NS,
        "kairos_job_name": JOB_NAME,
        "state": job_detail.get("state"),
        "created_at": job_detail.get("created_at"),
        "image": job_detail.get("image"),
        "replicas": job_detail.get("replicas"),
        "gpus_per_replica": job_detail.get("gpus_per_replica"),
        "total_gpus": job_detail.get("total_gpus"),
        "build_commit": binfo.get("commit"),
        "build_short_commit": binfo.get("short_commit"),
        "build_utc": binfo.get("built_utc"),
        "physical_nodes": [node0_name, node1_name],
        "physical_node_by_rank": {"node0": node0_name, "node1": node1_name},
        "pods": pods,
        "gpu_uuids": all_16_uuids,
        "gpu_uuids_by_node": {
            node0_name: uuids_n0,
            node1_name: uuids_n1,
        },
        "gpu_uuids_by_rank": {
            "node0": uuids_n0,
            "node1": uuids_n1,
        },
        "restarts": sum(int(p.get("restarts", 0)) for p in pods),
    }
    prov_path = OUT_DIR / "kairos-job-provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Provenance & runtime-facts checks
    check(binfo.get("short_commit") == EXPECTED_SHORT, f"BUILD_INFO short_commit={binfo.get('short_commit')}")
    check(binfo.get("commit") == EXPECTED_COMMIT, f"BUILD_INFO commit={binfo.get('commit')}")
    check(binfo.get("runtime_image") == EXPECTED_IMAGE, f"BUILD_INFO runtime_image={binfo.get('runtime_image')}")
    check(job_detail.get("state") == "Succeeded", f"Job state={job_detail.get('state')}")
    check(job_detail.get("replicas") == 2 and job_detail.get("gpus_per_replica") == 8 and job_detail.get("total_gpus") == 16, f"Job shape mismatch: {job_detail}")
    check(all(p.get("phase") == "Succeeded" and int(p.get("restarts", -1)) == 0 for p in pods), f"Pod status/restarts issue: {pods}")
    check(node0_name != node1_name and node0_name.startswith("gpu") and node1_name.startswith("gpu"), f"Nodes not two distinct GPU hosts: {node0_name}, {node1_name}")
    check(len(uuids_n0) == 8 and len(uuids_n1) == 8 and len(set(all_16_uuids)) == 16, f"Expected 16 unique GPU UUIDs, got {len(set(all_16_uuids))}")

    for rk, rf, exp_node, exp_uuids in ((0, rf0, node0_name, uuids_n0), (1, rf1, node1_name, uuids_n1)):
        devs = (rf.get("cuda") or {}).get("devices") or []
        check(len(devs) == 8 and all(d.get("name") == "NVIDIA A100-PCIE-40GB" for d in devs), f"node{rk} CUDA devices mismatch")
        init_lines = rf.get("initial_gpu_snapshot") or []
        init_uuids = [ln.split(",")[1].strip() for ln in init_lines]
        init_mem = [ln.split(",")[-1].strip() for ln in init_lines]
        check(init_uuids == exp_uuids, f"node{rk} initial_gpu_snapshot UUID mismatch")
        check(all(m in ("0 MiB", "4 MiB") for m in init_mem), f"node{rk} non-idle initial GPU mem: {init_mem}")
        penv = rf.get("pod_env") or {}
        check(penv.get("RANK") == str(rk) and penv.get("WORLD_SIZE") == "2", f"node{rk} RANK/WORLD_SIZE={penv}")
        check(penv.get("NCCL_IB_DISABLE") == "1", f"node{rk} NCCL_IB_DISABLE={penv.get('NCCL_IB_DISABLE')}")
        check(penv.get("KAIROS_BUILD") == EXPECTED_SHORT and penv.get("KAIROS_RUN_ID") == RUN_ID, f"node{rk} KAIROS env={penv}")
        check(bool(penv.get("MASTER_ADDR")) and bool(penv.get("MASTER_PORT")), f"node{rk} missing MASTER_ADDR/MASTER_PORT")

    # 2. Full pod log audit (both master-0 and worker-0)
    log_audits: dict[str, Any] = {}
    for rk, pod in ((0, master_pod), (1, worker_pod)):
        pname = str(pod["name"])
        lst, lbody = kairos_api.req("GET", f"/api/jobs/{NS}/{JOB_NAME}/logs?pod={pname}&tail=10000")
        check(lst == 200 and isinstance(lbody, dict) and isinstance(lbody.get("lines"), list), f"Failed fetching logs for {pname}")
        lines = lbody.get("lines", []) if isinstance(lbody, dict) else []
        la = audit_pod_logs(pname, lines, rk)
        log_audits[f"node{rk}"] = la
        check(not la["truncated_at_10k"], f"{pname} logs truncated at 10k lines ({la['total_lines']})")
        check(len(la["fatal_error_lines"]) == 0, f"{pname} fatal error lines: {la['fatal_error_lines'][:3]}")
        check(la["all_gpu_clean_apps_none"], f"{pname} GPU clean checks incomplete: count={la['gpu_clean_checks_count']}")
        check(la["has_build_verified"] and la["has_runtime_facts_augmented"] and la["has_all_done_rc0"], f"{pname} missing startup/completion markers")

    # 3. Spec provenance roundtrip check
    driver_txt = (SPEC_DIR / "driver_waved_b3.py").read_text(encoding="utf-8")
    run_sh_txt = (SPEC_DIR / "run_waved_b3.sh").read_text(encoding="utf-8")
    job_spec = json.loads((SPEC_DIR / "job_waved_b3.json").read_text(encoding="utf-8"))
    check(job_spec.get("name") == JOB_NAME and job_spec.get("workers") == 2 and job_spec.get("gpus_per_worker") == 8 and job_spec.get("mount_shared") is True, "job_waved_b3.json shape mismatch")
    sh_b64 = job_spec["command"].split("printf '%s' '", 1)[1].split("'", 1)[0]
    dec_sh = gzip.decompress(base64.b64decode(sh_b64)).decode("utf-8")
    check(dec_sh == run_sh_txt, "job_waved_b3.json shell roundtrip mismatch")
    py_b64 = dec_sh.split("printf '%s' '", 1)[1].split("'", 1)[0]
    dec_py = gzip.decompress(base64.b64decode(py_b64)).decode("utf-8")
    check(dec_py == driver_txt, "run_waved_b3.sh driver roundtrip mismatch")
    for cv in ("HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME", "TMPDIR"):
        check(f'export {cv}="${{MORPHSERVE_LOCAL_TMP}}/' in run_sh_txt, f"Missing /tmp cache pin for {cv}")

    # 4. Fabric spotcheck & E2E report integrity + Wave-2 Fig. 9b parity
    spot = json.loads((OUT_DIR / "m25-multinode-2x8-report.json").read_text(encoding="utf-8"))
    merged = json.loads((OUT_DIR / "m25-multinode-2x8-e2e-report.json").read_text(encoding="utf-8"))
    ref_e2e = json.loads(REF_E2E.read_text(encoding="utf-8"))
    ref_ms = next(r for r in ref_e2e["results"] if r["policy_name"] == "morphserve" and abs(float(r["offered_qps"]) - 1.6) < 1e-6)
    ref_mkv_doc = json.loads(REF_MKV.read_text(encoding="utf-8"))
    ref_mkv = next(r for r in ref_mkv_doc["results"] if r["policy_name"] == "monolithic_kv_swap" and abs(float(r["offered_qps"]) - 1.6) < 1e-6)

    check(spot.get("status") == "ok" and spot.get("ranks_verified") == 16, f"Spotcheck failed: {spot}")
    check(bool((spot.get("cross_node_routing_verification") or {}).get("routing_pass")), "Spotcheck routing_pass false")
    check(merged.get("schema") == "morphserve.osdi27.m25_multinode_2x8_e2e.v3", f"merged schema={merged.get('schema')}")
    check(merged.get("status") == "ok", f"merged status={merged.get('status')}")
    check(merged.get("world_size") == 16 and merged.get("num_nodes") == 2 and merged.get("gpus_per_node") == 8, "merged cluster shape mismatch")
    check(abs(float(merged.get("offered_qps", 0)) - 1.6) < 1e-6 and merged.get("num_sessions") == 384, "merged qps/sessions mismatch")
    check(merged.get("quadrant_counts") == ref_e2e.get("quadrant_counts"), f"quadrant_counts mismatch: {merged.get('quadrant_counts')} vs {ref_e2e.get('quadrant_counts')}")
    check(merged.get("suppressed_cross_node_multigib_kv") is True, "suppressed_cross_node_multigib_kv != True")
    check(int(merged.get("morphserve_max_cross_node_ship_bytes", 1 << 40)) <= 128 * 1024 * 1024, "morphserve_max_cross_node_ship_bytes > 128 MiB")

    by_pol = {r["policy_name"]: r for r in merged.get("results", [])}
    check(tuple(by_pol.keys()) == POLICIES, f"Merged policies={tuple(by_pol.keys())} != {POLICIES}")

    ref_bins = [
        (float(b["t_start_s"]), float(b["t_end_s"]), int(b["sessions"]))
        for b in ref_ms["time_series_10s"]
        if int(b.get("sessions", 0)) > 0
    ]

    comparison_rows: list[dict[str, Any]] = []
    for pol in POLICIES:
        ppath = OUT_DIR / pol / "m25-multinode-2x8-e2e-report.json"
        check(ppath.is_file(), f"Missing per-policy report: {ppath}")
        pdoc = json.loads(ppath.read_text(encoding="utf-8"))
        check(pdoc.get("status") == "ok", f"{pol}: per-policy status={pdoc.get('status')}")
        prow = pdoc["results"][0]
        mrow = by_pol[pol]
        check(prow == mrow, f"{pol}: per-policy row != merged row")

        # Workload, window, completion, stray-GPU & 16-rank invariants
        check(int(mrow.get("num_gpus", -1)) == 16, f"{pol}: num_gpus={mrow.get('num_gpus')}")
        check(len(mrow.get("peak_nvml_by_rank_mib") or {}) == 16, f"{pol}: peak_nvml_by_rank_mib len != 16")
        check(int(mrow.get("error_sessions", -1)) == 0, f"{pol}: error_sessions={mrow.get('error_sessions')}")
        check(int(mrow.get("rejected_sessions", -1)) == 0 and int(mrow.get("steady_rejected_sessions", -1)) == 0, f"{pol}: rejected != 0")
        check(int(mrow.get("completed_sessions", -1)) + int(mrow.get("oom_sessions", -1)) == int(mrow.get("total_sessions", -2)), f"{pol}: completed+oom != total")
        check(int(mrow.get("total_sessions", -1)) == 384 and int(mrow.get("steady_state_sessions", -1)) == 240, f"{pol}: n/steady_n mismatch")
        check(int(mrow.get("total_planned_turns", -1)) == 1162 and int(mrow.get("steady_planned_turns", -1)) == 726, f"{pol}: planned_turns mismatch")
        check(int(mrow.get("steady_sessions_with_ar", -1)) == 156 and int(mrow.get("steady_sessions_with_dit", -1)) == 180, f"{pol}: modality counts mismatch")
        check(mrow.get("steady_state_window_mode") == "time", f"{pol}: window_mode={mrow.get('steady_state_window_mode')}")
        check(float(mrow.get("steady_window_start_s", -1)) == 60.0 and float(mrow.get("steady_window_end_s", -1)) == 210.0, f"{pol}: window bounds mismatch")
        check(abs(float(mrow.get("actual_arrival_qps", -1)) - 1.5958) < 1e-4 and abs(float(mrow.get("actual_steady_arrival_qps", -1)) - 1.6) < 1e-6, f"{pol}: arrival QPS mismatch")
        check(int(mrow.get("nvml_max_stray_pid_count", -1)) == 0 and float(mrow.get("nvml_max_stray_used_mib", -1.0)) == 0.0, f"{pol}: stray GPU pids")
        check(isinstance(mrow.get("vmm_fine_to_super_coalesces"), int), f"{pol}: missing vmm_fine_to_super_coalesces")

        # slo_config exact parity with Wave-2 Fig 9b
        slo_cfg = mrow.get("slo_config") or {}
        exp_slo = dict(EXPECTED_SLO_COMMON)
        exp_slo["cost_model_mode"] = "atlas_3d" if pol == "morphserve" else "legacy_analytical"
        for sk, sv in exp_slo.items():
            check(slo_cfg.get(sk) == sv, f"{pol}: slo_config[{sk}]={slo_cfg.get(sk)!r} != {sv!r}")

        # Exact 10s arrival bin parity vs Wave-2 Fig 9b reference
        pol_bins = [
            (float(b["t_start_s"]), float(b["t_end_s"]), int(b["sessions"]))
            for b in mrow["time_series_10s"]
            if int(b.get("sessions", 0)) > 0
        ]
        check(pol_bins == ref_bins, f"{pol}: 10s arrival-bin mismatch vs Wave-2 reference")

        # Failure-aware quantile invariant
        st_oom = int(mrow["steady_oom_sessions"])
        if st_oom == 0:
            check(mrow["all_session_active_jct_p95_ms"] == mrow["active_jct_p95_ms"], f"{pol}: 0-OOM all_session_active_jct_p95_ms != active_jct_p95_ms")
        else:
            check(mrow["all_session_active_jct_p95_ms"] is None or mrow["all_session_active_jct_p95_ms"] > mrow["active_jct_p95_ms"], f"{pol}: OOM>0 failure-aware JCT check")

        comparison_rows.append({
            "policy_name": pol,
            "steady_joint_slo_pct": float(mrow["joint_slo_attainment_pct"]),
            "steady_turn_slo_pct": float(mrow["steady_turn_slo_attainment_pct"]),
            "steady_ar_slo_sess_pct": float(mrow["steady_ar_slo_attainment_pct"]),
            "steady_ar_slo_turn_pct": float(mrow["steady_turn_ar_slo_attainment_pct"]),
            "steady_dit_slo_sess_pct": float(mrow["steady_dit_slo_attainment_pct"]),
            "steady_dit_slo_turn_pct": float(mrow["steady_turn_dit_slo_attainment_pct"]),
            "ar_ttft_p95_ms": float(mrow["ar_ttft_p95_ms"]),
            "ar_tpot_p95_ms": float(mrow["ar_tpot_p95_ms"]),
            "dit_turn_p95_ms": float(mrow["dit_turn_p95_ms"]),
            "active_jct_p95_ms": float(mrow["active_jct_p95_ms"]),
            "all_session_active_jct_p95_ms": mrow["all_session_active_jct_p95_ms"],
            "cross_node_ships": int(mrow["cross_node_ships"]),
            "max_cross_node_ship_bytes": int(mrow["max_cross_node_ship_bytes"]),
            "max_cross_node_ship_mib": round(float(mrow["max_cross_node_ship_bytes"]) / (1024.0**2), 2),
            "path_a_ships": int(mrow["path_a_ships"]),
            "path_b_local_hot": int(mrow["path_b_local_hot"]),
            "kv_host_swap_outs": int(mrow["kv_host_swap_outs"]),
            "oom_sessions": int(mrow["oom_sessions"]),
            "steady_oom_sessions": int(mrow["steady_oom_sessions"]),
            "steady_state_survival_pct": float(mrow["steady_state_survival_pct"]),
            "vmm_fine_to_super_coalesces": int(mrow["vmm_fine_to_super_coalesces"]),
            "wall_seconds": float(mrow["wall_seconds"]),
            "steady_turn_slo_goodput_rps": float(mrow["steady_turn_slo_goodput_rps"]),
            "joint_slo_goodput_rps": float(mrow["joint_slo_goodput_rps"]),
            "peak_nvml_used_mib": float(mrow["peak_nvml_used_mib"]),
            "host_shmem_delta_gib": float(mrow.get("host_shmem_delta_gib", 0.0)),
        })

    # Verify generate_data_figures.py schema compatibility directly
    g_qps = float(merged.get("offered_qps", 1.6))
    g_rows = [r for r in merged["results"] if abs(float(r.get("offered_qps", g_qps)) - g_qps) < 1e-6]
    check(len(g_rows) == 5, f"generate_data_figures filter returned {len(g_rows)} rows != 5")

    audit_summary = {
        "schema": "morphserve.waved.b3_audit_summary.v1",
        "passed": len(issues) == 0,
        "checks_passed": checks_passed,
        "issues": issues,
        "provenance": provenance,
        "fabric_spotcheck": spot,
        "log_audits": log_audits,
        "comparison_table": comparison_rows,
        "reference_comparisons": {
            "wave2_3cd8760_morphserve": {
                "steady_joint_slo_pct": ref_ms["joint_slo_attainment_pct"],
                "steady_turn_slo_pct": ref_ms["steady_turn_slo_attainment_pct"],
                "steady_ar_slo_sess_pct": ref_ms["steady_ar_slo_attainment_pct"],
                "steady_ar_slo_turn_pct": ref_ms["steady_turn_ar_slo_attainment_pct"],
                "steady_dit_slo_sess_pct": ref_ms["steady_dit_slo_attainment_pct"],
                "steady_dit_slo_turn_pct": ref_ms["steady_turn_dit_slo_attainment_pct"],
                "ar_ttft_p95_ms": ref_ms["ar_ttft_p95_ms"],
                "ar_tpot_p95_ms": ref_ms["ar_tpot_p95_ms"],
                "dit_turn_p95_ms": ref_ms["dit_turn_p95_ms"],
                "active_jct_p95_ms": ref_ms["active_jct_p95_ms"],
                "cross_node_ships": ref_ms["cross_node_ships"],
                "max_cross_node_ship_bytes": ref_ms["max_cross_node_ship_bytes"],
                "oom_sessions": ref_ms["oom_sessions"],
                "wall_seconds": ref_ms["wall_seconds"],
            },
            "pre_wave2_b856dca_monolithic_kv_swap": {
                "steady_joint_slo_pct": ref_mkv["joint_slo_attainment_pct"],
                "steady_turn_slo_pct": ref_mkv["steady_turn_slo_attainment_pct"],
                "steady_ar_slo_sess_pct": ref_mkv["steady_ar_slo_attainment_pct"],
                "steady_ar_slo_turn_pct": ref_mkv["steady_turn_ar_slo_attainment_pct"],
                "steady_dit_slo_sess_pct": ref_mkv["steady_dit_slo_attainment_pct"],
                "steady_dit_slo_turn_pct": ref_mkv["steady_turn_dit_slo_attainment_pct"],
                "ar_ttft_p95_ms": ref_mkv["ar_ttft_p95_ms"],
                "ar_tpot_p95_ms": ref_mkv["ar_tpot_p95_ms"],
                "dit_turn_p95_ms": ref_mkv["dit_turn_p95_ms"],
                "active_jct_p95_ms": ref_mkv["active_jct_p95_ms"],
                "oom_sessions": ref_mkv["oom_sessions"],
                "wall_seconds": ref_mkv["wall_seconds"],
            },
        },
    }
    sum_path = BASE / "waved_b3_audit_summary.json"
    sum_path.write_text(json.dumps(audit_summary, indent=2) + "\n", encoding="utf-8")

    print(f"AUDIT PASSED={audit_summary['passed']} checks_passed={checks_passed} issues={len(issues)}")
    if issues:
        for iss in issues:
            print("  ISSUE:", iss)
    print(f"Wrote provenance: {prov_path}")
    print(f"Wrote audit summary: {sum_path}")
    print("\nNodes:", provenance["physical_nodes"], "Unique GPU UUIDs:", len(set(all_16_uuids)))
    print("Log audits:", json.dumps(log_audits, indent=2))
    print("\nComparison table:")
    for r in comparison_rows:
        print(
            f"  {r['policy_name']:28s} | joint={r['steady_joint_slo_pct']:5.1f}% turn={r['steady_turn_slo_pct']:5.1f}% "
            f"| ar={r['steady_ar_slo_sess_pct']:5.1f}/{r['steady_ar_slo_turn_pct']:5.1f}% "
            f"| dit={r['steady_dit_slo_sess_pct']:4.1f}/{r['steady_dit_slo_turn_pct']:4.1f}% "
            f"| ttft95={r['ar_ttft_p95_ms']:8.2f}ms tpot95={r['ar_tpot_p95_ms']:6.2f}ms "
            f"| dit95={r['dit_turn_p95_ms']/1000:6.2f}s jct95={r['active_jct_p95_ms']/1000:6.2f}s "
            f"| xship={r['cross_node_ships']:2d}({r['max_cross_node_ship_mib']:5.2f}MiB) "
            f"| pathA={r['path_a_ships']:3d} hot={r['path_b_local_hot']:3d} swaps={r['kv_host_swap_outs']:5d} "
            f"| oom={r['oom_sessions']}/{r['steady_oom_sessions']} surv={r['steady_state_survival_pct']:5.1f}% "
            f"| coal={r['vmm_fine_to_super_coalesces']} wall={r['wall_seconds']:7.2f}s"
        )
    return 0 if audit_summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
