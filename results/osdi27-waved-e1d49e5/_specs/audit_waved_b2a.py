#!/usr/bin/env python3
"""Programmatic invariant-enforcing audit for Wave D Batch 2A (Fig. 7a & Fig. 7b: 360s Online Phase-Shift q=0.80 x6 policies)."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
from typing import Any

BASE = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-waved-e1d49e5")
SPEC_DIR = BASE / "_specs"
OUT_DIR = BASE / "b2a_fig7_skew_phaseshift"
REF_SUITE_B = Path(
    "/mnt/e/000_code/zyd-2026/morphserve/results/04_dynamic_workloads_and_sensitivity/phase_shift_360s_q080_and_skew/m23-suite-b-report.json"
)

EXPECTED_COMMIT = "e1d49e567ae25c1a89493b58d50de3c75333349a"
EXPECTED_SHORT_COMMIT = "e1d49e5"
EXPECTED_IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
EXPECTED_JOB_NAME = "ms-waved-b2a-e1d49e5-8g"
EXPECTED_RUN_ID = "waved_b2a_e1d49e5"

POLICIES = (
    "morphserve",
    "prism_tetriserve_whole_turn",
    "prism_tetriserve_cow",
    "static_2u6g_kvswap",
    "static_4u4g_kvswap",
    "static_6u2g_kvswap",
)
PHASES = ("ar80_dit20", "ar20_dit80", "ar50_dit50")

# Exact steady-state modality denominators for phase_shift_360s (n=288, steady=261, warmup=20s):
# - Overall C++ ReportAggregator counts: steady_sessions_with_ar=162, steady_sessions_with_dit=189.
# - Ph2 (n=96, all steady): multi_image_vqa=10 (no DiT) => 86 with DiT; 38 multiturn_edit + 15 dit_t2i = 53 no AR => 43 with AR.
# - Ph3 (n=96, all steady): multi_image_vqa=24 (no DiT) => 72 with DiT; 24 multiturn_edit + 9 dit_t2i = 33 no AR => 63 with AR.
# - Ph1 steady (n=69): 189 - 86 - 72 = 31 with DiT (38 multi_image_vqa no DiT); 162 - 43 - 63 = 56 with AR (13 no AR).
# Uniquely overconstrained and verified to 0.0 pp error across all 6 policies below.
STEADY_WITH_AR = {"ar80_dit20": 56, "ar20_dit80": 43, "ar50_dit50": 63}
STEADY_NO_AR = {"ar80_dit20": 13, "ar20_dit80": 53, "ar50_dit50": 33}
STEADY_WITH_DIT = {"ar80_dit20": 31, "ar20_dit80": 86, "ar50_dit50": 72}
STEADY_NO_DIT = {"ar80_dit20": 38, "ar20_dit80": 10, "ar50_dit50": 24}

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

FIG7_REQ_OVERALL = (
    "policy_name",
    "total_sessions",
    "steady_state_sessions",
    "offered_qps",
    "actual_steady_arrival_qps",
    "oom_sessions",
    "steady_oom_sessions",
    "survival_rate_pct",
    "steady_state_survival_pct",
    "per_phase",
    "time_series_10s",
    "steady_window_start_s",
)
FIG7_REQ_PHASE = (
    "total_sessions",
    "turn_slo_attainment_pct",
    "joint_slo_attainment_pct",
    "ar_slo_attainment_pct",
    "dit_slo_attainment_pct",
    "survival_rate_pct",
    "oom_sessions",
    "ar_ttft_p95_ms",
    "dit_turn_p95_ms",
)


def steady_from_ts10s(row: dict[str, Any], ph: str) -> dict[str, Any]:
    """Exact copy of generate_data_figures.py:_steady_phase_stats."""
    ts = row.get("time_series_10s") or []
    sw_s = float(row.get("steady_window_start_s", 20.0))
    st_n = st_met = st_oom = 0
    for b in ts:
        if float(b.get("t_start_s", -1.0)) >= sw_s - 1e-6 and str(b.get("phase_label")) == ph:
            st_n += int(b.get("sessions", 0))
            st_met += int(b.get("slo_met", 0))
            st_oom += int(b.get("oom", 0))
    return {
        "steady_sessions": st_n,
        "steady_joint_slo_attainment_pct": round(100.0 * st_met / st_n, 1) if st_n else None,
        "steady_oom_sessions": st_oom,
    }


def _phase_of_session_id(sid: str) -> str:
    for ph in PHASES:
        if ph in sid:
            return ph
    raise ValueError(f"Cannot infer phase from session_id={sid!r}")


def main() -> int:
    issues: list[str] = []
    checks_passed = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal checks_passed
        if cond:
            checks_passed += 1
        else:
            issues.append(msg)

    # 1. Provenance & runtime-facts cross-checks
    binfo = json.loads((OUT_DIR / "BUILD_INFO.json").read_text(encoding="utf-8"))
    rfacts = json.loads((OUT_DIR / "runtime-facts.json").read_text(encoding="utf-8"))
    prov = json.loads((OUT_DIR / "kairos-job-provenance.json").read_text(encoding="utf-8"))

    check(binfo.get("short_commit") == EXPECTED_SHORT_COMMIT, f"BUILD_INFO short_commit={binfo.get('short_commit')}")
    check(binfo.get("commit") == EXPECTED_COMMIT, f"BUILD_INFO commit={binfo.get('commit')}")
    check(binfo.get("runtime_image") == EXPECTED_IMAGE, f"BUILD_INFO runtime_image={binfo.get('runtime_image')}")

    check(prov.get("kairos_job_name") == EXPECTED_JOB_NAME, f"prov job={prov.get('kairos_job_name')}")
    check(prov.get("physical_node") == "gpu06", f"prov physical_node={prov.get('physical_node')}")
    check(prov.get("state") == "Succeeded" and prov.get("pod_phase") == "Succeeded", f"prov state={prov.get('state')}/{prov.get('pod_phase')}")
    check(prov.get("restarts") == 0, f"prov restarts={prov.get('restarts')}")
    check(prov.get("replicas") == 1 and prov.get("gpus_per_replica") == 8 and prov.get("total_gpus") == 8, f"prov gpu shape={prov}")
    check(prov.get("build_commit") == binfo.get("commit"), "prov build_commit != BUILD_INFO commit")
    check(prov.get("build_utc") == binfo.get("built_utc"), "prov build_utc != BUILD_INFO built_utc")
    check(prov.get("image") == EXPECTED_IMAGE, f"prov image={prov.get('image')}")

    rf_devs = (rfacts.get("cuda") or {}).get("devices") or []
    check(len(rf_devs) == 8 and all(d.get("name") == "NVIDIA A100-PCIE-40GB" for d in rf_devs), f"runtime-facts cuda devices mismatch: {len(rf_devs)}")
    rf_smi_uuids = [ln.split(",")[1].strip() for ln in (rfacts.get("nvidia_smi") or [])]
    rf_init_lines = rfacts.get("initial_gpu_snapshot") or []
    rf_init_uuids = [ln.split(",")[1].strip() for ln in rf_init_lines]
    rf_init_mem = [ln.split(",")[-1].strip() for ln in rf_init_lines]
    check(len(prov.get("gpu_uuids", [])) == 8, f"Expected 8 GPU UUIDs, got {len(prov.get('gpu_uuids', []))}")
    check(prov.get("gpu_uuids") == rf_smi_uuids, "prov gpu_uuids != runtime-facts nvidia_smi UUIDs")
    check(prov.get("gpu_uuids") == rf_init_uuids, "prov gpu_uuids != runtime-facts initial_gpu_snapshot UUIDs")
    check(all(m == "0 MiB" for m in rf_init_mem), f"Non-zero pre-start GPU memory: {rf_init_mem}")
    check(rfacts.get("hostname") == prov.get("pod_name"), f"runtime-facts hostname={rfacts.get('hostname')} != pod_name={prov.get('pod_name')}")
    pod_env = rfacts.get("pod_env") or {}
    check(pod_env.get("KAIROS_BUILD") == EXPECTED_SHORT_COMMIT and pod_env.get("KAIROS_RUN_ID") == EXPECTED_RUN_ID, f"runtime-facts pod_env={pod_env}")

    # 2. Spec provenance roundtrip check (job_waved_b2a.json -> run_waved_b2a.sh -> driver_waved_b2a.py)
    driver_py_text = (SPEC_DIR / "driver_waved_b2a.py").read_text(encoding="utf-8")
    run_sh_text = (SPEC_DIR / "run_waved_b2a.sh").read_text(encoding="utf-8")
    job_spec = json.loads((SPEC_DIR / "job_waved_b2a.json").read_text(encoding="utf-8"))
    check(job_spec.get("name") == EXPECTED_JOB_NAME and job_spec.get("workers") == 1 and job_spec.get("gpus_per_worker") == 8 and job_spec.get("mount_shared") is True, "job_waved_b2a.json shape mismatch")
    check(job_spec.get("image") == EXPECTED_IMAGE, "job_waved_b2a.json image mismatch")
    sh_b64 = job_spec["command"].split("printf '%s' '", 1)[1].split("'", 1)[0]
    dec_sh = gzip.decompress(base64.b64decode(sh_b64)).decode("utf-8")
    check(dec_sh == run_sh_text, "job_waved_b2a.json embedded shell != run_waved_b2a.sh")
    py_b64 = dec_sh.split("printf '%s' '", 1)[1].split("'", 1)[0]
    dec_py = gzip.decompress(base64.b64decode(py_b64)).decode("utf-8")
    check(dec_py == driver_py_text, "run_waved_b2a.sh embedded driver != driver_waved_b2a.py")
    for cache_var in ("HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME", "TMPDIR"):
        check(f'export {cache_var}="${{MORPHSERVE_LOCAL_TMP}}/' in run_sh_text, f"Missing /tmp cache pin for {cache_var}")

    # 3. Reference trace parity check against Wave-2 m23-suite-b-report.json
    ref_doc = json.loads(REF_SUITE_B.read_text(encoding="utf-8"))
    ref_ps = ref_doc["phase_shift_360s"]
    ref_ms = next(r for r in ref_ps["results"] if r["policy_name"] == "morphserve")
    ref_bins = [
        (float(b["t_start_s"]), float(b["t_end_s"]), int(b["sessions"]), str(b.get("phase_label", "")))
        for b in ref_ms["time_series_10s"]
        if int(b.get("sessions", 0)) > 0
    ]

    # 4. Merged vs per-policy integrity & deep invariant checks
    merged = json.loads((OUT_DIR / "m23-suite-b-report.json").read_text(encoding="utf-8"))
    check(merged.get("schema") == "morphserve.osdi27.m23_suite_b.v3", f"merged schema={merged.get('schema')}")
    check(merged.get("status") == "ok", f"merged status={merged.get('status')}")
    check(merged.get("num_gpus") == 8, f"merged num_gpus={merged.get('num_gpus')}")
    ps = merged["phase_shift_360s"]
    check(ps.get("num_sessions") == 288 and abs(float(ps.get("offered_qps", 0)) - 0.80) < 1e-6, f"merged suite mismatch: n={ps.get('num_sessions')} qps={ps.get('offered_qps')}")
    check(ps.get("phase_schedule") == ref_ps.get("phase_schedule"), "phase_schedule mismatch vs reference Wave-2 Suite-B report")

    by_pol = {r["policy_name"]: r for r in ps["results"]}
    check(tuple(by_pol.keys()) == POLICIES, f"merged policy keys={tuple(by_pol.keys())} != {POLICIES}")

    non_vacuous_by_pol: dict[str, dict[str, Any]] = {}
    ph1_warmup_deltas: dict[str, dict[str, Any]] = {}
    fig7_contract_ok = True

    for pol in POLICIES:
        p_path = OUT_DIR / pol / "m23-suite-b-report.json"
        if not p_path.is_file():
            issues.append(f"missing per-policy report: {p_path}")
            continue
        pdoc = json.loads(p_path.read_text(encoding="utf-8"))
        check(pdoc.get("status") == "ok", f"{pol}: per-policy status={pdoc.get('status')}")
        prow = pdoc["phase_shift_360s"]["results"][0]
        mrow = by_pol[pol]
        check(prow == mrow, f"{pol}: per-policy JSON != merged JSON")

        # Core workload, window, completion, stray-GPU & VMM invariants
        check(int(mrow.get("error_sessions", -1)) == 0, f"{pol}: error_sessions={mrow.get('error_sessions')}")
        check(int(mrow.get("rejected_sessions", -1)) == 0 and int(mrow.get("steady_rejected_sessions", -1)) == 0, f"{pol}: rejected={mrow.get('rejected_sessions')}/{mrow.get('steady_rejected_sessions')}")
        check(int(mrow.get("completed_sessions", -1)) + int(mrow.get("oom_sessions", -1)) == int(mrow.get("total_sessions", -2)), f"{pol}: completed+oom != total")
        check(int(mrow.get("total_sessions", -1)) == 288 and int(mrow.get("steady_state_sessions", -1)) == 261, f"{pol}: n={mrow.get('total_sessions')}/{mrow.get('steady_state_sessions')} != 288/261")
        check(int(mrow.get("steady_sessions_with_ar", -1)) == 162 and int(mrow.get("steady_sessions_with_dit", -1)) == 189, f"{pol}: modality counts={mrow.get('steady_sessions_with_ar')}/{mrow.get('steady_sessions_with_dit')}")
        check(int(mrow.get("total_planned_turns", -1)) == 850 and int(mrow.get("steady_planned_turns", -1)) == 780, f"{pol}: planned turns={mrow.get('total_planned_turns')}/{mrow.get('steady_planned_turns')}")
        check(mrow.get("steady_state_window_mode") == "time", f"{pol}: steady_state_window_mode={mrow.get('steady_state_window_mode')}")
        check(float(mrow.get("steady_window_start_s", -1)) == 20.0 and float(mrow.get("steady_window_end_s", -1)) == 358.75, f"{pol}: window=[{mrow.get('steady_window_start_s')},{mrow.get('steady_window_end_s')}]")
        check(abs(float(mrow.get("actual_arrival_qps", -1)) - 0.8) < 1e-6 and abs(float(mrow.get("actual_steady_arrival_qps", -1)) - 0.7705) < 1e-6, f"{pol}: arrival QPS={mrow.get('actual_arrival_qps')}/{mrow.get('actual_steady_arrival_qps')}")
        check(int(mrow.get("nvml_max_stray_pid_count", -1)) == 0 and float(mrow.get("nvml_max_stray_used_mib", -1.0)) == 0.0, f"{pol}: stray GPU pids={mrow.get('nvml_max_stray_pid_count')} mib={mrow.get('nvml_max_stray_used_mib')}")
        check(isinstance(mrow.get("vmm_fine_to_super_coalesces"), int), f"{pol}: missing/non-int vmm_fine_to_super_coalesces")

        # slo_config exact parity
        slo_cfg = mrow.get("slo_config") or {}
        exp_slo = dict(EXPECTED_SLO_COMMON)
        exp_slo["cost_model_mode"] = "atlas_3d" if pol == "morphserve" else "legacy_analytical"
        for sk, sv in exp_slo.items():
            check(slo_cfg.get(sk) == sv, f"{pol}: slo_config[{sk}]={slo_cfg.get(sk)!r} != {sv!r}")

        # Failure-aware quantile invariants (overall)
        st_oom = int(mrow["steady_oom_sessions"])
        if st_oom == 0:
            check(mrow["all_session_active_jct_p95_ms"] == mrow["active_jct_p95_ms"], f"{pol}: 0-OOM all_session_active_jct != active_jct")
            check(mrow["all_session_dit_p95_ms"] == mrow["dit_turn_p95_ms"], f"{pol}: 0-OOM all_session_dit != dit_turn")
        else:
            check(mrow["all_session_active_jct_p95_ms"] > mrow["active_jct_p95_ms"], f"{pol}: OOM>0 all_session_active_jct <= active_jct")
            check(mrow["all_session_dit_p95_ms"] > mrow["dit_turn_p95_ms"], f"{pol}: OOM>0 all_session_dit <= dit_turn")

        # Exact 10s arrival-bin parity & phase-boundary purity & steady sum == overall
        pol_bins = [
            (float(b["t_start_s"]), float(b["t_end_s"]), int(b["sessions"]), str(b.get("phase_label", "")))
            for b in mrow["time_series_10s"]
            if int(b.get("sessions", 0)) > 0
        ]
        check(pol_bins == ref_bins, f"{pol}: 10s arrival-bin mismatch vs Wave-2 reference ({len(pol_bins)} vs {len(ref_bins)})")
        ts_st_n = ts_st_met = ts_st_oom = 0
        for b in mrow["time_series_10s"]:
            if int(b.get("sessions", 0)) <= 0:
                continue
            t0 = float(b["t_start_s"])
            exp_ph = "ar80_dit20" if t0 < 120.0 else ("ar20_dit80" if t0 < 240.0 else "ar50_dit50")
            check(str(b.get("phase_label")) == exp_ph, f"{pol}: ts10s bin t={t0} label={b.get('phase_label')} != {exp_ph}")
            if t0 >= 20.0 - 1e-6:
                ts_st_n += int(b["sessions"])
                ts_st_met += int(b["slo_met"])
                ts_st_oom += int(b["oom"])
        check(ts_st_n == 261 and round(100.0 * ts_st_met / ts_st_n, 1) == float(mrow["joint_slo_attainment_pct"]) and ts_st_oom == st_oom, f"{pol}: ts10s steady sum mismatch")

        # Per-phase conservation & Ph2/Ph3 full==steady & generate_data_figures.py field contract
        pp = mrow["per_phase"]
        for k in FIG7_REQ_OVERALL:
            if k not in mrow or mrow[k] is None:
                fig7_contract_ok = False
                issues.append(f"{pol}: missing Fig7 required overall field {k}")
        check(sum(pp[ph]["total_sessions"] for ph in PHASES) == 288, f"{pol}: sum(per_phase total_sessions) != 288")
        check(sum(pp[ph]["steady_sessions"] for ph in PHASES) == 261, f"{pol}: sum(per_phase steady_sessions) != 261")
        check(sum(pp[ph]["oom_sessions"] for ph in PHASES) == int(mrow["oom_sessions"]), f"{pol}: sum(per_phase oom) != overall")
        check(sum(pp[ph]["steady_oom_sessions"] for ph in PHASES) == st_oom, f"{pol}: sum(per_phase steady_oom) != overall")
        check(sum(pp[ph]["path_a_ships"] for ph in PHASES) == int(mrow["path_a_ships"]), f"{pol}: sum(per_phase ships) != overall")
        check(sum(pp[ph]["path_b_local_hot"] for ph in PHASES) == int(mrow["path_b_local_hot"]), f"{pol}: sum(per_phase local_hot) != overall")
        check(sum(pp[ph]["total_yields"] for ph in PHASES) == int(mrow["total_yields"]), f"{pol}: sum(per_phase yields) != overall")

        # Count failed_sessions by phase & quadrant (verify zero VQA/VCoT OOMs for exact de-vacuolization)
        edit_ooms_by_ph = {ph: 0 for ph in PHASES}
        for fs in (mrow.get("failed_sessions") or []):
            q_name = str(fs.get("quadrant", ""))
            check(q_name not in ("multi_image_vqa", "visual_cot_highres"), f"{pol}: unexpected OOM quadrant {q_name}")
            if q_name == "multiturn_edit":
                edit_ooms_by_ph[_phase_of_session_id(str(fs["session_id"]))] += 1

        ar_true_sum = 0
        dit_true_sum = 0
        non_vacuous_by_pol[pol] = {}
        for ph in PHASES:
            pr = pp[ph]
            for k in FIG7_REQ_PHASE:
                if k not in pr or pr[k] is None:
                    fig7_contract_ok = False
                    issues.append(f"{pol}/{ph}: missing Fig7 required per_phase field {k}")
            ts_st = steady_from_ts10s(mrow, ph)
            for k in ("steady_sessions", "steady_joint_slo_attainment_pct", "steady_oom_sessions"):
                check(ts_st[k] == pr.get(k), f"{pol}/{ph}: ts10s {k}={ts_st[k]} != per_phase {pr.get(k)}")
            check(int(pr["steady_completed_sessions"]) + int(pr["steady_oom_sessions"]) == int(pr["steady_sessions"]), f"{pol}/{ph}: steady completed+oom != steady_sessions")
            if ph != "ar80_dit20":
                for k_base, k_st in (
                    ("total_sessions", "steady_sessions"),
                    ("completed_sessions", "steady_completed_sessions"),
                    ("oom_sessions", "steady_oom_sessions"),
                    ("survival_rate_pct", "steady_survival_pct"),
                    ("turn_slo_attainment_pct", "steady_turn_slo_attainment_pct"),
                    ("joint_slo_attainment_pct", "steady_joint_slo_attainment_pct"),
                    ("ar_slo_attainment_pct", "steady_ar_slo_attainment_pct"),
                    ("dit_slo_attainment_pct", "steady_dit_slo_attainment_pct"),
                    ("active_jct_p95_ms", "steady_active_jct_p95_ms"),
                    ("all_session_active_jct_p95_ms", "steady_all_session_active_jct_p95_ms"),
                    ("ar_ttft_p95_ms", "steady_ar_ttft_p95_ms"),
                    ("ar_tpot_p95_ms", "steady_ar_tpot_p95_ms"),
                    ("dit_turn_p95_ms", "steady_dit_turn_p95_ms"),
                ):
                    check(pr[k_base] == pr[k_st], f"{pol}/{ph}: {k_base}={pr[k_base]} != {k_st}={pr[k_st]}")

            # Exact non-vacuous per-phase steady AR & DiT Session SLO reconstruction
            n_st = int(pr["steady_sessions"])
            raw_ar_cnt = round(float(pr["steady_ar_slo_attainment_pct"]) * n_st / 100.0)
            vac_ar_cnt = STEADY_NO_AR[ph] - edit_ooms_by_ph[ph]
            true_ar_cnt = raw_ar_cnt - vac_ar_cnt
            raw_dit_cnt = round(float(pr["steady_dit_slo_attainment_pct"]) * n_st / 100.0)
            true_dit_cnt = raw_dit_cnt - STEADY_NO_DIT[ph]
            check(0 <= true_ar_cnt <= STEADY_WITH_AR[ph], f"{pol}/{ph}: invalid true_ar_cnt={true_ar_cnt}")
            check(0 <= true_dit_cnt <= STEADY_WITH_DIT[ph], f"{pol}/{ph}: invalid true_dit_cnt={true_dit_cnt}")
            ar_true_sum += true_ar_cnt
            dit_true_sum += true_dit_cnt
            non_vacuous_by_pol[pol][ph] = {
                "steady_sessions": n_st,
                "steady_sessions_with_ar": STEADY_WITH_AR[ph],
                "steady_ar_slo_met_count": true_ar_cnt,
                "steady_ar_slo_non_vacuous_pct": round(100.0 * true_ar_cnt / STEADY_WITH_AR[ph], 1),
                "steady_ar_slo_raw_vacuous_pct": pr["steady_ar_slo_attainment_pct"],
                "steady_sessions_with_dit": STEADY_WITH_DIT[ph],
                "steady_dit_slo_met_count": true_dit_cnt,
                "steady_dit_slo_non_vacuous_pct": round(100.0 * true_dit_cnt / STEADY_WITH_DIT[ph], 1),
                "steady_dit_slo_raw_vacuous_pct": pr["steady_dit_slo_attainment_pct"],
            }

        check(round(100.0 * ar_true_sum / 162.0, 1) == float(mrow["steady_ar_slo_attainment_pct"]), f"{pol}: reconstructed overall AR SLO != C++ steady_ar_slo_attainment_pct")
        check(round(100.0 * dit_true_sum / 189.0, 1) == float(mrow["steady_dit_slo_attainment_pct"]), f"{pol}: reconstructed overall DiT SLO != C++ steady_dit_slo_attainment_pct")

        # Phase-1 warmup (n=96) vs steady (n=69) latency deltas
        p1 = pp["ar80_dit20"]
        ph1_warmup_deltas[pol] = {
            "ar_ttft_p95_full_s": round(p1["ar_ttft_p95_ms"] / 1000.0, 2),
            "ar_ttft_p95_steady_s": round(p1["steady_ar_ttft_p95_ms"] / 1000.0, 2),
            "ar_tpot_p95_full_ms": p1["ar_tpot_p95_ms"],
            "ar_tpot_p95_steady_ms": p1["steady_ar_tpot_p95_ms"],
            "dit_turn_p95_full_s": round(p1["dit_turn_p95_ms"] / 1000.0, 2),
            "dit_turn_p95_steady_s": round(p1["steady_dit_turn_p95_ms"] / 1000.0, 2),
            "active_jct_p95_full_s": round(p1["active_jct_p95_ms"] / 1000.0, 2),
            "active_jct_p95_steady_s": round(p1["steady_active_jct_p95_ms"] / 1000.0, 2),
        }

    # 5. Print comprehensive verified summary tables
    print(f"AUDIT_ISSUES: {len(issues)} (INVARIANT_CHECKS_PASSED: {checks_passed})")
    for iss in issues:
        print("  ISSUE:", iss)
    print(
        f"PROVENANCE: job={prov['kairos_job_name']} node={prov['physical_node']} "
        f"build={prov['build_short_commit']} state={prov['state']} restarts={prov['restarts']} "
        f"fig7_contract_ok={fig7_contract_ok}"
    )

    print("\n=== OVERALL 360s PHASE-SHIFT (q=0.80, n=288, steady=261, node=gpu06, build=e1d49e5) ===")
    hdr = (
        f"{'Policy':28s} {'Sess%':>6s} {'Turn%':>6s} {'AR_S/T%':>11s} {'DiT_S/T%':>11s} "
        f"{'TTFT95s':>8s} {'TPOT95':>7s} {'DiT95s':>8s} {'AllDiT95s':>9s} {'JCT95s':>8s} {'AllJCT95s':>10s} "
        f"{'Swaps':>6s} {'OOM':>5s} {'Surv%':>6s} {'Wall_s':>7s} {'Coal':>4s} {'Ships':>5s} {'Hot':>4s}"
    )
    print(hdr)
    for pol in POLICIES:
        r = by_pol[pol]
        all_dit = r.get("all_session_dit_p95_ms")
        all_dit_s = "DNF" if all_dit is None else f"{float(all_dit)/1000.0:.2f}"
        all_jct = r.get("all_session_active_jct_p95_ms")
        all_jct_s = "DNF" if all_jct is None else f"{float(all_jct)/1000.0:.2f}"
        print(
            f"{pol:28s} {r['joint_slo_attainment_pct']:6.1f} {r['steady_turn_slo_attainment_pct']:6.1f} "
            f"{r['steady_ar_slo_attainment_pct']:5.1f}/{r['steady_turn_ar_slo_attainment_pct']:5.1f} "
            f"{r['steady_dit_slo_attainment_pct']:5.1f}/{r['steady_turn_dit_slo_attainment_pct']:5.1f} "
            f"{r['ar_ttft_p95_ms']/1000.0:8.2f} {r['ar_tpot_p95_ms']:7.2f} {r['dit_turn_p95_ms']/1000.0:8.2f} "
            f"{all_dit_s:>9s} {r['active_jct_p95_ms']/1000.0:8.2f} {all_jct_s:>10s} "
            f"{r['kv_host_swap_outs']:6d} {r['steady_oom_sessions']:2d}/{r['oom_sessions']:<2d} "
            f"{r['steady_state_survival_pct']:6.1f} {r['wall_seconds']:7.1f} "
            f"{r.get('vmm_fine_to_super_coalesces', 0):4d} {r['path_a_ships']:5d} {r['path_b_local_hot']:4d}"
        )

    print("\n=== PER-PHASE STEADY-STATE BREAKDOWN (NON-VACUOUS AR/DiT & WARMUP-FREE STEADY LATENCIES) ===")
    print("    Ph1 ar80_dit20 [st=69: 56 AR, 31 DiT] | Ph2 ar20_dit80 [st=96: 43 AR, 86 DiT] | Ph3 ar50_dit50 [st=96: 63 AR, 72 DiT]")
    for ph in PHASES:
        print(f"\n--- Phase: {ph} (steady n={by_pol['morphserve']['per_phase'][ph]['steady_sessions']}, full n=96) ---")
        print(
            f"{'Policy':28s} {'StSess%':>7s} {'RawSes%':>7s} {'StTrn%':>6s} {'FlTrn%':>6s} "
            f"{'TrueAR%':>7s} {'TrueDiT%':>8s} {'StTTFT95s':>9s} {'StTPOT95':>8s} {'StDiT95s':>8s} "
            f"{'StJCT95s':>8s} {'StAllJCTs':>9s} {'OOM':>5s} {'StSrv%':>6s}"
        )
        for pol in POLICIES:
            pr = by_pol[pol]["per_phase"][ph]
            nv = non_vacuous_by_pol[pol][ph]
            aj = pr.get("steady_all_session_active_jct_p95_ms")
            aj_s = "DNF" if aj is None else f"{float(aj)/1000.0:.2f}"
            print(
                f"{pol:28s} {pr['steady_joint_slo_attainment_pct']:7.1f} {pr['joint_slo_attainment_pct']:7.1f} "
                f"{pr['steady_turn_slo_attainment_pct']:6.1f} {pr['turn_slo_attainment_pct']:6.1f} "
                f"{nv['steady_ar_slo_non_vacuous_pct']:7.1f} {nv['steady_dit_slo_non_vacuous_pct']:8.1f} "
                f"{pr['steady_ar_ttft_p95_ms']/1000.0:9.2f} {pr['steady_ar_tpot_p95_ms']:8.2f} "
                f"{pr['steady_dit_turn_p95_ms']/1000.0:8.2f} {pr['steady_active_jct_p95_ms']/1000.0:8.2f} {aj_s:>9s} "
                f"{pr['steady_oom_sessions']:2d}/{pr['oom_sessions']:<2d} {pr['steady_survival_pct']:6.1f}"
            )

    print("\n=== PHASE 1 (ar80_dit20) FULL (n=96, incl. 20s warmup) vs STEADY (n=69) LATENCIES ===")
    for pol in POLICIES:
        d = ph1_warmup_deltas[pol]
        print(
            f"  {pol:28s}: TTFT95 full={d['ar_ttft_p95_full_s']:6.2f}s vs steady={d['ar_ttft_p95_steady_s']:6.2f}s | "
            f"DiT95 full={d['dit_turn_p95_full_s']:7.2f}s vs steady={d['dit_turn_p95_steady_s']:7.2f}s | "
            f"JCT95 full={d['active_jct_p95_full_s']:7.2f}s vs steady={d['active_jct_p95_steady_s']:7.2f}s"
        )

    # Save audit JSON artifact
    audit_out = {
        "schema": "morphserve.waved.b2a_audit.v2",
        "status": "ok" if not issues else "check_failed",
        "invariant_checks_passed": checks_passed,
        "issues": issues,
        "provenance": prov,
        "trace_arrival_bins_verified_identical_to_wave2": not any("arrival-bin" in i for i in issues),
        "fig7_extractor_contract_ok": fig7_contract_ok,
        "per_phase_non_vacuous_steady_slo": non_vacuous_by_pol,
        "phase1_warmup_vs_steady_deltas": ph1_warmup_deltas,
        "known_driver_caveats": [
            "harness.compute_phase_breakdown and driver_waved_b2a.enrich_per_phase_metrics divide per-phase ar_slo_attainment_pct/dit_slo_attainment_pct by all phase sessions (including sessions with 0 AR or 0 DiT turns where the flag is vacuously True); use per_phase_non_vacuous_steady_slo for modality-true per-phase rates.",
            "driver_waved_b2a.enrich_per_phase_metrics saved per-phase all_session_active_jct_p95_ms and steady_all_session_active_jct_p95_ms, but omitted per-phase all_session_dit_p95_ms (overall all_session_dit_p95_ms is preserved by C++ ReportAggregator: 373.34s on prism_tetriserve_whole_turn, 443.37s on static_2u6g_kvswap).",
            "Optional static skew_sweep (--include-static-skews) was omitted because neither generate_data_figures.py nor morphserve-writing reads skew_sweep; both Fig. 7a and Fig. 7b read phase_shift_360s.",
        ],
        "policies": {
            pol: {
                "overall": {
                    k: by_pol[pol].get(k)
                    for k in (
                        "total_sessions",
                        "steady_state_sessions",
                        "steady_sessions_with_ar",
                        "steady_sessions_with_dit",
                        "offered_qps",
                        "actual_steady_arrival_qps",
                        "joint_slo_attainment_pct",
                        "steady_turn_slo_attainment_pct",
                        "steady_turn_slo_goodput_rps",
                        "steady_ar_slo_attainment_pct",
                        "steady_turn_ar_slo_attainment_pct",
                        "steady_dit_slo_attainment_pct",
                        "steady_turn_dit_slo_attainment_pct",
                        "ar_ttft_p95_ms",
                        "ar_tpot_p95_ms",
                        "dit_turn_p95_ms",
                        "all_session_dit_p95_ms",
                        "active_jct_p95_ms",
                        "all_session_active_jct_p95_ms",
                        "kv_host_swap_outs",
                        "kv_host_swap_ins",
                        "oom_sessions",
                        "steady_oom_sessions",
                        "oom_retry_count",
                        "rejected_sessions",
                        "steady_rejected_sessions",
                        "error_sessions",
                        "survival_rate_pct",
                        "steady_state_survival_pct",
                        "wall_seconds",
                        "vmm_fine_to_super_coalesces",
                        "vmm_super_to_fine_carves",
                        "vmm_overflow_creates",
                        "path_a_ships",
                        "path_b_local_hot",
                        "path_b_morphs",
                        "total_yields",
                        "host_shmem_delta_gib",
                        "peak_nvml_used_mib",
                        "peak_pytorch_reserved_mib",
                        "nvml_max_stray_pid_count",
                        "nvml_max_stray_used_mib",
                    )
                },
                "per_phase": by_pol[pol]["per_phase"],
                "per_phase_non_vacuous_steady_slo": non_vacuous_by_pol[pol],
            }
            for pol in POLICIES
        },
    }
    audit_path = BASE / "waved_b2a_audit_summary.json"
    audit_path.write_text(json.dumps(audit_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWROTE AUDIT: {audit_path}")
    return 0 if not issues else 2


if __name__ == "__main__":
    raise SystemExit(main())
