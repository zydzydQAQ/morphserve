#!/usr/bin/env python3
"""Assemble unified Wave-2 (frozen SHA 3cd8760) merged JSON reports and master audit summary.

Pure Python stdlib (<20 MiB RAM). Re-runnable as remaining W2.6/W2.5 artifacts land.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

W2_ROOT = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-wave2-3cd8760")
R2_ROOT = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-r2-3cd8760")
MERGED = W2_ROOT / "merged"


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _dump(p: Path, obj: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def copy_branch3() -> Path | None:
    src = R2_ROOT / "branch3_m4_cudagraph_sensitivity.json"
    if src.is_file():
        dst = W2_ROOT / "microbench" / "branch3_cudagraph" / "branch3_m4_cudagraph_sensitivity.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return dst
    return None


def merge_suite_a() -> dict[str, Any]:
    pol_order = [
        "morphserve",
        "monolithic_dp",
        "monolithic_kv_swap",
        "prism_tetriserve_coloc",
        "static_nccl_fission",
        "static_nccl_fission_kvswap",
    ]
    all_rows: list[dict[str, Any]] = []
    sus_summary: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for pol in pol_order:
        jf = W2_ROOT / "suite_a" / pol / "m23-suite-a-report.json"
        if not jf.is_file():
            continue
        d = _load(jf)
        if not meta:
            for k in ("schema", "model_dir", "num_gpus", "steady_window_config", "think_time_config", "slo_multipliers"):
                if k in d:
                    meta[k] = d[k]
        for row in d.get("qps_sweep", []):
            all_rows.append(row)
        if isinstance(d.get("sustainable_qps_summary"), dict):
            sus_summary.update(d["sustainable_qps_summary"])

    out = {
        **meta,
        "git_commit": "3cd8760",
        "wave": "wave2",
        "policies_included": pol_order,
        "qps_sweep": all_rows,
        "sustainable_qps_summary": sus_summary,
        "status": "ok",
    }
    _dump(MERGED / "m23-suite-a-merged.json", out)
    return out


def merge_ablations() -> tuple[dict[str, Any], dict[str, Any]]:
    ab_order = [
        "full_morphserve",
        "no_m1_tripool_vmm",
        "no_m1_scoped_vae",
        "no_m2_dual_path",
        "no_m2_pacer_numa",
        "no_m3_cow_loopback",
        "no_m4_layer_chunk",
        "no_queue_sched",
        "no_work_stealing",
        "naive_host_offload",
        "twostage_shm",
    ]
    rows_110: list[dict[str, Any]] = []
    for name in ab_order:
        jf = W2_ROOT / "ablations_q110" / "per_ablation" / f"{name}.json"
        if jf.is_file():
            r = _load(jf)
            r.setdefault("ablation_name", name)
            rows_110.append(r)
    out_110 = {
        "schema": "morphserve.wave2.ablations.v1",
        "git_commit": "3cd8760",
        "ablation_qps": 1.10,
        "num_gpus": 8,
        "ablations": rows_110,
        "status": "ok",
    }
    _dump(MERGED / "m23-ablations-q110-merged.json", out_110)

    src_040 = W2_ROOT / "ablations_q040" / "ablations_q0p4.json"
    out_040 = _load(src_040) if src_040.is_file() else {"ablations": []}
    if "ablation_qps" not in out_040:
        out_040["ablation_qps"] = 0.40
    _dump(MERGED / "m23-ablations-q040-merged.json", out_040)
    return out_040, out_110


def merge_bagel_35gib() -> dict[float, dict[str, Any]]:
    pol_order = [
        "morphserve",
        "monolithic_dp",
        "prism_tetriserve_coloc",
        "graceful_admission_coloc",
        "static_nccl_fission",
    ]
    by_q: dict[float, list[dict[str, Any]]] = {0.40: [], 0.80: []}
    for pol in pol_order:
        jf = W2_ROOT / "bagel_35gib" / pol / "m23-suite-a-report.json"
        if not jf.is_file():
            continue
        d = _load(jf)
        for row in d.get("qps_sweep", []):
            q = round(float(row["offered_qps"]), 2)
            if q in by_q:
                by_q[q].append(row)

    merged: dict[float, dict[str, Any]] = {}
    for q, tag in ((0.40, "ab_q0p40"), (0.80, "ab_q0p80")):
        abs_rows: list[dict[str, Any]] = []
        for ab in ("no_m1_tripool_vmm", "no_m1_scoped_vae"):
            jf = W2_ROOT / "bagel_35gib" / tag / "per_ablation" / f"{ab}.json"
            if jf.is_file():
                r = _load(jf)
                r["ablation_name"] = ab
                abs_rows.append(r)
        obj = {
            "schema": "morphserve.wave2.bagel_quota.v1",
            "git_commit": "3cd8760",
            "num_gpus": 8,
            "constrained_quota_gib": 35.0,
            "gpu_memory_quota_mib": 35840,
            "offered_qps": q,
            "results": by_q[q],
            "ablations": abs_rows,
            "status": "ok",
        }
        qtag = f"{q:.2f}".replace(".", "p")
        _dump(MERGED / f"m23-bagel-35gib-q{qtag}-merged.json", obj)
        merged[q] = obj
    return merged


def merge_internvlu() -> dict[str, Any]:
    d1 = _load(W2_ROOT / "internvl_u" / "dual_regime_q160_120" / "m24-internvlu-report.json")
    d2 = _load(W2_ROOT / "internvl_u" / "regime_b_12g_q050" / "m24-internvlu-12g-q050-report.json")
    out = dict(d1)
    out["git_commit"] = "3cd8760"
    out["regime_b_q050_crossover"] = d2.get("regime_b_results", [])
    out["regime_b_q050_offered_qps"] = float(d2.get("offered_qps", 0.50))
    _dump(MERGED / "m24-internvlu-merged.json", out)
    return out


def _fmt_row(name: str, r: dict[str, Any]) -> str:
    turn = float(r.get("steady_turn_slo_attainment_pct", r.get("steady_state_attainment_pct", 0.0)))
    gp = float(r.get("steady_turn_slo_goodput_rps", r.get("joint_slo_goodput_rps", 0.0)))
    sess = float(r.get("joint_slo_attainment_pct", 0.0))
    surv = float(r.get("steady_state_survival_pct", r.get("survival_rate_pct", 0.0)))
    oom = int(r.get("oom_sessions", 0))
    rej = int(r.get("rejected_sessions", 0))
    err = int(r.get("error_sessions", 0))
    ttft = r.get("ar_ttft_p95_ms")
    tpot = r.get("ar_tpot_p95_ms")
    dit = r.get("all_session_dit_p95_ms")
    jct = r.get("all_session_active_jct_p95_ms", r.get("active_jct_p95_ms"))
    nvml = r.get("peak_nvml_used_mib")
    wm = r.get("path_b_weight_morphs", r.get("path_b_morphs", 0))
    lh = r.get("path_b_local_hot", 0)
    ships = r.get("path_a_ships", 0)
    ttft_s = f"{ttft/1000:.2f}s" if ttft is not None else "N/A"
    tpot_s = f"{tpot:.1f}ms" if tpot is not None else "N/A"
    dit_s = f"{dit/1000:.1f}s" if dit is not None else "DNF"
    jct_s = f"{jct/1000:.1f}s" if jct is not None else "DNF"
    nvml_s = f"{nvml/1024:.2f}G" if nvml is not None else "-"
    return (
        f"| `{name}` | {turn:.1f}% | {gp:.3f} | {sess:.1f}% | {surv:.1f}% | "
        f"{oom} / {rej} / {err} | {ttft_s} | {tpot_s} | {dit_s} | {jct_s} | {nvml_s} | {ships}/{lh}/{wm} |"
    )


def write_master_md(
    sa: dict[str, Any],
    ab040: dict[str, Any],
    ab110: dict[str, Any],
    bq: dict[float, dict[str, Any]],
    ivlu: dict[str, Any],
) -> None:
    hdr = "| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines: list[str] = [
        "# Wave-2 Master Numbers Digest (Frozen SHA `3cd8760`)",
        "",
        "Auto-generated from raw Wave-2 JSONs. Single source of truth for manuscript backfill.",
        "",
    ]

    # 1. Suite-A + vLLM-Omni
    vllm_map: dict[float, dict[str, Any]] = {}
    for jf in sorted((W2_ROOT / "vllm_omni").glob("vllm_omni_q*.json")):
        d = _load(jf)
        vllm_map[round(float(d["offered_qps"]), 2)] = d

    lines.append("## 1. BAGEL 40 GB 8xA100 Suite-A (incl. vLLM-Omni 0.30.0)")
    for q in (0.15, 0.20, 0.25, 0.40, 0.80, 1.10):
        lines.extend(["", f"### q = {q:.2f} RPS", hdr, sep])
        for r in sa["qps_sweep"]:
            if abs(float(r["offered_qps"]) - q) < 1e-6:
                lines.append(_fmt_row(str(r["policy_name"]), r))
        if q in vllm_map:
            lines.append(_fmt_row("vanilla_vllm_omni", vllm_map[q]))

    # 2. Ablations
    for tag, ab in (("q = 0.40 RPS", ab040), ("q = 1.10 RPS", ab110)):
        lines.extend(["", f"## 2. LOO Ablations ({tag})", hdr, sep])
        for r in ab.get("ablations", []):
            lines.append(_fmt_row(str(r.get("ablation_name") or r.get("policy_name")), r))

    # 3. Suite-B Phase Shift (q=0.80 & q=0.40) + Exactness + 3-Seed + Think-Time
    sb = _load(W2_ROOT / "suite_b_q080" / "m23-suite-b-report.json")
    ps80 = sb["phase_shift_360s"]
    lines.extend(["", "## 3. Phase-Shift 360s (q = 0.80 RPS)", hdr, sep])
    for r in ps80.get("results", []):
        lines.append(_fmt_row(str(r["policy_name"]), r))
    ps40 = _load(W2_ROOT / "phase_shift_q040" / "m23-phase-shift-q040-report.json")
    lines.extend(["", "## 3b. Phase-Shift 360s (q = 0.40 RPS)", hdr, sep])
    for r in ps40.get("phase_shift_results", ps40.get("results", ps40.get("phase_shift_360s", {}).get("results", []))):
        lines.append(_fmt_row(str(r["policy_name"]), r))

    # 4. BAGEL 35 GiB
    for q in (0.40, 0.80):
        lines.extend(["", f"## 4. BAGEL 35.0 GiB Hard Quota (q = {q:.2f} RPS)", hdr, sep])
        for r in bq[q]["results"]:
            lines.append(_fmt_row(str(r["policy_name"]), r))
        for r in bq[q]["ablations"]:
            lines.append(_fmt_row(str(r["ablation_name"]), r))

    # 5. InternVL-U
    for title, key in (
        ("5a. InternVL-U Regime A (40 GB, q = 1.60)", "regime_a_40gb_burst"),
        ("5b. InternVL-U Regime B (12 GiB, q = 0.50 Crossover)", "regime_b_q050_crossover"),
        ("5c. InternVL-U Regime B (12 GiB, q = 1.20)", "regime_b_memory_capped"),
    ):
        lines.extend(["", f"## {title}", hdr, sep])
        for r in ivlu.get(key, []):
            lines.append(_fmt_row(str(r["policy_name"]), r))

    # 6. Multi-node 2x8 (if landed)
    mn_jf = W2_ROOT / "multinode_2x8" / "m25-multinode-2x8-e2e-report.json"
    if mn_jf.is_file():
        mn = _load(mn_jf)
        lines.extend(["", "## 6. Live 2x8 Multi-Node (16xA100, Ethernet)", hdr, sep])
        for r in mn.get("results", []):
            q = float(r.get("offered_qps", 0.0))
            lines.append(_fmt_row(f"{r['policy_name']}@q={q:.2f}", r))

    # 7. Remaining status flags
    lines.extend(["", "## 7. Artifact Readiness Check"])
    for label, p in [
        ("microbench/module1/module1-report.json", W2_ROOT / "microbench/module1/module1-report.json"),
        ("microbench/module2/module2-report.json", W2_ROOT / "microbench/module2/module2-report.json"),
        ("microbench/module3/module3-report.json", W2_ROOT / "microbench/module3/module3-report.json"),
        ("microbench/module4_full218/module4-report.json", W2_ROOT / "microbench/module4_full218/module4-report.json"),
        ("microbench/branch2_green_ctx/branch2_green_ctx_pareto.json", W2_ROOT / "microbench/branch2_green_ctx/branch2_green_ctx_pareto.json"),
        ("microbench/branch3_cudagraph/branch3_m4_cudagraph_sensitivity.json", W2_ROOT / "microbench/branch3_cudagraph/branch3_m4_cudagraph_sensitivity.json"),
        ("multinode_2x8/m25-multinode-2x8-e2e-report.json", mn_jf),
    ]:
        lines.append(f"- `{label}`: **{'READY' if p.is_file() else 'PENDING'}**")

    (MERGED / "WAVE2_MASTER_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    MERGED.mkdir(parents=True, exist_ok=True)
    b3 = copy_branch3()
    sa = merge_suite_a()
    ab040, ab110 = merge_ablations()
    bq = merge_bagel_35gib()
    ivlu = merge_internvlu()
    write_master_md(sa, ab040, ab110, bq, ivlu)
    print(f"[OK] Merged Wave-2 artifacts in {MERGED} (branch3={'ok' if b3 else 'missing'})")


if __name__ == "__main__":
    main()
