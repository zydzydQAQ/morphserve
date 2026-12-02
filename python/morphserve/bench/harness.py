"""Shared benchmark harness, `BenchmarkRunner` lifecycle coordinator, BAGEL validation helpers, and canonical telemetry."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import io
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Callable, Iterator, Sequence

from morphserve.engine.workload import InterleavedSession, WorkloadSuite
from morphserve.telemetry import percentile as _pct

if TYPE_CHECKING:
    from morphserve.engine.config import EnginePolicyConfig, RunWindowOptions


def resolve_sources_dir(bench_root: str | Path) -> Path:
    """Resolve the Interleaved-Bench raw sources directory beneath or beside `bench_root`."""
    root = Path(bench_root)
    for cand in (root / "sources", root.parent / "bench_sources"):
        if cand.is_dir():
            return cand
    return root / "sources"


def local_tmp_base() -> Path:
    """Return container-local scratch directory (`MORPHSERVE_LOCAL_TMP` or `/tmp`)."""
    raw = os.environ.get("MORPHSERVE_LOCAL_TMP", "").strip()
    return Path(raw) if raw else Path("/tmp")


def resolve_default_main_suite_path(bench_root: str | Path) -> Path:
    """Resolve the default Interleaved-Bench main mix JSON (preferring v2 over v1)."""
    root = Path(bench_root)
    for rel in ("suites/main_mix_v2_80.json", "suites/main_mix_80.json"):
        if (cand := root / rel).is_file():
            return cand
    return root / "suites/main_mix_v2_80.json"


def load_main_mix_suite(path: str | Path) -> WorkloadSuite:
    """Load the Interleaved-Bench main mix from an explicit JSON path or a `bench_root` directory."""
    target = Path(path)
    if target.is_dir():
        resolved = resolve_default_main_suite_path(target)
        if not resolved.is_file():
            raise FileNotFoundError(f"Missing main_mix_v2_80.json / main_mix_80.json under {target / 'suites'}")
        return WorkloadSuite.load_json(resolved)
    if not target.is_file():
        raise FileNotFoundError(f"Missing WorkloadSuite JSON: {target}")
    return WorkloadSuite.load_json(target)


def effective_steady_window_s(suite: WorkloadSuite) -> float:
    """Return steady-state window duration strictly excluding leading `warmup_s` and trailing `cooldown_s`."""
    max_arr = max((float(s.arrival_offset_s) for s in suite.sessions), default=0.0)
    warmup_s = max(0.0, float(suite.warmup_s))
    cooldown_s = max(0.0, float(getattr(suite, "cooldown_s", 30.0)))
    return round(max(1.0, max_arr - warmup_s - cooldown_s), 3)


def parse_csv_floats(raw: str | None) -> list[float]:
    return [float(tok.strip()) for tok in str(raw).split(",") if tok.strip()] if raw else []


def parse_csv_strings(raw: str | None) -> list[str]:
    return [tok.strip() for tok in str(raw).split(",") if tok.strip()] if raw else []


def write_json_report(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def destroy_dist_if_initialized() -> None:
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass


def _count_steady_rejected_sessions(
    report_dict: dict[str, Any],
    sessions_list: Sequence[dict[str, Any]],
) -> int:
    """Count steady-state rejected sessions matching `MorphControlEngine` / `ReportAggregator` window semantics."""
    n_out = len(sessions_list)
    if n_out == 0:
        return int(report_dict.get("rejected_sessions", 0))
    win_mode = str(report_dict.get("steady_state_window_mode") or "")
    has_bounds = (
        report_dict.get("steady_window_start_s") is not None
        and report_dict.get("steady_window_end_s") is not None
    )
    win_start_s = float(report_dict["steady_window_start_s"]) if has_bounds else 0.0
    win_end_s = float(report_dict["steady_window_end_s"]) if has_bounds else 0.0
    if (win_mode == "time" and has_bounds and win_end_s >= win_start_s) or (
        not win_mode and has_bounds and win_end_s > win_start_s
    ):
        return sum(
            1
            for s in sessions_list
            if s.get("status") == "rejected"
            and (win_start_s - 1e-9) <= float(s.get("arrival_offset_s", 0.0)) <= (win_end_s + 1e-9)
        )
    raw_steady_n = report_dict.get("steady_state_sessions")
    if raw_steady_n is not None:
        steady_n = int(raw_steady_n)
        if steady_n == 0:
            return 0
        if 0 < steady_n <= n_out and (n_out - steady_n) % 2 == 0:
            trim = (n_out - steady_n) // 2
            return sum(1 for s in sessions_list[trim : n_out - trim] if s.get("status") == "rejected")
    if win_mode != "session_trim":
        labels = {str(s.get("phase_label") or "") for s in sessions_list}
        if "steady" in labels and bool(labels & {"warmup", "cooldown"}):
            return sum(
                1 for s in sessions_list if s.get("status") == "rejected" and str(s.get("phase_label") or "") == "steady"
            )
    trim_frac = float(report_dict.get("steady_state_trim_frac", 0.15))
    trim = int(n_out * trim_frac) if n_out >= 20 else 0
    cb = trim if (trim > 0 and trim * 2 < n_out) else 0
    ce = (n_out - trim) if (trim > 0 and trim * 2 < n_out) else n_out
    return sum(1 for s in sessions_list[cb:ce] if s.get("status") == "rejected")


def compact_report_dict(
    report: Any,
    *,
    max_error_samples: int = 8,
    include_cdf_outcomes: bool = False,
    include_failed_sessions: bool = False,
    init_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strip bulk per-session records from a `ClusterRunReport` (or dict) while preserving error & CDF samples."""
    d = dict(report.to_dict()) if hasattr(report, "to_dict") else dict(report)
    raw_sessions = d.pop("sessions", None)
    if raw_sessions is None and hasattr(report, "sessions"):
        raw_sessions = list(report.sessions)
    sessions_list = list(raw_sessions or ())

    limit = max(0, int(max_error_samples))
    if err_samples := [str(s.get("error", ""))[:240] for s in sessions_list if s.get("status") == "error"][:limit]:
        d["error_samples"] = err_samples

    if include_failed_sessions:
        failed = [
            {
                "session_id": str(s.get("session_id", "")),
                "quadrant": str(s.get("quadrant", "")),
                "status": str(s.get("status", "")),
                "error": str(s.get("error", ""))[:400],
            }
            for s in sessions_list
            if s.get("status") != "ok"
        ][:limit]
        if failed:
            d["failed_sessions"] = failed

    if include_cdf_outcomes:
        d["cdf_outcomes"] = [
            {
                "status": s.get("status", "error"),
                "quadrant": s.get("quadrant", ""),
                "phase_label": s.get("phase_label", ""),
                "e2e_ms": s.get("e2e_ms", 0.0),
                "active_jct_ms": s.get("active_jct_ms", s.get("e2e_ms", 0.0)),
                "dit_turns_ms": s.get("dit_turns_ms", []),
                "ar_ttfts_ms": s.get("ar_ttfts_ms", []),
            }
            for s in sessions_list
        ]

    if init_info is not None and "host_shmem_delta_gib" in init_info:
        d["host_shmem_delta_gib"] = init_info["host_shmem_delta_gib"]
    d.setdefault("rejected_sessions", sum(1 for s in sessions_list if s.get("status") == "rejected"))
    if d.get("steady_rejected_sessions") is None:
        d["steady_rejected_sessions"] = (
            _count_steady_rejected_sessions(d, sessions_list) if sessions_list else int(d["rejected_sessions"])
        )
    d.setdefault("transient_expert_reloads", sum(int(s.get("transient_expert_reloads", 0)) for s in sessions_list))
    d.setdefault("vmm_expert_reload_layers", 0)
    d.setdefault("vmm_expert_h2d_bytes", 0)
    return d


def _evaluate_turn_record_slo_fallback(
    tr: dict[str, Any],
    *,
    prev_dit_height: int,
    policy: EnginePolicyConfig | None,
) -> tuple[bool, int]:
    """Evaluate single turn record SLO for phase breakdown (prefers explicit `slo_met`, else canonical thresholds)."""
    plan = str(tr.get("modality_plan") or "")
    has_ar = plan in ("ar_only", "cot_then_dit") or (tr.get("ar_ttft_ms") is not None)
    has_dit = plan in ("dit_t2i", "dit_edit", "cot_then_dit") or (tr.get("dit_ms") is not None)
    next_h = (int(tr.get("height") or 0) or 512) if has_dit else prev_dit_height
    if tr.get("status", "ok") != "ok":
        return False, next_h

    if "slo_met" in tr and tr["slo_met"] is not None:
        return bool(tr["slo_met"]), next_h
    if "turn_slo_met" in tr and tr["turn_slo_met"] is not None:
        return bool(tr["turn_slo_met"]), next_h

    if policy is not None:
        tpot_mode = str(getattr(policy, "ar_tpot_slo_mode", "turn_p95"))
        tpot_cap = float(getattr(policy, "ar_tpot_slo_ms", 101.4))
        ar_ttft_fn = policy.ar_ttft_slo_for
        dit_slo_fn = policy.dit_turn_slo_for
        default_steps = 16 if getattr(policy, "model_family", "bagel") == "internvl_u" else 20
    else:
        from morphserve.router.topology import default_operator_profile

        prof = default_operator_profile()
        tpot_mode = "turn_p95"
        tpot_cap = float(prof.slo_thresholds_ms(k=2.0, model_family="bagel")["ar_tpot_slo_ms"])
        ar_ttft_fn = lambda has_image, num_images=0, image_res=512: prof.ar_ttft_slo_for(
            has_image=has_image, num_images=num_images, image_res=image_res, k=2.0, model_family="bagel"
        )
        dit_slo_fn = lambda height, steps=20: prof.dit_turn_slo_ms(
            height=height, k=3.0, model_family="bagel", steps=steps
        )
        default_steps = 20

    ar_ok = True
    if has_ar:
        has_img = bool(tr.get("has_image", False))
        n_imgs = int(tr.get("num_images", 1 if has_img else 0) or 0)
        img_res = int(tr.get("image_res") or 0) or prev_dit_height or 512
        ttft_cap = float(ar_ttft_fn(has_image=has_img, num_images=n_imgs, image_res=img_res))
        ttft_val = float(tr.get("ar_ttft_ms") or 0.0)
        tpot_ok = True
        raw_tpots = tr.get("ar_tpots_ms")
        if isinstance(raw_tpots, Sequence) and raw_tpots:
            tp = [float(x) for x in raw_tpots]
            if tpot_mode == "turn_mean":
                tpot_ok = (sum(tp) / float(len(tp))) <= tpot_cap
            elif tpot_mode in ("token_max", "strict_max"):
                tpot_ok = max(tp) <= tpot_cap
            else:
                tpot_ok = _pct(tp, 95.0) <= tpot_cap
        elif tpot_mode == "turn_mean" and tr.get("ar_tpot_mean_ms") is not None:
            tpot_ok = float(tr["ar_tpot_mean_ms"]) <= tpot_cap
        elif tpot_mode in ("token_max", "strict_max") and tr.get("ar_tpot_strict_max_ms") is not None:
            tpot_ok = float(tr["ar_tpot_strict_max_ms"]) <= tpot_cap
        elif tr.get("ar_tpot_p95_ms") is not None:
            tpot_ok = float(tr["ar_tpot_p95_ms"]) <= tpot_cap
        ar_ok = (ttft_val <= ttft_cap) and tpot_ok

    dit_ok = True
    if has_dit:
        h = int(tr.get("height") or 0) or 512
        st = int(tr.get("dit_steps") or 0) or default_steps
        dit_val = float(tr.get("dit_ms") or 0.0)
        dit_ok = dit_val <= float(dit_slo_fn(h, st))

    return bool(ar_ok and dit_ok), next_h


def compute_phase_breakdown(
    sessions: Sequence[dict[str, Any]],
    suite_sessions: Sequence[InterleavedSession] | None = None,
    *,
    policy: EnginePolicyConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate per-phase metrics across a continuous online modality phase-shift run."""
    phase_by_sid: dict[str, str] = {}
    suite_turns_by_sid: dict[str, int] = {}
    phase_order: list[str] = []
    if suite_sessions is not None:
        for s in suite_sessions:
            pl = s.phase_label or "unlabeled"
            phase_by_sid[s.session_id] = pl
            suite_turns_by_sid[s.session_id] = len(s.turns)
            if pl not in phase_order:
                phase_order.append(pl)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sessions:
        pl = str(row.get("phase_label") or phase_by_sid.get(str(row.get("session_id", "")), "unlabeled"))
        grouped[pl].append(row)
        if pl not in phase_order:
            phase_order.append(pl)

    breakdown: dict[str, dict[str, Any]] = {}
    for pl in phase_order:
        rows = grouped.get(pl, [])
        n_tot = len(rows)
        ok = [r for r in rows if r.get("status") == "ok"]
        e2es = [float(r.get("e2e_ms", 0.0)) for r in ok]
        act_jcts = [float(r.get("active_jct_ms", r.get("e2e_ms", 0.0))) for r in ok]
        ttfts = [float(v) for r in ok for v in r.get("ar_ttfts_ms", [])]
        tpots = [float(v) for r in ok for v in r.get("ar_tpots_ms", [])]
        dits = [float(v) for r in ok for v in r.get("dit_turns_ms", [])]
        denom = max(1, n_tot)
        phase_planned_turns = 0
        phase_ok_turns = 0
        for r in rows:
            recs = r.get("turn_records") or ()
            raw_planned = int(r.get("planned_turns") or 0) or suite_turns_by_sid.get(str(r.get("session_id", "")), 0)
            if recs:
                phase_planned_turns += max(len(recs), raw_planned)
                prev_h = 0
                for tr in recs:
                    if isinstance(tr, dict):
                        t_ok, prev_h = _evaluate_turn_record_slo_fallback(tr, prev_dit_height=prev_h, policy=policy)
                        if t_ok:
                            phase_ok_turns += 1
            else:
                n_pl = max(1, raw_planned)
                phase_planned_turns += n_pl
                if r.get("status") == "ok" and bool(r.get("joint_slo_met")):
                    phase_ok_turns += n_pl
        breakdown[pl] = {
            "total_sessions": n_tot,
            "completed_sessions": len(ok),
            "oom_sessions": sum(1 for r in rows if r.get("status") == "oom"),
            "rejected_sessions": sum(1 for r in rows if r.get("status") == "rejected"),
            "error_sessions": sum(1 for r in rows if r.get("status") == "error"),
            "survival_rate_pct": round(100.0 * len(ok) / denom, 1),
            "turn_slo_attainment_pct": round(100.0 * phase_ok_turns / max(1, phase_planned_turns), 1),
            "joint_slo_attainment_pct": round(100.0 * sum(1 for r in ok if r.get("joint_slo_met")) / denom, 1),
            "ar_slo_attainment_pct": round(100.0 * sum(1 for r in ok if r.get("ar_slo_met")) / denom, 1),
            "dit_slo_attainment_pct": round(100.0 * sum(1 for r in ok if r.get("dit_slo_met")) / denom, 1),
            "active_jct_p50_ms": _pct(act_jcts, 50),
            "active_jct_p95_ms": _pct(act_jcts, 95),
            "e2e_p95_ms": _pct(e2es, 95),
            "ar_ttft_p95_ms": _pct(ttfts, 95),
            "ar_tpot_p95_ms": _pct(tpots, 95),
            "dit_turn_p95_ms": _pct(dits, 95),
            "path_a_ships": sum(int(r.get("path_a_ships", 0)) for r in rows),
            "path_b_morphs": sum(int(r.get("path_b_morphs", 0)) for r in rows),
            "path_b_weight_morphs": sum(
                int(r.get("path_b_weight_morphs", r.get("path_b_morphs", 0))) for r in rows
            ),
            "path_b_local_hot": sum(int(r.get("path_b_local_hot", 0)) for r in rows),
            "transient_expert_reloads": sum(int(r.get("transient_expert_reloads", 0)) for r in rows),
            "total_yields": sum(int(r.get("total_yields", 0)) for r in rows),
        }
    return breakdown


def compute_quadrant_breakdown(sessions: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate per-quadrant completion, OOM, SLO attainment, and tail latency statistics."""
    by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sessions:
        by_q[str(row.get("quadrant", "unknown"))].append(row)

    out: dict[str, dict[str, Any]] = {}
    for q, items in sorted(by_q.items()):
        ok = [x for x in items if x.get("status") == "ok"]
        e2es = [float(x.get("e2e_ms", 0.0)) for x in ok]
        act_jcts = [float(x.get("active_jct_ms", x.get("e2e_ms", 0.0))) for x in ok]
        tpots = [float(v) for x in ok for v in x.get("ar_tpots_ms", [])]
        dits = [float(v) for x in ok for v in x.get("dit_turns_ms", [])]
        out[q] = {
            "count": len(items),
            "completed_sessions": len(ok),
            "joint_slo_pct": round(100.0 * sum(1 for x in ok if x.get("joint_slo_met")) / max(1, len(items)), 1),
            "oom_count": sum(1 for x in items if x.get("status") == "oom"),
            "rejected_count": sum(1 for x in items if x.get("status") == "rejected"),
            "error_count": sum(1 for x in items if x.get("status") == "error"),
            "e2e_p50_ms": _pct(e2es, 50),
            "e2e_p95_ms": _pct(e2es, 95),
            "active_jct_p95_ms": _pct(act_jcts, 95),
            "ar_tpot_p95_ms": _pct(tpots, 95),
            "dit_turn_p95_ms": _pct(dits, 95),
        }
    return out


def interpolate_slo_threshold_qps(
    points: Sequence[tuple[float, ...]],
    *,
    threshold_pct: float = 90.0,
    require_zero_oom: bool = False,
) -> float:
    """Compute highest sustainable QPS where piecewise-linear SLO attainment >= `threshold_pct`."""
    if not points:
        return 0.0
    normalized = sorted(
        ((float(pt[0]), float(pt[1]), int(pt[2]) if len(pt) >= 3 else 0) for pt in points),
        key=lambda x: x[0],
    )
    best_q = 0.0
    for idx, (q_cur, att_cur, oom_cur) in enumerate(normalized):
        if require_zero_oom and oom_cur != 0:
            continue
        if att_cur >= threshold_pct:
            best_q = max(best_q, q_cur)
            if idx + 1 < len(normalized):
                q_nxt, att_nxt, oom_nxt = normalized[idx + 1]
                if ((not require_zero_oom) or oom_nxt == 0) and att_nxt < threshold_pct and att_cur > att_nxt and q_nxt > q_cur:
                    best_q = max(best_q, q_cur + ((att_cur - threshold_pct) / (att_cur - att_nxt)) * (q_nxt - q_cur))
    return round(best_q, 4)


def compute_sustainable_qps_summary(sweep_results: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Summarize canonical steady-state turn/session SLO attainment, zero-OOM sustainable QPS & Active-JCT curves."""
    by_pol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sweep_results:
        by_pol[str(row["policy_name"])].append(row)

    summary: dict[str, dict[str, Any]] = {}
    for pol, rows in sorted(by_pol.items()):
        rows_sorted = sorted(rows, key=lambda r: float(r["offered_qps"]))
        steady_pts = [(float(r["offered_qps"]), float(r["joint_slo_attainment_pct"])) for r in rows_sorted]
        steady_turn_pts = [(float(r["offered_qps"]), float(r["steady_turn_slo_attainment_pct"])) for r in rows_sorted]
        steady_zoom = [(q, a, int(r["steady_oom_sessions"])) for (q, a), r in zip(steady_pts, rows_sorted)]
        turn_zoom = [(q, a, int(r["steady_oom_sessions"])) for (q, a), r in zip(steady_turn_pts, rows_sorted)]
        full_pts = [
            (float(r["offered_qps"]), float(r.get("full_trace_joint_slo_attainment_pct", r["joint_slo_attainment_pct"])))
            for r in rows_sorted
        ]
        curve = [
            {
                "offered_qps": float(r["offered_qps"]),
                "steady_turn_slo_attainment_pct": float(r["steady_turn_slo_attainment_pct"]),
                "steady_turn_slo_goodput_rps": float(r["steady_turn_slo_goodput_rps"]),
                "steady_turn_survival_pct": float(r.get("steady_turn_survival_pct", r["steady_state_survival_pct"])),
                "steady_planned_turns": int(r.get("steady_planned_turns", 0)),
                "joint_slo_attainment_pct": float(r["joint_slo_attainment_pct"]),
                "joint_slo_goodput_rps": float(r["joint_slo_goodput_rps"]),
                "full_trace_joint_slo_attainment_pct": float(
                    r.get("full_trace_joint_slo_attainment_pct", r["joint_slo_attainment_pct"])
                ),
                "full_trace_goodput_rps": float(r.get("full_trace_goodput_rps", r["joint_slo_goodput_rps"])),
                "steady_state_survival_pct": float(r["steady_state_survival_pct"]),
                "survival_rate_pct": float(r["survival_rate_pct"]),
                "steady_oom_sessions": int(r["steady_oom_sessions"]),
                "oom_sessions": int(r["oom_sessions"]),
                "steady_rejected_sessions": int(r.get("steady_rejected_sessions", 0)),
                "rejected_sessions": int(r.get("rejected_sessions", 0)),
                "steady_state_sessions": int(r.get("steady_state_sessions", r["total_sessions"])),
                "total_sessions": int(r["total_sessions"]),
                "ar_ttft_p95_ms": float(r.get("ar_ttft_p95_ms", 0.0)),
                "ar_tpot_p95_ms": float(r.get("ar_tpot_p95_ms", 0.0)),
                "survivor_dit_turn_p95_ms": float(r.get("dit_turn_p95_ms", 0.0)),
                "all_session_dit_p95_ms": r.get("all_session_dit_p95_ms"),
                "active_jct_p95_ms": r.get("active_jct_p95_ms"),
                "all_session_active_jct_p95_ms": r.get("all_session_active_jct_p95_ms"),
                "all_session_e2e_p95_ms": r.get("all_session_e2e_p95_ms"),
                "path_b_weight_morphs": int(r.get("path_b_weight_morphs", r.get("path_b_morphs", 0))),
                "transient_expert_reloads": int(r.get("transient_expert_reloads", 0)),
                "vmm_expert_reload_layers": int(r.get("vmm_expert_reload_layers", 0)),
                "vmm_expert_evictions_for_transient": int(r.get("vmm_expert_evictions_for_transient", 0)),
                "kv_host_swap_outs": int(r.get("kv_host_swap_outs", 0)),
                "kv_host_swap_ins": int(r.get("kv_host_swap_ins", 0)),
                "vmm_physical_pool_mib": float(r.get("vmm_physical_pool_mib", 0.0)),
                "peak_nvml_used_mib": float(r.get("peak_nvml_used_mib", 0.0)),
                "nvml_max_stray_pid_count": int(r.get("nvml_max_stray_pid_count", 0)),
                "nvml_max_stray_used_mib": float(r.get("nvml_max_stray_used_mib", 0.0)),
            }
            for r in rows_sorted
        ]
        summary[pol] = {
            "primary_metric": "steady_turn_slo_attainment_pct_vs_offered_qps",
            "secondary_session_metric": "joint_slo_attainment_pct_vs_offered_qps",
            "turn_max_sustainable_qps_80pct": interpolate_slo_threshold_qps(steady_turn_pts, threshold_pct=80.0),
            "turn_max_sustainable_qps_90pct": interpolate_slo_threshold_qps(steady_turn_pts, threshold_pct=90.0),
            "turn_max_sustainable_qps_zero_oom_80pct": interpolate_slo_threshold_qps(
                turn_zoom, threshold_pct=80.0, require_zero_oom=True
            ),
            "turn_max_sustainable_qps_zero_oom_90pct": interpolate_slo_threshold_qps(
                turn_zoom, threshold_pct=90.0, require_zero_oom=True
            ),
            "turn_max_grid_qps_80pct": round(max((q for q, a in steady_turn_pts if a >= 80.0), default=0.0), 3),
            "turn_max_grid_qps_90pct": round(max((q for q, a in steady_turn_pts if a >= 90.0), default=0.0), 3),
            "max_sustainable_qps_80pct": interpolate_slo_threshold_qps(steady_pts, threshold_pct=80.0),
            "max_sustainable_qps_90pct": interpolate_slo_threshold_qps(steady_pts, threshold_pct=90.0),
            "max_sustainable_qps_zero_oom_80pct": interpolate_slo_threshold_qps(
                steady_zoom, threshold_pct=80.0, require_zero_oom=True
            ),
            "max_sustainable_qps_zero_oom_90pct": interpolate_slo_threshold_qps(
                steady_zoom, threshold_pct=90.0, require_zero_oom=True
            ),
            "full_window_max_sustainable_qps_80pct": interpolate_slo_threshold_qps(full_pts, threshold_pct=80.0),
            "full_window_max_sustainable_qps_90pct": interpolate_slo_threshold_qps(full_pts, threshold_pct=90.0),
            "max_grid_qps_80pct": round(max((q for q, a in steady_pts if a >= 80.0), default=0.0), 3),
            "max_grid_qps_90pct": round(max((q for q, a in steady_pts if a >= 90.0), default=0.0), 3),
            "min_steady_survival_rate_pct": min((c["steady_state_survival_pct"] for c in curve), default=100.0),
            "min_survival_rate_pct": min((c["survival_rate_pct"] for c in curve), default=100.0),
            "total_steady_oom_sessions": sum(c["steady_oom_sessions"] for c in curve),
            "total_oom_sessions": sum(c["oom_sessions"] for c in curve),
            "total_steady_rejected_sessions": sum(c["steady_rejected_sessions"] for c in curve),
            "total_rejected_sessions": sum(c["rejected_sessions"] for c in curve),
            "max_nvml_peak_used_mib": max((c["peak_nvml_used_mib"] for c in curve), default=0.0),
            "max_nvml_stray_pid_count": max((c["nvml_max_stray_pid_count"] for c in curve), default=0),
            "max_nvml_stray_used_mib": max((c["nvml_max_stray_used_mib"] for c in curve), default=0.0),
            "slo_attainment_curve": curve,
        }
    return summary


# ==================== Shared BAGEL Validation Helpers (Modules 1-4) ====================


def bagel_strip_chat_markers(text: str) -> str:
    clean = text.split("<|im_end|>")[0].split("<|im_start|>")[-1].strip()
    return clean if clean else text.strip()


def bagel_update_text_ctx(pipeline: Any, ctx: dict[str, Any], prompt: str, *, strip_markers: bool = False) -> None:
    import torch

    text = (bagel_strip_chat_markers(prompt) or prompt) if strip_markers else prompt
    inp, new_lens, new_rope = pipeline.bagel.prepare_prompts(
        curr_kvlens=ctx["kv_lens"],
        curr_rope=ctx["ropes"],
        prompts=[text],
        tokenizer=pipeline.tokenizer,
        new_token_ids=pipeline.new_token_ids,
    )
    inp = {k: (v.to(pipeline.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        ctx["past_key_values"] = pipeline.bagel.forward_cache_update_text(ctx["past_key_values"], **inp)
    ctx["kv_lens"], ctx["ropes"] = new_lens, new_rope


def bagel_prepare_text_ctx(pipeline: Any, prompt: str, *, strip_markers: bool = False) -> dict[str, Any]:
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

    num_layers = pipeline.bagel.config.llm_config.num_hidden_layers
    ctx: dict[str, Any] = {"kv_lens": [0], "ropes": [0], "past_key_values": NaiveCache(num_layers)}
    bagel_update_text_ctx(pipeline, ctx, prompt, strip_markers=strip_markers)
    return ctx


def bagel_update_image_ctx_cpu_pil(
    pipeline: Any,
    ctx: dict[str, Any],
    pil_img: Any,
    *,
    update_vae: bool = True,
    update_vit: bool = True,
    png_roundtrip: bool = False,
    seed_vae: bool = False,
) -> float:
    """CPU PIL (optionally PNG round-trip) + VAE/ViT KV update; returns CPU prep overhead ms."""
    import numpy as np
    from PIL import Image
    import torch

    t0 = time.perf_counter()
    if png_roundtrip:
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        buf.seek(0)
        reloaded = Image.open(buf).convert("RGB")
    else:
        reloaded = pil_img

    def _vae_tf(img: Any) -> Any:
        return (torch.from_numpy(np.array(img, copy=True)).float() / 127.5 - 1.0).permute(2, 0, 1)

    def _vit_tf(img: Any) -> Any:
        return pipeline.image_processor(images=img, return_tensors="pt").pixel_values[0]

    curr_lens, curr_rope = ctx["kv_lens"], ctx["ropes"]
    vae_inp = vit_inp = None
    nl_vae, nr_vae = curr_lens, curr_rope
    if update_vae:
        vae_inp, nl_vae, nr_vae = pipeline.bagel.prepare_vae_images(
            curr_kvlens=curr_lens, curr_rope=curr_rope, images=[reloaded], transforms=_vae_tf, new_token_ids=pipeline.new_token_ids
        )
        vae_inp = {k: (v.to(pipeline.device) if torch.is_tensor(v) else v) for k, v in vae_inp.items()}
        curr_lens, curr_rope = nl_vae, nr_vae

    nl_vit, nr_vit = curr_lens, curr_rope
    if update_vit:
        vit_inp, nl_vit, nr_vit = pipeline.bagel.prepare_vit_images(
            curr_kvlens=curr_lens, curr_rope=curr_rope, images=[reloaded], transforms=_vit_tf, new_token_ids=pipeline.new_token_ids
        )
        vit_inp = {k: (v.to(pipeline.device) if torch.is_tensor(v) else v) for k, v in vit_inp.items()}
    cpu_prep_ms = (time.perf_counter() - t0) * 1000.0

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        if update_vae and vae_inp is not None:
            if seed_vae:
                vae_seed = 10007 + (int(ctx["ropes"][0]) if ctx.get("ropes") else 0)
                torch.manual_seed(vae_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(vae_seed)
            ctx["past_key_values"] = pipeline.bagel.forward_cache_update_vae(pipeline.vae, ctx["past_key_values"], **vae_inp)
            ctx["kv_lens"], ctx["ropes"] = nl_vae, nr_vae
        if update_vit and vit_inp is not None:
            ctx["past_key_values"] = pipeline.bagel.forward_cache_update_vit(ctx["past_key_values"], **vit_inp)
            ctx["kv_lens"], ctx["ropes"] = nl_vit, nr_vit
    return cpu_prep_ms


def bagel_run_dit_generate(
    pipeline: Any,
    main_ctx: dict[str, Any],
    cfg_text_ctx: dict[str, Any] | None,
    cfg_img_ctx: dict[str, Any] | None,
    prompt: str,
    *,
    steps: int = 20,
    seed: int = 52,
    height: int = 512,
    width: int = 512,
    sync_before: bool = True,
    sync_after: bool = True,
    pager: Any | None = None,
    prefetch_all: bool = True,
    decode_gpu_u8: bool = False,
) -> tuple[Any, float, Any]:
    """Run BAGEL DiT generation with optional TriPool pager or GPU u8 loopback decode."""
    from PIL import Image
    import torch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    sampling = OmniDiffusionSamplingParams(
        height=height,
        width=width,
        num_inference_steps=steps,
        seed=seed,
        extra_args={
            "cfg_text_scale": 4.0,
            "cfg_img_scale": 1.5,
            "cfg_interval": [0.4, 1.0],
            "cfg_renorm_type": "global",
            "cfg_renorm_min": 0.0,
            "timestep_shift": 3.0,
        },
    )
    sampling.past_key_values = main_ctx["past_key_values"]
    sampling.kv_metadata = {"ropes": main_ctx["ropes"], "image_shape": [height, width]}
    if cfg_text_ctx is not None and cfg_text_ctx["past_key_values"].key_cache[0] is not None:
        sampling.cfg_text_past_key_values = cfg_text_ctx["past_key_values"]
        sampling.cfg_text_kv_metadata = {"ropes": cfg_text_ctx["ropes"], "image_shape": [height, width]}
    if cfg_img_ctx is not None and cfg_img_ctx["past_key_values"].key_cache[0] is not None:
        sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
        sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [height, width]}

    if sync_before:
        torch.cuda.synchronize(pipeline.device)

    with torch.inference_mode():
        if pager is not None or decode_gpu_u8:
            if pager is None:
                t0 = time.perf_counter()
            prep = pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True)
            gp, img_shape = prep["gen_params"], prep["image_shape"]
            if pager is not None:
                torch.cuda.synchronize(pipeline.device)
                t0 = time.perf_counter()

            def _exec_dit() -> Any:
                with torch.autocast(
                    device_type=pipeline.device.type,
                    enabled=pipeline.device.type != "cpu",
                    dtype=pipeline.od_config.dtype,
                ):
                    latents, *_ = pipeline.bagel.generate_image(
                        past_key_values=prep["gen_context"]["past_key_values"],
                        cfg_text_past_key_values=prep["cfg_text_context"]["past_key_values"],
                        cfg_img_past_key_values=prep["cfg_img_context"]["past_key_values"],
                        num_timesteps=gp.num_timesteps,
                        timestep_shift=gp.timestep_shift,
                        cfg_text_scale=gp.cfg_text_scale,
                        cfg_img_scale=gp.cfg_img_scale,
                        cfg_interval=gp.cfg_interval,
                        cfg_renorm_min=gp.cfg_renorm_min,
                        cfg_renorm_type=gp.cfg_renorm_type,
                        **prep["generation_input"],
                        cfg_text_packed_position_ids=prep["cfg_text_packed_position_ids"],
                        cfg_img_packed_position_ids=prep["cfg_img_packed_position_ids"],
                        return_trajectory_latents=False,
                        scheduler=pipeline.scheduler,
                        scheduler_kwargs=pipeline.scheduler_kwargs,
                    )
                return latents[0]

            if pager is not None:
                with pager.generation_mode(prefetch_all=prefetch_all):
                    lat0 = _exec_dit()
            else:
                lat0 = _exec_dit()

            if decode_gpu_u8:
                from morphserve.kernels import decode_latent_to_u8_gpu

                img_u8 = decode_latent_to_u8_gpu(pipeline.bagel, pipeline.vae, lat0, img_shape)
                if sync_after:
                    torch.cuda.synchronize(pipeline.device)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                pil_img = Image.fromarray(img_u8.permute(1, 2, 0).contiguous().cpu().numpy())
                return pil_img, elapsed_ms, img_u8

            out = pipeline._build_image_output(lat0, img_shape)
            if sync_after:
                torch.cuda.synchronize(pipeline.device)
            return out.output["payload"]["image"], (time.perf_counter() - t0) * 1000.0, None

        t0 = time.perf_counter()
        out = pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling)
    if sync_after:
        torch.cuda.synchronize(pipeline.device)
    return out.output["payload"]["image"], (time.perf_counter() - t0) * 1000.0, None


def bagel_generate_ar_text(pipeline: Any, ctx: dict[str, Any], max_tokens: int = 32) -> str:
    import torch

    from morphserve.kernels import cow_fork_context

    ctx_copy = cow_fork_context(ctx)
    start_inp = pipeline.bagel.prepare_start_tokens(ctx_copy["kv_lens"], ctx_copy["ropes"], pipeline.new_token_ids)
    start_inp = {k: (v.to(pipeline.device) if torch.is_tensor(v) else v) for k, v in start_inp.items()}
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        tok_ids = pipeline.bagel.generate_text(
            past_key_values=ctx_copy["past_key_values"],
            max_length=max_tokens,
            do_sample=False,
            temperature=0.0,
            end_token_id=pipeline.new_token_ids["eos_token_id"],
            **start_inp,
        )
    return pipeline.tokenizer.decode(tok_ids[:, 0].tolist())


# ==================== BenchmarkRunner Lifecycle Coordinator ====================


@dataclass
class SuiteRunSpec:
    """One suite execution step inside a `BenchmarkRunner` policy sweep."""

    suite: WorkloadSuite
    target_qps: float | None = None
    run_options: RunWindowOptions | None = None
    burstgpt_deltas: list[float] | None = None
    gentd26_deltas: list[float] | None = None
    save_outputs_dir: Path | None = None
    extra_fields: dict[str, Any] = field(default_factory=dict)


class ActiveBenchmarkSession:
    """Live started `MorphServeClusterEngine` handle scoped inside `BenchmarkRunner.session(...)`."""

    def __init__(self, engine: Any, init_info: dict[str, Any], startup_seconds: float) -> None:
        self.engine = engine
        self.init_info = init_info
        self.startup_seconds = float(startup_seconds)

    def run_suite(
        self,
        suite: WorkloadSuite,
        *,
        target_qps: float | None = None,
        burstgpt_deltas: list[float] | None = None,
        gentd26_deltas: list[float] | None = None,
        save_outputs_dir: Path | None = None,
        run_options: RunWindowOptions | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {}
        if target_qps is not None:
            kwargs["target_qps"] = float(target_qps)
        if burstgpt_deltas is not None:
            kwargs["burstgpt_deltas"] = burstgpt_deltas
        if gentd26_deltas is not None:
            kwargs["gentd26_deltas"] = gentd26_deltas
        if save_outputs_dir is not None:
            kwargs["save_outputs_dir"] = save_outputs_dir
        if run_options is not None:
            kwargs["run_options"] = run_options
        return self.engine.run_suite(suite, **kwargs)

    def run_compact(
        self,
        suite: WorkloadSuite,
        *,
        target_qps: float | None = None,
        burstgpt_deltas: list[float] | None = None,
        gentd26_deltas: list[float] | None = None,
        save_outputs_dir: Path | None = None,
        run_options: RunWindowOptions | None = None,
        max_error_samples: int = 8,
        include_cdf_outcomes: bool = False,
        include_failed_sessions: bool = False,
        attach_init_shmem: bool = True,
    ) -> tuple[Any, dict[str, Any]]:
        rep = self.run_suite(
            suite,
            target_qps=target_qps,
            burstgpt_deltas=burstgpt_deltas,
            gentd26_deltas=gentd26_deltas,
            save_outputs_dir=save_outputs_dir,
            run_options=run_options,
        )
        return rep, compact_report_dict(
            rep,
            max_error_samples=max_error_samples,
            include_cdf_outcomes=include_cdf_outcomes,
            include_failed_sessions=include_failed_sessions,
            init_info=self.init_info if attach_init_shmem else None,
        )


class BenchmarkRunner:
    """Lifecycle coordinator owning `MorphServeClusterEngine` startup, suite sweeps, compaction, and teardown."""

    def __init__(
        self,
        *,
        model_dir: Path | str = Path("."),
        bench_root: Path | str = Path("."),
        tmp_root_base: Path | str | None = None,
        engine_factory: Callable[..., Any] | None = None,
        fleet_factory: Callable[[EnginePolicyConfig], Any] | None = None,
        topology: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.bench_root = Path(bench_root)
        self.tmp_root_base = Path(tmp_root_base) if tmp_root_base is not None else local_tmp_base()
        self.engine_factory = engine_factory
        self.fleet_factory = fleet_factory
        self.topology = topology

    def _create_engine(self, policy: EnginePolicyConfig, *, tmp_tag: str) -> Any:
        tmp_root = self.tmp_root_base / tmp_tag
        fleet = self.fleet_factory(policy) if self.fleet_factory is not None else None
        if self.engine_factory is not None:
            factory = self.engine_factory
        else:
            from morphserve.engine import MorphServeClusterEngine

            factory = MorphServeClusterEngine
        return factory(
            policy=policy,
            model_dir=self.model_dir,
            bench_root=self.bench_root,
            tmp_root=tmp_root,
            fleet=fleet,
            topology=self.topology,
        )

    @contextmanager
    def session(self, policy: EnginePolicyConfig, *, tmp_tag: str) -> Iterator[ActiveBenchmarkSession]:
        """Start one `MorphServeClusterEngine`, yield an `ActiveBenchmarkSession`, and guarantee teardown + GC."""
        engine = self._create_engine(policy, tmp_tag=tmp_tag)
        t0 = time.perf_counter()
        try:
            init_info = engine.start() or {}
            yield ActiveBenchmarkSession(
                engine=engine, init_info=dict(init_info), startup_seconds=round(time.perf_counter() - t0, 2)
            )
        finally:
            engine.shutdown()
            gc.collect()

    def run_policy_sweep(
        self,
        policy: EnginePolicyConfig,
        specs: Sequence[SuiteRunSpec],
        *,
        tmp_tag: str,
        max_error_samples: int = 8,
        include_cdf_outcomes: bool = False,
        include_failed_sessions: bool = False,
        attach_init_shmem: bool = True,
        on_result: Callable[[SuiteRunSpec, Any, dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Run one or more `SuiteRunSpec` items against a single warm engine instance and return compact dicts."""
        out: list[dict[str, Any]] = []
        with self.session(policy, tmp_tag=tmp_tag) as sess:
            for spec in specs:
                rep, compact = sess.run_compact(
                    spec.suite,
                    target_qps=spec.target_qps,
                    burstgpt_deltas=spec.burstgpt_deltas,
                    gentd26_deltas=spec.gentd26_deltas,
                    save_outputs_dir=spec.save_outputs_dir,
                    run_options=spec.run_options,
                    max_error_samples=max_error_samples,
                    include_cdf_outcomes=include_cdf_outcomes,
                    include_failed_sessions=include_failed_sessions,
                    attach_init_shmem=attach_init_shmem,
                )
                if spec.extra_fields:
                    compact.update(spec.extra_fields)
                if on_result is not None:
                    on_result(spec, rep, compact)
                out.append(compact)
        return out


__all__ = [
    "ActiveBenchmarkSession",
    "BenchmarkRunner",
    "SuiteRunSpec",
    "bagel_generate_ar_text",
    "bagel_prepare_text_ctx",
    "bagel_run_dit_generate",
    "bagel_strip_chat_markers",
    "bagel_update_image_ctx_cpu_pil",
    "bagel_update_text_ctx",
    "compact_report_dict",
    "compute_phase_breakdown",
    "compute_quadrant_breakdown",
    "compute_sustainable_qps_summary",
    "destroy_dist_if_initialized",
    "effective_steady_window_s",
    "interpolate_slo_threshold_qps",
    "load_main_mix_suite",
    "local_tmp_base",
    "parse_csv_floats",
    "parse_csv_strings",
    "resolve_default_main_suite_path",
    "resolve_sources_dir",
    "write_json_report",
]
