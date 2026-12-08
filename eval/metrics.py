"""Offline SLO, CDF, steady-state time-window, and goodput aggregator (replaces 1,295-LOC C++ ReportAggregator)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from crossfade.protocol import SessionResult
from crossfade.telemetry import percentile

from .workloads import compute_arrival_cv


@dataclass(frozen=True)
class OperatorSloProfile:
    """OSDI '27 Stage-1 A100 calibrated unloaded latency anchors for normalized 2x AR / 3x DiT SLOs."""

    ar_tpot_ms: float = 50.70
    ar_ttft_text_ms: float = 125.0
    ar_ttft_img_512_ms: float = 1400.0
    ar_ttft_img_1024_ms: float = 2675.0
    prep_overhead_ms: float = 64.80
    bagel_dit_512_step_ms: float = 242.735
    bagel_dit_1024_step_ms: float = 939.804
    bagel_vae_512_ms: float = 52.60
    bagel_vae_1024_ms: float = 212.32
    internvlu_ar_tpot_ms: float = 44.0
    internvlu_dit_512_step_ms: float = 145.0
    internvlu_dit_1024_step_ms: float = 420.0
    internvlu_vae_512_ms: float = 110.0
    internvlu_vae_1024_ms: float = 340.0

    def ar_tpot_slo_ms(self, *, k: float = 2.0, model_family: str = "bagel") -> float:
        base = self.internvlu_ar_tpot_ms if model_family == "internvl_u" else self.ar_tpot_ms
        return round(float(k) * base, 2)

    def ar_ttft_slo_ms(
        self,
        *,
        has_image: bool = False,
        num_images: int = 0,
        image_res: int = 512,
        k: float = 2.0,
        model_family: str = "bagel",
    ) -> float:
        if (not has_image) and int(num_images) <= 0:
            base = self.ar_ttft_text_ms
        else:
            res_scale = 2.0 if int(image_res) >= 1024 else 1.0
            fam_scale = 0.70 if model_family == "internvl_u" else 1.0
            per_img = max(0.0, self.ar_ttft_img_512_ms - self.ar_ttft_text_ms)
            base = self.ar_ttft_text_ms + float(max(1, int(num_images))) * per_img * res_scale * fam_scale
        return round(float(k) * base, 2)

    def dit_turn_slo_ms(
        self, *, height: int = 512, steps: int = 20, k: float = 3.0, model_family: str = "bagel"
    ) -> float:
        hi = int(height) >= 1024
        if model_family == "internvl_u":
            step_ms = self.internvlu_dit_1024_step_ms if hi else self.internvlu_dit_512_step_ms
            vae_ms = self.internvlu_vae_1024_ms if hi else self.internvlu_vae_512_ms
        else:
            step_ms = self.bagel_dit_1024_step_ms if hi else self.bagel_dit_512_step_ms
            vae_ms = self.bagel_vae_1024_ms if hi else self.bagel_vae_512_ms
        return round(float(k) * (step_ms * max(1, int(steps)) + vae_ms + self.prep_overhead_ms), 2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OperatorSloProfile":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: float(v) for k, v in data.items() if k in valid})


@dataclass(frozen=True)
class SessionSloVerdict:
    ar_slo_met: bool
    dit_slo_met: bool
    joint_slo_met: bool


def evaluate_session_slos(
    session: SessionResult,
    *,
    profile: OperatorSloProfile | None = None,
    model_family: str = "bagel",
    ar_k: float = 2.0,
    dit_k: float = 3.0,
    tpot_mode: str = "turn_p95",
) -> SessionSloVerdict:
    """Evaluate per-session normalized AR + DiT Joint-SLO compliance."""
    if session.status != "ok":
        return SessionSloVerdict(False, False, False)
    prof = profile or OperatorSloProfile()
    tpot_slo = prof.ar_tpot_slo_ms(k=ar_k, model_family=model_family)
    ar_ok = True
    dit_ok = True
    prev_dit_height = 512
    for tm in session.turns:
        if tm.status != "ok":
            return SessionSloVerdict(False, False, False)
        if tm.ar_ttft_ms is not None:
            eff_n_imgs = int(tm.num_images) if int(tm.num_images) > 0 else (1 if tm.has_image else 0)
            eff_res = int(tm.image_res or 0) or prev_dit_height or 512
            ttft_slo = prof.ar_ttft_slo_ms(
                has_image=tm.has_image,
                num_images=eff_n_imgs,
                image_res=eff_res,
                k=ar_k,
                model_family=model_family,
            )
            if tm.ar_ttft_ms > ttft_slo:
                ar_ok = False
        if tm.ar_tpots_ms:
            if tpot_mode == "turn_mean":
                val = sum(tm.ar_tpots_ms) / float(len(tm.ar_tpots_ms))
            elif tpot_mode in ("token_max", "strict_max"):
                val = max(tm.ar_tpots_ms)
            else:
                val = percentile(tm.ar_tpots_ms, 95.0)
            if val > tpot_slo:
                ar_ok = False
        if tm.dit_ms is not None:
            eff_h = tm.height or 512
            d_slo = prof.dit_turn_slo_ms(
                height=eff_h, steps=tm.dit_steps or 20, k=dit_k, model_family=model_family
            )
            if tm.dit_ms > d_slo:
                dit_ok = False
            prev_dit_height = eff_h
    return SessionSloVerdict(ar_ok, dit_ok, ar_ok and dit_ok)


def _cdf_points(vals: Sequence[float], *, max_points: int = 64) -> list[dict[str, float]]:
    if not vals:
        return []
    ordered = sorted(float(x) for x in vals)
    n = len(ordered)
    if n <= max_points:
        idxs = list(range(n))
    else:
        idxs = sorted({int(round(i * (n - 1) / float(max_points - 1))) for i in range(max_points)})
    return [{"value_ms": round(ordered[i], 2), "cdf_pct": round(100.0 * (i + 1) / float(n), 2)} for i in idxs]


@dataclass
class RunReport:
    """Canonical offline benchmark telemetry report (JSON-serializable)."""

    policy_name: str
    suite_name: str
    num_gpus: int
    offered_qps: float
    wall_seconds: float
    total_sessions: int
    completed_sessions: int
    oom_sessions: int
    error_sessions: int
    survival_rate_pct: float
    joint_slo_attainment_pct: float
    ar_slo_attainment_pct: float
    dit_slo_attainment_pct: float
    joint_slo_goodput_rps: float
    steady_state_goodput_rps: float
    steady_state_attainment_pct: float
    ar_ttft_p50_ms: float
    ar_ttft_p95_ms: float
    ar_ttft_p99_ms: float
    ar_tpot_p50_ms: float
    ar_tpot_p95_ms: float
    ar_tpot_p99_ms: float
    dit_turn_p50_ms: float
    dit_turn_p95_ms: float
    dit_turn_p99_ms: float
    session_e2e_p50_ms: float
    session_e2e_p95_ms: float
    session_e2e_p99_ms: float
    path_a_ships: int
    path_b_morphs: int
    path_b_weight_morphs: int
    path_b_local_hot: int
    cross_node_ships: int
    preempted_ar_count: int
    total_yields: int
    oom_retry_count: int
    work_steals_total: int
    peak_pytorch_reserved_mib: float
    peak_nvml_used_mib: float
    vmm_physical_pool_mib: float
    host_shmem_delta_gib: float
    actual_arrival_cv: float
    steady_window_start_s: float
    steady_window_end_s: float
    e2e_cdf_points: list[dict[str, float]] = field(default_factory=list)
    dit_cdf_points: list[dict[str, float]] = field(default_factory=list)
    per_quadrant: dict[str, dict[str, Any]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path


def aggregate_run_report(
    outcomes: Sequence[SessionResult],
    *,
    policy_name: str,
    suite_name: str,
    num_gpus: int,
    offered_qps: float,
    meta: Mapping[str, Any],
    profile: OperatorSloProfile | None = None,
    model_family: str = "bagel",
    ar_k: float = 2.0,
    dit_k: float = 3.0,
    warmup_s: float = 0.0,
    steady_s: float = 0.0,
) -> RunReport:
    """Aggregate session results and cluster metadata into a canonical `RunReport`."""
    n = len(outcomes)
    wall_s = max(1e-6, float(meta.get("wall_seconds", 1.0)))
    verdicts = [
        evaluate_session_slos(s, profile=profile, model_family=model_family, ar_k=ar_k, dit_k=dit_k)
        for s in outcomes
    ]

    completed = [s for s in outcomes if s.status == "ok"]
    oom_cnt = sum(1 for s in outcomes if s.status == "oom")
    err_cnt = sum(1 for s in outcomes if s.status not in ("ok", "oom"))

    joint_ok = sum(1 for v in verdicts if v.joint_slo_met)
    ar_ok = sum(1 for v in verdicts if v.ar_slo_met)
    dit_ok = sum(1 for v in verdicts if v.dit_slo_met)

    # Steady-state time window filtering.
    ws = max(0.0, float(warmup_s))
    we = ws + float(steady_s) if float(steady_s) > 0.0 else max((s.arrival_offset_s for s in outcomes), default=0.0)
    steady_pairs = [
        (s, v)
        for s, v in zip(outcomes, verdicts)
        if (float(steady_s) <= 0.0 or (ws - 1e-9 <= s.arrival_offset_s <= we + 1e-9))
    ]
    steady_n = len(steady_pairs)
    steady_joint = sum(1 for _, v in steady_pairs if v.joint_slo_met)
    eff_steady_dur = float(steady_s) if float(steady_s) > 0.0 else wall_s

    ar_ttfts = [tm.ar_ttft_ms for s in completed for tm in s.turns if tm.ar_ttft_ms is not None]
    ar_tpots = [tp for s in completed for tm in s.turns for tp in tm.ar_tpots_ms]
    dit_ms = [tm.dit_ms for s in completed for tm in s.turns if tm.dit_ms is not None]
    e2e_ms = [s.e2e_ms for s in completed]

    # Per-quadrant breakdown.
    by_q: dict[str, list[tuple[SessionResult, SessionSloVerdict]]] = defaultdict(list)
    for s, v in zip(outcomes, verdicts):
        by_q[s.quadrant].append((s, v))
    per_quad: dict[str, dict[str, Any]] = {}
    for q, pairs in sorted(by_q.items()):
        qn = len(pairs)
        per_quad[q] = {
            "total": qn,
            "completed": sum(1 for s, _ in pairs if s.status == "ok"),
            "joint_slo_pct": round(100.0 * sum(1 for _, v in pairs if v.joint_slo_met) / float(max(1, qn)), 2),
            "e2e_p50_ms": percentile([s.e2e_ms for s, _ in pairs if s.status == "ok"], 50.0),
            "e2e_p95_ms": percentile([s.e2e_ms for s, _ in pairs if s.status == "ok"], 95.0),
        }

    # Aggregate memory peaks from worker stats.
    w_stats = meta.get("worker_stats") or ()
    peak_pt = max((float(w.get("peak_reserved_mib", 0.0)) for w in w_stats if isinstance(w, Mapping)), default=0.0)
    peak_nvml = max((float(w.get("peak_nvml_mib", 0.0)) for w in w_stats if isinstance(w, Mapping)), default=0.0)
    vmm_pool = max((float(w.get("vmm_pool_mib", 0.0)) for w in w_stats if isinstance(w, Mapping)), default=0.0)

    denom = float(max(1, n))
    return RunReport(
        policy_name=policy_name,
        suite_name=suite_name,
        num_gpus=int(num_gpus),
        offered_qps=round(float(offered_qps), 4),
        wall_seconds=round(wall_s, 3),
        total_sessions=n,
        completed_sessions=len(completed),
        oom_sessions=oom_cnt,
        error_sessions=err_cnt,
        survival_rate_pct=round(100.0 * len(completed) / denom, 2),
        joint_slo_attainment_pct=round(100.0 * joint_ok / denom, 2),
        ar_slo_attainment_pct=round(100.0 * ar_ok / denom, 2),
        dit_slo_attainment_pct=round(100.0 * dit_ok / denom, 2),
        joint_slo_goodput_rps=round(joint_ok / wall_s, 4),
        steady_state_goodput_rps=round(steady_joint / max(1e-6, eff_steady_dur), 4),
        steady_state_attainment_pct=round(100.0 * steady_joint / float(max(1, steady_n)), 2),
        ar_ttft_p50_ms=percentile(ar_ttfts, 50.0),
        ar_ttft_p95_ms=percentile(ar_ttfts, 95.0),
        ar_ttft_p99_ms=percentile(ar_ttfts, 99.0),
        ar_tpot_p50_ms=percentile(ar_tpots, 50.0),
        ar_tpot_p95_ms=percentile(ar_tpots, 95.0),
        ar_tpot_p99_ms=percentile(ar_tpots, 99.0),
        dit_turn_p50_ms=percentile(dit_ms, 50.0),
        dit_turn_p95_ms=percentile(dit_ms, 95.0),
        dit_turn_p99_ms=percentile(dit_ms, 99.0),
        session_e2e_p50_ms=percentile(e2e_ms, 50.0),
        session_e2e_p95_ms=percentile(e2e_ms, 95.0),
        session_e2e_p99_ms=percentile(e2e_ms, 99.0),
        path_a_ships=sum(s.path_a_ships for s in outcomes),
        path_b_morphs=sum(s.path_b_morphs for s in outcomes),
        path_b_weight_morphs=sum(s.path_b_weight_morphs for s in outcomes),
        path_b_local_hot=sum(s.path_b_local_hot for s in outcomes),
        cross_node_ships=sum(s.cross_node_ships for s in outcomes),
        preempted_ar_count=sum(s.preempted_ar_turns for s in outcomes),
        total_yields=sum(s.total_yields for s in outcomes),
        oom_retry_count=sum(s.oom_retries for s in outcomes),
        work_steals_total=int(meta.get("work_steals_total", 0)),
        peak_pytorch_reserved_mib=round(peak_pt, 2),
        peak_nvml_used_mib=round(peak_nvml, 2),
        vmm_physical_pool_mib=round(vmm_pool, 2),
        host_shmem_delta_gib=round(float(meta.get("host_shmem_delta_gib", 0.0)), 3),
        actual_arrival_cv=round(compute_arrival_cv([s.arrival_offset_s for s in outcomes]), 4),
        steady_window_start_s=round(ws, 3),
        steady_window_end_s=round(we, 3),
        e2e_cdf_points=_cdf_points(e2e_ms),
        dit_cdf_points=_cdf_points(dit_ms),
        per_quadrant=per_quad,
        meta={k: v for k, v in meta.items() if isinstance(k, str)},
    )


def compute_sustainable_qps(
    reports: Sequence[RunReport], *, slo_threshold_pct: float = 90.0
) -> dict[str, float]:
    """Compute highest sustainable QPS per policy achieving >= `slo_threshold_pct` attainment."""
    best: dict[str, float] = {}
    for rep in reports:
        att = rep.steady_state_attainment_pct if rep.steady_window_end_s > rep.steady_window_start_s else rep.joint_slo_attainment_pct
        if att >= float(slo_threshold_pct):
            best[rep.policy_name] = max(best.get(rep.policy_name, 0.0), float(rep.offered_qps))
        else:
            best.setdefault(rep.policy_name, 0.0)
    return best
