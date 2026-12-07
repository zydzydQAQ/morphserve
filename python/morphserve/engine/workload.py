"""Pure session, turn, apportionment, and arrival-schedule contracts consumed by `MorphServeClusterEngine`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any


@dataclass
class InterleavedTurn:
    """Single conversational turn inside an Interleaved-Bench session."""

    turn_idx: int
    modality_plan: str  # "ar_only" | "cot_then_dit" | "dit_edit" | "dit_t2i"
    prompt: str
    image_paths: list[str] = field(default_factory=list)
    height: int = 512
    width: int = 512
    dit_steps: int = 20
    max_ar_tokens: int = 48
    expected_answer: str = ""
    geneval_meta: dict[str, Any] = field(default_factory=dict)
    use_prev_image: bool = False


@dataclass
class InterleavedSession:
    """One multi-turn or single-turn multimodal request session."""

    session_id: str
    quadrant: str
    source_dataset: str
    arrival_offset_s: float = 0.0
    turns: list[InterleavedTurn] = field(default_factory=list)
    phase_label: str = ""


@dataclass
class WorkloadSuite:
    """Serializable multimodal session suite consumed by `MorphServeClusterEngine`."""

    name: str
    trace_source: str
    base_qps: float
    sessions: list[InterleavedSession]
    schema: str = "morphserve.interleaved_bench.v2"
    warmup_s: float = 60.0
    steady_s: float = 150.0
    cooldown_s: float = 30.0
    arrival_duration_s: float = 240.0
    phase_schedule: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "name": self.name,
            "trace_source": self.trace_source,
            "base_qps": self.base_qps,
            "num_sessions": len(self.sessions),
            "warmup_s": float(self.warmup_s),
            "steady_s": float(self.steady_s),
            "cooldown_s": float(self.cooldown_s),
            "arrival_duration_s": float(self.arrival_duration_s),
            "phase_schedule": [dict(p) for p in self.phase_schedule],
            "sessions": [asdict(s) for s in self.sessions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkloadSuite":
        sessions = [
            InterleavedSession(
                session_id=row["session_id"],
                quadrant=row["quadrant"],
                source_dataset=row["source_dataset"],
                arrival_offset_s=float(row.get("arrival_offset_s", 0.0)),
                turns=[InterleavedTurn(**t) for t in row.get("turns", [])],
                phase_label=str(row.get("phase_label", "")),
            )
            for row in data.get("sessions", [])
        ]
        return cls(
            name=data["name"],
            trace_source=data.get("trace_source", "burstgpt+gentd26"),
            base_qps=float(data.get("base_qps", 1.0)),
            sessions=sessions,
            schema=data.get("schema", "morphserve.interleaved_bench.v2"),
            warmup_s=float(data.get("warmup_s", 60.0)),
            steady_s=float(data.get("steady_s", 150.0)),
            cooldown_s=float(data.get("cooldown_s", 30.0)),
            arrival_duration_s=float(data.get("arrival_duration_s", 240.0)),
            phase_schedule=[dict(p) for p in (data.get("phase_schedule") or [])],
        )

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "WorkloadSuite":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def hamilton_apportion(total: int, weights: Mapping[str, float], *, caps: Mapping[str, int] | None = None) -> dict[str, int]:
    """Apportion `total` integer slots across `weights` using the largest-remainder (Hamilton) method."""
    keys = list(weights.keys())
    if int(total) < 0:
        raise ValueError(f"hamilton_apportion requires total >= 0, got {total}")
    if not keys:
        return {}
    n_total = int(total)
    pos_w = {k: max(0.0, float(weights[k])) for k in keys}
    w_sum = sum(pos_w.values())
    if n_total == 0 or w_sum <= 0.0:
        return {k: 0 for k in keys}

    exact = {k: n_total * (pos_w[k] / w_sum) for k in keys}
    counts = {
        k: (min(max(0, int(caps[k])), int(math.floor(exact[k]))) if (caps is not None and k in caps) else int(math.floor(exact[k])))
        for k in keys
    }
    rem = n_total - sum(counts.values())
    if rem > 0:
        order = sorted(range(len(keys)), key=lambda idx: (-(exact[keys[idx]] - math.floor(exact[keys[idx]])), idx))
        if caps is None:
            for idx in order[:rem]:
                counts[keys[idx]] += 1
        else:
            cursor = 0
            while rem > 0:
                progressed = False
                for pos in range(len(order)):
                    k = keys[order[(cursor + pos) % len(order)]]
                    if counts[k] < (max(0, int(caps[k])) if k in caps else n_total):
                        counts[k] += 1
                        rem -= 1
                        cursor = (cursor + pos + 1) % len(order)
                        progressed = True
                        break
                if not progressed:
                    break
    return counts


def _sample_empirical_stratum_gaps(
    raw_deltas: list[float],
    count: int,
    rng: random.Random,
    *,
    outage_trim_quantile: float = 0.998,
) -> list[float]:
    """Draw `count` un-smoothed empirical gaps via equal-probability quantile strata and deterministic shuffle.

    Preserves the full empirical burstiness of heavy-tailed traces (e.g. BurstGPT + GenTD26) without
    low-percentile winsorizing (`3*p90`) or forced 30 s uniform block pacing. Only extreme top-0.2%
    multi-hour diurnal outages are capped when `len(raw_deltas) >= 200`.
    """
    if count <= 0:
        return []
    ordered = sorted(max(0.0, float(d)) for d in raw_deltas)
    m = len(ordered)
    if m == 0:
        return [1.0] * count
    if m >= 200 and 0.0 < float(outage_trim_quantile) < 1.0:
        cap = ordered[min(m - 1, int(float(outage_trim_quantile) * (m - 1)))]
        ordered = [min(d, cap) for d in ordered]
    out: list[float] = []
    for i in range(count):
        lo = int(i * m / count)
        hi = max(lo + 1, int((i + 1) * m / count))
        out.append(sum(ordered[lo:hi]) / float(hi - lo))
    rng.shuffle(out)
    return out


def _winsorize_trace_deltas(deltas: list[float], p_cap_mult: float = 3.0) -> list[float]:
    clean = [max(0.0, float(d)) for d in deltas]
    pos = sorted(d for d in clean if d > 0.0) if len(clean) >= 20 else []
    if len(pos) < 10:
        return clean
    p90 = pos[min(len(pos) - 1, int(0.90 * (len(pos) - 1)))]
    cap = max(float(p_cap_mult) * p90, 4.0 * pos[len(pos) // 2], 1e-6)
    return [min(d, cap) for d in clean]


def _subdivide_span(t_start: float, t_end: float, count: int, eff_block_s: float) -> list[tuple[float, float, int]]:
    dur = max(0.0, t_end - t_start)
    if dur <= 1e-6 or count <= 0:
        return []
    n_sub = max(1, min(count, int(round(dur / eff_block_s))))
    step = dur / float(n_sub)
    sub_counts = hamilton_apportion(count, {str(sb): step for sb in range(n_sub)})
    return [
        (t_start + sb * step, t_end if sb == n_sub - 1 else (t_start + (sb + 1) * step), int(sub_counts.get(str(sb), 0)))
        for sb in range(n_sub)
    ]


def _scale_arrivals_paced(
    raw_deltas: list[float],
    n: int,
    eff_span: float,
    phase_spans: tuple[float, ...] | None,
    block_s: float,
) -> list[float]:
    """Legacy 30 s block-paced & `3*p90`-winsorized arrival scaler (retained only for `dual_trace_paced`)."""
    deltas = _winsorize_trace_deltas(raw_deltas)
    n_deltas, eff_block_s = len(deltas), max(10.0, float(block_s))
    blocks: list[tuple[float, float, int]] = []
    if phase_spans is not None:
        pos_phases = [float(s) for s in phase_spans if float(s) > 1e-6]
        if pos_phases and abs(sum(pos_phases) - eff_span) <= max(1.0, 0.02 * eff_span):
            p_counts = hamilton_apportion(n, {str(i): d for i, d in enumerate(pos_phases)})
            t_cur = 0.0
            for idx, dur in enumerate(pos_phases):
                p_end = eff_span if idx == len(pos_phases) - 1 else (t_cur + dur)
                blocks.extend(_subdivide_span(t_cur, p_end, int(p_counts.get(str(idx), 0)), eff_block_s))
                t_cur = p_end
    if not blocks:
        blocks = _subdivide_span(0.0, eff_span, n, eff_block_s)

    cursor = 0

    def _next_d() -> float:
        nonlocal cursor
        val = deltas[cursor % n_deltas]
        cursor += 1
        return val

    nonempty = [i for i, (_, _, cnt) in enumerate(blocks) if cnt > 0]
    first_ne, last_ne = (nonempty[0], nonempty[-1]) if nonempty else (-1, -1)
    offsets: list[float] = []
    for b_idx, (t0, t1, k) in enumerate(blocks):
        if k <= 0:
            continue
        dur = max(0.0, t1 - t0)
        if dur <= 1e-9:
            offsets.extend([round(min(t0, eff_span), 4)] * k)
            continue
        is_first = (b_idx == first_ne) and (t0 <= 1e-6)
        is_last = (b_idx == last_ne) and (abs(t1 - eff_span) <= 1e-6)
        if len(blocks) == 1 or (is_first and is_last):
            inner = [_next_d() for _ in range(k - 1)]
            s_in = sum(inner)
            if s_in <= 0.0:
                offsets.extend([0.0] + [round(i * (dur / float(max(1, k - 1))), 4) for i in range(1, k)])
            else:
                sc, acc = dur / s_in, 0.0
                offsets.append(0.0)
                for d in inner:
                    acc += d * sc
                    offsets.append(round(min(acc, eff_span), 4))
                offsets[-1] = round(eff_span, 4)
            continue
        if k == 1 and (is_first or is_last):
            offsets.append(0.0 if is_first else round(eff_span, 4))
            continue
        lead = 0.0 if is_first else max(0.05, _next_d())
        inner = [_next_d() for _ in range(k - 1)]
        if k > 1 and sum(inner) <= 0.0:
            inner = [1.0] * (k - 1)
        tail = 0.0 if is_last else max(0.05, _next_d())
        sc = dur / (lead + sum(inner) + tail)
        lo = 0.0 if is_first else min(t1, t0 + 1e-3)
        hi = eff_span if is_last else max(lo, t1 - 1e-3)
        acc = t0 + lead * sc
        offsets.append(0.0 if is_first else round(max(lo, min(acc, hi)), 4))
        for d in inner:
            acc += d * sc
            offsets.append(round(max(lo, min(acc, hi)), 4))
        if is_last:
            offsets[-1] = round(eff_span, 4)
    return offsets


def scale_arrivals_to_qps(
    norm_deltas: list[float],
    target_qps: float,
    count: int,
    *,
    target_span_s: float | None = None,
    phase_spans: tuple[float, ...] | None = None,
    block_s: float = 30.0,
    seed: int | None = None,
    paced: bool = False,
) -> list[float]:
    """Map normalized trace inter-arrival deltas into `[0.0, target_span]` preserving empirical burstiness.

    By default (`paced=False`), avoids 30 s forced uniform block pacing and aggressive low-percentile
    winsorizing: scales empirical trace inter-arrivals by a single CV-invariant constant across the full
    span (or per coarse `(warmup, steady, cooldown)` macro phase when `phase_spans` is given).
    """
    n = int(count)
    if n <= 0:
        return []
    if n == 1:
        return [0.0]
    eff_span = max(0.0, float(target_span_s)) if target_span_s is not None else (float(n - 1) / max(float(target_qps), 1e-6))
    if eff_span <= 0.0:
        return [0.0] * n

    raw_deltas = [max(0.0, float(d)) for d in norm_deltas] if norm_deltas else [1.0]
    if paced:
        if (phase_spans is not None and n >= 4) or (len(raw_deltas) >= 20 and eff_span > 40.0 and n > 10):
            return _scale_arrivals_paced(raw_deltas, n, eff_span, phase_spans, block_s)
        raw_prefix = [raw_deltas[i % len(raw_deltas)] for i in range(n - 1)]
        raw_sum = sum(raw_prefix)
        if raw_sum <= 0.0:
            return [0.0] + [round(i * (eff_span / float(n - 1)), 4) for i in range(1, n)]
        scale, acc, offsets = eff_span / raw_sum, 0.0, [0.0]
        for d in raw_prefix:
            acc += d * scale
            offsets.append(round(min(acc, eff_span), 4))
        offsets[-1] = round(eff_span, 4)
        return offsets

    # Build coarse macro phases ONLY when valid `phase_spans` (warmup, steady, cooldown) are provided.
    # Never subdivide into 30 s uniform blocks.
    phases: list[tuple[float, float, int]] = []
    if phase_spans is not None and n >= 4:
        pos_phases = [float(s) for s in phase_spans if float(s) > 1e-6]
        if pos_phases and abs(sum(pos_phases) - eff_span) <= max(1.0, 0.02 * eff_span):
            p_counts = hamilton_apportion(n, {str(i): d for i, d in enumerate(pos_phases)})
            t_cur = 0.0
            for idx, dur in enumerate(pos_phases):
                p_end = eff_span if idx == len(pos_phases) - 1 else (t_cur + dur)
                phases.append((t_cur, p_end, int(p_counts.get(str(idx), 0))))
                t_cur = p_end

    if not phases:
        if seed is not None and len(raw_deltas) >= 20:
            raw_prefix = _sample_empirical_stratum_gaps(raw_deltas, n - 1, random.Random(int(seed)))
        else:
            raw_prefix = [raw_deltas[i % len(raw_deltas)] for i in range(n - 1)]
        raw_sum = sum(raw_prefix)
        if raw_sum <= 1e-12:
            return [0.0] + [round(i * (eff_span / float(n - 1)), 4) for i in range(1, n - 1)] + [round(eff_span, 4)]
        scale, acc, offsets = eff_span / raw_sum, 0.0, [0.0]
        for d in raw_prefix:
            acc += d * scale
            offsets.append(round(min(acc, eff_span), 4))
        offsets[-1] = round(eff_span, 4)
        return offsets

    rng = random.Random(int(seed) if seed is not None else 2026)
    n_raw = len(raw_deltas)
    cursor = 0
    nonempty = [i for i, (_, _, cnt) in enumerate(phases) if cnt > 0]
    first_ne, last_ne = (nonempty[0], nonempty[-1]) if nonempty else (-1, -1)
    offsets = []
    for p_idx, (t0, t1, k) in enumerate(phases):
        if k <= 0:
            continue
        dur = max(0.0, t1 - t0)
        if dur <= 1e-9:
            offsets.extend([round(min(t0, eff_span), 4)] * k)
            continue
        is_first = (p_idx == first_ne) and (t0 <= 1e-6)
        is_last = (p_idx == last_ne) and (abs(t1 - eff_span) <= 1e-6)
        if k == 1:
            offsets.append(0.0 if is_first else (round(eff_span, 4) if is_last else round(0.5 * (t0 + t1), 4)))
            continue

        if n_raw >= 20:
            inner = _sample_empirical_stratum_gaps(raw_deltas, k - 1, rng)
        else:
            inner = [raw_deltas[(cursor + i) % n_raw] for i in range(k - 1)]
            cursor += k - 1

        s_in = sum(inner)
        lo = 0.0 if is_first else min(t1, t0 + 1e-3)
        hi = eff_span if is_last else max(lo, t1 - 1e-3)
        if s_in <= 1e-12:
            if is_first and is_last:
                step = eff_span / float(k - 1)
                offsets.extend([0.0] + [round(i * step, 4) for i in range(1, k - 1)] + [round(eff_span, 4)])
            else:
                n_slots = (0 if is_first else 1) + (k - 1) + (0 if is_last else 1)
                step = dur / float(max(1, n_slots))
                acc = t0 + (0.0 if is_first else step)
                offsets.append(0.0 if is_first else round(max(lo, min(acc, hi)), 4))
                for _ in range(k - 1):
                    acc += step
                    offsets.append(round(max(lo, min(acc, hi)), 4))
                if is_last:
                    offsets[-1] = round(eff_span, 4)
            continue

        mean_in = s_in / float(len(inner))
        lead = 0.0 if is_first else (mean_in * rng.uniform(0.15, 0.85))
        tail = 0.0 if is_last else (mean_in * rng.uniform(0.15, 0.85))
        sc = dur / (lead + s_in + tail)
        acc = t0 + lead * sc
        offsets.append(0.0 if is_first else round(max(lo, min(acc, hi)), 4))
        for d in inner:
            acc += d * sc
            offsets.append(round(max(lo, min(acc, hi)), 4))
        if is_last:
            offsets[-1] = round(eff_span, 4)
    return offsets


def _is_ar_initiating_session(session: InterleavedSession) -> bool:
    if session.turns:
        first_plan = session.turns[0].modality_plan
        if first_plan in ("dit_edit", "dit_t2i"):
            return False
        if first_plan in ("ar_only", "cot_then_dit"):
            return True
    return session.quadrant in ("multi_image_vqa", "visual_cot", "visual_cot_highres", "interleaved_co_creation")


def assign_dual_trace_arrivals(
    sessions: list[InterleavedSession],
    burstgpt_deltas: list[float],
    gentd26_deltas: list[float],
    target_qps: float,
    *,
    target_span_s: float | None = None,
    phase_spans: tuple[float, ...] | None = None,
    seed: int | None = None,
    paced: bool = False,
) -> list[InterleavedSession]:
    """Assign independently scaled BurstGPT (AR) and GenTD26 (DiT) offsets across `[0.0, target_span]`."""
    if not sessions:
        return sessions
    ar_idx = [i for i, s in enumerate(sessions) if _is_ar_initiating_session(s)]
    dit_idx = [i for i, s in enumerate(sessions) if not _is_ar_initiating_session(s)]
    total, eff_qps = len(sessions), max(1e-4, float(target_qps))
    eff_span = max(0.0, float(target_span_s)) if target_span_s is not None else ((float(total) / eff_qps) if total >= 2 else 0.0)
    ar_seed = (int(seed) * 1009 + 17) if seed is not None else None
    dit_seed = (int(seed) * 1009 + 31) if seed is not None else None
    for idxs, deltas, stream_seed in ((ar_idx, burstgpt_deltas, ar_seed), (dit_idx, gentd26_deltas, dit_seed)):
        if not idxs:
            continue
        q = max(1e-4, eff_qps * (len(idxs) / float(max(1, total))))
        stream_offsets = scale_arrivals_to_qps(
            deltas,
            q,
            len(idxs),
            target_span_s=eff_span,
            phase_spans=phase_spans,
            seed=stream_seed,
            paced=paced,
        )
        for pos, idx in enumerate(idxs):
            sessions[idx].arrival_offset_s = stream_offsets[pos]
    sessions.sort(key=lambda s: (s.arrival_offset_s, s.session_id))
    return sessions


def compute_arrival_cv(offsets: Sequence[float]) -> float:
    """Compute empirical coefficient of variation (sample std / mean) of sorted inter-arrival gaps."""
    if len(offsets) < 3:
        return 0.0
    ordered = sorted(float(x) for x in offsets)
    gaps = [max(0.0, ordered[i] - ordered[i - 1]) for i in range(1, len(ordered))]
    n_gaps = len(gaps)
    if n_gaps < 2:
        return 0.0
    mean_gap = sum(gaps) / float(n_gaps)
    if mean_gap <= 1e-12:
        return 0.0
    sample_var = sum((g - mean_gap) ** 2 for g in gaps) / float(n_gaps - 1)
    return math.sqrt(max(0.0, sample_var)) / mean_gap


def generate_gamma_arrivals(
    target_qps: float,
    count: int,
    cv: float,
    *,
    seed: int = 2026,
    target_span_s: float | None = None,
) -> list[float]:
    """Generate synthetic Gamma(CV) arrival offsets bypassing 30s block forcing and winsorizing.

    - For `cv <= 0.0`: deterministic evenly-spaced offsets (`CV = 0.0`).
    - For `cv > 0.0`: draws `count - 1` i.i.d. gaps from `Gamma(alpha=1/cv^2, beta=cv^2/target_qps)`.
    - If `target_span_s` is given, scales all gaps by a single positive constant so `offsets[-1] == target_span_s`,
      preserving the empirical inter-arrival CV identically (0.0% distortion).
    """
    n = int(count)
    if n <= 0:
        return []
    if n == 1:
        return [0.0]
    eff_qps = max(float(target_qps), 1e-6)
    eff_cv = float(cv)
    if not math.isfinite(eff_cv) or eff_cv < 0.0:
        raise ValueError(f"cv must be finite and >= 0.0, got {cv!r}")
    if target_span_s is not None and float(target_span_s) <= 0.0:
        return [0.0] * n
    if eff_cv <= 0.0:
        eff_span = float(target_span_s) if target_span_s is not None else (float(n - 1) / eff_qps)
        step = eff_span / float(n - 1)
        return [0.0] + [round(i * step, 6) for i in range(1, n - 1)] + [round(eff_span, 6)]

    rng = random.Random(int(seed))
    cv2 = eff_cv * eff_cv
    alpha = 1.0 / cv2
    beta = cv2 / eff_qps
    gaps = [max(0.0, float(rng.gammavariate(alpha, beta))) for _ in range(n - 1)]
    raw_sum = sum(gaps)
    if target_span_s is not None:
        eff_span = float(target_span_s)
        if raw_sum <= 1e-12:
            step = eff_span / float(n - 1)
            return [0.0] + [round(i * step, 6) for i in range(1, n - 1)] + [round(eff_span, 6)]
        scale = eff_span / raw_sum
        acc = 0.0
        offsets = [0.0]
        for g in gaps:
            acc += g * scale
            offsets.append(round(min(acc, eff_span), 6))
        offsets[-1] = round(eff_span, 6)
        return offsets

    acc = 0.0
    offsets = [0.0]
    for g in gaps:
        acc += g
        offsets.append(round(acc, 6))
    return offsets


def build_time_window_suite(
    base_suite: WorkloadSuite,
    target_qps: float,
    burstgpt_deltas: list[float] | None,
    gentd26_deltas: list[float] | None,
    *,
    arrival_duration_s: float = 240.0,
    min_sessions: int = 40,
    min_steady_sessions: int = 0,
    max_sessions: int | None = None,
    warmup_s: float = 60.0,
    steady_s: float | None = None,
    cooldown_s: float | None = None,
    arrival_pattern: str = "dual_trace",
    arrival_cv: float | None = None,
    arrival_seed: int = 2026,
) -> WorkloadSuite:
    """Build a fixed-duration time-window suite preserving quadrant proportions and exact arrival rate."""
    if arrival_pattern not in ("dual_trace", "dual_trace_paced", "gamma"):
        raise ValueError(
            f"unsupported arrival_pattern={arrival_pattern!r}; expected 'dual_trace', 'dual_trace_paced', or 'gamma'"
        )
    eff_gamma_cv = 1.0 if arrival_cv is None else float(arrival_cv)
    if arrival_pattern == "gamma" and (not math.isfinite(eff_gamma_cv) or eff_gamma_cv < 0.0):
        raise ValueError(f"arrival_cv must be finite and >= 0.0 for arrival_pattern='gamma', got {arrival_cv!r}")
    eff_qps, eff_dur, eff_warmup = max(float(target_qps), 1e-4), max(0.0, float(arrival_duration_s)), max(0.0, float(warmup_s))
    if cooldown_s is not None:
        eff_cooldown = max(0.0, float(cooldown_s))
    elif steady_s is not None:
        eff_cooldown = max(0.0, eff_dur - eff_warmup - float(steady_s))
    else:
        eff_cooldown = 30.0 if eff_dur > eff_warmup + 30.0 else 0.0

    req_steady = float(steady_s) if steady_s is not None else max(1.0, eff_dur - eff_warmup - eff_cooldown)
    if int(min_steady_sessions) > 0:
        min_steady_dur = float(math.ceil(float(min_steady_sessions) / eff_qps))
        if min_steady_dur > req_steady:
            req_steady = min_steady_dur
            eff_dur = max(eff_dur, eff_warmup + req_steady + eff_cooldown)

    target_n = max(int(min_sessions), int(round(eff_qps * eff_dur)))
    capped = max_sessions is not None and max(1, int(max_sessions)) < target_n
    if capped and max_sessions is not None:
        target_n = max(1, int(max_sessions))
    target_span = ((float(target_n) / eff_qps) if capped else max(eff_dur, float(target_n) / eff_qps)) if target_n >= 2 else 0.0

    if cooldown_s is None and steady_s is None:
        eff_cooldown = 30.0 if target_span > eff_warmup + 30.0 else 0.0
    if target_span > eff_warmup + eff_cooldown + 1.0:
        eff_steady = max(1.0, target_span - eff_warmup - eff_cooldown)
        phase_spans: tuple[float, ...] | None = (eff_warmup, eff_steady, eff_cooldown)
    else:
        eff_steady = req_steady if steady_s is not None else max(1.0, target_span - eff_warmup - eff_cooldown)
        phase_spans = None

    expanded: list[InterleavedSession] = []
    if base_suite.sessions and target_n > 0:
        by_quad: dict[str, list[InterleavedSession]] = {}
        for s in base_suite.sessions:
            by_quad.setdefault(s.quadrant, []).append(s)
        quads = list(by_quad.keys())
        counts = hamilton_apportion(target_n, {q: float(len(by_quad[q])) for q in quads})
        active_quads = [q for q in quads if counts[q] > 0]
        emitted, used_ids = {q: 0 for q in active_quads}, set()
        for _ in range(target_n):
            best_q = min((q for q in active_quads if emitted[q] < counts[q]), key=lambda q: ((emitted[q] + 0.5) / float(counts[q]), active_quads.index(q)))
            pos = emitted[best_q]
            emitted[best_q] = pos + 1
            pool = by_quad[best_q]
            tmpl, rep = pool[pos % len(pool)], pos // len(pool)
            cand_id = tmpl.session_id if (rep == 0 and tmpl.session_id not in used_ids) else f"{tmpl.session_id}__w{rep}"
            if cand_id in used_ids:
                sfx = 1
                while f"{cand_id}_{sfx}" in used_ids:
                    sfx += 1
                cand_id = f"{cand_id}_{sfx}"
            used_ids.add(cand_id)
            cloned = deepcopy(tmpl)
            cloned.session_id, cloned.arrival_offset_s = cand_id, 0.0
            expanded.append(cloned)
        if arrival_pattern == "gamma":
            offsets = generate_gamma_arrivals(
                eff_qps,
                len(expanded),
                eff_gamma_cv,
                seed=int(arrival_seed),
                target_span_s=target_span,
            )
            for idx_s, s_item in enumerate(expanded):
                s_item.arrival_offset_s = offsets[idx_s]
        elif burstgpt_deltas and gentd26_deltas:
            assign_dual_trace_arrivals(
                expanded,
                burstgpt_deltas,
                gentd26_deltas,
                target_qps=eff_qps,
                target_span_s=target_span,
                phase_spans=phase_spans,
                seed=None if arrival_pattern == "dual_trace_paced" else int(arrival_seed),
                paced=(arrival_pattern == "dual_trace_paced"),
            )
        else:
            step = (target_span / float(len(expanded) - 1)) if len(expanded) > 1 else 0.0
            for idx_s, s_item in enumerate(expanded):
                s_item.arrival_offset_s = round(idx_s * step, 4)

    out_trace_source = f"gamma_cv{eff_gamma_cv:g}" if arrival_pattern == "gamma" else base_suite.trace_source
    return WorkloadSuite(
        name=base_suite.name, trace_source=out_trace_source, base_qps=eff_qps, sessions=expanded,
        schema="morphserve.interleaved_bench.v2", warmup_s=eff_warmup, steady_s=round(eff_steady, 3),
        cooldown_s=round(eff_cooldown, 3),
        arrival_duration_s=round(target_span, 3) if target_span > 0.0 else float(arrival_duration_s),
        phase_schedule=[dict(p) for p in base_suite.phase_schedule],
    )


__all__ = [
    "InterleavedSession",
    "InterleavedTurn",
    "WorkloadSuite",
    "assign_dual_trace_arrivals",
    "build_time_window_suite",
    "compute_arrival_cv",
    "generate_gamma_arrivals",
    "hamilton_apportion",
    "scale_arrivals_to_qps",
]
