"""Pure session, turn, apportionment, and arrival-schedule contracts consumed by `MorphServeClusterEngine`."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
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
    quadrant: str  # "visual_cot" | "visual_cot_highres" | "interleaved_co_creation" | "multiturn_edit" | "multi_image_vqa" | "highres_t2i"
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
        sessions: list[InterleavedSession] = []
        for row in data.get("sessions", []):
            turns = [InterleavedTurn(**t) for t in row.get("turns", [])]
            sessions.append(
                InterleavedSession(
                    session_id=row["session_id"],
                    quadrant=row["quadrant"],
                    source_dataset=row["source_dataset"],
                    arrival_offset_s=float(row.get("arrival_offset_s", 0.0)),
                    turns=turns,
                    phase_label=str(row.get("phase_label", "")),
                )
            )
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


def hamilton_apportion(
    total: int,
    weights: Mapping[str, float],
    *,
    caps: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Apportion `total` integer slots across `weights` using the largest-remainder (Hamilton) method."""
    keys = list(weights.keys())
    if int(total) < 0:
        raise ValueError(f"hamilton_apportion requires total >= 0, got {total}")
    if not keys:
        return {}
    n_total = int(total)
    pos_weights = {k: max(0.0, float(weights[k])) for k in keys}
    w_sum = sum(pos_weights.values())
    if n_total == 0 or w_sum <= 0.0:
        return {k: 0 for k in keys}

    exact = {k: n_total * (pos_weights[k] / w_sum) for k in keys}
    counts: dict[str, int] = {}
    for k in keys:
        c = int(math.floor(exact[k]))
        if caps is not None and k in caps:
            c = min(max(0, int(caps[k])), c)
        counts[k] = c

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
                    cap = max(0, int(caps[k])) if k in caps else n_total
                    if counts[k] < cap:
                        counts[k] += 1
                        rem -= 1
                        cursor = (cursor + pos + 1) % len(order)
                        progressed = True
                        break
                if not progressed:
                    break
    return counts


def _winsorize_trace_deltas(deltas: list[float], p_cap_mult: float = 3.0) -> list[float]:
    """Cap extreme diurnal macro-outage gaps while preserving real trace micro-burstiness."""
    clean = [max(0.0, float(d)) for d in deltas]
    if len(clean) < 20:
        return clean
    pos = sorted(d for d in clean if d > 0.0)
    if len(pos) < 10:
        return clean
    p90 = pos[min(len(pos) - 1, int(0.90 * (len(pos) - 1)))]
    med = pos[len(pos) // 2]
    cap = max(float(p_cap_mult) * p90, 4.0 * med, 1e-6)
    return [min(d, cap) for d in clean]


def scale_arrivals_to_qps(
    norm_deltas: list[float],
    target_qps: float,
    count: int,
    *,
    target_span_s: float | None = None,
    phase_spans: tuple[float, ...] | None = None,
    block_s: float = 30.0,
) -> list[float]:
    """Map normalized trace inter-arrival deltas into `[0.0, target_span]` with stationary window rates.

    Real production traces (e.g., BurstGPT / GenTD26) contain diurnal lulls where raw prefix
    normalization clumps 70%+ of arrivals outside the steady measurement window. When operating on
    non-trivial time windows (`phase_spans` given, or `len(deltas) >= 20`, `eff_span > 40s`, `n > 10`),
    we partition `[0, eff_span]` into phase-aligned ~30s sub-blocks, apportion arrivals across blocks
    via Hamilton largest-remainder proportional to block duration, and sample consecutive winsorized
    trace deltas inside each block. This preserves trace micro-burstiness while keeping
    `actual_steady_arrival_qps` tightly aligned with `offered_qps`.
    """
    n = int(count)
    if n <= 0:
        return []
    if n == 1:
        return [0.0]
    qps = max(float(target_qps), 1e-6)
    eff_span = max(0.0, float(target_span_s)) if target_span_s is not None else (float(n - 1) / qps)
    if eff_span <= 0.0:
        return [0.0] * n

    raw_deltas = [max(0.0, float(d)) for d in norm_deltas] if norm_deltas else [1.0]
    use_stationary_blocks = (phase_spans is not None and eff_span > 0.0 and n >= 4) or (
        len(raw_deltas) >= 20 and eff_span > 40.0 and n > 10
    )
    if not use_stationary_blocks:
        raw_prefix = [raw_deltas[i % len(raw_deltas)] for i in range(n - 1)]
        raw_sum = sum(raw_prefix)
        offsets = [0.0]
        if raw_sum > 0.0:
            scale = eff_span / raw_sum
            acc = 0.0
            for d in raw_prefix:
                acc += d * scale
                offsets.append(round(min(acc, eff_span), 4))
            offsets[-1] = round(eff_span, 4)
        else:
            step = eff_span / float(n - 1)
            for i in range(1, n):
                offsets.append(round(i * step, 4))
        return offsets

    deltas = _winsorize_trace_deltas(raw_deltas)
    n_deltas = len(deltas)
    eff_block_s = max(10.0, float(block_s))

    # Build phase-aligned sub-blocks with two-level Hamilton apportionment:
    # Level 1 apportions `n` across top-level phases (warmup / steady / cooldown) so steady-window
    # counts stay within ±1 of `n * steady / eff_span`; Level 2 apportions each phase across ~30s blocks.
    blocks: list[tuple[float, float]] = []
    block_counts_list: list[int] = []
    if phase_spans is not None:
        pos_phases = [float(s) for s in phase_spans if float(s) > 1e-6]
        phase_sum = sum(pos_phases)
        if pos_phases and abs(phase_sum - eff_span) <= max(1.0, 0.02 * eff_span):
            phase_weights = {str(i): d for i, d in enumerate(pos_phases)}
            phase_counts = hamilton_apportion(n, phase_weights)
            t_cur = 0.0
            for p_idx, p_dur in enumerate(pos_phases):
                p_end = eff_span if (p_idx == len(pos_phases) - 1) else (t_cur + p_dur)
                actual_p_dur = max(0.0, p_end - t_cur)
                k_p = int(phase_counts.get(str(p_idx), 0))
                if actual_p_dur <= 1e-6:
                    continue
                if k_p <= 0:
                    t_cur = p_end
                    continue
                n_sub = max(1, min(k_p, int(round(actual_p_dur / eff_block_s))))
                sub_step = actual_p_dur / float(n_sub)
                sub_weights = {str(sb): sub_step for sb in range(n_sub)}
                sub_counts = hamilton_apportion(k_p, sub_weights)
                for sb in range(n_sub):
                    b0 = t_cur + sb * sub_step
                    b1 = p_end if (sb == n_sub - 1) else (t_cur + (sb + 1) * sub_step)
                    blocks.append((b0, b1))
                    block_counts_list.append(int(sub_counts.get(str(sb), 0)))
                t_cur = p_end
    if not blocks:
        n_sub = max(1, min(n, int(round(eff_span / eff_block_s))))
        sub_step = eff_span / float(n_sub)
        sub_weights = {str(sb): sub_step for sb in range(n_sub)}
        sub_counts = hamilton_apportion(n, sub_weights)
        for sb in range(n_sub):
            b0 = sb * sub_step
            b1 = eff_span if (sb == n_sub - 1) else ((sb + 1) * sub_step)
            blocks.append((b0, b1))
            block_counts_list.append(int(sub_counts.get(str(sb), 0)))

    m_blocks = len(blocks)
    offsets: list[float] = []
    cursor = 0

    def _next_delta() -> float:
        nonlocal cursor
        val = deltas[cursor % n_deltas]
        cursor += 1
        return val

    nonempty_indices = [i for i, cnt in enumerate(block_counts_list) if int(cnt) > 0]
    first_nonempty = nonempty_indices[0] if nonempty_indices else -1
    last_nonempty = nonempty_indices[-1] if nonempty_indices else -1

    for b_idx, (t0, t1) in enumerate(blocks):
        k = int(block_counts_list[b_idx])
        if k <= 0:
            continue
        dur = max(0.0, t1 - t0)
        is_first = (b_idx == first_nonempty) and (t0 <= 1e-6)
        is_last = (b_idx == last_nonempty) and (abs(t1 - eff_span) <= 1e-6)

        if dur <= 1e-9:
            offsets.extend([round(min(t0, eff_span), 4)] * k)
            continue

        if m_blocks == 1 or (is_first and is_last):
            inner = [_next_delta() for _ in range(k - 1)]
            s_in = sum(inner)
            offsets.append(0.0)
            if s_in > 0.0:
                sc = dur / s_in
                acc = 0.0
                for d in inner:
                    acc += d * sc
                    offsets.append(round(min(acc, eff_span), 4))
                offsets[-1] = round(eff_span, 4)
            else:
                step = dur / float(max(1, k - 1))
                for i in range(1, k):
                    offsets.append(round(i * step, 4))
            continue

        if is_first:
            if k == 1:
                offsets.append(0.0)
            else:
                inner = [_next_delta() for _ in range(k - 1)]
                if sum(inner) <= 0.0:
                    inner = [1.0] * (k - 1)
                tail_gap = max(0.05, _next_delta())
                total_w = sum(inner) + tail_gap
                sc = dur / total_w
                acc = t0
                offsets.append(0.0)
                max_hi = max(t0, t1 - 1e-3)
                for d in inner:
                    acc += d * sc
                    offsets.append(round(min(acc, max_hi), 4))
        elif is_last:
            if k == 1:
                offsets.append(round(eff_span, 4))
            else:
                lead_gap = max(0.05, _next_delta())
                inner = [_next_delta() for _ in range(k - 1)]
                if sum(inner) <= 0.0:
                    inner = [1.0] * (k - 1)
                total_w = lead_gap + sum(inner)
                sc = dur / total_w
                min_lo = min(eff_span, t0 + 1e-3)
                acc = t0 + lead_gap * sc
                offsets.append(round(max(min_lo, min(acc, eff_span)), 4))
                for d in inner:
                    acc += d * sc
                    offsets.append(round(max(min_lo, min(acc, eff_span)), 4))
                offsets[-1] = round(eff_span, 4)
        else:
            lead_gap = max(0.05, _next_delta())
            inner = [_next_delta() for _ in range(k - 1)]
            if k > 1 and sum(inner) <= 0.0:
                inner = [1.0] * (k - 1)
            tail_gap = max(0.05, _next_delta())
            total_w = lead_gap + sum(inner) + tail_gap
            sc = dur / total_w
            min_lo = min(t1, t0 + 1e-3)
            max_hi = max(min_lo, t1 - 1e-3)
            acc = t0 + lead_gap * sc
            offsets.append(round(max(min_lo, min(acc, max_hi)), 4))
            for d in inner:
                acc += d * sc
                offsets.append(round(max(min_lo, min(acc, max_hi)), 4))

    return offsets


def _is_ar_initiating_session(session: InterleavedSession) -> bool:
    """Return True for AR-initiating sessions (BurstGPT trace), False for DiT-initiating sessions (GenTD26)."""
    if session.turns:
        first_plan = session.turns[0].modality_plan
        if first_plan in ("dit_edit", "dit_t2i"):
            return False
        if first_plan in ("ar_only", "cot_then_dit"):
            return True
    if session.quadrant in (
        "multi_image_vqa",
        "visual_cot",
        "visual_cot_highres",
        "interleaved_co_creation",
    ):
        return True
    if session.quadrant in ("multiturn_edit", "highres_t2i"):
        return False
    return False


def assign_dual_trace_arrivals(
    sessions: list[InterleavedSession],
    burstgpt_deltas: list[float],
    gentd26_deltas: list[float],
    target_qps: float,
    *,
    target_span_s: float | None = None,
    phase_spans: tuple[float, ...] | None = None,
) -> list[InterleavedSession]:
    """Assign independently re-normalized BurstGPT (AR) and GenTD26 (DiT) offsets across `[0.0, target_span]`."""
    if not sessions:
        return sessions
    ar_indices = [i for i, s in enumerate(sessions) if _is_ar_initiating_session(s)]
    dit_indices = [i for i, s in enumerate(sessions) if not _is_ar_initiating_session(s)]
    total = len(sessions)
    eff_qps = max(1e-4, float(target_qps))
    if target_span_s is not None:
        eff_span = max(0.0, float(target_span_s))
    else:
        eff_span = (float(total) / eff_qps) if total >= 2 else 0.0

    ar_qps = max(1e-4, eff_qps * (len(ar_indices) / float(max(1, total))))
    dit_qps = max(1e-4, eff_qps * (len(dit_indices) / float(max(1, total))))

    ar_offs = scale_arrivals_to_qps(
        burstgpt_deltas, ar_qps, len(ar_indices), target_span_s=eff_span, phase_spans=phase_spans
    )
    dit_offs = scale_arrivals_to_qps(
        gentd26_deltas, dit_qps, len(dit_indices), target_span_s=eff_span, phase_spans=phase_spans
    )

    for pos, idx in enumerate(ar_indices):
        sessions[idx].arrival_offset_s = ar_offs[pos]
    for pos, idx in enumerate(dit_indices):
        sessions[idx].arrival_offset_s = dit_offs[pos]
    sessions.sort(key=lambda s: (s.arrival_offset_s, s.session_id))
    return sessions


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
) -> WorkloadSuite:
    """Build a fixed-duration time-window suite preserving quadrant proportions and exact arrival rate."""
    eff_qps = max(float(target_qps), 1e-4)
    eff_dur = max(0.0, float(arrival_duration_s))
    eff_warmup = max(0.0, float(warmup_s))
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

    raw_target_n = max(int(min_sessions), int(round(eff_qps * eff_dur)))
    capped_by_max = False
    target_n = raw_target_n
    if max_sessions is not None:
        max_cap = max(1, int(max_sessions))
        if max_cap < target_n:
            target_n = max_cap
            capped_by_max = True

    if target_n >= 2:
        target_span = (float(target_n) / eff_qps) if capped_by_max else max(eff_dur, float(target_n) / eff_qps)
    else:
        target_span = 0.0

    if cooldown_s is None and steady_s is None:
        eff_cooldown = 30.0 if target_span > eff_warmup + 30.0 else 0.0
    if target_span > eff_warmup + eff_cooldown + 1.0:
        eff_steady = max(1.0, target_span - eff_warmup - eff_cooldown)
        phase_spans: tuple[float, ...] | None = (eff_warmup, eff_steady, eff_cooldown)
    else:
        eff_steady = req_steady if steady_s is not None else max(1.0, target_span - eff_warmup - eff_cooldown)
        phase_spans = None

    if not base_suite.sessions or target_n <= 0:
        return WorkloadSuite(
            name=base_suite.name,
            trace_source=base_suite.trace_source,
            base_qps=eff_qps,
            sessions=[],
            schema="morphserve.interleaved_bench.v2",
            warmup_s=eff_warmup,
            steady_s=round(eff_steady, 3),
            cooldown_s=round(eff_cooldown, 3),
            arrival_duration_s=round(target_span, 3) if target_span > 0.0 else float(arrival_duration_s),
            phase_schedule=[dict(p) for p in base_suite.phase_schedule],
        )

    by_quad: dict[str, list[InterleavedSession]] = {}
    for s in base_suite.sessions:
        by_quad.setdefault(s.quadrant, []).append(s)

    quads = list(by_quad.keys())
    counts = hamilton_apportion(target_n, {q: float(len(by_quad[q])) for q in quads})

    # Smooth proportional interleaving across quadrants keeps quadrant mix stationary across time windows.
    active_quads = [q for q in quads if counts[q] > 0]
    emitted = {q: 0 for q in active_quads}
    used_ids: set[str] = set()
    expanded: list[InterleavedSession] = []

    for _ in range(target_n):
        best_q = min(
            (q for q in active_quads if emitted[q] < counts[q]),
            key=lambda q: ((emitted[q] + 0.5) / float(counts[q]), active_quads.index(q)),
        )
        pos = emitted[best_q]
        emitted[best_q] = pos + 1
        pool = by_quad[best_q]
        tmpl = pool[pos % len(pool)]
        rep = pos // len(pool)

        cand_id = tmpl.session_id if (rep == 0 and tmpl.session_id not in used_ids) else f"{tmpl.session_id}__w{rep}"
        if cand_id in used_ids:
            suffix = 1
            while f"{cand_id}_{suffix}" in used_ids:
                suffix += 1
            cand_id = f"{cand_id}_{suffix}"
        used_ids.add(cand_id)

        cloned = deepcopy(tmpl)
        cloned.session_id = cand_id
        cloned.arrival_offset_s = 0.0
        expanded.append(cloned)

    if burstgpt_deltas and gentd26_deltas:
        assign_dual_trace_arrivals(
            expanded,
            burstgpt_deltas,
            gentd26_deltas,
            target_qps=eff_qps,
            target_span_s=target_span,
            phase_spans=phase_spans,
        )
    else:
        step = (target_span / float(len(expanded) - 1)) if len(expanded) > 1 else 0.0
        for idx_s, s_item in enumerate(expanded):
            s_item.arrival_offset_s = round(idx_s * step, 4)

    return WorkloadSuite(
        name=base_suite.name,
        trace_source=base_suite.trace_source,
        base_qps=eff_qps,
        sessions=expanded,
        schema="morphserve.interleaved_bench.v2",
        warmup_s=eff_warmup,
        steady_s=round(eff_steady, 3),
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
    "hamilton_apportion",
    "scale_arrivals_to_qps",
]
