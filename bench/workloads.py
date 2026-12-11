"""Interleaved-Bench v2 workloads, InternVL-U suite, Hamilton apportionment, trace/Gamma schedules & think-time."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from crossfade.protocol import SessionSpec, TurnSpec

POST_DIT_INSPECT_PROMPT = (
    "Inspect the generated image carefully: verify object placement, lighting, and suggest one concrete refinement."
)
REFINEMENT_TEMPLATES = (
    "Add soft natural warm lighting while preserving the main subject and object placement.",
    "Enhance background depth and subtle realistic reflections without altering the foreground composition.",
    "Adjust the scene illumination toward golden hour while keeping fine textures sharp.",
    "Refine color harmony and subtle shadows to make the edited elements blend seamlessly.",
    "Increase foreground detail clarity and balance ambient contrast across the entire frame.",
)
_INTERNVLU_PROMPTS = (
    "A cinematic minimalist Japanese tea room overlooking a snowy bamboo garden at dusk.",
    "Macro photograph of a mechanical watch movement with sapphire gears on dark slate.",
    "Watercolor architectural sketch of a coastal lighthouse under dramatic cumulus clouds.",
    "Studio product shot of a ceramic pour-over coffee dripper beside roasted beans.",
)


@dataclass
class WorkloadSuite:
    """Serializable multimodal session suite consumed by evaluation runners."""

    name: str
    trace_source: str
    base_qps: float
    sessions: list[SessionSpec]
    schema: str = "crossfade.interleaved_bench.v2"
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
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkloadSuite":
        sessions: list[SessionSpec] = []
        for row in data.get("sessions", ()):
            turns = tuple(
                TurnSpec(
                    turn_idx=int(t.get("turn_idx", i)),
                    modality_plan=str(t["modality_plan"]),
                    prompt=str(t.get("prompt", "")),
                    image_paths=tuple(str(p) for p in (t.get("image_paths") or ())),
                    height=int(t.get("height", 512)),
                    width=int(t.get("width", 512)),
                    dit_steps=int(t.get("dit_steps", 20)),
                    max_ar_tokens=int(t.get("max_ar_tokens", 48)),
                    expected_answer=str(t.get("expected_answer", "")),
                    geneval_meta=dict(t.get("geneval_meta") or {}),
                    use_prev_image=bool(t.get("use_prev_image", False)),
                )
                for i, t in enumerate(row.get("turns", ()))
            )
            sessions.append(
                SessionSpec(
                    session_id=str(row["session_id"]),
                    quadrant=str(row["quadrant"]),
                    source_dataset=str(row.get("source_dataset", "interleaved_bench")),
                    arrival_offset_s=float(row.get("arrival_offset_s", 0.0)),
                    turns=turns,
                    phase_label=str(row.get("phase_label", "")),
                )
            )
        return cls(
            name=str(data["name"]),
            trace_source=str(data.get("trace_source", "burstgpt+gentd26")),
            base_qps=float(data.get("base_qps", 1.0)),
            sessions=sessions,
            schema=str(data.get("schema", "crossfade.interleaved_bench.v2")),
            warmup_s=float(data.get("warmup_s", 60.0)),
            steady_s=float(data.get("steady_s", 150.0)),
            cooldown_s=float(data.get("cooldown_s", 30.0)),
            arrival_duration_s=float(data.get("arrival_duration_s", 240.0)),
            phase_schedule=[dict(p) for p in (data.get("phase_schedule") or ())],
        )

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "WorkloadSuite":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def deterministic_think_s(
    session_id: str,
    turn_idx: int,
    lo_s: float = 2.0,
    hi_s: float = 25.0,
    *,
    dist: str = "lognormal",
    median_s: float = 6.0,
    sigma: float = 0.75,
) -> float:
    """Deterministic inter-turn human think time (lognormal / uniform / constant)."""
    eff_lo = max(0.0, float(lo_s))
    eff_hi = max(eff_lo, float(hi_s))
    if eff_hi <= eff_lo:
        return eff_lo
    if dist == "constant":
        return max(eff_lo, min(eff_hi, max(0.0, float(median_s))))
    key = f"{session_id}:{int(turn_idx)}"
    if dist == "uniform":
        h = int.from_bytes(hashlib.md5(key.encode("utf-8")).digest()[:4], "little")
        return eff_lo + (float(h % 10000) / 10000.0) * (eff_hi - eff_lo)
    h1 = int.from_bytes(hashlib.md5(f"{key}:a".encode("utf-8")).digest()[:4], "little")
    h2 = int.from_bytes(hashlib.md5(f"{key}:b".encode("utf-8")).digest()[:4], "little")
    u1 = max(1e-6, min(1.0 - 1e-6, float(h1) / 4294967296.0))
    u2 = max(1e-6, min(1.0 - 1e-6, float(h2) / 4294967296.0))
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    val = max(1e-6, float(median_s)) * math.exp(max(0.0, float(sigma)) * z)
    return max(eff_lo, min(eff_hi, val))


def hamilton_apportion(
    total: int, weights: Mapping[str, float], *, caps: Mapping[str, int] | None = None
) -> dict[str, int]:
    """Apportion `total` integer slots across `weights` via largest-remainder (Hamilton) method."""
    keys = list(weights.keys())
    if int(total) < 0:
        raise ValueError(f"total must be >= 0, got {total}")
    if not keys:
        return {}
    n_total = int(total)
    pos_w = {k: max(0.0, float(weights[k])) for k in keys}
    w_sum = sum(pos_w.values())
    if n_total == 0 or w_sum <= 0.0:
        return {k: 0 for k in keys}

    exact = {k: n_total * (pos_w[k] / w_sum) for k in keys}
    counts = {
        k: min(max(0, int(caps[k])), int(math.floor(exact[k]))) if (caps and k in caps) else int(math.floor(exact[k]))
        for k in keys
    }
    rem = n_total - sum(counts.values())
    if rem > 0:
        order = sorted(range(len(keys)), key=lambda i: (-(exact[keys[i]] - math.floor(exact[keys[i]])), i))
        for idx in order:
            if rem <= 0:
                break
            k = keys[idx]
            cap = max(0, int(caps[k])) if (caps and k in caps) else n_total
            if counts[k] < cap:
                counts[k] += 1
                rem -= 1
    return counts


def _normalize_deltas(deltas: Sequence[float]) -> list[float]:
    pos = [max(0.0, float(d)) for d in deltas]
    if not pos or sum(pos) <= 0.0:
        return [1.0] * max(1, len(pos))
    mean = sum(pos) / float(len(pos))
    return [d / mean for d in pos]


def load_burstgpt_interarrivals(csv_path: Path, max_events: int = 2000) -> list[float]:
    ts: list[float] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            if (raw := row.get("Timestamp")) is None:
                continue
            try:
                ts.append(float(raw))
            except ValueError:
                continue
            if len(ts) >= max_events + 1:
                break
    return _normalize_deltas([max(0.0, ts[i] - ts[i - 1]) for i in range(1, len(ts))]) if len(ts) >= 2 else [1.0]


def load_gentd26_interarrivals(csv_path: Path, max_events: int = 2000) -> list[float]:
    ts: list[float] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("predict_status") not in (None, "", "SUCCEED") or not (raw := row.get("gmt_create")):
                continue
            try:
                ts.append(datetime.strptime(raw.strip(), "%Y-%m-%d %H:%M:%S").timestamp())
            except ValueError:
                continue
            if len(ts) >= max_events + 1:
                break
    return _normalize_deltas([max(0.0, ts[i] - ts[i - 1]) for i in range(1, len(ts))]) if len(ts) >= 2 else [1.0]


def load_traces(bench_root: Path | None) -> tuple[list[float] | None, list[float] | None]:
    """Load `(burstgpt_deltas, gentd26_deltas)` from `bench_root[/sources]` if present."""
    if bench_root is None:
        return None, None
    for sub in (bench_root / "sources", bench_root):
        bg, gt = sub / "burstgpt_1_sample.csv", sub / "gentd26_lora_request_trace.csv"
        if bg.is_file() and gt.is_file():
            return load_burstgpt_interarrivals(bg), load_gentd26_interarrivals(gt)
    return None, None


def compute_arrival_cv(offsets: Sequence[float]) -> float:
    """Empirical coefficient of variation (sample std / mean) of sorted inter-arrival gaps."""
    if len(offsets) < 3:
        return 0.0
    ordered = sorted(float(x) for x in offsets)
    gaps = [max(0.0, ordered[i] - ordered[i - 1]) for i in range(1, len(ordered))]
    if len(gaps) < 2:
        return 0.0
    mean_g = sum(gaps) / float(len(gaps))
    if mean_g <= 1e-12:
        return 0.0
    var = sum((g - mean_g) ** 2 for g in gaps) / float(len(gaps) - 1)
    return math.sqrt(max(0.0, var)) / mean_g


def generate_gamma_arrivals(
    target_qps: float,
    count: int,
    cv: float,
    *,
    seed: int = 2026,
    target_span_s: float | None = None,
) -> list[float]:
    """Generate CV-exact Gamma(alpha=1/cv^2, beta=cv^2/qps) arrival offsets."""
    n = int(count)
    if n <= 0:
        return []
    if n == 1:
        return [0.0]
    eff_qps = max(float(target_qps), 1e-6)
    eff_cv = float(cv)
    if not math.isfinite(eff_cv) or eff_cv < 0.0:
        raise ValueError(f"cv must be finite and >= 0, got {cv!r}")
    if target_span_s is not None and float(target_span_s) <= 0.0:
        return [0.0] * n
    eff_span = float(target_span_s) if target_span_s is not None else (float(n - 1) / eff_qps)
    if eff_cv <= 0.0:
        step = eff_span / float(n - 1)
        return [0.0] + [round(i * step, 6) for i in range(1, n - 1)] + [round(eff_span, 6)]

    rng = random.Random(int(seed))
    cv2 = eff_cv * eff_cv
    gaps = [max(0.0, rng.gammavariate(1.0 / cv2, cv2 / eff_qps)) for _ in range(n - 1)]
    raw_sum = sum(gaps)
    scale = (eff_span / raw_sum) if (target_span_s is not None and raw_sum > 1e-12) else 1.0
    acc, offsets = 0.0, [0.0]
    for g in gaps:
        acc += g * scale
        offsets.append(round(min(acc, eff_span) if target_span_s is not None else acc, 6))
    if target_span_s is not None:
        offsets[-1] = round(eff_span, 6)
    return offsets


def _sample_empirical_gaps(raw_deltas: Sequence[float], count: int, rng: random.Random) -> list[float]:
    if count <= 0:
        return []
    ordered = sorted(max(0.0, float(d)) for d in raw_deltas)
    m = len(ordered)
    if m == 0:
        return [1.0] * count
    if m >= 200:
        cap = ordered[min(m - 1, int(0.998 * (m - 1)))]
        ordered = [min(d, cap) for d in ordered]
    out = [
        sum(ordered[int(i * m / count) : max(int(i * m / count) + 1, int((i + 1) * m / count))])
        / float(max(1, int((i + 1) * m / count) - int(i * m / count)))
        for i in range(count)
    ]
    rng.shuffle(out)
    return out


def scale_arrivals_to_qps(
    norm_deltas: Sequence[float],
    target_qps: float,
    count: int,
    *,
    target_span_s: float | None = None,
    seed: int | None = None,
) -> list[float]:
    """Scale empirical inter-arrival deltas by a CV-invariant constant into `[0, target_span_s]`."""
    n = int(count)
    if n <= 0:
        return []
    if n == 1:
        return [0.0]
    eff_span = max(0.0, float(target_span_s)) if target_span_s is not None else (float(n - 1) / max(float(target_qps), 1e-6))
    if eff_span <= 0.0:
        return [0.0] * n
    raw = [max(0.0, float(d)) for d in norm_deltas] if norm_deltas else [1.0]
    gaps = (
        _sample_empirical_gaps(raw, n - 1, random.Random(int(seed)))
        if (seed is not None and len(raw) >= 20)
        else [raw[i % len(raw)] for i in range(n - 1)]
    )
    s_gaps = sum(gaps)
    if s_gaps <= 1e-12:
        step = eff_span / float(n - 1)
        return [0.0] + [round(i * step, 4) for i in range(1, n - 1)] + [round(eff_span, 4)]
    sc, acc, out = eff_span / s_gaps, 0.0, [0.0]
    for g in gaps:
        acc += g * sc
        out.append(round(min(acc, eff_span), 4))
    out[-1] = round(eff_span, 4)
    return out


def _is_ar_initiating(session: SessionSpec) -> bool:
    if session.turns:
        return session.turns[0].modality_plan in ("ar_only", "cot_then_dit")
    return session.quadrant in ("multi_image_vqa", "visual_cot", "visual_cot_highres", "interleaved_co_creation")


def build_time_window_suite(
    base_suite: WorkloadSuite,
    target_qps: float,
    burstgpt_deltas: Sequence[float] | None = None,
    gentd26_deltas: Sequence[float] | None = None,
    *,
    arrival_duration_s: float = 240.0,
    min_sessions: int = 40,
    warmup_s: float = 60.0,
    steady_s: float | None = None,
    cooldown_s: float | None = None,
    arrival_pattern: str = "dual_trace",
    arrival_cv: float = 1.0,
    arrival_seed: int = 2026,
) -> WorkloadSuite:
    """Build a fixed-duration time-window suite preserving quadrant proportions and target QPS."""
    eff_qps = max(float(target_qps), 1e-4)
    eff_dur = max(0.0, float(arrival_duration_s))
    eff_warmup = max(0.0, float(warmup_s))
    eff_cooldown = (
        max(0.0, float(cooldown_s))
        if cooldown_s is not None
        else (max(0.0, eff_dur - eff_warmup - float(steady_s)) if steady_s is not None else (30.0 if eff_dur > eff_warmup + 30.0 else 0.0))
    )
    target_n = max(int(min_sessions), int(round(eff_qps * eff_dur)))
    target_span = max(eff_dur, float(target_n) / eff_qps) if target_n >= 2 else 0.0
    eff_steady = float(steady_s) if steady_s is not None else max(1.0, target_span - eff_warmup - eff_cooldown)

    expanded: list[SessionSpec] = []
    if base_suite.sessions and target_n > 0:
        by_quad: dict[str, list[SessionSpec]] = defaultdict(list)
        for s in base_suite.sessions:
            by_quad[s.quadrant].append(s)
        quads = sorted(by_quad.keys())
        counts = hamilton_apportion(target_n, {q: float(len(by_quad[q])) for q in quads})
        emitted = {q: 0 for q in quads}
        for _ in range(target_n):
            active = [q for q in quads if emitted[q] < counts[q]]
            best_q = min(active, key=lambda q: ((emitted[q] + 0.5) / float(counts[q]), quads.index(q)))
            pos = emitted[best_q]
            emitted[best_q] = pos + 1
            pool = by_quad[best_q]
            tmpl, rep = pool[pos % len(pool)], pos // len(pool)
            sid = tmpl.session_id if rep == 0 else f"{tmpl.session_id}__w{rep}"
            expanded.append(
                SessionSpec(
                    session_id=sid,
                    quadrant=tmpl.quadrant,
                    source_dataset=tmpl.source_dataset,
                    arrival_offset_s=0.0,
                    turns=deepcopy(tmpl.turns),
                    phase_label=tmpl.phase_label,
                )
            )

        if arrival_pattern == "gamma":
            offsets = generate_gamma_arrivals(eff_qps, len(expanded), arrival_cv, seed=arrival_seed, target_span_s=target_span)
        elif burstgpt_deltas and gentd26_deltas:
            ar_idx = [i for i, s in enumerate(expanded) if _is_ar_initiating(s)]
            dit_idx = [i for i, s in enumerate(expanded) if not _is_ar_initiating(s)]
            offsets = [0.0] * len(expanded)
            for idxs, deltas, s_seed in (
                (ar_idx, burstgpt_deltas, arrival_seed * 1009 + 17),
                (dit_idx, gentd26_deltas, arrival_seed * 1009 + 31),
            ):
                if not idxs:
                    continue
                sub_qps = eff_qps * (len(idxs) / float(len(expanded)))
                sub_offs = scale_arrivals_to_qps(deltas, sub_qps, len(idxs), target_span_s=target_span, seed=s_seed)
                for p, orig_i in enumerate(idxs):
                    offsets[orig_i] = sub_offs[p]
        else:
            step = target_span / float(max(1, len(expanded) - 1))
            offsets = [round(i * step, 4) for i in range(len(expanded))]

        expanded = sorted(
            [
                SessionSpec(
                    session_id=s.session_id,
                    quadrant=s.quadrant,
                    source_dataset=s.source_dataset,
                    arrival_offset_s=offsets[i],
                    turns=s.turns,
                    phase_label=s.phase_label,
                )
                for i, s in enumerate(expanded)
            ],
            key=lambda s: (s.arrival_offset_s, s.session_id),
        )

    return WorkloadSuite(
        name=base_suite.name,
        trace_source=f"gamma_cv{arrival_cv:g}" if arrival_pattern == "gamma" else base_suite.trace_source,
        base_qps=eff_qps,
        sessions=expanded,
        warmup_s=eff_warmup,
        steady_s=round(eff_steady, 3),
        cooldown_s=round(eff_cooldown, 3),
        arrival_duration_s=round(target_span, 3),
        phase_schedule=[dict(p) for p in base_suite.phase_schedule],
    )


def build_synthetic_interleaved_suite(
    num_sessions: int = 24, offered_qps: float = 1.0, *, dit_steps: int = 4, max_ar_tokens: int = 8
) -> WorkloadSuite:
    """Compact deterministic 4-quadrant interleaved suite for fast tests and synthetic benchmarks."""
    sessions: list[SessionSpec] = []
    dt = 1.0 / max(0.05, float(offered_qps))
    for i in range(max(1, int(num_sessions))):
        off = round(i * dt, 4)
        q = i % 4
        if q == 0:
            turns = (
                TurnSpec(0, "ar_only", "plan scene framing", max_ar_tokens=max_ar_tokens),
                TurnSpec(1, "dit_t2i", "coastal lighthouse at dusk", height=512, width=512, dit_steps=dit_steps),
                TurnSpec(2, "ar_only", POST_DIT_INSPECT_PROMPT, max_ar_tokens=max_ar_tokens, use_prev_image=True),
            )
            quad = "interleaved_co_creation"
        elif q == 1:
            turns = (
                TurnSpec(0, "dit_t2i", "ceramic tea cup on wooden table", height=512, width=512, dit_steps=dit_steps),
                TurnSpec(1, "dit_edit", REFINEMENT_TEMPLATES[i % len(REFINEMENT_TEMPLATES)], height=512, width=512, dit_steps=dit_steps, use_prev_image=True),
            )
            quad = "multiturn_edit"
        elif q == 2:
            turns = (
                TurnSpec(0, "ar_only", "describe visual details in image 1", max_ar_tokens=max_ar_tokens),
                TurnSpec(1, "ar_only", "compare lighting with image 2", max_ar_tokens=max_ar_tokens),
            )
            quad = "multi_image_vqa"
        else:
            turns = (
                TurnSpec(0, "cot_then_dit", "detailed architectural blueprint", height=1024, width=1024, dit_steps=dit_steps, max_ar_tokens=max_ar_tokens),
            )
            quad = "visual_cot_highres"
        sessions.append(SessionSpec(f"syn_{i:03d}", quad, "synthetic", off, turns))
    span = round(sessions[-1].arrival_offset_s, 3) if sessions else 0.0
    return WorkloadSuite(
        name=f"synthetic_n{len(sessions)}",
        trace_source="synthetic_uniform",
        base_qps=offered_qps,
        sessions=sessions,
        warmup_s=round(span * 0.15, 3),
        steady_s=round(span * 0.70, 3),
        cooldown_s=round(span * 0.15, 3),
        arrival_duration_s=span,
    )


def build_internvlu_suite(num_sessions: int = 48, offered_qps: float = 1.6, highres_size: int = 1024) -> WorkloadSuite:
    """Build 2-4 turn interleaved `InternVL-U` (`bridge_mllm_dit`) workload suite."""
    sessions: list[SessionSpec] = []
    dt = 1.0 / max(0.1, float(offered_qps))
    t_off = 0.0
    for i in range(max(1, int(num_sessions))):
        if i > 0:
            t_off += dt * (0.25 if (i % 4 != 0) else 2.95)
        res = int(highres_size) if (i % 4 == 1) else 512
        prompt = _INTERNVLU_PROMPTS[i % len(_INTERNVLU_PROMPTS)]
        ref = REFINEMENT_TEMPLATES[i % len(REFINEMENT_TEMPLATES)]
        slot = i % 10
        if slot in (0, 2, 5, 8):
            turns = (
                TurnSpec(0, "ar_only", f"Plan visual framing concisely: {prompt}", max_ar_tokens=48),
                TurnSpec(1, "dit_t2i", prompt, height=res, width=res, dit_steps=16),
                TurnSpec(2, "ar_only", POST_DIT_INSPECT_PROMPT, max_ar_tokens=48, use_prev_image=True),
            )
            quad = "interleaved_co_creation"
        elif slot in (1, 4, 7):
            turns = (
                TurnSpec(0, "dit_t2i", prompt, height=res, width=res, dit_steps=16),
                TurnSpec(1, "ar_only", POST_DIT_INSPECT_PROMPT, max_ar_tokens=48, use_prev_image=True),
                TurnSpec(2, "dit_edit", ref, height=res, width=res, dit_steps=16, use_prev_image=True),
                TurnSpec(3, "ar_only", "Verify the requested refinement concisely.", max_ar_tokens=48, use_prev_image=True),
            )
            quad = "multiturn_edit"
        else:
            turns = (
                TurnSpec(0, "ar_only", "Compare compact bridge conditioning vs tight MoT KV shipping.", max_ar_tokens=48),
                TurnSpec(1, "ar_only", "Explain how sub-step preemption protects interactive AR TPOT.", max_ar_tokens=48),
            )
            quad = "multi_image_vqa"
        sessions.append(SessionSpec(f"ivlu_{i:03d}", quad, "internvlu_multiturn", round(t_off, 3), turns))
    span = round(sessions[-1].arrival_offset_s, 3) if sessions else 0.0
    w_s = round(min(20.0, span * 0.2), 3)
    return WorkloadSuite(
        name=f"internvlu_n{len(sessions)}_h{highres_size}",
        trace_source="burst_clustered_v2",
        base_qps=offered_qps,
        sessions=sessions,
        warmup_s=w_s,
        steady_s=round(max(0.0, span - w_s), 3),
        cooldown_s=0.0,
        arrival_duration_s=span,
    )
