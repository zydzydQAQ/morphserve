"""Bench-only CUDA-Graph CFG-branch feasibility & preemption probe driver.

Relocated out of `morphserve.worker` so runtime interception stays consolidated in
`BagelExecutionInterceptor.cfg_branch_preempt_scope(...)` and `split_merged_naive_cache(...)`.
Has zero top-level `torch` imports so analytical feasibility helpers remain lightweight on CPU hosts.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import math
import time
from types import SimpleNamespace
from typing import Any, Callable, Sequence

from morphserve.worker.bagel_interceptor import (
    DEFAULT_CFG_BRANCH_NAMES,
    BagelExecutionInterceptor,
    QuantumBoundaryInfo,
    split_merged_naive_cache,
)

DEFAULT_NUM_LAYERS = 28
DEFAULT_NUM_CFG_BRANCHES = 3


def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    pos = (max(0.0, min(100.0, float(q))) / 100.0) * float(len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - float(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


def summarize_samples_ms(values: Sequence[float]) -> dict[str, Any]:
    """Compute mean/P50/P95/P99/max/std/CV(%) for millisecond timing samples."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {
            "num_samples": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "std_ms": 0.0,
            "cv_pct": 0.0,
        }
    mean_v = sum(vals) / float(n)
    if n >= 2:
        var_v = sum((x - mean_v) ** 2 for x in vals) / float(n - 1)
        std_v = math.sqrt(max(0.0, var_v))
    else:
        std_v = 0.0
    cv_pct = (100.0 * std_v / mean_v) if mean_v > 1e-12 else 0.0
    return {
        "num_samples": n,
        "mean_ms": round(mean_v, 3),
        "p50_ms": round(_pct(vals, 50.0), 3),
        "p95_ms": round(_pct(vals, 95.0), 3),
        "p99_ms": round(_pct(vals, 99.0), 3),
        "min_ms": round(min(vals), 3),
        "max_ms": round(max(vals), 3),
        "std_ms": round(std_v, 3),
        "cv_pct": round(cv_pct, 2),
    }


# ==================== Analytical Eq. (1) / Eq. (3) / Eq. (4) Feasibility ====================


@dataclass(frozen=True)
class GranularityFeasibility:
    """Analytical preemption feasibility for one atomic quantum granularity under a target SLA."""

    granularity: str
    regime_name: str
    batch_width: int
    d_ar_ms: float
    t_ar_ms: float
    t_quantum_ms: float
    t_grd_ms: float
    quantums_per_step: int
    budget_ms: float
    raw_k_float: float
    raw_k_floor: int
    feasible: bool
    k_clamped: int
    predicted_worst_case_tpot_ms: float
    predicted_meets_slo: bool
    coalesce_window_ms: float
    shortfall_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_granularity_feasibility(
    *,
    granularity: str,
    regime_name: str,
    d_ar_ms: float,
    t_ar_ms: float,
    t_quantum_ms: float,
    t_grd_ms: float,
    quantums_per_step: int,
    batch_width: int = 1,
) -> GranularityFeasibility:
    """Evaluate MorphServe Eq. (1)/(3) `k = floor((D_ar - t_ar(B) - t_grd) / t_quantum)`."""
    d_ar = float(d_ar_ms)
    t_ar = float(t_ar_ms)
    t_q = float(t_quantum_ms)
    t_grd = max(0.0, float(t_grd_ms))
    n_q = max(1, int(quantums_per_step))
    if d_ar <= 0.0 or t_ar <= 0.0 or t_q <= 0.0:
        raise ValueError("d_ar_ms, t_ar_ms, and t_quantum_ms must be strictly positive")

    budget = d_ar - t_ar - t_grd
    raw_k = budget / t_q
    raw_k_floor = int(math.floor(raw_k))
    feasible = bool(budget >= t_q and raw_k_floor >= 1)
    k_clamped = max(1, min(n_q, raw_k_floor))
    pred_wc = float(k_clamped) * t_q + t_ar + t_grd
    meets = bool(feasible and pred_wc <= d_ar + 1e-9)
    w_coal = t_ar + float(k_clamped) * t_q + t_grd
    shortfall = max(0.0, t_q - budget)
    return GranularityFeasibility(
        granularity=str(granularity),
        regime_name=str(regime_name),
        batch_width=int(batch_width),
        d_ar_ms=round(d_ar, 3),
        t_ar_ms=round(t_ar, 3),
        t_quantum_ms=round(t_q, 3),
        t_grd_ms=round(t_grd, 3),
        quantums_per_step=n_q,
        budget_ms=round(budget, 3),
        raw_k_float=round(raw_k, 4),
        raw_k_floor=raw_k_floor,
        feasible=feasible,
        k_clamped=k_clamped,
        predicted_worst_case_tpot_ms=round(pred_wc, 3),
        predicted_meets_slo=meets,
        coalesce_window_ms=round(w_coal, 3),
        shortfall_ms=round(shortfall, 3),
    )


def evaluate_cfg_branch_feasibility_matrix(
    *,
    t0_cg_b1_ms: float,
    t0_cg_b2_ms: float,
    t_grouped_layer_ms: float,
    t_cfg_branch_ms: float,
    t_sublayer_max_ms: float,
    interactive_sla_ms: float = 50.0,
    guard_ms: float = 2.0,
    num_layers: int = DEFAULT_NUM_LAYERS,
    num_branches: int = DEFAULT_NUM_CFG_BRANCHES,
) -> dict[str, Any]:
    """Compare analytical feasibility across grouped-layer, per-CFG-branch, and Attn/MLP sub-layer quantums."""
    d_2x = 2.0 * float(t0_cg_b1_ms)
    granularities = (
        ("grouped_layer", float(t_grouped_layer_ms), int(num_layers)),
        ("cfg_branch", float(t_cfg_branch_ms), int(num_layers) * int(num_branches)),
        ("cfg_branch_sublayer", float(t_sublayer_max_ms), int(num_layers) * int(num_branches) * 2),
    )
    regimes = (
        ("interactive_sla_50ms_b1", float(interactive_sla_ms), float(t0_cg_b1_ms), float(guard_ms), 1),
        ("interactive_sla_50ms_b2", float(interactive_sla_ms), float(t0_cg_b2_ms), float(guard_ms), 2),
        ("strict_2x_cg_b1", d_2x, float(t0_cg_b1_ms), float(guard_ms), 1),
        ("strict_2x_cg_b2", d_2x, float(t0_cg_b2_ms), float(guard_ms), 2),
        ("strict_2x_cg_b1_zero_guard", d_2x, float(t0_cg_b1_ms), 0.0, 1),
    )
    matrix: dict[str, dict[str, Any]] = {}
    for g_name, t_q, n_q in granularities:
        g_rows: dict[str, Any] = {}
        for r_name, d_ar, t_ar, grd, bw in regimes:
            g_rows[r_name] = evaluate_granularity_feasibility(
                granularity=g_name,
                regime_name=r_name,
                d_ar_ms=d_ar,
                t_ar_ms=t_ar,
                t_quantum_ms=t_q,
                t_grd_ms=grd,
                quantums_per_step=n_q,
                batch_width=bw,
            ).to_dict()
        matrix[g_name] = g_rows

    def _recommend(regime_key: str) -> str:
        for g_name, _, _ in granularities:
            if matrix[g_name][regime_key]["feasible"]:
                k_val = int(matrix[g_name][regime_key]["k_clamped"])
                return f"{g_name}(k={k_val})"
        return "disaggregated_or_intra_op_preemption"

    return {
        "d_2x_cg_ms": round(d_2x, 3),
        "interactive_sla_ms": round(float(interactive_sla_ms), 3),
        "guard_ms": round(float(guard_ms), 3),
        "by_granularity": matrix,
        "recommended_for_interactive_50ms_b1": _recommend("interactive_sla_50ms_b1"),
        "recommended_for_interactive_50ms_b2": _recommend("interactive_sla_50ms_b2"),
        "recommended_for_strict_2x_cg_b1": _recommend("strict_2x_cg_b1"),
        "recommended_for_strict_2x_cg_b2": _recommend("strict_2x_cg_b2"),
        "recommended_for_strict_2x_cg_b1_zero_guard": _recommend("strict_2x_cg_b1_zero_guard"),
    }


@contextmanager
def hook_bagel_cfg_branch_preemption(
    lm_model: Any,
    on_quantum_complete: Callable[[QuantumBoundaryInfo], None] | None = None,
    *,
    granularity: str = "cfg_branch",
    record_quantum_events: bool = False,
    on_step_complete: Callable[[int], None] | None = None,
):
    """Delegate CFG-branch preemption instrumentation to `BagelExecutionInterceptor.cfg_branch_preempt_scope`."""
    existing = getattr(lm_model, "_morphserve_interceptor", None)
    if isinstance(existing, BagelExecutionInterceptor):
        with existing.cfg_branch_preempt_scope(
            on_quantum_complete,
            granularity=granularity,
            record_quantum_events=record_quantum_events,
            on_step_complete=on_step_complete,
        ):
            yield
        return

    shim_pipe = SimpleNamespace(
        device=None,
        bagel=SimpleNamespace(
            language_model=SimpleNamespace(model=lm_model),
            forward=lambda *a, **kw: None,
        ),
    )
    temp_ic = BagelExecutionInterceptor(shim_pipe)
    try:
        with temp_ic.cfg_branch_preempt_scope(
            on_quantum_complete,
            granularity=granularity,
            record_quantum_events=record_quantum_events,
            on_step_complete=on_step_complete,
        ):
            yield
    finally:
        temp_ic.uninstall()


# ==================== Live CUDA-Graph Coalescing Preemption Driver ====================


@dataclass
class CgArTask:
    """Simulated interactive AR stream executed via real CUDA-Graphed BAGEL AR decode runners."""

    req_id: str
    arrival_offset_ms: float
    max_tokens: int
    tpot_slo_ms: float
    scheduled_arrival_s: float = 0.0
    arrival_time_s: float = 0.0
    last_step_time_s: float = 0.0
    tokens_emitted: int = 0
    finished: bool = False
    token_timestamps_s: list[float] = field(default_factory=list)
    token_is_mid_dit: list[bool] = field(default_factory=list)
    batch_widths_used: list[int] = field(default_factory=list)

    def next_deadline_s(self) -> float:
        base = self.last_step_time_s if self.last_step_time_s > 0.0 else self.arrival_time_s
        return base + (self.tpot_slo_ms / 1000.0)

    def ttft_ms(self) -> float | None:
        if not self.token_timestamps_s:
            return None
        return max(0.0, (self.token_timestamps_s[0] - self.arrival_time_s) * 1000.0)

    def mid_dit_tpots_ms(self) -> list[float]:
        out: list[float] = []
        for i in range(1, len(self.token_timestamps_s)):
            if self.token_is_mid_dit[i]:
                out.append(max(0.0, (self.token_timestamps_s[i] - self.token_timestamps_s[i - 1]) * 1000.0))
        return out

    def all_tpots_ms(self) -> list[float]:
        return [
            max(0.0, (self.token_timestamps_s[i] - self.token_timestamps_s[i - 1]) * 1000.0)
            for i in range(1, len(self.token_timestamps_s))
        ]


class CgPreemptionDriver:
    """EDF + Eq. (1)/Eq. (4) Coalescing Preemption Driver backed by real B=1 & B=2 CUDA Graphs."""

    def __init__(
        self,
        *,
        policy_name: str,
        granularity: str,
        step_mode: str,  # "edf" | "step_1tok" | "step_wt"
        ar_b1_runner: Any,
        ar_b2_runner: Any | None,
        device: Any,
        target_slo_ms: float,
        d_2x_cg_ms: float,
        interactive_sla_ms: float,
        guard_ms: float,
        quantum_est_ms: dict[str, float],
        t_ar_b1_ms: float,
        t_ar_b2_ms: float,
        scenario: str,  # "1ar" | "2ar_antiphase"
        ar_tokens_per_req: int,
        num_denoise_steps: int,
        max_waves: int = 2,
        first_arrival_offset_ms: float = 45.0,
        antiphase_offset_ms: float | None = None,
        wave_gap_ms: float = 40.0,
        enable_coalescing: bool = True,
    ) -> None:
        self.policy_name = str(policy_name)
        self.granularity = str(granularity)
        self.step_mode = str(step_mode)
        self.ar_b1_runner = ar_b1_runner
        self.ar_b2_runner = ar_b2_runner
        self.device = device
        self.target_slo_ms = float(target_slo_ms)
        self.d_2x_cg_ms = float(d_2x_cg_ms)
        self.interactive_sla_ms = float(interactive_sla_ms)
        self.guard_ms = max(0.0, float(guard_ms))
        self.quantum_est_ms = {str(k): float(v) for k, v in quantum_est_ms.items()}
        self.ema_ar_b1_ms = float(t_ar_b1_ms)
        self.ema_ar_b2_ms = float(t_ar_b2_ms)
        self.init_t_ar_b1_ms = float(t_ar_b1_ms)
        self.init_t_ar_b2_ms = float(t_ar_b2_ms)
        self.scenario = str(scenario)
        self.ar_tokens_per_req = max(2, int(ar_tokens_per_req))
        self.num_denoise_steps = max(1, int(num_denoise_steps))
        self.max_waves = max(1, int(max_waves))
        self.first_arrival_offset_ms = float(first_arrival_offset_ms)
        self.antiphase_offset_ms = (
            float(antiphase_offset_ms) if antiphase_offset_ms is not None else (3.5 * float(target_slo_ms))
        )
        self.wave_gap_ms = float(wave_gap_ms)
        self.enable_coalescing = bool(enable_coalescing and ar_b2_runner is not None)

        self._run_start_s: float = 0.0
        self._dit_end_s: float = 0.0
        self._drain_end_s: float = 0.0
        self._last_sync_s: float = 0.0
        self._queued_gpu_ms: float = 0.0
        self._in_dit: bool = False
        self._waves_spawned: int = 0
        self._wave_tasks: list[CgArTask] = []
        self._pending: list[CgArTask] = []
        self._active: list[CgArTask] = []
        self._completed: list[CgArTask] = []

        self.yield_count: int = 0
        self.b1_yields: int = 0
        self.b2_coalesced_yields: int = 0
        self.ar_steps_total: int = 0
        self.ar_gpu_ms_b1: list[float] = []
        self.ar_gpu_ms_b2: list[float] = []
        self.step_boundary_timestamps_s: list[float] = []

        import torch

        self._ev0 = torch.cuda.Event(enable_timing=True)
        self._ev1 = torch.cuda.Event(enable_timing=True)

    def _spawn_wave(self, base_offset_ms: float) -> None:
        w = self._waves_spawned
        self._waves_spawned += 1
        t0_s = self._run_start_s + (base_offset_ms / 1000.0)
        tasks: list[CgArTask] = []
        t1 = CgArTask(
            req_id=f"w{w}_ar1",
            arrival_offset_ms=base_offset_ms,
            max_tokens=self.ar_tokens_per_req,
            tpot_slo_ms=self.target_slo_ms,
            scheduled_arrival_s=t0_s,
        )
        tasks.append(t1)
        if self.scenario == "2ar_antiphase":
            off2 = base_offset_ms + self.antiphase_offset_ms
            t2 = CgArTask(
                req_id=f"w{w}_ar2",
                arrival_offset_ms=off2,
                max_tokens=self.ar_tokens_per_req,
                tpot_slo_ms=self.target_slo_ms,
                scheduled_arrival_s=self._run_start_s + (off2 / 1000.0),
            )
            tasks.append(t2)
        self._wave_tasks = tasks
        self._pending.extend(tasks)
        self._pending.sort(key=lambda t: t.scheduled_arrival_s)

    def begin_run(self) -> None:
        import torch

        torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self._run_start_s = now
        self._last_sync_s = now
        self._queued_gpu_ms = 0.0
        self._in_dit = True
        self.step_boundary_timestamps_s = [now]
        self._spawn_wave(self.first_arrival_offset_ms)

    def _sync_stream(self) -> float:
        import torch

        torch.cuda.current_stream(self.device).synchronize()
        now = time.perf_counter()
        self._last_sync_s = now
        self._queued_gpu_ms = 0.0
        return now

    def _admit_due(self, now_s: float) -> int:
        admitted = 0
        while self._pending and self._pending[0].scheduled_arrival_s <= now_s:
            tk = self._pending.pop(0)
            tk.arrival_time_s = tk.scheduled_arrival_s
            tk.last_step_time_s = tk.scheduled_arrival_s
            self._active.append(tk)
            admitted += 1
        return admitted

    def _maybe_schedule_next_wave(self, now_s: float, *, step_idx: int, layer_idx: int, num_layers: int) -> None:
        if not self._in_dit or self._waves_spawned >= self.max_waves or self._active or self._pending:
            return
        if not self._wave_tasks or not all(t.finished for t in self._wave_tasks):
            return
        is_last_step = step_idx >= (self.num_denoise_steps - 1)
        if is_last_step and layer_idx >= max(1, num_layers // 2):
            return
        next_off_ms = ((now_s - self._run_start_s) * 1000.0) + self.wave_gap_ms
        self._spawn_wave(next_off_ms)

    def _predicted_ar_ms(self, width: int) -> float:
        if width >= 2 and self.ar_b2_runner is not None:
            return self.ema_ar_b2_ms
        return self.ema_ar_b1_ms

    def _execute_cg_ar_batch(self, batch: list[CgArTask]) -> float:
        import torch

        n = len(batch)
        if n == 0:
            return 0.0
        use_b2 = bool(n >= 2 and self.ar_b2_runner is not None)
        runner = self.ar_b2_runner if use_b2 else self.ar_b1_runner
        eff_batch = batch[:2] if use_b2 else batch[:1]
        eff_w = len(eff_batch)

        with torch.autocast(device_type="cuda", enabled=False):
            self._ev0.record()
            runner.replay()
            self._ev1.record()
            self._ev1.synchronize()
        now_s = time.perf_counter()
        gpu_ms = float(self._ev0.elapsed_time(self._ev1))
        self._last_sync_s = now_s
        self._queued_gpu_ms = 0.0

        self.yield_count += 1
        self.ar_steps_total += eff_w
        if eff_w >= 2:
            self.b2_coalesced_yields += 1
            self.ar_gpu_ms_b2.append(gpu_ms)
            self.ema_ar_b2_ms = 0.65 * self.ema_ar_b2_ms + 0.35 * gpu_ms
        else:
            self.b1_yields += 1
            self.ar_gpu_ms_b1.append(gpu_ms)
            self.ema_ar_b1_ms = 0.65 * self.ema_ar_b1_ms + 0.35 * gpu_ms

        for tk in eff_batch:
            tk.tokens_emitted += 1
            tk.token_timestamps_s.append(now_s)
            tk.token_is_mid_dit.append(bool(self._in_dit))
            tk.batch_widths_used.append(eff_w)
            tk.last_step_time_s = now_s
            if tk.tokens_emitted >= tk.max_tokens:
                tk.finished = True
        return gpu_ms

    def _select_coalesced_batch(self, now_s: float, next_q_ms: float) -> list[CgArTask]:
        if not self._active:
            return []
        ordered = sorted(self._active, key=lambda t: t.next_deadline_s())
        leader = ordered[0]
        if len(ordered) == 1 or not self.enable_coalescing:
            return [leader]

        follower = ordered[1]
        leader_slack_ms = (leader.next_deadline_s() - now_s) * 1000.0
        follower_slack_ms = (follower.next_deadline_s() - now_s) * 1000.0
        pred_b1 = self._predicted_ar_ms(1)
        pred_b2 = self._predicted_ar_ms(2)
        leader_ok_solo = leader_slack_ms >= pred_b1
        breaks_leader = leader_ok_solo and (pred_b2 > leader_slack_ms)

        k_eff = max(
            1,
            int(math.floor(max(0.0, self.target_slo_ms - pred_b2 - self.guard_ms) / max(1e-3, next_q_ms))),
        )
        w_coal_ms = pred_b1 + float(k_eff) * next_q_ms + pred_b2 + self.guard_ms
        if (follower_slack_ms <= w_coal_ms) and (not breaks_leader):
            return [leader, follower]
        return [leader]

    def _prune_completed(self) -> None:
        still_active: list[CgArTask] = []
        for tk in self._active:
            if tk.finished:
                self._completed.append(tk)
            else:
                still_active.append(tk)
        self._active = still_active

    def _quantum_duration_est(self, block_kind: str) -> float:
        if block_kind == "step_end":
            if "attn" in self.quantum_est_ms:
                return self.quantum_est_ms["attn"] + 0.5
            if "branch_layer" in self.quantum_est_ms:
                return self.quantum_est_ms["branch_layer"] + 0.5
            return self.quantum_est_ms.get("grouped_layer", 10.0) + 0.5
        return self.quantum_est_ms.get(block_kind, next(iter(self.quantum_est_ms.values()), 10.0))

    def on_quantum_complete(self, info: QuantumBoundaryInfo) -> None:
        if self.step_mode != "edf":
            return

        q_ms = self._quantum_duration_est(info.sub_block)
        next_q_ms = self._quantum_duration_est(info.next_sub_block)
        self._queued_gpu_ms += q_ms
        est_now = max(time.perf_counter(), self._last_sync_s + (self._queued_gpu_ms / 1000.0))

        need_sync_for_arrival = bool(self._pending and self._pending[0].scheduled_arrival_s <= est_now)
        need_yield = False
        if self._active:
            eff_w = 2 if (len(self._active) >= 2 and self.enable_coalescing) else 1
            pred_ar = self._predicted_ar_ms(eff_w)
            earliest_dl = min(t.next_deadline_s() for t in self._active)
            pred_finish_ms = (est_now - earliest_dl) * 1000.0 + next_q_ms + pred_ar + self.guard_ms
            if pred_finish_ms >= 0.0:
                need_yield = True

        if not need_yield and not need_sync_for_arrival and self._pending:
            next_arr = self._pending[0].scheduled_arrival_s
            if (est_now + (next_q_ms / 1000.0)) >= next_arr and (self._queued_gpu_ms >= max(12.0, q_ms)):
                need_sync_for_arrival = True

        if not (need_yield or need_sync_for_arrival):
            return

        real_now = self._sync_stream()
        self._admit_due(real_now)
        self._maybe_schedule_next_wave(
            real_now, step_idx=info.step_idx, layer_idx=info.layer_idx, num_layers=info.num_layers
        )
        self._admit_due(real_now)

        if not self._active:
            return

        eff_w = 2 if (len(self._active) >= 2 and self.enable_coalescing) else 1
        pred_ar = self._predicted_ar_ms(eff_w)
        earliest_dl = min(t.next_deadline_s() for t in self._active)
        has_first_tok_waiting = any(t.tokens_emitted == 0 for t in self._active)
        pred_finish_ms = (real_now - earliest_dl) * 1000.0 + next_q_ms + pred_ar + self.guard_ms
        if pred_finish_ms < 0.0 and not has_first_tok_waiting:
            return

        if pred_finish_ms >= 0.0 or has_first_tok_waiting:
            batch = self._select_coalesced_batch(real_now, next_q_ms)
            served_ids = {id(tk) for tk in batch}
            self._execute_cg_ar_batch(batch)
            self._prune_completed()
            after_s = time.perf_counter()
            self._admit_due(after_s)
            self._maybe_schedule_next_wave(
                after_s, step_idx=info.step_idx, layer_idx=info.layer_idx, num_layers=info.num_layers
            )
            self._admit_due(after_s)
            unserved = [tk for tk in self._active if id(tk) not in served_ids]
            if unserved:
                eff_w2 = 2 if (len(unserved) >= 2 and self.enable_coalescing) else 1
                pred_ar2 = self._predicted_ar_ms(eff_w2)
                earliest_dl2 = min(t.next_deadline_s() for t in unserved)
                if ((after_s - earliest_dl2) * 1000.0 + next_q_ms + pred_ar2 + self.guard_ms) >= 0.0:
                    batch2 = sorted(unserved, key=lambda t: t.next_deadline_s())[: (2 if self.enable_coalescing else 1)]
                    self._execute_cg_ar_batch(batch2)
                    self._prune_completed()

    def on_step_complete(self, step_idx: int) -> None:
        if self.step_mode == "edf":
            self.step_boundary_timestamps_s.append(time.perf_counter())
            return

        real_now = self._sync_stream()
        self.step_boundary_timestamps_s.append(real_now)
        self._admit_due(real_now)
        self._maybe_schedule_next_wave(real_now, step_idx=step_idx, layer_idx=0, num_layers=1)
        self._admit_due(real_now)

        if self.step_mode == "step_1tok":
            if self._active:
                ordered = sorted(self._active, key=lambda t: t.next_deadline_s())
                batch = ordered[:2] if self.enable_coalescing else ordered[:1]
                self._execute_cg_ar_batch(batch)
                self._prune_completed()
        elif self.step_mode == "step_wt":
            while self._active:
                ordered = sorted(self._active, key=lambda t: t.next_deadline_s())
                batch = ordered[:2] if self.enable_coalescing else ordered[:1]
                self._execute_cg_ar_batch(batch)
                self._prune_completed()
                self._admit_due(time.perf_counter())
            self._maybe_schedule_next_wave(time.perf_counter(), step_idx=step_idx, layer_idx=0, num_layers=1)

    def end_dit_and_drain(self, *, drain_remaining: bool = True) -> None:
        self._dit_end_s = self._sync_stream()
        self._in_dit = False
        if not drain_remaining:
            self._drain_end_s = self._dit_end_s
            return
        self._admit_due(self._dit_end_s)
        while self._active:
            ordered = sorted(self._active, key=lambda t: t.next_deadline_s())
            batch = ordered[:2] if self.enable_coalescing else ordered[:1]
            self._execute_cg_ar_batch(batch)
            self._prune_completed()
        self._drain_end_s = time.perf_counter()

    def summarize(
        self,
        *,
        reference_solo_wall_ms: float,
        stock_solo_wall_ms: float | None = None,
    ) -> dict[str, Any]:
        all_tasks = list(self._completed) + list(self._active)
        ttfts = [t.ttft_ms() for t in all_tasks if t.ttft_ms() is not None]
        mid_tpots: list[float] = []
        all_tpots: list[float] = []
        for tk in all_tasks:
            mid_tpots.extend(tk.mid_dit_tpots_ms())
            all_tpots.extend(tk.all_tpots_ms())

        primary_tpots = mid_tpots if mid_tpots else all_tpots
        tpot_stats = summarize_samples_ms(primary_tpots)
        ttft_stats = summarize_samples_ms(ttfts)

        n_tpot = max(1, len(primary_tpots))
        att_2x = 100.0 * sum(1 for x in primary_tpots if x <= self.d_2x_cg_ms) / float(n_tpot)
        att_50 = 100.0 * sum(1 for x in primary_tpots if x <= self.interactive_sla_ms) / float(n_tpot)
        att_tgt = 100.0 * sum(1 for x in primary_tpots if x <= self.target_slo_ms) / float(n_tpot)

        dit_wall_ms = max(0.0, (self._dit_end_s - self._run_start_s) * 1000.0)
        end_s = self._drain_end_s if self._drain_end_s > 0.0 else time.perf_counter()
        total_wall_ms = max(dit_wall_ms, (end_s - self._run_start_s) * 1000.0)
        mid_ar_gpu_ms = sum(self.ar_gpu_ms_b1) + sum(self.ar_gpu_ms_b2)
        solo_ar_equiv_ms = (
            float(self.b1_yields) * self.init_t_ar_b1_ms + float(self.b2_coalesced_yields) * self.init_t_ar_b2_ms
        )
        sw_overhead_ms = total_wall_ms - float(reference_solo_wall_ms) - solo_ar_equiv_ms
        sw_overhead_pct = 100.0 * sw_overhead_ms / max(1e-6, float(reference_solo_wall_ms))
        stock_ref = float(reference_solo_wall_ms if stock_solo_wall_ms is None else stock_solo_wall_ms)
        total_vs_stock_ms = total_wall_ms - stock_ref - solo_ar_equiv_ms
        total_vs_stock_pct = 100.0 * total_vs_stock_ms / max(1e-6, stock_ref)

        step_gaps_ms = [
            (self.step_boundary_timestamps_s[i] - self.step_boundary_timestamps_s[i - 1]) * 1000.0
            for i in range(1, len(self.step_boundary_timestamps_s))
        ]
        total_yields = self.b1_yields + self.b2_coalesced_yields
        coalesce_pct = (100.0 * self.b2_coalesced_yields / float(total_yields)) if total_yields > 0 else 0.0

        return {
            "policy": self.policy_name,
            "granularity": self.granularity,
            "step_mode": self.step_mode,
            "scenario": self.scenario,
            "target_slo_ms": round(self.target_slo_ms, 3),
            "tasks_admitted": len(all_tasks),
            "tasks_completed": sum(1 for t in all_tasks if t.finished),
            "mid_dit_tpot_samples": len(mid_tpots),
            "all_tpot_samples": len(all_tpots),
            "ttft_p50_ms": ttft_stats["p50_ms"],
            "ttft_p95_ms": ttft_stats["p95_ms"],
            "ttft_max_ms": ttft_stats["max_ms"],
            "ttft_meets_250ms_sla": bool(ttft_stats["p95_ms"] <= 250.0) if ttfts else False,
            "tpot_p50_ms": tpot_stats["p50_ms"],
            "tpot_p95_ms": tpot_stats["p95_ms"],
            "tpot_p99_ms": tpot_stats["p99_ms"],
            "tpot_max_ms": tpot_stats["max_ms"],
            "slo_attainment_target_pct": round(att_tgt, 1),
            "slo_attainment_2x_cg_pct": round(att_2x, 1),
            "slo_attainment_50ms_pct": round(att_50, 1),
            "yield_count": int(self.yield_count),
            "ar_steps_total": int(self.ar_steps_total),
            "b1_yields": int(self.b1_yields),
            "b2_coalesced_yields": int(self.b2_coalesced_yields),
            "coalesce_rate_pct": round(coalesce_pct, 1),
            "ar_b1_gpu_p50_ms": round(_pct(self.ar_gpu_ms_b1, 50.0), 3) if self.ar_gpu_ms_b1 else 0.0,
            "ar_b2_gpu_p50_ms": round(_pct(self.ar_gpu_ms_b2, 50.0), 3) if self.ar_gpu_ms_b2 else 0.0,
            "ar_total_gpu_ms": round(mid_ar_gpu_ms, 2),
            "dit_wall_ms": round(dit_wall_ms, 2),
            "total_wall_ms": round(total_wall_ms, 2),
            "max_dit_inter_step_gap_ms": round(max(step_gaps_ms), 2) if step_gaps_ms else 0.0,
            "switching_overhead_ms": round(sw_overhead_ms, 2),
            "switching_overhead_pct": round(sw_overhead_pct, 2),
            "total_overhead_vs_stock_cfg_ms": round(total_vs_stock_ms, 2),
            "total_overhead_vs_stock_cfg_pct": round(total_vs_stock_pct, 2),
        }


__all__ = [
    "CgArTask",
    "CgPreemptionDriver",
    "DEFAULT_CFG_BRANCH_NAMES",
    "DEFAULT_NUM_CFG_BRANCHES",
    "DEFAULT_NUM_LAYERS",
    "GranularityFeasibility",
    "QuantumBoundaryInfo",
    "evaluate_cfg_branch_feasibility_matrix",
    "evaluate_granularity_feasibility",
    "hook_bagel_cfg_branch_preemption",
    "split_merged_naive_cache",
    "summarize_samples_ms",
]
