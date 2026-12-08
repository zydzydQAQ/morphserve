"""Model-agnostic async coordinator unifying `WorkerFleet`, C++ `MorphControlEngine`, `DualPathMorphRouter` & Joint SLOs."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, contextmanager
import ctypes
from dataclasses import asdict, dataclass, field, fields
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Callable, Iterator

from morphserve._core import control_rpc, ctrl_op, encode_json, get_core_lib, last_error
from morphserve.router import (
    ClusterTopologyProfile,
    DualPathMorphRouter,
    HalfNodeH2DPacer,
    SoftRoleAffinityController,
    WorkerState,
    default_operator_profile,
    default_topology_for,
    resolve_runtime_topology,
)
from morphserve.telemetry import percentile as _percentile

from .config import EnginePolicyConfig, RunWindowOptions
from .gpu_scheduler import ClusterWorkStealPool, MemorySlackGpuLock
from .state_transfer import ClusterStateShipper
from .worker_proc import MpSpawnGpuWorkerFleet
from .worker_runtime import WorkerFleet
from .workload import InterleavedSession, InterleavedTurn, WorkloadSuite, assign_dual_trace_arrivals

MIB = 1024**2
GIB = 1024**3

_SAFE_FILENAME_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_RESERVED_WORKER_CMD_KEYS = frozenset({
    "op",
    "cmd_id",
    "ctx_id",
    "new_ctx_id",
    "prompt",
    "image_paths",
    "use_prev_image",
    "prev_image_path",
    "max_ar_tokens",
    "prepare_for_dit",
    "vlm_history",
    "tpot_slo_ms",
    "_slo_intact",
    "_slo_budget_ms",
    "height",
    "width",
    "dit_steps",
    "seed",
    "save_tmp_image_path",
    "save_image_path",
    "release_after_dit",
    "vae_batch_size",
    "est_dit_ms",
    "live_dit_slack_ms",
    "dit_slo_intact",
    "dit_slo_slack_ms",
    "multi_modal_data",
})


def sanitize_filename_token(raw: str, *, max_len: int = 128) -> str:
    """Return a safe single-segment filename token preserving clean IDs and slugifying unsafe inputs."""
    text = str(raw or "")
    if _SAFE_FILENAME_TOKEN_RE.match(text) and ".." not in text and len(text) <= max_len:
        return text
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.strip("._-")
    prefix_cap = max(1, int(max_len) - len(digest) - 1)
    prefix = cleaned[:prefix_cap] if cleaned else "id"
    return f"{prefix}_{digest}"


def _merge_safe_extra_args(cmd: dict[str, Any], extra_args: Mapping[str, Any] | None) -> dict[str, Any]:
    if not extra_args:
        return cmd
    for k, v in extra_args.items():
        ks = str(k)
        if ks not in _RESERVED_WORKER_CMD_KEYS and ks not in cmd:
            cmd[ks] = v
    return cmd


def _env_bool_override(*env_names: str) -> bool | None:
    for name in env_names:
        raw = os.environ.get(name)
        if raw is not None and raw.strip() != "":
            return raw.strip().lower() not in ("0", "false", "no", "off")
    return None


def _ar_tpot_meets_slo(tpots: list[float], tpot_slo_ms: float, mode: str) -> bool:
    if not tpots:
        return True
    if mode == "turn_mean":
        val = sum(tpots) / float(len(tpots))
    elif mode in ("token_max", "strict_max"):
        val = max(tpots)
    else:
        val = _percentile(tpots, 95.0)
    return val <= float(tpot_slo_ms)


def _deterministic_think_s(
    session_id: str,
    turn_idx: int,
    bounds_or_policy: tuple[float, float] | EnginePolicyConfig,
    *,
    dist: str | None = None,
    median_s: float | None = None,
    sigma: float | None = None,
) -> float:
    if isinstance(bounds_or_policy, EnginePolicyConfig):
        lo_s, hi_s = float(bounds_or_policy.inter_turn_think_s_range[0]), float(bounds_or_policy.inter_turn_think_s_range[1])
        eff_dist = str(dist if dist is not None else bounds_or_policy.think_time_dist)
        eff_median = float(median_s if median_s is not None else bounds_or_policy.think_time_median_s)
        eff_sigma = float(sigma if sigma is not None else bounds_or_policy.think_time_sigma)
    else:
        lo_s, hi_s = float(bounds_or_policy[0]), float(bounds_or_policy[1])
        eff_dist, eff_median, eff_sigma = str(dist if dist is not None else "lognormal"), float(median_s if median_s is not None else 6.0), float(sigma if sigma is not None else 0.75)
    if hi_s <= lo_s:
        return max(0.0, lo_s)
    return float(
        control_rpc(
            "ctrl.deterministic_think_dist_s",
            {"session_id": str(session_id), "turn_idx": int(turn_idx), "lo_s": lo_s, "hi_s": hi_s, "dist": eff_dist, "median_s": eff_median, "sigma": eff_sigma},
        )["think_s"]
    )


def _build_turn_record(
    *,
    turn_idx: int,
    modality_plan: str,
    status: str,
    ar_ttft_ms: float | None = None,
    ar_tpots_ms: list[float] | None = None,
    dit_ms: float | None = None,
    height: int = 0,
    dit_steps: int | None = 0,
    kv_bytes: int = 0,
    shipped: bool = False,
    morphed: bool = False,
    has_image: bool = False,
    num_images: int = 0,
    image_res: int = 0,
    queue_ms: float = 0.0,
    h2d_weight_ms: float = 0.0,
    kv_transfer_ms: float = 0.0,
    vae_ms: float = 0.0,
    preempt_yield_ms: float = 0.0,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    tpots = ar_tpots_ms or []
    rec: dict[str, Any] = {
        "turn_idx": int(turn_idx),
        "modality_plan": str(modality_plan),
        "status": str(status),
        "ar_ttft_ms": round(ar_ttft_ms, 2) if ar_ttft_ms is not None else None,
        "ar_tpot_p95_ms": round(_percentile(tpots, 95.0), 2) if tpots else None,
        "ar_tpot_mean_ms": round(sum(tpots) / float(len(tpots)), 2) if tpots else None,
        "ar_tpot_strict_max_ms": round(max(tpots), 2) if tpots else None,
        "dit_ms": round(dit_ms, 2) if dit_ms is not None else None,
        "height": int(height),
        **({"dit_steps": int(dit_steps)} if dit_steps is not None else {}),
        "kv_bytes": int(kv_bytes),
        "shipped": bool(shipped),
        "morphed": bool(morphed),
        "has_image": bool(has_image),
        "num_images": int(num_images),
        "image_res": int(image_res),
        "queue_ms": round(float(queue_ms), 2),
        "h2d_weight_ms": round(float(h2d_weight_ms), 2),
        "kv_transfer_ms": round(float(kv_transfer_ms), 2),
        "vae_ms": round(float(vae_ms), 2),
        "preempt_yield_ms": round(float(preempt_yield_ms), 2),
    }
    if extra:
        rec.update(extra)
    return rec


def _dit_sponge_crit_tier(rem_slack_ms: float, *, vmm_handoff_ms: float = 0.0) -> int:
    """Classify active DiT SLO criticality without protecting already-expired (`rem_slack < 0`) turns.

    Already-expired DiT turns (`rem_slack_ms < 0`) have zero marginal DiT-SLO loss and return `0`
    so overload AR traffic prefers them as preemption sponges instead of killing saveable DiTs.
    """
    if not math.isfinite(float(rem_slack_ms)) or float(rem_slack_ms) < 0.0:
        return 0
    if float(rem_slack_ms) < (1500.0 + float(vmm_handoff_ms)):
        return 2
    if float(rem_slack_ms) < 6000.0:
        return 1
    return 0


def _compute_dit_slo_flags(
    dit_dl_ms: float,
    est_dit_ms: float,
    height: int,
    session_slo_intact: bool,
    *,
    guard_enabled: bool = True,
) -> tuple[float, bool, bool]:
    if not guard_enabled:
        return 0.0, False, False
    slack = dit_dl_ms - (time.perf_counter() * 1000.0) - est_dit_ms
    intact_now = bool(session_slo_intact and slack >= 0.0)
    crit = bool(intact_now and (height < 1024 or slack < 6000.0))
    return slack, intact_now, crit


@dataclass
class SessionOutcome:
    """Execution outcome and per-class normalized SLO compliance of one Interleaved-Bench session."""

    session_id: str
    quadrant: str
    status: str
    e2e_ms: float
    ar_ttfts_ms: list[float] = field(default_factory=list)
    ar_tpots_ms: list[float] = field(default_factory=list)
    dit_turns_ms: list[float] = field(default_factory=list)
    dit_turn_heights: list[int] = field(default_factory=list)
    dit_turn_steps: list[int] = field(default_factory=list)
    ar_slo_met: bool = True
    dit_slo_met: bool = True
    joint_slo_met: bool = True
    path_a_ships: int = 0
    path_b_morphs: int = 0
    path_b_weight_morphs: int = 0
    path_b_local_hot: int = 0
    transient_expert_reloads: int = 0
    cross_node_ships: int = 0
    cross_node_ship_bytes_list: list[int] = field(default_factory=list)
    ship_bytes_list: list[int] = field(default_factory=list)
    ship_ms_list: list[float] = field(default_factory=list)
    preempted_ar_turns: int = 0
    total_yields: int = 0
    oom_retries: int = 0
    ar_texts: list[str] = field(default_factory=list)
    ar_batch_widths: list[int] = field(default_factory=list)
    image_paths_out: list[str] = field(default_factory=list)
    error: str = ""
    arrival_offset_s: float = 0.0
    phase_label: str = ""
    think_time_ms: float = 0.0
    active_jct_ms: float = 0.0
    ar_turn_tpots_ms: list[list[float]] = field(default_factory=list)
    ar_slo_p95_tpot_met: bool = True
    ar_slo_mean_tpot_met: bool = True
    ar_slo_strict_max_tpot_met: bool = True
    turn_records: list[dict[str, Any]] = field(default_factory=list)
    planned_turns: int = 0
    planned_ar_turns: int = 0
    planned_dit_turns: int = 0
    completed_offset_s: float = 0.0
    resident_alpha_sample: float = 1.0
    ar_turn_has_image: list[bool] = field(default_factory=list)
    ar_turn_num_images: list[int] = field(default_factory=list)
    ar_turn_image_res: list[int] = field(default_factory=list)
    queue_ms: float = 0.0
    h2d_weight_ms: float = 0.0
    kv_transfer_ms: float = 0.0
    vae_ms: float = 0.0
    preempt_yield_ms: float = 0.0


@dataclass
class ClusterRunReport:
    """Aggregated canonical benchmark telemetry emitted by C++ `MorphControlEngine::aggregate_cluster_run_report`."""

    policy_name: str
    suite_name: str
    num_gpus: int
    offered_qps: float
    wall_seconds: float
    total_sessions: int
    completed_sessions: int
    oom_sessions: int
    error_sessions: int
    joint_slo_goodput_rps: float
    raw_wall_goodput_rps: float
    steady_state_goodput_rps: float
    steady_state_attainment_pct: float
    joint_slo_attainment_pct: float
    ar_slo_attainment_pct: float
    dit_slo_attainment_pct: float
    ar_ttft_p50_ms: float
    ar_ttft_p95_ms: float
    ar_ttft_p99_ms: float
    ar_tpot_p50_ms: float
    ar_tpot_p95_ms: float
    ar_tpot_p99_ms: float
    dit_turn_p50_ms: float
    dit_turn_p95_ms: float
    dit_turn_p99_ms: float
    peak_gpu_reserved_mib: float
    host_shmem_delta_gib: float
    vmm_overflow_creates: int
    vmm_super_to_fine_carves: int
    vmm_expert_evictions_for_kv: int
    vmm_expert_evictions_for_transient: int
    path_a_ships: int
    path_b_morphs: int
    preempted_ar_count: int
    total_yields: int
    worker_oom_count: int
    oom_retry_count: int
    path_b_weight_morphs: int = 0
    path_b_local_hot: int = 0
    steady_joint_slo_goodput_rps: float = 0.0
    steady_joint_slo_attainment_pct: float = 0.0
    full_trace_goodput_rps: float = 0.0
    full_trace_joint_slo_attainment_pct: float = 0.0
    full_trace_attainment_pct: float = 0.0
    peak_nvml_used_mib: float = 0.0
    peak_pytorch_reserved_mib: float = 0.0
    vmm_physical_pool_mib: float = 0.0
    survival_rate_pct: float = 100.0
    steady_state_survival_pct: float = 100.0
    dit_turn_survival_pct: float = 100.0
    session_e2e_p50_ms: float = 0.0
    session_e2e_p95_ms: float = 0.0
    session_e2e_p99_ms: float = 0.0
    all_session_e2e_p50_ms: float | None = None
    all_session_e2e_p90_ms: float | None = None
    all_session_e2e_p95_ms: float | None = None
    all_session_dit_p50_ms: float | None = None
    all_session_dit_p90_ms: float | None = None
    all_session_dit_p95_ms: float | None = None
    e2e_cdf_points: list[dict[str, Any]] = field(default_factory=list)
    dit_cdf_points: list[dict[str, Any]] = field(default_factory=list)
    cross_node_ships: int = 0
    max_cross_node_ship_bytes: int = 0
    slo_config: dict[str, Any] = field(default_factory=dict)
    slo_curve_by_k: dict[str, dict[str, float]] = field(default_factory=dict)
    slo_curve_by_dit_k: dict[str, dict[str, float]] = field(default_factory=dict)
    status: str = "ok"
    sessions: list[dict[str, Any]] = field(default_factory=list)
    steady_state_window_mode: str = "time"
    steady_window_start_s: float = 0.0
    steady_window_end_s: float = 0.0
    steady_state_sessions: int = 0
    steady_oom_sessions: int = 0
    total_planned_turns: int = 0
    completed_turns: int = 0
    turn_slo_attainment_pct: float = 0.0
    turn_slo_goodput_rps: float = 0.0
    steady_planned_turns: int = 0
    steady_completed_turns: int = 0
    steady_turn_survival_pct: float = 100.0
    steady_turn_slo_attainment_pct: float = 0.0
    steady_turn_ar_slo_attainment_pct: float = 100.0
    steady_turn_dit_slo_attainment_pct: float = 100.0
    steady_turn_slo_goodput_rps: float = 0.0
    steady_turn_goodput_tps: float = 0.0
    effective_slo_throughput_rps: float = 0.0
    steady_ar_slo_attainment_pct: float = 0.0
    steady_ar_slo_mean_pct: float = 0.0
    steady_ar_slo_strict_max_pct: float = 0.0
    steady_dit_slo_attainment_pct: float = 0.0
    active_jct_p50_ms: float = 0.0
    active_jct_p95_ms: float = 0.0
    active_jct_p99_ms: float = 0.0
    all_session_active_jct_p50_ms: float | None = None
    all_session_active_jct_p90_ms: float | None = None
    all_session_active_jct_p95_ms: float | None = None
    active_jct_cdf_points: list[dict[str, Any]] = field(default_factory=list)
    kv_host_swap_outs: int = 0
    kv_host_swap_ins: int = 0
    kv_host_swap_sessions: int = 0
    kv_host_swap_regions: int = 0
    per_turn_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    time_series_10s: list[dict[str, Any]] = field(default_factory=list)
    actual_arrival_qps: float = 0.0
    actual_steady_arrival_qps: float = 0.0
    steady_sessions_with_ar: int = 0
    steady_sessions_with_dit: int = 0
    nvml_sm_util_mean_pct: float | None = None
    nvml_mem_util_mean_pct: float | None = None
    effective_hbm_util_mean_pct: float | None = None
    ar_ttft_mean_ms: float = 0.0
    ar_tpot_mean_ms: float = 0.0
    dit_turn_mean_ms: float = 0.0
    session_e2e_mean_ms: float = 0.0
    active_jct_mean_ms: float = 0.0
    all_session_active_jct_p99_ms: float | None = None
    all_session_e2e_p99_ms: float | None = None
    all_session_dit_p99_ms: float | None = None
    cost_model_mode: str = "pipeline_analytical"
    gpu_queue_mode: str = "memory_slack"
    kv_eviction_mode: str = "swap"
    queue_reorders_total: int = 0
    queue_memory_bypasses_total: int = 0
    queue_starvation_promotions_total: int = 0
    kv_recompute_events: int = 0
    kv_recompute_evictions: int = 0
    kv_swap_hit_rate_pct: float = 100.0
    kv_swap_in_mean_ms: float = 0.0
    kv_swap_in_p95_ms: float = 0.0
    kv_recompute_total_ms: float = 0.0
    kv_saved_recompute_ms: float = 0.0
    alpha_timeline: list[dict[str, float]] = field(default_factory=list)
    latency_breakdown_ms: dict[str, Any] = field(default_factory=dict)
    nvml_compute_apps_by_rank: dict[str, Any] = field(default_factory=dict)
    nvml_max_stray_pid_count: int = 0
    nvml_max_stray_used_mib: float = 0.0
    peak_nvml_by_rank_mib: dict[str, float] = field(default_factory=dict)
    work_steals_total: int = 0
    rejected_sessions: int = 0
    steady_rejected_sessions: int = 0
    transient_expert_reloads: int = 0
    vmm_expert_reload_layers: int = 0
    vmm_expert_h2d_bytes: int = 0
    vmm_fine_to_super_coalesces: int = 0
    modality_sticky_boosts_total: int = 0
    actual_arrival_cv: float = 0.0
    steady_arrival_cv: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ClusterRunReport":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class _SessionExecState:
    """Mutable per-session CPTG execution residency shared by online turns and offline benchmark runs."""

    session_id: str
    turn_idx: int = 0
    resident_gpu: int | None = None
    ctx_id: str = ""
    src_ctx_alive: bool = False
    kv_bytes: int = 0
    prev_tmp_img: str | None = None
    owned_tmp_imgs: list[str] = field(default_factory=list)
    last_generated_res: int = 0
    has_prior_dit: bool = False
    session_slo_intact: bool = True
    sunk_compute_ms: float = 0.0
    bridge_history: list[list[str]] = field(default_factory=list)
    known_ctx_ids: set[str] = field(default_factory=set)
    created_s: float = field(default_factory=time.perf_counter)

    def __post_init__(self) -> None:
        if not self.ctx_id:
            self.ctx_id = f"ctx_{self.session_id}"
        self.known_ctx_ids.add(self.ctx_id)


@dataclass
class _TurnExecOutcome:
    """Structured single-turn execution result bridging `_execute_single_turn`, `TurnResult`, and `SessionOutcome`."""

    session_id: str
    turn_idx: int
    modality_plan: str
    status: str
    text: str = ""
    tokens: int = 0
    image_path: str | None = None
    image_pil: Any | None = None
    ar_ttft_ms: float | None = None
    ar_tpots_ms: list[float] = field(default_factory=list)
    ar_batch_width: int = 1
    dit_ms: float | None = None
    height: int = 0
    dit_steps: int = 0
    kv_bytes: int = 0
    resident_alpha_mean: float = 1.0
    path_a_ships: int = 0
    path_b_morphs: int = 0
    path_b_weight_morphs: int = 0
    path_b_local_hot: int = 0
    cross_node_ships: int = 0
    cross_node_ship_bytes_list: list[int] = field(default_factory=list)
    ship_bytes_list: list[int] = field(default_factory=list)
    ship_ms_list: list[float] = field(default_factory=list)
    preempted_ar_count: int = 0
    yield_count: int = 0
    oom_retries: int = 0
    transient_expert_reloads: int = 0
    loaded_layers: int = 0
    h2d_weight_bytes: int = 0
    queue_ms: float = 0.0
    h2d_weight_ms: float = 0.0
    kv_transfer_ms: float = 0.0
    vae_ms: float = 0.0
    preempt_yield_ms: float = 0.0
    has_image: bool = False
    num_images: int = 0
    image_res: int = 0
    slo_met: bool = True
    error: str = ""
    turn_record: dict[str, Any] = field(default_factory=dict)
    ar_observations: list[dict[str, Any]] = field(default_factory=list)
    committed_ar_text: str | None = None
    add_to_session_breakdown: bool = True


class MorphServeClusterEngine:
    """Central async coordinator driving `WorkerFleet` + C++17 `MorphControlEngine` + `DualPathMorphRouter`."""

    def __init__(
        self,
        policy: EnginePolicyConfig,
        model_dir: Path = Path("."),
        bench_root: Path = Path("."),
        tmp_root: Path = Path("/tmp/morphserve_engine_tmp"),
        *,
        fleet: WorkerFleet | None = None,
        topology: ClusterTopologyProfile | None = None,
        vae_batch_size: int | None = None,
    ) -> None:
        self.policy, self.model_dir, self.bench_root, self.tmp_root = policy, Path(model_dir), Path(bench_root), Path(tmp_root)
        self._active_policy: EnginePolicyConfig = policy
        raw_vae_bs = vae_batch_size if vae_batch_size is not None else os.environ.get("MORPHSERVE_VAE_BATCH_SIZE", "1")
        try:
            self.vae_batch_size = max(1, int(raw_vae_bs or 1))
        except (TypeError, ValueError):
            self.vae_batch_size = 1
        self.topo = topology or resolve_runtime_topology(int(policy.num_gpus), gpus_per_node=min(8, max(1, int(policy.num_gpus))))
        self.pacer = HalfNodeH2DPacer(self.topo, max_concurrent_per_half=1) if policy.use_h2d_pacer else None
        self.router = DualPathMorphRouter(
            self.topo,
            pacer=self.pacer,
            cost_model_mode=self.policy.cost_model_mode,
            use_pacer=bool(policy.use_h2d_pacer),
        )
        self.fleet: WorkerFleet = fleet or MpSpawnGpuWorkerFleet(policy, self.model_dir, self.bench_root, topology=self.topo)
        self._lib = get_core_lib()
        self._ctrl_handle = self._create_ctrl_handle(self.policy)
        self._benchmark_driver: Any = None

        self._pending_futures: dict[str, tuple[int, asyncio.AbstractEventLoop, asyncio.Future]] = {}
        self._faulted_ranks: dict[int, str] = {}
        self._fut_lock = threading.Lock()
        self._cmd_seq = 0
        self._gpu_locks: list[MemorySlackGpuLock] = []
        self._work_steal_pool: ClusterWorkStealPool | None = None
        self._soft_role_ctrl: SoftRoleAffinityController | None = None
        self._xfer_locks: list[asyncio.Lock] = []
        self._dst_staging_sems: list[asyncio.Semaphore] = []
        self._compact_staging_sems: list[asyncio.Semaphore] = []
        self._inflight_ar_on_gpu: dict[int, int] = {}
        self._ar_drained_events: list[asyncio.Event] = []
        self._active_dit_ranks: dict[int, int] = {}
        self._active_dit_heights: dict[int, list[int]] = {}
        self._active_dit_slo_critical: dict[int, int] = {}
        self._active_dit_slack_budget_ms: dict[int, float | None] = {}
        self._active_dit_est_end_ms: dict[int, float | None] = {}
        self._active_dit_gen: dict[int, int] = {}
        self._active_preemptions: dict[int, int] = {}
        self._suites_completed, self._started, self.host_shmem_delta_gib = 0, False, 0.0
        self._image_res_cache: dict[str, int] = {}
        self._pending_bg_releases: dict[tuple[int, str], asyncio.Task[Any]] = {}
        self._nccl_stream_threshold_bytes = 64 * MIB
        self._nccl_stream_chunk_bytes = 64 * MIB
        self._rank_supports_stream_transfer: dict[int, bool] = {}
        self._state_shipper: ClusterStateShipper = self._build_state_shipper()

    def _probe_image_max_edge(self, rel_path: str, fallback: int = 512) -> int:
        key = str(rel_path)
        if key in self._image_res_cache:
            return self._image_res_cache[key]
        p = Path(key) if os.path.isabs(key) else (self.bench_root / key)
        res = int(fallback)
        if p.is_file():
            try:
                from PIL import Image

                with Image.open(p) as im:
                    res = max(int(im.size[0]), int(im.size[1]))
            except Exception:
                pass
        if len(self._image_res_cache) < 1024:
            self._image_res_cache[key] = res
        return res

    def __del__(self) -> None:
        h = getattr(self, "_ctrl_handle", 0)
        if h:
            self._ctrl_handle = 0
            try:
                self._lib.ms_ctrl_destroy(ctypes.c_void_p(h))
            except Exception:
                pass

    def _create_ctrl_handle(self, policy: EnginePolicyConfig) -> int:
        h = int(self._lib.ms_ctrl_create(encode_json(policy.to_dict()), encode_json(self.topo.to_dict()), ctypes.c_void_p(self.router._handle)) or 0)
        if h == 0:
            raise RuntimeError(f"ms_ctrl_create failed: {last_error(self._lib)}")
        return h

    def _replace_ctrl_handle(self, eff_policy: EnginePolicyConfig) -> int:
        new_h = self._create_ctrl_handle(eff_policy)
        old_h = getattr(self, "_ctrl_handle", 0)
        self._ctrl_handle = new_h
        if old_h:
            try:
                self._lib.ms_ctrl_destroy(ctypes.c_void_p(old_h))
            except Exception:
                pass
        return new_h

    def _mean_resident_alpha(self) -> float:
        ws = self.router.worker_states_snapshot()
        return round(sum(float(w.expert_alpha) for w in ws.values()) / float(len(ws)), 4) if ws else 1.0

    @contextmanager
    def _scoped_ctrl_handle(self, eff_policy: EnginePolicyConfig) -> Iterator[int]:
        # Always instantiate a fresh MorphControlEngine handle per suite/QPS run so causal
        # edit-continuation windows and active-DiT state never carry over across Suite-A points.
        h = self._create_ctrl_handle(eff_policy)
        try:
            yield h
        finally:
            self._lib.ms_ctrl_destroy(ctypes.c_void_p(h))

    @property
    def worker_states(self) -> dict[int, WorkerState]:
        return self.router.worker_states_snapshot()

    @property
    def started(self) -> bool:
        return bool(self._started)

    @property
    def active_policy(self) -> EnginePolicyConfig:
        return getattr(self, "_active_policy", self.policy)

    def mean_resident_alpha(self) -> float:
        return self._mean_resident_alpha()

    def _router_worker_states(self) -> Mapping[int, WorkerState] | None:
        fn = getattr(self.router, "worker_states_snapshot", None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                return None
        return None

    def _worker_state_from_snap(self, snap: Mapping[int, WorkerState] | None, gpu: int) -> WorkerState | None:
        g = int(gpu)
        if snap is not None:
            ws = snap.get(g)
            if ws is not None:
                return ws
        try:
            return self.router.get_worker_state(g)
        except Exception:
            return None

    def _aggregate_gpu_lock_stats(self) -> dict[str, int]:
        reorders = bypasses = promotions = sticky = 0
        for lk in self._gpu_locks:
            st = lk.stats()
            reorders += int(st.get("reorders_total", 0))
            bypasses += int(st.get("memory_bypasses_total", 0))
            promotions += int(st.get("starvation_promotions_total", 0))
            sticky += int(st.get("modality_sticky_boosts_total", 0))
        return {
            "queue_reorders_total": reorders,
            "queue_memory_bypasses_total": bypasses,
            "queue_starvation_promotions_total": promotions,
            "modality_sticky_boosts_total": sticky,
        }

    async def drain_bg_releases(self) -> None:
        await self._drain_bg_releases()

    async def drain_bg_releases_for_ctxs(self, ctx_ids: set[str]) -> None:
        await self._drain_bg_releases_for_ctxs(ctx_ids)

    async def execute_turn(
        self,
        state: _SessionExecState,
        turn: InterleavedTurn,
        *,
        eff_policy: EnginePolicyConfig | None = None,
        ctrl_handle: int | None = None,
        epoch_t0: float,
        save_image_path: Path | None = None,
        return_pil: bool = False,
        seed: int | None = None,
        extra_args: Mapping[str, Any] | None = None,
        on_turn_complete: Callable[[], Any] | None = None,
    ) -> _TurnExecOutcome:
        return await self._execute_single_turn(
            state,
            turn,
            eff_policy=eff_policy if eff_policy is not None else self.active_policy,
            ctrl_handle=self._ctrl_handle if ctrl_handle is None else ctrl_handle,
            epoch_t0=epoch_t0,
            save_image_path=save_image_path,
            return_pil=return_pil,
            seed=seed,
            extra_args=extra_args,
            on_turn_complete=on_turn_complete,
        )

    async def release_session(
        self,
        state: _SessionExecState,
        *,
        ctrl_handle: int | None = None,
        drain_ctxs: bool = True,
    ) -> None:
        await self._release_session_resources(
            state,
            self._ctrl_handle if ctrl_handle is None else ctrl_handle,
        )
        if drain_ctxs:
            await self._drain_bg_releases_for_ctxs(state.known_ctx_ids)

    async def health_snapshot_parts(self, *, include_workers: bool = False) -> dict[str, Any]:
        eff_pol = self.active_policy
        n_gpus = int(eff_pol.num_gpus)
        with self._fut_lock:
            faulted = dict(self._faulted_ranks)
        ws = self.router.worker_states_snapshot()
        worker_alphas = {int(g): float(w.expert_alpha) for g, w in ws.items()}
        worker_kv_free = {int(g): int(w.kv_free_bytes) for g, w in ws.items()}
        mean_alpha = (
            round(sum(worker_alphas.values()) / float(len(worker_alphas)), 4)
            if worker_alphas
            else 1.0
        )
        worker_stats_list: list[dict[str, Any]] = []
        if include_workers and self._started:
            raw_stats = await asyncio.gather(
                *(self._rpc(g, {"op": "GET_STATS"}) for g in range(n_gpus)),
                return_exceptions=True,
            )
            for g_idx, item in enumerate(raw_stats):
                if isinstance(item, Mapping):
                    worker_stats_list.append(dict(item))
                else:
                    worker_stats_list.append({"rank": g_idx, "status": "error", "error": str(item)})
        lock_stats = self._aggregate_gpu_lock_stats()
        return {
            "num_gpus": n_gpus,
            "faulted_ranks": faulted,
            "worker_alphas": worker_alphas,
            "worker_kv_free_bytes": worker_kv_free,
            "mean_expert_alpha": float(mean_alpha),
            "host_shmem_delta_gib": float(self.host_shmem_delta_gib),
            **lock_stats,
            "work_steals_total": (
                int(self._work_steal_pool.work_steals_total)
                if self._work_steal_pool is not None
                else 0
            ),
            "worker_stats": worker_stats_list,
        }

    async def reset_epoch_state(
        self,
        target_policy: EnginePolicyConfig,
        *,
        reset_alpha: bool = True,
    ) -> None:
        """Reset cluster locks, router transient state/cost model, C++ controller handle, and workers for a fresh epoch."""
        n_gpus = int(target_policy.num_gpus)
        await self._drain_bg_releases()
        self._active_policy = target_policy

        prev_ws = self._router_worker_states() or {}
        if str(target_policy.cost_model_mode) != str(getattr(self.router, "cost_model_mode", "calibrated")):
            old_router = self.router
            new_pacer = (
                self.pacer
                if (bool(target_policy.use_h2d_pacer) and self.pacer is not None)
                else (HalfNodeH2DPacer(self.topo, max_concurrent_per_half=1) if target_policy.use_h2d_pacer else None)
            )
            self.router = DualPathMorphRouter(
                self.topo,
                pacer=new_pacer,
                cost_model_mode=target_policy.cost_model_mode,
                use_pacer=bool(target_policy.use_h2d_pacer),
            )
            if prev_ws:
                self.router.init_workers(
                    num_gpus=n_gpus,
                    role_of=target_policy.role_of,
                    initial_alphas={g: float(prev_ws[g].expert_alpha) for g in range(n_gpus) if g in prev_ws},
                    kv_free_bytes={g: int(prev_ws[g].kv_free_bytes) for g in range(n_gpus) if g in prev_ws},
                )
            if hasattr(old_router, "close"):
                try:
                    old_router.close()
                except Exception:
                    pass

        self._reset_rank_runtime_state(n_gpus, rebuild_locks_policy=target_policy)
        self.router.pacer.reset_analytical_slots()
        if self.pacer is not None and self.pacer is not self.router.pacer:
            self.pacer.reset_analytical_slots()
        self._replace_ctrl_handle(target_policy)

        reset_acks = await asyncio.gather(
            *(self._rpc(g, {"op": "RESET_SUITE", "reset_alpha": bool(reset_alpha)}) for g in range(n_gpus))
        )
        acks_by_gpu = {g: reset_acks[g] for g in range(n_gpus)}
        if reset_alpha:
            self._init_router_workers_from_acks(acks_by_gpu, eff_policy=target_policy)
        else:
            # Preserve resident alphas while clearing transient router queue/reservation/active-DiT state.
            cur_ws = self._router_worker_states() or prev_ws
            free_est = 22 * GIB if target_policy.use_tripool_vmm else 10 * GIB
            preserved_alphas: dict[int, float] = {}
            kv_frees: dict[int, int] = {}
            for g in range(n_gpus):
                w = cur_ws.get(g)
                ack = acks_by_gpu.get(g) or {}
                if w is not None:
                    preserved_alphas[g] = float(w.expert_alpha)
                    kv_frees[g] = int(ack.get("kv_free_bytes", w.kv_free_bytes))
                else:
                    preserved_alphas[g] = float(ack.get("resident_alpha", target_policy.initial_alphas.get(g, 1.0)))
                    kv_frees[g] = int(ack.get("kv_free_bytes", free_est))
                if ack.get("pt_free_bytes") is not None:
                    if not hasattr(self, "_worker_pt_free_bytes"):
                        self._worker_pt_free_bytes = {}
                    self._worker_pt_free_bytes[g] = max(0, int(ack["pt_free_bytes"]))
            self.router.init_workers(
                num_gpus=n_gpus,
                role_of=target_policy.role_of,
                initial_alphas=preserved_alphas,
                kv_free_bytes=kv_frees,
            )
        if self._soft_role_ctrl is not None:
            self.router.set_soft_roles(self._soft_role_ctrl.current_roles)
        shipper = getattr(self, "_state_shipper", None)
        if shipper is not None:
            shipper.cptg_architecture = str(target_policy.cptg_architecture)
            shipper.routing_mode = str(target_policy.routing_mode)

    def evaluate_session_slos(self, eff_policy: EnginePolicyConfig, **kwargs: Any) -> dict[str, Any]:
        return self._evaluate_session_slos(eff_policy, **kwargs)

    async def collect_and_aggregate_report(
        self,
        eff_policy: EnginePolicyConfig,
        suite_name: str,
        eff_qps: float,
        wall_s: float,
        outcomes: list[SessionOutcome],
        alpha_timeline: list[dict[str, float]],
    ) -> ClusterRunReport:
        return await self._collect_and_aggregate_report(
            eff_policy, suite_name, eff_qps, wall_s, outcomes, alpha_timeline
        )

    def _next_cmd_id(self) -> str:
        self._cmd_seq += 1
        return f"cmd_{self._cmd_seq}"

    def _handle_worker_fault(self, ranks: list[int], reason: str) -> None:
        dead = {int(r) for r in ranks}
        if not dead:
            return
        err_payload, victims = {"status": "error", "error": str(reason)}, []
        with self._fut_lock:
            for r in dead:
                self._faulted_ranks[r] = str(reason)
            for k, (rk, lp, ft) in list(self._pending_futures.items()):
                if rk in dead:
                    self._pending_futures.pop(k, None)
                    victims.append((lp, ft))
        for lp, ft in victims:
            if not lp.is_closed():
                lp.call_soon_threadsafe(lambda f=ft, m=err_payload: None if f.done() else f.set_result(m))

    def _handle_worker_ack(self, msg: dict[str, Any]) -> None:
        cid = msg.get("cmd_id")
        if cid is None:
            return
        with self._fut_lock:
            entry = self._pending_futures.pop(str(cid), None)
        if entry is not None and not entry[1].is_closed():
            entry[1].call_soon_threadsafe(lambda f=entry[2], m=msg: None if f.done() else f.set_result(m))

    def _sync_worker_telemetry(self, rank: int, msg: Mapping[str, Any]) -> None:
        alpha = float(msg["resident_alpha"]) if "resident_alpha" in msg else None
        kv_free = int(msg["kv_free_bytes"]) if "kv_free_bytes" in msg else None
        t_seq = int(msg["telemetry_seq"]) if "telemetry_seq" in msg else None
        if alpha is not None or kv_free is not None:
            self.router.update_worker_telemetry(int(rank), expert_alpha=alpha, kv_free_bytes=kv_free, telemetry_seq=t_seq)
        if "pt_free_bytes" in msg and msg["pt_free_bytes"] is not None:
            pt_map = getattr(self, "_worker_pt_free_bytes", None)
            if pt_map is None:
                pt_map = {}
                self._worker_pt_free_bytes = pt_map
            pt_map[int(rank)] = max(0, int(msg["pt_free_bytes"]))

    def _init_router_workers_from_acks(
        self,
        workers_info: Mapping[Any, Mapping[str, Any]],
        *,
        reset_capabilities: bool = False,
        eff_policy: EnginePolicyConfig | None = None,
    ) -> None:
        pol = eff_policy if eff_policy is not None else self.policy
        n, free_est = int(pol.num_gpus), 22 * GIB if pol.use_tripool_vmm else 10 * GIB
        alphas, kv_frees = {}, {}
        if reset_capabilities:
            self._rank_supports_stream_transfer = {}
            self._worker_pt_free_bytes = {}
        elif not hasattr(self, "_worker_pt_free_bytes"):
            self._worker_pt_free_bytes = {}
        for rank in range(n):
            info = workers_info.get(rank) or workers_info.get(str(rank)) or {}
            alphas[rank] = float(info.get("resident_alpha", pol.initial_alphas.get(rank, 1.0)))
            kv_frees[rank] = int(info.get("kv_free_bytes", free_est))
            if info.get("pt_free_bytes") is not None:
                self._worker_pt_free_bytes[rank] = max(0, int(info["pt_free_bytes"]))
            if "supports_stream_transfer" in info:
                self._rank_supports_stream_transfer[rank] = bool(info["supports_stream_transfer"])
            elif reset_capabilities:
                self._rank_supports_stream_transfer[rank] = False
        self.router.init_workers(num_gpus=n, role_of=pol.role_of, initial_alphas=alphas, kv_free_bytes=kv_frees)

    def _supports_stream_transfer(self, src_gpu: int, dst_gpu: int) -> bool:
        if bool(getattr(self, "_force_chunked_stream_for_test", False)):
            return True
        caps = getattr(self, "_rank_supports_stream_transfer", None)
        if not caps:
            return False
        return bool(caps.get(int(src_gpu), False) and caps.get(int(dst_gpu), False))

    def _build_state_shipper(self) -> ClusterStateShipper:
        return ClusterStateShipper(
            rpc=lambda rank, payload: self._rpc(rank, payload),
            acquire_exclusive_gpu=lambda gpu, **kw: self._acquire_exclusive_gpu(gpu, **kw),
            gpu_locks=lambda: self._gpu_locks,
            xfer_locks=lambda: self._xfer_locks,
            staging_sems=lambda: self._dst_staging_sems,
            compact_staging_sems=lambda: self._compact_staging_sems,
            await_bg_release_ctx=lambda rank, cid: self._await_bg_release_ctx(rank, cid),
            schedule_bg_release_ctx=lambda rank, cid: self._schedule_bg_release_ctx(rank, cid),
            schedule_bg_unpin_stream_ctx=lambda rank, cid, **kw: self._schedule_bg_unpin_stream_ctx(rank, cid, **kw),
            supports_stream_transfer_fn=self._supports_stream_transfer,
            inflight_ar_on_gpu=lambda: self._inflight_ar_on_gpu,
            topo=lambda: getattr(self, "topo", None),
            next_cmd_id=lambda: self._next_cmd_id(),
            cptg_architecture=str(self.policy.cptg_architecture),
            routing_mode=str(self.policy.routing_mode),
            stream_threshold_bytes=int(getattr(self, "_nccl_stream_threshold_bytes", 64 * MIB)),
            stream_chunk_bytes=int(getattr(self, "_nccl_stream_chunk_bytes", 64 * MIB)),
            on_rank_fault=self._handle_worker_fault,
        )

    def _get_state_shipper(self) -> ClusterStateShipper:
        shipper = getattr(self, "_state_shipper", None)
        if shipper is None:
            shipper = self._build_state_shipper()
            self._state_shipper = shipper
        eff_pol = self.active_policy
        shipper.cptg_architecture = str(eff_pol.cptg_architecture)
        shipper.routing_mode = str(eff_pol.routing_mode)
        shipper.stream_threshold_bytes = int(getattr(self, "_nccl_stream_threshold_bytes", 64 * MIB))
        shipper.stream_chunk_bytes = int(getattr(self, "_nccl_stream_chunk_bytes", 64 * MIB))
        return shipper

    def _free_mem_bytes_for_gpu(self, gpu: int) -> int:
        try:
            return max(0, int(self.router.get_worker_state(gpu).kv_free_bytes))
        except Exception:
            return 0

    def _resident_alpha_for_gpu(self, gpu: int) -> float:
        try:
            return float(self.router.get_worker_state(gpu).expert_alpha)
        except Exception:
            return 1.0

    @staticmethod
    def _modality_sticky_enabled(eff_policy: EnginePolicyConfig) -> bool:
        """Enable bounded modality-sticky batching / eviction hysteresis under constrained expert co-paging."""
        env_ov = _env_bool_override("MORPHSERVE_MODALITY_STICKY_BATCHING")
        if env_ov is not None:
            return env_ov
        if eff_policy.gpu_queue_mode == "fcfs":
            return False
        return bool(
            eff_policy.cptg_architecture == "bridge_mllm_dit"
            and MorphServeClusterEngine._is_quota_constrained(eff_policy)
            and eff_policy.use_tripool_vmm
            and eff_policy.use_expert_pager
        )

    @staticmethod
    def _estimate_admission_peak_vram_split(
        eff_policy: EnginePolicyConfig,
        turn: InterleavedTurn,
        *,
        kv_bytes: int = 0,
        has_image: bool = False,
    ) -> tuple[int, int]:
        """Separate conservative estimates `(est_kv_bytes, est_pt_bytes)` for VMM Arena-1 KV vs PyTorch cap."""
        plan = str(turn.modality_plan)
        is_bridge = eff_policy.cptg_architecture == "bridge_mllm_dit"
        max_edge = max(int(turn.height), int(turn.width))
        if plan == "ar_only":
            if is_bridge:
                req = (768 if has_image else 384) * MIB
                return req, req
            return (512 if has_image else 256) * MIB, (768 if has_image else 384) * MIB
        if is_bridge:
            dit_act_mib = 3072 if max_edge >= 1024 else 1280
            cot_extra_mib = 384 if plan == "cot_then_dit" else 0
            req = (dit_act_mib + cot_extra_mib) * MIB
            return req, req
        # tight_mot (BAGEL): separate Arena-1 KV increment from PyTorch cap (activations + non-CoW cfg_text_ctx clone).
        use_cow = bool(getattr(eff_policy, "eff_use_cow_cfg", getattr(eff_policy, "use_module3_cow_loopback", False)))
        img_kv_delta_b = (384 * MIB) if has_image else 0
        est_kv_b = ((512 if max_edge >= 1024 else 256) * MIB) + img_kv_delta_b
        cfg_clone_pt_b = 0 if use_cow else (max(0, int(kv_bytes)) + img_kv_delta_b + 128 * MIB)
        act_pt_b = (5632 if max_edge >= 1024 else 1536) * MIB
        est_pt_b = act_pt_b + cfg_clone_pt_b
        if not bool(getattr(eff_policy, "use_tripool_vmm", False)):
            return est_pt_b, est_pt_b
        return est_kv_b, est_pt_b

    @staticmethod
    def _estimate_admission_peak_vram_bytes(
        eff_policy: EnginePolicyConfig,
        turn: InterleavedTurn,
        *,
        kv_bytes: int = 0,
        has_image: bool = False,
    ) -> int:
        """Conservative causal estimate of peak VRAM required to admit `turn` without CUDA OOM."""
        est_kv_b, est_pt_b = MorphServeClusterEngine._estimate_admission_peak_vram_split(
            eff_policy, turn, kv_bytes=kv_bytes, has_image=has_image
        )
        if eff_policy.cptg_architecture == "bridge_mllm_dit":
            return est_kv_b
        return max(est_kv_b, est_pt_b)

    def _pt_free_mem_bytes_for_gpu(self, gpu: int) -> int | None:
        pt_map = getattr(self, "_worker_pt_free_bytes", None)
        if not pt_map or int(gpu) not in pt_map:
            return None
        return max(0, int(pt_map[int(gpu)]))

    def _check_graceful_admission_gpu(
        self,
        eff_policy: EnginePolicyConfig,
        gpu: int,
        est_peak_b: int,
        *,
        can_reroute: bool,
        est_pt_b: int | None = None,
    ) -> tuple[bool, int, int]:
        """Check if `gpu` (or an eligible peer when `can_reroute`) has safe VMM KV AND PyTorch cap headroom."""
        ws_snap = self._router_worker_states()

        def _fits(g: int) -> tuple[bool, int]:
            ws = self._worker_state_from_snap(ws_snap, g)
            kv_avail = max(0, int(ws.kv_free_bytes)) if ws is not None else 0
            pt_avail = self._pt_free_mem_bytes_for_gpu(g)
            if est_pt_b is not None and pt_avail is not None:
                ok = (kv_avail >= est_peak_b) and (pt_avail >= est_pt_b)
                if ok:
                    return True, min(pt_avail, kv_avail)
                bottleneck = pt_avail if pt_avail < est_pt_b else kv_avail
                return False, bottleneck
            req = max(est_peak_b, est_pt_b) if (est_pt_b is not None and not bool(getattr(eff_policy, "kv_vmm_only", False))) else est_peak_b
            return kv_avail >= req, kv_avail

        ok0, avail_b = _fits(gpu)
        if ok0:
            return True, gpu, avail_b
        if can_reroute:
            best_g: int | None = None
            best_avail = -1
            with self._fut_lock:
                faulted = set(self._faulted_ranks.keys())
            for g in range(eff_policy.num_gpus):
                if g in faulted:
                    continue
                ok_g, g_avail = _fits(g)
                if ok_g and g_avail > best_avail:
                    best_g, best_avail = g, g_avail
            if best_g is not None:
                return True, best_g, best_avail
        return False, gpu, avail_b

    @staticmethod
    def _is_quota_constrained(eff_policy: EnginePolicyConfig) -> bool:
        return bool(
            (getattr(eff_policy, "gpu_memory_quota_mib", None) or 0.0) > 0.0
            or (
                getattr(eff_policy, "gpu_memory_fraction", None) is not None
                and float(getattr(eff_policy, "gpu_memory_fraction")) < 0.999
            )
        )

    @staticmethod
    def _speculative_loopback_enabled(eff_policy: EnginePolicyConfig) -> bool:
        """Gate Innovation 3 strictly to unconstrained MorphServe `tight_mot` + `dual_path` + GPU loopback."""
        if eff_policy.cptg_architecture != "tight_mot" or eff_policy.routing_mode != "dual_path" or not bool(eff_policy.eff_use_gpu_loopback):
            return False
        if MorphServeClusterEngine._is_quota_constrained(eff_policy):
            return False
        env_ov = _env_bool_override("MORPHSERVE_SPECULATIVE_LOOPBACK")
        if env_ov is not None:
            return env_ov
        return bool(getattr(eff_policy, "enable_speculative_loopback", False))

    def _schedule_speculative_loopback(self, rank: int, ctx_id: str) -> None:
        """Fire-and-forget lowest-priority think-time speculative feature prewarm (zero latency cost)."""
        with self._fut_lock:
            if int(rank) in self._faulted_ranks:
                return
        try:
            self.fleet.send(int(rank), {"op": "SPEC_LOOPBACK", "ctx_id": str(ctx_id), "expect_ack": False})
        except Exception:
            pass

    @staticmethod
    def _soft_role_affinity_enabled(eff_policy: EnginePolicyConfig) -> bool:
        """Gate Innovation 5B soft-role clustering strictly to constrained `bridge_mllm_dit` + `dual_path` (OFF by default)."""
        if eff_policy.cptg_architecture != "bridge_mllm_dit" or eff_policy.routing_mode != "dual_path" or int(eff_policy.num_gpus) < 2:
            return False
        if not MorphServeClusterEngine._is_quota_constrained(eff_policy):
            return False
        env_ov = _env_bool_override("MORPHSERVE_SOFT_ROLE_AFFINITY", "MORPHSERVE_ENABLE_SOFT_ROLE_AFFINITY")
        if env_ov is not None:
            return env_ov
        return bool(getattr(eff_policy, "enable_soft_role_affinity", False))

    def _record_soft_role_demand(self, kind: str, duration_ms: float) -> None:
        ctrl = self._soft_role_ctrl
        if ctrl is None:
            return
        now_s = time.perf_counter()
        ctrl.record_demand(kind, duration_ms, now_s)
        updated = ctrl.maybe_rebalance(now_s)
        if updated is not None:
            self.router.set_soft_roles(updated)

    @staticmethod
    def _work_stealing_enabled(eff_policy: EnginePolicyConfig) -> bool:
        """Gate Innovation 4 work-stealing strictly to MorphServe `dual_path` (C3 frozen-baseline fairness)."""
        if eff_policy.routing_mode != "dual_path" or int(eff_policy.num_gpus) <= 1:
            return False
        env_ov = _env_bool_override("MORPHSERVE_WORK_STEALING", "MORPHSERVE_ENABLE_WORK_STEALING")
        if env_ov is not None:
            return env_ov
        return bool(getattr(eff_policy, "enable_work_stealing", False))

    def _estimate_steal_morph_ms(self, eff_policy: EnginePolicyConfig, idle_gpu: int, spec: Mapping[str, Any]) -> float:
        """Causal morph cost estimate on `idle_gpu` for a stolen DiT/PREP waiter."""
        if str(spec.get("op_kind", "dit")) != "dit":
            return 0.0
        pool = getattr(self, "_work_steal_pool", None)
        ws = pool.current_worker_state(idle_gpu) if pool is not None else None
        if ws is not None:
            alpha = max(0.0, min(1.0, float(ws.expert_alpha)))
        else:
            try:
                alpha = max(0.0, min(1.0, float(self.router.get_worker_state(idle_gpu).expert_alpha)))
            except Exception:
                alpha = 1.0
        if alpha >= 0.99:
            return 0.0
        expert_b = float(default_operator_profile().expert_bytes(eff_policy.model_family))
        h2d_gbps = max(1.0, float(self.topo.effective_h2d_gbps(idle_gpu, 1)))
        raw_h2d_ms = ((1.0 - alpha) * expert_b / (h2d_gbps * 1e9)) * 1000.0
        return raw_h2d_ms * (0.30 if eff_policy.use_expert_pager else 1.0)

    def _build_gpu_locks(self, eff_policy: EnginePolicyConfig) -> list[MemorySlackGpuLock]:
        for lk in self._gpu_locks:
            if hasattr(lk, "close"):
                lk.close()
        locks: list[MemorySlackGpuLock] = []
        sticky_enabled = self._modality_sticky_enabled(eff_policy)
        for g in range(eff_policy.num_gpus):
            locks.append(
                MemorySlackGpuLock(
                    g, mode=eff_policy.gpu_queue_mode, max_wait_aging_ms=eff_policy.gpu_queue_max_aging_ms,
                    max_bypasses=eff_policy.gpu_queue_max_bypasses, free_mem_provider=self._free_mem_bytes_for_gpu,
                    peer_locks_provider=lambda _locks=locks: _locks,
                    modality_sticky_enabled=sticky_enabled,
                    resident_alpha_provider=self._resident_alpha_for_gpu,
                )
            )
        is_copaged_bridge = (eff_policy.cptg_architecture == "bridge_mllm_dit") and self._is_quota_constrained(eff_policy)

        def _can_steal_to(idle_gpu: int, spec: Mapping[str, Any]) -> bool:
            with self._fut_lock:
                if idle_gpu in self._faulted_ranks:
                    return False
            if self._inflight_ar_on_gpu.get(idle_gpu, 0) > 0:
                return False
            if is_copaged_bridge and str(spec.get("op_kind", "dit")) == "dit":
                ws = pool.current_worker_state(idle_gpu)
                if ws is not None:
                    if float(ws.expert_alpha) <= 0.01:
                        return False
                else:
                    try:
                        if float(self.router.get_worker_state(idle_gpu).expert_alpha) <= 0.01:
                            return False
                    except Exception:
                        return False
            return True

        steal_enabled = self._work_stealing_enabled(eff_policy)
        pool = ClusterWorkStealPool(
            locks, self.topo, free_mem_provider=self._free_mem_bytes_for_gpu,
            morph_cost_provider=lambda g, s: self._estimate_steal_morph_ms(eff_policy, g, s),
            can_steal_to_gpu=_can_steal_to,
            worker_states_provider=self._router_worker_states,
            enabled=steal_enabled,
        )
        self._work_steal_pool = pool
        if steal_enabled:
            for lk in locks:
                lk.set_on_idle_cb(pool.on_gpu_idle)

        if self._soft_role_affinity_enabled(eff_policy):
            self._soft_role_ctrl = SoftRoleAffinityController(int(eff_policy.num_gpus), self.topo)
            self.router.set_soft_roles(self._soft_role_ctrl.current_roles)
        else:
            self._soft_role_ctrl = None
            self.router.set_soft_roles({g: "" for g in range(int(eff_policy.num_gpus))})
        return locks

    def _reset_rank_runtime_state(self, n_gpus: int, *, rebuild_locks_policy: EnginePolicyConfig | None = None) -> None:
        if rebuild_locks_policy is not None:
            self._gpu_locks = self._build_gpu_locks(rebuild_locks_policy)
            self._xfer_locks = [asyncio.Lock() for _ in range(n_gpus)]
            self._dst_staging_sems = [asyncio.Semaphore(1) for _ in range(n_gpus)]
            self._compact_staging_sems = [asyncio.Semaphore(16) for _ in range(n_gpus)]
            self._ar_drained_events = [asyncio.Event() for _ in range(n_gpus)]
            for ev in self._ar_drained_events:
                ev.set()
        self._inflight_ar_on_gpu = {g: 0 for g in range(n_gpus)}
        self._active_dit_ranks = {g: 0 for g in range(n_gpus)}
        self._active_dit_heights = {g: [] for g in range(n_gpus)}
        self._active_dit_slo_critical = {g: 0 for g in range(n_gpus)}
        self._active_dit_slack_budget_ms = {g: None for g in range(n_gpus)}
        self._active_dit_est_end_ms = {g: None for g in range(n_gpus)}
        self._active_dit_gen = {g: 0 for g in range(n_gpus)}
        self._active_preemptions = {g: 0 for g in range(n_gpus)}

    def _ensure_async_primitives(self, eff_policy: EnginePolicyConfig | None = None) -> None:
        pol = eff_policy or self.policy
        n = pol.num_gpus
        if len(self._gpu_locks) != n:
            self._gpu_locks = self._build_gpu_locks(pol)
        if len(self._xfer_locks) != n:
            self._xfer_locks = [asyncio.Lock() for _ in range(n)]
        if len(self._dst_staging_sems) != n:
            self._dst_staging_sems = [asyncio.Semaphore(1) for _ in range(n)]
        if len(self._compact_staging_sems) != n:
            self._compact_staging_sems = [asyncio.Semaphore(16) for _ in range(n)]
        if len(self._ar_drained_events) != n:
            self._ar_drained_events = [asyncio.Event() for _ in range(n)]
            for ev in self._ar_drained_events:
                ev.set()

    def _schedule_bg_op(self, rank: int, ctx_id: str, payload: dict[str, Any]) -> None:
        key = (int(rank), str(ctx_id))
        prev = self._pending_bg_releases.get(key)

        async def _run() -> None:
            if prev is not None and not prev.done():
                try:
                    await prev
                except Exception:
                    pass
            try:
                await self._rpc(int(rank), payload)
            except Exception:
                pass
            finally:
                if self._pending_bg_releases.get(key) is task:
                    self._pending_bg_releases.pop(key, None)

        task = asyncio.create_task(_run())
        self._pending_bg_releases[key] = task

    def _schedule_bg_release_ctx(self, rank: int, ctx_id: str) -> None:
        self._schedule_bg_op(rank, ctx_id, {"op": "RELEASE_CTX", "ctx_id": str(ctx_id)})

    def _schedule_bg_unpin_stream_ctx(self, rank: int, ctx_id: str, *, stream_id: str | None = None, release_ctx: bool = False) -> None:
        payload: dict[str, Any] = {"op": "UNPIN_STREAM_CTX", "ctx_id": str(ctx_id), "release_ctx": bool(release_ctx)}
        if stream_id is not None:
            payload["stream_id"] = str(stream_id)
        self._schedule_bg_op(rank, ctx_id, payload)

    async def _await_bg_release_ctx(self, rank: int, ctx_id: str) -> None:
        task = self._pending_bg_releases.get((int(rank), str(ctx_id)))
        if task is not None and not task.done():
            try:
                await task
            except Exception:
                pass

    async def _drain_bg_releases(self) -> None:
        while self._pending_bg_releases:
            await asyncio.gather(*list(self._pending_bg_releases.values()), return_exceptions=True)

    async def _drain_bg_releases_for_ctxs(self, ctx_ids: set[str]) -> None:
        if not ctx_ids:
            return
        while True:
            matching = [t for (_, cid), t in list(self._pending_bg_releases.items()) if cid in ctx_ids and not t.done()]
            if not matching:
                break
            await asyncio.gather(*matching, return_exceptions=True)

    def start(self) -> dict[str, Any]:
        if self._started:
            return {}
        if not getattr(self, "_ctrl_handle", 0):
            self._ctrl_handle = self._create_ctrl_handle(self.policy)
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        with self._fut_lock:
            self._faulted_ranks.clear()
        # For multi-GPU `vae_batch_size >= 2` with Arena-3 expert paging, prefer shared NUMA host mirrors
        # (2 x 12.25 GiB across 8 GPUs instead of 8 x 12.25 GiB per-rank lazy mirrors) unless overridden.
        override_lazy_mirror = bool(
            int(getattr(self, "vae_batch_size", 1) or 1) >= 2
            and bool(getattr(self.policy, "use_expert_pager", False))
            and int(self.policy.num_gpus) >= 2
            and os.environ.get("MORPHSERVE_LAZY_HOST_MIRROR") is None
            and getattr(self.policy, "lazy_host_mirror", None) is None
        )
        if (
            override_lazy_mirror
            and hasattr(self.fleet, "lazy_host_mirror")
            and getattr(self.fleet, "lazy_host_mirror", None) is None
        ):
            self.fleet.lazy_host_mirror = False
        try:
            init_summary = self.fleet.start(on_ack=self._handle_worker_ack, on_worker_fault=self._handle_worker_fault)
        except BaseException:
            try:
                self.fleet.shutdown()
            except Exception:
                pass
            raise
        self._active_policy = self.policy
        self.host_shmem_delta_gib = float(init_summary.get("host_shmem_delta_gib", 0.0))
        self._init_router_workers_from_acks(init_summary.get("workers") or {}, reset_capabilities=True)
        self._reset_rank_runtime_state(self.policy.num_gpus)
        self._started = True
        return init_summary

    async def _rpc(self, rank: int, payload: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
        r = int(rank)
        loop = asyncio.get_running_loop()
        cid = payload.get("cmd_id") or self._next_cmd_id()
        payload = dict(payload, cmd_id=cid)
        fut: asyncio.Future = loop.create_future()
        with self._fut_lock:
            fault = self._faulted_ranks.get(r)
            if fault is not None:
                raise RuntimeError(f"worker rank {r} faulted prior to {payload.get('op')}: {fault}")
            self._pending_futures[cid] = (r, loop, fut)
        try:
            self.fleet.send(r, payload)
            res = await asyncio.wait_for(fut, timeout=timeout_s)
        except BaseException:
            with self._fut_lock:
                self._pending_futures.pop(cid, None)
            raise
        self._sync_worker_telemetry(r, res)
        if res.get("status") == "error":
            err_txt = str(res.get("error", ""))
            if "cuda" in err_txt.lower():
                self.router.update_worker_telemetry(r, expert_alpha=0.0, kv_free_bytes=0)
            raise RuntimeError(f"worker rank {r} error on {payload.get('op')}: {err_txt}\n{res.get('traceback', '')}")
        return res

    def _gpu_busy_map(self) -> dict[int, bool]:
        return {g: ((g < len(self._gpu_locks) and self._gpu_locks[g].locked()) or self._inflight_ar_on_gpu.get(g, 0) > 0) for g in range(self.policy.num_gpus)}

    @staticmethod
    def _supports_mid_dit_preemption(eff_policy: EnginePolicyConfig) -> bool:
        return str(eff_policy.preemption_mode) != "non_preemptive"

    def _feasible_wait_map(self, eff_policy: EnginePolicyConfig, *, session_slo_intact: bool = True) -> dict[int, float]:
        if eff_policy.gpu_queue_mode == "fcfs" or (not session_slo_intact) or len(self._gpu_locks) != eff_policy.num_gpus:
            return {}
        now_ms, out = time.perf_counter() * 1000.0, {}
        ws_snap: Mapping[int, WorkerState] | None = None
        snap_fetched = False
        for g in range(eff_policy.num_gpus):
            wait_ms = self._gpu_locks[g].feasible_wait_ms(now_ms)
            inflight_ar = self._inflight_ar_on_gpu.get(g, 0)
            if inflight_ar > 0 and not self._gpu_locks[g].locked():
                if not snap_fetched:
                    ws_snap = self._router_worker_states()
                    snap_fetched = True
                ws_g = self._worker_state_from_snap(ws_snap, g)
                q_wait = float(ws_g.queue_wait_ms) if ws_g is not None else 0.0
                wait_ms += max(250.0, min(max(0.0, q_wait), float(inflight_ar) * 1800.0))
            out[g] = wait_ms
        return out

    def _active_dit_height_map(self) -> dict[int, int]:
        heights_map = getattr(self, "_active_dit_heights", None) or {}
        return {g: max(hs) for g, hs in heights_map.items() if hs}

    def _pick_initial_gpu(self, eff_policy: EnginePolicyConfig, modality_plan: str, *, session_slo_intact: bool = True) -> int:
        return self.router.select_initial_gpu(
            num_gpus=eff_policy.num_gpus, routing_mode=eff_policy.routing_mode,
            preemption_mode=eff_policy.preemption_mode if self._supports_mid_dit_preemption(eff_policy) else "non_preemptive",
            static_und_ranks=eff_policy.static_und_ranks, modality_plan=modality_plan,
            gpu_busy=self._gpu_busy_map(), active_dit_ranks=self._active_dit_ranks,
            active_preemptions=self._active_preemptions, max_preemptions_per_gpu=4,
            architecture=eff_policy.cptg_architecture,
            feasible_queue_wait_ms=self._feasible_wait_map(eff_policy, session_slo_intact=session_slo_intact),
            active_dit_slo_critical=self._active_dit_slo_critical,
            active_dit_height=self._active_dit_height_map(),
        )

    def _pick_oom_retry_gpu(self, eff_policy: EnginePolicyConfig, failed_gpu: int) -> int:
        return self.router.select_oom_retry_gpu(
            num_gpus=eff_policy.num_gpus, routing_mode=eff_policy.routing_mode,
            static_und_ranks=eff_policy.static_und_ranks, failed_gpu=failed_gpu, gpu_busy=self._gpu_busy_map(),
        )

    def _plan_turn_transition(
        self,
        ctrl_handle: int,
        *,
        session_id: str,
        base_ctx_id: str,
        turn_idx: int,
        attempt: int,
        src_gpu: int,
        state_bytes: int,
        modality_plan: str,
        height: int,
        dit_steps: int,
        now_ms: float,
        src_lock_held: bool = False,
        feasible_queue_wait_ms: Mapping[int, float] | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "session_id": str(session_id), "base_ctx_id": str(base_ctx_id), "turn_idx": int(turn_idx), "attempt": int(attempt),
            "src_gpu": int(src_gpu), "state_bytes": int(state_bytes), "modality_plan": str(modality_plan),
            "height": int(height), "dit_steps": int(dit_steps), "now_ms": float(now_ms),
            "gpu_busy": {str(k): bool(v) for k, v in self._gpu_busy_map().items()}, "src_lock_held": bool(src_lock_held),
        }
        if feasible_queue_wait_ms:
            req["feasible_queue_wait_ms"] = {str(k): float(v) for k, v in feasible_queue_wait_ms.items()}
        return ctrl_op(ctrl_handle, "plan_turn_transition", req, lib=self._lib)

    def _evaluate_session_slos(
        self,
        eff_policy: EnginePolicyConfig,
        *,
        ar_ttfts_ms: list[float],
        ar_tpots_ms: list[float],
        ar_turn_tpots_ms: list[list[float]],
        dit_turns_ms: list[float],
        dit_turn_heights: list[int],
        dit_turn_steps: list[int],
        ar_turn_has_image: list[bool] | None = None,
        ar_turn_num_images: list[int] | None = None,
        ar_turn_image_res: list[int] | None = None,
        turn_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "ar_ttfts_ms": [float(x) for x in ar_ttfts_ms], "ar_tpots_ms": [float(x) for x in ar_tpots_ms],
            "ar_turn_tpots_ms": [[float(v) for v in row] for row in ar_turn_tpots_ms],
            "dit_turns_ms": [float(x) for x in dit_turns_ms],
            "dit_heights": [int(h) for h in dit_turn_heights], "dit_turn_heights": [int(h) for h in dit_turn_heights],
            "dit_steps": [int(st) for st in dit_turn_steps], "dit_turn_steps": [int(st) for st in dit_turn_steps],
            "slo_time_scale": 1.0,
        }
        if ar_turn_has_image is not None:
            req["ar_turn_has_image"] = [bool(x) for x in ar_turn_has_image]
        if ar_turn_num_images is not None:
            req["ar_turn_num_images"] = [int(x) for x in ar_turn_num_images]
        if ar_turn_image_res is not None:
            req["ar_turn_image_res"] = [int(x) for x in ar_turn_image_res]
        if turn_records is not None:
            req["turn_records"] = turn_records
        return control_rpc("ctrl.evaluate_session_slos", {"policy": eff_policy.to_dict(), "req": req}, lib=self._lib)

    async def _execute_ar_phase(
        self,
        eff_policy: EnginePolicyConfig,
        resident_gpu: int,
        ctx_id: str,
        turn: InterleavedTurn,
        prepare_for_dit: bool,
        use_prev_image: bool = False,
        prev_image_path: str | None = None,
        *,
        vlm_history: list[list[str]] | None = None,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        sunk_compute_ms: float = 0.0,
        extra_args: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        op_prof = default_operator_profile()
        if eff_policy.model_family == "internvl_u":
            est_ar_ms = op_prof.ar_prefill_ms + op_prof.ar_tpot_ms * max(1, min(turn.max_ar_tokens, 48))
        else:
            est_ar_ms = op_prof.ar_tpot_ms * max(1, min(turn.max_ar_tokens, 32)) + (400.0 if (turn.image_paths or use_prev_image) else 0.0)

        ar_has_img = bool(turn.image_paths or use_prev_image)
        ar_num_img = len(turn.image_paths) + (1 if use_prev_image else 0)
        ar_budget_ms_cached: float | None = None

        def _ar_budget_ms() -> float:
            nonlocal ar_budget_ms_cached
            if ar_budget_ms_cached is None:
                ar_budget_ms_cached = float(
                    eff_policy.ar_ttft_slo_for(has_image=ar_has_img, num_images=ar_num_img, image_res=max(turn.height, turn.width))
                )
            return ar_budget_ms_cached

        base_cmd: dict[str, Any] = {
            "ctx_id": ctx_id, "prompt": turn.prompt, "image_paths": turn.image_paths,
            "use_prev_image": bool(use_prev_image), "prev_image_path": prev_image_path,
            "max_ar_tokens": turn.max_ar_tokens, "prepare_for_dit": prepare_for_dit,
            **({"vlm_history": vlm_history} if vlm_history else {}),
        }
        _merge_safe_extra_args(base_cmd, extra_args)

        dit_slo_guard_on = bool(getattr(eff_policy, "enable_dit_slo_preempt_guard", False))
        active_dit_slack = self._active_dit_slack_budget_ms.get(resident_gpu) if dit_slo_guard_on else None
        track_dyn_slack = bool(self._supports_mid_dit_preemption(eff_policy))
        use_dyn_slack = bool(dit_slo_guard_on and track_dyn_slack)
        is_quota_bridge_vmm = bool(
            eff_policy.cptg_architecture == "bridge_mllm_dit"
            and self._is_quota_constrained(eff_policy)
            and bool(getattr(eff_policy, "use_tripool_vmm", False))
            and bool(getattr(eff_policy, "use_expert_pager", False))
        )
        vmm_handoff_ms = 2400.0 if is_quota_bridge_vmm else 0.0
        dit_slack_ok = True
        if active_dit_slack is not None:
            active_pre = self._active_preemptions.get(resident_gpu, 0)
            if use_dyn_slack:
                dit_slack_ok = active_dit_slack >= (est_ar_ms + vmm_handoff_ms + 1500.0 + active_pre * 1200.0)
            elif eff_policy.cptg_architecture == "tight_mot":
                dit_slack_ok = active_dit_slack >= (est_ar_ms + 1500.0 + active_pre * 1200.0)
            if not dit_slack_ok:
                self._active_dit_slo_critical[resident_gpu] = 2
                est_end_map = getattr(self, "_active_dit_est_end_ms", None)
                est_end = est_end_map.get(resident_gpu) if est_end_map is not None else None
                ar_budget_ms = max(0.0, _ar_budget_ms())
                max_defer_ms = (
                    min(3500.0, 0.50 * ar_budget_ms)
                    if bool(session_slo_intact)
                    else min(5000.0, 0.80 * ar_budget_ms)
                )
                if est_end is not None:
                    now_ms = time.perf_counter() * 1000.0
                    if float(est_end) <= now_ms and self._active_dit_ranks.get(resident_gpu, 0) > 0:
                        rem_dit_ms = max(max_defer_ms + 1.0, 5000.0)
                    else:
                        rem_dit_ms = max(0.0, float(est_end) - now_ms)
                else:
                    rem_dit_ms = 0.0
                if rem_dit_ms > max_defer_ms:
                    dit_slack_ok = True
        can_preempt = (
            self._supports_mid_dit_preemption(eff_policy)
            and (self._gpu_locks[resident_gpu].locked() or self._active_dit_ranks.get(resident_gpu, 0) > 0)
            and self._active_preemptions.get(resident_gpu, 0) < 4
            and dit_slack_ok
        )
        if can_preempt:
            self._active_preemptions[resident_gpu] += 1
            self.router.set_colocated_ar_count(resident_gpu, self._active_preemptions[resident_gpu])
            gen_tok = self._active_dit_gen.get(resident_gpu, 0)
            reserved_slack = 0.0
            if track_dyn_slack and self._active_dit_slack_budget_ms.get(resident_gpu) is not None:
                reserved_slack = est_ar_ms + vmm_handoff_ms
                rem_slack = float(self._active_dit_slack_budget_ms[resident_gpu]) - reserved_slack
                self._active_dit_slack_budget_ms[resident_gpu] = rem_slack
                if dit_slo_guard_on:
                    self._active_dit_slo_critical[resident_gpu] = (
                        2 if rem_slack < (1500.0 + vmm_handoff_ms) else (1 if rem_slack < (6000.0 + vmm_handoff_ms) else 0)
                    )
            t_pre0 = time.perf_counter()
            est_end_map = getattr(self, "_active_dit_est_end_ms", None)
            reserved_end_shift = 0.0
            if est_end_map is not None and est_end_map.get(resident_gpu) is not None:
                if float(est_end_map[resident_gpu]) > t_pre0 * 1000.0:
                    reserved_end_shift = reserved_slack if reserved_slack > 0.0 else (est_ar_ms + vmm_handoff_ms)
                    est_end_map[resident_gpu] = float(est_end_map[resident_gpu]) + reserved_end_shift
            ar_res: dict[str, Any] = {}
            try:
                cmd = dict(base_cmd, op="EXEC_AR_PREEMPT", tpot_slo_ms=eff_policy.ar_tpot_slo_ms)
                if eff_policy.gpu_queue_mode != "fcfs":
                    cmd.update(_slo_intact=bool(session_slo_intact), _slo_budget_ms=_ar_budget_ms())
                ar_res = await self._rpc(resident_gpu, cmd)
            finally:
                dt_pre_ms = max(0.0, (time.perf_counter() - t_pre0) * 1000.0)
                was_mid_dit_fin = bool(ar_res.get("preempted_mid_dit", True)) and ar_res.get("status") == "ok"
                actual_charge = 0.0
                if was_mid_dit_fin:
                    batched_w = max(1, int(ar_res.get("batched_width", 1) or 1))
                    raw_ar_compute = float(ar_res.get("ar_compute_ms") or 0.0)
                    if math.isfinite(raw_ar_compute) and raw_ar_compute > 0.0:
                        actual_charge = raw_ar_compute + vmm_handoff_ms
                    else:
                        actual_charge = min(dt_pre_ms / float(batched_w), est_ar_ms) + vmm_handoff_ms
                same_dit_gen = self._active_dit_gen.get(resident_gpu, 0) == gen_tok
                if (
                    track_dyn_slack
                    and reserved_slack > 0.0
                    and same_dit_gen
                    and self._active_dit_slack_budget_ms.get(resident_gpu) is not None
                ):
                    if was_mid_dit_fin:
                        rem_slack = float(self._active_dit_slack_budget_ms[resident_gpu]) + reserved_slack - actual_charge
                    else:
                        rem_slack = float(self._active_dit_slack_budget_ms[resident_gpu]) + reserved_slack
                    self._active_dit_slack_budget_ms[resident_gpu] = rem_slack
                    if dit_slo_guard_on:
                        self._active_dit_slo_critical[resident_gpu] = (
                            2 if rem_slack < (1500.0 + vmm_handoff_ms) else (1 if rem_slack < (6000.0 + vmm_handoff_ms) else 0)
                        )
                if (
                    reserved_end_shift > 0.0
                    and same_dit_gen
                    and est_end_map is not None
                    and est_end_map.get(resident_gpu) is not None
                ):
                    est_end_map[resident_gpu] = (
                        float(est_end_map[resident_gpu]) - reserved_end_shift + (actual_charge if was_mid_dit_fin else 0.0)
                    )
                self._active_preemptions[resident_gpu] = max(0, self._active_preemptions[resident_gpu] - 1)
                self.router.set_colocated_ar_count(resident_gpu, self._active_preemptions[resident_gpu])
            was_mid_dit = bool(ar_res.get("preempted_mid_dit", True)) and ar_res.get("status") == "ok"
            if ar_res.get("status") == "ok":
                ar_res = dict(ar_res, queue_ms=round(float(ar_res.get("queue_ms", 0.0)), 2))
            return ar_res, was_mid_dit

        t_enq = time.perf_counter()
        self.router.reserve_ar_queue(resident_gpu, est_ar_ms)
        try:
            if self._gpu_locks[resident_gpu].locked():
                await self._gpu_locks[resident_gpu].acquire(
                    est_mem_bytes=0,
                    est_exec_ms=est_ar_ms,
                    slo_deadline_ms=t_enq * 1000.0 + _ar_budget_ms(),
                    op_priority=0,
                    session_slo_intact=session_slo_intact,
                    completed_turns=completed_turns,
                    sunk_compute_ms=sunk_compute_ms,
                    op_kind="ar",
                )
                try:
                    coord_q_ms = max(0.0, (time.perf_counter() - t_enq) * 1000.0)
                    self._inflight_ar_on_gpu[resident_gpu] = self._inflight_ar_on_gpu.get(resident_gpu, 0) + 1
                    self._ar_drained_events[resident_gpu].clear()
                finally:
                    self._gpu_locks[resident_gpu].release()
            else:
                coord_q_ms = max(0.0, (time.perf_counter() - t_enq) * 1000.0)
                self._inflight_ar_on_gpu[resident_gpu] = self._inflight_ar_on_gpu.get(resident_gpu, 0) + 1
                self._ar_drained_events[resident_gpu].clear()
            try:
                cmd = dict(base_cmd, op="EXEC_AR")
                if eff_policy.gpu_queue_mode != "fcfs":
                    cmd.update(_slo_intact=bool(session_slo_intact), _slo_budget_ms=max(0.0, _ar_budget_ms() - coord_q_ms))
                ar_res = await self._rpc(resident_gpu, cmd)
            finally:
                rem = max(0, self._inflight_ar_on_gpu.get(resident_gpu, 1) - 1)
                self._inflight_ar_on_gpu[resident_gpu] = rem
                if rem == 0:
                    self._ar_drained_events[resident_gpu].set()
                    pool = getattr(self, "_work_steal_pool", None)
                    if pool is not None:
                        pool.on_gpu_idle(resident_gpu)
            if ar_res.get("status") == "ok":
                ar_res = dict(ar_res, ttft_ms=round(float(ar_res.get("ttft_ms", 0.0)) + coord_q_ms, 2), queue_ms=round(coord_q_ms + float(ar_res.get("queue_ms", 0.0)), 2))
            return ar_res, False
        finally:
            self.router.release_ar_queue(resident_gpu, est_ar_ms)

    async def _acquire_exclusive_gpu(
        self,
        gpu: int,
        *,
        est_mem_bytes: int = 0,
        est_exec_ms: float = 0.0,
        slo_deadline_ms: float = 0.0,
        op_priority: int = 1,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        sunk_compute_ms: float = 0.0,
        state_bytes: int = 0,
        src_gpu: int = -1,
        op_kind: str = "dit",
    ) -> None:
        await self._gpu_locks[gpu].acquire(
            est_mem_bytes=est_mem_bytes, est_exec_ms=est_exec_ms, slo_deadline_ms=slo_deadline_ms,
            op_priority=op_priority, session_slo_intact=session_slo_intact, completed_turns=completed_turns,
            sunk_compute_ms=sunk_compute_ms, state_bytes=state_bytes, src_gpu=src_gpu, op_kind=op_kind,
        )
        try:
            await self._ar_drained_events[gpu].wait()
        except BaseException:
            self._gpu_locks[gpu].release()
            raise

    async def _acquire_exclusive_gpu_stealable(
        self,
        gpu: int,
        *,
        est_mem_bytes: int = 0,
        est_exec_ms: float = 0.0,
        slo_deadline_ms: float = 0.0,
        op_priority: int = 1,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        sunk_compute_ms: float = 0.0,
        state_bytes: int = 0,
        src_gpu: int = -1,
        stealable: bool = False,
        op_kind: str = "dit",
    ) -> int:
        granted_gpu = await self._gpu_locks[gpu].acquire_with_steal(
            est_mem_bytes=est_mem_bytes, est_exec_ms=est_exec_ms, slo_deadline_ms=slo_deadline_ms,
            op_priority=op_priority, session_slo_intact=session_slo_intact, completed_turns=completed_turns,
            sunk_compute_ms=sunk_compute_ms, state_bytes=state_bytes, src_gpu=src_gpu,
            stealable=stealable, op_kind=op_kind,
        )
        try:
            await self._ar_drained_events[granted_gpu].wait()
        except BaseException:
            self._gpu_locks[granted_gpu].release()
            raise
        return int(granted_gpu)

    @asynccontextmanager
    async def _nccl_transfer_guard(
        self,
        src_gpu: int,
        dst_gpu: int,
        ctx_id: str,
        new_ctx_id: str,
        include_cfg_dup: bool,
        *,
        release_src_ctx: bool = True,
        defer_src_release: bool = False,
        src_lock_held: bool = False,
        dst_lock_held: bool = False,
        est_state_bytes: int = 0,
        dst_est_mem_bytes: int = 0,
        dst_est_exec_ms: float = 0.0,
        dst_slo_deadline_ms: float = 0.0,
        dst_op_priority: int = 1,
        dst_session_slo_intact: bool = True,
        dst_completed_turns: int = 0,
        dst_sunk_compute_ms: float = 0.0,
        force_stream_transfer: bool = False,
        abort_on_src_lock_needed: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Delegate decoupled NCCL transfer to `ClusterStateShipper`."""
        self._ensure_async_primitives()
        async with self._get_state_shipper().nccl_transfer_guard(
            src_gpu,
            dst_gpu,
            ctx_id,
            new_ctx_id,
            include_cfg_dup,
            release_src_ctx=release_src_ctx,
            defer_src_release=defer_src_release,
            src_lock_held=src_lock_held,
            dst_lock_held=dst_lock_held,
            est_state_bytes=est_state_bytes,
            dst_est_mem_bytes=dst_est_mem_bytes,
            dst_est_exec_ms=dst_est_exec_ms,
            dst_slo_deadline_ms=dst_slo_deadline_ms,
            dst_op_priority=dst_op_priority,
            dst_session_slo_intact=dst_session_slo_intact,
            dst_completed_turns=dst_completed_turns,
            dst_sunk_compute_ms=dst_sunk_compute_ms,
            force_stream_transfer=force_stream_transfer,
            abort_on_src_lock_needed=abort_on_src_lock_needed,
        ) as ship:
            yield ship

    async def _maybe_escape_tight_mot_ar(
        self,
        *,
        eff_policy: EnginePolicyConfig,
        sess_id: str,
        turn_idx: int,
        attempt: int,
        resident_gpu: int,
        ctx_id: str,
        kv_bytes: int,
        turn: InterleavedTurn,
        ar_has_img: bool,
        ar_num_img: int,
        ar_image_res: int,
        session_slo_intact: bool,
        sunk_compute_ms: float,
        ar_use_prev_img: bool = False,
    ) -> tuple[int, str, bool, float, float, int]:
        """Escape a congested `resident_gpu` on `turn_idx > 0` AR via lockless background streaming NCCL."""
        if (
            eff_policy.routing_mode != "dual_path"
            or int(eff_policy.num_gpus) < 2
            or int(turn_idx) <= 0
            or int(kv_bytes) <= 0
            or str(getattr(eff_policy, "kv_eviction_mode", "swap")) == "recompute"
        ):
            return resident_gpu, ctx_id, False, 0.0, 0.0, kv_bytes

        src = int(resident_gpu)
        active_pre_src = int(self._active_preemptions.get(src, 0))
        dit_cnt_src = int(self._active_dit_ranks.get(src, 0))
        dit_h_src = max((getattr(self, "_active_dit_heights", None) or {}).get(src, ()) or [0])
        inflight_ar_src = int(self._inflight_ar_on_gpu.get(src, 0))
        src_locked = bool(self._gpu_locks[src].locked())

        # Compute causal staying penalty on `src`: only escape under true multi-AR contention so
        # low-QPS sessions keep in-HBM `SpeculativeLoopbackCache` (`ar_use_prev_img`) and leave
        # idle peer GPUs free for incoming DiTs.
        stay_penalty_ms = 0.0
        if (src_locked or dit_cnt_src > 0) and active_pre_src >= 4:
            stay_penalty_ms = 5000.0
        elif not ar_use_prev_img:
            if dit_cnt_src > 0 and active_pre_src >= 3:
                stay_penalty_ms = 900.0
            elif dit_cnt_src > 0 and ar_has_img and active_pre_src >= 2 and dit_h_src >= 1024:
                stay_penalty_ms = 700.0
            elif dit_cnt_src == 0 and inflight_ar_src >= 3:
                stay_penalty_ms = 500.0
        if stay_penalty_ms <= 0.0:
            return resident_gpu, ctx_id, False, 0.0, 0.0, kv_bytes

        is_quota = self._is_quota_constrained(eff_policy)
        req_kv_headroom = max(256 * MIB, int(kv_bytes) + ((640 if is_quota else 384) * MIB))
        allow_light_non_idle = active_pre_src >= 4
        best_dst: int | None = None
        best_ship_ms = float("inf")
        ws_snap = self._router_worker_states()

        for dst in self.topo.peer_candidates(src, prefer_same_half=True):
            if int(dst) >= int(eff_policy.num_gpus):
                continue
            if int(kv_bytes) > 128 * MIB and not self.topo.same_node(src, dst):
                continue
            if not self._supports_stream_transfer(src, dst):
                continue
            if self._gpu_locks[dst].locked() or self._active_dit_ranks.get(dst, 0) > 0 or self._active_preemptions.get(dst, 0) > 0:
                continue
            dst_inflight_ar = int(self._inflight_ar_on_gpu.get(dst, 0))
            if dst_inflight_ar > (1 if allow_light_non_idle else 0):
                continue
            w_dst = self._worker_state_from_snap(ws_snap, dst)
            if w_dst is None:
                continue
            if float(w_dst.queue_wait_ms) > (300.0 if allow_light_non_idle else 1.0):
                continue
            if int(w_dst.kv_free_bytes) < req_kv_headroom:
                continue
            bw_gbps = max(1.0, float(self.topo.effective_p2p_gbps(src, dst)))
            est_ship_ms = (float(kv_bytes) / (bw_gbps * 1e9)) * 1000.0 + float(self.topo.handoff_ms(src, dst)) + 20.0
            if est_ship_ms + 80.0 < stay_penalty_ms and est_ship_ms < best_ship_ms:
                best_dst = int(dst)
                best_ship_ms = est_ship_ms
                if dst_inflight_ar == 0 and self.topo.same_half(src, dst):
                    break

        if best_dst is None:
            return resident_gpu, ctx_id, False, 0.0, 0.0, kv_bytes

        op_prof = default_operator_profile()
        est_ar_ms = op_prof.ar_tpot_ms * max(1, min(turn.max_ar_tokens, 32)) + (400.0 if ar_has_img else 0.0)
        ar_dl_ms = time.perf_counter() * 1000.0 + float(
            eff_policy.ar_ttft_slo_for(has_image=ar_has_img, num_images=ar_num_img, image_res=max(ar_image_res, 512))
        )
        new_cid = f"{sess_id}__ar_esc_t{turn_idx}_a{attempt}_g{best_dst}"
        reserved_b = max(0, int(kv_bytes))
        self.router.reserve_kv_bytes(best_dst, reserved_b)
        kv_rel = False
        try:
            async with self._nccl_transfer_guard(
                src,
                best_dst,
                ctx_id,
                new_cid,
                include_cfg_dup=False,
                release_src_ctx=True,
                defer_src_release=True,
                src_lock_held=False,
                dst_lock_held=False,
                est_state_bytes=reserved_b,
                dst_est_mem_bytes=reserved_b + (256 * MIB),
                dst_est_exec_ms=est_ar_ms,
                dst_slo_deadline_ms=ar_dl_ms,
                dst_op_priority=0,
                dst_session_slo_intact=session_slo_intact,
                dst_completed_turns=turn_idx,
                dst_sunk_compute_ms=sunk_compute_ms,
                force_stream_transfer=True,
                abort_on_src_lock_needed=True,
            ) as ship:
                self.router.release_kv_reservation(
                    best_dst,
                    reserved_b,
                    latest_kv_free_bytes=ship.get("kv_free_bytes"),
                    telemetry_seq=ship.get("telemetry_seq"),
                )
                kv_rel = True
                if ship.get("status") == "ok":
                    return (
                        best_dst,
                        new_cid,
                        True,
                        float(ship.get("kv_transfer_ms", ship.get("ship_ms", 0.0))),
                        float(ship.get("queue_ms", 0.0)),
                        int(ship.get("bytes", kv_bytes)),
                    )
        except Exception:
            if not kv_rel:
                self.router.release_kv_reservation(best_dst, reserved_b)
            return resident_gpu, ctx_id, False, 0.0, 0.0, kv_bytes
        finally:
            if not kv_rel:
                self.router.release_kv_reservation(best_dst, reserved_b)
        return resident_gpu, ctx_id, False, 0.0, 0.0, kv_bytes

    async def _ship_shm(
        self,
        src_gpu: int,
        dst_gpu: int,
        ctx_id: str,
        new_ctx_id: str,
        *,
        include_cfg_dup: bool = True,
        release_src_ctx: bool = True,
        src_lock_held: bool = False,
        dst_est_mem_bytes: int = 0,
        dst_est_exec_ms: float = 0.0,
        dst_slo_deadline_ms: float = 0.0,
        dst_op_priority: int = 1,
    ) -> dict[str, Any]:
        """Delegate same-node SHM fallback state transfer to `ClusterStateShipper`."""
        self._ensure_async_primitives()
        return await self._get_state_shipper().ship_shm(
            src_gpu,
            dst_gpu,
            ctx_id,
            new_ctx_id,
            include_cfg_dup=include_cfg_dup,
            release_src_ctx=release_src_ctx,
            src_lock_held=src_lock_held,
            dst_est_mem_bytes=dst_est_mem_bytes,
            dst_est_exec_ms=dst_est_exec_ms,
            dst_slo_deadline_ms=dst_slo_deadline_ms,
            dst_op_priority=dst_op_priority,
        )

    async def _exec_dit_on_locked_gpu(
        self,
        dst_gpu: int,
        dit_ctx_id: str,
        turn: InterleavedTurn,
        turn_idx: int,
        *,
        save_tmp: str | None,
        ephemeral_gen_ctx: bool,
        needs_return_ship: bool,
        slo_critical: bool = False,
        dit_slo_intact: bool = False,
        dit_slo_slack_ms: float = 0.0,
        est_dit_ms: float = 0.0,
        guard_enabled: bool | None = None,
        live_dit_slack_ms: float | None = None,
        seed: int | None = None,
        extra_args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        eff_guard = bool(getattr(self.policy, "enable_dit_slo_preempt_guard", False)) if guard_enabled is None else bool(guard_enabled)
        if not eff_guard:
            dit_slo_intact = False
            dit_slo_slack_ms = 0.0
            slo_critical = False
        dit_height = int(turn.height)
        eff_est_dit_ms = float(est_dit_ms)
        eff_slack_ms = float(dit_slo_slack_ms)
        has_live_sl = live_dit_slack_ms is not None and math.isfinite(float(live_dit_slack_ms))
        live_sl_ms = float(live_dit_slack_ms) if has_live_sl else None
        if not hasattr(self, "_active_dit_heights"):
            self._active_dit_heights = {}
        if not hasattr(self, "_active_dit_est_end_ms"):
            self._active_dit_est_end_ms = {}
        self._active_dit_ranks[dst_gpu] = self._active_dit_ranks.get(dst_gpu, 0) + 1
        dit_heights_list = self._active_dit_heights.setdefault(dst_gpu, [])
        dit_heights_list.append(dit_height)
        self._active_dit_gen[dst_gpu] = self._active_dit_gen.get(dst_gpu, 0) + 1
        prev_crit = self._active_dit_slo_critical.get(dst_gpu, 0)
        if dit_slo_intact:
            if 0.0 <= eff_slack_ms < 1500.0:
                self._active_dit_slo_critical[dst_gpu] = 2
            elif slo_critical and eff_slack_ms >= 0.0:
                self._active_dit_slo_critical[dst_gpu] = max(1, prev_crit)
            else:
                self._active_dit_slo_critical[dst_gpu] = prev_crit
        elif slo_critical:
            self._active_dit_slo_critical[dst_gpu] = max(1, prev_crit)
        prev_slack = self._active_dit_slack_budget_ms.get(dst_gpu)
        self._active_dit_slack_budget_ms[dst_gpu] = (
            live_sl_ms if live_sl_ms is not None else (eff_slack_ms if dit_slo_intact else None)
        )
        prev_end = self._active_dit_est_end_ms.get(dst_gpu)
        self._active_dit_est_end_ms[dst_gpu] = (
            (time.perf_counter() * 1000.0 + eff_est_dit_ms) if eff_est_dit_ms > 0.0 else None
        )
        try:
            if hasattr(self.router, "set_active_dit"):
                self.router.set_active_dit(dst_gpu, dit_height, eff_est_dit_ms)
            dit_cmd: dict[str, Any] = {
                "op": "EXEC_DIT", "ctx_id": dit_ctx_id, "prompt": turn.prompt, "height": turn.height, "width": turn.width,
                "dit_steps": turn.dit_steps, "seed": (int(seed) if seed is not None else (52 + turn_idx)), "save_tmp_image_path": save_tmp,
                "release_after_dit": ephemeral_gen_ctx and (not needs_return_ship),
            }
            _merge_safe_extra_args(dit_cmd, extra_args)
            eff_vae_bs = max(1, int(getattr(self, "vae_batch_size", 1) or 1))
            if eff_vae_bs > 1:
                dit_cmd["vae_batch_size"] = eff_vae_bs
            if eff_est_dit_ms > 0.0:
                dit_cmd["est_dit_ms"] = round(eff_est_dit_ms, 2)
            if live_sl_ms is not None:
                dit_cmd["live_dit_slack_ms"] = round(live_sl_ms, 2)
            if dit_slo_intact:
                dit_cmd.update(dit_slo_intact=True, dit_slo_slack_ms=round(max(0.0, eff_slack_ms), 2))
            dit_res = await self._rpc(dst_gpu, dit_cmd)
            if ephemeral_gen_ctx and dit_res.get("status") != "ok":
                try:
                    await self._rpc(dst_gpu, {"op": "RELEASE_CTX", "ctx_id": dit_ctx_id})
                except Exception:
                    pass
            return dit_res
        finally:
            self._active_dit_ranks[dst_gpu] = max(0, self._active_dit_ranks.get(dst_gpu, 1) - 1)
            try:
                dit_heights_list.remove(dit_height)
            except ValueError:
                pass
            self._active_dit_gen[dst_gpu] = self._active_dit_gen.get(dst_gpu, 0) + 1
            self._active_dit_slo_critical[dst_gpu] = prev_crit
            self._active_dit_slack_budget_ms[dst_gpu] = prev_slack
            self._active_dit_est_end_ms[dst_gpu] = prev_end
            if hasattr(self.router, "set_active_dit"):
                self.router.set_active_dit(dst_gpu, max(dit_heights_list) if dit_heights_list else 0, 0.0)

    async def _retry_or_fail_oom(
        self,
        *,
        eff_policy: EnginePolicyConfig,
        sess_id: str,
        turn_idx: int,
        turn: InterleavedTurn,
        attempt: int,
        oom_retries: int,
        failed_gpu: int,
        cleanup_targets: set[tuple[int | None, str]],
        kv_bytes: int,
        turn_records: list[dict[str, Any]],
        ar_ttft_ms: float | None = None,
        ar_tpots_ms: list[float] | None = None,
        shipped: bool = False,
        morphed: bool = False,
        has_image: bool = False,
        num_images: int = 0,
        image_res: int = 0,
        queue_ms: float = 0.0,
        h2d_weight_ms: float = 0.0,
        kv_transfer_ms: float = 0.0,
        vae_ms: float = 0.0,
        preempt_yield_ms: float = 0.0,
    ) -> tuple[bool, int, int, int, str]:
        for g_clean, c_clean in cleanup_targets:
            if g_clean is not None:
                try:
                    await self._rpc(g_clean, {"op": "RELEASE_CTX", "ctx_id": c_clean})
                except Exception:
                    pass
        if attempt < eff_policy.max_oom_retries and turn_idx == 0:
            next_retries = oom_retries + 1
            return True, attempt + 1, next_retries, self._pick_oom_retry_gpu(eff_policy, failed_gpu), f"ctx_{sess_id}_r{next_retries}"
        is_ar_only = str(turn.modality_plan) == "ar_only"
        turn_records.append(
            _build_turn_record(
                turn_idx=turn_idx, modality_plan=turn.modality_plan, status="oom",
                ar_ttft_ms=ar_ttft_ms, ar_tpots_ms=ar_tpots_ms, dit_ms=None,
                height=(0 if is_ar_only else turn.height), dit_steps=(0 if is_ar_only else turn.dit_steps),
                kv_bytes=kv_bytes, shipped=shipped, morphed=morphed, has_image=has_image, num_images=num_images, image_res=image_res,
                queue_ms=queue_ms, h2d_weight_ms=h2d_weight_ms, kv_transfer_ms=kv_transfer_ms, vae_ms=vae_ms, preempt_yield_ms=preempt_yield_ms,
            )
        )
        return False, attempt, oom_retries, failed_gpu, ""

    async def _release_session_resources(self, state: _SessionExecState, ctrl_handle: int) -> None:
        """Release live worker KV, notify C++ control engine, and unlink owned scratch images."""
        if ctrl_handle:
            try:
                ctrl_op(ctrl_handle, "observe_session_end", {"session_id": state.session_id}, lib=self._lib)
            except Exception:
                pass
        if state.resident_gpu is not None and state.src_ctx_alive:
            gpu_to_rel, cid_to_rel = state.resident_gpu, state.ctx_id
            state.src_ctx_alive = False
            try:
                await self._rpc(gpu_to_rel, {"op": "RELEASE_CTX", "ctx_id": cid_to_rel})
            except Exception:
                pass
        for p_img in list(state.owned_tmp_imgs):
            Path(p_img).unlink(missing_ok=True)
        state.owned_tmp_imgs.clear()
        state.prev_tmp_img = None

    @staticmethod
    def _load_pil_rgb_detached(path: str) -> Any | None:
        p = Path(path)
        if not p.is_file():
            return None
        try:
            from PIL import Image

            with Image.open(p) as raw_im:
                im = raw_im.convert("RGB")
                im.load()
                return im
        except Exception:
            return None

    async def _execute_single_turn(
        self,
        state: _SessionExecState,
        turn: InterleavedTurn,
        *,
        eff_policy: EnginePolicyConfig,
        ctrl_handle: int,
        epoch_t0: float,
        save_image_path: Path | None = None,
        return_pil: bool = False,
        seed: int | None = None,
        extra_args: Mapping[str, Any] | None = None,
        on_turn_complete: Callable[[], Any] | None = None,
    ) -> _TurnExecOutcome:
        """Execute one CPTG turn against `state`, updating persistent residency in place."""
        self._ensure_async_primitives(eff_policy)
        safe_extra = dict(extra_args) if extra_args else None
        ti = int(state.turn_idx)
        plan = str(turn.modality_plan)
        is_tight_mot = eff_policy.cptg_architecture == "tight_mot"
        is_quota_constrained = self._is_quota_constrained(eff_policy)

        resident_gpu = state.resident_gpu
        ctx_id = state.ctx_id
        src_ctx_alive = state.src_ctx_alive
        kv_bytes = state.kv_bytes
        prev_tmp_img = state.prev_tmp_img
        owned_tmp_imgs = state.owned_tmp_imgs
        last_generated_res = state.last_generated_res
        session_slo_intact = state.session_slo_intact
        sess_sunk_compute_ms = state.sunk_compute_ms
        bridge_history = state.bridge_history
        state.known_ctx_ids.add(ctx_id)

        turn_use_prev_image = (ti > 0) and (bool(turn.use_prev_image) or (plan == "dit_edit" and state.has_prior_dit))
        eff_prep_img_paths = [] if (plan == "dit_edit" and ti > 0 and turn_use_prev_image) else list(turn.image_paths)
        eff_turn_img_paths = list(turn.image_paths) if plan in ("ar_only", "cot_then_dit") else eff_prep_img_paths
        turn_num_images = len(eff_turn_img_paths) + (1 if turn_use_prev_image else 0)
        turn_has_image = turn_num_images > 0
        turn_image_res = 0
        if turn_has_image:
            fb = max(int(turn.height), int(turn.width), 512)
            cands = ([last_generated_res if last_generated_res > 0 else fb] if turn_use_prev_image else []) + [
                self._probe_image_max_edge(rp, fallback=fb) for rp in eff_turn_img_paths
            ]
            turn_image_res = max(cands) if cands else fb

        turn_path_a_ships = turn_path_b_morphs = turn_path_b_weight_morphs = turn_path_b_local_hot = 0
        turn_cross_node_ships = turn_preempted_ar = turn_yield_count = turn_oom_retries = 0
        cross_node_ship_bytes_list: list[int] = []
        ship_bytes_list: list[int] = []
        ship_ms_list: list[float] = []
        ar_observations: list[dict[str, Any]] = []
        local_turn_records: list[dict[str, Any]] = []

        def _sync_state() -> None:
            state.resident_gpu = resident_gpu
            state.ctx_id = ctx_id
            state.src_ctx_alive = src_ctx_alive
            state.kv_bytes = kv_bytes
            state.prev_tmp_img = prev_tmp_img
            state.last_generated_res = last_generated_res
            state.session_slo_intact = session_slo_intact
            state.sunk_compute_ms = sess_sunk_compute_ms

        try:
            attempt = 0
            while True:
                if (not is_tight_mot) and eff_policy.routing_mode == "dual_path" and resident_gpu is not None:
                    if is_quota_constrained and self.router.get_worker_state(resident_gpu).expert_alpha > 0.01:
                        if src_ctx_alive:
                            self._schedule_bg_release_ctx(resident_gpu, ctx_id)
                            src_ctx_alive = False
                        resident_gpu = self._pick_initial_gpu(eff_policy, plan, session_slo_intact=session_slo_intact)
                    elif ((not turn_use_prev_image) or (prev_tmp_img is not None)) and (
                        self._gpu_locks[resident_gpu].locked()
                        or self._inflight_ar_on_gpu.get(resident_gpu, 0) > 0
                        or self.router.get_worker_state(resident_gpu).queue_wait_ms > 1.0
                    ):
                        cand_gpu = self._pick_initial_gpu(eff_policy, plan, session_slo_intact=session_slo_intact)
                        if cand_gpu != resident_gpu and ((not turn_use_prev_image) or self.topo.same_node(resident_gpu, cand_gpu)):
                            if src_ctx_alive:
                                self._schedule_bg_release_ctx(resident_gpu, ctx_id)
                                src_ctx_alive = False
                            resident_gpu = cand_gpu
                ar_esc_shipped = False
                ar_esc_kv_xfer_ms = 0.0
                ar_esc_q_ms = 0.0
                if (
                    is_tight_mot
                    and eff_policy.routing_mode == "dual_path"
                    and resident_gpu is not None
                    and src_ctx_alive
                    and ti > 0
                    and plan in ("ar_only", "cot_then_dit")
                    and kv_bytes > 0
                ):
                    src_before_ar_esc = resident_gpu
                    (
                        resident_gpu,
                        ctx_id,
                        ar_esc_shipped,
                        ar_esc_kv_xfer_ms,
                        ar_esc_q_ms,
                        esc_b,
                    ) = await self._maybe_escape_tight_mot_ar(
                        eff_policy=eff_policy,
                        sess_id=state.session_id,
                        turn_idx=ti,
                        attempt=attempt,
                        resident_gpu=resident_gpu,
                        ctx_id=ctx_id,
                        kv_bytes=kv_bytes,
                        turn=turn,
                        ar_has_img=turn_has_image,
                        ar_num_img=turn_num_images,
                        ar_image_res=(turn_image_res or 512),
                        session_slo_intact=session_slo_intact,
                        sunk_compute_ms=sess_sunk_compute_ms,
                        ar_use_prev_img=turn_use_prev_image,
                    )
                    if ar_esc_shipped:
                        state.known_ctx_ids.add(ctx_id)
                        turn_path_a_ships += 1
                        kv_bytes = max(kv_bytes, int(esc_b))
                        if not self.topo.same_node(src_before_ar_esc, resident_gpu):
                            turn_cross_node_ships += 1
                            cross_node_ship_bytes_list.append(int(esc_b))
                        ship_bytes_list.append(int(esc_b))
                        ship_ms_list.append(float(ar_esc_kv_xfer_ms))
                if resident_gpu is None:
                    resident_gpu = self._pick_initial_gpu(eff_policy, plan, session_slo_intact=session_slo_intact)
                if bool(getattr(eff_policy, "enable_graceful_admission_control", False)):
                    est_kv_adm_b, est_pt_adm_b = self._estimate_admission_peak_vram_split(
                        eff_policy, turn, kv_bytes=kv_bytes, has_image=turn_has_image
                    )
                    admitted, adm_gpu, avail_adm_b = self._check_graceful_admission_gpu(
                        eff_policy,
                        resident_gpu,
                        est_kv_adm_b,
                        can_reroute=(ti == 0 and not src_ctx_alive),
                        est_pt_b=est_pt_adm_b,
                    )
                    if not admitted:
                        is_ar_only = plan == "ar_only"
                        rec = _build_turn_record(
                            turn_idx=ti, modality_plan=plan, status="rejected",
                            height=(0 if is_ar_only else turn.height),
                            dit_steps=(0 if is_ar_only else turn.dit_steps),
                            kv_bytes=kv_bytes, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            extra={"slo_met": False, "admission_rejected": True},
                        )
                        return _TurnExecOutcome(
                            session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="rejected",
                            height=(0 if is_ar_only else int(turn.height)), dit_steps=(0 if is_ar_only else int(turn.dit_steps)),
                            kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                            path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                            cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                            preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                            has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            slo_met=False,
                            error=f"admission_rejected_vram_quota: est_kv={est_kv_adm_b // MIB}MiB est_pt={est_pt_adm_b // MIB}MiB avail={avail_adm_b // MIB}MiB on gpu={adm_gpu}",
                            turn_record=rec, ar_observations=ar_observations, add_to_session_breakdown=False,
                        )
                    resident_gpu = adm_gpu
                await self._await_bg_release_ctx(resident_gpu, ctx_id)
                eff_prev_img = (None if (is_tight_mot and src_ctx_alive) else prev_tmp_img) if turn_use_prev_image else None
                eff_vlm_hist = list(bridge_history) if ((not is_tight_mot) and bridge_history) else None

                if plan == "ar_only":
                    ar_res, did_preempt = await self._execute_ar_phase(
                        eff_policy,
                        resident_gpu,
                        ctx_id,
                        turn,
                        prepare_for_dit=False,
                        use_prev_image=turn_use_prev_image,
                        prev_image_path=eff_prev_img,
                        vlm_history=eff_vlm_hist,
                        session_slo_intact=session_slo_intact,
                        completed_turns=ti,
                        sunk_compute_ms=sess_sunk_compute_ms,
                        extra_args=safe_extra,
                    )
                    if ar_res["status"] == "rejected":
                        rec = _build_turn_record(
                            turn_idx=ti, modality_plan=plan, status="rejected", height=0, dit_steps=0,
                            kv_bytes=kv_bytes, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            extra={"slo_met": False, "admission_rejected": True},
                        )
                        return _TurnExecOutcome(
                            session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="rejected",
                            kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                            path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                            cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                            preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                            has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            slo_met=False, error=str(ar_res.get("error", "admission_rejected")),
                            turn_record=rec, ar_observations=ar_observations, add_to_session_breakdown=False,
                        )
                    if ar_res["status"] == "oom":
                        src_ctx_alive = False
                        ok_retry, attempt, turn_oom_retries, resident_gpu, next_cid = await self._retry_or_fail_oom(
                            eff_policy=eff_policy, sess_id=state.session_id, turn_idx=ti, turn=turn, attempt=attempt, oom_retries=turn_oom_retries,
                            failed_gpu=resident_gpu, cleanup_targets={(resident_gpu, ctx_id)}, kv_bytes=kv_bytes, turn_records=local_turn_records,
                            has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                        )
                        if ok_retry:
                            ctx_id = next_cid
                            state.known_ctx_ids.add(ctx_id)
                            continue
                        return _TurnExecOutcome(
                            session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="oom",
                            kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                            path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                            cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                            preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                            has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            slo_met=False, error=str(ar_res.get("error", "oom")),
                            turn_record=local_turn_records[-1], ar_observations=ar_observations, add_to_session_breakdown=False,
                        )

                    src_ctx_alive = True
                    turn_preempted_ar += int(did_preempt)
                    kv_bytes = int(ar_res.get("kv_bytes", kv_bytes))
                    turn_ttft, turn_tpots = float(ar_res.get("ttft_ms", 0.0)), [float(x) for x in ar_res.get("tpots_ms", [])]
                    tq, th2d, tkvx, tvae = (
                        float(ar_res.get("queue_ms", 0.0)) + ar_esc_q_ms,
                        float(ar_res.get("h2d_weight_ms", 0.0)),
                        float(ar_res.get("kv_transfer_ms", 0.0)) + ar_esc_kv_xfer_ms,
                        float(ar_res.get("vae_ms", 0.0)),
                    )
                    if ar_esc_shipped:
                        turn_ttft = round(turn_ttft + ar_esc_kv_xfer_ms + ar_esc_q_ms, 2)
                    ar_text_out = str(ar_res.get("text", ""))
                    raw_tok = ar_res.get("tokens")
                    turn_tokens = int(raw_tok) if raw_tok is not None else ((len(turn_tpots) + 1) if (turn_tpots or ar_text_out) else 0)
                    bw = max(1, int(ar_res.get("batched_width", 1)))
                    ar_observations.append({
                        "ttft_ms": turn_ttft, "tpots_ms": list(turn_tpots), "has_image": turn_has_image,
                        "num_images": turn_num_images, "image_res": turn_image_res, "batch_width": bw,
                    })
                    if not is_tight_mot:
                        bridge_history.append([str(turn.prompt), ar_text_out])
                    ar_turn_slo_ok = bool(
                        turn_ttft <= eff_policy.ar_ttft_slo_for(has_image=turn_has_image, num_images=turn_num_images, image_res=(turn_image_res or 512))
                        and _ar_tpot_meets_slo(turn_tpots, float(eff_policy.ar_tpot_slo_ms), str(eff_policy.ar_tpot_slo_mode))
                    )
                    if session_slo_intact and not ar_turn_slo_ok:
                        session_slo_intact = False
                    rec = _build_turn_record(
                        turn_idx=ti, modality_plan=plan, status="ok", ar_ttft_ms=turn_ttft, ar_tpots_ms=turn_tpots,
                        kv_bytes=kv_bytes, shipped=ar_esc_shipped, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                        queue_ms=tq, h2d_weight_ms=th2d, kv_transfer_ms=tkvx, vae_ms=tvae,
                        extra={"use_prev_image": bool(turn_use_prev_image), "slo_met": ar_turn_slo_ok},
                    )
                    ar_comp_ms = max(0.0, turn_ttft - tq) + sum(turn_tpots)
                    sess_sunk_compute_ms += ar_comp_ms
                    self._record_soft_role_demand("ar", ar_comp_ms)
                    state.turn_idx = ti + 1
                    _sync_state()
                    if on_turn_complete is not None:
                        on_turn_complete()
                    return _TurnExecOutcome(
                        session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="ok",
                        text=ar_text_out, tokens=turn_tokens,
                        ar_ttft_ms=turn_ttft, ar_tpots_ms=turn_tpots, ar_batch_width=bw,
                        kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                        path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                        cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                        preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                        queue_ms=tq, h2d_weight_ms=th2d, kv_transfer_ms=tkvx, vae_ms=tvae,
                        has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                        slo_met=ar_turn_slo_ok, turn_record=rec, ar_observations=ar_observations,
                        committed_ar_text=ar_text_out, add_to_session_breakdown=True,
                    )

                t_dit0 = time.perf_counter()
                cot_text_pending: str | None = None
                cot_tokens = 0
                cot_batch_width = 1
                cot_ar_slo_ok = True
                turn_ar_ttft: float | None = None
                turn_ar_tpots: list[float] = []
                turn_shipped = ar_esc_shipped
                turn_morphed = turn_local_hot = turn_is_dual_local = False
                turn_loaded_layers = turn_h2d_bytes = 0
                turn_q_ms = ar_esc_q_ms
                turn_h2d_ms = turn_vae_ms = turn_yield_ms = 0.0
                turn_kv_xfer_ms = ar_esc_kv_xfer_ms
                holding_src_lock, held_src_gpu = False, resident_gpu

                if plan == "cot_then_dit":
                    cot_res, did_preempt = await self._execute_ar_phase(
                        eff_policy,
                        resident_gpu,
                        ctx_id,
                        turn,
                        prepare_for_dit=True,
                        use_prev_image=turn_use_prev_image,
                        prev_image_path=eff_prev_img,
                        vlm_history=eff_vlm_hist,
                        session_slo_intact=session_slo_intact,
                        completed_turns=ti,
                        sunk_compute_ms=sess_sunk_compute_ms,
                        extra_args=safe_extra,
                    )
                    if cot_res["status"] == "rejected":
                        rec = _build_turn_record(
                            turn_idx=ti, modality_plan=plan, status="rejected", height=turn.height, dit_steps=turn.dit_steps,
                            kv_bytes=kv_bytes, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            extra={"slo_met": False, "admission_rejected": True},
                        )
                        return _TurnExecOutcome(
                            session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="rejected",
                            height=int(turn.height), dit_steps=int(turn.dit_steps),
                            kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                            path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                            cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                            preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                            has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            slo_met=False, error=str(cot_res.get("error", "admission_rejected")),
                            turn_record=rec, ar_observations=ar_observations, add_to_session_breakdown=False,
                        )
                    if cot_res["status"] == "oom":
                        src_ctx_alive = False
                        ok_retry, attempt, turn_oom_retries, resident_gpu, next_cid = await self._retry_or_fail_oom(
                            eff_policy=eff_policy, sess_id=state.session_id, turn_idx=ti, turn=turn, attempt=attempt, oom_retries=turn_oom_retries,
                            failed_gpu=resident_gpu, cleanup_targets={(resident_gpu, ctx_id)}, kv_bytes=kv_bytes, turn_records=local_turn_records,
                            has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                        )
                        if ok_retry:
                            ctx_id = next_cid
                            state.known_ctx_ids.add(ctx_id)
                            continue
                        return _TurnExecOutcome(
                            session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="oom",
                            height=int(turn.height), dit_steps=int(turn.dit_steps),
                            kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                            path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                            cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                            preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                            has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            slo_met=False, error=str(cot_res.get("error", "oom")),
                            turn_record=local_turn_records[-1], ar_observations=ar_observations, add_to_session_breakdown=False,
                        )
                    src_ctx_alive = True
                    turn_preempted_ar += int(did_preempt)
                    kv_bytes = int(cot_res.get("kv_bytes", kv_bytes))
                    turn_ar_ttft, turn_ar_tpots = float(cot_res.get("ttft_ms", 0.0)), [float(x) for x in cot_res.get("tpots_ms", [])]
                    if ar_esc_shipped:
                        turn_ar_ttft = round(turn_ar_ttft + ar_esc_kv_xfer_ms + ar_esc_q_ms, 2)
                    turn_q_ms += float(cot_res.get("queue_ms", 0.0))
                    turn_h2d_ms += float(cot_res.get("h2d_weight_ms", 0.0))
                    turn_kv_xfer_ms += float(cot_res.get("kv_transfer_ms", 0.0))
                    turn_vae_ms += float(cot_res.get("vae_ms", 0.0))
                    cot_batch_width = max(1, int(cot_res.get("batched_width", 1)))
                    cot_text_pending = str(cot_res.get("text", ""))
                    raw_cot_tok = cot_res.get("tokens")
                    cot_tokens = int(raw_cot_tok) if raw_cot_tok is not None else ((len(turn_ar_tpots) + 1) if (turn_ar_tpots or cot_text_pending) else 0)
                    ar_observations.append({
                        "ttft_ms": turn_ar_ttft, "tpots_ms": list(turn_ar_tpots), "has_image": turn_has_image,
                        "num_images": turn_num_images, "image_res": turn_image_res, "batch_width": cot_batch_width,
                    })
                    cot_ar_slo_ok = bool(
                        turn_ar_ttft <= eff_policy.ar_ttft_slo_for(has_image=turn_has_image, num_images=turn_num_images, image_res=(turn_image_res or 512))
                        and _ar_tpot_meets_slo(turn_ar_tpots, float(eff_policy.ar_tpot_slo_ms), str(eff_policy.ar_tpot_slo_mode))
                    )
                    if session_slo_intact and not cot_ar_slo_ok:
                        session_slo_intact = False
                    t_dit0 = time.perf_counter()
                else:
                    est_prep_ms = default_operator_profile().prep_overhead_ms
                    self.router.reserve_ar_queue(resident_gpu, est_prep_ms)
                    try:
                        t_pq0 = time.perf_counter()
                        await self._acquire_exclusive_gpu(
                            resident_gpu,
                            est_mem_bytes=(512 if turn.height >= 1024 else 256) * MIB if is_tight_mot else 0,
                            est_exec_ms=est_prep_ms, slo_deadline_ms=t_dit0 * 1000.0 + eff_policy.dit_turn_slo_for(turn.height, turn.dit_steps),
                            op_priority=0 if ((not is_tight_mot) and is_quota_constrained and self.router.get_worker_state(resident_gpu).expert_alpha <= 0.01) else 1,
                            session_slo_intact=session_slo_intact,
                            completed_turns=ti,
                            sunk_compute_ms=sess_sunk_compute_ms,
                            op_kind=("ar" if not is_tight_mot else "dit"),
                        )
                        holding_src_lock, held_src_gpu = True, resident_gpu
                        turn_q_ms += max(0.0, (time.perf_counter() - t_pq0) * 1000.0)
                        try:
                            prep_cmd: dict[str, Any] = {
                                "op": "PREP_DIT", "ctx_id": ctx_id, "prompt": turn.prompt, "height": turn.height, "width": turn.width,
                                "image_paths": eff_prep_img_paths, "use_prev_image": turn_use_prev_image, "prev_image_path": eff_prev_img,
                                "prepare_for_dit": True, **({"vlm_history": eff_vlm_hist} if eff_vlm_hist else {}),
                            }
                            _merge_safe_extra_args(prep_cmd, safe_extra)
                            prep_res = await self._rpc(resident_gpu, prep_cmd)
                        except BaseException:
                            holding_src_lock = False
                            self._gpu_locks[held_src_gpu].release()
                            raise
                    finally:
                        self.router.release_ar_queue(resident_gpu, est_prep_ms)
                    if prep_res["status"] == "rejected":
                        if holding_src_lock:
                            holding_src_lock = False
                            self._gpu_locks[held_src_gpu].release()
                        rec = _build_turn_record(
                            turn_idx=ti, modality_plan=plan, status="rejected", height=turn.height, dit_steps=turn.dit_steps,
                            kv_bytes=kv_bytes, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            queue_ms=turn_q_ms, extra={"slo_met": False, "admission_rejected": True},
                        )
                        return _TurnExecOutcome(
                            session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="rejected",
                            height=int(turn.height), dit_steps=int(turn.dit_steps),
                            kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                            path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                            cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                            preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                            queue_ms=turn_q_ms, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            slo_met=False, error=str(prep_res.get("error", "admission_rejected")),
                            turn_record=rec, ar_observations=ar_observations, add_to_session_breakdown=False,
                        )
                    if prep_res["status"] == "oom":
                        if holding_src_lock:
                            holding_src_lock = False
                            self._gpu_locks[held_src_gpu].release()
                        src_ctx_alive = False
                        ok_retry, attempt, turn_oom_retries, resident_gpu, next_cid = await self._retry_or_fail_oom(
                            eff_policy=eff_policy, sess_id=state.session_id, turn_idx=ti, turn=turn, attempt=attempt, oom_retries=turn_oom_retries,
                            failed_gpu=resident_gpu, cleanup_targets={(resident_gpu, ctx_id)}, kv_bytes=kv_bytes, turn_records=local_turn_records,
                            has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res, queue_ms=turn_q_ms,
                        )
                        if ok_retry:
                            ctx_id = next_cid
                            state.known_ctx_ids.add(ctx_id)
                            continue
                        return _TurnExecOutcome(
                            session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="oom",
                            height=int(turn.height), dit_steps=int(turn.dit_steps),
                            kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                            path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                            cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                            preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                            queue_ms=turn_q_ms, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                            slo_met=False, error=str(prep_res.get("error", "oom")),
                            turn_record=local_turn_records[-1], ar_observations=ar_observations, add_to_session_breakdown=False,
                        )
                    src_ctx_alive = True
                    kv_bytes = int(prep_res.get("kv_bytes", kv_bytes))
                    turn_h2d_ms += float(prep_res.get("h2d_weight_ms", 0.0))
                    turn_vae_ms += float(prep_res.get("vae_ms", 0.0))

                dit_dl_ms = t_dit0 * 1000.0 + eff_policy.dit_turn_slo_for(turn.height, turn.dit_steps)
                if is_tight_mot:
                    est_dit_mem_b = int(kv_bytes) + ((4096 if turn.height >= 1024 else 1024) * MIB)
                elif eff_policy.routing_mode == "dual_path":
                    ivlu_act_mib = (1024 if turn.height >= 1024 else 256) if is_quota_constrained else (2048 if turn.height >= 1024 else 512)
                    est_dit_mem_b = int(kv_bytes) + ivlu_act_mib * MIB
                else:
                    est_dit_mem_b = int(kv_bytes)
                try:
                    now_abs_ms = time.perf_counter() * 1000.0
                    will_yield = eff_policy.gpu_queue_mode in ("memory_slack", "session_utility") and self._gpu_locks[resident_gpu].has_waiters() and (
                        turn.height >= 1024 or (dit_dl_ms - now_abs_ms) < 0.0 or (not session_slo_intact) or est_dit_mem_b > self._free_mem_bytes_for_gpu(resident_gpu)
                    )
                    is_copaged_vlm_hot = bool((not is_tight_mot) and is_quota_constrained and self.router.get_worker_state(resident_gpu).expert_alpha <= 0.01)
                    eff_src_lock = bool(holding_src_lock and held_src_gpu == resident_gpu and (not will_yield) and (not is_copaged_vlm_hot))
                    feas_map = self._feasible_wait_map(eff_policy, session_slo_intact=session_slo_intact)
                    if eff_src_lock and feas_map and not self._gpu_locks[resident_gpu].has_waiters():
                        feas_map = {**feas_map, resident_gpu: 0.0}
                    trans = self._plan_turn_transition(
                        ctrl_handle, session_id=state.session_id, base_ctx_id=ctx_id, turn_idx=ti, attempt=attempt,
                        src_gpu=resident_gpu, state_bytes=kv_bytes, modality_plan=plan, height=turn.height, dit_steps=turn.dit_steps,
                        now_ms=(time.perf_counter() - epoch_t0) * 1000.0, src_lock_held=eff_src_lock, feasible_queue_wait_ms=feas_map,
                    )
                except BaseException:
                    if holding_src_lock:
                        holding_src_lock = False
                        self._gpu_locks[held_src_gpu].release()
                    raise

                ship_mode, dst_gpu, est_dit_ms = str(trans["ship_mode"]), int(trans["dst_gpu"]), float(trans["est_dit_ms"])
                reserved_kv_b, ephemeral_gen_ctx, needs_return_ship = int(trans["reserved_kv_bytes"]), bool(trans["ephemeral_gen_ctx"]), bool(trans["needs_return_ship"])
                release_src_on_fwd, include_cfg_dup, dit_ctx_id = bool(trans["release_src_on_fwd"]), bool(trans["include_cfg_dup_on_wire"]), str(trans["dit_ctx_id"])
                state.known_ctx_ids.add(dit_ctx_id)
                src_gpu_before_ship, kv_res_released = resident_gpu, reserved_kv_b == 0
                save_tmp: str | None = None
                is_caller_saved = False
                if save_image_path is not None:
                    save_image_path.parent.mkdir(parents=True, exist_ok=True)
                    save_tmp = str(save_image_path)
                    is_caller_saved = True
                elif return_pil or ((not is_tight_mot) and eff_policy.routing_mode in ("twostage_shm", "static_nccl_fission", "dual_path")):
                    self.tmp_root.mkdir(parents=True, exist_ok=True)
                    save_tmp = str(self.tmp_root / f"{sanitize_filename_token(state.session_id)}_t{ti}.png")
                    owned_tmp_imgs.append(save_tmp)

                dit_res: dict[str, Any] = {"status": "error", "error": "not_run"}
                reserved_dit_gpu, fallback_in_place = dst_gpu, False
                try:
                    if ship_mode in ("nccl_dual", "nccl_static"):
                        pass_src_lock = holding_src_lock and (held_src_gpu == resident_gpu)
                        if pass_src_lock:
                            holding_src_lock = False
                        pre_held_dst_lock = False
                        pre_held_dst_gpu = dst_gpu
                        if (
                            ship_mode == "nccl_dual"
                            and (not is_tight_mot)
                            and self._work_stealing_enabled(eff_policy)
                            and self._gpu_locks[dst_gpu].locked()
                        ):
                            if pass_src_lock:
                                pass_src_lock = False
                                self._gpu_locks[resident_gpu].release()
                            t_lb0 = time.perf_counter()
                            granted_gpu = await self._acquire_exclusive_gpu_stealable(
                                dst_gpu, est_mem_bytes=est_dit_mem_b, est_exec_ms=est_dit_ms,
                                slo_deadline_ms=dit_dl_ms, op_priority=1, session_slo_intact=session_slo_intact,
                                completed_turns=ti, sunk_compute_ms=sess_sunk_compute_ms,
                                state_bytes=kv_bytes, src_gpu=resident_gpu, stealable=True, op_kind="dit",
                            )
                            pre_held_dst_lock = True
                            pre_held_dst_gpu = granted_gpu
                            try:
                                turn_q_ms += max(0.0, (time.perf_counter() - t_lb0) * 1000.0)
                                if granted_gpu != dst_gpu:
                                    move_kv = reserved_kv_b if (not kv_res_released and reserved_kv_b > 0) else 0
                                    release_kv_on_new = bool(move_kv > 0 and granted_gpu == resident_gpu)
                                    self.router.reassign_dit_reservation(
                                        reserved_dit_gpu,
                                        granted_gpu,
                                        est_dit_ms,
                                        kv_bytes_to_move=move_kv,
                                        release_kv_on_new=release_kv_on_new,
                                    )
                                    if release_kv_on_new:
                                        kv_res_released = True
                                    dst_gpu = reserved_dit_gpu = granted_gpu
                            except BaseException:
                                pre_held_dst_lock = False
                                self._gpu_locks[pre_held_dst_gpu].release()
                                raise
                        if pre_held_dst_lock and dst_gpu == resident_gpu:
                            turn_is_dual_local = True
                            try:
                                guard_on = bool(getattr(eff_policy, "enable_dit_slo_preempt_guard", False))
                                raw_live_sl = dit_dl_ms - (time.perf_counter() * 1000.0) - est_dit_ms
                                sl, in_now, crit = _compute_dit_slo_flags(
                                    dit_dl_ms, est_dit_ms, turn.height, session_slo_intact,
                                    guard_enabled=guard_on,
                                )
                                dit_res = await self._exec_dit_on_locked_gpu(
                                    dst_gpu, ctx_id, turn, ti, save_tmp=save_tmp, ephemeral_gen_ctx=False,
                                    needs_return_ship=False, slo_critical=crit, dit_slo_intact=in_now,
                                    dit_slo_slack_ms=sl, est_dit_ms=est_dit_ms, guard_enabled=guard_on,
                                    live_dit_slack_ms=raw_live_sl, seed=seed, extra_args=safe_extra,
                                )
                            finally:
                                pre_held_dst_lock = False
                                self._gpu_locks[pre_held_dst_gpu].release()
                        else:
                            async with self._nccl_transfer_guard(
                                resident_gpu, dst_gpu, ctx_id, dit_ctx_id, include_cfg_dup=include_cfg_dup,
                                release_src_ctx=release_src_on_fwd, defer_src_release=(ship_mode == "nccl_dual"),
                                src_lock_held=pass_src_lock, dst_lock_held=pre_held_dst_lock, est_state_bytes=kv_bytes,
                                dst_est_mem_bytes=est_dit_mem_b, dst_est_exec_ms=est_dit_ms, dst_slo_deadline_ms=dit_dl_ms,
                                dst_op_priority=1, dst_session_slo_intact=session_slo_intact,
                                dst_completed_turns=ti, dst_sunk_compute_ms=sess_sunk_compute_ms,
                            ) as ship:
                                if release_src_on_fwd and ship.get("src_ctx_released", ship.get("packed_ok")):
                                    src_ctx_alive = False
                                self.router.release_kv_reservation(dst_gpu, reserved_kv_b, latest_kv_free_bytes=ship.get("kv_free_bytes"), telemetry_seq=ship.get("telemetry_seq"))
                                kv_res_released = True
                                if ship.get("status") != "ok":
                                    if ship_mode == "nccl_dual" and ship.get("src_ctx_preserved") and attempt < eff_policy.max_oom_retries and ti == 0:
                                        attempt += 1
                                        turn_oom_retries += 1
                                        fallback_in_place = True
                                    else:
                                        dit_res = {"status": "oom", "error": ship.get("error", f"{ship_mode}_oom")}
                                else:
                                    if ship_mode == "nccl_dual":
                                        resident_gpu, src_ctx_alive = dst_gpu, True
                                    turn_path_a_ships += 1
                                    turn_shipped = True
                                    fwd_b = int(ship.get("bytes", kv_bytes))
                                    if not self.topo.same_node(src_gpu_before_ship, dst_gpu):
                                        turn_cross_node_ships += 1
                                        cross_node_ship_bytes_list.append(fwd_b)
                                    ship_bytes_list.append(fwd_b)
                                    ship_ms_list.append(float(ship.get("ship_ms", 0.0)))
                                    turn_kv_xfer_ms += float(ship.get("kv_transfer_ms", ship.get("ship_ms", 0.0)))
                                    turn_q_ms += float(ship.get("queue_ms", 0.0))
                                    guard_on = bool(getattr(eff_policy, "enable_dit_slo_preempt_guard", False))
                                    raw_live_sl = dit_dl_ms - (time.perf_counter() * 1000.0) - est_dit_ms
                                    sl, in_now, crit = _compute_dit_slo_flags(
                                        dit_dl_ms, est_dit_ms, turn.height, session_slo_intact,
                                        guard_enabled=guard_on,
                                    )
                                    dit_res = await self._exec_dit_on_locked_gpu(
                                        dst_gpu, dit_ctx_id, turn, ti, save_tmp=save_tmp, ephemeral_gen_ctx=ephemeral_gen_ctx,
                                        needs_return_ship=needs_return_ship, slo_critical=crit, dit_slo_intact=in_now,
                                        dit_slo_slack_ms=sl, est_dit_ms=est_dit_ms, guard_enabled=guard_on,
                                        live_dit_slack_ms=raw_live_sl, seed=seed, extra_args=safe_extra,
                                    )
                        if fallback_in_place:
                            self.router.reassign_dit_reservation(reserved_dit_gpu, resident_gpu, est_dit_ms)
                            dst_gpu = reserved_dit_gpu = resident_gpu
                            dit_ctx_id, ephemeral_gen_ctx, needs_return_ship, turn_is_dual_local = ctx_id, False, False, True
                            t_dq_fb = time.perf_counter()
                            await self._acquire_exclusive_gpu(
                                dst_gpu, est_mem_bytes=est_dit_mem_b, est_exec_ms=est_dit_ms, slo_deadline_ms=dit_dl_ms,
                                op_priority=1, session_slo_intact=session_slo_intact, completed_turns=ti, sunk_compute_ms=sess_sunk_compute_ms,
                            )
                            try:
                                turn_q_ms += max(0.0, (time.perf_counter() - t_dq_fb) * 1000.0)
                                guard_on = bool(getattr(eff_policy, "enable_dit_slo_preempt_guard", False))
                                raw_live_sl = dit_dl_ms - (time.perf_counter() * 1000.0) - est_dit_ms
                                sl, in_now, crit = _compute_dit_slo_flags(
                                    dit_dl_ms, est_dit_ms, turn.height, session_slo_intact,
                                    guard_enabled=guard_on,
                                )
                                dit_res = await self._exec_dit_on_locked_gpu(
                                    dst_gpu, dit_ctx_id, turn, ti, save_tmp=save_tmp, ephemeral_gen_ctx=False,
                                    needs_return_ship=False, slo_critical=crit, dit_slo_intact=in_now,
                                    dit_slo_slack_ms=sl, est_dit_ms=est_dit_ms, guard_enabled=guard_on,
                                    live_dit_slack_ms=raw_live_sl, seed=seed, extra_args=safe_extra,
                                )
                            finally:
                                self._gpu_locks[dst_gpu].release()
                    else:
                        if ship_mode == "shm_static":
                            pass_src_lock = holding_src_lock and (held_src_gpu == resident_gpu)
                            if pass_src_lock:
                                holding_src_lock = False
                            ship = await self._ship_shm(resident_gpu, dst_gpu, ctx_id, dit_ctx_id, include_cfg_dup=include_cfg_dup, release_src_ctx=release_src_on_fwd, src_lock_held=pass_src_lock, dst_est_mem_bytes=est_dit_mem_b, dst_est_exec_ms=est_dit_ms, dst_slo_deadline_ms=dit_dl_ms, dst_op_priority=1)
                            if release_src_on_fwd and ship.get("sent_ok"):
                                src_ctx_alive = False
                            self.router.release_kv_reservation(dst_gpu, reserved_kv_b, latest_kv_free_bytes=ship.get("kv_free_bytes"), telemetry_seq=ship.get("telemetry_seq"))
                            kv_res_released = True
                            if ship.get("status") != "ok":
                                dit_res = {"status": "oom", "error": ship.get("error", "shm_ship_oom")}
                            else:
                                turn_path_a_ships += 1
                                turn_shipped = True
                                fwd_b = int(ship.get("bytes", kv_bytes))
                                if not self.topo.same_node(src_gpu_before_ship, dst_gpu):
                                    turn_cross_node_ships += 1
                                    cross_node_ship_bytes_list.append(fwd_b)
                                ship_bytes_list.append(fwd_b)
                                turn_kv_xfer_ms += float(ship.get("kv_transfer_ms", 0.0))
                                turn_q_ms += float(ship.get("queue_ms", 0.0))
                        elif eff_policy.routing_mode == "dual_path":
                            turn_is_dual_local = True

                        if dit_res.get("status") != "oom":
                            reuse_held = holding_src_lock and (held_src_gpu == dst_gpu)
                            if reuse_held and eff_policy.gpu_queue_mode in ("memory_slack", "session_utility") and self._gpu_locks[dst_gpu].has_waiters() and (
                                turn.height >= 1024 or (dit_dl_ms - time.perf_counter() * 1000.0 - est_dit_ms) < 0.0 or (not session_slo_intact) or est_dit_mem_b > self._free_mem_bytes_for_gpu(dst_gpu)
                            ):
                                holding_src_lock = reuse_held = False
                                self._gpu_locks[held_src_gpu].release()
                            if holding_src_lock and not reuse_held:
                                holding_src_lock = False
                                self._gpu_locks[held_src_gpu].release()
                            granted_dit_gpu = dst_gpu
                            if reuse_held:
                                holding_src_lock = False
                                self._gpu_locks[dst_gpu].update_holder_exec_ms(est_dit_ms)
                            else:
                                src_stream_ok = bool(
                                    getattr(self, "_force_chunked_stream_for_test", False)
                                    or getattr(self, "_rank_supports_stream_transfer", {}).get(resident_gpu, False)
                                )
                                allow_local_steal = bool(
                                    eff_policy.routing_mode == "dual_path"
                                    and self._work_stealing_enabled(eff_policy)
                                    and ship_mode != "shm_static"
                                    and src_ctx_alive
                                    and eff_policy.cptg_architecture == "tight_mot"
                                    and int(kv_bytes) > int(self._nccl_stream_threshold_bytes)
                                    and src_stream_ok
                                )
                                t_dq_dit = time.perf_counter()
                                granted_dit_gpu = await self._acquire_exclusive_gpu_stealable(
                                    dst_gpu, est_mem_bytes=est_dit_mem_b, est_exec_ms=est_dit_ms,
                                    slo_deadline_ms=dit_dl_ms, op_priority=1, session_slo_intact=session_slo_intact,
                                    completed_turns=ti, sunk_compute_ms=sess_sunk_compute_ms,
                                    state_bytes=kv_bytes, src_gpu=resident_gpu, stealable=allow_local_steal, op_kind="dit",
                                )
                                turn_q_ms += max(0.0, (time.perf_counter() - t_dq_dit) * 1000.0)
                            if granted_dit_gpu != dst_gpu:
                                try:
                                    self.router.reassign_dit_reservation(reserved_dit_gpu, granted_dit_gpu, est_dit_ms)
                                    if kv_bytes > 0:
                                        self.router.reserve_kv_bytes(granted_dit_gpu, kv_bytes)
                                        reserved_kv_b = int(kv_bytes)
                                        kv_res_released = False
                                    dst_gpu = reserved_dit_gpu = granted_dit_gpu
                                    turn_is_dual_local = False
                                    stolen_ctx_id = f"{ctx_id}_stl_t{ti}_a{attempt}_g{granted_dit_gpu}"
                                    state.known_ctx_ids.add(stolen_ctx_id)
                                    dit_ctx_id = stolen_ctx_id
                                    steal_fallback_in_place = False
                                except BaseException:
                                    self._gpu_locks[granted_dit_gpu].release()
                                    raise
                                async with self._nccl_transfer_guard(
                                    resident_gpu, granted_dit_gpu, ctx_id, stolen_ctx_id, include_cfg_dup=False,
                                    release_src_ctx=True, defer_src_release=True, src_lock_held=False, dst_lock_held=True,
                                    est_state_bytes=kv_bytes, dst_est_mem_bytes=est_dit_mem_b, dst_est_exec_ms=est_dit_ms,
                                    dst_slo_deadline_ms=dit_dl_ms, dst_op_priority=1, dst_session_slo_intact=session_slo_intact,
                                    dst_completed_turns=ti, dst_sunk_compute_ms=sess_sunk_compute_ms,
                                ) as steal_ship:
                                    if not kv_res_released:
                                        self.router.release_kv_reservation(
                                            granted_dit_gpu,
                                            reserved_kv_b,
                                            latest_kv_free_bytes=steal_ship.get("kv_free_bytes"),
                                            telemetry_seq=steal_ship.get("telemetry_seq"),
                                        )
                                        kv_res_released = True
                                    if steal_ship.get("src_ctx_released", steal_ship.get("packed_ok")):
                                        src_ctx_alive = False
                                    if steal_ship.get("status") != "ok":
                                        if (
                                            steal_ship.get("status") == "oom"
                                            and bool(steal_ship.get("src_ctx_preserved", False))
                                            and src_ctx_alive
                                        ):
                                            turn_oom_retries += 1
                                            steal_fallback_in_place = True
                                        else:
                                            dit_res = {"status": "oom", "error": steal_ship.get("error", "steal_ship_oom")}
                                    else:
                                        if is_tight_mot:
                                            ctx_id, resident_gpu, src_ctx_alive = stolen_ctx_id, granted_dit_gpu, True
                                        turn_path_a_ships += 1
                                        turn_shipped = True
                                        fwd_b = int(steal_ship.get("bytes", kv_bytes))
                                        if not self.topo.same_node(src_gpu_before_ship, granted_dit_gpu):
                                            turn_cross_node_ships += 1
                                            cross_node_ship_bytes_list.append(fwd_b)
                                        ship_bytes_list.append(fwd_b)
                                        ship_ms_list.append(float(steal_ship.get("ship_ms", 0.0)))
                                        turn_kv_xfer_ms += float(steal_ship.get("kv_transfer_ms", steal_ship.get("ship_ms", 0.0)))
                                        turn_q_ms += float(steal_ship.get("queue_ms", 0.0))
                                        guard_on = bool(getattr(eff_policy, "enable_dit_slo_preempt_guard", False))
                                        raw_live_sl = dit_dl_ms - (time.perf_counter() * 1000.0) - est_dit_ms
                                        sl, in_now, crit = _compute_dit_slo_flags(
                                            dit_dl_ms, est_dit_ms, turn.height, session_slo_intact,
                                            guard_enabled=guard_on,
                                        )
                                        dit_res = await self._exec_dit_on_locked_gpu(
                                            granted_dit_gpu, stolen_ctx_id, turn, ti, save_tmp=save_tmp,
                                            ephemeral_gen_ctx=(not is_tight_mot), needs_return_ship=False,
                                            slo_critical=crit, dit_slo_intact=in_now, dit_slo_slack_ms=sl,
                                            est_dit_ms=est_dit_ms, guard_enabled=guard_on,
                                            live_dit_slack_ms=raw_live_sl, seed=seed, extra_args=safe_extra,
                                        )
                                if steal_fallback_in_place:
                                    self.router.reassign_dit_reservation(reserved_dit_gpu, resident_gpu, est_dit_ms)
                                    dst_gpu = reserved_dit_gpu = resident_gpu
                                    dit_ctx_id, ephemeral_gen_ctx, needs_return_ship, turn_is_dual_local = ctx_id, False, False, True
                                    t_dq_fb = time.perf_counter()
                                    await self._acquire_exclusive_gpu(
                                        dst_gpu, est_mem_bytes=est_dit_mem_b, est_exec_ms=est_dit_ms, slo_deadline_ms=dit_dl_ms,
                                        op_priority=1, session_slo_intact=session_slo_intact, completed_turns=ti, sunk_compute_ms=sess_sunk_compute_ms,
                                    )
                                    try:
                                        turn_q_ms += max(0.0, (time.perf_counter() - t_dq_fb) * 1000.0)
                                        guard_on = bool(getattr(eff_policy, "enable_dit_slo_preempt_guard", False))
                                        raw_live_sl = dit_dl_ms - (time.perf_counter() * 1000.0) - est_dit_ms
                                        sl, in_now, crit = _compute_dit_slo_flags(
                                            dit_dl_ms, est_dit_ms, turn.height, session_slo_intact,
                                            guard_enabled=guard_on,
                                        )
                                        dit_res = await self._exec_dit_on_locked_gpu(
                                            dst_gpu, dit_ctx_id, turn, ti, save_tmp=save_tmp, ephemeral_gen_ctx=False,
                                            needs_return_ship=False, slo_critical=crit, dit_slo_intact=in_now,
                                            dit_slo_slack_ms=sl, est_dit_ms=est_dit_ms, guard_enabled=guard_on,
                                            live_dit_slack_ms=raw_live_sl, seed=seed, extra_args=safe_extra,
                                        )
                                    finally:
                                        self._gpu_locks[dst_gpu].release()
                            else:
                                try:
                                    guard_on = bool(getattr(eff_policy, "enable_dit_slo_preempt_guard", False))
                                    raw_live_sl = dit_dl_ms - (time.perf_counter() * 1000.0) - est_dit_ms
                                    sl, in_now, crit = _compute_dit_slo_flags(
                                        dit_dl_ms, est_dit_ms, turn.height, session_slo_intact,
                                        guard_enabled=guard_on,
                                    )
                                    dit_res = await self._exec_dit_on_locked_gpu(
                                        dst_gpu, dit_ctx_id, turn, ti, save_tmp=save_tmp, ephemeral_gen_ctx=ephemeral_gen_ctx,
                                        needs_return_ship=needs_return_ship, slo_critical=crit, dit_slo_intact=in_now,
                                        dit_slo_slack_ms=sl, est_dit_ms=est_dit_ms, guard_enabled=guard_on,
                                        live_dit_slack_ms=raw_live_sl, seed=seed, extra_args=safe_extra,
                                    )
                                finally:
                                    self._gpu_locks[dst_gpu].release()
                finally:
                    if holding_src_lock:
                        self._gpu_locks[held_src_gpu].release()
                    if not kv_res_released:
                        self.router.release_kv_reservation(reserved_dit_gpu, reserved_kv_b)
                    self.router.release_dit_reservation(reserved_dit_gpu, est_dit_ms)

                if dit_res.get("status") == "ok" and needs_return_ship:
                    ret_kv_b = max(0, int(dit_res.get("kv_bytes", kv_bytes)))
                    self.router.reserve_kv_bytes(resident_gpu, ret_kv_b)
                    ret_ship: dict[str, Any] = {}
                    try:
                        if ship_mode == "nccl_static":
                            async with self._nccl_transfer_guard(dst_gpu, resident_gpu, dit_ctx_id, ctx_id, include_cfg_dup=False, release_src_ctx=True, est_state_bytes=ret_kv_b) as rs:
                                ret_ship = dict(rs)
                        else:
                            ret_ship = await self._ship_shm(dst_gpu, resident_gpu, dit_ctx_id, ctx_id, include_cfg_dup=False, release_src_ctx=True)
                    finally:
                        self.router.release_kv_reservation(resident_gpu, ret_kv_b, latest_kv_free_bytes=ret_ship.get("kv_free_bytes"), telemetry_seq=ret_ship.get("telemetry_seq"))
                    if ret_ship.get("status") != "ok":
                        if not ret_ship.get("packed_ok") and not ret_ship.get("sent_ok"):
                            try:
                                await self._rpc(dst_gpu, {"op": "RELEASE_CTX", "ctx_id": dit_ctx_id})
                            except Exception:
                                pass
                        dit_res = {"status": "oom", "error": ret_ship.get("error", "return_ship_oom")}
                    else:
                        src_ctx_alive = True
                        kv_bytes = int(ret_ship.get("bytes", ret_kv_b))
                        turn_kv_xfer_ms += float(ret_ship.get("kv_transfer_ms", ret_ship.get("ship_ms", 0.0)))
                        turn_q_ms += float(ret_ship.get("queue_ms", 0.0))
                        if not self.topo.same_node(dst_gpu, resident_gpu):
                            turn_cross_node_ships += 1
                            cross_node_ship_bytes_list.append(kv_bytes)
                        if ship_ms_list and ship_mode == "nccl_static":
                            ship_ms_list[-1] = round(ship_ms_list[-1] + float(ret_ship.get("ship_ms", 0.0)), 3)

                if dit_res["status"] == "rejected":
                    rec = _build_turn_record(
                        turn_idx=ti, modality_plan=plan, status="rejected",
                        ar_ttft_ms=turn_ar_ttft, ar_tpots_ms=turn_ar_tpots, dit_ms=None,
                        height=turn.height, dit_steps=turn.dit_steps, kv_bytes=kv_bytes,
                        shipped=turn_shipped, morphed=turn_morphed, has_image=turn_has_image,
                        num_images=turn_num_images, image_res=turn_image_res,
                        queue_ms=turn_q_ms, h2d_weight_ms=turn_h2d_ms, kv_transfer_ms=turn_kv_xfer_ms,
                        vae_ms=turn_vae_ms, preempt_yield_ms=turn_yield_ms,
                        extra={"slo_met": False, "admission_rejected": True},
                    )
                    return _TurnExecOutcome(
                        session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="rejected",
                        ar_ttft_ms=turn_ar_ttft, ar_tpots_ms=turn_ar_tpots, ar_batch_width=cot_batch_width,
                        height=int(turn.height), dit_steps=int(turn.dit_steps),
                        kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                        path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                        cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                        preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                        queue_ms=turn_q_ms, h2d_weight_ms=turn_h2d_ms, kv_transfer_ms=turn_kv_xfer_ms, vae_ms=turn_vae_ms, preempt_yield_ms=turn_yield_ms,
                        has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                        slo_met=False, error=str(dit_res.get("error", "admission_rejected")),
                        turn_record=rec, ar_observations=ar_observations, add_to_session_breakdown=False,
                    )

                if dit_res["status"] == "oom":
                    src_ctx_alive = False
                    ok_retry, attempt, turn_oom_retries, resident_gpu, next_cid = await self._retry_or_fail_oom(
                        eff_policy=eff_policy, sess_id=state.session_id, turn_idx=ti, turn=turn, attempt=attempt, oom_retries=turn_oom_retries,
                        failed_gpu=dst_gpu, cleanup_targets={(resident_gpu, ctx_id), (dst_gpu, dit_ctx_id)}, kv_bytes=kv_bytes, turn_records=local_turn_records,
                        ar_ttft_ms=turn_ar_ttft, ar_tpots_ms=turn_ar_tpots, shipped=turn_shipped, morphed=turn_morphed,
                        has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                        queue_ms=turn_q_ms, h2d_weight_ms=turn_h2d_ms, kv_transfer_ms=turn_kv_xfer_ms, vae_ms=turn_vae_ms, preempt_yield_ms=turn_yield_ms,
                    )
                    if ok_retry:
                        ctx_id = next_cid
                        state.known_ctx_ids.add(ctx_id)
                        continue
                    return _TurnExecOutcome(
                        session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="oom",
                        ar_ttft_ms=turn_ar_ttft, ar_tpots_ms=turn_ar_tpots, ar_batch_width=cot_batch_width,
                        height=int(turn.height), dit_steps=int(turn.dit_steps),
                        kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                        path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                        cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                        preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                        queue_ms=turn_q_ms, h2d_weight_ms=turn_h2d_ms, kv_transfer_ms=turn_kv_xfer_ms, vae_ms=turn_vae_ms, preempt_yield_ms=turn_yield_ms,
                        has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                        slo_met=False, error=str(dit_res.get("error", "oom")),
                        turn_record=local_turn_records[-1], ar_observations=ar_observations, add_to_session_breakdown=False,
                    )

                if cot_text_pending is not None and not is_tight_mot:
                    bridge_history.append([str(turn.prompt), cot_text_pending])
                turn_yield_count += int(dit_res.get("yield_count", 0))
                if not needs_return_ship:
                    kv_bytes = int(dit_res.get("kv_bytes", kv_bytes))

                loaded_pil = self._load_pil_rgb_detached(save_tmp) if (return_pil and save_tmp is not None) else None
                if save_tmp is not None:
                    if prev_tmp_img is not None and prev_tmp_img != save_tmp and prev_tmp_img in owned_tmp_imgs:
                        Path(prev_tmp_img).unlink(missing_ok=True)
                        owned_tmp_imgs.remove(prev_tmp_img)
                    prev_tmp_img = save_tmp

                turn_q_ms += float(dit_res.get("queue_ms", 0.0))
                turn_h2d_ms += float(dit_res.get("h2d_weight_ms", 0.0))
                turn_loaded_layers, turn_h2d_bytes = max(0, int(dit_res.get("loaded_layers", 0))), max(0, int(dit_res.get("h2d_weight_bytes", 0)))
                turn_reloads = max(0, int(dit_res.get("transient_expert_reloads", 0)))
                if turn_is_dual_local:
                    if turn_loaded_layers > 0 or turn_h2d_bytes > 0:
                        turn_path_b_weight_morphs += 1
                        turn_path_b_morphs += 1
                        turn_morphed = True
                    else:
                        turn_path_b_local_hot += 1
                        turn_local_hot = True
                turn_kv_xfer_ms += float(dit_res.get("kv_transfer_ms", 0.0))
                turn_vae_ms += float(dit_res.get("vae_ms", 0.0))
                turn_yield_ms += float(dit_res.get("preempt_yield_ms", 0.0))

                last_generated_res = max(int(turn.height), int(turn.width))
                dit_ms = (time.perf_counter() - t_dit0) * 1000.0
                dit_comp_ms = max(0.0, dit_ms - turn_q_ms)
                sess_sunk_compute_ms += dit_comp_ms
                self._record_soft_role_demand("dit", dit_comp_ms)
                dit_turn_slo_ok = bool(dit_ms <= eff_policy.dit_turn_slo_for(turn.height, turn.dit_steps))
                if session_slo_intact and not dit_turn_slo_ok:
                    session_slo_intact = False
                turn_slo_ok = bool(cot_ar_slo_ok and dit_turn_slo_ok)
                rec = _build_turn_record(
                    turn_idx=ti, modality_plan=plan, status="ok", ar_ttft_ms=turn_ar_ttft, ar_tpots_ms=turn_ar_tpots,
                    dit_ms=dit_ms, height=turn.height, dit_steps=turn.dit_steps, kv_bytes=kv_bytes,
                    shipped=turn_shipped, morphed=turn_morphed, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                    queue_ms=turn_q_ms, h2d_weight_ms=turn_h2d_ms, kv_transfer_ms=turn_kv_xfer_ms, vae_ms=turn_vae_ms, preempt_yield_ms=turn_yield_ms,
                    extra={
                        "local_hot": turn_local_hot, "loaded_layers": turn_loaded_layers,
                        "h2d_weight_bytes": turn_h2d_bytes, "transient_expert_reloads": turn_reloads,
                        "use_prev_image": bool(turn_use_prev_image),
                        "slo_met": turn_slo_ok,
                    },
                )
                state.has_prior_dit = True
                state.turn_idx = ti + 1
                _sync_state()
                if is_tight_mot and src_ctx_alive and resident_gpu is not None and self._speculative_loopback_enabled(eff_policy):
                    self._schedule_speculative_loopback(resident_gpu, ctx_id)
                if on_turn_complete is not None:
                    on_turn_complete()
                return _TurnExecOutcome(
                    session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="ok",
                    text=(cot_text_pending or ""), tokens=cot_tokens,
                    image_path=(save_tmp if is_caller_saved else None), image_pil=loaded_pil,
                    ar_ttft_ms=turn_ar_ttft, ar_tpots_ms=turn_ar_tpots, ar_batch_width=cot_batch_width,
                    dit_ms=dit_ms, height=int(turn.height), dit_steps=int(turn.dit_steps),
                    kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                    path_a_ships=turn_path_a_ships, path_b_morphs=turn_path_b_morphs,
                    path_b_weight_morphs=turn_path_b_weight_morphs, path_b_local_hot=turn_path_b_local_hot,
                    cross_node_ships=turn_cross_node_ships, cross_node_ship_bytes_list=cross_node_ship_bytes_list,
                    ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                    preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                    transient_expert_reloads=turn_reloads, loaded_layers=turn_loaded_layers, h2d_weight_bytes=turn_h2d_bytes,
                    queue_ms=turn_q_ms, h2d_weight_ms=turn_h2d_ms, kv_transfer_ms=turn_kv_xfer_ms, vae_ms=turn_vae_ms, preempt_yield_ms=turn_yield_ms,
                    has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                    slo_met=turn_slo_ok, turn_record=rec, ar_observations=ar_observations,
                    committed_ar_text=cot_text_pending, add_to_session_breakdown=True,
                )
        except Exception as exc:
            err_rec = _build_turn_record(
                turn_idx=ti, modality_plan=plan, status="error",
                height=(0 if plan == "ar_only" else int(turn.height)), dit_steps=None,
                kv_bytes=kv_bytes, has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
            )
            return _TurnExecOutcome(
                session_id=state.session_id, turn_idx=ti, modality_plan=plan, status="error",
                kv_bytes=kv_bytes, resident_alpha_mean=self._mean_resident_alpha(),
                path_a_ships=turn_path_a_ships, cross_node_ships=turn_cross_node_ships,
                cross_node_ship_bytes_list=cross_node_ship_bytes_list, ship_bytes_list=ship_bytes_list, ship_ms_list=ship_ms_list,
                preempted_ar_count=turn_preempted_ar, yield_count=turn_yield_count, oom_retries=turn_oom_retries,
                has_image=turn_has_image, num_images=turn_num_images, image_res=turn_image_res,
                slo_met=False, error=f"{type(exc).__name__}: {exc}",
                turn_record=err_rec, ar_observations=ar_observations, add_to_session_breakdown=False,
            )
        finally:
            _sync_state()

    def _get_benchmark_driver(self) -> Any:
        drv = getattr(self, "_benchmark_driver", None)
        if drv is None:
            from .benchmark_driver import BenchmarkSuiteDriver
            from .serving_engine import CrossfadeServingEngine

            drv = BenchmarkSuiteDriver(CrossfadeServingEngine.from_cluster(self))
            self._benchmark_driver = drv
        return drv

    async def _run_session_coro(
        self,
        sess: InterleavedSession,
        suite_t0: float,
        eff_policy: EnginePolicyConfig,
        ctrl_handle: int,
        save_outputs_dir: Path | None = None,
        on_turn_complete: Callable[[], float] | None = None,
    ) -> SessionOutcome:
        """Backwards-compatible session runner delegating directly to `BenchmarkSuiteDriver._run_session`."""
        from .benchmark_driver import BenchmarkSuiteDriver
        from .serving_engine import CrossfadeServingEngine

        serving = CrossfadeServingEngine.from_cluster(
            self,
            active_policy=eff_policy,
            epoch_t0=suite_t0,
            ctrl_handle_override=ctrl_handle,
        )
        return await BenchmarkSuiteDriver(serving)._run_session(
            sess,
            suite_t0,
            eff_policy,
            save_outputs_dir=save_outputs_dir,
            on_turn_complete=on_turn_complete,
        )

    async def _collect_and_aggregate_report(
        self,
        eff_policy: EnginePolicyConfig,
        suite_name: str,
        eff_qps: float,
        wall_s: float,
        outcomes: list[SessionOutcome],
        alpha_timeline: list[dict[str, float]],
    ) -> ClusterRunReport:
        raw_stats = await asyncio.gather(*(self._rpc(g, {"op": "GET_STATS"}) for g in range(eff_policy.num_gpus)), return_exceptions=True)
        util_keys = (
            ("nvml_sm_util_mean_pct", "nvml_sm_util_samples"),
            ("nvml_mem_util_mean_pct", "nvml_mem_util_samples"),
            ("effective_hbm_util_mean_pct", "effective_hbm_util_samples"),
        )
        util_samples: dict[str, list[float]] = {k: [] for k, _ in util_keys}
        stat_res: list[dict[str, Any]] = []
        nvml_apps_by_rank: dict[str, Any] = {}
        peak_nvml_by_rank: dict[str, float] = {}
        max_stray_pids, max_stray_mib = 0, 0.0

        for g_idx, item in enumerate(raw_stats):
            if not isinstance(item, Mapping):
                stat_res.append({"oom_count": 0})
                continue
            st_d = dict(item)
            rk = str(st_d.get("rank", g_idx))
            if isinstance(st_d.get("peak_nvml_used_mib"), (int, float)):
                peak_nvml_by_rank[rk] = round(float(st_d["peak_nvml_used_mib"]), 2)
            if "nvml_compute_apps" in st_d:
                sc, sm = int(st_d.get("nvml_stray_pid_count", 0) or 0), round(float(st_d.get("nvml_stray_used_mib", 0.0) or 0.0), 2)
                max_stray_pids, max_stray_mib = max(max_stray_pids, sc), max(max_stray_mib, sm)
                nvml_apps_by_rank[rk] = {
                    "worker_pid": int(st_d.get("worker_pid", 0) or 0), "device": str(st_d.get("nvml_device_selector", "")),
                    "pid_match_mode": str(st_d.get("nvml_pid_match_mode", "")), "apps": list(st_d.get("nvml_compute_apps") or ()),
                    "stray_pid_count": sc, "stray_used_mib": sm,
                }
            for mean_k, cnt_k in util_keys:
                val = st_d.get(mean_k)
                if isinstance(val, (int, float)) and int(st_d.get(cnt_k, 1 if float(val) > 0.0 else 0)) > 0:
                    fval = round(float(val), 2)
                    st_d[mean_k] = fval
                    util_samples[mean_k].append(fval)
                else:
                    st_d.pop(mean_k, None)
            stat_res.append(st_d)

        cluster_utils = {k: (round(sum(vs) / float(len(vs)), 2) if vs else None) for k, vs in util_samples.items()}
        if stat_res:
            stat_res[0]["alpha_timeline"] = alpha_timeline
        else:
            stat_res.append({"oom_count": 0, "alpha_timeline": alpha_timeline, **{k: v for k, v in cluster_utils.items() if v is not None}})

        agg = control_rpc(
            "ctrl.aggregate_report",
            {
                "policy": eff_policy.to_dict(), "suite_name": str(suite_name), "offered_qps": float(eff_qps),
                "wall_seconds": float(wall_s), "host_shmem_delta_gib": float(self.host_shmem_delta_gib),
                "outcomes": [asdict(o) for o in outcomes], "worker_stats": stat_res,
            },
            lib=self._lib,
        )
        for k, v in cluster_utils.items():
            if k not in agg or (agg.get(k) is None and v is not None):
                agg[k] = v
        agg.update(self._aggregate_gpu_lock_stats())
        agg["work_steals_total"] = int(self._work_steal_pool.work_steals_total) if self._work_steal_pool is not None else 0

        # Aggregate in-place expert reload telemetry transparently alongside Path-B routing morphs.
        worker_reloads = 0
        worker_has_reload_key = False
        worker_reload_layers = 0
        worker_h2d_bytes = 0
        worker_evictions = 0
        for st_d in stat_res:
            vs = st_d.get("vmm_stats") if isinstance(st_d.get("vmm_stats"), Mapping) else {}
            if "transient_expert_reloads" in st_d or "vmm_expert_reloads_after_eviction" in st_d:
                worker_has_reload_key = True
                worker_reloads += max(
                    0,
                    int(st_d.get("transient_expert_reloads", st_d.get("vmm_expert_reloads_after_eviction", 0)) or 0),
                )
            w_layers = max(
                int(st_d.get("vmm_expert_reload_layers", 0) or 0),
                int(vs.get("expert_prefetch_layers_completed", 0) or 0),
            )
            w_h2d = max(
                int(st_d.get("vmm_expert_h2d_bytes", 0) or 0),
                int(vs.get("expert_h2d_bytes_total", 0) or 0),
            )
            w_ev = int(vs.get("expert_auto_evictions_for_transient", 0) or 0) + int(vs.get("expert_auto_evictions_for_kv", 0) or 0)
            worker_reload_layers += max(0, w_layers)
            worker_h2d_bytes += max(0, w_h2d)
            worker_evictions += max(0, w_ev)
        sess_reloads = sum(max(0, int(o.transient_expert_reloads)) for o in outcomes)
        if worker_has_reload_key:
            eff_transient_reloads = max(worker_reloads, sess_reloads)
        elif sess_reloads > 0:
            eff_transient_reloads = sess_reloads
        elif worker_reload_layers > 0 and worker_evictions > 0:
            turn_reload_events = sum(
                1 for o in outcomes for tr in (o.turn_records or ()) if int(tr.get("loaded_layers", 0) or 0) > 0
            )
            eff_transient_reloads = max(1, turn_reload_events)
        else:
            eff_transient_reloads = 0
        agg["transient_expert_reloads"] = int(eff_transient_reloads)
        agg["vmm_expert_reload_layers"] = int(worker_reload_layers)
        agg["vmm_expert_h2d_bytes"] = int(worker_h2d_bytes)

        # Compatibility guard ONLY for legacy C++ `.so` builds lacking native `"rejected"` session accounting.
        if "rejected_sessions" not in agg:
            rejected_cnt = sum(1 for o in outcomes if o.status == "rejected")
            win_mode = str(agg.get("steady_state_window_mode", "session_trim"))
            win_start_s = float(agg.get("steady_window_start_s", 0.0))
            win_end_s = float(agg.get("steady_window_end_s", 0.0))
            if win_mode == "time":
                steady_rejected_cnt = sum(
                    1
                    for o in outcomes
                    if o.status == "rejected" and (win_start_s - 1e-9) <= float(o.arrival_offset_s) <= (win_end_s + 1e-9)
                )
            else:
                n_out = len(outcomes)
                trim = int(n_out * float(eff_policy.steady_state_trim_frac)) if n_out >= 20 else 0
                cb = trim if (trim > 0 and trim * 2 < n_out) else 0
                ce = (n_out - trim) if (trim > 0 and trim * 2 < n_out) else n_out
                steady_rejected_cnt = sum(1 for o in outcomes[cb:ce] if o.status == "rejected")
            agg["rejected_sessions"] = int(rejected_cnt)
            agg["steady_rejected_sessions"] = int(steady_rejected_cnt)
            agg["error_sessions"] = max(0, int(agg.get("error_sessions", 0)) - int(rejected_cnt))
            agg["status"] = "ok" if int(agg["error_sessions"]) == 0 else "check_failed"

        agg.setdefault("alpha_timeline", alpha_timeline)
        if nvml_apps_by_rank:
            agg.update(nvml_compute_apps_by_rank=nvml_apps_by_rank, nvml_max_stray_pid_count=max_stray_pids, nvml_max_stray_used_mib=round(max_stray_mib, 2))
        if peak_nvml_by_rank:
            agg["peak_nvml_by_rank_mib"] = peak_nvml_by_rank
        return ClusterRunReport.from_dict(agg)

    async def _run_suite_async(
        self,
        suite: WorkloadSuite,
        target_qps: float | None,
        burstgpt_deltas: list[float] | None,
        gentd26_deltas: list[float] | None,
        save_outputs_dir: Path | None = None,
        run_options: RunWindowOptions | None = None,
    ) -> ClusterRunReport:
        driver = self._get_benchmark_driver()
        report = await driver.run_suite_async(
            suite,
            target_qps=target_qps,
            burstgpt_deltas=burstgpt_deltas,
            gentd26_deltas=gentd26_deltas,
            save_outputs_dir=save_outputs_dir,
            run_options=run_options,
        )
        self._suites_completed = int(driver._suites_completed)
        return report

    def run_suite(
        self,
        suite: WorkloadSuite,
        target_qps: float | None = None,
        burstgpt_deltas: list[float] | None = None,
        gentd26_deltas: list[float] | None = None,
        save_outputs_dir: Path | None = None,
        *,
        run_options: RunWindowOptions | None = None,
    ) -> ClusterRunReport:
        if not self._started:
            self.start()
        return asyncio.run(self._run_suite_async(suite, target_qps, burstgpt_deltas, gentd26_deltas, save_outputs_dir, run_options))

    def shutdown(self) -> None:
        self._benchmark_driver = None
        for lk in self._gpu_locks:
            if hasattr(lk, "close"):
                lk.close()
        self._gpu_locks = []
        try:
            self.fleet.shutdown()
        finally:
            if self._started:
                shutil.rmtree(self.tmp_root, ignore_errors=True)
            self._started = False


__all__ = [
    "ClusterRunReport",
    "ClusterStateShipper",
    "ClusterWorkStealPool",
    "MemorySlackGpuLock",
    "MorphServeClusterEngine",
    "SessionOutcome",
    "sanitize_filename_token",
]
