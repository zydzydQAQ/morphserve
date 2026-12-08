"""Deep online cluster serving seam (`CrossfadeServingEngine`) with persistent multi-turn CPTG sessions."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
import time
from types import MappingProxyType
from typing import Any, Literal

from morphserve.router import ClusterTopologyProfile

from .cluster_engine import (
    ClusterRunReport,
    MorphServeClusterEngine,
    SessionOutcome,
    _SessionExecState,
    _TurnExecOutcome,
)
from .config import EnginePolicyConfig
from .worker_runtime import WorkerFleet
from .workload import InterleavedTurn

_VALID_MODALITY_PLANS = frozenset({"ar_only", "cot_then_dit", "dit_t2i", "dit_edit"})


@dataclass(frozen=True, slots=True)
class TurnRequest:
    """Immutable online turn submission contract for `CrossfadeServingEngine.submit_turn`."""

    prompt: str
    modality_plan: Literal["ar_only", "cot_then_dit", "dit_t2i", "dit_edit"] = "ar_only"
    image_paths: tuple[str, ...] = ()
    use_prev_image: bool = False
    height: int = 512
    width: int = 512
    dit_steps: int = 20
    max_ar_tokens: int = 48
    seed: int | None = None
    save_image_path: Path | None = None
    return_pil: bool = False
    end_session: bool = False
    extra_args: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.modality_plan not in _VALID_MODALITY_PLANS:
            raise ValueError(
                f"Unsupported modality_plan={self.modality_plan!r}; expected one of {sorted(_VALID_MODALITY_PLANS)}"
            )
        if not isinstance(self.image_paths, tuple):
            object.__setattr__(self, "image_paths", tuple(str(p) for p in self.image_paths))
        if self.save_image_path is not None and not isinstance(self.save_image_path, Path):
            object.__setattr__(self, "save_image_path", Path(self.save_image_path))


@dataclass(frozen=True, slots=True)
class TurnResult:
    """Immutable per-turn result and fine-grained telemetry returned by `CrossfadeServingEngine.submit_turn`."""

    session_id: str
    turn_idx: int
    modality_plan: str
    status: Literal["ok", "oom", "rejected", "error"]
    text: str = ""
    tokens: int = 0
    image_path: str | None = None
    image_pil: Any | None = None
    ar_ttft_ms: float | None = None
    ar_tpots_ms: tuple[float, ...] = ()
    ar_batch_width: int = 1
    dit_ms: float | None = None
    kv_bytes: int = 0
    resident_alpha_mean: float = 1.0
    path_a_shipped: bool = False
    path_b_morphed: bool = False
    path_b_local_hot: bool = False
    cross_node_ship_bytes: int = 0
    ship_bytes: int = 0
    ship_ms: float = 0.0
    preempted_ar: bool = False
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
    path_a_ship_count: int = 0
    cross_node_ship_count: int = 0
    cross_node_ship_bytes_list: tuple[int, ...] = ()
    ship_bytes_list: tuple[int, ...] = ()
    ship_ms_list: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class ClusterSnapshot:
    """Read-only point-in-time health and telemetry snapshot of `CrossfadeServingEngine`."""

    started: bool
    epoch_id: int
    num_gpus: int
    active_sessions: int
    faulted_ranks: Mapping[int, str]
    mean_expert_alpha: float
    worker_alphas: Mapping[int, float]
    worker_kv_free_bytes: Mapping[int, int]
    host_shmem_delta_gib: float
    queue_reorders_total: int
    queue_memory_bypasses_total: int
    queue_starvation_promotions_total: int
    modality_sticky_boosts_total: int
    work_steals_total: int
    worker_stats: tuple[Mapping[str, Any], ...] = ()


@dataclass
class _LiveSessionState(_SessionExecState):
    """Persistent online CPTG session residency guarded by a per-session `asyncio.Lock`."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _outcome_to_turn_result(outcome: _TurnExecOutcome) -> TurnResult:
    status_val: Literal["ok", "oom", "rejected", "error"]
    if outcome.status in ("ok", "oom", "rejected", "error"):
        status_val = outcome.status  # type: ignore[assignment]
    else:
        status_val = "error"
    path_a_ship_count = int(outcome.path_a_ships)
    cross_node_ship_count = int(outcome.cross_node_ships)
    cross_node_ship_bytes_list = tuple(int(x) for x in outcome.cross_node_ship_bytes_list)
    ship_bytes_list = tuple(int(x) for x in outcome.ship_bytes_list)
    ship_ms_list = tuple(float(x) for x in outcome.ship_ms_list)
    return TurnResult(
        session_id=outcome.session_id,
        turn_idx=int(outcome.turn_idx),
        modality_plan=str(outcome.modality_plan),
        status=status_val,
        text=str(outcome.text),
        tokens=int(outcome.tokens),
        image_path=outcome.image_path,
        image_pil=outcome.image_pil,
        ar_ttft_ms=outcome.ar_ttft_ms,
        ar_tpots_ms=tuple(float(x) for x in outcome.ar_tpots_ms),
        ar_batch_width=int(outcome.ar_batch_width),
        dit_ms=outcome.dit_ms,
        kv_bytes=int(outcome.kv_bytes),
        resident_alpha_mean=float(outcome.resident_alpha_mean),
        path_a_shipped=bool(path_a_ship_count > 0),
        path_b_morphed=bool(outcome.path_b_morphs > 0),
        path_b_local_hot=bool(outcome.path_b_local_hot > 0),
        cross_node_ship_bytes=int(sum(cross_node_ship_bytes_list)),
        ship_bytes=int(sum(ship_bytes_list)),
        ship_ms=round(float(sum(ship_ms_list)), 3),
        preempted_ar=bool(outcome.preempted_ar_count > 0),
        yield_count=int(outcome.yield_count),
        oom_retries=int(outcome.oom_retries),
        transient_expert_reloads=int(outcome.transient_expert_reloads),
        loaded_layers=int(outcome.loaded_layers),
        h2d_weight_bytes=int(outcome.h2d_weight_bytes),
        queue_ms=float(outcome.queue_ms),
        h2d_weight_ms=float(outcome.h2d_weight_ms),
        kv_transfer_ms=float(outcome.kv_transfer_ms),
        vae_ms=float(outcome.vae_ms),
        preempt_yield_ms=float(outcome.preempt_yield_ms),
        has_image=bool(outcome.has_image),
        num_images=int(outcome.num_images),
        image_res=int(outcome.image_res),
        slo_met=bool(outcome.slo_met),
        error=str(outcome.error),
        path_a_ship_count=path_a_ship_count,
        cross_node_ship_count=cross_node_ship_count,
        cross_node_ship_bytes_list=cross_node_ship_bytes_list,
        ship_bytes_list=ship_bytes_list,
        ship_ms_list=ship_ms_list,
    )


class CrossfadeServingEngine:
    """Deep online cluster runtime owning persistent CPTG session residency, Path A/B routing, and worker execution."""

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
        self._cluster = MorphServeClusterEngine(
            policy,
            model_dir=model_dir,
            bench_root=bench_root,
            tmp_root=tmp_root,
            fleet=fleet,
            topology=topology,
            vae_batch_size=vae_batch_size,
        )
        self._active_policy: EnginePolicyConfig = policy
        self._sessions: dict[str, _LiveSessionState] = {}
        self._epoch_id: int = 0
        self._epoch_t0: float = time.perf_counter()

    @property
    def policy(self) -> EnginePolicyConfig:
        return self._cluster.policy

    @property
    def active_policy(self) -> EnginePolicyConfig:
        return self._active_policy

    @property
    def topo(self) -> ClusterTopologyProfile:
        return self._cluster.topo

    @property
    def router(self) -> Any:
        return self._cluster.router

    @property
    def fleet(self) -> WorkerFleet:
        return self._cluster.fleet

    @property
    def model_dir(self) -> Path:
        return self._cluster.model_dir

    @property
    def bench_root(self) -> Path:
        return self._cluster.bench_root

    @property
    def tmp_root(self) -> Path:
        return self._cluster.tmp_root

    @property
    def started(self) -> bool:
        return bool(self._cluster._started)

    @property
    def epoch_id(self) -> int:
        return int(self._epoch_id)

    @property
    def host_shmem_delta_gib(self) -> float:
        return float(self._cluster.host_shmem_delta_gib)

    def start(self) -> dict[str, Any]:
        """Start worker fleet, initialize router telemetry, and activate the persistent control engine."""
        summary = self._cluster.start()
        self._active_policy = self._cluster.policy
        self._epoch_t0 = time.perf_counter()
        return summary

    def shutdown(self) -> None:
        """Clean up local scratch files, clear session table, and shut down the worker fleet."""
        for st in list(self._sessions.values()):
            for p_img in list(st.owned_tmp_imgs):
                Path(p_img).unlink(missing_ok=True)
            st.owned_tmp_imgs.clear()
            st.prev_tmp_img = None
        self._sessions.clear()
        self._cluster.shutdown()

    def __enter__(self) -> "CrossfadeServingEngine":
        if not self.started:
            self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()

    async def __aenter__(self) -> "CrossfadeServingEngine":
        if not self.started:
            self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.started and self._sessions:
            await asyncio.gather(
                *(self.close_session(sid) for sid in list(self._sessions.keys())),
                return_exceptions=True,
            )
        if self.started:
            try:
                await self._cluster._drain_bg_releases()
            except Exception:
                pass
        self.shutdown()

    async def submit_turn(
        self,
        session_id: str,
        req: TurnRequest,
        *,
        on_turn_complete: Callable[[], Any] | None = None,
    ) -> TurnResult:
        """Execute one interactive CPTG turn, preserving or atomically releasing session KV residency."""
        if not self.started:
            raise RuntimeError("CrossfadeServingEngine not started")
        sid = str(session_id)
        while True:
            state = self._sessions.get(sid)
            if state is None:
                state = _LiveSessionState(session_id=sid)
                self._sessions[sid] = state
            async with state.lock:
                if self._sessions.get(sid) is not state:
                    continue
                return await self._submit_turn_locked(state, req, on_turn_complete=on_turn_complete)

    async def _submit_turn_locked(
        self,
        state: _LiveSessionState,
        req: TurnRequest,
        *,
        on_turn_complete: Callable[[], Any] | None = None,
    ) -> TurnResult:
        turn = InterleavedTurn(
            turn_idx=state.turn_idx,
            modality_plan=str(req.modality_plan),
            prompt=str(req.prompt),
            image_paths=list(req.image_paths),
            height=int(req.height),
            width=int(req.width),
            dit_steps=int(req.dit_steps),
            max_ar_tokens=int(req.max_ar_tokens),
            use_prev_image=bool(req.use_prev_image),
        )
        outcome = await self._cluster._execute_single_turn(
            state,
            turn,
            eff_policy=self._active_policy,
            ctrl_handle=self._cluster._ctrl_handle,
            epoch_t0=self._epoch_t0,
            save_image_path=req.save_image_path,
            return_pil=bool(req.return_pil),
            seed=req.seed,
            on_turn_complete=on_turn_complete,
        )
        result = _outcome_to_turn_result(outcome)
        if req.end_session or result.status != "ok":
            try:
                await self._cluster._release_session_resources(state, self._cluster._ctrl_handle)
                await self._cluster._drain_bg_releases_for_ctxs(state.known_ctx_ids)
            finally:
                if self._sessions.get(state.session_id) is state:
                    self._sessions.pop(state.session_id, None)
        return result

    async def close_session(self, session_id: str) -> None:
        """Idempotently release worker KV, scratch images, and C++ control state for `session_id`."""
        sid = str(session_id)
        state = self._sessions.get(sid)
        if state is None:
            return
        async with state.lock:
            if self._sessions.get(sid) is not state:
                return
            try:
                await self._cluster._release_session_resources(state, self._cluster._ctrl_handle)
                await self._cluster._drain_bg_releases()
            finally:
                if self._sessions.get(sid) is state:
                    self._sessions.pop(sid, None)

    async def health(self, *, include_workers: bool = False) -> ClusterSnapshot:
        """Return a read-only cluster snapshot; issues zero worker RPCs unless `include_workers=True`."""
        n_gpus = int(self._active_policy.num_gpus)
        with self._cluster._fut_lock:
            faulted = MappingProxyType(dict(self._cluster._faulted_ranks))

        ws = self._cluster.router.worker_states_snapshot()
        worker_alphas_raw = {int(g): float(w.expert_alpha) for g, w in ws.items()}
        worker_kv_raw = {int(g): int(w.kv_free_bytes) for g, w in ws.items()}
        mean_alpha = (
            round(sum(worker_alphas_raw.values()) / float(len(worker_alphas_raw)), 4)
            if worker_alphas_raw
            else 1.0
        )

        worker_stats_list: list[Mapping[str, Any]] = []
        if include_workers and self.started:
            raw_stats = await asyncio.gather(
                *(self._cluster._rpc(g, {"op": "GET_STATS"}) for g in range(n_gpus)),
                return_exceptions=True,
            )
            for g_idx, item in enumerate(raw_stats):
                if isinstance(item, Mapping):
                    worker_stats_list.append(MappingProxyType(dict(item)))
                else:
                    worker_stats_list.append(
                        MappingProxyType({"rank": g_idx, "status": "error", "error": str(item)})
                    )

        return ClusterSnapshot(
            started=self.started,
            epoch_id=int(self._epoch_id),
            num_gpus=n_gpus,
            active_sessions=int(len(self._sessions)),
            faulted_ranks=faulted,
            mean_expert_alpha=float(mean_alpha),
            worker_alphas=MappingProxyType(worker_alphas_raw),
            worker_kv_free_bytes=MappingProxyType(worker_kv_raw),
            host_shmem_delta_gib=float(self._cluster.host_shmem_delta_gib),
            queue_reorders_total=int(sum(lk.stats().get("reorders_total", 0) for lk in self._cluster._gpu_locks)),
            queue_memory_bypasses_total=int(
                sum(lk.stats().get("memory_bypasses_total", 0) for lk in self._cluster._gpu_locks)
            ),
            queue_starvation_promotions_total=int(
                sum(lk.stats().get("starvation_promotions_total", 0) for lk in self._cluster._gpu_locks)
            ),
            modality_sticky_boosts_total=int(
                sum(lk.stats().get("modality_sticky_boosts_total", 0) for lk in self._cluster._gpu_locks)
            ),
            work_steals_total=(
                int(self._cluster._work_steal_pool.work_steals_total)
                if self._cluster._work_steal_pool is not None
                else 0
            ),
            worker_stats=tuple(worker_stats_list),
        )

    async def reset_epoch(
        self,
        eff_policy: EnginePolicyConfig | None = None,
        *,
        reset_alpha: bool = True,
    ) -> ClusterSnapshot:
        """Reset worker, lock, router, and C++ control state for a fresh epoch without mutating `self.policy`."""
        if not self.started:
            raise RuntimeError("CrossfadeServingEngine not started")
        if len(self._sessions) > 0:
            raise RuntimeError(
                f"Cannot reset_epoch while {len(self._sessions)} online session(s) are active"
            )
        target_policy = eff_policy if eff_policy is not None else self._cluster.policy
        n_gpus = int(target_policy.num_gpus)

        await self._cluster._drain_bg_releases()
        self._cluster._reset_rank_runtime_state(n_gpus, rebuild_locks_policy=target_policy)
        self._cluster.router.pacer.reset_analytical_slots()
        if self._cluster.pacer is not None and self._cluster.pacer is not self._cluster.router.pacer:
            self._cluster.pacer.reset_analytical_slots()
        self._cluster._replace_ctrl_handle(target_policy)

        reset_acks = await asyncio.gather(
            *(self._cluster._rpc(g, {"op": "RESET_SUITE", "reset_alpha": bool(reset_alpha)}) for g in range(n_gpus))
        )
        if reset_alpha:
            self._cluster._init_router_workers_from_acks({g: reset_acks[g] for g in range(n_gpus)})

        self._active_policy = target_policy
        self._epoch_id += 1
        self._epoch_t0 = time.perf_counter()
        return await self.health(include_workers=False)

    # ---- Shared internal hooks consumed by `BenchmarkSuiteDriver` (zero duplication) ----

    def _mean_resident_alpha(self) -> float:
        return self._cluster._mean_resident_alpha()

    async def _drain_bg_releases(self) -> None:
        await self._cluster._drain_bg_releases()

    def _evaluate_session_slos(self, eff_policy: EnginePolicyConfig, **kwargs: Any) -> dict[str, Any]:
        return self._cluster._evaluate_session_slos(eff_policy, **kwargs)

    async def _collect_and_aggregate_report(
        self,
        eff_policy: EnginePolicyConfig,
        suite_name: str,
        eff_qps: float,
        wall_s: float,
        outcomes: list[SessionOutcome],
        alpha_timeline: list[dict[str, float]],
    ) -> ClusterRunReport:
        return await self._cluster._collect_and_aggregate_report(
            eff_policy, suite_name, eff_qps, wall_s, outcomes, alpha_timeline
        )


__all__ = [
    "ClusterSnapshot",
    "CrossfadeServingEngine",
    "TurnRequest",
    "TurnResult",
]
