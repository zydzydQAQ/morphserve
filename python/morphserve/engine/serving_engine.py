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
    path_b_weight_morphs: int = 0
    height: int = 0
    dit_steps: int = 0
    cross_node_ship_count: int = 0
    cross_node_ship_bytes_list: tuple[int, ...] = ()
    ship_bytes_list: tuple[int, ...] = ()
    ship_ms_list: tuple[float, ...] = ()
    turn_record: Mapping[str, Any] | None = None
    ar_observations: tuple[Mapping[str, Any], ...] = ()
    committed_ar_text: str | None = None
    add_to_session_breakdown: bool = True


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
    frozen_turn_record = MappingProxyType(dict(outcome.turn_record)) if outcome.turn_record else None
    frozen_ar_obs = tuple(
        MappingProxyType(
            {
                **dict(obs),
                "tpots_ms": tuple(float(x) for x in obs.get("tpots_ms", ())),
            }
        )
        for obs in outcome.ar_observations
    )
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
        path_b_weight_morphs=int(outcome.path_b_weight_morphs),
        height=int(outcome.height),
        dit_steps=int(outcome.dit_steps),
        cross_node_ship_count=cross_node_ship_count,
        cross_node_ship_bytes_list=cross_node_ship_bytes_list,
        ship_bytes_list=ship_bytes_list,
        ship_ms_list=ship_ms_list,
        turn_record=frozen_turn_record,
        ar_observations=frozen_ar_obs,
        committed_ar_text=outcome.committed_ar_text,
        add_to_session_breakdown=bool(outcome.add_to_session_breakdown),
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
        self._ctrl_handle_override: int | None = None
        self._active_turns: int = 0
        self._resetting: bool = False
        self._epoch_loop: asyncio.AbstractEventLoop | None = None
        self._epoch_idle_ev: asyncio.Event | None = None
        self._epoch_ready_ev: asyncio.Event | None = None

    @classmethod
    def from_cluster(
        cls,
        cluster: MorphServeClusterEngine,
        *,
        active_policy: EnginePolicyConfig | None = None,
        epoch_t0: float | None = None,
        ctrl_handle_override: int | None = None,
    ) -> "CrossfadeServingEngine":
        """Wrap an existing `MorphServeClusterEngine` without duplicating fleet/router/control state."""
        inst = cls.__new__(cls)
        inst._cluster = cluster
        inst._active_policy = active_policy if active_policy is not None else cluster.active_policy
        inst._sessions = {}
        inst._epoch_id = 0
        inst._epoch_t0 = time.perf_counter() if epoch_t0 is None else float(epoch_t0)
        inst._ctrl_handle_override = ctrl_handle_override
        inst._active_turns = 0
        inst._resetting = False
        inst._epoch_loop = None
        inst._epoch_idle_ev = None
        inst._epoch_ready_ev = None
        return inst

    def _ensure_epoch_events(self) -> tuple[asyncio.Event, asyncio.Event]:
        loop = asyncio.get_running_loop()
        if self._epoch_loop is not loop or self._epoch_idle_ev is None or self._epoch_ready_ev is None:
            self._epoch_loop = loop
            self._epoch_idle_ev = asyncio.Event()
            self._epoch_ready_ev = asyncio.Event()
            if self._active_turns == 0:
                self._epoch_idle_ev.set()
            if not self._resetting:
                self._epoch_ready_ev.set()
        return self._epoch_idle_ev, self._epoch_ready_ev

    async def _acquire_turn_epoch_slot(self) -> None:
        while True:
            idle_ev, ready_ev = self._ensure_epoch_events()
            if not self._resetting:
                self._active_turns += 1
                idle_ev.clear()
                return
            await ready_ev.wait()

    def _release_turn_epoch_slot(self) -> None:
        self._active_turns = max(0, self._active_turns - 1)
        if self._active_turns == 0 and self._epoch_idle_ev is not None:
            self._epoch_idle_ev.set()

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
        return bool(self._cluster.started)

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
            await asyncio.to_thread(self.start)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.started and self._sessions:
            await asyncio.gather(
                *(self.close_session(sid) for sid in list(self._sessions.keys())),
                return_exceptions=True,
            )
        if self.started:
            try:
                await self._cluster.drain_bg_releases()
            except Exception:
                pass
        await asyncio.to_thread(self.shutdown)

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
        await self._acquire_turn_epoch_slot()
        try:
            while True:
                state = self._sessions.get(sid)
                if state is None:
                    state = _LiveSessionState(session_id=sid)
                    self._sessions[sid] = state
                async with state.lock:
                    if self._sessions.get(sid) is not state:
                        continue
                    return await self._submit_turn_locked(state, req, on_turn_complete=on_turn_complete)
        finally:
            self._release_turn_epoch_slot()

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
        try:
            outcome = await self._cluster.execute_turn(
                state,
                turn,
                eff_policy=self._active_policy,
                ctrl_handle=self._ctrl_handle_override,
                epoch_t0=self._epoch_t0,
                save_image_path=req.save_image_path,
                return_pil=bool(req.return_pil),
                seed=req.seed,
                extra_args=dict(req.extra_args) if req.extra_args else None,
                on_turn_complete=on_turn_complete,
            )
        except BaseException:
            try:
                await asyncio.shield(
                    self._cluster.release_session(
                        state,
                        ctrl_handle=self._ctrl_handle_override,
                        drain_ctxs=True,
                    )
                )
            except BaseException:
                pass
            finally:
                if self._sessions.get(state.session_id) is state:
                    self._sessions.pop(state.session_id, None)
            raise
        result = _outcome_to_turn_result(outcome)
        if req.end_session or result.status != "ok":
            try:
                await asyncio.shield(
                    self._cluster.release_session(
                        state,
                        ctrl_handle=self._ctrl_handle_override,
                        drain_ctxs=True,
                    )
                )
            finally:
                if self._sessions.get(state.session_id) is state:
                    self._sessions.pop(state.session_id, None)
        return result

    async def close_session(self, session_id: str) -> None:
        """Idempotently release worker KV, scratch images, and C++ control state for `session_id`."""
        sid = str(session_id)
        if sid not in self._sessions:
            return
        await self._acquire_turn_epoch_slot()
        try:
            state = self._sessions.get(sid)
            if state is None:
                return
            async with state.lock:
                if self._sessions.get(sid) is not state:
                    return
                try:
                    await asyncio.shield(
                        self._cluster.release_session(
                            state,
                            ctrl_handle=self._ctrl_handle_override,
                            drain_ctxs=True,
                        )
                    )
                finally:
                    if self._sessions.get(sid) is state:
                        self._sessions.pop(sid, None)
        finally:
            self._release_turn_epoch_slot()

    async def health(self, *, include_workers: bool = False) -> ClusterSnapshot:
        """Return a read-only cluster snapshot; issues zero worker RPCs unless `include_workers=True`."""
        parts = await self._cluster.health_snapshot_parts(include_workers=include_workers)
        return ClusterSnapshot(
            started=self.started,
            epoch_id=int(self._epoch_id),
            num_gpus=int(parts["num_gpus"]),
            active_sessions=int(len(self._sessions)),
            faulted_ranks=MappingProxyType(dict(parts["faulted_ranks"])),
            mean_expert_alpha=float(parts["mean_expert_alpha"]),
            worker_alphas=MappingProxyType(dict(parts["worker_alphas"])),
            worker_kv_free_bytes=MappingProxyType(dict(parts["worker_kv_free_bytes"])),
            host_shmem_delta_gib=float(parts["host_shmem_delta_gib"]),
            queue_reorders_total=int(parts["queue_reorders_total"]),
            queue_memory_bypasses_total=int(parts["queue_memory_bypasses_total"]),
            queue_starvation_promotions_total=int(parts["queue_starvation_promotions_total"]),
            modality_sticky_boosts_total=int(parts["modality_sticky_boosts_total"]),
            work_steals_total=int(parts["work_steals_total"]),
            worker_stats=tuple(MappingProxyType(dict(st)) for st in parts["worker_stats"]),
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
        while True:
            idle_ev, ready_ev = self._ensure_epoch_events()
            if not self._resetting:
                self._resetting = True
                ready_ev.clear()
                break
            await ready_ev.wait()
        try:
            while self._active_turns > 0:
                idle_ev, _ = self._ensure_epoch_events()
                await idle_ev.wait()
            if len(self._sessions) > 0:
                raise RuntimeError(
                    f"Cannot reset_epoch while {len(self._sessions)} online session(s) are active"
                )
            target_policy = eff_policy if eff_policy is not None else self._cluster.policy
            await self._cluster.reset_epoch_state(target_policy, reset_alpha=reset_alpha)
            self._active_policy = target_policy
            self._epoch_id += 1
            self._epoch_t0 = time.perf_counter()
            return await self.health(include_workers=False)
        finally:
            self._resetting = False
            if self._epoch_ready_ev is not None:
                self._epoch_ready_ev.set()

    # ---- Shared internal hooks consumed by `BenchmarkSuiteDriver` (zero duplication) ----

    def _mean_resident_alpha(self) -> float:
        return self._cluster.mean_resident_alpha()

    async def _drain_bg_releases(self) -> None:
        await self._cluster.drain_bg_releases()

    def _evaluate_session_slos(self, eff_policy: EnginePolicyConfig, **kwargs: Any) -> dict[str, Any]:
        return self._cluster.evaluate_session_slos(eff_policy, **kwargs)

    async def _collect_and_aggregate_report(
        self,
        eff_policy: EnginePolicyConfig,
        suite_name: str,
        eff_qps: float,
        wall_s: float,
        outcomes: list[SessionOutcome],
        alpha_timeline: list[dict[str, float]],
    ) -> ClusterRunReport:
        return await self._cluster.collect_and_aggregate_report(
            eff_policy, suite_name, eff_qps, wall_s, outcomes, alpha_timeline
        )


__all__ = [
    "ClusterSnapshot",
    "CrossfadeServingEngine",
    "TurnRequest",
    "TurnResult",
]
