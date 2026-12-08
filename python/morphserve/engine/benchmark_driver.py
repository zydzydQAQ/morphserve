"""Offline benchmark suite driver running `WorkloadSuite` evaluations directly over `CrossfadeServingEngine`."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from pathlib import Path
import time
from typing import Any, Literal

from .cluster_engine import (
    ClusterRunReport,
    SessionOutcome,
    _build_turn_record,
    _deterministic_think_s,
    sanitize_filename_token,
)
from .config import EnginePolicyConfig, RunWindowOptions
from .serving_engine import CrossfadeServingEngine, TurnRequest
from .workload import InterleavedSession, WorkloadSuite, assign_dual_trace_arrivals


class BenchmarkSuiteDriver:
    """Drives multi-turn `WorkloadSuite` benchmark sweeps on top of `CrossfadeServingEngine`."""

    def __init__(self, engine: CrossfadeServingEngine) -> None:
        self.engine = engine
        self._suites_completed = 0

    async def _run_session(
        self,
        sess: InterleavedSession,
        suite_t0: float,
        eff_policy: EnginePolicyConfig,
        *,
        save_outputs_dir: Path | None = None,
        on_turn_complete: Callable[[], float] | None = None,
    ) -> SessionOutcome:
        delay = (suite_t0 + sess.arrival_offset_s) - time.perf_counter()
        if delay > 0.0:
            await asyncio.sleep(delay)

        t_sess0 = time.perf_counter()
        ar_ttfts: list[float] = []
        ar_tpots: list[float] = []
        ar_turn_tpots: list[list[float]] = []
        ar_turn_has_image: list[bool] = []
        ar_turn_num_images: list[int] = []
        ar_turn_image_res: list[int] = []
        dit_turns: list[float] = []
        dit_heights: list[int] = []
        dit_steps_list: list[int] = []
        ar_texts: list[str] = []
        ar_batch_widths: list[int] = []
        image_paths_out: list[str] = []
        turn_records: list[dict[str, Any]] = []
        cross_node_ship_bytes_list: list[int] = []
        ship_bytes_list: list[int] = []
        ship_ms_list: list[float] = []
        path_a_ships = path_b_morphs = path_b_weight_morphs = path_b_local_hot = 0
        transient_expert_reloads = cross_node_ships = preempted_ar_turns = total_yields = oom_retries = 0
        think_time_ms = sess_queue_ms = sess_h2d_weight_ms = sess_kv_transfer_ms = sess_vae_ms = sess_preempt_yield_ms = 0.0
        planned_turns = len(sess.turns)
        planned_ar_turns = sum(1 for t in sess.turns if t.modality_plan in ("ar_only", "cot_then_dit"))
        planned_dit_turns = sum(1 for t in sess.turns if t.modality_plan != "ar_only")
        last_kv_bytes = 0
        last_meta = [0, "", 0, False, 0, 0]

        def _make_outcome(status: str, *, slo: Mapping[str, Any] | None = None, error: str = "") -> SessionOutcome:
            now_pc = time.perf_counter()
            e2e_ms = round((now_pc - t_sess0) * 1000.0, 2)
            s = slo or {}
            return SessionOutcome(
                session_id=sess.session_id,
                quadrant=sess.quadrant,
                status=status,
                e2e_ms=e2e_ms,
                ar_ttfts_ms=ar_ttfts,
                ar_tpots_ms=ar_tpots,
                dit_turns_ms=[round(x, 2) for x in dit_turns],
                dit_turn_heights=dit_heights,
                dit_turn_steps=dit_steps_list,
                ar_slo_met=bool(s.get("ar_slo_met", False)),
                dit_slo_met=bool(s.get("dit_slo_met", False)),
                joint_slo_met=(bool(s.get("joint_slo_met", False)) if status == "ok" else False),
                path_a_ships=path_a_ships,
                path_b_morphs=path_b_morphs,
                path_b_weight_morphs=path_b_weight_morphs,
                path_b_local_hot=path_b_local_hot,
                transient_expert_reloads=transient_expert_reloads,
                cross_node_ships=cross_node_ships,
                cross_node_ship_bytes_list=cross_node_ship_bytes_list,
                ship_bytes_list=ship_bytes_list,
                ship_ms_list=[round(x, 3) for x in ship_ms_list],
                preempted_ar_turns=preempted_ar_turns,
                total_yields=total_yields,
                oom_retries=oom_retries,
                ar_texts=ar_texts,
                ar_batch_widths=ar_batch_widths,
                image_paths_out=image_paths_out,
                error=error,
                arrival_offset_s=float(sess.arrival_offset_s),
                phase_label=str(sess.phase_label),
                think_time_ms=round(think_time_ms, 2),
                active_jct_ms=round(max(0.0, e2e_ms - think_time_ms), 2),
                ar_turn_tpots_ms=ar_turn_tpots,
                ar_slo_p95_tpot_met=bool(s.get("ar_slo_p95_tpot_met", False)),
                ar_slo_mean_tpot_met=bool(s.get("ar_slo_mean_tpot_met", False)),
                ar_slo_strict_max_tpot_met=bool(s.get("ar_slo_strict_max_tpot_met", False)),
                turn_records=turn_records,
                planned_turns=planned_turns,
                planned_ar_turns=planned_ar_turns,
                planned_dit_turns=planned_dit_turns,
                completed_offset_s=round(max(0.0, now_pc - suite_t0), 3),
                resident_alpha_sample=self.engine._mean_resident_alpha(),
                ar_turn_has_image=ar_turn_has_image,
                ar_turn_num_images=ar_turn_num_images,
                ar_turn_image_res=ar_turn_image_res,
                queue_ms=round(sess_queue_ms, 2),
                h2d_weight_ms=round(sess_h2d_weight_ms, 2),
                kv_transfer_ms=round(sess_kv_transfer_ms, 2),
                vae_ms=round(sess_vae_ms, 2),
                preempt_yield_ms=round(sess_preempt_yield_ms, 2),
            )

        try:
            n_turns = len(sess.turns)
            for ti, turn in enumerate(sess.turns):
                plan: Literal["ar_only", "cot_then_dit", "dit_t2i", "dit_edit"] = str(turn.modality_plan)  # type: ignore[assignment]
                if ti > 0:
                    think_s = _deterministic_think_s(sess.session_id, ti, eff_policy)
                    if think_s > 0.0:
                        t_th0 = time.perf_counter()
                        await asyncio.sleep(think_s)
                        think_time_ms += (time.perf_counter() - t_th0) * 1000.0

                has_prior_dit = any(t.modality_plan != "ar_only" for t in sess.turns[:ti])
                turn_use_prev_image = (ti > 0) and (bool(turn.use_prev_image) or (plan == "dit_edit" and has_prior_dit))
                save_img_path = (
                    (save_outputs_dir / f"{sanitize_filename_token(sess.session_id)}_t{ti}.png")
                    if (save_outputs_dir is not None and plan != "ar_only")
                    else None
                )
                req = TurnRequest(
                    prompt=str(turn.prompt),
                    modality_plan=plan,
                    image_paths=tuple(str(p) for p in turn.image_paths),
                    use_prev_image=bool(turn.use_prev_image),
                    height=int(turn.height),
                    width=int(turn.width),
                    dit_steps=int(turn.dit_steps),
                    max_ar_tokens=int(turn.max_ar_tokens),
                    save_image_path=save_img_path,
                    return_pil=False,
                    end_session=(ti == n_turns - 1),
                )
                res = await self.engine.submit_turn(sess.session_id, req, on_turn_complete=on_turn_complete)
                last_kv_bytes = int(res.kv_bytes)
                last_meta = [ti, plan, 0 if plan == "ar_only" else int(turn.height), res.has_image, res.num_images, res.image_res]

                if res.ar_observations:
                    for obs in res.ar_observations:
                        ar_ttfts.append(float(obs["ttft_ms"]))
                        tp_list = [float(x) for x in obs.get("tpots_ms", ())]
                        ar_tpots.extend(tp_list)
                        ar_turn_tpots.append(tp_list)
                        ar_turn_has_image.append(bool(obs["has_image"]))
                        ar_turn_num_images.append(int(obs["num_images"]))
                        ar_turn_image_res.append(int(obs["image_res"]))
                        ar_batch_widths.append(int(obs["batch_width"]))
                elif res.ar_ttft_ms is not None:
                    ar_ttfts.append(float(res.ar_ttft_ms))
                    tp_list = list(res.ar_tpots_ms)
                    ar_tpots.extend(tp_list)
                    ar_turn_tpots.append(tp_list)
                    ar_turn_has_image.append(bool(res.has_image))
                    ar_turn_num_images.append(int(res.num_images))
                    ar_turn_image_res.append(int(res.image_res))
                    ar_batch_widths.append(int(res.ar_batch_width))

                path_a_ships += int(res.path_a_ship_count) if res.path_a_ship_count > 0 else int(res.path_a_shipped)
                path_b_morphs += int(res.path_b_morphed)
                path_b_weight_morphs += int(res.path_b_weight_morphs) if res.turn_record is not None else int(res.path_b_morphed)
                path_b_local_hot += int(res.path_b_local_hot)
                transient_expert_reloads += int(res.transient_expert_reloads)
                if res.cross_node_ship_count > 0:
                    cross_node_ships += int(res.cross_node_ship_count)
                elif res.cross_node_ship_bytes > 0:
                    cross_node_ships += 1
                if res.cross_node_ship_bytes_list:
                    cross_node_ship_bytes_list.extend(int(b) for b in res.cross_node_ship_bytes_list)
                elif res.cross_node_ship_bytes > 0:
                    cross_node_ship_bytes_list.append(int(res.cross_node_ship_bytes))
                if res.ship_bytes_list:
                    ship_bytes_list.extend(int(b) for b in res.ship_bytes_list)
                elif res.ship_bytes > 0:
                    ship_bytes_list.append(int(res.ship_bytes))
                if res.ship_ms_list:
                    ship_ms_list.extend(float(ms) for ms in res.ship_ms_list)
                elif res.ship_ms > 0.0:
                    ship_ms_list.append(float(res.ship_ms))
                preempted_ar_turns += int(res.preempted_ar)
                total_yields += int(res.yield_count)
                oom_retries += int(res.oom_retries)

                is_ar_only = plan == "ar_only"
                if res.turn_record is not None:
                    turn_records.append(dict(res.turn_record))
                elif res.status == "ok":
                    extra: dict[str, Any] = {
                        "use_prev_image": bool(turn_use_prev_image),
                        "slo_met": bool(res.slo_met),
                    }
                    if not is_ar_only:
                        extra.update(
                            local_hot=bool(res.path_b_local_hot),
                            loaded_layers=int(res.loaded_layers),
                            h2d_weight_bytes=int(res.h2d_weight_bytes),
                            transient_expert_reloads=int(res.transient_expert_reloads),
                        )
                    turn_records.append(
                        _build_turn_record(
                            turn_idx=ti,
                            modality_plan=plan,
                            status="ok",
                            ar_ttft_ms=res.ar_ttft_ms,
                            ar_tpots_ms=list(res.ar_tpots_ms),
                            dit_ms=res.dit_ms,
                            height=(0 if is_ar_only else int(turn.height)),
                            dit_steps=(0 if is_ar_only else int(turn.dit_steps)),
                            kv_bytes=res.kv_bytes,
                            shipped=res.path_a_shipped,
                            morphed=res.path_b_morphed,
                            has_image=res.has_image,
                            num_images=res.num_images,
                            image_res=res.image_res,
                            queue_ms=res.queue_ms,
                            h2d_weight_ms=res.h2d_weight_ms,
                            kv_transfer_ms=res.kv_transfer_ms,
                            vae_ms=res.vae_ms,
                            preempt_yield_ms=res.preempt_yield_ms,
                            extra=extra,
                        )
                    )
                else:
                    extra_fail = {"slo_met": False, "admission_rejected": True} if res.status == "rejected" else None
                    turn_records.append(
                        _build_turn_record(
                            turn_idx=ti,
                            modality_plan=plan,
                            status=res.status,
                            ar_ttft_ms=res.ar_ttft_ms,
                            ar_tpots_ms=list(res.ar_tpots_ms),
                            dit_ms=None,
                            height=(0 if is_ar_only else int(turn.height)),
                            dit_steps=(None if res.status == "error" else (0 if is_ar_only else int(turn.dit_steps))),
                            kv_bytes=res.kv_bytes,
                            shipped=res.path_a_shipped,
                            morphed=res.path_b_morphed,
                            has_image=res.has_image,
                            num_images=res.num_images,
                            image_res=res.image_res,
                            queue_ms=res.queue_ms,
                            h2d_weight_ms=res.h2d_weight_ms,
                            kv_transfer_ms=res.kv_transfer_ms,
                            vae_ms=res.vae_ms,
                            preempt_yield_ms=res.preempt_yield_ms,
                            extra=extra_fail,
                        )
                    )

                if res.status != "ok":
                    return _make_outcome(res.status, error=res.error)

                if res.committed_ar_text is not None:
                    ar_texts.append(res.committed_ar_text)
                elif res.turn_record is None and plan in ("ar_only", "cot_then_dit"):
                    ar_texts.append(res.text)
                if res.image_path is not None and save_outputs_dir is not None:
                    image_paths_out.append(res.image_path)
                if res.dit_ms is not None:
                    dit_turns.append(float(res.dit_ms))
                    dit_heights.append(int(res.height) if res.height > 0 else int(turn.height))
                    dit_steps_list.append(int(res.dit_steps) if res.dit_steps > 0 else int(turn.dit_steps))
                if res.add_to_session_breakdown:
                    sess_queue_ms += float(res.queue_ms)
                    sess_h2d_weight_ms += float(res.h2d_weight_ms)
                    sess_kv_transfer_ms += float(res.kv_transfer_ms)
                    sess_vae_ms += float(res.vae_ms)
                    sess_preempt_yield_ms += float(res.preempt_yield_ms)

            slo_eval = self.engine._evaluate_session_slos(
                eff_policy,
                ar_ttfts_ms=ar_ttfts,
                ar_tpots_ms=ar_tpots,
                ar_turn_tpots_ms=ar_turn_tpots,
                dit_turns_ms=dit_turns,
                dit_turn_heights=dit_heights,
                dit_turn_steps=dit_steps_list,
                ar_turn_has_image=ar_turn_has_image,
                ar_turn_num_images=ar_turn_num_images,
                ar_turn_image_res=ar_turn_image_res,
                turn_records=turn_records,
            )
            return _make_outcome("ok", slo=slo_eval)
        except Exception as exc:
            turn_records.append(
                _build_turn_record(
                    turn_idx=last_meta[0],
                    modality_plan=last_meta[1],
                    status="error",
                    height=last_meta[2],
                    dit_steps=None,
                    kv_bytes=last_kv_bytes,
                    has_image=last_meta[3],
                    num_images=last_meta[4],
                    image_res=last_meta[5],
                )
            )
            return _make_outcome("error", error=f"{type(exc).__name__}: {exc}")
        finally:
            await self.engine.close_session(sess.session_id)

    async def run_suite_async(
        self,
        suite: WorkloadSuite,
        target_qps: float | None = None,
        burstgpt_deltas: list[float] | None = None,
        gentd26_deltas: list[float] | None = None,
        save_outputs_dir: Path | None = None,
        run_options: RunWindowOptions | None = None,
    ) -> ClusterRunReport:
        if not self.engine.started:
            self.engine.start()
        eff_policy = run_options.apply_to_policy(self.engine.policy) if run_options is not None else self.engine.policy
        should_reset_alpha = self._suites_completed > 0 or self.engine.epoch_id > 0
        await self.engine.reset_epoch(eff_policy, reset_alpha=should_reset_alpha)
        self._suites_completed += 1

        if save_outputs_dir is not None:
            save_outputs_dir.mkdir(parents=True, exist_ok=True)
        sessions = [
            InterleavedSession(
                session_id=s.session_id,
                quadrant=s.quadrant,
                source_dataset=s.source_dataset,
                arrival_offset_s=s.arrival_offset_s,
                turns=list(s.turns),
                phase_label=s.phase_label,
            )
            for s in suite.sessions
        ]
        eff_qps = float(target_qps if target_qps is not None else suite.base_qps)
        if not bool(getattr(suite, "phase_schedule", None)):
            if target_qps is not None and burstgpt_deltas and gentd26_deltas:
                assign_dual_trace_arrivals(sessions, burstgpt_deltas, gentd26_deltas, target_qps=eff_qps)
            elif (
                target_qps is not None
                and eff_qps > 0.0
                and len(sessions) > 1
                and all(float(s.arrival_offset_s) == 0.0 for s in sessions)
            ):
                for idx_s, s_item in enumerate(sessions):
                    s_item.arrival_offset_s = round(idx_s / eff_qps, 4)

        alpha_timeline: list[dict[str, float]] = []
        t0, t_run0 = time.perf_counter(), time.monotonic()

        def _record_alpha() -> float:
            m = self.engine._mean_resident_alpha()
            alpha_timeline.append({"t_s": round(max(0.0, time.monotonic() - t_run0), 3), "alpha": m, "resident_alpha": m})
            return m

        async def _alpha_ticker() -> None:
            while True:
                await asyncio.sleep(2.0)
                _record_alpha()

        _record_alpha()
        ticker = asyncio.create_task(_alpha_ticker())
        try:
            outcomes = await asyncio.gather(
                *(
                    self._run_session(
                        s,
                        t0,
                        eff_policy,
                        save_outputs_dir=save_outputs_dir,
                        on_turn_complete=_record_alpha,
                    )
                    for s in sessions
                )
            )
        finally:
            ticker.cancel()
            try:
                await ticker
            except asyncio.CancelledError:
                pass
            await self.engine._drain_bg_releases()
        _record_alpha()
        wall_s = max(time.perf_counter() - t0, 1e-6)
        return await self.engine._collect_and_aggregate_report(
            eff_policy, suite.name, eff_qps, wall_s, outcomes, alpha_timeline
        )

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
        if not self.engine.started:
            self.engine.start()
        return asyncio.run(
            self.run_suite_async(
                suite,
                target_qps=target_qps,
                burstgpt_deltas=burstgpt_deltas,
                gentd26_deltas=gentd26_deltas,
                save_outputs_dir=save_outputs_dir,
                run_options=run_options,
            )
        )


__all__ = ["BenchmarkSuiteDriver"]
