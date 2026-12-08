"""Seam 3 TDD suite: `CrossfadeServingEngine`, `VllmOmniUnifiedBackend`, and `BenchmarkSuiteDriver`."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
import time
from typing import Any

import pytest

from morphserve.engine import (
    BenchmarkSuiteDriver,
    ClusterRunReport,
    ClusterSnapshot,
    CrossfadeServingEngine,
    EnginePolicyConfig,
    InProcessWorkerFleet,
    InterleavedSession,
    InterleavedTurn,
    MorphServeClusterEngine,
    OmniConfigLike,
    OmniSamplingParamsLike,
    RunWindowOptions,
    TurnRequest,
    TurnResult,
    UnifiedGenerationOutput,
    VllmOmniUnifiedBackend,
    WorkloadSuite,
)
from morphserve.models import SyntheticCPTGAdapter


def _fast_policy(
    policy_name: str = "morphserve",
    *,
    num_gpus: int = 2,
    model_family: str = "bagel",
    **overrides: Any,
) -> EnginePolicyConfig:
    defaults: dict[str, Any] = {
        "model_family": model_family,
        "inter_turn_think_s_range": (0.0, 0.0),
        "use_shared_numa_mirror": False,
        "super_pool_mib": 256,
        "fine_kv_pool_mib": 64,
        "super_handle_mib": 16,
    }
    defaults.update(overrides)
    return EnginePolicyConfig.from_preset(policy_name, num_gpus=num_gpus, **defaults)


def _make_fleet(
    policy: EnginePolicyConfig,
    *,
    adapter_cls: type[SyntheticCPTGAdapter] = SyntheticCPTGAdapter,
    **adapter_kwargs: Any,
) -> InProcessWorkerFleet:
    return InProcessWorkerFleet(
        policy,
        adapter_factory=lambda rank, pol: adapter_cls(rank, pol, **adapter_kwargs),
    )


class _PngSyntheticAdapter(SyntheticCPTGAdapter):
    """Synthetic adapter that writes real 16x16 RGB PNG images when `save_tmp_image_path` is provided."""

    def generate_dit(self, ctx_id: str, cmd: dict[str, Any], poll_preempt_cmds=None, emit_preempt_ack=None) -> dict[str, Any]:
        out = super().generate_dit(ctx_id, cmd, poll_preempt_cmds=poll_preempt_cmds, emit_preempt_ack=emit_preempt_ack)
        save_path = cmd.get("save_tmp_image_path")
        if save_path:
            from PIL import Image

            p = Path(str(save_path))
            p.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (16, 16), (12, 34, 56))
            img.save(p, format="PNG")
        return out


class _RecordingFleetWrapper:
    """Thin proxy over `InProcessWorkerFleet` recording every RPC command sent."""

    def __init__(self, inner: InProcessWorkerFleet) -> None:
        self.inner = inner
        self.sent: list[tuple[int, dict[str, Any]]] = []

    def start(self, on_ack, on_worker_fault=None) -> dict[str, Any]:
        return self.inner.start(on_ack=on_ack, on_worker_fault=on_worker_fault)

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        self.sent.append((int(rank), dict(payload)))
        self.inner.send(rank, payload)

    def shutdown(self) -> None:
        self.inner.shutdown()


def _make_benchmark_suite(name: str = "seam3_parity_suite") -> WorkloadSuite:
    return WorkloadSuite(
        name=name,
        trace_source="unit_synthetic",
        base_qps=5.0,
        sessions=[
            InterleavedSession(
                session_id="s_interleaved_0",
                quadrant="interleaved_co_creation",
                source_dataset="unit",
                arrival_offset_s=0.0,
                turns=[
                    InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="plan alpine cabin", max_ar_tokens=4),
                    InterleavedTurn(turn_idx=1, modality_plan="dit_t2i", prompt="alpine cabin", height=512, width=512, dit_steps=2),
                    InterleavedTurn(turn_idx=2, modality_plan="ar_only", prompt="inspect cabin", max_ar_tokens=4, use_prev_image=True),
                    InterleavedTurn(turn_idx=3, modality_plan="dit_edit", prompt="add warm lantern", height=512, width=512, dit_steps=2, use_prev_image=True),
                ],
            ),
            InterleavedSession(
                session_id="s_vqa_1",
                quadrant="multi_image_vqa",
                source_dataset="unit",
                arrival_offset_s=0.01,
                turns=[
                    InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="describe scene", max_ar_tokens=4),
                    InterleavedTurn(turn_idx=1, modality_plan="ar_only", prompt="follow up question", max_ar_tokens=4),
                ],
            ),
            InterleavedSession(
                session_id="s_cot_2",
                quadrant="visual_cot_highres",
                source_dataset="unit",
                arrival_offset_s=0.02,
                turns=[
                    InterleavedTurn(
                        turn_idx=0,
                        modality_plan="cot_then_dit",
                        prompt="reason and draw lighthouse",
                        max_ar_tokens=4,
                        height=1024,
                        width=1024,
                        dit_steps=2,
                    ),
                ],
            ),
        ],
    )


def test_serving_engine_lifecycle_unstarted_guard_and_context_manager(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=2)
    fleet = _RecordingFleetWrapper(_make_fleet(pol))
    engine = CrossfadeServingEngine(pol, fleet=fleet, tmp_root=tmp_path / "tmp")

    async def _run() -> None:
        snap0 = await engine.health(include_workers=False)
        assert isinstance(snap0, ClusterSnapshot)
        assert snap0.started is False
        assert snap0.epoch_id == 0
        assert snap0.active_sessions == 0
        assert snap0.worker_stats == ()
        assert fleet.sent == []

        with pytest.raises(RuntimeError, match="not started"):
            await engine.submit_turn("s0", TurnRequest(prompt="hello"))
        with pytest.raises(RuntimeError, match="not started"):
            await engine.reset_epoch()

        async with engine:
            snap_live = await engine.health(include_workers=False)
            assert snap_live.started is True
            assert snap_live.num_gpus == 2
            res = await engine.submit_turn("s_open", TurnRequest(prompt="keep alive", end_session=False))
            assert res.status == "ok"
            assert (await engine.health()).active_sessions == 1

        # Exiting async context manager closes remaining sessions and shuts down fleet.
        snap_end = await engine.health(include_workers=False)
        assert snap_end.started is False
        assert snap_end.active_sessions == 0

    asyncio.run(_run())


def test_serving_engine_multiturn_cptg_persistence_and_atomic_end_session(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=2)
    fleet = _make_fleet(pol)
    engine = CrossfadeServingEngine(pol, fleet=fleet, tmp_root=tmp_path / "tmp")
    out_img = tmp_path / "saved" / "turn1.png"

    async def _run() -> None:
        async with engine:
            # Turn 0: AR only, stays open
            r0 = await engine.submit_turn(
                "sess_live",
                TurnRequest(prompt="plan cabin", modality_plan="ar_only", max_ar_tokens=4, end_session=False),
            )
            assert isinstance(r0, TurnResult)
            assert r0.status == "ok"
            assert r0.session_id == "sess_live"
            assert r0.turn_idx == 0
            assert r0.text.startswith("syn_ar(")
            assert r0.tokens == 4
            assert r0.kv_bytes > 0
            assert r0.ar_ttft_ms is not None and r0.ar_ttft_ms > 0.0
            assert len(r0.ar_tpots_ms) == 3
            assert (await engine.health()).active_sessions == 1

            snap_w0 = await engine.health(include_workers=True)
            assert sum(int(st.get("active_contexts", 0)) for st in snap_w0.worker_stats) == 1

            # Turn 1: DiT T2I with custom seed and explicit save_image_path
            r1 = await engine.submit_turn(
                "sess_live",
                TurnRequest(
                    prompt="alpine cabin",
                    modality_plan="dit_t2i",
                    height=512,
                    width=512,
                    dit_steps=2,
                    seed=123,
                    save_image_path=out_img,
                    end_session=False,
                ),
            )
            assert r1.status == "ok"
            assert r1.turn_idx == 1
            assert r1.dit_ms is not None and r1.dit_ms >= 0.0
            assert r1.image_path == str(out_img)
            assert out_img.is_file()
            assert b"_123" in out_img.read_bytes()
            assert (await engine.health()).active_sessions == 1

            # Turn 2: Follow-up AR referencing previous generated image
            r2 = await engine.submit_turn(
                "sess_live",
                TurnRequest(
                    prompt="inspect cabin",
                    modality_plan="ar_only",
                    max_ar_tokens=4,
                    use_prev_image=True,
                    end_session=False,
                ),
            )
            assert r2.status == "ok"
            assert r2.turn_idx == 2
            assert r2.has_image is True
            assert r2.num_images == 1
            assert r2.image_res == 512

            # Turn 3: DiT edit with atomic end_session=True cleanup
            r3 = await engine.submit_turn(
                "sess_live",
                TurnRequest(
                    prompt="add lantern",
                    modality_plan="dit_edit",
                    height=512,
                    width=512,
                    dit_steps=2,
                    use_prev_image=True,
                    end_session=True,
                ),
            )
            assert r3.status == "ok"
            assert r3.turn_idx == 3
            assert (await engine.health()).active_sessions == 0

            snap_after = await engine.health(include_workers=True)
            assert sum(int(st.get("active_contexts", 0)) for st in snap_after.worker_stats) == 0

    asyncio.run(_run())


def test_serving_engine_close_session_idempotent_and_frees_worker_kv(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=2)
    fleet = _RecordingFleetWrapper(_make_fleet(pol))
    engine = CrossfadeServingEngine(pol, fleet=fleet, tmp_root=tmp_path / "tmp")

    async def _run() -> None:
        async with engine:
            res = await engine.submit_turn("s1", TurnRequest(prompt="hello", max_ar_tokens=4))
            assert res.status == "ok"
            assert (await engine.health()).active_sessions == 1

            await engine.close_session("s1")
            assert (await engine.health()).active_sessions == 0
            snap = await engine.health(include_workers=True)
            assert sum(int(st.get("active_contexts", 0)) for st in snap.worker_stats) == 0

            # Idempotent calls on already-closed and unknown sessions issue zero RPCs.
            n_before = len(fleet.sent)
            await engine.close_session("s1")
            await engine.close_session("unknown_session_id")
            assert len(fleet.sent) == n_before

    asyncio.run(_run())


def test_serving_engine_same_session_serialization_and_cross_session_concurrency(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=2, use_scoped_vae=False)
    events: list[tuple[str, int, float, float]] = []
    import threading

    rec_lock = threading.Lock()
    active_dit = [0]
    max_concurrent_dit = [0]

    class _TrackingAdapter(SyntheticCPTGAdapter):
        def generate_dit(self, ctx_id: str, cmd: dict[str, Any], poll_preempt_cmds=None, emit_preempt_ack=None) -> dict[str, Any]:
            t0 = time.perf_counter()
            with rec_lock:
                active_dit[0] += 1
                max_concurrent_dit[0] = max(max_concurrent_dit[0], active_dit[0])
            try:
                return super().generate_dit(ctx_id, cmd, poll_preempt_cmds=poll_preempt_cmds, emit_preempt_ack=emit_preempt_ack)
            finally:
                t1 = time.perf_counter()
                with rec_lock:
                    active_dit[0] -= 1
                    events.append((str(ctx_id), int(self.rank), t0, t1))

    fleet = _make_fleet(pol, adapter_cls=_TrackingAdapter, dit_step_sleep_s=0.04)
    engine = CrossfadeServingEngine(pol, fleet=fleet, tmp_root=tmp_path / "tmp")

    async def _run() -> None:
        async with engine:
            # 1. Two concurrent turns on the SAME session must serialize strictly (non-overlapping, turn 0 then 1).
            t_same_a = asyncio.create_task(
                engine.submit_turn(
                    "serial_sess",
                    TurnRequest(prompt="first", modality_plan="dit_t2i", dit_steps=2, height=512, width=512),
                )
            )
            t_same_b = asyncio.create_task(
                engine.submit_turn(
                    "serial_sess",
                    TurnRequest(prompt="second", modality_plan="dit_t2i", dit_steps=2, height=512, width=512, end_session=True),
                )
            )
            r_a, r_b = await asyncio.gather(t_same_a, t_same_b)
            assert r_a.status == "ok" and r_b.status == "ok"
            assert sorted((r_a.turn_idx, r_b.turn_idx)) == [0, 1]
            assert max_concurrent_dit[0] == 1, "Same-session turns must not overlap"
            same_evs = [e for e in events if "serial_sess" in e[0]]
            assert len(same_evs) == 2
            same_evs.sort(key=lambda e: e[2])
            assert same_evs[0][3] <= same_evs[1][2] + 1e-4
            await engine.close_session("serial_sess")

            # 2. Two concurrent turns on DISTINCT sessions run concurrently across 2 GPUs.
            events.clear()
            max_concurrent_dit[0] = 0
            t0 = time.perf_counter()
            r_x, r_y = await asyncio.gather(
                engine.submit_turn(
                    "conc_a",
                    TurnRequest(prompt="draw a", modality_plan="dit_t2i", dit_steps=3, height=512, width=512, end_session=True),
                ),
                engine.submit_turn(
                    "conc_b",
                    TurnRequest(prompt="draw b", modality_plan="dit_t2i", dit_steps=3, height=512, width=512, end_session=True),
                ),
            )
            elapsed_s = time.perf_counter() - t0
            assert r_x.status == "ok" and r_y.status == "ok"
            assert max_concurrent_dit[0] == 2, f"Expected 2 overlapping distinct sessions, saw max={max_concurrent_dit[0]}"
            assert {e[1] for e in events} == {0, 1}
            assert elapsed_s < 0.22, f"Distinct sessions did not execute concurrently: elapsed={elapsed_s:.3f}s"

    asyncio.run(_run())


def test_serving_engine_health_zero_rpcs_by_default_and_worker_stats_when_requested(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=2)
    fleet = _RecordingFleetWrapper(_make_fleet(pol))
    engine = CrossfadeServingEngine(pol, fleet=fleet, tmp_root=tmp_path / "tmp")

    async def _run() -> None:
        async with engine:
            fleet.sent.clear()
            snap = await engine.health(include_workers=False)
            assert fleet.sent == [], f"health(include_workers=False) must issue zero RPCs, got {fleet.sent}"
            assert snap.started is True
            assert snap.num_gpus == 2
            assert snap.worker_stats == ()
            assert set(snap.worker_alphas.keys()) == {0, 1}
            assert set(snap.worker_kv_free_bytes.keys()) == {0, 1}
            assert 0.0 <= snap.mean_expert_alpha <= 1.0

            snap_w = await engine.health(include_workers=True)
            assert [payload["op"] for _, payload in fleet.sent] == ["GET_STATS", "GET_STATS"]
            assert len(snap_w.worker_stats) == 2
            assert all("kv_free_bytes" in st for st in snap_w.worker_stats)

    asyncio.run(_run())


def test_serving_engine_reset_epoch_guard_policy_immutability_and_reset_alpha(tmp_path: Path) -> None:
    base_pol = _fast_policy(num_gpus=2, ar_tpot_slo_ms=101.40, gpu_queue_mode="memory_slack")
    fleet = _RecordingFleetWrapper(_make_fleet(base_pol))
    engine = CrossfadeServingEngine(base_pol, fleet=fleet, tmp_root=tmp_path / "tmp")

    async def _run() -> None:
        async with engine:
            r0 = await engine.submit_turn("live_sess", TurnRequest(prompt="open", max_ar_tokens=4))
            assert r0.status == "ok"

            # Cannot reset epoch while sessions are active.
            with pytest.raises(RuntimeError, match="active"):
                await engine.reset_epoch()

            await engine.close_session("live_sess")
            fleet.sent.clear()

            alt_pol = base_pol.with_overrides(ar_tpot_slo_ms=55.0, gpu_queue_mode="fcfs")
            snap1 = await engine.reset_epoch(eff_policy=alt_pol, reset_alpha=True)
            assert snap1.epoch_id == 1
            assert engine.policy.ar_tpot_slo_ms == pytest.approx(101.40)
            assert engine.policy.gpu_queue_mode == "memory_slack"
            reset_cmds = [p for _, p in fleet.sent if p.get("op") == "RESET_SUITE"]
            assert len(reset_cmds) == 2
            assert all(c["reset_alpha"] is True for c in reset_cmds)

            fleet.sent.clear()
            snap2 = await engine.reset_epoch(reset_alpha=False)
            assert snap2.epoch_id == 2
            reset_cmds2 = [p for _, p in fleet.sent if p.get("op") == "RESET_SUITE"]
            assert len(reset_cmds2) == 2
            assert all(c["reset_alpha"] is False for c in reset_cmds2)

    asyncio.run(_run())


def test_serving_engine_fatal_oom_and_rejection_cleanup_session_atomically(tmp_path: Path) -> None:
    # 1. Fatal OOM cleans up session atomically
    pol_oom = _fast_policy(num_gpus=2, max_oom_retries=0)
    fleet_oom = _make_fleet(pol_oom, oom_prompts=("BOOM_OOM",))
    engine_oom = CrossfadeServingEngine(pol_oom, fleet=fleet_oom, tmp_root=tmp_path / "tmp_oom")

    async def _run_oom() -> None:
        async with engine_oom:
            res = await engine_oom.submit_turn(
                "oom_sess",
                TurnRequest(prompt="BOOM_OOM", modality_plan="ar_only", end_session=False),
            )
            assert res.status == "oom"
            assert "oom" in res.error.lower()
            assert (await engine_oom.health()).active_sessions == 0
            snap = await engine_oom.health(include_workers=True)
            assert sum(int(st.get("active_contexts", 0)) for st in snap.worker_stats) == 0

    asyncio.run(_run_oom())

    # 2. Graceful admission rejection cleans up session atomically
    pol_adm = _fast_policy(num_gpus=2, enable_graceful_admission_control=True)
    fleet_adm = _make_fleet(pol_adm)
    engine_adm = CrossfadeServingEngine(pol_adm, fleet=fleet_adm, tmp_root=tmp_path / "tmp_adm")

    async def _run_adm() -> None:
        async with engine_adm:
            # Force near-zero free memory in router telemetry so graceful admission rejects cleanly.
            for r in range(2):
                engine_adm.router.update_worker_telemetry(r, kv_free_bytes=1024)
            res = await engine_adm.submit_turn(
                "rej_sess",
                TurnRequest(prompt="too big", modality_plan="dit_t2i", height=1024, width=1024, end_session=False),
            )
            assert res.status == "rejected"
            assert res.slo_met is False
            assert "admission_rejected" in res.error
            assert (await engine_adm.health()).active_sessions == 0

    asyncio.run(_run_adm())


def test_serving_engine_return_pil_loads_real_png_and_cleans_scratch_file(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=1)
    fleet = _make_fleet(pol, adapter_cls=_PngSyntheticAdapter)
    scratch_root = tmp_path / "scratch_tmp"
    engine = CrossfadeServingEngine(pol, fleet=fleet, tmp_root=scratch_root)

    async def _run() -> None:
        async with engine:
            res = await engine.submit_turn(
                "pil_sess",
                TurnRequest(
                    prompt="blue square",
                    modality_plan="dit_t2i",
                    height=512,
                    width=512,
                    dit_steps=2,
                    return_pil=True,
                    end_session=True,
                ),
            )
            assert res.status == "ok"
            assert res.image_pil is not None
            assert res.image_pil.size == (16, 16)
            assert res.image_pil.getpixel((0, 0)) == (12, 34, 56)
            assert (await engine.health()).active_sessions == 0
            # Owned scratch PNG must be deleted on end_session=True.
            assert list(scratch_root.glob("*.png")) == []

    asyncio.run(_run())


def test_vllm_omni_unified_backend_protocol_config_modality_inference_and_sessions(tmp_path: Path) -> None:
    # Duck-typed protocol configs (zero vllm/vllm_omni imports!)
    od_cfg = SimpleNamespace(model=str(tmp_path / "bagel_model"), num_gpus=2, model_class_name="BagelPipeline")
    assert isinstance(od_cfg, OmniConfigLike)

    pol = _fast_policy(num_gpus=2)
    fleet = _make_fleet(pol, adapter_cls=_PngSyntheticAdapter)
    staging = tmp_path / "omni_stage"
    backend = VllmOmniUnifiedBackend.from_omni_config(
        od_cfg,
        policy=pol,
        fleet=fleet,
        tmp_root=tmp_path / "omni_tmp",
        staging_dir=staging,
    )

    async def _run() -> None:
        async with backend:
            # 1. Ephemeral request (session_id=None) closes session automatically
            out_ephem = await backend.generate("quick question", SimpleNamespace(max_tokens=4))
            assert isinstance(out_ephem, UnifiedGenerationOutput)
            assert out_ephem.status == "ok"
            assert out_ephem.turn.modality_plan == "ar_only"
            assert out_ephem.text.startswith("syn_ar(")
            assert (await backend.health()).active_sessions == 0

            # 2. Persistent multi-turn session preserves CPTG state until close_session/abort
            out0 = await backend.generate("plan drawing", SimpleNamespace(max_tokens=4), session_id="chat_42")
            assert out0.status == "ok"
            assert out0.session_id == "chat_42"
            assert out0.turn.turn_idx == 0
            assert out0.turn.modality_plan == "ar_only"
            assert (await backend.health()).active_sessions == 1

            # 3. Modality inference: ["image"] -> dit_t2i + PIL image + staged path
            dit_sp = SimpleNamespace(height=512, width=512, num_inference_steps=2, seed=77, extra_args={})
            out1 = await backend.generate(
                {"prompt": "draw mountain", "modalities": ["image"]},
                dit_sp,
                request_id="req_img_1",
                session_id="chat_42",
            )
            assert out1.status == "ok"
            assert out1.request_id == "req_img_1"
            assert out1.turn.turn_idx == 1
            assert out1.turn.modality_plan == "dit_t2i"
            assert len(out1.images) == 1 and out1.images[0].size == (16, 16)
            assert len(out1.image_paths) == 1 and Path(out1.image_paths[0]).is_file()
            assert (await backend.health()).active_sessions == 1

            # 4. Modality inference: ["image"] + use_prev_image -> dit_edit
            out2 = await backend.generate(
                {"prompt": "add snow", "modalities": ["image"], "use_prev_image": True},
                dit_sp,
                session_id="chat_42",
            )
            assert out2.status == "ok"
            assert out2.turn.turn_idx == 2
            assert out2.turn.modality_plan == "dit_edit"

            # 5. Modality inference: ["text", "image"] -> cot_then_dit
            out3 = await backend.generate(
                {"prompt": "reason and draw", "modalities": ["text", "image"]},
                SimpleNamespace(height=512, width=512, num_inference_steps=2, max_tokens=4, seed=99, extra_args={}),
                session_id="chat_42",
            )
            assert out3.status == "ok"
            assert out3.turn.turn_idx == 3
            assert out3.turn.modality_plan == "cot_then_dit"
            assert out3.text.startswith("syn_ar(")
            assert out3.turn.dit_ms is not None and out3.turn.dit_ms >= 0.0

            # 6. Multimodal PIL input in `multi_modal_data`
            from PIL import Image

            in_pil = Image.new("RGB", (32, 32), (200, 100, 50))
            out4 = await backend.generate(
                {"prompt": "describe uploaded image", "modalities": ["text"], "multi_modal_data": {"image": in_pil}},
                SimpleNamespace(max_tokens=4),
                session_id="chat_42",
            )
            assert out4.status == "ok"
            assert out4.turn.modality_plan == "ar_only"
            assert out4.turn.has_image is True
            assert out4.turn.image_res == 32

            # 7. Diffusion-only sampling_params without explicit modalities infers dit_t2i / dit_edit
            out5 = await backend.generate(
                "draw sunset",
                SimpleNamespace(height=512, width=512, num_inference_steps=2),
                session_id=None,
            )
            assert out5.status == "ok"
            assert out5.turn.modality_plan == "dit_t2i"

            # 8. Abort closes persistent session and frees KV
            await backend.abort("chat_42")
            assert (await backend.health()).active_sessions == 0

            # 8b. Verify frozen + slotted dataclass invariants on public contracts
            for obj, attr in (
                (TurnRequest(prompt="p"), "prompt"),
                (out0.turn, "status"),
                (out0, "status"),
                (await backend.health(), "epoch_id"),
            ):
                assert not hasattr(obj, "__dict__"), f"{type(obj).__name__} must be slotted"
                with pytest.raises((AttributeError, TypeError)):
                    setattr(obj, attr, "mutated")

    asyncio.run(_run())

    # 8c. `from_omni_config` infers `internvl_u` and works with minimal `OmniConfigLike` (no `model_class_name`)
    minimal_cfg = SimpleNamespace(model=str(tmp_path / "InternVL-U-4B"), num_gpus=1)
    assert isinstance(minimal_cfg, OmniConfigLike)
    ivlu_backend = VllmOmniUnifiedBackend.from_omni_config(minimal_cfg, policy="morphserve", tmp_root=tmp_path / "ivlu_cfg_tmp")
    assert ivlu_backend.engine.policy.model_family == "internvl_u"
    assert ivlu_backend.engine.policy.cptg_architecture == "bridge_mllm_dit"
    assert ivlu_backend.engine.policy.num_gpus == 1

    # 9. Sync context manager + `generate_sync`
    fleet_sync = _make_fleet(pol, adapter_cls=_PngSyntheticAdapter)
    backend_sync = VllmOmniUnifiedBackend.from_omni_config(
        od_cfg,
        policy="morphserve",
        fleet=fleet_sync,
        tmp_root=tmp_path / "omni_sync_tmp",
        inter_turn_think_s_range=(0.0, 0.0),
        use_shared_numa_mirror=False,
        super_pool_mib=256,
        fine_kv_pool_mib=64,
        super_handle_mib=16,
    )
    with backend_sync:
        sync_out = backend_sync.generate_sync("sync hello", SimpleNamespace(max_tokens=4))
        assert sync_out.status == "ok"
        assert sync_out.text.startswith("syn_ar(")


def test_benchmark_suite_driver_matches_cluster_engine_report_semantics(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=2)
    suite = _make_benchmark_suite()
    opts = RunWindowOptions(inter_turn_think_s_range=(0.0, 0.0), steady_window_mode="session_trim")

    # 1. Legacy MorphServeClusterEngine.run_suite()
    cluster_eng = MorphServeClusterEngine(pol, fleet=_make_fleet(pol), tmp_root=tmp_path / "legacy_tmp")
    try:
        legacy_rep = cluster_eng.run_suite(suite, target_qps=5.0, save_outputs_dir=tmp_path / "legacy_imgs", run_options=opts)
    finally:
        cluster_eng.shutdown()

    # 2. BenchmarkSuiteDriver(CrossfadeServingEngine)
    serving_eng = CrossfadeServingEngine(pol, fleet=_make_fleet(pol), tmp_root=tmp_path / "driver_tmp")
    driver = BenchmarkSuiteDriver(serving_eng)
    try:
        driver_rep = driver.run_suite(suite, target_qps=5.0, save_outputs_dir=tmp_path / "driver_imgs", run_options=opts)
        assert isinstance(driver_rep, ClusterRunReport)
        assert driver_rep.status == "ok"
        assert driver_rep.total_sessions == legacy_rep.total_sessions == 3
        assert driver_rep.completed_sessions == legacy_rep.completed_sessions == 3
        assert driver_rep.oom_sessions == legacy_rep.oom_sessions == 0
        assert driver_rep.error_sessions == legacy_rep.error_sessions == 0
        assert driver_rep.total_planned_turns == legacy_rep.total_planned_turns == 7
        assert driver_rep.completed_turns == legacy_rep.completed_turns == 7
        assert driver_rep.joint_slo_attainment_pct == pytest.approx(legacy_rep.joint_slo_attainment_pct)
        assert driver_rep.ar_slo_attainment_pct == pytest.approx(legacy_rep.ar_slo_attainment_pct)
        assert driver_rep.dit_slo_attainment_pct == pytest.approx(legacy_rep.dit_slo_attainment_pct)
        assert len(list((tmp_path / "driver_imgs").glob("*.png"))) == len(list((tmp_path / "legacy_imgs").glob("*.png")))
        # Policy on serving engine was not mutated by RunWindowOptions
        assert serving_eng.policy.steady_window_mode == pol.steady_window_mode
        assert serving_eng.epoch_id == 1

        # Second suite via async `run_suite_async` increments epoch_id and stays clean
        driver_rep2 = asyncio.run(driver.run_suite_async(suite, target_qps=5.0, run_options=opts))
        assert driver_rep2.status == "ok"
        assert driver_rep2.completed_sessions == 3
        assert serving_eng.epoch_id == 2
        snap_end = asyncio.run(serving_eng.health(include_workers=True))
        assert snap_end.active_sessions == 0
        assert sum(int(st.get("active_contexts", 0)) for st in snap_end.worker_stats) == 0
    finally:
        serving_eng.shutdown()


def test_serving_engine_bridge_mllm_dit_internvlu_multiturn_history_and_tmp_cleanup(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=2, model_family="internvl_u")
    fleet = _make_fleet(pol)
    scratch = tmp_path / "ivlu_tmp"
    engine = CrossfadeServingEngine(pol, fleet=fleet, tmp_root=scratch)

    async def _run() -> None:
        async with engine:
            r0 = await engine.submit_turn("iv_s0", TurnRequest(prompt="first question", modality_plan="ar_only", max_ar_tokens=4))
            assert r0.status == "ok"
            r1 = await engine.submit_turn("iv_s0", TurnRequest(prompt="draw flower", modality_plan="dit_t2i", height=512, width=512, dit_steps=2))
            assert r1.status == "ok"
            # Scratch image exists for subsequent multi-turn conditioning while session is open
            assert len(list(scratch.glob("iv_s0_t1.png"))) == 1
            r2 = await engine.submit_turn("iv_s0", TurnRequest(prompt="describe flower", modality_plan="ar_only", max_ar_tokens=4, use_prev_image=True))
            assert r2.status == "ok"
            assert r2.has_image is True
            await engine.close_session("iv_s0")
            assert list(scratch.glob("*.png")) == []

    asyncio.run(_run())


def test_option_a_full_stack_seam_a_through_seam_b_unified_runtime(tmp_path: Path) -> None:
    """End-to-end Option A stack: VllmOmniUnifiedBackend -> CrossfadeServingEngine -> UnifiedModelRuntime -> SyntheticModelAdapter + TriPoolVMM."""
    from morphserve.models import FakeGpuDeviceProbe, SyntheticModelAdapter, UnifiedModelRuntime
    from morphserve.vmm import TriPoolVMM

    pol = _fast_policy(
        num_gpus=2,
        use_tripool_vmm=True,
        use_expert_pager=True,
        super_pool_mib=64,
        fine_kv_pool_mib=32,
        super_handle_mib=16,
    )

    def _adapter_factory(rank: int, p: EnginePolicyConfig, **_: Any) -> UnifiedModelRuntime:
        probe = FakeGpuDeviceProbe(total_mib=40_442, free_mib=18_000, allocated_mib=8_000, reserved_mib=8_500)
        backend = SyntheticModelAdapter(
            architecture="tight_mot",
            model_family="bagel",
            num_expert_layers=4,
            layer_stride_mib=16,
            kv_turn_bytes=4 * 1024 * 1024,
        )
        return UnifiedModelRuntime(
            rank=rank,
            policy=p,
            backend=backend,
            cuda_probe=probe,
            vmm_factory=lambda **kw: TriPoolVMM(simulated=True, **kw),
        )

    from types import SimpleNamespace

    fleet = InProcessWorkerFleet(policy=pol, adapter_factory=_adapter_factory)
    cfg = SimpleNamespace(model=str(tmp_path / "BAGEL-7B-MoT"), model_class_name="BagelPipeline", num_gpus=2)
    backend = VllmOmniUnifiedBackend.from_omni_config(
        cfg,
        policy=pol,
        fleet=fleet,
        tmp_root=tmp_path / "full_stack_tmp",
    )

    async def _run() -> None:
        async with backend:
            # Multi-turn interleaved CPTG session: Turn 0 AR -> Turn 1 DiT -> Turn 2 AR follow-up (atomic close)
            sp = SimpleNamespace(max_tokens=4, height=512, width=512, num_inference_steps=2, seed=7, extra_args=None)
            out0 = await backend.generate("Describe an alpine lake.", sp, session_id="e2e_s1")
            assert out0.status == "ok" and out0.turn.turn_idx == 0

            out1 = await backend.generate(
                {"prompt": "Paint it at dusk.", "modalities": ["image"]},
                sp,
                session_id="e2e_s1",
            )
            assert out1.status == "ok" and out1.turn.turn_idx == 1

            out2 = await backend.generate(
                {"prompt": "Summarize the lighting.", "modalities": ["text"], "use_prev_image": True},
                sp,
                session_id="e2e_s1",
                close_session=True,
            )
            assert out2.status == "ok" and out2.turn.turn_idx == 2 and out2.turn.has_image is True

            snap = await backend.health(include_workers=True)
            assert snap.active_sessions == 0
            assert len(snap.worker_stats) == 2
            assert sum(int(st.get("active_contexts", 0)) for st in snap.worker_stats) == 0

    asyncio.run(_run())


def test_benchmark_suite_driver_preserves_multiship_counts_and_lists_parity(tmp_path: Path) -> None:
    """Spec (c)#1: multi-ship turns (return-ship / OOM-retry) preserve exact counts & lists in TurnResult and BenchmarkSuiteDriver."""
    from morphserve.engine.cluster_engine import _TurnExecOutcome, _build_turn_record
    from morphserve.engine.serving_engine import _outcome_to_turn_result
    from morphserve.router import default_topology_for

    # 1. Direct `_outcome_to_turn_result` contract with 2 Path-A & 2 cross-node ships on one turn.
    raw_outcome = _TurnExecOutcome(
        session_id="s_multi",
        turn_idx=0,
        modality_plan="cot_then_dit",
        status="ok",
        text="syn_ar(multi)",
        tokens=4,
        ar_ttft_ms=12.0,
        ar_tpots_ms=[3.0, 3.0, 3.0],
        ar_batch_width=1,
        dit_ms=55.0,
        height=512,
        dit_steps=2,
        kv_bytes=8192,
        resident_alpha_mean=0.8,
        path_a_ships=2,
        cross_node_ships=2,
        cross_node_ship_bytes_list=[4096, 8192],
        ship_bytes_list=[4096, 8192],
        ship_ms_list=[1.25, 2.5],
        oom_retries=1,
        slo_met=True,
        turn_record=_build_turn_record(
            turn_idx=0,
            modality_plan="cot_then_dit",
            status="ok",
            ar_ttft_ms=12.0,
            ar_tpots_ms=[3.0, 3.0, 3.0],
            dit_ms=55.0,
            height=512,
            dit_steps=2,
            kv_bytes=8192,
            shipped=True,
            morphed=False,
        ),
        ar_observations=[
            {
                "ttft_ms": 12.0,
                "tpots_ms": [3.0, 3.0, 3.0],
                "has_image": False,
                "num_images": 0,
                "image_res": 0,
                "batch_width": 1,
            }
        ],
        committed_ar_text="syn_ar(multi)",
        add_to_session_breakdown=True,
    )
    tr = _outcome_to_turn_result(raw_outcome)
    assert tr.path_a_shipped is True
    assert tr.path_a_ship_count == 2
    assert tr.cross_node_ship_count == 2
    assert tr.cross_node_ship_bytes == 12288
    assert tr.cross_node_ship_bytes_list == (4096, 8192)
    assert tr.ship_bytes == 12288
    assert tr.ship_bytes_list == (4096, 8192)
    assert tr.ship_ms == pytest.approx(3.75)
    assert tr.ship_ms_list == (1.25, 2.5)

    # 2. End-to-end SessionOutcome + ClusterRunReport parity between MorphServeClusterEngine and BenchmarkSuiteDriver
    #    when a single turn records 2 Path-A ships, 2 cross-node ships, and 2 distinct ship_bytes / ship_ms entries.
    pol = _fast_policy(num_gpus=2)
    topo = default_topology_for(2, gpus_per_node=1)
    suite = WorkloadSuite(
        name="multiship_parity",
        trace_source="unit_synthetic",
        base_qps=1.0,
        sessions=[
            InterleavedSession(
                session_id="s_multi",
                quadrant="visual_cot_highres",
                source_dataset="unit",
                arrival_offset_s=0.0,
                turns=[
                    InterleavedTurn(
                        turn_idx=0,
                        modality_plan="cot_then_dit",
                        prompt="retry ship turn",
                        max_ar_tokens=4,
                        height=512,
                        width=512,
                        dit_steps=2,
                    ),
                ],
            )
        ],
    )
    opts = RunWindowOptions(inter_turn_think_s_range=(0.0, 0.0), steady_window_mode="session_trim")

    def _make_stub_exec(outcome_template: _TurnExecOutcome):
        async def _fake_exec(state: Any, turn: Any, **kwargs: Any) -> _TurnExecOutcome:
            state.turn_idx += 1
            return _TurnExecOutcome(
                session_id=state.session_id,
                turn_idx=turn.turn_idx,
                modality_plan=turn.modality_plan,
                status="ok",
                text=outcome_template.text,
                tokens=outcome_template.tokens,
                ar_ttft_ms=outcome_template.ar_ttft_ms,
                ar_tpots_ms=list(outcome_template.ar_tpots_ms),
                ar_batch_width=outcome_template.ar_batch_width,
                dit_ms=outcome_template.dit_ms,
                height=turn.height,
                dit_steps=turn.dit_steps,
                kv_bytes=outcome_template.kv_bytes,
                resident_alpha_mean=outcome_template.resident_alpha_mean,
                path_a_ships=2,
                cross_node_ships=2,
                cross_node_ship_bytes_list=[4096, 8192],
                ship_bytes_list=[4096, 8192],
                ship_ms_list=[1.25, 2.5],
                oom_retries=1,
                slo_met=True,
                turn_record=dict(outcome_template.turn_record),
                ar_observations=[dict(o) for o in outcome_template.ar_observations],
                committed_ar_text=outcome_template.committed_ar_text,
                add_to_session_breakdown=True,
            )

        return _fake_exec

    cluster_eng = MorphServeClusterEngine(pol, fleet=_make_fleet(pol), topology=topo, tmp_root=tmp_path / "legacy_ms")
    serving_eng = CrossfadeServingEngine(pol, fleet=_make_fleet(pol), topology=topo, tmp_root=tmp_path / "driver_ms")
    driver = BenchmarkSuiteDriver(serving_eng)
    try:
        cluster_eng._execute_single_turn = _make_stub_exec(raw_outcome)  # type: ignore[method-assign]
        serving_eng._cluster._execute_single_turn = _make_stub_exec(raw_outcome)  # type: ignore[method-assign]

        cluster_eng.start()
        serving_eng.start()

        # Verify SessionOutcome parity directly
        async def _compare_outcomes() -> tuple[Any, Any]:
            t0 = time.perf_counter()
            leg_out = await cluster_eng._run_session_coro(
                suite.sessions[0], t0, pol, cluster_eng._ctrl_handle
            )
            drv_out = await driver._run_session(suite.sessions[0], t0, pol)
            return leg_out, drv_out

        leg_out, drv_out = asyncio.run(_compare_outcomes())
        assert drv_out.path_a_ships == leg_out.path_a_ships == 2
        assert drv_out.cross_node_ships == leg_out.cross_node_ships == 2
        assert drv_out.cross_node_ship_bytes_list == leg_out.cross_node_ship_bytes_list == [4096, 8192]
        assert drv_out.ship_bytes_list == leg_out.ship_bytes_list == [4096, 8192]
        assert drv_out.ship_ms_list == leg_out.ship_ms_list == [1.25, 2.5]

        # Verify aggregated ClusterRunReport parity (including max_cross_node_ship_bytes == 8192, not summed 12288)
        leg_rep = cluster_eng.run_suite(suite, target_qps=1.0, run_options=opts)
        drv_rep = driver.run_suite(suite, target_qps=1.0, run_options=opts)
        assert drv_rep.path_a_ships == leg_rep.path_a_ships == 2
        assert drv_rep.cross_node_ships == leg_rep.cross_node_ships == 2
        assert drv_rep.max_cross_node_ship_bytes == leg_rep.max_cross_node_ship_bytes == 8192
    finally:
        cluster_eng.shutdown()
        serving_eng.shutdown()


def test_serving_engine_forwards_turn_request_extra_args_without_mutating_caller(tmp_path: Path) -> None:
    """Workstream 5: `TurnRequest.extra_args` forwards safe keys into AR/PREP_DIT/EXEC_DIT worker commands
    without colliding with reserved keys or mutating caller dictionaries."""
    pol = _fast_policy(num_gpus=2)
    fleet = _RecordingFleetWrapper(_make_fleet(pol))
    engine = CrossfadeServingEngine(pol, fleet=fleet, tmp_root=tmp_path / "extra_args_tmp")
    caller_extra = {"custom_cfg_scale": 6.5, "op": "HIJACK", "save_image_path": "/tmp/hijack.png"}
    caller_snapshot = dict(caller_extra)

    async def _run() -> None:
        async with engine:
            fleet.sent.clear()
            r_ar = await engine.submit_turn(
                "extra_s1",
                TurnRequest(prompt="hello", modality_plan="ar_only", max_ar_tokens=3, extra_args=caller_extra),
            )
            assert r_ar.status == "ok"
            ar_cmds = [p for _, p in fleet.sent if p.get("op") in ("EXEC_AR", "EXEC_AR_PREEMPT")]
            assert len(ar_cmds) == 1
            assert ar_cmds[0].get("custom_cfg_scale") == 6.5
            assert ar_cmds[0]["op"] in ("EXEC_AR", "EXEC_AR_PREEMPT")
            assert "save_image_path" not in ar_cmds[0]

            fleet.sent.clear()
            r_dit = await engine.submit_turn(
                "extra_s1",
                TurnRequest(
                    prompt="draw",
                    modality_plan="dit_t2i",
                    height=512,
                    width=512,
                    dit_steps=2,
                    end_session=True,
                    extra_args=caller_extra,
                ),
            )
            assert r_dit.status == "ok"
            prep_cmds = [p for _, p in fleet.sent if p.get("op") == "PREP_DIT"]
            dit_cmds = [p for _, p in fleet.sent if p.get("op") == "EXEC_DIT"]
            assert len(prep_cmds) == 1 and prep_cmds[0].get("custom_cfg_scale") == 6.5
            assert len(dit_cmds) == 1 and dit_cmds[0].get("custom_cfg_scale") == 6.5
            assert dit_cmds[0]["op"] == "EXEC_DIT"
            assert "save_image_path" not in dit_cmds[0]

    asyncio.run(_run())
    assert caller_extra == caller_snapshot


def test_serving_engine_reset_epoch_serializes_concurrent_turn_and_cancellation_cleans_up(tmp_path: Path) -> None:
    """Workstream 5 (BUG-08): `reset_epoch` waits for in-flight turns & blocks new turns, clears transient
    router state when `reset_alpha=False`, and `CancelledError` cleans up sessions & `_pending_futures`."""
    pol = _fast_policy(num_gpus=2, gpu_queue_mode="memory_slack")
    fleet = _RecordingFleetWrapper(_make_fleet(pol))
    engine = CrossfadeServingEngine(pol, fleet=fleet, tmp_root=tmp_path / "epoch_guard_tmp")

    async def _run() -> None:
        async with engine:
            # 1. Concurrent reset_epoch vs in-flight ephemeral turn + queued second turn
            events: list[str] = []
            turn1_entered = asyncio.Event()
            release_turn1 = asyncio.Event()
            orig_rpc = engine._cluster._rpc

            async def _gated_rpc(rank: int, payload: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
                op = str(payload.get("op", ""))
                if op in ("EXEC_AR", "EXEC_AR_PREEMPT") and payload.get("prompt") == "t1_slow":
                    events.append("t1_start")
                    turn1_entered.set()
                    await release_turn1.wait()
                    res = await orig_rpc(rank, payload, timeout_s=timeout_s)
                    events.append("t1_done")
                    return res
                if op == "RESET_SUITE":
                    events.append(f"reset_r{rank}")
                if op in ("EXEC_AR", "EXEC_AR_PREEMPT") and payload.get("prompt") == "t2_after":
                    events.append("t2_start")
                return await orig_rpc(rank, payload, timeout_s=timeout_s)

            engine._cluster._rpc = _gated_rpc  # type: ignore[method-assign]
            try:
                # Seed transient router queue/reservation state before reset_epoch(reset_alpha=False)
                engine.router.reserve_ar_queue(0, 1234.0)
                engine.router.reserve_kv_bytes(0, 128 * 1024**2)

                t1 = asyncio.create_task(
                    engine.submit_turn(
                        "ephem_1",
                        TurnRequest(prompt="t1_slow", modality_plan="ar_only", max_ar_tokens=2, end_session=True),
                    )
                )
                await turn1_entered.wait()

                alt_pol = pol.with_overrides(ar_tpot_slo_ms=66.0, gpu_queue_mode="fcfs")
                t_reset = asyncio.create_task(engine.reset_epoch(eff_policy=alt_pol, reset_alpha=False))
                await asyncio.sleep(0.02)
                # While t1 is still running, RESET_SUITE MUST NOT have fired!
                assert not any(e.startswith("reset_") for e in events)

                t2 = asyncio.create_task(
                    engine.submit_turn(
                        "ephem_2",
                        TurnRequest(prompt="t2_after", modality_plan="ar_only", max_ar_tokens=2, end_session=True),
                    )
                )
                await asyncio.sleep(0.02)
                assert "t2_start" not in events

                release_turn1.set()
                r1, snap, r2 = await asyncio.gather(t1, t_reset, t2)
                assert r1.status == "ok" and r2.status == "ok"
                assert snap.epoch_id == 1
                assert engine.active_policy.ar_tpot_slo_ms == pytest.approx(66.0)
                assert engine._cluster.active_policy.ar_tpot_slo_ms == pytest.approx(66.0)
                assert engine.policy.ar_tpot_slo_ms == pytest.approx(pol.ar_tpot_slo_ms)
                assert events.index("t1_done") < min(i for i, e in enumerate(events) if e.startswith("reset_"))
                assert max(i for i, e in enumerate(events) if e.startswith("reset_")) < events.index("t2_start")
                # Transient queue_wait_ms & inflight KV reservations were reset even with reset_alpha=False
                ws0 = engine.router.get_worker_state(0)
                assert ws0.queue_wait_ms == pytest.approx(0.0)
                assert ws0.kv_free_bytes > 0
            finally:
                engine._cluster._rpc = orig_rpc  # type: ignore[method-assign]

            # 2. CancelledError mid-turn cleans up ephemeral session AND pops `_pending_futures`
            cancel_ready = asyncio.Event()
            orig_send = engine.fleet.send

            def _hang_send(rank: int, payload: dict[str, Any]) -> None:
                if payload.get("op") in ("EXEC_AR", "EXEC_AR_PREEMPT") and payload.get("prompt") == "hang_cancel":
                    cancel_ready.set()
                    return  # Drop command so future stays pending until cancelled
                orig_send(rank, payload)

            engine.fleet.send = _hang_send  # type: ignore[method-assign]
            try:
                t_cancel = asyncio.create_task(
                    engine.submit_turn(
                        "cancel_sess",
                        TurnRequest(prompt="hang_cancel", modality_plan="ar_only", max_ar_tokens=2, end_session=True),
                    )
                )
                await asyncio.sleep(0.02)
                assert cancel_ready.is_set()
                t_cancel.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t_cancel
                assert (await engine.health()).active_sessions == 0
                with engine._cluster._fut_lock:
                    assert len(engine._cluster._pending_futures) == 0
            finally:
                engine.fleet.send = orig_send  # type: ignore[method-assign]

    asyncio.run(_run())


def test_cluster_engine_run_suite_delegates_to_benchmark_driver_with_parity(tmp_path: Path) -> None:
    """Workstream 5: `MorphServeClusterEngine.run_suite()` delegates directly to `BenchmarkSuiteDriver`
    and preserves full OOM-retry `ar_observations` & `path_b_weight_morphs` parity."""
    from morphserve.engine.cluster_engine import _TurnExecOutcome

    pol = _fast_policy(num_gpus=2)
    suite = WorkloadSuite(
        name="delegation_parity",
        trace_source="unit",
        base_qps=1.0,
        sessions=[
            InterleavedSession(
                session_id="s_del_0",
                quadrant="interleaved_co_creation",
                source_dataset="unit",
                arrival_offset_s=0.0,
                turns=[
                    InterleavedTurn(
                        turn_idx=0,
                        modality_plan="cot_then_dit",
                        prompt="cot retry parity",
                        max_ar_tokens=4,
                        height=512,
                        width=512,
                        dit_steps=2,
                    )
                ],
            )
        ],
    )
    opts = RunWindowOptions(inter_turn_think_s_range=(0.0, 0.0), steady_window_mode="session_trim")

    def _make_multi_obs_stub():
        async def _stub(state: Any, turn: Any, **kwargs: Any) -> _TurnExecOutcome:
            del kwargs
            state.turn_idx += 1
            return _TurnExecOutcome(
                session_id=state.session_id,
                turn_idx=turn.turn_idx,
                modality_plan=turn.modality_plan,
                status="ok",
                text="final_cot",
                tokens=4,
                ar_ttft_ms=22.0,
                ar_tpots_ms=[11.0, 12.0],
                ar_batch_width=1,
                dit_ms=90.0,
                height=512,
                dit_steps=2,
                kv_bytes=4096,
                resident_alpha_mean=1.0,
                path_b_morphs=1,
                path_b_weight_morphs=3,
                oom_retries=1,
                slo_met=True,
                turn_record={"turn_idx": 0, "modality_plan": "cot_then_dit", "status": "ok", "slo_met": True},
                ar_observations=[
                    {"ttft_ms": 15.0, "tpots_ms": [9.0], "has_image": False, "num_images": 0, "image_res": 0, "batch_width": 1},
                    {"ttft_ms": 22.0, "tpots_ms": [11.0, 12.0], "has_image": False, "num_images": 0, "image_res": 0, "batch_width": 1},
                ],
                committed_ar_text="final_cot",
                add_to_session_breakdown=True,
            )

        return _stub

    cluster_eng = MorphServeClusterEngine(pol, fleet=_make_fleet(pol), tmp_root=tmp_path / "del_c")
    serving_eng = CrossfadeServingEngine(pol, fleet=_make_fleet(pol), tmp_root=tmp_path / "del_s")
    driver = BenchmarkSuiteDriver(serving_eng)
    try:
        cluster_eng._execute_single_turn = _make_multi_obs_stub()  # type: ignore[method-assign]
        serving_eng._cluster._execute_single_turn = _make_multi_obs_stub()  # type: ignore[method-assign]

        rep_c = cluster_eng.run_suite(suite, target_qps=1.0, run_options=opts)
        rep_d = driver.run_suite(suite, target_qps=1.0, run_options=opts)
        assert isinstance(cluster_eng._benchmark_driver, BenchmarkSuiteDriver)
        assert rep_c.path_b_weight_morphs == rep_d.path_b_weight_morphs == 3
        assert rep_c.sessions[0]["ar_ttfts_ms"] == rep_d.sessions[0]["ar_ttfts_ms"] == [15.0, 22.0]
        assert rep_c.sessions[0]["ar_tpots_ms"] == rep_d.sessions[0]["ar_tpots_ms"] == [9.0, 11.0, 12.0]
    finally:
        cluster_eng.shutdown()
        serving_eng.shutdown()



