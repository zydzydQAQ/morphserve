"""Pure-Python offline unit tests for Crossfade all-regime dominance optimizations:
1. Bit-exact 1024^2 Attn/MLP sub-layer preemption & post-MLP Guard-3 override
2. 3-Zone DiT-slack adaptive multi-token AR burst & queued heavy-ViT fast-drain
3. Multi-light burst TPOT leak protection in `PreemptionSession.poll_arrivals`
4. `Guard=OFF` live DiT-slack telemetry & expired-DiT sponge criticality (`_dit_sponge_crit_tier`)
5. Congestion-triggered `turn_idx > 0` lockless streaming AR Path-A escape (`_maybe_escape_tight_mot_ar`)
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

from morphserve.engine.cluster_engine import MorphServeClusterEngine, _dit_sponge_crit_tier
from morphserve.engine.gpu_scheduler import _select_waiter_python_fallback
from morphserve.router.topology import ClusterTopologyProfile, PcieHalfGroup
from morphserve.worker.bagel_interceptor import BagelExecutionInterceptor
from morphserve.worker.preemptive_scheduler import (
    ArDecodeTask,
    BaseArTurnAdmitter,
    DitSloBudgetTracker,
    PreemptionController,
    PreemptionSession,
    PythonEdfKernel,
    SessionPolicy,
)


class _FakeClock:
    def __init__(self, start_s: float = 50.0) -> None:
        self.now_s = float(start_s)

    def __call__(self) -> float:
        return self.now_s


def _make_task(req_id: str, now_s: float, *, max_tokens: int = 8, tpot_slo_ms: float = 101.4) -> ArDecodeTask:
    t = ArDecodeTask(
        req_id=req_id,
        kv_cache=None,
        curr_tokens=None,
        pos_ids=None,
        max_tokens=max_tokens,
        end_token_id=999,
        tpot_slo_ms=tpot_slo_ms,
        arrival_time_s=now_s,
    )
    t.last_step_time_s = now_s
    return t


class _QueueAdmitter(BaseArTurnAdmitter):
    def __init__(self, *, tpot_slo_ms: float = 101.4, default_max_tokens: int = 8) -> None:
        self.inbox: list[dict[str, Any]] = []
        self.tpot_slo_ms = float(tpot_slo_ms)
        self.default_max_tokens = int(default_max_tokens)
        self.completed_ids: list[str] = []

    def poll_commands(self) -> list[dict[str, Any]]:
        out = list(self.inbox)
        self.inbox.clear()
        return out

    def has_pending_commands(self) -> bool:
        return bool(self.inbox)

    def admit(self, cmd: dict[str, Any], now_s: float, *, has_live_ar: bool) -> tuple[ArDecodeTask, str]:
        del has_live_ar
        cid = str(cmd["cmd_id"])
        return (
            _make_task(
                cid,
                now_s,
                max_tokens=int(cmd.get("max_ar_tokens", self.default_max_tokens)),
                tpot_slo_ms=self.tpot_slo_ms,
            ),
            cid,
        )

    def on_complete(self, task: ArDecodeTask, handle: Any) -> None:
        del task
        self.completed_ids.append(str(handle))


def _make_controller(
    *,
    tpot_slo_ms: float = 101.4,
    guard_ms: float = 22.0,
    ema_layer_ms: float = 40.0,
    ema_ar_step_ms: float = 51.0,
    clock: _FakeClock | None = None,
) -> PreemptionController:
    eff_clock = clock or _FakeClock(50.0)

    def _exec_step(task: ArDecodeTask) -> None:
        task.generated_token_ids.append(1)
        task.last_step_time_s = eff_clock()
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    ctrl = PreemptionController(
        num_layers=28,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=tpot_slo_ms,
        guard_ms=guard_ms,
        init_layer_ms=ema_layer_ms,
        init_ar_step_ms=ema_ar_step_ms,
        edf_kernel=PythonEdfKernel(28, tpot_slo_ms, guard_ms, ema_layer_ms, ema_ar_step_ms, 8),
        ar_step_executor=_exec_step,
        clock=eff_clock,
    )
    ctrl._layer_calibrated = True
    ctrl._primary_branches = 3
    ctrl._last_num_branches = 3
    ctrl._ema_layer_ms_by_branches = {3: float(ema_layer_ms), 1: 13.5}
    return ctrl


def test_sublayer_post_mlp_override_unblocks_guard3_light_prefill_without_breaking_post_attn() -> None:
    """At 1024^2 (~40 ms/L), post-MLP next unit is ~14 ms (Attn), lowering Guard-3 threshold from 125 ms to 99 ms < 101.4 ms."""
    clock = _FakeClock(50.0)
    ctrl = _make_controller(tpot_slo_ms=101.4, guard_ms=22.0, ema_layer_ms=40.0, ema_ar_step_ms=51.0, clock=clock)
    admitter = _QueueAdmitter(tpot_slo_ms=101.4, default_max_tokens=8)
    admitter.inbox.append({"cmd_id": "light_new", "ctx_id": "c_new", "prompt": "hi"})

    with PreemptionSession(
        ctrl,
        admitter=admitter,
        policy=SessionPolicy(init_layer_ms=40.0, preserve_layer_calibration=True),
    ) as sess:
        # Active AR task just completed a decode step -> fresh 101.4 ms slack.
        ctrl.active_ar_tasks.append(_make_task("lead", clock(), max_tokens=16, tpot_slo_ms=101.4))
        # 1. Post-Attn boundary (`next_unit = 0.65 * 40 = 26 ms` -> `thresh = 51+22+12+26 = 111 ms > 101.4 ms`): deferred!
        admitted_mid = sess.poll_arrivals(clock(), next_unit_ms=26.0)
        assert admitted_mid == []
        assert sess.deferred_cmd_ids == ["light_new"]

        # 2. Post-MLP boundary (`next_unit = 0.35 * 40 = 14 ms` -> `thresh = 51+22+12+14 = 99 ms <= 101.4 ms`): admitted!
        admitted_post_mlp = sess.poll_arrivals(clock(), next_unit_ms=14.0)
        assert [t.req_id for t in admitted_post_mlp] == ["light_new"]
        assert sess.deferred_cmd_ids == []
        ctrl.active_ar_tasks.clear()


def test_poll_external_prevents_multi_light_burst_stacking_under_tight_slo() -> None:
    """At idle start, <=4 simultaneous light ARs batch together into `[B<=4, D]` before Token-1 while capping mega-bursts at 4; once active AR is decoding under tight 91.3 ms SLO, mid-decode light arrivals defer to protect TPOT."""
    clock = _FakeClock(10.0)
    ctrl = _make_controller(tpot_slo_ms=91.26, guard_ms=22.0, ema_layer_ms=10.5, ema_ar_step_ms=51.0, clock=clock)
    admitter = _QueueAdmitter(tpot_slo_ms=91.26, default_max_tokens=6)
    admitter.inbox.extend([{"cmd_id": f"b{i}", "ctx_id": f"c{i}", "prompt": f"p{i}"} for i in range(6)])

    with PreemptionSession(
        ctrl,
        admitter=admitter,
        policy=SessionPolicy(init_layer_ms=10.5, preserve_layer_calibration=True),
    ) as sess:
        # 1. Idle start (`existing_active` empty): batches up to 4 lights for `[B=4, D]` Token-1 decode and defers b4, b5!
        admitted_idle = sess.poll_arrivals(clock())
        assert [t.req_id for t in admitted_idle] == ["b0", "b1", "b2", "b3"]
        assert sess.deferred_cmd_ids == ["b4", "b5"]

        # 2. Active decode under tight 91.26 ms SLO (`tight_thresh = 51+22+12+10.5 = 95.5 ms > 91.26 ms`): defers b4, b5!
        for t in admitted_idle:
            t.generated_token_ids.append(1)
            t.last_step_time_s = clock()
            ctrl.active_ar_tasks.append(t)
        admitted_mid = sess.poll_arrivals(clock())
        assert admitted_mid == []
        assert sess.deferred_cmd_ids == ["b4", "b5"]
        ctrl.active_ar_tasks.clear()
        sess.abort_all()


def test_three_zone_dit_slack_adaptive_ar_burst_and_heavy_fast_drain() -> None:
    """Zone 1 (>=1.2s) and Zone 3 (<=-0.5s) burst active AR in 1 yield; Zone 2 stays 1-token unless fast-draining short tail for waiting heavy ViT."""
    # Zone 1: ample DiT slack (+18 s) -> drains 6-token AR turn in 1 yield (5 burst steps).
    clock1 = _FakeClock(100.0)
    s_ample = _make_controller(clock=clock1)
    ad1 = _QueueAdmitter()
    ad1.inbox.append({"cmd_id": "ar_low_qps", "ctx_id": "c1", "max_ar_tokens": 6})
    with PreemptionSession(
        s_ample,
        admitter=ad1,
        policy=SessionPolicy(
            dit_budget=DitSloBudgetTracker(guard_enabled=False, live_dit_slack_init_ms=18000.0, clock=clock1),
        ),
    ):
        s_ample.admit_due_arrivals(clock1(), admit_next_unit_ms=14.0)
        s_ample._service_due_with_recheck(14.0, admit_next_unit_ms=14.0)
        assert len(s_ample.active_ar_tasks) == 0
        assert ad1.completed_ids == ["ar_low_qps"]
        assert s_ample.yield_count == 1
        assert s_ample.burst_ar_steps_executed == 5

    # Zone 2: knife-edge saveable DiT (+0.6 s in (-500, +1200) ms) with no waiting heavy -> strict 1-token EDF interleaving.
    clock2 = _FakeClock(200.0)
    s_saveable = _make_controller(clock=clock2)
    ad2 = _QueueAdmitter()
    ad2.inbox.append({"cmd_id": "ar_mid", "ctx_id": "c2", "max_ar_tokens": 6})
    with PreemptionSession(
        s_saveable,
        admitter=ad2,
        policy=SessionPolicy(
            dit_budget=DitSloBudgetTracker(guard_enabled=False, live_dit_slack_init_ms=600.0, clock=clock2),
        ),
    ):
        s_saveable.admit_due_arrivals(clock2(), admit_next_unit_ms=14.0)
        s_saveable._service_due_with_recheck(14.0, admit_next_unit_ms=14.0)
        assert len(s_saveable.active_ar_tasks) == 1
        assert len(s_saveable.active_ar_tasks[0].generated_token_ids) == 1
        assert s_saveable.yield_count == 1
        assert s_saveable.burst_ar_steps_executed == 0
        s_saveable.active_ar_tasks.clear()

    # Zone 2 + Heavy ViT waiting behind short 5-token AR tail with +0.6 s slack -> fast-drains & admits heavy immediately!
    clock3 = _FakeClock(300.0)
    s_heavy = _make_controller(clock=clock3)
    ad_heavy = _QueueAdmitter()
    ad_heavy.inbox.append({"cmd_id": "ar_tail", "ctx_id": "c_tail", "max_ar_tokens": 5})
    with PreemptionSession(
        s_heavy,
        admitter=ad_heavy,
        policy=SessionPolicy(
            dit_budget=DitSloBudgetTracker(guard_enabled=False, live_dit_slack_init_ms=600.0, clock=clock3),
        ),
    ) as ps_heavy:
        s_heavy.admit_due_arrivals(clock3(), admit_next_unit_ms=14.0)
        ad_heavy.inbox.append({"cmd_id": "vqa_heavy", "ctx_id": "c_vqa", "image_paths": ["x.png"], "max_ar_tokens": 4})
        # Initial poll defers vqa_heavy behind active ar_tail cleanly through real session state.
        s_heavy.admit_due_arrivals(clock3(), admit_next_unit_ms=14.0)
        assert ps_heavy.has_deferred_heavy_ar() is True
        s_heavy._service_due_with_recheck(14.0, admit_next_unit_ms=14.0)
        assert ad_heavy.completed_ids == ["ar_tail"]
        assert [t.req_id for t in s_heavy.active_ar_tasks] == ["vqa_heavy"]
        assert len(s_heavy.active_ar_tasks[0].generated_token_ids) == 1
        s_heavy.active_ar_tasks.clear()

    # Zone 3: already-expired DiT (-12 s) -> bursts without layer-ping-pong sync tax.
    clock4 = _FakeClock(400.0)
    s_expired = _make_controller(clock=clock4)
    ad4 = _QueueAdmitter()
    ad4.inbox.append({"cmd_id": "ar_overload", "ctx_id": "c4", "max_ar_tokens": 6})
    with PreemptionSession(
        s_expired,
        admitter=ad4,
        policy=SessionPolicy(
            dit_budget=DitSloBudgetTracker(guard_enabled=False, live_dit_slack_init_ms=-12000.0, clock=clock4),
        ),
    ):
        s_expired.admit_due_arrivals(clock4(), admit_next_unit_ms=14.0)
        s_expired._service_due_with_recheck(14.0, admit_next_unit_ms=14.0)
        assert ad4.completed_ids == ["ar_overload"]
        assert s_expired.yield_count == 1
        assert s_expired.burst_ar_steps_executed == 5


def test_interceptor_on_demand_sublayer_split_exact_equivalence() -> None:
    """`BagelExecutionInterceptor` keeps whole-layer when idle and splits 1024^2 Attn/MLP identically when AR is pending."""
    try:
        import torch
    except ImportError:
        return

    class _FakeSelfAttn:
        def __call__(self, *, packed_query_sequence: Any, past_key_values: Any, **_: Any) -> tuple[Any, Any]:
            return packed_query_sequence * 0.5, past_key_values

    class _FakeDecoderLayer:
        def __init__(self) -> None:
            self.whole_calls = 0
            self.self_attn = _FakeSelfAttn()

        def input_layernorm(self, h: Any, _ti: Any, _vi: Any) -> Any:
            return h + 1.0

        def post_attention_layernorm(self, h: Any, _ti: Any, _vi: Any) -> Any:
            return h * 2.0

        def mlp(self, x: Any) -> Any:
            return x + 0.25

        def mlp_moe_gen(self, x: Any) -> Any:
            return x - 0.75

        def __call__(
            self,
            *,
            hidden_states: Any,
            query_lens: Any,
            packed_query_position_embeddings: Any,
            past_key_values: Any,
            update_past_key_values: bool,
            is_causal: bool,
            mode: str = "gen",
            packed_vae_token_indexes: Any = None,
            packed_text_indexes: Any = None,
            **_: Any,
        ) -> tuple[Any, Any]:
            self.whole_calls += 1
            normed = self.input_layernorm(hidden_states, packed_text_indexes, packed_vae_token_indexes)
            attn_out, pkv = self.self_attn(
                packed_query_sequence=normed,
                query_lens=query_lens,
                packed_query_position_embeddings=packed_query_position_embeddings,
                past_key_values=past_key_values,
                update_past_key_values=update_past_key_values,
                is_causal=is_causal,
                mode=mode,
            )
            h1 = hidden_states + attn_out
            pn = self.post_attention_layernorm(h1, packed_text_indexes, packed_vae_token_indexes)
            out = torch.zeros_like(h1)
            out[packed_text_indexes] = self.mlp(pn[packed_text_indexes])
            out[packed_vae_token_indexes] = self.mlp_moe_gen(pn[packed_vae_token_indexes])
            return h1 + out, pkv

    def _build_pipe() -> tuple[Any, list[_FakeDecoderLayer]]:
        layers = [_FakeDecoderLayer(), _FakeDecoderLayer()]
        lm = SimpleNamespace(
            use_moe=True,
            layers=layers,
            forward=lambda **kw: SimpleNamespace(
                packed_query_sequence=kw["packed_query_sequence"], past_key_values=kw.get("past_key_values")
            ),
        )
        bagel = SimpleNamespace(language_model=SimpleNamespace(model=lm, lm_head=lambda x: x), forward=lambda *a, **k: None)
        return SimpleNamespace(bagel=bagel, device="cpu"), layers

    x0 = torch.linspace(-1.0, 1.0, steps=6200 * 8, dtype=torch.float32).reshape(6200, 8)
    txt_idx = torch.arange(0, 100, dtype=torch.long)
    vae_idx = torch.arange(100, 6200, dtype=torch.long)
    qlens = [2066, 2067, 2067]

    # Run 1: idle controller -> whole-layer execution (0 sublayer splits).
    pipe1, layers1 = _build_pipe()
    ic1 = BagelExecutionInterceptor.for_pipeline(pipe1)
    sched_idle = _make_controller(ema_layer_ms=40.0)
    with ic1.generation_session(scheduler=sched_idle):
        out_whole = pipe1.bagel.language_model.model.forward(
            packed_query_sequence=x0.clone(),
            query_lens=qlens,
            past_key_values="pkv",
            mode="gen",
            packed_vae_token_indexes=vae_idx,
            packed_text_indexes=txt_idx,
        )
    assert ic1.sublayer_split_layers == 0
    assert sum(l.whole_calls for l in layers1) == 2

    # Run 2: pending external AR via real `PreemptionSession` -> on-demand Attn/MLP sub-layer execution with bit-exact tensor equality!
    pipe2, layers2 = _build_pipe()
    ic2 = BagelExecutionInterceptor.for_pipeline(pipe2)
    sched_act = _make_controller(ema_layer_ms=40.0)

    class _PendingOnlyAdmitter(BaseArTurnAdmitter):
        def has_pending_commands(self) -> bool:
            return True

    with PreemptionSession(
        sched_act,
        admitter=_PendingOnlyAdmitter(),
        policy=SessionPolicy(init_layer_ms=40.0, preserve_layer_calibration=True),
    ):
        with ic2.generation_session(scheduler=sched_act):
            out_sub = pipe2.bagel.language_model.model.forward(
                packed_query_sequence=x0.clone(),
                query_lens=qlens,
                past_key_values="pkv",
                mode="gen",
                packed_vae_token_indexes=vae_idx,
                packed_text_indexes=txt_idx,
            )
    assert ic2.sublayer_split_layers == 2
    assert sum(l.whole_calls for l in layers2) == 0
    assert sched_act.sublayer_yield_checks == 4
    assert torch.equal(out_whole.packed_query_sequence, out_sub.packed_query_sequence)


def test_guard_off_live_dit_slack_sponge_criticality_and_multiturn_ar_escape() -> None:
    """Expired DiTs (`slack < 0`) map to `crit = 0` sponge under `Guard=OFF`, and `turn_idx > 0` AR escapes congested 1024^2 GPU via lockless streaming."""
    assert _dit_sponge_crit_tier(-40000.0) == 0
    assert _dit_sponge_crit_tier(-0.1) == 0
    assert _dit_sponge_crit_tier(800.0) == 2
    assert _dit_sponge_crit_tier(3200.0) == 1
    assert _dit_sponge_crit_tier(9000.0) == 0

    async def _run() -> None:
        eng = MorphServeClusterEngine.__new__(MorphServeClusterEngine)
        pol = SimpleNamespace(
            num_gpus=2,
            routing_mode="dual_path",
            preemption_mode="layer_chunk",
            static_und_ranks=[],
            cptg_architecture="tight_mot",
            model_family="bagel",
            gpu_queue_mode="memory_slack",
            kv_eviction_mode="swap",
            enable_dit_slo_preempt_guard=False,
            gpu_memory_quota_mib=None,
            gpu_memory_fraction=None,
            ar_tpot_slo_ms=101.4,
            ar_ttft_slo_for=lambda **_: 2800.0,
        )
        eng.policy = pol
        eng.vae_batch_size = 1
        eng.topo = ClusterTopologyProfile(
            num_gpus=2,
            gpus_per_node=2,
            gpu_names=["A100", "A100"],
            half_groups=[PcieHalfGroup(group_id=0, numa_node=0, gpu_ids=[0, 1], aggregate_h2d_gbps=22.0, solo_h2d_gbps=12.0)],
            p2p_bw_gbps=[[900.0, 11.4], [11.4, 900.0]],
        )
        eng._gpu_locks = [SimpleNamespace(locked=lambda: True), SimpleNamespace(locked=lambda: False)]
        eng._reset_rank_runtime_state(2)
        eng._rank_supports_stream_transfer = {0: True, 1: True}

        sent_cmds: list[tuple[int, dict[str, Any]]] = []
        dit_gate = asyncio.Event()

        async def _fake_rpc(gpu: int, cmd: dict[str, Any]) -> dict[str, Any]:
            sent_cmds.append((gpu, dict(cmd)))
            if cmd["op"] == "EXEC_DIT":
                await dit_gate.wait()
            return {"status": "ok"}

        eng._rpc = _fake_rpc  # type: ignore[assignment]
        reserved_ledger: list[tuple[str, int, int]] = []
        eng.router = SimpleNamespace(
            set_active_dit=lambda *_: None,
            get_worker_state=lambda g: SimpleNamespace(queue_wait_ms=0.0, kv_free_bytes=4 * 1024**3, expert_alpha=1.0),
            reserve_kv_bytes=lambda g, b: reserved_ledger.append(("res", g, b)),
            release_kv_reservation=lambda g, b, **_: reserved_ledger.append(("rel", g, b)),
        )

        dit_turn = SimpleNamespace(prompt="gen", height=1024, width=1024, dit_steps=20)
        dit_task = asyncio.create_task(
            eng._exec_dit_on_locked_gpu(
                0,
                "ctx_dit",
                dit_turn,
                1,
                save_tmp=None,
                ephemeral_gen_ctx=False,
                needs_return_ship=False,
                est_dit_ms=19000.0,
                guard_enabled=False,
                live_dit_slack_ms=-15000.0,
            )
        )
        await asyncio.sleep(0)
        assert eng._active_dit_slo_critical[0] == 0
        assert eng._active_dit_slack_budget_ms[0] == -15000.0
        assert sent_cmds[-1][1]["live_dit_slack_ms"] == -15000.0
        assert "dit_slo_intact" not in sent_cmds[-1][1]

        dit_512 = SimpleNamespace(prompt="gen512", height=512, width=512, dit_steps=20)
        dit_512_task = asyncio.create_task(
            eng._exec_dit_on_locked_gpu(
                1,
                "ctx_dit512",
                dit_512,
                0,
                save_tmp=None,
                ephemeral_gen_ctx=False,
                needs_return_ship=False,
                est_dit_ms=5000.0,
                guard_enabled=False,
                live_dit_slack_ms=5000.0,
            )
        )
        await asyncio.sleep(0)
        assert eng._active_dit_slo_critical[1] == 0
        dit_gate.set()
        await dit_512_task
        dit_gate.clear()
        dit_task = asyncio.create_task(
            eng._exec_dit_on_locked_gpu(
                0,
                "ctx_dit_re",
                dit_turn,
                1,
                save_tmp=None,
                ephemeral_gen_ctx=False,
                needs_return_ship=False,
                est_dit_ms=19000.0,
                guard_enabled=False,
                live_dit_slack_ms=-15000.0,
            )
        )
        await asyncio.sleep(0)

        captured_guard_kw: list[dict[str, Any]] = []

        @asynccontextmanager
        async def _fake_nccl_guard(
            src_g: int,
            dst_g: int,
            old_c: str,
            new_c: str,
            include_cfg_dup: bool = False,
            **kw: Any,
        ):
            captured_guard_kw.append(
                {"src": src_g, "dst": dst_g, "old": old_c, "new": new_c, "include_cfg_dup": include_cfg_dup, **kw}
            )
            yield {"status": "ok", "kv_transfer_ms": 18.5, "queue_ms": 0.5, "bytes": 120 * 1024**2, "kv_free_bytes": 3 * 1024**3, "telemetry_seq": 1}

        eng._nccl_transfer_guard = _fake_nccl_guard  # type: ignore[method-assign]
        ar_turn = SimpleNamespace(prompt="edit vqa", max_ar_tokens=24, image_paths=["img.png"], height=512, width=512)

        stay_gpu, stay_cid, did_esc_idle, _, _, _ = await eng._maybe_escape_tight_mot_ar(
            eff_policy=pol,  # type: ignore[arg-type]
            sess_id="s42",
            turn_idx=1,
            attempt=0,
            resident_gpu=0,
            ctx_id="s42_c0",
            kv_bytes=120 * 1024**2,
            turn=ar_turn,  # type: ignore[arg-type]
            ar_has_img=True,
            ar_num_img=1,
            ar_image_res=512,
            session_slo_intact=True,
            sunk_compute_ms=1200.0,
        )
        assert did_esc_idle is False and stay_gpu == 0 and stay_cid == "s42_c0"

        eng._active_preemptions[0] = 2
        _, _, did_esc_prev, _, _, _ = await eng._maybe_escape_tight_mot_ar(
            eff_policy=pol,  # type: ignore[arg-type]
            sess_id="s42",
            turn_idx=1,
            attempt=0,
            resident_gpu=0,
            ctx_id="s42_c0",
            kv_bytes=120 * 1024**2,
            turn=ar_turn,  # type: ignore[arg-type]
            ar_has_img=True,
            ar_num_img=1,
            ar_image_res=512,
            session_slo_intact=True,
            sunk_compute_ms=1200.0,
            ar_use_prev_img=True,
        )
        assert did_esc_prev is False

        new_gpu, new_cid, escaped, xfer_ms, q_ms, esc_b = await eng._maybe_escape_tight_mot_ar(
            eff_policy=pol,  # type: ignore[arg-type]
            sess_id="s42",
            turn_idx=1,
            attempt=0,
            resident_gpu=0,
            ctx_id="s42_c0",
            kv_bytes=120 * 1024**2,
            turn=ar_turn,  # type: ignore[arg-type]
            ar_has_img=True,
            ar_num_img=1,
            ar_image_res=512,
            session_slo_intact=True,
            sunk_compute_ms=1200.0,
            ar_use_prev_img=False,
        )
        assert escaped is True
        assert new_gpu == 1
        assert new_cid == "s42__ar_esc_t1_a0_g1"
        assert xfer_ms == 18.5 and q_ms == 0.5 and esc_b == 120 * 1024**2
        assert captured_guard_kw[-1]["force_stream_transfer"] is True
        assert captured_guard_kw[-1]["abort_on_src_lock_needed"] is True
        assert captured_guard_kw[-1]["src_lock_held"] is False
        assert captured_guard_kw[-1]["dst_completed_turns"] == 1
        assert reserved_ledger == [("res", 1, 120 * 1024**2), ("rel", 1, 120 * 1024**2)]

        dit_gate.set()
        await dit_task

    asyncio.run(_run())


def test_python_fallback_queue_overload_causal_completed_turns_tie_break() -> None:
    """Within equal 250 ms SRPT duration tier under overload, higher `completed_turns` wins while shorter turns still dominate."""
    waiters = [
        {"waiter_id": 10, "enqueue_ms": 100.0, "est_mem_bytes": 1024, "est_exec_ms": 5050.0, "slo_deadline_ms": 12000.0, "op_priority": 1, "session_slo_intact": True, "completed_turns": 0},
        {"waiter_id": 11, "enqueue_ms": 110.0, "est_mem_bytes": 1024, "est_exec_ms": 5100.0, "slo_deadline_ms": 14000.0, "op_priority": 1, "session_slo_intact": True, "completed_turns": 3},
        {"waiter_id": 12, "enqueue_ms": 120.0, "est_mem_bytes": 1024, "est_exec_ms": 19000.0, "slo_deadline_ms": 28000.0, "op_priority": 1, "session_slo_intact": True, "completed_turns": 3},
    ]
    picked = _select_waiter_python_fallback(
        waiters,
        mode="memory_slack",
        now_ms=5000.0,
        live_free_mem_bytes=8 * 1024**3,
        max_wait_aging_ms=45000.0,
        max_bypasses=5,
    )
    assert picked == 11


def test_bagel_adapter_make_dit_preempt_session_wires_live_dit_slack() -> None:
    """`BagelCPTGAdapter._make_dit_preempt_session` parses signed `live_dit_slack_ms` and wires live slack cleanly under `Guard=OFF`."""
    try:
        import torch
    except ImportError:
        return
    from morphserve.models.bagel_adapter import BagelArTurnAdmitter, BagelCPTGAdapter

    pol = SimpleNamespace(
        role_of=lambda _r: "hybrid",
        enable_dit_slo_preempt_guard=False,
        ar_tpot_slo_ms=101.4,
        allow_vmm_overflow=True,
        use_idle_kv_swap=False,
    )
    stub_pipe = SimpleNamespace(bagel=SimpleNamespace(config=None, language_model=None), device=torch.device("cpu"))
    adapter = BagelCPTGAdapter(
        rank=0,
        policy=pol,
        pipeline=stub_pipe,
        device=torch.device("cpu"),
        _skip_partition_init=True,
    )
    sched = _make_controller(ema_layer_ms=40.0, ema_ar_step_ms=51.0)
    adapter.sched = sched  # type: ignore[assignment]
    adapter._calibrated_layer_ms_by_hw = {(1024, 1024): 40.0}
    adapter._calibrated_ar_step_ms = 51.0

    sess = adapter._make_dit_preempt_session(
        "ctx_dit",
        {"height": 1024, "width": 1024, "dit_steps": 20, "live_dit_slack_ms": -12500.0},
        (1024, 1024),
        poll_preempt_cmds=lambda: [],
        emit_preempt_ack=lambda _: None,
    )
    assert isinstance(sess.admitter, BagelArTurnAdmitter)
    assert sess.admitter.has_pending_commands() is False
    with sess:
        assert sched.active_session is sess
        sched.ar_compute_total_ms = 250.0
        assert callable(sched.rem_dit_slack_fn)
        assert sched.rem_dit_slack_fn() == -12750.0
        assert sess.live_rem_dit_slack_ms() == -12750.0
    assert sched.active_session is None
