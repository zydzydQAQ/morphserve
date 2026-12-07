"""Pure-Python offline unit tests for Crossfade all-regime dominance optimizations:
1. Bit-exact 1024^2 Attn/MLP sub-layer preemption & post-MLP Guard-3 override
2. 3-Zone DiT-slack adaptive multi-token AR burst & queued heavy-ViT fast-drain
3. Multi-light burst TPOT leak protection in `PreemptionSession._poll_external`
4. `Guard=OFF` live DiT-slack telemetry & expired-DiT sponge criticality (`_dit_sponge_crit_tier`)
5. Congestion-triggered `turn_idx > 0` lockless streaming AR Path-A escape (`_maybe_escape_tight_mot_ar`)
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager, contextmanager
import time
from types import SimpleNamespace
from typing import Any

from morphserve.engine.cluster_engine import MorphServeClusterEngine, _dit_sponge_crit_tier
from morphserve.engine.gpu_scheduler import _select_waiter_python_fallback
from morphserve.router.topology import ClusterTopologyProfile, PcieHalfGroup
from morphserve.worker.bagel_interceptor import BagelExecutionInterceptor
from morphserve.worker.preemptive_scheduler import (
    ArDecodeTask,
    PreemptionSession,
    UnifiedPreemptiveScheduler,
)


class _StubScheduler:
    """Zero-`.so` pure-Python scheduler exercising `UnifiedPreemptiveScheduler` methods."""

    should_split_sublayer = UnifiedPreemptiveScheduler.should_split_sublayer
    _compute_burst_step_budget = UnifiedPreemptiveScheduler._compute_burst_step_budget
    _service_due_with_recheck = UnifiedPreemptiveScheduler._service_due_with_recheck
    on_gen_sublayer_complete = UnifiedPreemptiveScheduler.on_gen_sublayer_complete

    def __init__(
        self,
        *,
        mode: str = "layer_chunk",
        tpot_slo_ms: float = 101.4,
        guard_ms: float = 22.0,
        ema_layer_ms: float = 40.0,
        ema_ar_step_ms: float = 51.0,
    ) -> None:
        self.pipeline = SimpleNamespace(device="cpu")
        self.mode = mode
        self.tpot_slo_ms = float(tpot_slo_ms)
        self.guard_ms = float(guard_ms)
        self.ema_layer_ms = float(ema_layer_ms)
        self.ema_ar_step_ms = float(ema_ar_step_ms)
        self.active_ar_tasks: deque[ArDecodeTask] = deque()
        self.completed_ar_tasks: list[ArDecodeTask] = []
        self._pending_arrivals: list[tuple[float, ArDecodeTask]] = []
        self.external_arrival_poll: Any = None
        self.on_task_complete: Any = None
        self.on_oom_reclaim: Any = None
        self.on_dit_step_done: Any = None
        self.has_pending_external_ar: Any = None
        self.has_deferred_heavy_ar: Any = None
        self.rem_dit_slack_fn: Any = None
        self._next_sub_unit_ms_override: float | None = None
        self._poll_has_live_ar = False
        self._last_finish_admitted = 0
        self._ar_yield_depth = 0
        self._primary_branches = 3
        self._last_num_branches: int | None = 3
        self._ema_layer_ms_by_branches: dict[int, float] = {3: float(ema_layer_ms), 1: 13.5}
        self._cfg_layer_samples = 8
        self._step0_h2d_streaming = False
        self.layer_calibrated = True
        self.yield_count = 0
        self.burst_ar_steps_executed = 0
        self.sublayer_yield_checks = 0
        self.last_effective_chunk_layers = 1
        self._last_sync_s = 0.0
        self._queued_gpu_ms = 0.0
        self._layers_since_sync = 0.0
        self._last_sync_is_true_sync = True

    @property
    def in_ar_yield(self) -> bool:
        return self._ar_yield_depth > 0

    @contextmanager
    def ar_yield_guard(self):
        self._ar_yield_depth += 1
        try:
            yield self
        finally:
            self._ar_yield_depth = max(0, self._ar_yield_depth - 1)

    def _active_layer_ema_ms(self, num_branches: int) -> float:
        return float(self._ema_layer_ms_by_branches.get(max(1, int(num_branches)), self.ema_layer_ms))

    def compute_adaptive_chunk_layers(self) -> int:
        return 1

    def _reset_pacing(self, *, record_anchor: bool = False) -> None:
        del record_anchor

    def begin_session_clock(self) -> None:
        self._last_sync_s = time.perf_counter()
        self._queued_gpu_ms = 0.0
        self._layers_since_sync = 0.0
        self._last_sync_is_true_sync = True

    def on_gen_layer_complete(
        self,
        layer_idx: int,
        num_layers: int,
        t_layer_start_s: float,
        *,
        num_branches: int | None = None,
    ) -> None:
        del layer_idx, num_layers, t_layer_start_s, num_branches
        self._layers_since_sync += 1.0

    def _mark_sync_checkpoint(self, now_s: float, *, true_sync: bool = True) -> None:
        self._last_sync_s = now_s
        self._queued_gpu_ms = 0.0
        self._layers_since_sync = 0.0
        self._last_sync_is_true_sync = true_sync

    def _record_layer_obs(self, obs_ms: float, num_branches: int) -> None:
        self._ema_layer_ms_by_branches[int(num_branches)] = float(obs_ms)

    def reset_telemetry(self, *, preserve_layer_calibration: bool = False) -> None:
        self.yield_count = 0
        self.burst_ar_steps_executed = 0
        self.sublayer_yield_checks = 0
        self._next_sub_unit_ms_override = None
        self.active_ar_tasks.clear()
        self.completed_ar_tasks.clear()
        if not preserve_layer_calibration:
            self._ema_layer_ms_by_branches.clear()

    def admit_due_arrivals(self, now_s: float) -> int:
        admitted = 0
        if self.external_arrival_poll is not None and not self.in_ar_yield:
            for t in self.external_arrival_poll(now_s):
                self.active_ar_tasks.append(t)
                admitted += 1
        return admitted

    def _should_yield_now(self, now_s: float, next_unit_ms: float) -> bool:
        self.admit_due_arrivals(now_s)
        if not self.active_ar_tasks:
            return False
        earliest = min(t.next_deadline_s() for t in self.active_ar_tasks)
        return (now_s - earliest) * 1000.0 + float(next_unit_ms) + self.ema_ar_step_ms + self.guard_ms >= 0.0

    def service_due_ar_tasks(self, force_all_urgent: bool = False) -> int:
        del force_all_urgent
        now_s = time.perf_counter()
        self.admit_due_arrivals(now_s)
        if not self.active_ar_tasks:
            return 0
        batch = list(self.active_ar_tasks)
        self.active_ar_tasks.clear()
        for t in batch:
            t.generated_token_ids.append(1)
            t.last_step_time_s = now_s
            if len(t.generated_token_ids) < t.max_tokens:
                self.active_ar_tasks.append(t)
            else:
                self.completed_ar_tasks.append(t)
                if callable(self.on_task_complete):
                    self.on_task_complete(t)
        self._last_finish_admitted = self.admit_due_arrivals(now_s)
        self.yield_count += 1
        return len(batch)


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


def test_sublayer_post_mlp_override_unblocks_guard3_light_prefill_without_breaking_post_attn() -> None:
    """At 1024^2 (~40 ms/L), post-MLP next unit is ~14 ms (Attn), lowering Guard-3 threshold from 125 ms to 99 ms < 101.4 ms."""
    sched = _StubScheduler(tpot_slo_ms=101.4, guard_ms=22.0, ema_layer_ms=40.0, ema_ar_step_ms=51.0)
    now_s = 50.0

    inbox = [{"cmd_id": "light_new", "ctx_id": "c_new", "prompt": "hi"}]
    sess = PreemptionSession(
        sched,  # type: ignore[arg-type]
        poll_cmds=lambda: [inbox.pop(0)] if inbox else [],
        admit_cmd=lambda m, ts: (_make_task(str(m["cmd_id"]), ts, max_tokens=8), m["cmd_id"]),
    )
    with sess:
        # Active AR task just completed a decode step -> fresh 101.4 ms slack.
        sched.active_ar_tasks.append(_make_task("lead", now_s, max_tokens=16, tpot_slo_ms=101.4))
        # 1. Post-Attn boundary (`next_unit = 0.65 * 40 = 26 ms` -> `thresh = 51+22+12+26 = 111 ms > 101.4 ms`): deferred!
        sched._next_sub_unit_ms_override = 26.0
        admitted_mid = sess._poll_external(now_s)
        assert admitted_mid == []
        assert len(sess._deferred_cmds) == 1

        # 2. Post-MLP boundary (`next_unit = 0.35 * 40 = 14 ms` -> `thresh = 51+22+12+14 = 99 ms <= 101.4 ms`): admitted!
        sched._next_sub_unit_ms_override = 14.0
        admitted_post_mlp = sess._poll_external(now_s)
        assert [t.req_id for t in admitted_post_mlp] == ["light_new"]
        assert len(sess._deferred_cmds) == 0


def test_poll_external_prevents_multi_light_burst_stacking_under_tight_slo() -> None:
    """At idle start, <=4 simultaneous light ARs batch together into `[B<=4, D]` before Token-1 while capping mega-bursts at 4; once active AR is decoding under tight 91.3 ms SLO, mid-decode light arrivals defer to protect TPOT."""
    sched = _StubScheduler(tpot_slo_ms=91.26, guard_ms=22.0, ema_layer_ms=10.5, ema_ar_step_ms=51.0)
    now_s = 10.0
    burst = [{"cmd_id": f"b{i}", "ctx_id": f"c{i}", "prompt": f"p{i}"} for i in range(6)]
    sess = PreemptionSession(
        sched,  # type: ignore[arg-type]
        poll_cmds=lambda: [burst.pop(0) for _ in range(len(burst))],
        admit_cmd=lambda m, ts: (_make_task(str(m["cmd_id"]), ts, max_tokens=6, tpot_slo_ms=91.26), m["cmd_id"]),
    )
    with sess:
        # 1. Idle start (`existing_active` empty): batches up to 4 lights for `[B=4, D]` Token-1 decode and defers b4, b5!
        admitted_idle = sess._poll_external(now_s)
        assert [t.req_id for t in admitted_idle] == ["b0", "b1", "b2", "b3"]
        assert [m["cmd_id"] for m in sess._deferred_cmds] == ["b4", "b5"]

        # 2. Active decode under tight 91.26 ms SLO (`tight_thresh = 51+22+12+10.5 = 95.5 ms > 91.26 ms`): defers b4, b5!
        for t in admitted_idle:
            t.generated_token_ids.append(1)
            t.last_step_time_s = now_s
            sched.active_ar_tasks.append(t)
        admitted_mid = sess._poll_external(now_s)
        assert admitted_mid == []
        assert [m["cmd_id"] for m in sess._deferred_cmds] == ["b4", "b5"]


def test_three_zone_dit_slack_adaptive_ar_burst_and_heavy_fast_drain() -> None:
    """Zone 1 (>=4.5s) and Zone 3 (<=-3s) burst active AR in 1 yield; Zone 2 stays 1-token unless fast-draining short tail for waiting heavy ViT."""
    t0 = time.perf_counter()
    # Zone 1: ample DiT slack (+18 s) -> drains 6-token AR turn in 1 yield (5 burst steps).
    s_ample = _StubScheduler()
    s_ample.rem_dit_slack_fn = lambda: 18000.0
    s_ample.active_ar_tasks.append(_make_task("ar_low_qps", t0, max_tokens=6))
    s_ample._service_due_with_recheck(14.0)
    assert len(s_ample.active_ar_tasks) == 0
    assert len(s_ample.completed_ar_tasks) == 1
    assert s_ample.yield_count == 1
    assert s_ample.burst_ar_steps_executed == 5

    # Zone 2: knife-edge saveable DiT (+0.6 s in (-500, +1200) ms) with no waiting heavy -> strict 1-token EDF interleaving.
    s_saveable = _StubScheduler()
    s_saveable.rem_dit_slack_fn = lambda: 600.0
    s_saveable.active_ar_tasks.append(_make_task("ar_mid", time.perf_counter(), max_tokens=6))
    s_saveable._service_due_with_recheck(14.0)
    assert len(s_saveable.active_ar_tasks) == 1
    assert len(s_saveable.active_ar_tasks[0].generated_token_ids) == 1
    assert s_saveable.yield_count == 1
    assert s_saveable.burst_ar_steps_executed == 0

    # Zone 2 + Heavy ViT waiting behind short 5-token AR tail with +0.6 s slack -> fast-drains & admits heavy immediately!
    s_heavy = _StubScheduler()
    s_heavy.rem_dit_slack_fn = lambda: 600.0
    s_heavy.active_ar_tasks.append(_make_task("ar_tail", time.perf_counter(), max_tokens=5))
    heavy_q = [_make_task("vqa_heavy", time.perf_counter(), max_tokens=4)]
    s_heavy.has_deferred_heavy_ar = lambda: bool(heavy_q)
    s_heavy.external_arrival_poll = lambda _ts: ([heavy_q.pop(0)] if (not s_heavy.active_ar_tasks and heavy_q) else [])
    s_heavy._service_due_with_recheck(14.0)
    assert [t.req_id for t in s_heavy.completed_ar_tasks] == ["ar_tail"]
    assert [t.req_id for t in s_heavy.active_ar_tasks] == ["vqa_heavy"]
    assert len(s_heavy.active_ar_tasks[0].generated_token_ids) == 1

    # Zone 3: already-expired DiT (-12 s) -> bursts without layer-ping-pong sync tax.
    s_expired = _StubScheduler()
    s_expired.rem_dit_slack_fn = lambda: -12000.0
    s_expired.active_ar_tasks.append(_make_task("ar_overload", time.perf_counter(), max_tokens=6))
    s_expired._service_due_with_recheck(14.0)
    assert len(s_expired.completed_ar_tasks) == 1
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
            forward=lambda **kw: SimpleNamespace(packed_query_sequence=kw["packed_query_sequence"], past_key_values=kw.get("past_key_values")),
        )
        bagel = SimpleNamespace(language_model=SimpleNamespace(model=lm, lm_head=lambda x: x), forward=lambda *a, **k: None)
        return SimpleNamespace(bagel=bagel, device="cpu"), layers

    x0 = torch.linspace(-1.0, 1.0, steps=6200 * 8, dtype=torch.float32).reshape(6200, 8)
    txt_idx = torch.arange(0, 100, dtype=torch.long)
    vae_idx = torch.arange(100, 6200, dtype=torch.long)
    qlens = [2066, 2067, 2067]

    # Run 1: idle scheduler -> whole-layer execution (0 sublayer splits).
    pipe1, layers1 = _build_pipe()
    ic1 = BagelExecutionInterceptor.for_pipeline(pipe1)
    sched_idle = _StubScheduler(ema_layer_ms=40.0)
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

    # Run 2: pending external AR -> on-demand Attn/MLP sub-layer execution with bit-exact tensor equality!
    pipe2, layers2 = _build_pipe()
    ic2 = BagelExecutionInterceptor.for_pipeline(pipe2)
    sched_act = _StubScheduler(ema_layer_ms=40.0)
    sched_act.has_pending_external_ar = lambda: True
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

        # 1. Start an already-expired 1024^2 DiT (`live_dit_slack_ms = -15000.0`) under `Guard=OFF`:
        #    `_active_dit_slo_critical[0]` MUST be `0` (sponge), NOT `2`, and `dit_cmd` carries `live_dit_slack_ms` without `dit_slo_intact`.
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

        # 1b. Also verify a 512^2 DiT (`live_dit_slack_ms = +5000.0`) under `Guard=OFF` keeps `_active_dit_slo_critical == 0`
        #     so 512^2 DiT GPUs are NEVER deprioritized behind 1024^2 DiT GPUs (`+19000 ms` slack) in `select_initial_gpu`!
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

        # 2. Multi-turn (`turn_idx=1`) AR session on GPU 0:
        #    - When uncongested (`active_pre_src=0`) or `ar_use_prev_img=True` (`SpeculativeLoopbackCache`), stays local!
        #    - When congested (`active_pre_src=2` on 1024^2 DiT with `ar_has_img=True`, `ar_use_prev_img=False`), escapes!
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

        # Uncongested (`active_pre_src=0`): stays on GPU 0 so idle GPU 1 remains free for DiTs.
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

        # Congested (`active_pre_src=2` on 1024^2 DiT) WITH `ar_use_prev_img=True`: preserves SpeculativeLoopbackCache!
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

        # Congested (`active_pre_src=2` on 1024^2 DiT) without `ar_use_prev_img`: escapes cleanly to GPU 1!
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
    """`BagelCPTGAdapter._make_dit_preempt_session` parses signed `live_dit_slack_ms` and wires `rem_dit_slack_fn` cleanly under `Guard=OFF`."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return
    from morphserve.models.bagel_adapter import BagelCPTGAdapter

    adapter = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    adapter.device = SimpleNamespace(type="cpu")
    adapter.policy = SimpleNamespace(enable_dit_slo_preempt_guard=False, ar_tpot_slo_ms=101.4)
    sched = _StubScheduler()
    sched.ar_compute_total_ms = 250.0  # type: ignore[attr-defined]
    adapter.sched = sched  # type: ignore[assignment]
    adapter._calibrated_layer_ms_by_hw = {(1024, 1024): 40.0}
    adapter._calibrated_ar_step_ms = 51.0
    adapter._is_cuda_device = lambda: False  # type: ignore[method-assign]
    adapter._is_strict_vmm_quota_mode = lambda: False  # type: ignore[method-assign]
    adapter._auto_idle_kv_swap_enabled = lambda: False  # type: ignore[method-assign]

    sess = adapter._make_dit_preempt_session(
        "ctx_dit",
        {"height": 1024, "width": 1024, "dit_steps": 20, "live_dit_slack_ms": -12500.0},
        (1024, 1024),
        poll_preempt_cmds=lambda: [],
        emit_preempt_ack=lambda _: None,
    )
    with sess:
        assert callable(sched.rem_dit_slack_fn)
        assert sched.rem_dit_slack_fn() == -12750.0


