"""Seam tests for `BagelExecutionInterceptor`, `PreemptionController`, `PreemptionSession`, and `ArDecodeTask`."""

from __future__ import annotations

from copy import deepcopy
import time
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from morphserve.vmm import VmmOutOfMemoryError
from morphserve.worker import (
    ArDecodeTask,
    BagelExecutionInterceptor,
    BaseArTurnAdmitter,
    PreemptionController,
    PreemptionSession,
    QuantumBoundaryInfo,
    SessionPolicy,
    UnifiedPreemptiveScheduler,
    split_merged_naive_cache,
)


def _make_pure_python_stub_pipeline(num_layers: int = 28) -> Any:
    """Pure-Python stub pipeline (no `torch` import) for C++ EDF controller & `PreemptionSession` seam tests."""
    lm_model = SimpleNamespace(layers=[SimpleNamespace() for _ in range(num_layers)], forward=lambda **kw: None)
    lm_outer = SimpleNamespace(model=lm_model, lm_head=lambda x: x)
    bagel = SimpleNamespace(language_model=lm_outer, forward=lambda *a, **kw: None)
    return SimpleNamespace(device="cpu", bagel=bagel)


class _FakeArTurnAdmitter(BaseArTurnAdmitter):
    """Composable `ArTurnAdmitter` test double used across `PreemptionSession` seam tests."""

    def __init__(
        self,
        *,
        tpot_slo_ms: float = 100.0,
        admit_fn: Callable[[dict[str, Any], float, bool], tuple[ArDecodeTask, Any]] | None = None,
        can_poll_fn: Callable[[], bool] | None = None,
        can_admit_fn: Callable[[dict[str, Any], bool], bool] | None = None,
        is_heavy_fn: Callable[[dict[str, Any], bool], bool] | None = None,
        on_oom_reclaim_fn: Callable[[list[ArDecodeTask]], int] | None = None,
        should_defer_oom_fn: Callable[[dict[str, Any], BaseException], bool] | None = None,
        default_finished: bool = False,
        admit_sleep_s: Callable[[], float] | None = None,
    ) -> None:
        self.inbox: list[dict[str, Any]] = []
        self.tpot_slo_ms = float(tpot_slo_ms)
        self._admit_fn = admit_fn
        self._can_poll_fn = can_poll_fn
        self._can_admit_fn = can_admit_fn
        self._is_heavy_fn = is_heavy_fn
        self._on_oom_reclaim_fn = on_oom_reclaim_fn
        self._should_defer_oom_fn = should_defer_oom_fn
        self._default_finished = bool(default_finished)
        self._admit_sleep_s = admit_sleep_s

        self.admitted_ids: list[str] = []
        self.admitted_records: list[tuple[str, float]] = []
        self.admitted_tasks: list[ArDecodeTask] = []
        self.completed_ids: list[str] = []
        self.aborted_handles: list[tuple[Any, BaseException | None]] = []
        self.aborted_cmds: list[tuple[str, BaseException | None]] = []

    def poll_commands(self) -> list[dict[str, Any]]:
        out = list(self.inbox)
        self.inbox.clear()
        return out

    def has_pending_commands(self) -> bool:
        return bool(self.inbox)

    def can_poll(self) -> bool:
        return True if self._can_poll_fn is None else bool(self._can_poll_fn())

    def can_admit(self, cmd: dict[str, Any], *, has_live_ar: bool) -> bool:
        return True if self._can_admit_fn is None else bool(self._can_admit_fn(cmd, has_live_ar))

    def is_heavy(self, cmd: dict[str, Any], *, has_live_ar: bool) -> bool:
        if self._is_heavy_fn is not None:
            return bool(self._is_heavy_fn(cmd, has_live_ar))
        return super().is_heavy(cmd, has_live_ar=has_live_ar)

    def admit(self, cmd: dict[str, Any], now_s: float, *, has_live_ar: bool) -> tuple[ArDecodeTask, Any]:
        if self._admit_sleep_s is not None:
            slp = float(self._admit_sleep_s())
            if slp > 0.0:
                time.sleep(slp)
        if self._admit_fn is not None:
            task, handle = self._admit_fn(cmd, now_s, has_live_ar)
            self.admitted_ids.append(str(cmd["cmd_id"]))
            self.admitted_records.append((str(cmd["cmd_id"]), float(now_s)))
            self.admitted_tasks.append(task)
            return task, handle
        cid = str(cmd["cmd_id"])
        self.admitted_ids.append(cid)
        self.admitted_records.append((cid, float(now_s)))
        task = ArDecodeTask(
            req_id=cid,
            kv_cache=None,
            curr_tokens=None,
            pos_ids=None,
            max_tokens=int(cmd.get("max_ar_tokens", 2)),
            end_token_id=None,
            tpot_slo_ms=self.tpot_slo_ms,
            arrival_time_s=now_s,
            last_step_time_s=now_s,
            dit_stall_charge_ms=float(cmd.get("preset_charge", 0.0)),
        )
        if self._default_finished:
            task.finished = True
        self.admitted_tasks.append(task)
        return task, cid

    def on_complete(self, task: ArDecodeTask, handle: Any) -> None:
        del task
        self.completed_ids.append(str(handle))

    def on_abort_handle(self, handle: Any, exc: BaseException | None) -> None:
        self.aborted_handles.append((handle, exc))

    def on_abort_cmd(self, cmd: dict[str, Any], exc: BaseException | None) -> None:
        self.aborted_cmds.append((str(cmd["cmd_id"]), exc))

    def on_oom_reclaim(self, active_tasks: list[ArDecodeTask]) -> int:
        if self._on_oom_reclaim_fn is None:
            return 0
        return int(self._on_oom_reclaim_fn(active_tasks))

    def should_defer_admit_oom(self, cmd: dict[str, Any], exc: BaseException) -> bool:
        if self._should_defer_oom_fn is None:
            return False
        return bool(self._should_defer_oom_fn(cmd, exc))


# ==================== 1. EDF Adaptive Chunking & Slack-Coalesced Microbatching ====================


def test_unified_preemptive_scheduler_edf_adaptive_chunking_and_slack_coalescing() -> None:
    pipe = _make_pure_python_stub_pipeline(num_layers=28)
    executed_steps: list[str] = []

    def _step_exec(task: ArDecodeTask) -> None:
        executed_steps.append(task.req_id)
        task.generated_token_ids.append(len(task.generated_token_ids) + 1)
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    sched = UnifiedPreemptiveScheduler(
        pipe,
        mode="layer_chunk",
        tpot_slo_ms=125.6,
        guard_ms=14.0,
        init_layer_ms=10.5,
        init_ar_step_ms=40.0,
        max_microbatch_cap=4,
        step_executor=_step_exec,
    )
    assert isinstance(sched, PreemptionController)

    # Adaptive chunk sizing backed live by C++ PreemptEdfController
    k_base = sched.compute_adaptive_chunk_layers()
    assert 1 <= k_base <= 28
    k_tight = sched.compute_adaptive_chunk_layers(tpot_slo_ms=60.0)
    k_loose = sched.compute_adaptive_chunk_layers(tpot_slo_ms=400.0)
    assert k_tight <= k_base <= k_loose

    # Property write-through updates C++ PreemptEdfController live.
    sched.ema_layer_ms = 5.0
    assert abs(sched.ema_layer_ms - 5.0) < 1e-6
    assert sched.compute_adaptive_chunk_layers() >= k_base
    sched.guard_ms = 10.0
    assert abs(sched.guard_ms - 10.0) < 1e-6

    # Slack coalescing: urgent task + near-deadline task coalesce in one microbatch, while
    # a far-future task with ample slack is deferred until due or drained.
    t0 = sched.begin_session_clock()
    urgent = ArDecodeTask(
        req_id="req_urgent",
        kv_cache=None,
        curr_tokens=None,
        pos_ids=None,
        max_tokens=2,
        end_token_id=None,
        tpot_slo_ms=10.0,
        arrival_time_s=t0 - 0.05,
        last_step_time_s=t0 - 0.05,
    )
    near_urgent = ArDecodeTask(
        req_id="req_near",
        kv_cache=None,
        curr_tokens=None,
        pos_ids=None,
        max_tokens=2,
        end_token_id=None,
        tpot_slo_ms=15.0,
        arrival_time_s=t0 - 0.01,
        last_step_time_s=t0 - 0.01,
    )
    slack_task = ArDecodeTask(
        req_id="req_slack",
        kv_cache=None,
        curr_tokens=None,
        pos_ids=None,
        max_tokens=1,
        end_token_id=None,
        tpot_slo_ms=5000.0,
        arrival_time_s=t0 + 10.0,
        last_step_time_s=t0 + 10.0,
    )
    sched.schedule_ar_arrival(0.0, urgent)
    sched.schedule_ar_arrival(0.0, near_urgent)
    sched.schedule_ar_arrival(0.0, slack_task)
    admitted = sched.admit_due_arrivals(t0 + 0.001)
    assert admitted == 3

    n_serviced = sched.service_due_ar_tasks(force_all_urgent=False)
    assert n_serviced == 2
    assert sched.batched_ar_yields >= 1
    assert sched.max_microbatch_size == 2
    assert "req_slack" not in executed_steps

    # Drain completes every remaining token across urgent, near_urgent, and slack_task.
    sched.drain_remaining_ar_tasks()
    assert urgent.finished and len(urgent.generated_token_ids) == 2
    assert near_urgent.finished and len(near_urgent.generated_token_ids) == 2
    assert slack_task.finished and len(slack_task.generated_token_ids) == 1
    assert len(sched.completed_ar_tasks) == 3


# ==================== 2. PreemptionSession Poll, Heavy Deferral, Drain & Abort ====================


def test_preemption_session_heavy_cmd_deferral_drain_and_oom_abort() -> None:
    fail_on_step = {"boom": False}

    def _step_exec(task: ArDecodeTask) -> None:
        if fail_on_step["boom"]:
            raise VmmOutOfMemoryError("injected preemption step OOM")
        task.generated_token_ids.append(1)
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    ctrl = PreemptionController(
        num_layers=8,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=100.0,
        guard_ms=10.0,
        init_layer_ms=8.0,
        init_ar_step_ms=20.0,
        ar_step_executor=_step_exec,
    )

    # Scenario A: lightweight text cmd admitted immediately; heavy image cmd deferred while AR active,
    # then admitted & completed during `drain()`.
    admitter_a = _FakeArTurnAdmitter(tpot_slo_ms=100.0)
    admitter_a.inbox.extend(
        [
            {"cmd_id": "cmd_text", "ctx_id": "c_text", "max_ar_tokens": 2},
            {"cmd_id": "cmd_heavy", "ctx_id": "c_img", "image_paths": ["photo.png"], "max_ar_tokens": 1},
        ]
    )

    with PreemptionSession(ctrl, admitter=admitter_a, policy=SessionPolicy()) as ps:
        t_now = ctrl.begin_session_clock()
        ctrl.admit_due_arrivals(t_now)
        assert admitter_a.admitted_ids == ["cmd_text"]
        assert ps.deferred_cmd_ids == ["cmd_heavy"]
        ps.drain(stop_polling_after=False)
        assert admitter_a.admitted_ids == ["cmd_text", "cmd_heavy"]
        assert admitter_a.completed_ids == ["cmd_text", "cmd_heavy"]

    assert ctrl.active_session is None
    assert ctrl.external_arrival_poll is None
    assert ctrl.on_task_complete is None

    # Scenario B: OOM during drain cleanly aborts both active and deferred commands!
    admitter_b = _FakeArTurnAdmitter(tpot_slo_ms=100.0)
    admitter_b.inbox.extend(
        [
            {"cmd_id": "cmd_oom_active", "ctx_id": "c1", "max_ar_tokens": 2},
            {"cmd_id": "cmd_oom_deferred", "ctx_id": "c2", "image_paths": ["img2.png"], "max_ar_tokens": 1},
        ]
    )
    fail_on_step["boom"] = True

    with PreemptionSession(ctrl, admitter=admitter_b, policy=SessionPolicy()):
        ctrl.admit_due_arrivals(ctrl.begin_session_clock())
        # Exiting triggers drain -> OOM -> abort_all for active & deferred commands!

    assert len(admitter_b.aborted_handles) == 1
    assert admitter_b.aborted_handles[0][0] == "cmd_oom_active"
    assert isinstance(admitter_b.aborted_handles[0][1], VmmOutOfMemoryError)
    assert [cid for cid, _ in admitter_b.aborted_cmds] == ["cmd_oom_deferred"]
    assert not ctrl.active_ar_tasks


# ==================== 3. BagelExecutionInterceptor Hooks, Cache Isolation & Packed `[B, D]` Equivalence ====================


def _build_packed_ar_transformer_stub(
    torch: Any, *, seed: int = 123, num_layers: int = 2, hidden: int = 16, num_heads: int = 4, num_kv_heads: int = 2
):
    """Deterministic CPU Transformer stub supporting `BagelExecutionInterceptor.forward_ar_step_batch` `[B, D]` GEMM."""
    torch.manual_seed(seed)
    head_dim = hidden // num_heads
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim

    class _StubCache:
        def __init__(self, n_layers: int) -> None:
            self.num_layers = n_layers
            self.key_cache: dict[int, Any] = {i: None for i in range(n_layers)}
            self.value_cache: dict[int, Any] = {i: None for i in range(n_layers)}

    class _RotaryEmb(torch.nn.Module):
        def forward(self, x: Any, pos_ids: Any) -> tuple[Any, Any]:
            angles = pos_ids.to(torch.float32).unsqueeze(-1) * torch.linspace(0.1, 1.0, head_dim).view(1, 1, -1)
            return torch.cos(angles), torch.sin(angles)

    class _TupleLinear(torch.nn.Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(in_f, out_f, bias=False)

        def forward(self, x: Any, *args: Any, **kwargs: Any) -> tuple[Any, None]:
            return self.lin(x), None

    class _StubAttn(torch.nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.num_heads = num_heads
            self.num_kv_heads = num_kv_heads
            self.head_dim = head_dim
            self.q_size = q_size
            self.kv_size = kv_size
            self.hidden_size = hidden
            self.qkv_proj = _TupleLinear(hidden, q_size + 2 * kv_size)
            self.o_proj = _TupleLinear(q_size, hidden)
            self.q_norm = torch.nn.LayerNorm(head_dim)
            self.k_norm = torch.nn.LayerNorm(head_dim)

        def rotary_op(self, x: Any, cos_h: Any, sin_h: Any) -> Any:
            x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
            c = cos_h.unsqueeze(0).unsqueeze(2)
            s = sin_h.unsqueeze(0).unsqueeze(2)
            return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)

        def _forward_und(self, packed_query_sequence, packed_query_position_embeddings, past_key_values, is_causal, update_past_key_values=True):
            return packed_query_sequence, past_key_values

        def _forward_gen(self, packed_query_sequence, query_lens, packed_query_position_embeddings, past_key_values, packed_vae_token_indexes, packed_text_indexes, update_past_key_values=False):
            return packed_query_sequence, past_key_values

    class _StubDecoderLayer(torch.nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.input_layernorm = torch.nn.LayerNorm(hidden)
            self.self_attn = _StubAttn(layer_idx)
            self.post_attention_layernorm = torch.nn.LayerNorm(hidden)
            self.mlp = torch.nn.Sequential(
                torch.nn.Linear(hidden, hidden, bias=False), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden, bias=False)
            )

    class _StubLMModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(64, hidden)
            self.rotary_emb = _RotaryEmb()
            self.layers = torch.nn.ModuleList([_StubDecoderLayer(i) for i in range(num_layers)])
            self.norm = torch.nn.LayerNorm(hidden)

        def forward(self, **kwargs: Any) -> Any:
            return kwargs

    lm_model = _StubLMModel()
    lm_outer = SimpleNamespace(model=lm_model, lm_head=torch.nn.Linear(hidden, 64, bias=False))
    bagel = SimpleNamespace(language_model=lm_outer, forward=lambda *a, **kw: None)
    pipe = SimpleNamespace(device=torch.device("cpu"), bagel=bagel)
    return pipe, _StubCache


def test_bagel_interceptor_hooks_workspace_isolation_and_packed_ar_equivalence() -> None:
    torch = pytest.importorskip("torch")

    pipe_a, cache_cls = _build_packed_ar_transformer_stub(torch, seed=101)
    pipe_b, _ = _build_packed_ar_transformer_stub(torch, seed=202)

    orig_lm_fwd_a = pipe_a.bagel.language_model.model.forward
    orig_und_a0 = pipe_a.bagel.language_model.model.layers[0].self_attn._forward_und
    orig_gen_a0 = pipe_a.bagel.language_model.model.layers[0].self_attn._forward_gen

    ic_a = BagelExecutionInterceptor.for_pipeline(pipe_a)
    ic_b = BagelExecutionInterceptor.for_pipeline(pipe_b)
    assert ic_a is not ic_b

    ic_a.install()
    ic_a.enable_shared_prefix_cfg(min_shared_tokens=16, allow_cascade_split=False)
    assert ic_a.cfg_enabled is True
    assert ic_a.cfg_allow_cascade_split is False
    with ic_a.shared_prefix_cfg_scope(allow_cascade_split=True):
        assert ic_a.cfg_allow_cascade_split is True
    assert ic_a.cfg_allow_cascade_split is False

    cache_0_solo = cache_cls(2)
    cache_1_solo = cache_cls(2)
    for lidx in range(2):
        torch.manual_seed(10 + lidx)
        cache_0_solo.key_cache[lidx] = torch.randn((3, 2, 4), dtype=torch.float32)
        cache_0_solo.value_cache[lidx] = torch.randn((3, 2, 4), dtype=torch.float32)
        cache_1_solo.key_cache[lidx] = torch.randn((5, 2, 4), dtype=torch.float32)
        cache_1_solo.value_cache[lidx] = torch.randn((5, 2, 4), dtype=torch.float32)

    cache_0_batch = deepcopy(cache_0_solo)
    cache_1_batch = deepcopy(cache_1_solo)

    tok0 = torch.tensor([7], dtype=torch.long)
    pos0 = torch.tensor([3], dtype=torch.long)
    tok1 = torch.tensor([19], dtype=torch.long)
    pos1 = torch.tensor([5], dtype=torch.long)

    ic_a.reset_ar_telemetry()
    with torch.inference_mode():
        logits_0_solo, _ = ic_a.forward_ar_step_batch([tok0], [pos0], [cache_0_solo], return_logits=True)
        logits_1_solo, _ = ic_a.forward_ar_step_batch([tok1], [pos1], [cache_1_solo], return_logits=True)
        logits_batched, _ = ic_a.forward_ar_step_batch(
            [tok0, tok1], [pos0, pos1], [cache_0_batch, cache_1_batch], return_logits=True
        )

    assert torch.allclose(logits_batched[0], logits_0_solo[0], atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits_batched[1], logits_1_solo[0], atol=1e-5, rtol=1e-5)
    for lidx in range(2):
        assert torch.allclose(cache_0_batch.key_cache[lidx], cache_0_solo.key_cache[lidx], atol=1e-5)
        assert torch.allclose(cache_1_batch.value_cache[lidx], cache_1_solo.value_cache[lidx], atol=1e-5)
    assert ic_a.max_ar_batch_width_seen == 2
    assert ic_a.ar_batched_tokens_total == 4

    ic_b.install()
    ic_a.clear_workspace_caches()
    ic_a.uninstall()
    assert pipe_a.bagel.language_model.model.forward == orig_lm_fwd_a
    assert pipe_a.bagel.language_model.model.layers[0].self_attn._forward_und == orig_und_a0
    assert pipe_a.bagel.language_model.model.layers[0].self_attn._forward_gen == orig_gen_a0

    with torch.inference_mode():
        logits_b, _ = ic_b.forward_ar_step_batch([tok0], [pos0], [cache_cls(2)], return_logits=True)
    assert tuple(logits_b.shape) == (1, 64)
    ic_b.uninstall()


def test_preemption_session_per_item_oom_isolation_and_tpot_slack_deferral() -> None:
    def _step_exec(task: ArDecodeTask) -> None:
        task.generated_token_ids.append(1)
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    ctrl = PreemptionController(
        num_layers=8,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=100.0,
        guard_ms=20.0,
        init_layer_ms=10.0,
        init_ar_step_ms=40.0,
        ar_step_executor=_step_exec,
    )

    # 1. Per-item OOM isolation: cmd_bad raises VmmOutOfMemoryError during admit -> cleanly aborted via
    # `on_abort_cmd` while sibling `cmd_good` is STILL admitted & completed (zero orphaned TimeoutError!).
    def _admit_oom_bad(cmd: dict[str, Any], now_s: float, _live: bool) -> tuple[ArDecodeTask, str]:
        if cmd["cmd_id"] == "cmd_bad":
            raise VmmOutOfMemoryError("admit OOM")
        t = ArDecodeTask(
            req_id=str(cmd["cmd_id"]),
            kv_cache=None,
            curr_tokens=None,
            pos_ids=None,
            max_tokens=int(cmd["max_ar_tokens"]),
            end_token_id=None,
            tpot_slo_ms=100.0,
            arrival_time_s=now_s,
            last_step_time_s=now_s,
        )
        return t, str(cmd["cmd_id"])

    admitter1 = _FakeArTurnAdmitter(tpot_slo_ms=100.0, admit_fn=_admit_oom_bad, on_oom_reclaim_fn=lambda _tasks: 0)
    admitter1.inbox.extend(
        [
            {"cmd_id": "cmd_bad", "ctx_id": "c_bad", "max_ar_tokens": 1},
            {"cmd_id": "cmd_good", "ctx_id": "c_good", "max_ar_tokens": 1},
        ]
    )

    with PreemptionSession(ctrl, admitter=admitter1, policy=SessionPolicy()) as ps:
        t0 = ctrl.begin_session_clock()
        ctrl.admit_due_arrivals(t0)
        assert len(admitter1.aborted_cmds) == 1
        assert admitter1.aborted_cmds[0][0] == "cmd_bad"
        assert isinstance(admitter1.aborted_cmds[0][1], VmmOutOfMemoryError)
        ps.drain(stop_polling_after=False)
        assert admitter1.completed_ids == ["cmd_good"]

    # 2. TPOT-protective deferral: if an active AR task has tight slack (< 60ms), a newly arriving
    # lightweight command is deferred by 1 yield rather than stalling the active task's TPOT deadline.
    admitter2 = _FakeArTurnAdmitter(tpot_slo_ms=100.0)
    with PreemptionSession(ctrl, admitter=admitter2, policy=SessionPolicy()) as ps2:
        t0 = ctrl.begin_session_clock()
        admitter2.inbox.append({"cmd_id": "cmd_first", "ctx_id": "c1", "max_ar_tokens": 2})
        ctrl.admit_due_arrivals(t0)
        assert admitter2.admitted_ids == ["cmd_first"]
        # Advance 70 ms so active task has only 30 ms slack remaining -> cmd_second MUST defer!
        admitter2.inbox.append({"cmd_id": "cmd_second", "ctx_id": "c2", "max_ar_tokens": 1})
        ctrl.admit_due_arrivals(t0 + 0.070)
        assert admitter2.admitted_ids == ["cmd_first"]
        # After servicing the yield (resetting slack), cmd_second is admitted & completed cleanly.
        ps2.drain(stop_polling_after=True)
        assert admitter2.admitted_ids == ["cmd_first", "cmd_second"]
        assert set(admitter2.completed_ids) == {"cmd_first", "cmd_second"}


def test_layer_chunk_non_poisoned_ema_and_bounded_post_admit_recheck() -> None:
    """Verify skipped-sync DiT step boundaries do not corrupt `ema_layer_ms`, and a newly admitted
    tight-deadline AR task triggers at most one immediate post-admit yield before resuming DiT."""
    served_steps: list[str] = []

    def _step_exec(task: ArDecodeTask) -> None:
        served_steps.append(task.req_id)
        task.generated_token_ids.append(1)
        task.last_step_time_s = time.perf_counter()
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    ctrl = PreemptionController(
        num_layers=4,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=100.0,
        guard_ms=26.0,
        init_layer_ms=10.5,
        init_ar_step_ms=50.0,
        ar_step_executor=_step_exec,
    )
    ctrl._layer_calibrated = True
    t0 = ctrl.begin_session_clock()
    ctrl.step_times_ms.extend([100.0, 100.0])
    ctrl._last_sync_is_true_sync = False
    ctrl._layers_since_sync = 2
    ctrl._last_sync_s = t0 - 5.0  # Stale 5s timestamp must NOT poison EMA when `_last_sync_is_true_sync=False`!
    ema_before = ctrl.ema_layer_ms
    ctrl.on_dit_step_complete(t0, 0.0)
    assert abs(ctrl.ema_layer_ms - ema_before) < 1e-6

    # Bounded 1x post-admit immediate re-check: T1 is served during yield, and during T1's service
    # T2 arrives already past deadline -> T2 must be served immediately once before resuming DiT!
    t2_injected = {"done": False}

    class _InjectT2Admitter(BaseArTurnAdmitter):
        def poll_commands(self) -> list[dict[str, Any]]:
            if served_steps and not t2_injected["done"]:
                t2_injected["done"] = True
                return [{"cmd_id": "t2", "ctx_id": "c_t2", "max_ar_tokens": 2}]
            return []

        def admit(self, cmd: dict[str, Any], now_s: float, *, has_live_ar: bool) -> tuple[ArDecodeTask, str]:
            del has_live_ar
            t = ArDecodeTask(
                req_id=str(cmd["cmd_id"]),
                kv_cache=None,
                curr_tokens=None,
                pos_ids=None,
                max_tokens=2,
                end_token_id=None,
                tpot_slo_ms=100.0,
                arrival_time_s=now_s - 0.15,
                last_step_time_s=now_s - 0.15,
            )
            return t, str(cmd["cmd_id"])

    with PreemptionSession(
        ctrl,
        admitter=_InjectT2Admitter(),
        policy=SessionPolicy(preserve_layer_calibration=True),
    ):
        t_now = ctrl.begin_session_clock()
        t1 = ArDecodeTask(
            req_id="t1",
            kv_cache=None,
            curr_tokens=None,
            pos_ids=None,
            max_tokens=1,
            end_token_id=None,
            tpot_slo_ms=100.0,
            arrival_time_s=t_now - 0.15,
            last_step_time_s=t_now - 0.15,
        )
        ctrl.active_ar_tasks.append(t1)
        ctrl.on_gen_layer_complete(0, 4, t_now)
        assert served_steps == ["t1", "t2"]
        assert len(ctrl.active_ar_tasks) == 1 and ctrl.active_ar_tasks[0].req_id == "t2"
        ctrl.active_ar_tasks.clear()


def test_preemption_session_single_light_admit_and_heavy_starvation_barrier() -> None:
    """Verify at most 1 light AR admits per yield when active, and aged heavy AR blocks new light bypasses."""
    ctrl = PreemptionController(
        num_layers=4,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=100.0,
        guard_ms=20.0,
        init_layer_ms=10.0,
        init_ar_step_ms=30.0,
    )
    admitter = _FakeArTurnAdmitter(tpot_slo_ms=100.0)

    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy()) as ps:
        t0 = ctrl.begin_session_clock()
        active0 = ArDecodeTask(
            req_id="a0",
            kv_cache=None,
            curr_tokens=None,
            pos_ids=None,
            max_tokens=2,
            end_token_id=None,
            tpot_slo_ms=100.0,
            arrival_time_s=t0,
            last_step_time_s=t0,
        )
        ctrl.active_ar_tasks.append(active0)

        heavy_cmd = {"cmd_id": "h1", "image_paths": ["x.png"], "max_ar_tokens": 1}
        admitter.inbox.extend(
            [
                {"cmd_id": "l1", "max_ar_tokens": 1},
                {"cmd_id": "l2", "max_ar_tokens": 1},
                heavy_cmd,
            ]
        )
        ctrl.admit_due_arrivals(t0)
        assert admitter.admitted_ids == ["l1"]
        assert ps.deferred_cmd_ids == ["l2", "h1"]
        assert "_heavy_defer_since_s" not in heavy_cmd
        assert ps.deferred_since_s("h1") == pytest.approx(t0)

        # Once `h1` has waited >= 400 ms, new/deferred light arrivals MUST NOT bypass `h1` while active AR runs!
        ctrl.admit_due_arrivals(t0 + 0.50)
        assert admitter.admitted_ids == ["l1"]
        assert ps.deferred_cmd_ids == ["l2", "h1"]

        # Once active tasks finish, `h1` admits cleanly instead of starving behind infinite light arrivals.
        ctrl.active_ar_tasks.clear()
        ctrl.admit_due_arrivals(t0 + 0.51)
        assert "h1" in admitter.admitted_ids
        ctrl.active_ar_tasks.clear()
        ps.abort_all()


def test_module4_mixed_trials_aggregation_and_per_trial_parity_gate() -> None:
    """Mixed B=1 + staggered-B=2 trials must pass per-trial parity without hiding real B=1 mismatches."""
    from morphserve.bench.validate_module4_preemption import (
        _aggregate_mixed_trials,
        _trial_ar_exact_or_staggered_parity,
    )

    def _mk_trial(
        *,
        oh: float,
        staggered: bool = False,
        ar1_exact: bool = True,
        ar2_exact: bool = True,
        ar1_pre: bool = True,
        match_pct: float = 100.0,
    ) -> dict[str, Any]:
        return {
            "policy": "morphserve_layer_chunk_30x",
            "mode": "layer_chunk",
            "tpot_slo_ms": 151.3,
            "adaptive_chunk_layers": 25,
            "yield_count": 35 if staggered else 40,
            "batched_ar_yields": 5 if staggered else 0,
            "max_microbatch_size": 2 if staggered else 1,
            "ar_steps_executed": 40,
            "ar_ttft_max_ms": 139.0,
            "ar_tpot_p50_ms": 139.8,
            "ar_tpot_p95_ms": 150.5,
            "ar_tpot_p99_ms": 151.0,
            "ar_tpot_max_ms": 152.0,
            "tpot_slo_attainment_pct": 95.0,
            "dit_wall_ms": 6870.0,
            "total_wall_ms": 6870.2,
            "ar_compute_ms": 2000.0,
            "switching_overhead_ms": -80.0,
            "switching_overhead_pct": oh,
            "dit_bit_exact": True,
            "ar1_bit_exact": ar1_exact,
            "ar2_bit_exact": ar2_exact,
            "ar1_greedy_token_match_pct": match_pct,
            "ar2_greedy_token_match_pct": 100.0,
            "greedy_token_match_pct": (match_pct + 100.0) / 2.0,
            "staggered_b2": staggered,
            "ar1_pre_b2_exact": ar1_pre,
            "ar2_b2_prefix_exact": True,
        }

    mixed_ok = [
        _mk_trial(oh=-1.63, staggered=True, ar1_exact=False, match_pct=95.0),
        _mk_trial(oh=-1.79),
        _mk_trial(oh=-1.82),
        _mk_trial(oh=-1.69),
        _mk_trial(oh=-1.79),
    ]
    agg_ok = _aggregate_mixed_trials(mixed_ok, num_trials=5)
    assert agg_ok["dit_bit_exact"] is True
    assert agg_ok["ar1_bit_exact"] is False
    assert agg_ok["staggered_b2"] is True
    assert agg_ok["max_microbatch_size"] == 2
    assert agg_ok["ar1_greedy_token_match_pct"] == 95.0
    assert agg_ok["ar_parity_all_trials_ok"] is True

    mixed_bad = [
        _mk_trial(oh=-1.63, staggered=True, ar1_exact=False, match_pct=95.0),
        _mk_trial(oh=-1.79, staggered=False, ar1_exact=False, match_pct=90.0),
        _mk_trial(oh=-1.82),
    ]
    agg_bad = _aggregate_mixed_trials(mixed_bad, num_trials=3)
    assert agg_bad["ar_parity_all_trials_ok"] is False
    assert _trial_ar_exact_or_staggered_parity(mixed_bad[1]) is False


def test_preemption_session_dit_slo_guard_defers_infeasible_ar_to_post_dit() -> None:
    """Verify `can_admit` protects intact DiT turns by rejecting infeasible AR commands into `rejected_cmds`
    (leaving them un-acked for WorkerRuntime post-DiT drain) without aborting them."""
    ctrl = PreemptionController(num_layers=8, device="cpu", mode="layer_chunk")
    assert abs(ctrl.tpot_slo_ms - 101.4) < 1e-6
    assert abs(ctrl.guard_ms - 12.0) < 1e-6

    admitter = _FakeArTurnAdmitter(
        tpot_slo_ms=101.4,
        can_admit_fn=lambda cmd, _live: int(cmd.get("max_ar_tokens", 0)) <= 32,
        default_finished=True,
    )
    admitter.inbox.extend(
        [
            {"cmd_id": "ar_short", "ctx_id": "c1", "max_ar_tokens": 8},
            {"cmd_id": "ar_long", "ctx_id": "c2", "max_ar_tokens": 128},
        ]
    )

    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy()) as ps:
        ctrl.admit_due_arrivals(ctrl.begin_session_clock())
        assert admitter.admitted_ids == ["ar_short"]
        assert [c["cmd_id"] for c in ps.rejected_cmds] == ["ar_long"]
    assert admitter.aborted_cmds == []


def test_cfg_interval_branch_split_prevents_nocfg_ema_pollution_and_tracks_batch_width() -> None:
    """Verify non-CFG tail steps (`num_branches=1` after CFG `num_branches=3`) never decay CFG `ema_layer_ms`,
    keep Eq. (3) `k` intact, reset pacing across branch transitions, and record `ArDecodeTask.max_batch_width`."""
    served: list[str] = []

    def _step_exec(task: ArDecodeTask) -> None:
        served.append(task.req_id)
        task.generated_token_ids.append(42)
        task.last_step_time_s = time.perf_counter()
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    ctrl = PreemptionController(
        num_layers=28,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=101.0,
        guard_ms=12.0,
        init_layer_ms=10.5,
        init_ar_step_ms=50.0,
        ar_step_executor=_step_exec,
    )
    ctrl._layer_calibrated = True
    ctrl.begin_session_clock()
    for _ in range(12):
        ctrl._record_layer_obs(10.5, num_branches=3)
    k_cfg_before = ctrl.compute_adaptive_chunk_layers(101.0)
    ema_cfg_before = ctrl.ema_layer_ms
    assert k_cfg_before == 3  # floor((101 - 50 - 12) / 10.5) = floor(39 / 10.5) = 3

    ctrl._last_num_branches = 3
    ctrl._layers_since_sync = 5
    ctrl._last_sync_is_true_sync = True
    ctrl.on_gen_layer_complete(0, 28, time.perf_counter(), num_branches=1)
    assert ctrl._last_sync_is_true_sync is False
    for _ in range(20):
        ctrl._record_layer_obs(3.5, num_branches=1)
    assert abs(ctrl.ema_layer_ms - ema_cfg_before) < 1e-6
    assert ctrl.compute_adaptive_chunk_layers(101.0) == k_cfg_before == 3
    assert ctrl.ema_layer_ms_nocfg is not None and abs(ctrl.ema_layer_ms_nocfg - 3.5) < 0.2
    assert abs(ctrl._active_layer_ema_ms(1) - 3.5) < 0.2
    assert abs(ctrl._active_layer_ema_ms(3) - 10.5) < 0.2

    now_s = time.perf_counter()
    ta = ArDecodeTask("a", None, None, None, max_tokens=2, end_token_id=None, tpot_slo_ms=100.0, arrival_time_s=now_s)
    tb = ArDecodeTask("b", None, None, None, max_tokens=1, end_token_id=None, tpot_slo_ms=100.0, arrival_time_s=now_s)
    ctrl._run_ar_microbatch([ta, tb])
    assert ta.max_batch_width == 2
    assert tb.max_batch_width == 2
    assert ctrl.ar_batch_width_step_counts.get(2) == 1
    ctrl._run_ar_microbatch([ta])
    assert ta.max_batch_width == 2
    assert ctrl.ar_batch_width_step_counts.get(1) == 1


def test_preemption_session_should_defer_admit_oom_defers_to_rejected_cmds_with_bound() -> None:
    """Verify `ArTurnAdmitter.should_defer_admit_oom` defers un-admitted VMM OOM commands cleanly to
    `rejected_cmds` without aborting them or sibling commands, and aborts once the deferral bound is reached."""
    from morphserve._core import VmmOutOfMemoryError

    ctrl = PreemptionController(num_layers=8, device="cpu", mode="layer_chunk")

    def _admit(cmd: dict[str, Any], now_s: float, _live: bool) -> tuple[ArDecodeTask, str]:
        if cmd["cmd_id"] in ("ar_defer", "ar_capped"):
            raise VmmOutOfMemoryError("TriPool physical pool reached max_pool_bytes cap for KV page")
        t = ArDecodeTask(
            req_id=str(cmd["cmd_id"]),
            kv_cache=None,
            curr_tokens=None,
            pos_ids=None,
            max_tokens=1,
            end_token_id=None,
            tpot_slo_ms=100.0,
            arrival_time_s=now_s,
            last_step_time_s=now_s,
        )
        t.finished = True
        return t, str(cmd["cmd_id"])

    def _should_defer(cmd: dict[str, Any], exc: BaseException) -> bool:
        cnt = int(cmd.get("_preempt_oom_defer_count", 0))
        if isinstance(exc, VmmOutOfMemoryError) and cnt < 2:
            cmd["_preempt_oom_defer_count"] = cnt + 1
            return True
        return False

    admitter = _FakeArTurnAdmitter(
        tpot_slo_ms=100.0,
        admit_fn=_admit,
        on_oom_reclaim_fn=lambda _tasks: 0,
        should_defer_oom_fn=_should_defer,
    )
    admitter.inbox.extend(
        [
            {"cmd_id": "ar_defer", "ctx_id": "c1", "max_ar_tokens": 1},
            {"cmd_id": "ar_capped", "ctx_id": "c2", "max_ar_tokens": 1, "_preempt_oom_defer_count": 2},
            {"cmd_id": "ar_ok", "ctx_id": "c3", "max_ar_tokens": 1},
        ]
    )

    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy()) as ps:
        ctrl.admit_due_arrivals(ctrl.begin_session_clock())
        assert [c["cmd_id"] for c in ps.rejected_cmds] == ["ar_defer"]
        assert ps.rejected_cmds[0]["_preempt_oom_defer_count"] == 1
        assert [cid for cid, _ in admitter.aborted_cmds] == ["ar_capped"]
        ps.drain(stop_polling_after=True)
    assert admitter.completed_ids == ["ar_ok"]


def test_preemption_session_strict_drain_gates_deferred_and_worker_separates_serial_late_cmds() -> None:
    """Verify:
    (1) `SessionPolicy(enforce_admit_gate_on_drain=True)` never polls brand-new heavy AR commands during `drain()`
        and enforces `can_admit` on queued deferred cmds (routing infeasible ones to `rejected_cmds` without aborting), and
    (2) Real `WorkerRuntime._drain_late_preempt_cmds()` runs deferred serial multimodal commands one-by-one
        while still batching pure-text AR commands together."""
    from morphserve.engine.worker_runtime import WorkerRuntime

    ctrl = PreemptionController(num_layers=8, device="cpu", mode="layer_chunk")

    admitter = _FakeArTurnAdmitter(
        tpot_slo_ms=100.0,
        can_poll_fn=lambda: True,
        can_admit_fn=lambda cmd, _live: not bool(cmd.get("image_paths")),
        default_finished=True,
    )
    admitter.inbox.append({"cmd_id": "ar_late_not_polled", "ctx_id": "c_late", "image_paths": ["x.png"]})

    with PreemptionSession(
        ctrl,
        admitter=admitter,
        policy=SessionPolicy(enforce_admit_gate_on_drain=True),
    ) as ps:
        ps._deferred_cmds.append({"cmd_id": "ar_deferred_heavy", "ctx_id": "c_def", "image_paths": ["y.png"]})
        ps._deferred_cmds.append({"cmd_id": "ar_deferred_light", "ctx_id": "c_lit"})
        ps.drain(stop_polling_after=True)
        assert [c["cmd_id"] for c in ps.rejected_cmds] == ["ar_deferred_heavy"]
    assert admitter.admitted_ids == ["ar_deferred_light"]
    assert admitter.aborted_cmds == []
    assert [c["cmd_id"] for c in admitter.inbox] == ["ar_late_not_polled"]

    # Real `WorkerRuntime(...)` construction (no `WorkerRuntime.__new__` bypass!).
    executed_batches: list[list[str]] = []

    class _StubAdapter:
        def decode_ar_batch(self, cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
            executed_batches.append([str(c["cmd_id"]) for c in cmds])
            return [{"tokens": 1, "ttft_ms": 5.0} for _ in cmds]

        def resident_alpha(self) -> float:
            return 1.0

        def reported_kv_free_bytes(self) -> int:
            return 0

        def available_kv_bytes(self, *, for_dit: bool = False) -> int:
            del for_dit
            return 0

        def release_context(self, ctx_id: str) -> None:
            del ctx_id

    acks: list[dict[str, Any]] = []
    wr = WorkerRuntime(
        rank=0,
        policy=None,
        adapter=_StubAdapter(),  # type: ignore[arg-type]
        peer_mesh=None,
        ack_sink=acks.append,
    )

    wr.ar_preempt_q.put({"cmd_id": "t1", "ctx_id": "c1", "prompt": "a"})
    wr.ar_preempt_q.put({"cmd_id": "t2", "ctx_id": "c2", "prompt": "b"})
    wr.ar_preempt_q.put({"cmd_id": "img1", "ctx_id": "c3", "prompt": "c", "image_paths": ["a.png"]})
    wr.ar_preempt_q.put({"cmd_id": "img2", "ctx_id": "c4", "prompt": "d", "use_prev_image": True})
    wr.ar_preempt_q.put({"cmd_id": "t3", "ctx_id": "c5", "prompt": "e"})

    assert wr._drain_late_preempt_cmds() is True
    assert executed_batches == [["t1", "t2"], ["img1"], ["img2"], ["t3"]]
    assert [a["cmd_id"] for a in acks] == ["t1", "t2", "img1", "img2", "t3"]
    assert all(a["status"] == "ok" and a["preempted_mid_dit"] is False for a in acks)


def test_step_preemptive_whole_turn_drains_ar_at_dit_step_boundary() -> None:
    """Verify `step_preemptive_whole_turn` drains waiting AR turn(s) to completion at a DiT step boundary
    instead of advancing only 1 token per DiT step."""
    executed: list[tuple[str, int]] = []
    completed: list[str] = []

    def _step_exec(task: ArDecodeTask) -> None:
        tok = len(task.generated_token_ids) + 1
        task.generated_token_ids.append(tok)
        executed.append((task.req_id, tok))
        if len(task.generated_token_ids) >= task.max_tokens:
            task.finished = True

    ctrl = PreemptionController(
        num_layers=28,
        device="cpu",
        mode="step_preemptive_whole_turn",
        tpot_slo_ms=101.4,
        ar_step_executor=_step_exec,
    )
    ctrl.on_task_complete = lambda t: completed.append(t.req_id)
    t0 = ctrl.begin_session_clock()
    t_ar = ArDecodeTask(
        req_id="ar_whole_1",
        kv_cache=None,
        curr_tokens=None,
        pos_ids=None,
        max_tokens=4,
        end_token_id=None,
        tpot_slo_ms=101.4,
        arrival_time_s=t0,
        last_step_time_s=t0,
    )
    t_ar2 = ArDecodeTask(
        req_id="ar_whole_2",
        kv_cache=None,
        curr_tokens=None,
        pos_ids=None,
        max_tokens=3,
        end_token_id=None,
        tpot_slo_ms=101.4,
        arrival_time_s=t0,
        last_step_time_s=t0,
    )
    ctrl.schedule_ar_arrival(0.0, t_ar)
    ctrl.schedule_ar_arrival(0.0, t_ar2)
    ctrl.on_dit_step_complete(step_start_s=t0, ar_compute_before_ms=0.0)
    assert set(completed) == {"ar_whole_1", "ar_whole_2"}
    assert len(executed) == 7
    assert ctrl.yield_count == 1
    assert not ctrl.active_ar_tasks


def test_adapter_pt_free_bytes_handles_none_int_and_absent() -> None:
    """Regression: unconstrained 40 GB adapters return `None` from `reported_pt_free_bytes()`."""
    from morphserve.engine.worker_proc import _adapter_pt_free_bytes

    class _NonePtAdapter:
        def reported_pt_free_bytes(self) -> int | None:
            return None

    class _QuotaPtAdapter:
        def __init__(self, value: int) -> None:
            self._value = value

        def reported_pt_free_bytes(self) -> int | None:
            return self._value

    class _AbsentPtAdapter:
        pass

    class _NonCallablePtAdapter:
        reported_pt_free_bytes = 12345

    assert _adapter_pt_free_bytes(_NonePtAdapter()) is None
    assert _adapter_pt_free_bytes(_QuotaPtAdapter(35 * 1024 * 1024 * 1024)) == 35 * 1024 * 1024 * 1024
    assert _adapter_pt_free_bytes(_QuotaPtAdapter(0)) == 0
    assert _adapter_pt_free_bytes(_QuotaPtAdapter(-512)) == 0
    assert _adapter_pt_free_bytes(_AbsentPtAdapter()) is None
    assert _adapter_pt_free_bytes(_NonCallablePtAdapter()) is None


def test_local_node_worker_host_prepare_handles_none_pt_free_bytes(tmp_path: Any) -> None:
    """Verify `LocalNodeWorkerHost.prepare_until_mesh` succeeds when `reported_pt_free_bytes()` returns `None`."""
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.engine.worker_proc import LocalNodeWorkerHost
    from morphserve.models import SyntheticCPTGAdapter

    class _AdapterWithOptionalPtFree(SyntheticCPTGAdapter):
        def __init__(self, rank: int, policy: EnginePolicyConfig, pt_free: int | None) -> None:
            super().__init__(rank=rank, policy=policy)
            self._pt_free = pt_free

        def reported_pt_free_bytes(self) -> int | None:
            return self._pt_free

    pol = EnginePolicyConfig.from_preset("morphserve", num_gpus=2, model_family="synthetic")
    expected_quota_bytes = 4 * 1024 * 1024 * 1024
    acks: list[dict[str, Any]] = []
    host = LocalNodeWorkerHost(
        node_rank=0,
        gpus_per_node=2,
        policy=pol,
        model_dir=tmp_path,
        bench_root=tmp_path,
        backend="inproc_mem",
        on_ack=acks.append,
        adapter_factory=lambda r, p: _AdapterWithOptionalPtFree(
            r, p, None if r == 0 else expected_quota_bytes
        ),
    )
    host.prepare_until_mesh()
    ready = host.finalize_mesh_and_start()
    try:
        assert ready["workers"]["0"]["pt_free_bytes"] is None
        assert ready["workers"]["1"]["pt_free_bytes"] == expected_quota_bytes
    finally:
        host.shutdown()


def test_ar_decode_task_dit_stall_charge_tracks_prefill_and_amortized_batch_steps() -> None:
    """Fix 1: Verify `ArDecodeTask.dit_stall_charge_ms` tracks prefill + per-step amortized `batch_ms / W`."""
    ctrl = PreemptionController(num_layers=8, device="cpu", mode="layer_chunk")

    t1 = ArDecodeTask(
        req_id="r1", kv_cache=None, curr_tokens=None, pos_ids=None,
        max_tokens=4, end_token_id=None, tpot_slo_ms=101.4, dit_stall_charge_ms=25.0,
    )
    t2 = ArDecodeTask(
        req_id="r2", kv_cache=None, curr_tokens=None, pos_ids=None,
        max_tokens=4, end_token_id=None, tpot_slo_ms=101.4, dit_stall_charge_ms=10.0,
    )

    ctrl._record_ar_batch_stats([t1], 50.0)
    assert t1.dit_stall_charge_ms == pytest.approx(75.0)

    ctrl._record_ar_batch_stats([t1, t2], 54.0)
    assert t1.dit_stall_charge_ms == pytest.approx(102.0)
    assert t2.dit_stall_charge_ms == pytest.approx(37.0)

    class _FakeCudaEv:
        def __init__(self, elapsed_ms: float) -> None:
            self._elapsed_ms = elapsed_ms

        def elapsed_time(self, _other: Any) -> float:
            return self._elapsed_ms

    t_gpu = ArDecodeTask(
        req_id="rgpu", kv_cache=None, curr_tokens=None, pos_ids=None,
        max_tokens=2, end_token_id=None, tpot_slo_ms=101.4,
        dit_stall_charge_ms=15.0,
        _prefill_cuda_events=(_FakeCudaEv(60.0), object(), 15.0),
    )
    ctrl._record_ar_batch_stats([t_gpu], 50.0)
    assert t_gpu.resolved_dit_stall_charge_ms() == pytest.approx(110.0)
    assert t_gpu.resolved_dit_stall_charge_ms() == pytest.approx(110.0)
    assert t_gpu._prefill_cuda_events is None

    admitter = _FakeArTurnAdmitter(
        tpot_slo_ms=101.4,
        default_finished=True,
        admit_sleep_s=lambda: 0.005,
    )
    admitter.inbox.extend(
        [
            {"cmd_id": "auto_prefill", "preset_charge": 0.0, "max_ar_tokens": 1},
            {"cmd_id": "explicit_prefill", "preset_charge": 42.5, "max_ar_tokens": 1},
        ]
    )
    ctrl2 = PreemptionController(num_layers=8, device="cpu", mode="layer_chunk")
    with PreemptionSession(ctrl2, admitter=admitter, policy=SessionPolicy()):
        ctrl2.admit_due_arrivals(ctrl2.begin_session_clock())
    by_id = {t.req_id: t for t in admitter.admitted_tasks}
    assert by_id["auto_prefill"].dit_stall_charge_ms >= 3.0
    assert by_id["explicit_prefill"].dit_stall_charge_ms == pytest.approx(42.5)

    class _QueryCudaEv:
        def __init__(self, ready: bool, elapsed_ms: float) -> None:
            self._ready = ready
            self._elapsed_ms = elapsed_ms
            self.synced = False

        def query(self) -> bool:
            return self._ready

        def synchronize(self) -> None:
            self.synced = True
            self._ready = True

        def elapsed_time(self, other: Any) -> float:
            if not other._ready:
                raise RuntimeError("CUDA error: device not ready")
            return self._elapsed_ms

    ev_pending_0, ev_pending_1 = _QueryCudaEv(True, 120.0), _QueryCudaEv(False, 0.0)
    t_pend = ArDecodeTask(
        req_id="rpend", kv_cache=None, curr_tokens=None, pos_ids=None,
        max_tokens=1, end_token_id=None, tpot_slo_ms=101.4,
        dit_stall_charge_ms=10.0,
        _prefill_cuda_events=(ev_pending_0, ev_pending_1, 10.0),
    )
    assert t_pend.resolved_dit_stall_charge_ms() == pytest.approx(120.0)
    assert ev_pending_1.synced is True

    ev_done_0, ev_done_1 = _QueryCudaEv(True, 90.0), _QueryCudaEv(True, 0.0)
    t_done = ArDecodeTask(
        req_id="rdone", kv_cache=None, curr_tokens=None, pos_ids=None,
        max_tokens=1, end_token_id=None, tpot_slo_ms=101.4,
        dit_stall_charge_ms=10.0,
        _prefill_cuda_events=(ev_done_0, ev_done_1, 10.0),
    )
    assert t_done.resolved_dit_stall_charge_ms() == pytest.approx(90.0)
    assert ev_done_1.synced is False

    # Async CUDA prefill bleed into Step 0 wall-clock MUST NOT double-count `dit_stall_charge_ms` or spike `ema_ar_step_ms`.
    pipe_bleed = _make_pure_python_stub_pipeline(num_layers=8)
    step_evs = iter([_FakeCudaEv(50.0), object()])
    ctrl_bleed = PreemptionController(
        num_layers=8,
        device="cpu",
        mode="layer_chunk",
        init_ar_step_ms=50.0,
        pipeline=pipe_bleed,
        cuda_event_factory=lambda _dev: next(step_evs, None),
    )
    ic_bleed = BagelExecutionInterceptor.for_pipeline(pipe_bleed)
    orig_fwd = ic_bleed.forward_ar_step_batch

    def _slow_step_batch(toks: Any, pos: Any, caches: Any) -> tuple[list[int], list[Any]]:
        time.sleep(0.08)
        return [7 for _ in toks], list(caches)

    ic_bleed.forward_ar_step_batch = _slow_step_batch  # type: ignore[method-assign]
    try:
        t_bleed = ArDecodeTask(
            req_id="rbleed", kv_cache=None, curr_tokens=1, pos_ids=0,
            max_tokens=1, end_token_id=None, tpot_slo_ms=101.4,
            dit_stall_charge_ms=10.0,
            _prefill_cuda_events=(_FakeCudaEv(150.0), object(), 10.0),
        )
        assert ctrl_bleed._execute_packed_ar_tasks([t_bleed], sync_gpu=False) == 1
        assert t_bleed.resolved_dit_stall_charge_ms() == pytest.approx(205.0, abs=1.0)
        assert t_bleed._prefill_cuda_events is None
        assert ctrl_bleed.ema_ar_step_ms == pytest.approx(50.0, abs=1e-6)
    finally:
        ic_bleed.forward_ar_step_batch = orig_fwd  # type: ignore[method-assign]


def test_ar_token1_async_prefill_skips_edf_update_while_token2_feeds_wall_ms() -> None:
    """Fix A: Token-1 async prefill (collapsed `gpu_step_ms` ~7-15 ms) skips EDF update while preserving
    exact `dit_stall_charge_ms`; Token 2+ clean decode feeds `wall_step_ms` into `ms_edf_record_ar_batch_width`."""
    class _FakeCudaEv:
        def __init__(self, elapsed_ms: float) -> None:
            self._elapsed_ms = elapsed_ms

        def elapsed_time(self, _other: Any) -> float:
            return self._elapsed_ms

    pipe = _make_pure_python_stub_pipeline(num_layers=8)
    step_evs = iter(
        [
            _FakeCudaEv(7.33), object(),
            _FakeCudaEv(56.0), object(),
            _FakeCudaEv(10.0), object(),
            _FakeCudaEv(54.0), object(),
        ]
    )
    ctrl = PreemptionController(
        num_layers=8,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=101.4,
        guard_ms=20.0,
        init_ar_step_ms=51.0,
        pipeline=pipe,
        cuda_event_factory=lambda _dev: next(step_evs, None),
    )
    ic = BagelExecutionInterceptor.for_pipeline(pipe)
    orig_fwd = ic.forward_ar_step_batch
    sleep_s = [0.05]

    def _step_batch(toks: Any, pos: Any, caches: Any) -> tuple[list[int], list[Any]]:
        time.sleep(sleep_s[0])
        return [9 for _ in toks], list(caches)

    ic.forward_ar_step_batch = _step_batch  # type: ignore[method-assign]
    try:
        t1 = ArDecodeTask(
            req_id="t_tok1", kv_cache=None, curr_tokens=1, pos_ids=0,
            max_tokens=5, end_token_id=None, tpot_slo_ms=101.4,
            dit_stall_charge_ms=10.0,
            _prefill_cuda_events=(_FakeCudaEv(150.0), object(), 10.0),
        )
        sleep_s[0] = 0.05
        assert ctrl._execute_packed_ar_tasks([t1], sync_gpu=False) == 1
        assert ctrl.ema_ar_step_ms == pytest.approx(51.0, abs=1e-6)
        assert t1._prefill_cuda_events is None
        assert t1.resolved_dit_stall_charge_ms() == pytest.approx(162.33, abs=1.0)
        assert ctrl.ar_compute_total_ms == pytest.approx(12.33, abs=0.5)

        sleep_s[0] = 0.062
        assert ctrl._execute_packed_ar_tasks([t1], sync_gpu=False) == 1
        ema_after_tok2 = ctrl.ema_ar_step_ms
        assert ema_after_tok2 >= 55.5

        sleep_s[0] = 0.05
        charge_before_tok3 = t1.dit_stall_charge_ms
        assert ctrl._execute_packed_ar_tasks([t1], sync_gpu=False) == 1
        assert ctrl.ema_ar_step_ms == pytest.approx(ema_after_tok2, abs=1e-6)
        assert (t1.dit_stall_charge_ms - charge_before_tok3) == pytest.approx(15.0, abs=0.5)

        t2 = ArDecodeTask(
            req_id="t_newcomer", kv_cache=None, curr_tokens=2, pos_ids=0,
            max_tokens=3, end_token_id=None, tpot_slo_ms=101.4,
            dit_stall_charge_ms=5.0,
        )
        sleep_s[0] = 0.055
        assert ctrl._execute_packed_ar_tasks([t1, t2], sync_gpu=False) == 2
        assert ctrl.ema_ar_step_ms == pytest.approx(ema_after_tok2, abs=1e-6)

        # Step 5: OOM retry resets `t0` before retry so OOM reclaim sleep does NOT poison `ema_ar_step_ms`!
        ctrl_oom = PreemptionController(
            num_layers=8,
            device="cpu",
            mode="layer_chunk",
            tpot_slo_ms=101.4,
            guard_ms=20.0,
            init_ar_step_ms=51.0,
            pipeline=pipe,
            cuda_event_factory=lambda _dev: None,
        )
        ctrl_oom.on_oom_reclaim = lambda _tasks: (time.sleep(0.12), 1)[1]
        attempts = [0]

        def _oom_then_ok(toks: Any, pos: Any, caches: Any) -> tuple[list[int], list[Any]]:
            attempts[0] += 1
            if attempts[0] == 1:
                raise MemoryError("CUDA out of memory")
            time.sleep(0.05)
            return [9 for _ in toks], list(caches)

        ic.forward_ar_step_batch = _oom_then_ok  # type: ignore[method-assign]
        t_oom = ArDecodeTask(
            req_id="t_oom_tok2", kv_cache=None, curr_tokens=3, pos_ids=1,
            max_tokens=5, end_token_id=None, tpot_slo_ms=101.4,
            generated_token_ids=[1],
        )
        assert ctrl_oom._execute_packed_ar_tasks([t_oom], sync_gpu=False) == 1
        assert attempts[0] == 2
        assert ctrl_oom.ema_ar_step_ms < 75.0
    finally:
        ic.forward_ar_step_batch = orig_fwd  # type: ignore[method-assign]


def test_preemption_session_bounded_heavy_deferral_behind_live_ar() -> None:
    """Fix C (Bypass 3): Heavy AR arriving while `has_live_ar=True` ALWAYS defers on initial arrival
    (never mutating caller command dicts), admits once `has_live_ar` clears or wait reaches
    `min(2500.0, 0.45 * budget)` (oldest wait-exceeded prioritized), and never bypasses `can_admit`."""
    ctrl = PreemptionController(
        num_layers=28,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=101.4,
        guard_ms=22.0,
        init_layer_ms=10.5,
        init_ar_step_ms=51.0,
    )
    allow_vmm = [True]
    admitter = _FakeArTurnAdmitter(tpot_slo_ms=101.4, can_admit_fn=lambda _cmd, _live: allow_vmm[0])

    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy()) as ps:
        t0 = ctrl.begin_session_clock()
        # 1) Short-remaining live AR: heavy AR defers up to `min(2500.0, 0.45 * budget)`.
        short_live = ArDecodeTask(
            req_id="live_short", kv_cache=None, curr_tokens=None, pos_ids=None,
            max_tokens=10, end_token_id=None, tpot_slo_ms=101.4,
            arrival_time_s=t0, last_step_time_s=t0,
        )
        ctrl.active_ar_tasks.append(short_live)

        h_big = {"cmd_id": "h_big", "image_paths": ["a.png", "b.png"], "_slo_budget_ms": 6000.0}
        h_big_snap = deepcopy(h_big)
        admitter.inbox.append(h_big)
        ctrl.admit_due_arrivals(t0)
        assert admitter.admitted_ids == []
        assert ps.deferred_cmd_ids == ["h_big"]
        assert ps.deferred_since_s("h_big") == pytest.approx(t0)
        assert h_big == h_big_snap

        ctrl.admit_due_arrivals(t0 + 2.40)
        assert admitter.admitted_ids == []
        assert ps.deferred_cmd_ids == ["h_big"]

        ctrl.admit_due_arrivals(t0 + 2.55)
        assert admitter.admitted_ids == ["h_big"]
        assert ps.deferred_cmd_ids == []
        assert ps.deferred_since_s("h_big") is None
        assert h_big == h_big_snap

        # 2) Tighter budget heavy AR (budget=2800 ms -> cap = min(2500.0, 1260.0) = 1260.0 ms).
        ctrl.active_ar_tasks.clear()
        short_live.last_step_time_s = t0 + 3.0
        ctrl.active_ar_tasks.append(short_live)
        h_mid = {"cmd_id": "h_mid", "image_paths": ["c.png"], "_slo_budget_ms": 2800.0}
        admitter.inbox.append(h_mid)
        ctrl.admit_due_arrivals(t0 + 3.0)
        assert "h_mid" not in admitter.admitted_ids
        ctrl.admit_due_arrivals(t0 + 4.20)
        assert "h_mid" not in admitter.admitted_ids
        ctrl.admit_due_arrivals(t0 + 4.30)
        assert "h_mid" in admitter.admitted_ids

        # 3) Long-remaining live AR: heavy AR always defers on initial arrival until cap or idle.
        ctrl.active_ar_tasks.clear()
        long_live = ArDecodeTask(
            req_id="live_long", kv_cache=None, curr_tokens=None, pos_ids=None,
            max_tokens=64, end_token_id=None, tpot_slo_ms=101.4,
            arrival_time_s=t0 + 5.0, last_step_time_s=t0 + 5.0,
        )
        ctrl.active_ar_tasks.append(long_live)
        h_long = {"cmd_id": "h_long", "image_paths": ["d.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.append(h_long)
        ctrl.admit_due_arrivals(t0 + 5.0)
        assert "h_long" not in admitter.admitted_ids
        ctrl.admit_due_arrivals(t0 + 7.40)
        assert "h_long" not in admitter.admitted_ids
        ctrl.admit_due_arrivals(t0 + 7.55)
        assert "h_long" in admitter.admitted_ids
        assert ps.deferred_cmd_ids == []

        # 3a) Early release when `live_long` finishes before wait cap.
        ctrl.active_ar_tasks.clear()
        long_live.last_step_time_s = t0 + 8.0
        ctrl.active_ar_tasks.append(long_live)
        h_release = {"cmd_id": "h_release", "image_paths": ["d2.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.append(h_release)
        ctrl.admit_due_arrivals(t0 + 8.0)
        assert "h_release" not in admitter.admitted_ids
        ctrl.active_ar_tasks.clear()
        ctrl.admit_due_arrivals(t0 + 8.10)
        assert "h_release" in admitter.admitted_ids

        # 3b) Priority ordering while `has_live_ar` is True: defer older at t0+7.0, newer (budget=None) at t0+7.4,
        #     then poll fresh at t0+10.0 -> oldest wait-exceeded admits first, only 1 heavy per poll!
        ctrl.active_ar_tasks.clear()
        long_live_prio = ArDecodeTask(
            req_id="live_long_prio", kv_cache=None, curr_tokens=None, pos_ids=None,
            max_tokens=64, end_token_id=None, tpot_slo_ms=101.4,
            arrival_time_s=t0 + 7.0, last_step_time_s=t0 + 7.0,
        )
        ctrl.active_ar_tasks.append(long_live_prio)
        h_exp_older = {"cmd_id": "h_exp_older", "image_paths": ["f3.png"], "_slo_budget_ms": 6000.0}
        h_exp_newer = {"cmd_id": "h_exp_newer", "image_paths": ["f2.png"], "_slo_budget_ms": None}
        h_fresh = {"cmd_id": "h_fresh", "image_paths": ["f1.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.append(h_exp_older)
        ctrl.admit_due_arrivals(t0 + 7.0)
        admitter.inbox.append(h_exp_newer)
        ctrl.admit_due_arrivals(t0 + 7.4)
        assert ps.deferred_since_s("h_exp_older") == pytest.approx(t0 + 7.0)
        assert ps.deferred_since_s("h_exp_newer") == pytest.approx(t0 + 7.4)

        long_live_prio.last_step_time_s = t0 + 10.0
        admitter.inbox.append(h_fresh)
        ctrl.admit_due_arrivals(t0 + 10.0)
        assert admitter.admitted_ids[-1] == "h_exp_older"
        assert "h_exp_newer" not in admitter.admitted_ids
        assert "h_fresh" not in admitter.admitted_ids
        assert ps.deferred_cmd_ids == ["h_exp_newer", "h_fresh"]

        ctrl.admit_due_arrivals(t0 + 10.05)
        assert admitter.admitted_ids[-1] == "h_exp_newer"
        assert "h_fresh" not in admitter.admitted_ids
        assert ps.deferred_cmd_ids == ["h_fresh"]
        ps._deferred.clear()

        # 3c) When `has_live_ar` clears with 2 wait-exceeded heavies, oldest admits and second defers (no double ViT stall).
        ctrl.active_ar_tasks.clear()
        ctrl.active_ar_tasks.append(long_live_prio)
        h_idle_old = {"cmd_id": "h_idle_old", "image_paths": ["g2.png"], "_slo_budget_ms": 6000.0}
        h_idle_new = {"cmd_id": "h_idle_new", "image_paths": ["g1.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.append(h_idle_old)
        ctrl.admit_due_arrivals(t0 + 8.0)
        admitter.inbox.append(h_idle_new)
        ctrl.admit_due_arrivals(t0 + 8.4)
        ctrl.active_ar_tasks.clear()
        ctrl.admit_due_arrivals(t0 + 11.0)
        assert admitter.admitted_ids[-1] == "h_idle_old"
        assert "h_idle_new" not in admitter.admitted_ids
        assert ps.deferred_cmd_ids == ["h_idle_new"]
        ps._deferred.clear()

        # 4) Unconditional `can_admit` (strict VMM quota proxy) MUST ALWAYS reject even past heavy cap!
        ctrl.active_ar_tasks.clear()
        short_live.last_step_time_s = t0 + 12.0
        ctrl.active_ar_tasks.append(short_live)
        h_vmm = {"cmd_id": "h_vmm", "image_paths": ["e.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.append(h_vmm)
        ctrl.admit_due_arrivals(t0 + 12.0)  # Deferred at t0 + 12.0
        allow_vmm[0] = False
        ctrl.admit_due_arrivals(t0 + 16.0)  # Past 2.5 s cap, yet rejected cleanly by can_admit!
        assert "h_vmm" not in admitter.admitted_ids
        assert [c["cmd_id"] for c in ps.rejected_cmds] == ["h_vmm"]
        assert "_heavy_defer_since_s" not in h_vmm
        assert ps.deferred_since_s("h_vmm") is None
        ctrl.active_ar_tasks.clear()
        ps._deferred.clear()


def test_preemption_session_heavy_deferral_clock_domain_and_edge_cases() -> None:
    """Regression covering 6 `poll_arrivals` edge cases (with zero caller dict mutation):
    1) Synthetic `now_s < time.perf_counter()` keeps `deferred_since_s == now_s` (no starvation);
    2) Sibling admit stall never erases `first_seen_s` (`now_s`) of fresh deferred heavies;
    3) Idle-start `[h_fresh, light1]` defers `light1`, while idle `[light1, light2]` refreshes `cur_now`;
    4) Aged heavy (>= 0.40 s) jumps ahead of fresh light when idle and blocks light bypass when active;
    5) Rejected aged/exceeded heavy clears `aged_heavy_ids` so admissible light ARs are not ghost-blocked;
    6) Non-finite/`bool` `_slo_budget_ms` (`NaN`, `False`, `-inf`) fall back safely to 6000 ms (cap 2500 ms)."""
    ctrl = PreemptionController(
        num_layers=28,
        device="cpu",
        mode="layer_chunk",
        tpot_slo_ms=101.4,
        guard_ms=22.0,
        init_layer_ms=10.5,
        init_ar_step_ms=51.0,
    )
    admit_sleep_s = {"val": 0.0}
    reject_ids: set[str] = set()
    admitter = _FakeArTurnAdmitter(
        tpot_slo_ms=101.4,
        can_admit_fn=lambda cmd, _live: str(cmd["cmd_id"]) not in reject_ids,
        admit_sleep_s=lambda: admit_sleep_s["val"],
    )

    with PreemptionSession(ctrl, admitter=admitter, policy=SessionPolicy()) as ps:
        # 1) Synthetic clock `now_s = 10.0`: admitting `l_syn` while active keeps `deferred_since_s("h_syn") == 10.0`!
        live_syn = ArDecodeTask(
            req_id="live_syn", kv_cache=None, curr_tokens=None, pos_ids=None,
            max_tokens=64, end_token_id=None, tpot_slo_ms=101.4,
            arrival_time_s=10.0, last_step_time_s=10.0,
        )
        ctrl.active_ar_tasks.append(live_syn)
        l_syn = {"cmd_id": "l_syn", "max_ar_tokens": 2}
        h_syn = {"cmd_id": "h_syn", "image_paths": ["s.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.extend([l_syn, h_syn])
        ctrl.admit_due_arrivals(10.0)
        assert admitter.admitted_ids == ["l_syn"]
        assert ps.deferred_since_s("h_syn") == pytest.approx(10.0)
        assert "_heavy_defer_since_s" not in h_syn

        ctrl.admit_due_arrivals(12.40)
        assert "h_syn" not in admitter.admitted_ids
        ctrl.admit_due_arrivals(12.55)
        assert admitter.admitted_ids[-1] == "h_syn"
        ctrl.active_ar_tasks.clear()
        ps._deferred.clear()
        admitter.admitted_ids.clear()
        admitter.admitted_records.clear()

        # 2) Real wall-clock sibling admit stall (30 ms) MUST NOT erase `now_s` as `first_seen_s` of `h_sib`!
        t_real = time.perf_counter()
        live_real = ArDecodeTask(
            req_id="live_real", kv_cache=None, curr_tokens=None, pos_ids=None,
            max_tokens=64, end_token_id=None, tpot_slo_ms=101.4,
            arrival_time_s=t_real - 3.0, last_step_time_s=t_real - 3.0,
        )
        ctrl.active_ar_tasks.append(live_real)
        h_exp = {"cmd_id": "h_exp", "image_paths": ["e1.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.append(h_exp)
        ctrl.admit_due_arrivals(t_real - 3.0)  # h_exp deferred 3.0s ago
        live_real.last_step_time_s = t_real
        h_sib = {"cmd_id": "h_sib", "image_paths": ["e2.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.append(h_sib)
        admit_sleep_s["val"] = 0.03
        try:
            ctrl.admit_due_arrivals(t_real)
        finally:
            admit_sleep_s["val"] = 0.0
        assert admitter.admitted_ids == ["h_exp"]
        assert ps.deferred_since_s("h_sib") == pytest.approx(t_real)
        assert "_heavy_defer_since_s" not in h_sib
        ctrl.active_ar_tasks.clear()
        ps._deferred.clear()
        admitter.admitted_ids.clear()
        admitter.admitted_records.clear()

        # 3a) Idle-start `[h_idle_first, l_idle_follow]` defers `l_idle_follow` instead of stacking onto ViT+prefill!
        t_idle = time.perf_counter()
        admitter.inbox.extend(
            [
                {"cmd_id": "h_idle_first", "image_paths": ["i1.png"], "_slo_budget_ms": 6000.0},
                {"cmd_id": "l_idle_follow", "max_ar_tokens": 2},
            ]
        )
        ctrl.admit_due_arrivals(t_idle)
        assert admitter.admitted_ids == ["h_idle_first"]
        assert ps.deferred_cmd_ids == ["l_idle_follow"]
        ctrl.active_ar_tasks.clear()
        ps._deferred.clear()
        admitter.admitted_ids.clear()
        admitter.admitted_records.clear()

        # 3b) Idle-start `[l_batch1, l_batch2]` still batches both lights AND refreshes `cur_now` for `l_batch2`!
        t_batch = 50.0
        admitter.inbox.extend([{"cmd_id": "l_batch1", "max_ar_tokens": 2}, {"cmd_id": "l_batch2", "max_ar_tokens": 2}])
        admit_sleep_s["val"] = 0.025
        try:
            ctrl.admit_due_arrivals(t_batch)
        finally:
            admit_sleep_s["val"] = 0.0
        assert admitter.admitted_ids == ["l_batch1", "l_batch2"]
        assert admitter.admitted_records[0][1] == pytest.approx(t_batch)
        assert admitter.admitted_records[1][1] >= t_batch + 0.020
        assert admitter.admitted_records[1][1] < t_batch + 5.0
        ctrl.active_ar_tasks.clear()
        ps._deferred.clear()
        admitter.admitted_ids.clear()
        admitter.admitted_records.clear()

        # 4) Aged heavy (>= 0.40s) jumps ahead of fresh light when idle AND blocks light bypass when active!
        live_tmp = ArDecodeTask(
            req_id="live_tmp", kv_cache=None, curr_tokens=None, pos_ids=None,
            max_tokens=64, end_token_id=None, tpot_slo_ms=101.4,
            arrival_time_s=99.0, last_step_time_s=99.0,
        )
        ctrl.active_ar_tasks.append(live_tmp)
        h_aged = {"cmd_id": "h_attr_aged", "image_paths": ["ag.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.append(h_aged)
        ctrl.admit_due_arrivals(99.0)  # Deferred at 99.0
        ctrl.active_ar_tasks.clear()
        l_jump = {"cmd_id": "l_jump", "max_ar_tokens": 2}
        admitter.inbox.append(l_jump)
        ctrl.admit_due_arrivals(100.0)  # Waited 1.0s >= 0.40s, idle -> h_attr_aged admits first!
        assert admitter.admitted_ids == ["h_attr_aged"]
        assert ps.deferred_cmd_ids == ["l_jump"]
        ctrl.active_ar_tasks.clear()
        ps._deferred.clear()
        admitter.admitted_ids.clear()

        live_blk = ArDecodeTask(
            req_id="live_blk", kv_cache=None, curr_tokens=None, pos_ids=None,
            max_tokens=64, end_token_id=None, tpot_slo_ms=101.4,
            arrival_time_s=99.0, last_step_time_s=99.0,
        )
        ctrl.active_ar_tasks.append(live_blk)
        h_aged2 = {"cmd_id": "h_attr_aged2", "image_paths": ["ag2.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.append(h_aged2)
        ctrl.admit_due_arrivals(99.0)
        live_blk.last_step_time_s = 100.0
        l_bypass = {"cmd_id": "l_bypass", "max_ar_tokens": 2}
        admitter.inbox.append(l_bypass)
        ctrl.admit_due_arrivals(100.0)
        assert admitter.admitted_ids == []
        assert set(ps.deferred_cmd_ids) == {"l_bypass", "h_attr_aged2"}
        ctrl.active_ar_tasks.clear()
        ps._deferred.clear()

        # 5) Rejected aged/exceeded heavy MUST clear `aged_heavy_ids` so admissible light AR is NOT ghost-blocked!
        live_rej = ArDecodeTask(
            req_id="live_rej", kv_cache=None, curr_tokens=None, pos_ids=None,
            max_tokens=64, end_token_id=None, tpot_slo_ms=101.4,
            arrival_time_s=116.0, last_step_time_s=116.0,
        )
        ctrl.active_ar_tasks.append(live_rej)
        h_rej = {"cmd_id": "h_rej", "image_paths": ["r.png"], "_slo_budget_ms": 6000.0}
        admitter.inbox.append(h_rej)
        ctrl.admit_due_arrivals(116.0)
        live_rej.last_step_time_s = 120.0
        l_ok = {"cmd_id": "l_ok", "max_ar_tokens": 2}
        reject_ids.add("h_rej")
        try:
            admitter.inbox.append(l_ok)
            ctrl.admit_due_arrivals(120.0)
        finally:
            reject_ids.discard("h_rej")
        assert [c["cmd_id"] for c in ps.rejected_cmds] == ["h_rej"]
        assert admitter.admitted_ids == ["l_ok"]
        ps.rejected_cmds.clear()
        ctrl.active_ar_tasks.clear()
        ps._deferred.clear()
        admitter.admitted_ids.clear()

        # 6) Non-finite/`bool` `_slo_budget_ms` (`NaN`, `False`, `-inf`) fall back safely to `6000.0 ms` (cap 2500 ms)!
        live_nan = ArDecodeTask(
            req_id="live_nan", kv_cache=None, curr_tokens=None, pos_ids=None,
            max_tokens=64, end_token_id=None, tpot_slo_ms=101.4,
            arrival_time_s=200.0, last_step_time_s=200.0,
        )
        ctrl.active_ar_tasks.append(live_nan)
        h_nan = {"cmd_id": "h_nan", "image_paths": ["n1.png"], "_slo_budget_ms": float("nan")}
        h_bool = {"cmd_id": "h_bool", "image_paths": ["n2.png"], "_slo_budget_ms": False}
        h_neginf = {"cmd_id": "h_neginf", "image_paths": ["n3.png"], "_slo_budget_ms": float("-inf")}
        admitter.inbox.extend([h_nan, h_bool, h_neginf])
        ctrl.admit_due_arrivals(200.0)
        assert admitter.admitted_ids == []
        assert ps.deferred_since_s("h_nan") == pytest.approx(200.0)
        ctrl.admit_due_arrivals(200.10)
        ctrl.admit_due_arrivals(202.40)
        assert admitter.admitted_ids == []
        ctrl.admit_due_arrivals(202.55)
        ctrl.admit_due_arrivals(202.60)
        ctrl.admit_due_arrivals(202.65)
        assert admitter.admitted_ids == ["h_nan", "h_bool", "h_neginf"]
        ctrl.active_ar_tasks.clear()
        ps._deferred.clear()


# ==================== 4. Folded CFG-Branch Preemption & NaiveCache Split Seam Tests ====================


def test_bagel_interceptor_cfg_branch_preempt_scope_and_cache_split_seams() -> None:
    """CPU seam test for `split_merged_naive_cache`, `BagelExecutionInterceptor.cfg_branch_preempt_scope`,
    and `cg_preempt_probe_driver.hook_bagel_cfg_branch_preemption` delegation."""
    torch = pytest.importorskip("torch")
    from morphserve.bench.cg_preempt_probe_driver import hook_bagel_cfg_branch_preemption

    # 1. `split_merged_naive_cache`: zero-copy slice check (shared underlying storage pointer) & edge cases.
    k_all = torch.randn((9, 2, 4), dtype=torch.float32)
    v_all = torch.randn((9, 2, 4), dtype=torch.float32)
    merged = SimpleNamespace(key_cache={0: k_all}, value_cache={0: v_all}, key_values_lens=[3, 4, 2])
    split = split_merged_naive_cache(merged, num_branches=3, num_layers=1)
    assert [c.key_values_lens for c in split] == [[3], [4], [2]]
    assert torch.equal(split[0].key_cache[0], k_all[:3])
    assert torch.equal(split[1].key_cache[0], k_all[3:7])
    assert torch.equal(split[2].value_cache[0], v_all[7:9])
    assert split[0].key_cache[0].untyped_storage().data_ptr() == k_all.untyped_storage().data_ptr()
    assert split_merged_naive_cache(merged, num_branches=1, num_layers=1) == [merged]

    # 2. `cfg_branch_preempt_scope` & `hook_bagel_cfg_branch_preemption` delegation across all 4 granularities.
    class _MoTAttn:
        def __call__(self, *, packed_query_sequence: Any, past_key_values: Any, **_: Any) -> tuple[Any, Any]:
            return packed_query_sequence * 0.25, past_key_values

    class _MoTLayer:
        def __init__(self) -> None:
            self.self_attn = _MoTAttn()

        def input_layernorm(self, h: Any, _ti: Any, _vi: Any) -> Any:
            return h + 0.5

        def post_attention_layernorm(self, h: Any, _ti: Any, _vi: Any) -> Any:
            return h * 1.25

        def mlp(self, x: Any) -> Any:
            return x + 0.2

        def mlp_moe_gen(self, x: Any) -> Any:
            return x - 0.1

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

    orig_calls = [0]

    def _orig_lm_fwd(**kw: Any) -> Any:
        orig_calls[0] += 1
        return SimpleNamespace(packed_query_sequence=kw["packed_query_sequence"], past_key_values=kw.get("past_key_values"))

    lm = SimpleNamespace(use_moe=True, layers=[_MoTLayer()], norm=lambda x, _ti, _vi: x, forward=_orig_lm_fwd)
    x = torch.randn((12, 4), dtype=torch.float32)
    ql = torch.tensor([4, 4, 4], dtype=torch.long)
    t_idx = torch.tensor([0, 4, 8], dtype=torch.long)
    v_idx = torch.tensor([1, 2, 3, 5, 6, 7, 9, 10, 11], dtype=torch.long)
    kw = dict(
        packed_query_sequence=x,
        query_lens=ql,
        past_key_values=merged,
        update_past_key_values=False,
        is_causal=False,
        mode="gen",
        packed_text_indexes=t_idx,
        packed_vae_token_indexes=v_idx,
    )

    # `step` granularity delegates straight to original forward and fires on_step_complete.
    steps_seen: list[int] = []
    with hook_bagel_cfg_branch_preemption(lm, None, granularity="step", on_step_complete=steps_seen.append):
        _ = lm.forward(**kw)
    assert orig_calls[0] == 1 and steps_seen == [0]
    assert lm.forward is _orig_lm_fwd  # Restored cleanly!

    # `cfg_branch` vs `cfg_branch_sublayer` produce bit-exact outputs via `hook_bagel_cfg_branch_preemption`.
    q_br: list[QuantumBoundaryInfo] = []
    q_sub: list[QuantumBoundaryInfo] = []
    with hook_bagel_cfg_branch_preemption(lm, q_br.append, granularity="cfg_branch"):
        out_br = lm.forward(**kw).packed_query_sequence
    with hook_bagel_cfg_branch_preemption(lm, q_sub.append, granularity="cfg_branch_sublayer"):
        out_sub = lm.forward(**kw).packed_query_sequence
    assert len(q_br) == 3 and len(q_sub) == 6
    assert torch.equal(out_br, out_sub)
    assert lm.forward is _orig_lm_fwd


def test_bagel_interceptor_fp16_mlp_dtype_skip_bias_add_and_cfg_branch_pager_wait() -> None:
    """Workstream 3 regressions for `BagelExecutionInterceptor`:
    1) `_run_moe_gen_mlp_block` preserves `torch.float16` (never forcing `torch.bfloat16`);
    2) `skip_bias_add=True` returned biases are added (never dropped) in `forward_ar_step_batch`;
    3) `_forward_gen_cfg_branch` waits on `pager.wait_layer_if_needed` before running projections."""
    torch = pytest.importorskip("torch")
    from morphserve.worker.bagel_interceptor import _run_moe_gen_mlp_block

    # 1. `_run_moe_gen_mlp_block` preserves `torch.float16` even if a CUDA-like tensor is passed.
    seen_dtypes: list[Any] = []

    class _Fp16Layer:
        def post_attention_layernorm(self, h: Any, _ti: Any, _vi: Any) -> Any:
            return h.float()  # RMSNorm often returns fp32

        def mlp(self, x: Any) -> Any:
            seen_dtypes.append(("mlp", x.dtype))
            return x * 0.5

        def mlp_moe_gen(self, x: Any) -> Any:
            seen_dtypes.append(("mlp_moe_gen", x.dtype))
            return x * 0.25

    h_fp16 = torch.ones((4, 8), dtype=torch.float16)
    ti = torch.tensor([0, 2], dtype=torch.long)
    vi = torch.tensor([1, 3], dtype=torch.long)
    out_fp16 = _run_moe_gen_mlp_block(_Fp16Layer(), h_fp16, text_indices=ti, vae_indices=vi)
    assert out_fp16.dtype == torch.float16
    assert seen_dtypes == [("mlp", torch.float16), ("mlp_moe_gen", torch.float16)]
    if torch.cuda.is_available():
        seen_dtypes.clear()
        out_cuda_fp16 = _run_moe_gen_mlp_block(
            _Fp16Layer(), h_fp16.cuda(), text_indices=ti.cuda(), vae_indices=vi.cuda()
        )
        assert out_cuda_fp16.dtype == torch.float16
        assert seen_dtypes == [("mlp", torch.float16), ("mlp_moe_gen", torch.float16)]

    # 2. `skip_bias_add=True` on `qkv_proj` and `o_proj` preserves non-None bias in BOTH `use_bi=True` and `use_bi=False`.
    pipe_skip, cache_cls = _build_packed_ar_transformer_stub(torch, seed=55)
    pipe_ref, _ = _build_packed_ar_transformer_stub(torch, seed=55)

    class _SkipBiasLinear(torch.nn.Module):
        def __init__(self, weight: Any, bias: Any, *, skip_bias_add: bool) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(weight.detach().clone())
            self.bias = torch.nn.Parameter(bias.detach().clone())
            self.skip_bias_add = skip_bias_add
            self.tp_size = 1

        def forward(self, x: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
            if self.skip_bias_add:
                return torch.nn.functional.linear(x, self.weight, None), self.bias
            return torch.nn.functional.linear(x, self.weight, self.bias), None

    torch.manual_seed(77)
    for l_skip, l_ref in zip(pipe_skip.bagel.language_model.model.layers, pipe_ref.bagel.language_model.model.layers):
        b_qkv = torch.randn(l_skip.self_attn.qkv_proj.lin.weight.shape[0]) * 0.5
        b_o = torch.randn(l_skip.self_attn.o_proj.lin.weight.shape[0]) * 0.5
        l_skip.self_attn.qkv_proj = _SkipBiasLinear(l_skip.self_attn.qkv_proj.lin.weight, b_qkv, skip_bias_add=True)
        l_ref.self_attn.qkv_proj = _SkipBiasLinear(l_ref.self_attn.qkv_proj.lin.weight, b_qkv, skip_bias_add=False)
        l_skip.self_attn.o_proj = _SkipBiasLinear(l_skip.self_attn.o_proj.lin.weight, b_o, skip_bias_add=True)
        l_ref.self_attn.o_proj = _SkipBiasLinear(l_ref.self_attn.o_proj.lin.weight, b_o, skip_bias_add=False)

    ic_skip = BagelExecutionInterceptor(pipe_skip, batch_invariant_decode=True)
    ic_ref = BagelExecutionInterceptor(pipe_ref, batch_invariant_decode=True)
    tok = torch.tensor([3], dtype=torch.long)
    pos = torch.tensor([0], dtype=torch.long)
    try:
        with torch.inference_mode():
            logits_skip_bi, _ = ic_skip.forward_ar_step_batch([tok], [pos], [cache_cls(2)], return_logits=True)
            logits_ref_bi, _ = ic_ref.forward_ar_step_batch([tok], [pos], [cache_cls(2)], return_logits=True)
            assert torch.allclose(logits_skip_bi, logits_ref_bi, atol=1e-5)
            assert ic_skip.batch_invariant_gemm_calls > 0

            ic_skip.set_batch_invariant_decode(False)
            ic_ref.set_batch_invariant_decode(False)
            logits_skip_std, _ = ic_skip.forward_ar_step_batch([tok], [pos], [cache_cls(2)], return_logits=True)
            logits_ref_std, _ = ic_ref.forward_ar_step_batch([tok], [pos], [cache_cls(2)], return_logits=True)
            assert torch.allclose(logits_skip_std, logits_ref_std, atol=1e-5)
    finally:
        ic_skip.uninstall()
        ic_ref.uninstall()

    # 3. `_forward_gen_cfg_branch` calls `pager.wait_layer_if_needed(lidx, ...)` before executing layer projections.
    waited_layers: list[tuple[int, str]] = []

    class _FakePager:
        spec = SimpleNamespace(install_module_hooks=False)

        def set_wait_gate(self, _fn: Any) -> None:
            return None

        def wait_layer_if_needed(self, layer_idx: int, tag: str = "forward") -> None:
            waited_layers.append((int(layer_idx), str(tag)))

    class _TrackLayer:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.self_attn = lambda **kw: (kw["packed_query_sequence"], kw.get("past_key_values"))

        def input_layernorm(self, h: Any, _ti: Any, _vi: Any) -> Any:
            return h

        def post_attention_layernorm(self, h: Any, _ti: Any, _vi: Any) -> Any:
            return h

        def mlp(self, x: Any) -> Any:
            return x

        def mlp_moe_gen(self, x: Any) -> Any:
            return x

        def __call__(self, *, hidden_states: Any, past_key_values: Any, **_: Any) -> tuple[Any, Any]:
            assert any(li == self.idx for li, _ in waited_layers), f"pager wait missing before layer {self.idx}"
            return hidden_states, past_key_values

    lm_p = SimpleNamespace(
        use_moe=True,
        layers=[_TrackLayer(0), _TrackLayer(1)],
        norm=lambda x, _ti, _vi: x,
        forward=lambda **kw: SimpleNamespace(packed_query_sequence=kw["packed_query_sequence"], past_key_values=None),
    )
    pipe_p = SimpleNamespace(
        device="cpu",
        bagel=SimpleNamespace(language_model=SimpleNamespace(model=lm_p, lm_head=lambda x: x), forward=lambda *a, **k: None),
    )
    ic_p = BagelExecutionInterceptor(pipe_p)
    ic_p.bind_pager(_FakePager())
    x_p = torch.zeros((6, 4), dtype=torch.float32)
    ql_p = torch.tensor([3, 3], dtype=torch.long)
    ti_p = torch.tensor([0, 3], dtype=torch.long)
    vi_p = torch.tensor([1, 2, 4, 5], dtype=torch.long)
    try:
        for gran in ("grouped_layer", "cfg_branch", "cfg_branch_sublayer"):
            waited_layers.clear()
            with ic_p.cfg_branch_preempt_scope(None, granularity=gran):
                lm_p.forward(
                    packed_query_sequence=x_p,
                    query_lens=ql_p,
                    past_key_values=None,
                    update_past_key_values=False,
                    is_causal=False,
                    mode="gen",
                    packed_text_indexes=ti_p,
                    packed_vae_token_indexes=vi_p,
                )
            assert [li for li, _ in waited_layers] == [0, 1]
    finally:
        ic_p.uninstall()

