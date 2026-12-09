"""Lightweight offline unit tests for every strictly isolated baseline driver (`baselines/`)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import threading
import time
from typing import Any

import pytest

from baselines import BASELINE_POLICIES, POLICY_ALIASES, canonical_baseline_name
from baselines.common.cluster_harness import BaselineRunConfig
from baselines.common.kv_cpu_swap import CpuKvSwapManager
from baselines.common.runner import run_isolated_baseline
from baselines.common.vanilla_models import StockNaiveCache, VanillaSessionCtx
from baselines.prism.kvcached_store import KvcachedBalloonPool
from baselines.vllm_omni.driver import _http_post_chat_sync, parse_kv_transfer_log
from crossfade.protocol import SessionSpec, TurnSpec
from eval.workloads import WorkloadSuite


class _FakeStockPipeline:
    """Pure-Python mock stock pipeline (no torch/CUDA required for fast offline tests)."""

    def __init__(self, *, step_sleep_s: float = 0.0, num_layers: int = 4) -> None:
        self.num_layers = num_layers
        self.step_sleep_s = step_sleep_s
        self.ar_calls = 0
        self.dit_steps_run = 0

    def generate_text(self, prompt: str, max_new_tokens: int = 16) -> str:
        self.ar_calls += 1
        return f"reply({prompt[:18]},toks={max_new_tokens})"

    def generate_image(
        self, prompt: str = "", height: int = 512, width: int = 512, num_inference_steps: int = 4, seed: int = 42
    ) -> dict[str, Any]:
        del prompt, seed
        for _ in range(max(1, int(num_inference_steps))):
            if self.step_sleep_s > 0.0:
                time.sleep(self.step_sleep_s)
            self.dit_steps_run += 1
        return {"height": height, "width": width}


def _make_mini_suite(num_sessions: int = 4, *, arrival_gap_s: float = 0.02, dit_steps: int = 4) -> WorkloadSuite:
    sessions: list[SessionSpec] = []
    for i in range(num_sessions):
        if i % 2 == 0:
            turns = (
                TurnSpec(0, "cot_then_dit", f"Plan scene {i}", max_ar_tokens=8, height=512, width=512, dit_steps=dit_steps),
                TurnSpec(1, "ar_only", f"Inspect image {i}", max_ar_tokens=8, use_prev_image=True),
            )
            quad = "interleaved_co_creation"
        else:
            turns = (
                TurnSpec(0, "ar_only", f"Answer question {i}", max_ar_tokens=8),
                TurnSpec(1, "dit_t2i", f"Render concept {i}", height=512, width=512, dit_steps=dit_steps),
            )
            quad = "multiturn_edit"
        sessions.append(SessionSpec(f"s_{i}", quad, "offline_test", round(i * arrival_gap_s, 3), turns))
    return WorkloadSuite(
        name="offline_mini",
        trace_source="unit_test",
        base_qps=1.0,
        sessions=sessions,
        warmup_s=0.0,
        steady_s=0.0,
        cooldown_s=0.0,
        arrival_duration_s=max(0.1, num_sessions * arrival_gap_s),
    )


def test_canonical_baseline_registry_and_aliases() -> None:
    assert len(BASELINE_POLICIES) == 13
    for p in BASELINE_POLICIES:
        assert canonical_baseline_name(p) == p
    for alias, target in POLICY_ALIASES.items():
        assert canonical_baseline_name(alias) == target
    with pytest.raises(ValueError):
        canonical_baseline_name("crossfade")


@pytest.mark.parametrize("mode", ("mono_dp", "mono_kvswap", "naive_offload"))
def test_monolithic_baselines_offline(mode: str) -> None:
    suite = _make_mini_suite(4)
    cfg = BaselineRunConfig(
        policy_name=mode,
        model_family="synthetic",
        num_gpus=2,
        gpus_per_node=2,
        think_range_s=(0.02, 0.02),
    )
    rep = run_isolated_baseline(
        cfg, suite, in_memory=True, pipeline_factory=lambda _r: _FakeStockPipeline()
    )
    assert rep.policy_name == mode
    assert rep.oom_sessions == 0 and rep.error_sessions == 0
    assert rep.completed_sessions == 4 and rep.total_sessions == 4


def test_graceful_adm_rejects_cleanly_without_oom() -> None:
    suite = _make_mini_suite(6, arrival_gap_s=0.0, dit_steps=3)
    cfg = BaselineRunConfig(
        policy_name="graceful_adm",
        model_family="synthetic",
        num_gpus=1,
        gpus_per_node=1,
        think_range_s=(0.0, 0.0),
        extra={"graceful_max_sessions_per_gpu": 1, "graceful_min_free_mib": 1.0},
    )
    rep = run_isolated_baseline(
        cfg, suite, in_memory=True, pipeline_factory=lambda _r: _FakeStockPipeline(step_sleep_s=0.015)
    )
    assert rep.oom_sessions == 0
    assert rep.meta["rejected_sessions"] >= 1
    assert rep.error_sessions >= 1
    assert rep.completed_sessions >= 1


@pytest.mark.parametrize(
    "mode,expected_und,expected_gen",
    (
        ("static_fission", 4, 4),
        ("static_fission_kvswap", 4, 4),
        ("static_2u6g_kvswap", 2, 6),
        ("static_4u4g_kvswap", 4, 4),
        ("static_6u2g_kvswap", 6, 2),
    ),
)
def test_static_fission_splits_and_state_ship_offline(mode: str, expected_und: int, expected_gen: int) -> None:
    suite = _make_mini_suite(4)
    cfg = BaselineRunConfig(
        policy_name=mode,
        model_family="synthetic",
        num_gpus=8,
        gpus_per_node=8,
        think_range_s=(0.01, 0.01),
    )
    rep = run_isolated_baseline(
        cfg, suite, in_memory=True, pipeline_factory=lambda _r, _role: _FakeStockPipeline()
    )
    assert rep.oom_sessions == 0 and rep.error_sessions == 0
    assert rep.completed_sessions == 4 and rep.total_sessions == 4
    w_stats = rep.meta["worker_stats"]
    assert sum(1 for w in w_stats if w["role"] == "und") == expected_und
    assert sum(1 for w in w_stats if w["role"] == "gen") == expected_gen
    assert rep.meta["state_ships_total"] >= 4


def test_prism_kvcached_simulated_2mib_balloon_and_eviction() -> None:
    # 6 MiB budget = 3 pages of 2 MiB; test commit -> balloon_out -> balloon_in + pressure eviction.
    pool = KvcachedBalloonPool(device_index=0, rank=0, max_va_gib=0.125, slot_va_mib=16, budget_limit_mib=6.0, simulated=True)
    try:
        c1 = pool.create_cache("s1", num_layers=2)
        payload_1a = b"A" * (1200 * 1024)
        payload_1b = b"B" * (1200 * 1024)
        c1.key_cache[0] = payload_1a
        c1.value_cache[0] = payload_1b
        used1 = c1.commit_to_vmm()
        assert used1 >= len(payload_1a) + len(payload_1b)
        assert pool.mapped_pages_current == 2  # ~2.4 MiB -> 2 x 2 MiB pages

        # Verify deepcopy returns an independent plain NaiveCache without copying the VMM pool.
        import copy

        cloned = copy.deepcopy(c1)
        assert cloned is not c1 and not hasattr(cloned, "pool")
        assert cloned.key_cache[0] == payload_1a

        # Balloon out returns all 2 MiB pages to pool while preserving bytes in host backup.
        freed = c1.balloon_out()
        assert freed == 4 * 1024 * 1024
        assert pool.mapped_pages_current == 0
        assert c1.key_cache[0] is None

        # Balloon in restores exact bytes.
        restored = c1.balloon_in()
        assert restored == used1
        assert pool.mapped_pages_current == 2
        assert c1.key_cache[0] == payload_1a
        assert c1.value_cache[0] == payload_1b

        # Allocate second session needing 2 pages (4 MiB); 2+2=4 > 3-page budget -> auto-evicts unpinned s1!
        c2 = pool.create_cache("s2", num_layers=2)
        c2.key_cache[0] = b"C" * (2500 * 1024)
        c2.commit_to_vmm()
        assert pool.mapped_pages_current == 2
        assert pool.evictions_pressure >= 1

        c1.release()
        c2.release()
        assert pool.mapped_pages_current == 0
    finally:
        pool.shutdown()

    # Verify lazy VA slot recycling supports many more live sessions than physical resident slots.
    pool2 = KvcachedBalloonPool(device_index=0, rank=0, max_va_gib=0.0625, slot_va_mib=16, simulated=True)
    try:
        assert pool2.num_slots == 4
        caches = []
        payloads = []
        for i in range(12):
            c = pool2.create_cache(f"many_{i}", num_layers=1)
            data = bytes([i + 1]) * (300 * 1024)
            c.key_cache[0] = data
            c.commit_to_vmm()
            caches.append(c)
            payloads.append(data)
        assert pool2.evictions_pressure >= 8
        # Ballooning back in the earliest evicted session restores exact bytes cleanly.
        caches[0].balloon_in()
        assert caches[0].key_cache[0] == payloads[0]
        for c in caches:
            c.release()
        assert pool2.mapped_pages_current == 0
    finally:
        pool2.shutdown()


def test_prism_driver_offline_kvpr_placement() -> None:
    suite = _make_mini_suite(8, arrival_gap_s=0.0)
    pipes = [_FakeStockPipeline(step_sleep_s=0.005) for _ in range(4)]
    cfg = BaselineRunConfig(
        policy_name="prism",
        model_family="synthetic",
        num_gpus=4,
        gpus_per_node=4,
        think_range_s=(0.02, 0.02),
    )
    rep = run_isolated_baseline(
        cfg, suite, in_memory=True, pipeline_factory=lambda r: pipes[r]
    )
    assert rep.policy_name == "prism"
    assert rep.oom_sessions == 0 and rep.error_sessions == 0
    assert rep.completed_sessions == 8 and rep.total_sessions == 8
    w_stats = rep.meta.get("worker_stats") or []
    assert w_stats and all(float(w.get("kvcached_slot_va_mib", 0.0)) >= 2048.0 for w in w_stats)
    assert all(int(w.get("kvcached_num_slots", 0)) >= 8 for w in w_stats)
    # KVPR must balance concurrent sessions across all 4 GPUs instead of herding onto one rank.
    assert all(p.ar_calls >= 1 for p in pipes)


def test_tetriserve_real_dyn_step_scheduler_and_step_yield_offline() -> None:
    if importlib.util.find_spec("networkx") is None or importlib.util.find_spec("torch") is None:
        pytest.skip("networkx and torch required to instantiate vendored TetriServe DynStepScheduler")

    # Session 0 runs a multi-step DiT (6 steps x 20ms = 120ms); Session 1 arrives at 25ms with urgent AR
    # on the same single GPU -> must preempt cleanly at a DiT step boundary!
    sessions = [
        SessionSpec(
            "ts_dit",
            "multiturn_edit",
            "ts_test",
            0.0,
            (TurnSpec(0, "dit_t2i", "Alpine cabin", height=512, width=512, dit_steps=6),),
        ),
        SessionSpec(
            "ts_ar",
            "multi_image_vqa",
            "ts_test",
            0.025,
            (TurnSpec(0, "ar_only", "Urgent interactive query", max_ar_tokens=8),),
        ),
    ]
    suite = WorkloadSuite("ts_step_yield", "unit", 2.0, sessions, warmup_s=0.0, steady_s=0.0, cooldown_s=0.0, arrival_duration_s=0.2)
    cfg = BaselineRunConfig(
        policy_name="tetriserve",
        model_family="synthetic",
        num_gpus=1,
        gpus_per_node=1,
        think_range_s=(0.0, 0.0),
    )
    rep = run_isolated_baseline(
        cfg, suite, in_memory=True, pipeline_factory=lambda _r: _FakeStockPipeline(step_sleep_s=0.02)
    )
    assert rep.policy_name == "tetriserve"
    assert rep.oom_sessions == 0 and rep.error_sessions == 0
    assert rep.completed_sessions == 2
    assert rep.meta["tetriserve_dp_calls"] >= 1
    assert rep.meta["tetriserve_blocks_planned"] >= 1
    assert rep.meta["step_boundary_ar_yields_total"] >= 1


def test_vllm_omni_sse_http_parser_and_async_driver_offline() -> None:
    class _MockVllmHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if "text" in (body.get("modalities") or []):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok in ("Hello", " alpine", " world"):
                    chunk = {"choices": [{"delta": {"content": tok}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.005)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            resp = {
                "choices": [{"message": {"content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}}]
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockVllmHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        ar = _http_post_chat_sync(url, {"messages": [], "modalities": ["text"], "stream": True}, stream_sse=True)
        assert ar["status"] == "ok"
        assert ar["text"] == "Hello alpine world"
        assert len(ar["tpots_ms"]) == 2 and ar["ttft_ms"] >= 0.0

        dit = _http_post_chat_sync(url, {"messages": [], "modalities": ["image"]}, stream_sse=False)
        assert dit["status"] == "ok"
        assert str(dit["image_url"]).startswith("data:image/png;base64,")
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify both vllm_omni & vllm_omni_twostage through unified runner + SHM log parser.
    suite = _make_mini_suite(4)
    for pol in ("vllm_omni", "vllm_omni_twostage"):
        cfg = BaselineRunConfig(policy_name=pol, model_family="synthetic", num_gpus=4, gpus_per_node=4, think_range_s=(0.01, 0.01))
        rep = run_isolated_baseline(cfg, suite)
        assert rep.policy_name == pol
        assert rep.oom_sessions == 0 and rep.error_sessions == 0
        assert rep.completed_sessions == 4 and rep.total_sessions == 4

    parsed = parse_kv_transfer_log(
        "INFO KV cache serialized for req-1 in 215.5 ms\n"
        "INFO KV transfer OK: req-1, 104857600 bytes across shm, 0.42s\n"
    )
    assert parsed["transfer_count"] == 1
    assert parsed["total_transfer_mib"] == 100.0
    assert parsed["total_serialize_seconds"] == pytest.approx(0.2155, abs=1e-4)


def test_cpu_kv_swap_manager_noop_clean_without_tensors() -> None:
    mgr = CpuKvSwapManager(device="cpu", enabled=True)
    ctx = VanillaSessionCtx(past_key_values=StockNaiveCache(2))
    mgr.register("c0", ctx)
    assert mgr.swap_out("c0") == 0
    assert mgr.swap_in("c0") == 0
    mgr.unregister("c0")


def test_multinode_baseline_tcp_hub_2x2_offline() -> None:
    from baselines.common.multinode_pool import BaselineMultinodeHub, run_baseline_worker_daemon
    from baselines.static_fission.driver import resolve_static_fission_ranks

    # Verify 16-GPU Static-Fission rank split (4U:4G on each 8-GPU node).
    und16, gen16 = resolve_static_fission_ranks("static_fission_kvswap", 16)
    assert len(und16) == 8 and len(gen16) == 8
    assert sum(1 for r in und16 if r < 8) == 4 and sum(1 for r in und16 if r >= 8) == 4

    hub = BaselineMultinodeHub(num_nodes=2, gpus_per_node=2, port=0, advertise_host="127.0.0.1")
    daemon_res: dict[str, Any] = {}
    daemon_err: list[BaseException] = []

    def _run_daemon() -> None:
        try:
            daemon_res.update(
                run_baseline_worker_daemon(
                    master_addr="127.0.0.1",
                    port=hub.bound_port,
                    node_rank=1,
                    num_nodes=2,
                    gpus_per_node=2,
                    connect_timeout_s=15.0,
                    pipeline_factory=lambda _r: _FakeStockPipeline(step_sleep_s=0.005),
                )
            )
        except BaseException as exc:
            daemon_err.append(exc)

    th = threading.Thread(target=_run_daemon, daemon=True)
    th.start()
    try:
        hub.wait_for_remote_nodes()
        suite = _make_mini_suite(8, arrival_gap_s=0.0)
        pols = ["mono_kvswap", "prism"]
        if importlib.util.find_spec("networkx") is not None and importlib.util.find_spec("torch") is not None:
            pols.append("tetriserve")
        for pol in pols:
            cfg = BaselineRunConfig(
                policy_name=pol,
                model_family="synthetic",
                num_gpus=4,
                gpus_per_node=2,
                think_range_s=(0.01, 0.01),
            )
            rep = run_isolated_baseline(
                cfg,
                suite,
                in_memory=True,
                pipeline_factory=lambda _r: _FakeStockPipeline(step_sleep_s=0.005),
                multinode_hub=hub,
            )
            assert rep.policy_name == pol
            assert rep.num_gpus == 4
            assert rep.oom_sessions == 0 and rep.error_sessions == 0
            assert rep.completed_sessions == 8 and rep.total_sessions == 8
            w_stats = rep.meta.get("worker_stats") or []
            assert len(w_stats) == 4
            assert {int(w["rank"]) for w in w_stats} == {0, 1, 2, 3}
    finally:
        hub.close()
        th.join(timeout=10.0)

    assert not daemon_err, f"remote baseline daemon error: {daemon_err[0]}"
    assert daemon_res.get("status") == "ok"
    assert int(daemon_res.get("pools_served", 0)) == len(pols)
