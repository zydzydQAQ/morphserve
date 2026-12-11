"""AST isolation contracts (`bench/baselines/` + `runtime/vllm_bridge.py`) and offline baseline driver tests."""

from __future__ import annotations

import ast
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from bench.baselines import BASELINE_POLICIES, POLICY_ALIASES, canonical_baseline_name
from bench.baselines.harness import BaselineRunConfig, CpuKvSwapManager
from bench.baselines.kvcached_store import KvcachedBalloonPool
from bench.baselines.multinode_pool import BaselineMultinodeHub, run_baseline_worker_daemon
from bench.baselines.runner import run_isolated_baseline
from bench.baselines.static_fission import resolve_static_fission_ranks
from bench.baselines.vanilla_models import StockNaiveCache, VanillaSessionCtx
from bench.baselines.vllm_omni import _http_post_chat_sync, parse_kv_transfer_log
from bench.policies import build_policy
from bench.workloads import WorkloadSuite
from crossfade.protocol import SessionSpec, TurnSpec

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINES_DIR = REPO_ROOT / "bench" / "baselines"
RUNTIME_DIR = REPO_ROOT / "runtime"

ALLOWED_CROSSFADE_MODULES: frozenset[str] = frozenset({
    "crossfade.protocol",
    "crossfade.telemetry",
})


def _collect_imports(py_file: Path) -> list[tuple[int, str]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.append((node.lineno, node.module))
    return found


def test_baselines_ast_zero_crossfade_engine_imports() -> None:
    """NO file under `bench/baselines/` may import any Crossfade engine/runtime/control/vmm/config module."""
    py_files = sorted(BASELINES_DIR.rglob("*.py"))
    assert len(py_files) >= 10, f"expected isolated baseline modules under {BASELINES_DIR}, found {len(py_files)}"

    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        for lineno, mod in _collect_imports(py_file):
            if mod in ALLOWED_CROSSFADE_MODULES:
                continue
            if mod == "crossfade" or mod.startswith("crossfade.") or mod == "morphserve" or mod.startswith("morphserve."):
                violations.append(f"{rel}:{lineno}: forbidden import `{mod}`")
    assert not violations, "BASELINE ISOLATION VIOLATION:\n" + "\n".join(violations)


def test_vllm_omni_imports_strictly_quarantined_in_runtime() -> None:
    """Ensure `runtime/vllm_bridge.py` is the SOLE file under `runtime/` importing `vllm`/`vllm_omni`."""
    violators: list[str] = []
    for py_file in sorted(RUNTIME_DIR.glob("*.py")):
        if py_file.name == "vllm_bridge.py":
            continue
        for lineno, mod in _collect_imports(py_file):
            if mod in ("vllm", "vllm_omni") or mod.startswith(("vllm.", "vllm_omni.")):
                violators.append(f"{py_file.name}:{lineno}:{mod}")
    assert violators == []


@pytest.mark.parametrize(
    "banned_name",
    (
        "monolithic_dp",
        "monolithic_kv_swap",
        "static_nccl_fission",
        "twostage_shm",
        "prism_tetriserve_coloc",
        "naive_host_offload",
        "static_2und_6gen",
        "static_4und_4gen",
        "static_6und_2gen",
    ),
)
def test_crossfade_build_policy_rejects_removed_baselines(banned_name: str) -> None:
    with pytest.raises(ValueError, match="banned from CrossfadeOrchestrator"):
        build_policy(banned_name, num_gpus=8)


def test_vendored_upstream_repos_and_provenance_present() -> None:
    assert (REPO_ROOT / "third_party" / "PROVENANCE.md").is_file()
    assert (REPO_ROOT / "third_party" / "kvcached" / "kvcached" / "vmm_ops.py").is_file()
    assert (REPO_ROOT / "third_party" / "kvcached" / "setup.py").is_file()
    assert (REPO_ROOT / "third_party" / "tetriserve" / "tetriserve" / "scheduler" / "dyn_step_scheduler.py").is_file()


class _FakeStockPipeline:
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
        name="offline_mini", trace_source="unit_test", base_qps=1.0, sessions=sessions,
        warmup_s=0.0, steady_s=0.0, cooldown_s=0.0, arrival_duration_s=max(0.1, num_sessions * arrival_gap_s),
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
    cfg = BaselineRunConfig(policy_name=mode, model_family="synthetic", num_gpus=2, gpus_per_node=2, think_range_s=(0.02, 0.02))
    rep = run_isolated_baseline(cfg, suite, in_memory=True, pipeline_factory=lambda _r: _FakeStockPipeline())
    assert rep.policy_name == mode and rep.oom_sessions == 0 and rep.error_sessions == 0
    assert rep.completed_sessions == 4 and rep.total_sessions == 4


def test_graceful_adm_rejects_cleanly_without_oom() -> None:
    suite = _make_mini_suite(6, arrival_gap_s=0.0, dit_steps=3)
    cfg = BaselineRunConfig(
        policy_name="graceful_adm", model_family="synthetic", num_gpus=1, gpus_per_node=1,
        think_range_s=(0.0, 0.0), extra={"graceful_max_sessions_per_gpu": 1, "graceful_min_free_mib": 1.0},
    )
    rep = run_isolated_baseline(cfg, suite, in_memory=True, pipeline_factory=lambda _r: _FakeStockPipeline(step_sleep_s=0.015))
    assert rep.oom_sessions == 0 and rep.meta["rejected_sessions"] >= 1
    assert rep.error_sessions >= 1 and rep.completed_sessions >= 1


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
    cfg = BaselineRunConfig(policy_name=mode, model_family="synthetic", num_gpus=8, gpus_per_node=8, think_range_s=(0.01, 0.01))
    rep = run_isolated_baseline(cfg, suite, in_memory=True, pipeline_factory=lambda _r, _role: _FakeStockPipeline())
    assert rep.oom_sessions == 0 and rep.error_sessions == 0 and rep.completed_sessions == 4
    w_stats = rep.meta["worker_stats"]
    assert sum(1 for w in w_stats if w["role"] == "und") == expected_und
    assert sum(1 for w in w_stats if w["role"] == "gen") == expected_gen
    assert rep.meta["state_ships_total"] >= 4


def test_prism_kvcached_simulated_2mib_balloon_and_kvpr_placement() -> None:
    pool = KvcachedBalloonPool(device_index=0, rank=0, max_va_gib=0.125, slot_va_mib=16, budget_limit_mib=6.0, simulated=True)
    try:
        c1 = pool.create_cache("s1", num_layers=2)
        p1a, p1b = b"A" * (1200 * 1024), b"B" * (1200 * 1024)
        c1.key_cache[0], c1.value_cache[0] = p1a, p1b
        used1 = c1.commit_to_vmm()
        assert used1 >= len(p1a) + len(p1b) and pool.mapped_pages_current == 2

        cloned = copy.deepcopy(c1)
        assert cloned is not c1 and not hasattr(cloned, "pool") and cloned.key_cache[0] == p1a

        assert c1.balloon_out() == 4 * 1024 * 1024 and pool.mapped_pages_current == 0 and c1.key_cache[0] is None
        assert c1.balloon_in() == used1 and pool.mapped_pages_current == 2 and c1.key_cache[0] == p1a and c1.value_cache[0] == p1b

        c2 = pool.create_cache("s2", num_layers=2)
        c2.key_cache[0] = b"C" * (2500 * 1024)
        c2.commit_to_vmm()
        assert pool.mapped_pages_current == 2 and pool.evictions_pressure >= 1
        c1.release()
        c2.release()
        assert pool.mapped_pages_current == 0
    finally:
        pool.shutdown()

    pool2 = KvcachedBalloonPool(device_index=0, rank=0, max_va_gib=0.0625, slot_va_mib=16, simulated=True)
    try:
        assert pool2.num_slots == 4
        caches, payloads = [], []
        for i in range(12):
            c = pool2.create_cache(f"many_{i}", num_layers=1)
            data = bytes([i + 1]) * (300 * 1024)
            c.key_cache[0] = data
            c.commit_to_vmm()
            caches.append(c)
            payloads.append(data)
        assert pool2.evictions_pressure >= 8
        caches[0].balloon_in()
        assert caches[0].key_cache[0] == payloads[0]
        for c in caches:
            c.release()
        assert pool2.mapped_pages_current == 0
    finally:
        pool2.shutdown()

    suite = _make_mini_suite(8, arrival_gap_s=0.0)
    pipes = [_FakeStockPipeline(step_sleep_s=0.005) for _ in range(4)]
    cfg = BaselineRunConfig(policy_name="prism", model_family="synthetic", num_gpus=4, gpus_per_node=4, think_range_s=(0.02, 0.02))
    rep = run_isolated_baseline(cfg, suite, in_memory=True, pipeline_factory=lambda r: pipes[r])
    assert rep.policy_name == "prism" and rep.oom_sessions == 0 and rep.error_sessions == 0 and rep.completed_sessions == 8
    w_stats = rep.meta.get("worker_stats") or []
    assert w_stats and all(float(w.get("kvcached_slot_va_mib", 0.0)) >= 2048.0 for w in w_stats)
    assert all(int(w.get("kvcached_num_slots", 0)) >= 8 for w in w_stats)
    assert all(p.ar_calls >= 1 for p in pipes)


def test_tetriserve_real_dyn_step_scheduler_and_step_yield_offline() -> None:
    if any(importlib.util.find_spec(m) is None for m in ("networkx", "torch", "diffusers")):
        pytest.skip("networkx, torch, and diffusers required to instantiate vendored TetriServe DynStepScheduler")
    sessions = [
        SessionSpec("ts_dit", "multiturn_edit", "ts_test", 0.0, (TurnSpec(0, "dit_t2i", "Alpine cabin", height=512, width=512, dit_steps=6),)),
        SessionSpec("ts_ar", "multi_image_vqa", "ts_test", 0.025, (TurnSpec(0, "ar_only", "Urgent interactive query", max_ar_tokens=8),)),
    ]
    suite = WorkloadSuite("ts_step_yield", "unit", 2.0, sessions, warmup_s=0.0, steady_s=0.0, cooldown_s=0.0, arrival_duration_s=0.2)
    cfg = BaselineRunConfig(policy_name="tetriserve", model_family="synthetic", num_gpus=1, gpus_per_node=1, think_range_s=(0.0, 0.0))
    rep = run_isolated_baseline(cfg, suite, in_memory=True, pipeline_factory=lambda _r: _FakeStockPipeline(step_sleep_s=0.02))
    assert rep.policy_name == "tetriserve" and rep.oom_sessions == 0 and rep.error_sessions == 0 and rep.completed_sessions == 2
    assert rep.meta["tetriserve_dp_calls"] >= 1 and rep.meta["tetriserve_blocks_planned"] >= 1 and rep.meta["step_boundary_ar_yields_total"] >= 1


def test_vllm_omni_sse_http_parser_and_cpu_kv_swap_offline() -> None:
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
                    self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': tok}}]})}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.005)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            raw = json.dumps({"choices": [{"message": {"content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockVllmHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
        ar = _http_post_chat_sync(url, {"messages": [], "modalities": ["text"], "stream": True}, stream_sse=True)
        assert ar["status"] == "ok" and ar["text"] == "Hello alpine world" and len(ar["tpots_ms"]) == 2
        dit = _http_post_chat_sync(url, {"messages": [], "modalities": ["image"]}, stream_sse=False)
        assert dit["status"] == "ok" and str(dit["image_url"]).startswith("data:image/png;base64,")
    finally:
        srv.shutdown()
        srv.server_close()

    suite = _make_mini_suite(4)
    for pol in ("vllm_omni", "vllm_omni_twostage"):
        cfg = BaselineRunConfig(policy_name=pol, model_family="synthetic", num_gpus=4, gpus_per_node=4, think_range_s=(0.01, 0.01))
        rep = run_isolated_baseline(cfg, suite)
        assert rep.policy_name == pol and rep.oom_sessions == 0 and rep.error_sessions == 0 and rep.completed_sessions == 4

    parsed = parse_kv_transfer_log(
        "INFO KV cache serialized for req-1 in 215.5 ms\n"
        "INFO KV transfer OK: req-1, 104857600 bytes across shm, 0.42s\n"
    )
    assert parsed["transfer_count"] == 1 and parsed["total_transfer_mib"] == 100.0
    assert parsed["total_serialize_seconds"] == pytest.approx(0.2155, abs=1e-4)

    mgr = CpuKvSwapManager(device="cpu", enabled=True)
    mgr.register("c0", VanillaSessionCtx(past_key_values=StockNaiveCache(2)))
    assert mgr.swap_out("c0") == 0 and mgr.swap_in("c0") == 0
    mgr.unregister("c0")


def test_multinode_baseline_tcp_hub_2x2_offline() -> None:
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
                    master_addr="127.0.0.1", port=hub.bound_port, node_rank=1, num_nodes=2,
                    gpus_per_node=2, connect_timeout_s=15.0,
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
        if all(importlib.util.find_spec(m) is not None for m in ("networkx", "torch", "diffusers")):
            pols.append("tetriserve")
        for pol in pols:
            cfg = BaselineRunConfig(policy_name=pol, model_family="synthetic", num_gpus=4, gpus_per_node=2, think_range_s=(0.01, 0.01))
            rep = run_isolated_baseline(
                cfg, suite, in_memory=True,
                pipeline_factory=lambda _r: _FakeStockPipeline(step_sleep_s=0.005), multinode_hub=hub,
            )
            assert rep.policy_name == pol and rep.num_gpus == 4 and rep.oom_sessions == 0 and rep.error_sessions == 0 and rep.completed_sessions == 8
            w_stats = rep.meta.get("worker_stats") or []
            assert len(w_stats) == 4 and {int(w["rank"]) for w in w_stats} == {0, 1, 2, 3}
    finally:
        hub.close()
        th.join(timeout=10.0)

    assert not daemon_err, f"remote baseline daemon error: {daemon_err[0]}"
    assert daemon_res.get("status") == "ok" and int(daemon_res.get("pools_served", 0)) == len(pols)
