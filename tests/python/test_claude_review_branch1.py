"""Unit tests for Branch-1 Claude review fixes:
1. Prism+TetriServe 35 GiB (2048 MiB fine KV, <= 35,840 MiB NVML) & 40 GB (1024 MiB floor) fairness.
2. Telemetry separation & transparency (`path_b_weight_morphs` vs `transient_expert_reloads` + `vmm_expert_reload_layers`).
3. 12 GiB InternVL-U modality-sticky batching / eviction hysteresis + `graceful_admission_coloc` baseline & fair SLO denominator.
4. First-class exposure of `static_nccl_fission_kvswap` and `graceful_admission_coloc` in presets & benchmark CLIs.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import pytest

from morphserve.bench import run_phase2_bagel_main, validate_phase2_internvl_u
from morphserve.bench.harness import (
    compact_report_dict,
    compute_phase_breakdown,
    compute_quadrant_breakdown,
    compute_sustainable_qps_summary,
)
from morphserve.engine.cluster_engine import MorphServeClusterEngine
from morphserve.engine.config import (
    EnginePolicyConfig,
    SELECTABLE_POLICIES,
    VALID_POLICIES,
    VARIANT_POLICIES,
    WorkerBudgetPlanner,
    is_valid_policy_name,
)
from morphserve.engine.gpu_scheduler import MemorySlackGpuLock
from morphserve.engine.workload import InterleavedSession, InterleavedTurn, WorkloadSuite

MIB = 1024**2
GIB = 1024**3


# ---------------------------------------------------------------------------
# Item 1: Prism+TetriServe 35 GiB & 40 GB Fairness
# ---------------------------------------------------------------------------


def test_prism_35gib_budget_planner_and_40gb_floor_contract() -> None:
    """Verify Prism+TetriServe gets 2048 MiB fine KV at 35 GiB (strictly <= 35,840 MiB NVML)
    while retaining 1024 MiB at 34 GiB and 512 MiB below 32 GiB."""
    for preset in ("prism_tetriserve_coloc", "graceful_admission_coloc"):
        ov35, bud35 = WorkerBudgetPlanner.compute_bagel_quota_overrides(preset, num_gpus=8, constrained_gib=35.0)
        assert ov35["super_pool_mib"] == 0
        assert ov35["fine_kv_pool_mib"] == 2048
        assert ov35["allow_vmm_overflow"] is False
        assert bud35["vmm_physical_pool_mib"] == 2048.0
        assert bud35["cuda_nccl_reserve_mib"] == 1408.0
        assert bud35["runtime_pytorch_budget_mib"] == pytest.approx(32384.0, abs=1e-3)
        assert bud35["runtime_total_nvml_budget_mib"] == pytest.approx(35840.0, abs=1e-3)
        assert (
            bud35["vmm_physical_pool_mib"] + bud35["runtime_pytorch_budget_mib"] + bud35["cuda_nccl_reserve_mib"]
        ) == pytest.approx(35840.0, abs=1e-3)

        ov34, bud34 = WorkerBudgetPlanner.compute_bagel_quota_overrides(preset, num_gpus=8, constrained_gib=34.0)
        assert ov34["fine_kv_pool_mib"] == 1024
        assert bud34["runtime_total_nvml_budget_mib"] == pytest.approx(34816.0, abs=1e-3)

        ov31, _ = WorkerBudgetPlanner.compute_bagel_quota_overrides(preset, num_gpus=8, constrained_gib=31.0)
        assert ov31["fine_kv_pool_mib"] == 512

    # 12 GiB InternVL-U overrides for `graceful_admission_coloc` match `prism_tetriserve_coloc` (no TriPool paging).
    iv_ov_p, iv_bud_p = WorkerBudgetPlanner.compute_internvlu_quota_overrides(
        "prism_tetriserve_coloc", num_gpus=8, vendor_dir="/tmp/v", constrained_gib=12.0, total_gpu_gib=40.0
    )
    iv_ov_g, iv_bud_g = WorkerBudgetPlanner.compute_internvlu_quota_overrides(
        "graceful_admission_coloc", num_gpus=8, vendor_dir="/tmp/v", constrained_gib=12.0, total_gpu_gib=40.0
    )
    assert iv_ov_g == iv_ov_p
    assert iv_bud_g == iv_bud_p
    assert iv_bud_g["vmm_physical_pool_mib"] == 0.0


def test_bagel_adapter_prism_40gb_floor_and_35gib_2048_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `BagelCPTGAdapter.bind_runtime_resources` sets 1024 MiB floor on 40 GB Prism
    and allows 2048 MiB fine KV on 35 GiB Prism without clamping back down to 1024 MiB."""
    torch = pytest.importorskip("torch")
    import morphserve.models.bagel_adapter as ba_mod

    captured: list[dict[str, Any]] = []

    class _FakeVmm:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(dict(kwargs))
            self.allow_overflow = bool(kwargs.get("allow_overflow", False))

        def stats_dict(self) -> dict[str, Any]:
            tot = (int(captured[-1]["super_pool_mib"]) + int(captured[-1]["fine_kv_pool_mib"])) * MIB
            return {"pool_total_bytes": tot, "pool_free_bytes": tot, "kv_free_bytes": tot}

    monkeypatch.setattr(ba_mod, "TriPoolVMM", _FakeVmm)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (11800 * MIB, 40442 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 28672 * MIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: 28672 * MIB)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda dev=None: 28672 * MIB)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda frac, dev=None: None)

    def _make_stub_adapter(pol: EnginePolicyConfig) -> ba_mod.BagelCPTGAdapter:
        ad = ba_mod.BagelCPTGAdapter.__new__(ba_mod.BagelCPTGAdapter)
        ad.rank = 0
        ad.cuda_device_index = 0
        ad.policy = pol
        ad.role = pol.role_of(0)
        ad._init_gpu_lifecycle_state()
        ad.device = torch.device("cuda:0")
        ad.pipeline = SimpleNamespace(bagel=None)
        ad.interceptor = SimpleNamespace(enable_shared_prefix_cfg=lambda **kw: None, set_batch_invariant_decode=lambda v: None)
        ad.sched = None
        ad._ensure_nvml_poller = lambda: None  # type: ignore[method-assign]
        ad._update_hwm = lambda: None  # type: ignore[method-assign]
        return ad

    # 40 GB unconstrained Prism -> 1024 MiB fine floor (raised from 512 MiB)
    pol40 = EnginePolicyConfig.from_preset("prism_tetriserve_coloc", num_gpus=8, preemption_mode="non_preemptive")
    ad40 = _make_stub_adapter(pol40)
    ad40.bind_runtime_resources()
    assert ad40._memory_plan["quota_constrained"] is False
    assert ad40._memory_plan["fine_kv_pool_mib"] == 1024
    assert captured[-1]["fine_kv_pool_mib"] == 1024

    # 35 GiB constrained Prism -> 2048 MiB fine pool, strictly <= 35,840 MiB NVML
    ov35, _ = WorkerBudgetPlanner.compute_bagel_quota_overrides("prism_tetriserve_coloc", num_gpus=8, constrained_gib=35.0)
    pol35 = EnginePolicyConfig.from_preset("prism_tetriserve_coloc", num_gpus=8, preemption_mode="non_preemptive", **ov35)
    ad35 = _make_stub_adapter(pol35)
    ad35.bind_runtime_resources()
    assert ad35._memory_plan["quota_constrained"] is True
    assert ad35._memory_plan["fine_kv_pool_mib"] == 2048
    assert ad35._memory_plan["pytorch_cap_mib"] == pytest.approx(32384.0, abs=0.1)
    assert captured[-1]["fine_kv_pool_mib"] == 2048
    assert captured[-1]["allow_overflow"] is False


# ---------------------------------------------------------------------------
# Item 2: Telemetry Separation (`path_b_weight_morphs` vs `transient_expert_reloads`)
# ---------------------------------------------------------------------------


class _MockFleet:
    """Minimal in-memory `WorkerFleet` stub for deterministic coordinator & telemetry tests."""

    def __init__(
        self,
        num_gpus: int,
        *,
        init_kv_free_bytes: int,
        init_alpha: float = 1.0,
        worker_stats_override: dict[str, Any] | None = None,
        dit_res_override: dict[str, Any] | None = None,
    ) -> None:
        self.num_gpus = int(num_gpus)
        self.init_kv_free_bytes = int(init_kv_free_bytes)
        self.init_alpha = float(init_alpha)
        self.worker_stats_override = dict(worker_stats_override or {})
        self.dit_res_override = dict(dit_res_override or {})
        self._on_ack: Any = None
        self.sent_ops: list[tuple[int, str, dict[str, Any]]] = []

    def start(self, on_ack: Any, on_worker_fault: Any = None) -> dict[str, Any]:
        self._on_ack = on_ack
        return {
            "host_shmem_delta_gib": 0.0,
            "workers": {
                g: {
                    "resident_alpha": self.init_alpha,
                    "kv_free_bytes": self.init_kv_free_bytes,
                    "supports_stream_transfer": False,
                }
                for g in range(self.num_gpus)
            },
        }

    def send(self, rank: int, payload: dict[str, Any]) -> None:
        op = str(payload.get("op", ""))
        cmd_id = payload.get("cmd_id")
        self.sent_ops.append((int(rank), op, dict(payload)))
        if cmd_id is None or self._on_ack is None:
            return
        base = {
            "cmd_id": cmd_id,
            "rank": int(rank),
            "status": "ok",
            "resident_alpha": self.init_alpha,
            "kv_free_bytes": self.init_kv_free_bytes,
        }
        if op == "RESET_SUITE":
            self._on_ack(base)
        elif op in ("EXEC_AR", "EXEC_AR_PREEMPT"):
            self._on_ack({
                **base,
                "text": "mock_ar",
                "tokens": 4,
                "ttft_ms": 25.0,
                "tpots_ms": [12.0, 12.0, 12.0],
                "kv_bytes": 16 * MIB,
                "preempted_mid_dit": op == "EXEC_AR_PREEMPT",
            })
        elif op == "PREP_DIT":
            self._on_ack({**base, "kv_bytes": 24 * MIB})
        elif op == "EXEC_DIT":
            self._on_ack({
                **base,
                "ctx_id": str(payload.get("ctx_id", "")),
                "elapsed_ms": 120.0,
                "h2d_weight_ms": 0.0,
                "loaded_layers": 0,
                "h2d_weight_bytes": 0,
                "vae_ms": 15.0,
                "preempt_yield_ms": 0.0,
                "kv_bytes": 24 * MIB,
                "yield_count": 0,
                **self.dit_res_override,
            })
        elif op == "GET_STATS":
            stats = {
                **base,
                "oom_count": 0,
                "peak_reserved_mib": 10000.0,
                "combined_physical_mib": 10000.0,
                "nvml_peak_used_mib": 10000.0,
                "peak_nvml_used_mib": 10000.0,
                "pytorch_reserved_mib": 10000.0,
                "vmm_physical_pool_mib": 0.0,
                "vmm_stats": {},
            }
            if int(rank) == 0:
                stats.update(self.worker_stats_override)
            self._on_ack(stats)
        else:
            self._on_ack(base)

    def shutdown(self) -> None:
        return None


def test_telemetry_separates_path_b_morphs_and_transient_expert_reloads(tmp_path: Path) -> None:
    """When background post-VAE reload restores evicted layers (`loaded_layers == 0` at turn start),
    `path_b_weight_morphs` stays 0 while `transient_expert_reloads` & `vmm_expert_reload_layers`
    explicitly reconcile `vmm_expert_evictions_for_transient > 0` across ClusterRunReport & harness."""
    pol = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=2,
        model_family="bagel",
        inter_turn_think_s_range=(0.0, 0.0),
        steady_window_mode="session_trim",
        steady_state_trim_frac=0.0,
    )
    fleet = _MockFleet(
        2,
        init_kv_free_bytes=12 * GIB,
        init_alpha=1.0,
        dit_res_override={"loaded_layers": 0, "h2d_weight_bytes": 0, "transient_expert_reloads": 1},
        worker_stats_override={
            "transient_expert_reloads": 2,
            "vmm_expert_reload_layers": 14,
            "vmm_expert_h2d_bytes": 14 * 448 * MIB,
            "vmm_stats": {
                "expert_auto_evictions_for_transient": 14,
                "expert_prefetch_layers_completed": 14,
                "expert_h2d_bytes_total": 14 * 448 * MIB,
            },
        },
    )
    eng = MorphServeClusterEngine(policy=pol, fleet=fleet, tmp_root=tmp_path / "telem")
    eng.start()
    try:
        suite = WorkloadSuite(
            name="telem_reconcile",
            trace_source="unit",
            base_qps=1.0,
            sessions=[
                InterleavedSession(
                    session_id="s0",
                    quadrant="interleaved_co_creation",
                    source_dataset="unit",
                    arrival_offset_s=0.0,
                    phase_label="phase_a",
                    turns=[
                        InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="plan", max_ar_tokens=4),
                        InterleavedTurn(turn_idx=1, modality_plan="dit_t2i", prompt="render", height=1024, width=1024, dit_steps=4),
                    ],
                )
            ],
        )
        rep = eng.run_suite(suite, target_qps=1.0)
        assert rep.status == "ok"
        assert rep.path_b_weight_morphs == 0
        assert rep.path_b_local_hot == 1
        assert rep.vmm_expert_evictions_for_transient == 14
        assert rep.transient_expert_reloads == 2
        assert rep.vmm_expert_reload_layers == 14
        assert rep.vmm_expert_h2d_bytes == 14 * 448 * MIB

        compact = compact_report_dict(rep)
        assert compact["path_b_weight_morphs"] == 0
        assert compact["transient_expert_reloads"] == 2
        assert compact["vmm_expert_reload_layers"] == 14
        assert compact["vmm_expert_evictions_for_transient"] == 14

        pb = compute_phase_breakdown(rep.sessions, suite_sessions=suite.sessions, policy=pol)
        assert pb["phase_a"]["path_b_weight_morphs"] == 0
        assert pb["phase_a"]["transient_expert_reloads"] == 1

        sq = compute_sustainable_qps_summary([compact])["morphserve"]
        pt = sq["slo_attainment_curve"][0]
        assert pt["path_b_weight_morphs"] == 0
        assert pt["transient_expert_reloads"] == 2
        assert pt["vmm_expert_reload_layers"] == 14
        assert pt["vmm_expert_evictions_for_transient"] == 14
    finally:
        eng.shutdown()


def test_internvlu_adapter_tracks_vlm_transient_reloads() -> None:
    """Verify `InternVLUCPTGAdapter._vlm_execution_scope` records in-place VLM reload events & resets cleanly."""
    from contextlib import nullcontext
    from morphserve.models.internvl_u_adapter import InternVLUCPTGAdapter

    class _StubVmm:
        def __init__(self) -> None:
            self.res = {0: 20, 1: 12}

        def set_expert_pinned(self, eid: int, flag: bool) -> None:
            return None

        def expert_resident_count(self, eid: int) -> int:
            return self.res[eid]

        def stats_dict(self) -> dict[str, Any]:
            return {"expert_prefetch_layers_completed": 24, "expert_h2d_bytes_total": 24 * 128 * MIB}

    class _StubVlmPager:
        expert_id = 1
        num_layers = 36
        spec = SimpleNamespace(install_module_hooks=False, hook_modules=[])

        def ensure_all_resident_sync(self) -> None:
            vmm.res[1] = 36

        def generation_mode(self, **_kw: Any):
            return nullcontext()

    vmm = _StubVmm()
    ad = InternVLUCPTGAdapter.__new__(InternVLUCPTGAdapter)
    ad.rank = 0
    ad.cuda_device_index = 0
    ad.policy = EnginePolicyConfig.from_preset("morphserve", num_gpus=1, model_family="internvl_u")
    ad._init_gpu_lifecycle_state()
    ad.device = "cpu"
    ad.vmm = vmm
    ad.pager = SimpleNamespace(expert_id=0, num_layers=20, resident_alpha=lambda: 1.0)
    ad.vlm_pager = _StubVlmPager()
    ad._transient_expert_reloads = 0
    ad._transient_expert_reload_layers = 0
    ad._is_cuda_device = lambda: False  # type: ignore[method-assign]

    with ad._vlm_execution_scope():
        pass

    st = ad.memory_and_vmm_stats()
    assert st["transient_expert_reloads"] == 1
    assert st["vmm_expert_reloads_after_eviction"] == 1
    assert st["vmm_expert_reload_layers"] == 24
    assert st["vmm_expert_h2d_bytes"] == 24 * 128 * MIB

    ad.reset_peak_memory_stats()
    assert ad._transient_expert_reloads == 0
    assert ad._transient_expert_reload_layers == 0


# ---------------------------------------------------------------------------
# Item 3A: 12 GiB InternVL-U Modality-Sticky Batching / Eviction Hysteresis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_cpp", [False, True])
def test_gpu_scheduler_modality_sticky_hysteresis_and_ar_edf_override(use_cpp: bool) -> None:
    """Verify modality-sticky batching suppresses AR<->DiT ping-pong when DiT is resident (`alpha>=0.9`),
    yields immediately when an AR request's EDF slack <= threshold, and respects bounded max_streak."""
    alpha_box = {"alpha": 1.0}

    async def _run_scenario() -> None:
        lk = MemorySlackGpuLock(
            0,
            mode="memory_slack",
            modality_sticky_enabled=True,
            resident_alpha_provider=lambda _g: alpha_box["alpha"],
            modality_sticky_max_streak=2,
            modality_sticky_ar_urgent_slack_ms=1200.0,
            use_cpp=use_cpp,
        )
        try:
            # Hold lock initially as a DiT turn (streak=1).
            await lk.acquire(op_kind="dit", est_exec_ms=100.0)
            now_ms = time.perf_counter() * 1000.0
            order: list[str] = []

            async def _wait(label: str, *, op_kind: str, prio: int, dl_ms: float, est_ms: float) -> None:
                await lk.acquire(
                    op_priority=prio,
                    op_kind=op_kind,
                    slo_deadline_ms=dl_ms,
                    est_exec_ms=est_ms,
                    session_slo_intact=True,
                )
                order.append(label)
                lk.release()

            # Scenario 1 & 3: DiT resident (alpha=1.0), non-urgent AR (slack=5000ms > 1200ms) + two DiTs.
            # Streak starts at 1, max_streak=2 -> 1st queued DiT beats non-urgent AR (reaching streak=2),
            # then bounded hysteresis yields to AR before 2nd DiT!
            t_ar = asyncio.create_task(_wait("ar_relaxed", op_kind="ar", prio=0, dl_ms=now_ms + 5200.0, est_ms=200.0))
            await asyncio.sleep(0)
            t_d1 = asyncio.create_task(_wait("dit_1", op_kind="dit", prio=1, dl_ms=now_ms + 20000.0, est_ms=2000.0))
            await asyncio.sleep(0)
            t_d2 = asyncio.create_task(_wait("dit_2", op_kind="dit", prio=1, dl_ms=now_ms + 25000.0, est_ms=2000.0))
            await asyncio.sleep(0)

            lk.release()
            await asyncio.gather(t_ar, t_d1, t_d2)
            assert order == ["dit_1", "ar_relaxed", "dit_2"]
            assert lk.stats()["modality_sticky_boosts_total"] >= 1

            # Scenario 2: DiT resident (alpha=1.0), URGENT AR (slack=400ms <= 1200ms) MUST beat DiT!
            order.clear()
            await lk.acquire(op_kind="dit", est_exec_ms=100.0)
            now_ms2 = time.perf_counter() * 1000.0
            t_d_urg = asyncio.create_task(_wait("dit_wait", op_kind="dit", prio=1, dl_ms=now_ms2 + 20000.0, est_ms=2000.0))
            await asyncio.sleep(0)
            t_ar_urg = asyncio.create_task(_wait("ar_urgent", op_kind="ar", prio=0, dl_ms=now_ms2 + 600.0, est_ms=200.0))
            await asyncio.sleep(0)
            lk.release()
            await asyncio.gather(t_d_urg, t_ar_urg)
            assert order == ["ar_urgent", "dit_wait"]

            # Scenario 4: VLM/AR resident (alpha=0.0) -> AR/PREP stays batched ahead of DiT.
            order.clear()
            alpha_box["alpha"] = 0.0
            await lk.acquire(op_kind="ar", est_exec_ms=100.0)
            now_ms3 = time.perf_counter() * 1000.0
            t_dit_opp = asyncio.create_task(_wait("dit_opp", op_kind="dit", prio=0, dl_ms=now_ms3 + 15000.0, est_ms=2000.0))
            await asyncio.sleep(0)
            t_ar_same = asyncio.create_task(_wait("ar_same", op_kind="ar", prio=1, dl_ms=now_ms3 + 15000.0, est_ms=200.0))
            await asyncio.sleep(0)
            lk.release()
            await asyncio.gather(t_dit_opp, t_ar_same)
            assert order == ["ar_same", "dit_opp"]
        finally:
            lk.close()

    asyncio.run(_run_scenario())


def test_cluster_engine_enables_modality_sticky_for_12gib_internvlu() -> None:
    """Modality-sticky batching activates for quota-constrained InternVL-U MorphServe and stays off on FCFS/unconstrained."""
    pol_12g = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=8, model_family="internvl_u", gpu_memory_quota_mib=12288.0
    )
    pol_40g = EnginePolicyConfig.from_preset("morphserve", num_gpus=8, model_family="internvl_u")
    pol_fcfs = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=8, model_family="internvl_u", gpu_memory_quota_mib=12288.0, gpu_queue_mode="fcfs"
    )
    assert MorphServeClusterEngine._modality_sticky_enabled(pol_12g) is True
    assert MorphServeClusterEngine._modality_sticky_enabled(pol_40g) is False
    assert MorphServeClusterEngine._modality_sticky_enabled(pol_fcfs) is False


# ---------------------------------------------------------------------------
# Item 3B: Graceful Admission Control Baseline (`graceful_admission_coloc`)
# ---------------------------------------------------------------------------


def test_graceful_admission_coloc_rejects_oversized_turns_with_zero_oom_and_fair_slo(tmp_path: Path) -> None:
    """Verify `graceful_admission_coloc`:
    - Uses identical colocation stack to `prism_tetriserve_coloc` (no TriPool expert paging).
    - Rejects 1024px DiT turns exceeding remaining 12 GiB VRAM headroom BEFORE launching worker DiT.
    - Reports `rejected_sessions == 2`, `oom_sessions == 0`, `error_sessions == 0`, `status == "ok"`.
    - Computes `steady_joint_slo_attainment_pct` & `steady_turn_slo_attainment_pct` over ALL 4 offered sessions."""
    pol = EnginePolicyConfig.from_preset(
        "graceful_admission_coloc",
        num_gpus=2,
        model_family="internvl_u",
        gpu_memory_quota_mib=12288.0,
        inter_turn_think_s_range=(0.0, 0.0),
        steady_window_mode="session_trim",
        steady_state_trim_frac=0.0,
    )
    assert pol.enable_graceful_admission_control is True
    assert pol.use_tripool_vmm is True
    assert pol.kv_vmm_only is True
    assert pol.use_expert_pager is False
    assert pol.use_scoped_vae is False
    assert pol.preemption_mode == "step_preemptive"

    # 1600 MiB remaining safe headroom: fits AR (384 MiB) & 512px DiT (1280 MiB), rejects 1024px DiT (3072 MiB).
    fleet = _MockFleet(2, init_kv_free_bytes=1600 * MIB, init_alpha=1.0)
    eng = MorphServeClusterEngine(policy=pol, fleet=fleet, tmp_root=tmp_path / "graceful")
    eng.start()
    try:
        suite = WorkloadSuite(
            name="graceful_12gib",
            trace_source="unit",
            base_qps=1.0,
            sessions=[
                InterleavedSession(
                    session_id="ok_ar",
                    quadrant="multi_image_vqa",
                    source_dataset="unit",
                    arrival_offset_s=0.0,
                    phase_label="steady",
                    turns=[InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="q", max_ar_tokens=4)],
                ),
                InterleavedSession(
                    session_id="ok_512",
                    quadrant="interleaved_co_creation",
                    source_dataset="unit",
                    arrival_offset_s=0.01,
                    phase_label="steady",
                    turns=[
                        InterleavedTurn(turn_idx=0, modality_plan="dit_t2i", prompt="p512", height=512, width=512, dit_steps=4)
                    ],
                ),
                InterleavedSession(
                    session_id="rej_1024_direct",
                    quadrant="multiturn_edit",
                    source_dataset="unit",
                    arrival_offset_s=0.02,
                    phase_label="steady",
                    turns=[
                        InterleavedTurn(turn_idx=0, modality_plan="dit_t2i", prompt="p1024", height=1024, width=1024, dit_steps=4),
                        InterleavedTurn(turn_idx=1, modality_plan="ar_only", prompt="inspect", max_ar_tokens=4),
                    ],
                ),
                InterleavedSession(
                    session_id="rej_1024_t1",
                    quadrant="interleaved_co_creation",
                    source_dataset="unit",
                    arrival_offset_s=0.03,
                    phase_label="steady",
                    turns=[
                        InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="plan", max_ar_tokens=4),
                        InterleavedTurn(turn_idx=1, modality_plan="dit_t2i", prompt="p1024_2", height=1024, width=1024, dit_steps=4),
                    ],
                ),
            ],
        )
        rep = eng.run_suite(suite, target_qps=1.0)
        assert rep.status == "ok"
        assert rep.total_sessions == 4
        assert rep.completed_sessions == 2
        assert rep.rejected_sessions == 2
        assert rep.steady_rejected_sessions == 2
        assert rep.oom_sessions == 0
        assert rep.steady_oom_sessions == 0
        assert rep.error_sessions == 0
        # Exact same denominator of ALL 4 offered sessions -> 2/4 = 50.0%
        assert rep.steady_joint_slo_attainment_pct == pytest.approx(50.0, abs=0.1)
        assert rep.joint_slo_attainment_pct == pytest.approx(50.0, abs=0.1)
        # Planned turns = 1 + 1 + 2 + 2 = 6; ok turns = 1 + 1 + 0 + 1 = 3 -> 50.0%
        assert rep.steady_planned_turns == 6
        assert rep.steady_turn_slo_attainment_pct == pytest.approx(50.0, abs=0.1)

        # Ensure neither 1024px session ever dispatched EXEC_DIT to any worker!
        dit_dispatched_cids = {p.get("ctx_id") for _, op, p in fleet.sent_ops if op == "EXEC_DIT"}
        assert "ctx_ok_512" in dit_dispatched_cids
        assert "ctx_rej_1024_direct" not in dit_dispatched_cids
        assert "ctx_rej_1024_t1" not in dit_dispatched_cids

        # Verify harness reporting preserves rejected counts, zero OOM, and fair SLO attainment.
        compact = compact_report_dict(rep)
        assert compact["rejected_sessions"] == 2
        assert compact["steady_rejected_sessions"] == 2
        assert compact["oom_sessions"] == 0
        assert compact["error_sessions"] == 0
        assert "error_samples" not in compact

        pb = compute_phase_breakdown(rep.sessions, suite_sessions=suite.sessions, policy=pol)
        assert pb["steady"]["rejected_sessions"] == 2
        assert pb["steady"]["oom_sessions"] == 0
        assert pb["steady"]["error_sessions"] == 0
        assert pb["steady"]["joint_slo_attainment_pct"] == pytest.approx(50.0, abs=0.1)

        qb = compute_quadrant_breakdown(rep.sessions)
        assert qb["multiturn_edit"]["rejected_count"] == 1
        assert qb["interleaved_co_creation"]["rejected_count"] == 1

        sq = compute_sustainable_qps_summary([compact])["graceful_admission_coloc"]
        assert sq["total_rejected_sessions"] == 2
        assert sq["total_steady_rejected_sessions"] == 2
        assert sq["total_oom_sessions"] == 0
    finally:
        eng.shutdown()


def test_internvlu_worker_side_graceful_admission_guard() -> None:
    """Worker-side `_check_graceful_admission_dit` rejects 1024px DiT before kernel launch when headroom < 3072 MiB."""
    from morphserve.models.internvl_u_adapter import InternVLUCPTGAdapter

    ad = InternVLUCPTGAdapter.__new__(InternVLUCPTGAdapter)
    ad.rank = 0
    ad.policy = EnginePolicyConfig.from_preset(
        "graceful_admission_coloc", num_gpus=8, model_family="internvl_u", gpu_memory_quota_mib=12288.0
    )
    ad._init_gpu_lifecycle_state()
    ad.vmm = SimpleNamespace(stats_dict=lambda: {"kv_dit_headroom_bytes": 1600 * MIB, "kv_free_bytes": 1600 * MIB})
    ad._is_cuda_device = lambda: False  # type: ignore[method-assign]

    assert ad._check_graceful_admission_dit(512, 512) is None
    reason = ad._check_graceful_admission_dit(1024, 1024)
    assert reason is not None and "admission_rejected_vram_quota" in reason


# ---------------------------------------------------------------------------
# Item 4: First-Class `static_nccl_fission_kvswap` & `graceful_admission_coloc` Exposure
# ---------------------------------------------------------------------------


def test_static_nccl_fission_kvswap_and_graceful_admission_first_class_presets() -> None:
    """Verify `static_nccl_fission_kvswap` and `graceful_admission_coloc` are first-class selectable
    presets in C++ `PolicyConfig`, Python `EnginePolicyConfig`, and both benchmark CLIs."""
    assert len(VALID_POLICIES) == 7
    assert "static_nccl_fission_kvswap" in VARIANT_POLICIES
    assert "graceful_admission_coloc" in VARIANT_POLICIES
    assert "static_nccl_fission_kvswap" in SELECTABLE_POLICIES
    assert "graceful_admission_coloc" in SELECTABLE_POLICIES
    assert is_valid_policy_name("static_nccl_fission_kvswap") is True
    assert is_valid_policy_name("graceful_admission_coloc") is True
    assert is_valid_policy_name("nonexistent_policy_xyz") is False

    fiss_swap = EnginePolicyConfig.from_preset("static_nccl_fission_kvswap", num_gpus=8)
    assert fiss_swap.policy_name == "static_nccl_fission_kvswap"
    assert fiss_swap.routing_mode == "static_nccl_fission"
    assert fiss_swap.use_idle_kv_swap is True
    assert fiss_swap.enable_graceful_admission_control is False
    assert fiss_swap.static_und_ranks == (0, 1, 4, 5)
    assert fiss_swap.static_gen_ranks == (2, 3, 6, 7)
    assert EnginePolicyConfig.from_json(fiss_swap.to_json()) == fiss_swap

    graceful = EnginePolicyConfig.from_preset("graceful_admission_coloc", num_gpus=8, model_family="internvl_u")
    assert graceful.policy_name == "graceful_admission_coloc"
    assert graceful.enable_graceful_admission_control is True
    assert EnginePolicyConfig.from_json(graceful.to_json()) == graceful

    # Both benchmark CLI parsers accept both presets cleanly.
    p_bagel = run_phase2_bagel_main.build_arg_parser()
    a_bagel = p_bagel.parse_args([
        "--mode", "suite_a", "--model-dir", "/m", "--bench-root", "/b", "--output-dir", "/o",
        "--policies", "morphserve,static_nccl_fission_kvswap,graceful_admission_coloc",
    ])
    assert "static_nccl_fission_kvswap" in a_bagel.policies
    assert "graceful_admission_coloc" in a_bagel.policies

    p_ivlu = validate_phase2_internvl_u.build_arg_parser()
    a_ivlu = p_ivlu.parse_args([
        "--model-dir", "/m", "--vendor-dir", "/v", "--output-dir", "/o",
        "--policies", "morphserve,prism_tetriserve_coloc,graceful_admission_coloc,static_nccl_fission_kvswap",
    ])
    assert "graceful_admission_coloc" in a_ivlu.policies
    assert "static_nccl_fission_kvswap" in a_ivlu.policies


# ---------------------------------------------------------------------------
# Item 5: Branch-1 Bugfixes (`internvlu_quota_cuda_reserve_mib` & `steady_rejected_sessions` fallback)
# ---------------------------------------------------------------------------


def test_internvlu_quota_cuda_reserve_mib_and_available_kv_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `internvlu_quota_cuda_reserve_mib` is exposed in `config` & `_core` and invoked by
    `InternVLUCPTGAdapter.available_kv_bytes()` under explicit `gpu_memory_quota_mib`."""
    torch = pytest.importorskip("torch")
    import morphserve.engine.config as cfg_mod
    from morphserve.models.internvl_u_adapter import InternVLUCPTGAdapter

    assert cfg_mod.internvlu_quota_cuda_reserve_mib(1, use_tripool_vmm=False) == 1152.0
    assert cfg_mod.internvlu_quota_cuda_reserve_mib(8, use_tripool_vmm=False) == 1344.0
    assert cfg_mod.internvlu_quota_cuda_reserve_mib(8, use_tripool_vmm=True) == 1408.0
    assert cfg_mod.internvlu_quota_cuda_reserve_mib(16, use_tripool_vmm=True) == 1664.0

    import morphserve._core as core_mod

    called: list[tuple[int, bool]] = []
    orig_fn = core_mod.internvlu_quota_cuda_reserve_mib

    def _spy_reserve(num_gpus: int, *, use_tripool_vmm: bool = False) -> float:
        called.append((int(num_gpus), bool(use_tripool_vmm)))
        return orig_fn(num_gpus, use_tripool_vmm=use_tripool_vmm)

    monkeypatch.setattr(core_mod, "internvlu_quota_cuda_reserve_mib", _spy_reserve)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (20000 * MIB, 40442 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 8000 * MIB)

    ad = InternVLUCPTGAdapter.__new__(InternVLUCPTGAdapter)
    ad.rank = 0
    ad.policy = SimpleNamespace(num_gpus=8, gpu_memory_fraction=None, gpu_memory_quota_mib=12288.0)
    ad._init_gpu_lifecycle_state()
    ad.device = torch.device("cuda:0")
    ad.vmm = None
    ad._is_cuda_device = lambda: True  # type: ignore[method-assign]

    avail = ad.available_kv_bytes(for_dit=True)
    # 12288 - 1344 (reserve) = 10944 MiB; 10944 - 8000 (alloc) - 256 (guard) = 2688 MiB
    assert called == [(8, False)]
    assert avail == 2688 * MIB


def test_compact_report_dict_steady_rejected_sessions_fallback() -> None:
    """Verify `compact_report_dict` accurately computes `steady_rejected_sessions` (excluding warmup/cooldown
    rejections) across time-window, session-trim, phase-label, empty-sessions, and pre-populated cases."""
    # 1. Time window: warmup (t=10s) and cooldown (t=220s) rejected sessions MUST NOT be counted as steady.
    rep_time = {
        "policy_name": "graceful_admission_coloc",
        "steady_state_window_mode": "time",
        "steady_window_start_s": 60.0,
        "steady_window_end_s": 210.0,
        "sessions": [
            {"status": "rejected", "arrival_offset_s": 10.0},
            {"status": "ok", "arrival_offset_s": 70.0},
            {"status": "rejected", "arrival_offset_s": 100.0},
            {"status": "rejected", "arrival_offset_s": 150.0},
            {"status": "ok", "arrival_offset_s": 200.0},
            {"status": "rejected", "arrival_offset_s": 220.0},
        ],
    }
    c_time = compact_report_dict(rep_time)
    assert c_time["rejected_sessions"] == 4
    assert c_time["steady_rejected_sessions"] == 2

    # 2. Session trim (20 sessions, 15% trim -> core slice [3:17]): exclude indices 0..2 and 17..19.
    trim_sessions = [{"status": "ok", "arrival_offset_s": float(i)} for i in range(20)]
    for idx in (0, 1, 2, 10, 17, 19):
        trim_sessions[idx]["status"] = "rejected"
    rep_trim = {
        "policy_name": "graceful_admission_coloc",
        "steady_state_window_mode": "session_trim",
        "steady_state_sessions": 14,
        "sessions": trim_sessions,
    }
    c_trim = compact_report_dict(rep_trim)
    assert c_trim["rejected_sessions"] == 6
    assert c_trim["steady_rejected_sessions"] == 1

    # 2b. Session trim with `steady_state_trim_frac == 0.0` (`steady_state_sessions == len(sessions)`):
    #     MUST count all 6 rejected sessions rather than falling back to default 0.15 trim!
    rep_notrim = {
        "policy_name": "graceful_admission_coloc",
        "steady_state_window_mode": "session_trim",
        "steady_state_sessions": 20,
        "sessions": trim_sessions,
    }
    c_notrim = compact_report_dict(rep_notrim)
    assert c_notrim["rejected_sessions"] == 6
    assert c_notrim["steady_rejected_sessions"] == 6

    # 2c. Explicit `steady_state_sessions == 0` -> 0 steady rejections; explicit `None` gets computed.
    c_zero = compact_report_dict({
        "policy_name": "graceful_admission_coloc",
        "steady_state_window_mode": "session_trim",
        "steady_state_sessions": 0,
        "steady_rejected_sessions": None,
        "sessions": trim_sessions,
    })
    assert c_zero["rejected_sessions"] == 6
    assert c_zero["steady_rejected_sessions"] == 0

    # 3. Phase labels fallback when window metadata is omitted or time-window bounds are absent.
    rep_phase = {
        "policy_name": "graceful_admission_coloc",
        "sessions": [
            {"status": "rejected", "phase_label": "warmup"},
            {"status": "rejected", "phase_label": "steady"},
            {"status": "ok", "phase_label": "steady"},
            {"status": "rejected", "phase_label": "cooldown"},
        ],
    }
    c_phase = compact_report_dict(rep_phase)
    assert c_phase["rejected_sessions"] == 3
    assert c_phase["steady_rejected_sessions"] == 1

    c_time_nobounds = compact_report_dict({
        "policy_name": "graceful_admission_coloc",
        "steady_state_window_mode": "time",
        "sessions": [
            {"status": "rejected", "arrival_offset_s": 5.0, "phase_label": "warmup"},
            {"status": "rejected", "arrival_offset_s": 80.0, "phase_label": "steady"},
            {"status": "ok", "arrival_offset_s": 90.0, "phase_label": "steady"},
        ],
    })
    assert c_time_nobounds["steady_rejected_sessions"] == 1

    # 4. Empty sessions falls back to total `rejected_sessions`; explicit value is never overwritten.
    c_empty = compact_report_dict({"rejected_sessions": 3, "sessions": []})
    assert c_empty["steady_rejected_sessions"] == 3

    c_pre = compact_report_dict({
        "rejected_sessions": 5,
        "steady_rejected_sessions": 1,
        "sessions": [{"status": "rejected", "arrival_offset_s": 10.0}],
    })
    assert c_pre["steady_rejected_sessions"] == 1


def test_internvlu_bind_wires_scoped_torch_hooks_and_prepare_turn_unpins_vlm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 12 GiB InternVL-U binds `set_scoped_torch_hooks` (lifting PT fraction during Arena-2 VAE)
    and exits `_vlm_execution_scope` before `_prepare_diffusion_inputs`."""
    from contextlib import contextmanager
    import morphserve.models.internvl_u_adapter as ivlu_mod
    from morphserve.models.internvl_u_adapter import InternVLUCPTGAdapter

    hook_calls: list[dict[str, Any]] = []

    class _FakeVmm:
        def __init__(self, **_kw: Any) -> None:
            self.res: dict[int, int] = {}

        def set_scoped_torch_hooks(self, *, pt_quota_fraction: float | None = None, pre_scope_hwm_cb: Any = None) -> None:
            hook_calls.append({"pt_quota_fraction": pt_quota_fraction, "has_cb": callable(pre_scope_hwm_cb)})

        def expert_resident_count(self, eid: int) -> int:
            return self.res.get(eid, 0)

        def stats_dict(self) -> dict[str, Any]:
            return {"physical_pool_bytes": 6688 * MIB, "kv_free_bytes": 32 * MIB}

    monkeypatch.setattr(ivlu_mod, "TriPoolVMM", _FakeVmm)
    monkeypatch.setattr(
        ivlu_mod,
        "compute_internvlu_memory_plan",
        lambda **_kw: {
            "quota_constrained": True,
            "quota_mib": 12288.0,
            "usable_quota_mib": 10752.0,
            "super_pool_mib": 6656,
            "fine_kv_pool_mib": 32,
            "vmm_physical_pool_mib": 6688,
            "pytorch_cap_mib": 4064.0,
            "pytorch_memory_fraction": 0.10049,
            "allow_overflow": False,
        },
    )

    ad = InternVLUCPTGAdapter.__new__(InternVLUCPTGAdapter)
    ad.rank = 0
    ad.cuda_device_index = 0
    ad.policy = EnginePolicyConfig.from_preset(
        "morphserve", num_gpus=8, model_family="internvl_u", gpu_memory_fraction=0.269025,
    )
    ad._init_gpu_lifecycle_state()
    ad.device = "cpu"
    ad.pager = None
    ad.vlm_pager = None
    ad.vlm_naive_offloader = None
    ad._is_cuda_device = lambda: False  # type: ignore[method-assign]

    ad.bind_runtime_resources()
    assert len(hook_calls) == 1
    assert hook_calls[0]["pt_quota_fraction"] == pytest.approx(0.10049, rel=1e-5)
    assert hook_calls[0]["has_cb"] is True

    # Verify prepare_turn exits _vlm_execution_scope BEFORE _prepare_diffusion_inputs
    order: list[str] = []

    @contextmanager
    def _track_vlm_scope():
        order.append("vlm_enter")
        try:
            yield
        finally:
            order.append("vlm_exit")

    class _FakeProcessor:
        image_gen_processor = SimpleNamespace(merge_size=2, patch_size=14)

        def __call__(self, **_kw: Any) -> dict[str, Any]:
            return {"input_ids": "ids", "attention_mask": "mask", "generation_flags": "flags"}

    class _FakePipe:
        processor = _FakeProcessor()
        vlm = SimpleNamespace(
            generate_hidden_states=lambda **_kw: (order.append("vlm_hidden"), SimpleNamespace(hidden_states="hs"))[1]
        )

        @staticmethod
        def _prepare_diffusion_inputs(**_kw: Any) -> dict[str, Any]:
            order.append("prep_diff")
            return {"encoder_hidden_states": []}

    ad.pipe = _FakePipe()
    ad._vlm_execution_scope = _track_vlm_scope  # type: ignore[method-assign]
    ad._maybe_empty_cache = lambda **_kw: None  # type: ignore[method-assign]
    ad._update_hwm = lambda: None  # type: ignore[method-assign]
    ad.prepare_turn("s_edit", {"prompt": "edit lighting", "prepare_for_dit": True, "height": 512, "width": 512})
    assert order == ["vlm_enter", "vlm_hidden", "vlm_exit", "prep_diff"]


def test_bagel_graceful_admission_separate_pt_and_kv_gates_and_scoped_ctrl_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Fix 6 (all 4 root-cause fixes for 35 GiB BAGEL Graceful-Adm 0-OOM) and Fix 9 (fresh ctrl handle)."""
    torch = pytest.importorskip("torch")
    from morphserve.models.bagel_adapter import BagelCPTGAdapter
    from morphserve.models.bagel_context import BagelSessionContext
    from morphserve.models.base import AdmissionRejectedError

    pol = EnginePolicyConfig.from_preset(
        "graceful_admission_coloc",
        num_gpus=2,
        model_family="bagel",
        gpu_memory_quota_mib=35840.0,
        inter_turn_think_s_range=(0.0, 0.0),
    )
    fleet = _MockFleet(2, init_kv_free_bytes=1800 * MIB, init_alpha=1.0)
    eng = MorphServeClusterEngine(policy=pol, fleet=fleet, tmp_root=tmp_path / "graceful_bagel_35g")
    eng.start()
    try:
        # Fix 9: `_scoped_ctrl_handle(eff_policy == self.policy)` MUST return a fresh controller handle, NOT self._ctrl_handle.
        with eng._scoped_ctrl_handle(pol) as ch:
            assert ch != eng._ctrl_handle

        # Fix 6.1: Split PyTorch vs Arena-1 KV check: 512px Turn-3 edit with 1200 MiB KV (non-CoW cfg_text_ctx clone!)
        # fits in 1800 MiB VMM Arena-1 KV (`est_kv = 640 MiB`), but requires `1536 + 1200 + 384 + 128 = 3248 MiB` PyTorch headroom.
        t_edit = InterleavedTurn(turn_idx=2, modality_plan="dit_edit", prompt="edit", height=512, width=512, dit_steps=4, use_prev_image=True)
        est_kv, est_pt = eng._estimate_admission_peak_vram_split(pol, t_edit, kv_bytes=1200 * MIB, has_image=True)
        assert est_kv == (256 + 384) * MIB
        assert est_pt == (1536 + 1200 + 384 + 128) * MIB

        eng._worker_pt_free_bytes = {0: 2500 * MIB, 1: 4000 * MIB}
        admitted0, _, _ = eng._check_graceful_admission_gpu(pol, 0, est_kv, can_reroute=False, est_pt_b=est_pt)
        assert admitted0 is False  # GPU 0 has enough KV (1800 >= 640) but insufficient PT headroom (2500 < 3248)!
        admitted_reroute, dst_g, _ = eng._check_graceful_admission_gpu(pol, 0, est_kv, can_reroute=True, est_pt_b=est_pt)
        assert admitted_reroute is True and dst_g == 1
    finally:
        eng.shutdown()

    # Fix 6.2/6.3/6.4: Worker-side PREP_DIT, EXEC_DIT (using memory_reserved!), and mid-DiT AR PT headroom checks.
    ad = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad.policy = pol
    ad.device = torch.device("cuda:0")
    ad._quota_constrained = True
    ad._memory_plan = {"pytorch_cap_mib": 32384.0}
    ad.vmm = None
    ad._is_cuda_device = lambda: True  # type: ignore[method-assign]
    ad._quota_defrag_pytorch = lambda **_kw: False  # type: ignore[method-assign]
    ad._is_strict_vmm_quota_mode = lambda: True  # type: ignore[method-assign]
    ad._available_mid_dit_vmm_bytes = lambda **_kw: 2048 * MIB  # type: ignore[method-assign]
    ad._estimate_preempt_ar_vmm_demand_bytes = lambda _m: 256 * MIB  # type: ignore[method-assign]

    sess = BagelSessionContext(None)
    sess.logical_bytes = lambda: 1200 * MIB  # type: ignore[method-assign]

    # Mock low memory_allocated (28000 MiB) vs high memory_reserved (30200 MiB -> only 2184 MiB PT headroom):
    # EXEC_DIT & PREP_DIT MUST use memory_reserved() and reject Turn-3 non-CoW edit cleanly!
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 28000 * MIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 30200 * MIB)
    assert ad._check_graceful_admission_prep_dit(sess, {"height": 512, "width": 512}, has_images=True) is not None
    assert ad._check_graceful_admission_dit(512, 512, session=sess) is not None
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "c_ar", "image_paths": ["a.png"]}, enclosing_ctx_id="c_dit") is True
    # When PT headroom drops to 500 MiB (< 768 MiB for multimodal AR), mid-DiT AR gate MUST reject!
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 31884 * MIB)
    assert ad._has_mid_dit_vmm_headroom_for_ar({"ctx_id": "c_ar", "image_paths": ["a.png"]}, enclosing_ctx_id="c_dit") is False

    # WorkerRuntime AR_TURN / cot_then_dit and mid-DiT preemption MUST emit status="rejected" (never "error")
    # on AdmissionRejectedError, and `_drain_late_preempt_cmds` MUST enforce `max_ar_batch_size=1` on text AR.
    from morphserve.engine.worker_runtime import WorkerRuntime

    ad.rank = 0
    ad.resident_alpha = lambda: 1.0  # type: ignore[method-assign]
    ad.reported_kv_free_bytes = lambda: 1024 * MIB  # type: ignore[method-assign]
    preempt_acks: list[dict[str, Any]] = []
    ad._emit_preempt_error_ack(preempt_acks.append, "cmd_pre_rej", AdmissionRejectedError("prep_dit quota exceeded"))
    assert len(preempt_acks) == 1 and preempt_acks[0]["status"] == "rejected"

    seen_batches: list[list[str]] = []

    class _StubArAdapter:
        def resident_alpha(self) -> float:
            return 1.0

        def reported_kv_free_bytes(self) -> int:
            return 1024 * MIB

        def decode_ar_batch(self, cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
            seen_batches.append([str(c["cmd_id"]) for c in cmds])
            if any(c.get("reject_me") for c in cmds):
                raise AdmissionRejectedError("cot_then_dit over pt cap")
            return [{"text": "ok", "tokens": 1, "ttft_ms": 1.0, "tpots_ms": [1.0]} for _ in cmds]

    emitted_acks: list[dict[str, Any]] = []
    rt = WorkerRuntime(
        rank=0, policy=pol, adapter=_StubArAdapter(), peer_mesh=None, ack_sink=emitted_acks.append, max_ar_batch_size=1
    )
    rt._execute_ar_cmds_and_ack([{"op": "EXEC_AR", "cmd_id": "c_rej", "ctx_id": "s1", "reject_me": True}])
    assert emitted_acks[-1]["status"] == "rejected" and emitted_acks[-1]["cmd_id"] == "c_rej"

    seen_batches.clear()
    rt.ar_preempt_q.put({"op": "EXEC_AR_PREEMPT", "cmd_id": "t1", "ctx_id": "s_t1", "prompt": "hi"})
    rt.ar_preempt_q.put({"op": "EXEC_AR_PREEMPT", "cmd_id": "t2", "ctx_id": "s_t2", "prompt": "yo"})
    assert rt._drain_late_preempt_cmds() is True
    assert seen_batches == [["t1"], ["t2"]]

    # Verify `_quota_defrag_pytorch` honors caller `unused_thresh_bytes=128 MiB` (for graceful admission checks).
    ad_def = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad_def.device = torch.device("cuda:0")
    ad_def._quota_constrained = True
    ad_def._memory_plan = {"pytorch_cap_mib": 32384.0}
    ad_def._is_cuda_device = lambda: True  # type: ignore[method-assign]
    ad_def._update_hwm = lambda: None  # type: ignore[method-assign]
    empty_calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 28000 * MIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 28192 * MIB)  # 192 MiB unused
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))
    assert ad_def._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB) is False
    assert ad_def._quota_defrag_pytorch(unused_thresh_bytes=128 * MIB) is True
    assert len(empty_calls) == 1

    # Verify `no_ar_coalesce` wires `max_ar_batch_size=1` into `BagelCPTGAdapter.sched._max_microbatch_cap`.
    from morphserve.engine.config import build_ablation_configs

    pol_no_coal = dict(
        build_ablation_configs(num_gpus=1, use_tripool_vmm=False, use_expert_pager=False)
    )["no_ar_coalesce"]
    assert pol_no_coal.max_ar_batch_size == 1
    ad_nc = BagelCPTGAdapter.__new__(BagelCPTGAdapter)
    ad_nc.policy = pol_no_coal
    ad_nc.rank = 0
    ad_nc.device = torch.device("cpu")
    ad_nc.pager = None
    ad_nc.vmm = None
    ad_nc.interceptor = SimpleNamespace(enable_shared_prefix_cfg=lambda **_kw: None, set_batch_invariant_decode=lambda _v: None)
    ad_nc.pipeline = SimpleNamespace(
        device="cpu",
        bagel=SimpleNamespace(
            language_model=SimpleNamespace(
                model=SimpleNamespace(layers=[object() for _ in range(28)]),
                lm_head=object(),
            )
        ),
    )
    ad_nc._max_pytorch_reserved_mib = 0.0
    ad_nc._max_reserved_mib = 0.0
    ad_nc._vmm_initial_pool_mib = 0.0
    ad_nc._ensure_nvml_poller = lambda: None  # type: ignore[method-assign]
    ad_nc._update_hwm = lambda: None  # type: ignore[method-assign]
    ad_nc.resident_alpha = lambda: 1.0  # type: ignore[method-assign]
    ad_nc._vmm_physical_pool_mib = lambda: 0.0  # type: ignore[method-assign]
    ad_nc.reported_kv_free_bytes = lambda: 0  # type: ignore[method-assign]
    ad_nc.bind_runtime_resources()
    assert ad_nc.sched is not None and ad_nc.sched._max_microbatch_cap == 1


