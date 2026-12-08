"""Seam 6B TDD suite: `ModelBackendRegistry`, `GpuNvmlPoller` telemetry, Layer 2 fleet unification, and circular-import elimination."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import pytest

from morphserve.engine import (
    CrossfadeServingEngine,
    EnginePolicyConfig,
    InProcessWorkerFleet,
    LocalNodeWorkerHost,
    MpSpawnGpuWorkerFleet,
    TurnRequest,
    WorkerFleet,
)
from morphserve.models import (
    DEFAULT_MODEL_REGISTRY,
    CPTGModelAdapter,
    FakeGpuDeviceProbe,
    ModelBackendRegistry,
    ModelBuildRequest,
    SyntheticCPTGAdapter,
    SyntheticModelAdapter,
    UnifiedModelRuntime,
    build_worker_adapter,
)
from morphserve.models.registry import resolve_use_unified_runtime
from morphserve.telemetry import GpuNvmlPoller, _GpuNvmlPoller

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "python" / "morphserve"


def _fast_policy(
    policy_name: str = "morphserve",
    *,
    num_gpus: int = 2,
    model_family: str = "synthetic",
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


# ---------------------------------------------------------------------------
# 1. `ModelBuildRequest`, `ModelBackendRegistry`, `resolve_use_unified_runtime`
# ---------------------------------------------------------------------------


def test_model_build_request_is_frozen_slotted_and_resolves_unified_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pol = _fast_policy(model_family="synthetic")
    req = ModelBuildRequest(rank=1, policy=pol, model_dir=Path("/tmp/m"), bench_root=Path("/tmp/b"))
    assert not hasattr(req, "__dict__")
    assert req.rank == 1
    assert req.device_index is None
    assert req.use_unified_runtime is False
    with pytest.raises((AttributeError, TypeError)):
        req.rank = 2  # type: ignore[misc]

    monkeypatch.delenv("MORPHSERVE_USE_UNIFIED_RUNTIME", raising=False)
    assert resolve_use_unified_runtime(None) is False
    assert resolve_use_unified_runtime(True) is True
    assert resolve_use_unified_runtime(False) is False

    monkeypatch.setenv("MORPHSERVE_USE_UNIFIED_RUNTIME", "1")
    assert resolve_use_unified_runtime(None) is True
    assert resolve_use_unified_runtime(False) is False

    monkeypatch.setenv("MORPHSERVE_USE_UNIFIED_RUNTIME", "0")
    assert resolve_use_unified_runtime(None) is False
    assert resolve_use_unified_runtime(True) is True


def test_model_backend_registry_default_families_dispatch_and_unknown_family_error() -> None:
    assert set(DEFAULT_MODEL_REGISTRY.families()) >= {"bagel", "internvl_u", "synthetic"}

    # Synthetic legacy vs unified dispatch
    pol = _fast_policy(num_gpus=1, model_family="synthetic")
    legacy_adapter = build_worker_adapter(ModelBuildRequest(rank=0, policy=pol, use_unified_runtime=False))
    assert isinstance(legacy_adapter, SyntheticCPTGAdapter)
    legacy_adapter.close()

    unified_adapter = build_worker_adapter(ModelBuildRequest(rank=0, policy=pol, use_unified_runtime=True))
    assert isinstance(unified_adapter, UnifiedModelRuntime)
    assert isinstance(unified_adapter.backend, SyntheticModelAdapter)
    unified_adapter.bind_runtime_resources()
    unified_adapter.prepare_turn("c0", {"prompt": "hello unified"})
    out = unified_adapter.decode_ar("c0", 4)
    assert out["text"].startswith("syn_ar(")
    unified_adapter.close()

    # Unknown model family raises explicit ValueError
    class _BogusPolicy:
        model_family = "unknown_family_xyz"

    with pytest.raises(ValueError, match="unsupported model_family='unknown_family_xyz'"):
        build_worker_adapter(ModelBuildRequest(rank=0, policy=_BogusPolicy()))


def test_model_backend_registry_custom_registration_and_lazy_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = ModelBackendRegistry()
    seen: list[str] = []

    def _legacy_fac(req: ModelBuildRequest) -> CPTGModelAdapter:
        seen.append(f"legacy:{req.rank}")
        return SyntheticCPTGAdapter(req.rank, req.policy)

    def _backend_fac(req: ModelBuildRequest) -> SyntheticModelAdapter:
        seen.append(f"backend:{req.rank}")
        return SyntheticModelAdapter(
            architecture="tight_mot",
            model_family="custom_toy",
            num_expert_layers=2,
            layer_stride_mib=16,
            quota_reserve_kind="none",
        )

    reg.register("custom_toy", legacy_factory=_legacy_fac, backend_factory=_backend_fac)
    assert reg.families() == ("custom_toy",)

    pol = _fast_policy(num_gpus=1, model_family="synthetic").with_overrides(model_family="custom_toy")
    a_leg = reg.build(ModelBuildRequest(rank=0, policy=pol, use_unified_runtime=False))
    assert isinstance(a_leg, SyntheticCPTGAdapter)
    a_leg.close()

    a_uni = reg.build(
        ModelBuildRequest(
            rank=0,
            policy=pol,
            use_unified_runtime=True,
            cuda_probe=FakeGpuDeviceProbe(is_cuda=False, device_index=0),
        )
    )
    assert isinstance(a_uni, UnifiedModelRuntime)
    a_uni.close()
    assert seen == ["legacy:0", "backend:0"]

    # Verify default registry routes bagel/internvl_u lazily to legacy vs narrow backend classes
    import morphserve.models.bagel_adapter as bagel_mod
    import morphserve.models.internvl_u_adapter as ivlu_mod

    calls: list[tuple[str, int, int | None]] = []

    def _fake_bagel_legacy(**kw: Any) -> CPTGModelAdapter:
        calls.append(("bagel_legacy", int(kw["rank"]), kw.get("device_index")))
        return SyntheticCPTGAdapter(int(kw["rank"]), kw["policy"])

    def _fake_bagel_backend(**kw: Any) -> SyntheticModelAdapter:
        calls.append(("bagel_backend", int(kw["rank"]), kw.get("device_index")))
        return SyntheticModelAdapter(architecture="tight_mot", model_family="bagel", num_expert_layers=2)

    def _fake_ivlu_legacy(**kw: Any) -> CPTGModelAdapter:
        calls.append(("ivlu_legacy", int(kw["rank"]), kw.get("device_index")))
        return SyntheticCPTGAdapter(int(kw["rank"]), kw["policy"])

    def _fake_ivlu_backend(**kw: Any) -> SyntheticModelAdapter:
        calls.append(("ivlu_backend", int(kw["rank"]), kw.get("device_index")))
        return SyntheticModelAdapter(architecture="bridge_mllm_dit", model_family="internvl_u", num_expert_layers=2)

    monkeypatch.setattr(bagel_mod, "BagelCPTGAdapter", _fake_bagel_legacy)
    monkeypatch.setattr(bagel_mod, "VllmOmniBagelAdapter", _fake_bagel_backend)
    monkeypatch.setattr(ivlu_mod, "InternVLUCPTGAdapter", _fake_ivlu_legacy)
    monkeypatch.setattr(ivlu_mod, "InternVLUAdapter", _fake_ivlu_backend)

    p_bagel = _fast_policy(num_gpus=2, model_family="bagel")
    p_ivlu = _fast_policy(num_gpus=2, model_family="internvl_u")

    b_leg = build_worker_adapter(ModelBuildRequest(rank=1, policy=p_bagel, device_index=0, use_unified_runtime=False))
    b_uni = build_worker_adapter(
        ModelBuildRequest(
            rank=1,
            policy=p_bagel,
            device_index=0,
            use_unified_runtime=True,
            cuda_probe=FakeGpuDeviceProbe(is_cuda=False, device_index=0),
        )
    )
    i_leg = build_worker_adapter(ModelBuildRequest(rank=0, policy=p_ivlu, device_index=0, use_unified_runtime=False))
    i_uni = build_worker_adapter(
        ModelBuildRequest(
            rank=0,
            policy=p_ivlu,
            device_index=0,
            use_unified_runtime=True,
            cuda_probe=FakeGpuDeviceProbe(is_cuda=False, device_index=0),
        )
    )
    assert isinstance(b_leg, SyntheticCPTGAdapter)
    assert isinstance(b_uni, UnifiedModelRuntime)
    assert isinstance(i_leg, SyntheticCPTGAdapter)
    assert isinstance(i_uni, UnifiedModelRuntime)
    assert calls == [
        ("bagel_legacy", 1, 0),
        ("bagel_backend", 1, 0),
        ("ivlu_legacy", 0, 0),
        ("ivlu_backend", 0, 0),
    ]
    for obj in (b_leg, b_uni, i_leg, i_uni):
        obj.close()


# ---------------------------------------------------------------------------
# 2. `CPTGModelAdapter` default methods & `GpuNvmlPoller` telemetry relocation
# ---------------------------------------------------------------------------


def test_cptg_model_adapter_safe_default_methods() -> None:
    class _MinimalAdapter(CPTGModelAdapter):
        @property
        def total_mirror_bytes(self) -> int:
            return 0

        def attach_expert_mirror(self, shared_mirror: Any | None, populate: bool = True) -> None:
            return None

        def bind_runtime_resources(self, pacer: Any | None = None) -> dict[str, Any]:
            return {}

        def warmup(self) -> None:
            return None

        def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int:
            return 0

        def decode_ar(self, ctx_id: str, max_tokens: int) -> dict[str, Any]:
            return {}

        def generate_dit(self, ctx_id: str, cmd: dict[str, Any], poll_preempt_cmds=None, emit_preempt_ack=None) -> dict[str, Any]:
            return {}

        def pack_state(self, ctx_id: str, include_cfg_dup: bool = False) -> Any:
            return None

        def unpack_state(self, new_ctx_id: str, meta: dict[str, Any], raw_payload: Any) -> int:
            return 0

        def set_residency_alpha(self, alpha: float) -> float:
            return 1.0

        def resident_alpha(self) -> float:
            return 1.0

        def available_kv_bytes(self, *, for_dit: bool = False) -> int:
            return 0

        def release_context(self, ctx_id: str) -> None:
            return None

        def memory_and_vmm_stats(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    ad = _MinimalAdapter()
    assert ad.reported_pt_free_bytes() is None
    assert ad.set_release_drain_cb(lambda: 0) is None
    assert ad.ensure_ctx_resident("ctx_0") == 0


def test_gpu_nvml_poller_lives_in_telemetry_and_reexported_from_models_base() -> None:
    from morphserve.models.base import _GpuNvmlPoller as base_poller

    assert _GpuNvmlPoller is GpuNvmlPoller
    assert base_poller is GpuNvmlPoller
    assert GpuNvmlPoller.__module__ == "morphserve.telemetry"

    # Verify `_GpuNvmlPoller` class is NOT redefined in `models/base.py`
    base_tree = ast.parse((PKG_ROOT / "models" / "base.py").read_text(encoding="utf-8"))
    defined_classes = {node.name for node in ast.walk(base_tree) if isinstance(node, ast.ClassDef)}
    assert "_GpuNvmlPoller" not in defined_classes
    assert "_NvmlMemoryStruct" not in defined_classes
    assert "_NvmlUtilizationStruct" not in defined_classes


# ---------------------------------------------------------------------------
# 3. Layer 2 circular-import elimination, fleet unification & opt-in unified runtime
# ---------------------------------------------------------------------------


def test_layer2_no_circular_import_and_worker_proc_has_zero_concrete_adapter_imports() -> None:
    # 1. worker_runtime.py must have ZERO imports or references to worker_proc
    wr_path = PKG_ROOT / "engine" / "worker_runtime.py"
    wr_src = wr_path.read_text(encoding="utf-8")
    assert "worker_proc" not in wr_src, "worker_runtime.py must not reference worker_proc"
    wr_tree = ast.parse(wr_src, filename=str(wr_path))
    wr_classes = {node.name for node in ast.walk(wr_tree) if isinstance(node, ast.ClassDef)}
    assert "InProcessWorkerFleet" not in wr_classes

    # 2. worker_proc.py must have ZERO concrete adapter imports
    wp_path = PKG_ROOT / "engine" / "worker_proc.py"
    wp_tree = ast.parse(wp_path.read_text(encoding="utf-8"), filename=str(wp_path))
    forbidden = {"BagelCPTGAdapter", "InternVLUCPTGAdapter", "SyntheticCPTGAdapter"}
    imported_names: set[str] = set()
    for node in ast.walk(wp_tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)
    leaked = forbidden & imported_names
    assert not leaked, f"worker_proc.py must use registry instead of concrete adapters: {sorted(leaked)}"

    # 3. Canonical helpers live in worker_runtime and are aliased in worker_proc
    from morphserve.engine import worker_proc as wp_mod
    from morphserve.engine import worker_runtime as wr_mod

    assert wp_mod._adapter_kv_free_bytes is wr_mod.adapter_kv_free_bytes
    assert wp_mod._adapter_pt_free_bytes is wr_mod.adapter_pt_free_bytes
    assert InProcessWorkerFleet.__module__ == "morphserve.engine.worker_proc"
    assert not hasattr(wr_mod, "InProcessWorkerFleet")


def test_single_node_host_fleet_hierarchy_and_mp_spawn_unified_runtime_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from morphserve.engine.worker_proc import _SingleNodeHostFleet

    assert issubclass(_SingleNodeHostFleet, WorkerFleet)
    assert issubclass(InProcessWorkerFleet, _SingleNodeHostFleet)
    assert issubclass(MpSpawnGpuWorkerFleet, _SingleNodeHostFleet)

    pol = _fast_policy(num_gpus=2, model_family="bagel")

    # Default with env unset MUST be False (Tier-0 bit-identical guarantee)
    monkeypatch.delenv("MORPHSERVE_USE_UNIFIED_RUNTIME", raising=False)
    f_default = MpSpawnGpuWorkerFleet(pol, tmp_path, tmp_path)
    assert f_default.use_unified_runtime is False

    # Explicit opt-in True
    f_opt_in = MpSpawnGpuWorkerFleet(pol, tmp_path, tmp_path, use_unified_runtime=True)
    assert f_opt_in.use_unified_runtime is True

    # Env var opt-in
    monkeypatch.setenv("MORPHSERVE_USE_UNIFIED_RUNTIME", "1")
    f_env = MpSpawnGpuWorkerFleet(pol, tmp_path, tmp_path)
    assert f_env.use_unified_runtime is True

    # Explicit False overrides env var
    f_explicit_off = MpSpawnGpuWorkerFleet(pol, tmp_path, tmp_path, use_unified_runtime=False)
    assert f_explicit_off.use_unified_runtime is False


def test_inprocess_fleet_use_unified_runtime_end_to_end_bagel_and_internvlu(tmp_path: Path) -> None:
    for family in ("bagel", "internvl_u"):
        pol = _fast_policy(num_gpus=2, model_family=family)
        fleet = InProcessWorkerFleet(pol, use_unified_runtime=True)
        engine = CrossfadeServingEngine(pol, fleet=fleet, tmp_root=tmp_path / f"tmp_{family}")

        async def _run() -> None:
            async with engine:
                assert fleet._host is not None
                assert len(fleet._host._adapters) == 2
                assert all(isinstance(ad, UnifiedModelRuntime) for ad in fleet._host._adapters)
                expected_arch = "bridge_mllm_dit" if family == "internvl_u" else "tight_mot"
                assert all(ad.architecture == expected_arch for ad in fleet._host._adapters)

                r0 = await engine.submit_turn(
                    f"s_{family}",
                    TurnRequest(prompt="plan scene", modality_plan="ar_only", max_ar_tokens=4),
                )
                assert r0.status == "ok" and r0.text.startswith("syn_ar(")

                r1 = await engine.submit_turn(
                    f"s_{family}",
                    TurnRequest(
                        prompt="draw scene",
                        modality_plan="dit_t2i",
                        height=512,
                        width=512,
                        dit_steps=2,
                        end_session=True,
                    ),
                )
                assert r1.status == "ok"
                assert (await engine.health(include_workers=False)).active_sessions == 0

        asyncio.run(_run())


def test_local_node_worker_host_ready_payload_uses_unified_helper(tmp_path: Path) -> None:
    pol = _fast_policy(num_gpus=1, model_family="synthetic")
    acks: list[dict[str, Any]] = []
    host = LocalNodeWorkerHost(
        node_rank=0,
        gpus_per_node=1,
        policy=pol,
        model_dir=tmp_path,
        bench_root=tmp_path,
        backend="inproc_mem",
        on_ack=acks.append,
        use_unified_runtime=True,
    )
    try:
        host.prepare_until_mesh()
        ready = host.finalize_mesh_and_start()
        w0 = ready["workers"]["0"]
        assert w0["rank"] == 0
        assert "resident_alpha" in w0
        assert "kv_free_bytes" in w0
        assert "pt_free_bytes" in w0
        assert "supports_stream_transfer" in w0
        assert isinstance(host._adapters[0], UnifiedModelRuntime)
    finally:
        host.shutdown()


def test_gpu_nvml_poller_compute_apps_summary_and_instantiate_gpu_adapter_wiring(tmp_path: Path) -> None:
    # 1. Verify GpuNvmlPoller per-PID summary works directly from morphserve.telemetry
    import threading

    poller = GpuNvmlPoller.__new__(GpuNvmlPoller)
    poller._lock = threading.Lock()
    poller._selector_value = 0
    poller._peak_compute_apps = [
        {"pid": 1001, "used_mib": 12000.0},
        {"pid": 2002, "used_mib": 512.0},
    ]
    poller.query_compute_processes = lambda: list(poller._peak_compute_apps)  # type: ignore[method-assign]
    summary = poller.compute_apps_summary(worker_pid=1001)
    assert summary["nvml_pid_match_mode"] == "exact_pid"
    assert summary["nvml_stray_pid_count"] == 1
    assert summary["nvml_stray_used_mib"] == pytest.approx(512.0)

    # 2. Verify worker_proc._instantiate_gpu_adapter dispatches via registry for both modes
    from morphserve.engine.worker_proc import _instantiate_gpu_adapter

    pol = _fast_policy(num_gpus=1, model_family="synthetic")
    leg = _instantiate_gpu_adapter(0, pol, tmp_path, tmp_path, numa_node=0, use_unified_runtime=False)
    uni = _instantiate_gpu_adapter(0, pol, tmp_path, tmp_path, numa_node=0, use_unified_runtime=True)
    assert isinstance(leg, SyntheticCPTGAdapter)
    assert isinstance(uni, UnifiedModelRuntime)
    leg.close()
    uni.close()

