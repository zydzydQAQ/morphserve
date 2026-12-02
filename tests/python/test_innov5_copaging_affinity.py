"""Unit tests for Innovation 5: Variable-Stride Topological Co-Paging & Soft-Role Affinity Clustering."""

from __future__ import annotations

from types import SimpleNamespace

from morphserve.engine.cluster_engine import MorphServeClusterEngine
from morphserve.engine.config import EnginePolicyConfig
from morphserve.models.internvl_u_loader import build_internvlu_vlm_partition
from morphserve.router.cost_router import SoftRoleAffinityController, WorkerState
from morphserve.router.topology import ClusterTopologyProfile, PcieHalfGroup
from morphserve.vmm.pager import LayerExpertPager

MIB = 1024**2


class _FakeParam:
    """Zero-allocation parameter stub reporting arbitrary byte sizes for offline WSL tests."""

    def __init__(self, nbytes: int, dtype: str = "torch.bfloat16") -> None:
        self._nbytes = int(nbytes)
        self.dtype = dtype
        self.shape = (max(1, self._nbytes // 2),)
        self.raw_bytes = bytes([0x5A]) * min(self._nbytes, 64)
        self.bound_view = None

    def numel(self) -> int:
        return max(1, self._nbytes // 2)

    def element_size(self) -> int:
        return 2


class _FakeModule:
    def __init__(self, params: dict[str, _FakeParam] | None = None, children: dict[str, "_FakeModule"] | None = None):
        self._params = dict(params or {})
        self._children = dict(children or {})
        self._pre_hooks: list = []
        for k, v in self._children.items():
            setattr(self, k, v)

    def named_parameters(self, prefix: str = ""):
        for k, p in self._params.items():
            yield (f"{prefix}{k}", p)
        for cname, cmod in self._children.items():
            if isinstance(cmod, list):
                for idx, sub in enumerate(cmod):
                    yield from sub.named_parameters(prefix=f"{prefix}{cname}.{idx}.")
            else:
                yield from cmod.named_parameters(prefix=f"{prefix}{cname}.")

    def register_forward_pre_hook(self, fn):
        self._pre_hooks.append(fn)

        class _Handle:
            def remove(self_h):
                if fn in self._pre_hooks:
                    self._pre_hooks.remove(fn)

        return _Handle()

    def run_pre_hooks(self) -> None:
        for fn in list(self._pre_hooks):
            fn(self, ())


def _make_fake_internvlu_vlm(*, tied_head: bool = False) -> _FakeModule:
    emb_param = _FakeParam(int(593.5 * MIB))
    embed_mod = _FakeModule({"weight": emb_param})
    layers = [_FakeModule({"qkv.weight": _FakeParam(45 * MIB), "mlp.weight": _FakeParam(45 * MIB)}) for _ in range(8)]
    norm_mod = _FakeModule({"weight": _FakeParam(8192)})
    lm_head_mod = _FakeModule({"weight": emb_param if tied_head else _FakeParam(int(593.5 * MIB))})
    lm_inner = _FakeModule(children={"embed_tokens": embed_mod, "layers": layers, "norm": norm_mod})
    lm_root = _FakeModule(children={"model": lm_inner, "lm_head": lm_head_mod})
    vision = _FakeModule({"encoder.weight": _FakeParam(180 * MIB)})
    mlp1 = _FakeModule({"proj.weight": _FakeParam(20 * MIB)})
    return _FakeModule(children={"vision_model": vision, "mlp1": mlp1, "language_model": lm_root})


def _make_8gpu_2half_topo() -> ClusterTopologyProfile:
    bw = [[900.0 if i == j else (18.0 if (i // 4) == (j // 4) else 12.0) for j in range(8)] for i in range(8)]
    return ClusterTopologyProfile(
        num_gpus=8,
        gpu_names=["A100"] * 8,
        half_groups=[
            PcieHalfGroup(group_id=0, numa_node=0, gpu_ids=(0, 1, 2, 3), aggregate_h2d_gbps=10.35, solo_h2d_gbps=8.75),
            PcieHalfGroup(group_id=1, numa_node=1, gpu_ids=(4, 5, 6, 7), aggregate_h2d_gbps=10.35, solo_h2d_gbps=8.75),
        ],
        p2p_bw_gbps=bw,
        intra_half_p2p_cap_gbps=18.0,
        cross_half_p2p_cap_gbps=12.0,
        inter_node_p2p_cap_gbps=3.0,
        gpus_per_node=8,
        intra_node_handoff_ms=2.0,
        inter_node_handoff_ms=12.0,
    )


def test_topological_variable_stride_decouples_embed_and_lm_head_and_eliminates_bloat():
    vlm = _make_fake_internvlu_vlm(tied_head=False)
    pipe = SimpleNamespace(vlm=vlm)

    # Uniform FFD baseline (`topological_variable_stride=False`): every bin inflated to 640 MiB!
    spec_uniform = build_internvlu_vlm_partition(
        pipe, super_handle_mib=64, install_module_hooks=False, topological_variable_stride=False
    )
    assert spec_uniform.uses_variable_stride is False
    assert spec_uniform.layer_stride_mib == 640
    assert spec_uniform.install_module_hooks is False

    # Innovation 5A (`topological_variable_stride=True`):
    spec_topo = build_internvlu_vlm_partition(
        pipe, super_handle_mib=64, install_module_hooks=False, topological_variable_stride=True
    )
    assert spec_topo.uses_variable_stride is True
    assert spec_topo.install_module_hooks is True
    # Vision stage (200 MiB -> 256 MiB), embed (593.5 MiB -> 640 MiB), 8 layers @ 90 MiB -> 128 MiB each, lm_head (640 MiB)
    strides = spec_topo.layer_strides_mib
    assert strides[0] == 256  # vision + mlp1
    assert strides[1] == 640  # embed_tokens isolated
    assert strides[-1] == 640  # norm + lm_head isolated
    # Every Transformer layer bucket MUST be tight (`128 MiB`), NOT bloated to `640 MiB`!
    assert all(s == 128 for s in strides[2:-1])
    assert len(strides[2:-1]) == 8

    # 100% unique parameter coverage (zero dropped, zero duplicated!)
    all_src_ids = {id(p) for _, p in vlm.named_parameters()}
    packed_ids = [id(ps.param_ref) for plan in spec_topo.plans for ps in plan.params]
    assert len(packed_ids) == len(set(packed_ids))
    assert set(packed_ids) == all_src_ids

    # Tied `embed_tokens`/`lm_head` deduplication test (zero duplicate packing!)
    vlm_tied = _make_fake_internvlu_vlm(tied_head=True)
    spec_tied = build_internvlu_vlm_partition(
        SimpleNamespace(vlm=vlm_tied), super_handle_mib=64, topological_variable_stride=True
    )
    tied_packed_ids = [id(ps.param_ref) for plan in spec_tied.plans for ps in plan.params]
    assert len(tied_packed_ids) == len(set(tied_packed_ids))
    assert set(tied_packed_ids) == {id(p) for _, p in vlm_tied.named_parameters()}
    # Final bucket (norm only, 8 KiB) shrinks to 64 MiB instead of 640 MiB!
    assert spec_tied.layer_strides_mib[-1] == 64


def test_variable_stride_pager_binds_offsets_fitting_and_topological_hooks():
    vlm = _make_fake_internvlu_vlm(tied_head=False)
    spec = build_internvlu_vlm_partition(
        SimpleNamespace(vlm=vlm), super_handle_mib=64, topological_variable_stride=True
    )
    pager = LayerExpertPager(spec, numa_node=0)

    # Exact variable-stride `layers_fitting_bytes` (256 + 640 + 128 + 128 = 1152 MiB -> 4 layers fit!)
    assert pager.uses_variable_stride is True
    assert pager.layers_fitting_bytes(1152 * MIB) == 4
    assert pager.layers_fitting_bytes(255 * MIB) == 0
    assert pager.layers_fitting_bytes(pager.total_mirror_bytes) == pager.num_layers

    # Cumulative mirror offsets must equal prefix sum of per-layer strides
    expected_off = 0
    for i, sb in enumerate(pager.layer_strides_bytes):
        assert pager.layer_offsets_bytes[i] == expected_off
        expected_off += sb
    assert expected_off == pager.total_mirror_bytes

    # Bind against a mock variable-stride VMM and verify `register_expert_variable` + hook firing order!
    registered_strides: list[int] = []
    waited_layers: list[int] = []

    class _MockVarVmm:
        device = 0
        is_simulated = True

        def register_expert_variable(self, layer_strides_mib, mirror, *, mirror_offset=0, mirror_nbytes=None):
            registered_strides.extend(layer_strides_mib)
            return 7

        def set_expert_layer_used_bytes(self, eid, lid, used_b):
            assert eid == 7
            assert used_b <= registered_strides[lid] * MIB

        def expert_layer_uint8_view(self, eid, lid):
            return memoryview(b"")

        def load_expert_layers_sync(self, eid, s, e):
            pass

        def expert_resident_count(self, eid):
            return 0

        def wait_expert_layer(self, eid, lid, stream_ptr=0):
            waited_layers.append(int(lid))

    pager.attach_mirror(SimpleNamespace(nbytes=pager.total_mirror_bytes, ptr=0), owns_mirror=False)
    pager.bind_vmm(_MockVarVmm(), initial_alpha=0.0)
    assert registered_strides == spec.layer_strides_mib

    # Activate generation mode flag and trigger module pre-hooks in topological execution order!
    pager._generation_active = True
    pager._all_resident_synced = False
    vlm.language_model.model.embed_tokens.run_pre_hooks()
    for blk in vlm.language_model.model.layers:
        blk.run_pre_hooks()
    vlm.language_model.lm_head.run_pre_hooks()

    # Must wait on buckets in strict ascending topological order: 1 (embed), 2..9 (layers), 10 (lm_head)!
    assert waited_layers == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def test_soft_role_affinity_balanced_half_nodes_and_elastic_hysteresis():
    topo = _make_8gpu_2half_topo()

    # Balanced half-node assignment for k=4 on 8 GPUs: 2 VLM (even) + 2 Dec (odd) per 4-GPU half-node!
    roles4 = SoftRoleAffinityController.assign_balanced_roles(8, 4, topo)
    assert roles4 == {0: "vlm", 1: "dec", 2: "vlm", 3: "dec", 4: "vlm", 5: "dec", 6: "vlm", 7: "dec"}

    # k=5 splits 3+2 across the two half-nodes; k=2 splits 1+1 (every half-node keeps intra-half bridges!)
    roles5 = SoftRoleAffinityController.assign_balanced_roles(8, 5, topo)
    assert sum(1 for g in (0, 1, 2, 3) if roles5[g] == "vlm") == 3
    assert sum(1 for g in (4, 5, 6, 7) if roles5[g] == "vlm") == 2
    roles2 = SoftRoleAffinityController.assign_balanced_roles(8, 2, topo)
    assert sum(1 for g in (0, 1, 2, 3) if roles2[g] == "vlm") == 1
    assert sum(1 for g in (4, 5, 6, 7) if roles2[g] == "vlm") == 1

    # Elastic morphing with cooldown=15s and hysteresis=3 consecutive windows:
    ctrl = SoftRoleAffinityController(
        num_gpus=8,
        topology=topo,
        initial_k_vlm=4,
        window_s=10.0,
        eval_interval_s=2.0,
        cooldown_s=15.0,
        hysteresis_windows=3,
        min_samples=4,
    )
    assert ctrl.k_vlm == 4

    # Transient AR spike (only 2 consecutive windows < 3) -> MUST NOT morph!
    for t in (1.0, 2.0, 3.0, 4.0):
        ctrl.record_demand("ar", 2000.0, t)
    ctrl.record_demand("dit", 200.0, 4.0)
    assert ctrl.maybe_rebalance(4.0) is None  # window 1
    assert ctrl.maybe_rebalance(6.0) is None  # window 2
    # Workload returns to 50:50 balance -> resets hysteresis counter cleanly!
    ctrl.record_demand("dit", 7800.0, 8.0)
    assert ctrl.maybe_rebalance(8.0) is None
    assert ctrl.k_vlm == 4
    assert ctrl.role_morphs_total == 0

    # Now sustained AR-heavy phase shift across 3 consecutive eval windows -> morphs 1 rank (`k: 4 -> 5`)!
    for t in (20.0, 21.0, 22.0, 23.0):
        ctrl.record_demand("ar", 3000.0, t)
    ctrl.record_demand("dit", 300.0, 23.0)
    assert ctrl.maybe_rebalance(23.0) is None  # window 1
    assert ctrl.maybe_rebalance(25.5) is None  # window 2
    updated = ctrl.maybe_rebalance(28.0)  # window 3 -> MORPH 4 -> 5!
    assert updated is not None
    assert ctrl.k_vlm == 5
    assert ctrl.role_morphs_total == 1
    assert sum(1 for v in updated.values() if v == "vlm") == 5

    # Inside 15s cooldown (28.0 .. 43.0), even 3 more AR-heavy windows MUST NOT flip again!
    for t in (30.0, 32.0, 34.0, 36.0):
        ctrl.record_demand("ar", 4000.0, t)
    assert ctrl.maybe_rebalance(31.0) is None
    assert ctrl.maybe_rebalance(33.5) is None
    assert ctrl.maybe_rebalance(36.0) is None  # cooldown blocks!
    assert ctrl.k_vlm == 5

    # Once cooldown expires (>= 43.0), smoothly morphs 1 more rank (`k: 5 -> 6`)!
    for t in (42.0, 43.0, 44.0):
        ctrl.record_demand("ar", 4000.0, t)
    updated2 = ctrl.maybe_rebalance(44.0)
    assert updated2 is not None
    assert ctrl.k_vlm == 6
    assert ctrl.role_morphs_total == 2


def test_soft_role_c3_fairness_gate_and_worker_state_json_roundtrip(monkeypatch):
    monkeypatch.delenv("MORPHSERVE_SOFT_ROLE_AFFINITY", raising=False)
    monkeypatch.delenv("MORPHSERVE_ENABLE_SOFT_ROLE_AFFINITY", raising=False)

    # Constrained InternVL-U MorphServe `dual_path` -> OFF by default (`enable_soft_role_affinity=False`)!
    p_constrained = EnginePolicyConfig(
        policy_name="morphserve",
        model_family="internvl_u",
        routing_mode="dual_path",
        num_gpus=8,
        gpu_memory_quota_mib=12288.0,
    )
    assert MorphServeClusterEngine._soft_role_affinity_enabled(p_constrained) is False

    # Explicit policy flag `enable_soft_role_affinity=True` enables it for constrained `bridge_mllm_dit` + `dual_path`
    p_constrained_on = EnginePolicyConfig(
        policy_name="morphserve",
        model_family="internvl_u",
        routing_mode="dual_path",
        num_gpus=8,
        gpu_memory_quota_mib=12288.0,
        enable_soft_role_affinity=True,
    )
    assert MorphServeClusterEngine._soft_role_affinity_enabled(p_constrained_on) is True

    # Unconstrained 40 GB InternVL-U -> disabled even when flag is True (Regime A keeps both VLM & Decoder resident!)
    p_unconstrained = EnginePolicyConfig(
        policy_name="morphserve",
        model_family="internvl_u",
        routing_mode="dual_path",
        num_gpus=8,
        enable_soft_role_affinity=True,
    )
    assert MorphServeClusterEngine._soft_role_affinity_enabled(p_unconstrained) is False

    # BAGEL tight_mot -> disabled even when flag is True
    p_bagel = EnginePolicyConfig(
        policy_name="morphserve",
        model_family="bagel",
        routing_mode="dual_path",
        num_gpus=8,
        gpu_memory_quota_mib=35840.0,
        enable_soft_role_affinity=True,
    )
    assert MorphServeClusterEngine._soft_role_affinity_enabled(p_bagel) is False

    # Frozen baselines -> strictly disabled (C3 parity)
    for mode in ("sticky_least_loaded", "twostage_shm", "static_nccl_fission"):
        p_base = EnginePolicyConfig(
            policy_name=mode,
            model_family="internvl_u",
            routing_mode=mode,
            num_gpus=8,
            gpu_memory_quota_mib=12288.0,
            enable_soft_role_affinity=True,
        )
        assert MorphServeClusterEngine._soft_role_affinity_enabled(p_base) is False

    # Env override cleanly enables/disables for unit tests & A/B sweeps
    monkeypatch.setenv("MORPHSERVE_SOFT_ROLE_AFFINITY", "1")
    assert MorphServeClusterEngine._soft_role_affinity_enabled(p_constrained) is True
    assert MorphServeClusterEngine._soft_role_affinity_enabled(p_unconstrained) is False
    monkeypatch.setenv("MORPHSERVE_SOFT_ROLE_AFFINITY", "0")
    assert MorphServeClusterEngine._soft_role_affinity_enabled(p_constrained_on) is False

    # WorkerState JSON round-trip preserves `soft_role` cleanly
    ws = WorkerState(gpu_id=0, role="hybrid", expert_alpha=0.0, soft_role="vlm")
    ws2 = WorkerState.from_dict(ws.to_dict())
    assert ws2.soft_role == "vlm"
