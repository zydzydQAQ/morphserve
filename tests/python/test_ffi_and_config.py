"""Interface tests for pure binary C ABI (`_ffi.py`), orthogonal configs (`config.py`), and `telemetry.py`."""

from __future__ import annotations

import ctypes
import pytest

from crossfade._ffi import (
    CF_ERR_OOM,
    CfVmmStatsC,
    VmmOutOfMemoryError,
    VmmStats,
    check_runtime_rc,
    control_lib,
    runtime_lib,
)
from crossfade.config import ClusterConfig, PreemptConfig, TopologySpec, VmmConfig
from crossfade.telemetry import is_oom_exception, percentile


def test_control_and_runtime_libraries_load_independently() -> None:
    clib = control_lib()
    rlib = runtime_lib()
    assert clib is not None
    assert rlib is not None

    # Exercise live C++ EdfScheduler via binary C ABI (zero tuned knobs).
    edf = clib.cf_edf_create(100.0, 0)
    assert edf
    try:
        assert clib.cf_edf_predicted_ar_step_ms(edf, 1) == 0.0
        assert float(clib.cf_edf_record_segment(edf, 0, 10.0, 1024)) == pytest.approx(10.0)
        assert float(clib.cf_edf_predicted_segment_ms(edf, 0, 2304)) == pytest.approx(22.5)
        assert float(clib.cf_edf_record_ar_batch(edf, 20.0, 1)) == pytest.approx(20.0)
        assert float(clib.cf_edf_record_ar_batch(edf, 32.0, 4)) == pytest.approx(32.0)
        assert float(clib.cf_edf_predicted_ar_step_ms(edf, 4)) == pytest.approx(32.0)
        assert 1 <= int(clib.cf_edf_analytical_max_batch(edf, -1.0, 0)) <= 16
    finally:
        clib.cf_edf_destroy(edf)

    # Exercise live C++ simulated TriPoolVMM via binary C ABI.
    cfg_c = VmmConfig(super_pool_mib=16, fine_kv_pool_mib=8, super_handle_mib=8, allow_overflow=False).to_c(
        device=0, simulated=True
    )
    vmm = rlib.cf_vmm_create(ctypes.byref(cfg_c))
    assert vmm
    try:
        st = CfVmmStatsC()
        rlib.cf_vmm_get_stats(vmm, ctypes.byref(st))
        snap = VmmStats.from_c(st)
        assert snap.pool_total_bytes == 24 * 1024 * 1024
        assert snap.pool_free_bytes == 24 * 1024 * 1024
        assert int(rlib.cf_vmm_shutdown(vmm)) == 0
    finally:
        rlib.cf_vmm_destroy(vmm)


def test_runtime_oom_maps_to_typed_exception() -> None:
    with pytest.raises(VmmOutOfMemoryError):
        check_runtime_rc(CF_ERR_OOM, "test_alloc")
    assert is_oom_exception(VmmOutOfMemoryError("pool exhausted"))
    assert is_oom_exception(RuntimeError("CUDA out of memory"))
    assert not is_oom_exception(ValueError("bad shape"))


def test_config_roundtrip_and_topology_helpers() -> None:
    topo = TopologySpec.a100_default(num_gpus=16, gpus_per_node=8)
    assert topo.same_node(0, 7)
    assert not topo.same_node(0, 8)
    assert topo.half_group_id(0) == 0
    assert topo.half_group_id(4) == 1
    assert topo.half_group_id(8) == 2
    assert topo.intra_half_cap_gbps == 19.67
    assert topo.inter_socket_cap_gbps == 9.98
    assert topo.inter_node_cap_gbps == 1.12
    assert TopologySpec.from_dict(topo.to_dict()) == topo

    from crossfade._ffi import CfRouterConfigC, CfVmmConfigC, CfWorkerStateC

    rc_fields = {name for name, _ in CfRouterConfigC._fields_}
    assert "overlap_efficiency" not in rc_fields and "map_overhead_ms_full" not in rc_fields
    assert "use_live_contention" in rc_fields
    ws_fields = {name for name, _ in CfWorkerStateC._fields_}
    assert "p2p_concurrent_links" not in ws_fields and "active_h2d_transfers" not in ws_fields and "role" not in ws_fields
    vc_fields = {name for name, _ in CfVmmConfigC._fields_}
    assert "kv_swap_high_watermark" not in vc_fields
    assert "kv_swap_low_watermark" not in vc_fields
    assert "kv_swap_min_idle_s" not in vc_fields
    assert "kv_va_gib" not in vc_fields
    assert VmmConfig().super_handle_mib == 0 and VmmConfig().super_pool_mib == 0 and VmmConfig().fine_kv_pool_mib == 0

    cfg = ClusterConfig(
        name="custom",
        num_gpus=8,
        model_family="internvl_u",
        routing_mode="dual_path",
        use_live_contention=False,
        initial_alphas=((0, 0.0), (1, 0.0), (2, 1.0)),
        vmm=VmmConfig(super_pool_mib=6656, fine_kv_pool_mib=32, super_handle_mib=16, allow_overflow=False),
        preempt=PreemptConfig(mode="step_preemptive", tpot_slo_ms=80.0),
    )
    assert cfg.resolved_arch == "bridge_mllm_dit"
    assert VmmConfig().batch_invariant_decode is True
    assert PreemptConfig().max_ar_batch_size is None
    assert ClusterConfig.from_dict(cfg.to_dict()) == cfg


@pytest.mark.parametrize(
    ("vals", "pct", "expected"),
    [
        ([], 50.0, 0.0),
        ([10.0], 95.0, 10.0),
        ([10.0, 20.0, 30.0, 40.0], 50.0, 25.0),
        ([10.0, 20.0, 30.0, 40.0], 100.0, 40.0),
    ],
)
def test_percentile_table(vals: list[float], pct: float, expected: float) -> None:
    assert percentile(vals, pct) == expected
