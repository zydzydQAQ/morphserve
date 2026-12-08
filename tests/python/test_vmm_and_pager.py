"""Public-seam TDD tests for `TriPoolVMM`, `VmmNaiveCache`, `LayerExpertPager`, and `NumaMemfdMirror`."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from typing import Any

import numpy as np
import pytest

from morphserve.kernels import cow_fork_context
from morphserve.vmm import (
    ExpertPartitionSpec,
    LayerExpertPager,
    LayerPackPlan,
    NumaMemfdMirror,
    ParamSlice,
    TriPoolVMM,
    VmmNaiveCache,
    VmmOutOfMemoryError,
)

MIB = 1024**2


@dataclass
class _FakeOpaqueOutput:
    """Non-dict, non-tensor output verifying `TriPoolVMM` delegates custom cloning strictly to `clone_fn`."""

    sample: bytearray
    tag: str


class _SpyPacer:
    """Deterministic `HalfNodeH2DPacer` double recording process-slot enter/exit transitions."""

    def __init__(self) -> None:
        self.entered_ranks: list[int] = []
        self.exited_ranks: list[int] = []
        self.active_count: int = 0

    @contextmanager
    def acquire_process_slot(self, rank: int):
        self.entered_ranks.append(int(rank))
        self.active_count += 1
        try:
            yield self
        finally:
            self.active_count -= 1
            self.exited_ranks.append(int(rank))


class _FakeScopedVae:
    """Synthetic VAE exercising `TriPoolVMM` Arena-2 transient spikes during encode/decode."""

    def __init__(self, vmm: TriPoolVMM, spike_mib: int) -> None:
        self._vmm = vmm
        self._spike_mib = int(spike_mib)
        self.encode_calls = 0
        self.decode_calls = 0

    def encode(self, payload: Any) -> Any:
        self.encode_calls += 1
        self._vmm.allocate_transient_mib(self._spike_mib)
        return payload

    def decode(self, payload: Any) -> Any:
        self.decode_calls += 1
        self._vmm.allocate_transient_mib(self._spike_mib)
        return payload


def _make_sim_vmm(
    *,
    super_pool_mib: int = 16,
    fine_kv_pool_mib: int = 8,
    super_handle_mib: int = 8,
    allow_overflow: bool = False,
    materialize_va_bytes: bool = True,
    kv_swap_high_watermark: float = 0.85,
    kv_swap_low_watermark: float = 0.65,
    kv_swap_min_idle_s: float = 0.0,
) -> TriPoolVMM:
    return TriPoolVMM(
        device=0,
        super_pool_mib=super_pool_mib,
        fine_kv_pool_mib=fine_kv_pool_mib,
        super_handle_mib=super_handle_mib,
        transient_va_gib=1,
        kv_va_gib=1,
        allow_overflow=allow_overflow,
        simulated=True,
        materialize_va_bytes=materialize_va_bytes,
        kv_swap_high_watermark=kv_swap_high_watermark,
        kv_swap_low_watermark=kv_swap_low_watermark,
        kv_swap_min_idle_s=kv_swap_min_idle_s,
        init_torch_cuda=False,
    )


def _fill_cache_4mib(cache: VmmNaiveCache, tag: int) -> tuple[np.ndarray, np.ndarray]:
    """Append 1 layer of K and V (2 MiB each = 4 MiB total) into `cache` using public `append_kv`."""
    # 32 tokens x [128, 128] float32 = 32 * 65536 = 2 MiB per K or V
    k = np.full((32, 128, 128), float(tag), dtype=np.float32)
    v = np.full((32, 128, 128), float(tag) + 0.5, dtype=np.float32)
    cache.append_kv(0, k, v)
    return k, v


def test_kv_inplace_va_stability_and_cow_isolation() -> None:
    vmm = _make_sim_vmm(super_pool_mib=16, fine_kv_pool_mib=16, super_handle_mib=8)
    cache = VmmNaiveCache(num_layers=2, vmm=vmm, max_seq_len=4096)
    fork_cache: VmmNaiveCache | None = None
    try:
        # BAGEL-like row size: 4 x 128 float16 = 1024 B/token -> 2048 tokens per 2 MiB page
        rng = np.random.default_rng(2026)
        k_part1 = rng.standard_normal((1500, 4, 128)).astype(np.float16)
        v_part1 = rng.standard_normal((1500, 4, 128)).astype(np.float16)
        k_part2 = rng.standard_normal((1000, 4, 128)).astype(np.float16)
        v_part2 = rng.standard_normal((1000, 4, 128)).astype(np.float16)

        for lidx in range(2):
            cache.append_kv(lidx, k_part1, v_part1)
        k0_before, _, len_before = cache.get_layer_kv(0)
        ptr_before = int(k0_before.data_ptr())
        assert len_before == 1500
        assert cache.peek_seq_len(0) == 1500
        assert cache.logical_bytes() == 2 * 2 * 1500 * 1024

        # Grow across the 2 MiB physical page boundary (1500 -> 2500 tokens): VA base must stay identical
        for lidx in range(2):
            cache.append_kv(lidx, k_part2, v_part2)
        k0_after, v0_after, len_after = cache.get_layer_kv(0)
        assert len_after == 2500
        assert int(k0_after.data_ptr()) == ptr_before
        assert np.array_equal(np.asarray(k0_after[:1500]), k_part1)
        assert np.array_equal(np.asarray(k0_after[1500:]), k_part2)
        assert np.array_equal(np.asarray(v0_after[1500:]), v_part2)

        # Read-only append (`update_past_key_values=False`) leaves cached length unchanged
        k_probe = np.zeros((4, 4, 128), dtype=np.float16)
        v_probe = np.zeros((4, 4, 128), dtype=np.float16)
        k_ro, _ = cache.append_kv(0, k_probe, v_probe, update_past_key_values=False)
        assert k_ro.shape[0] == 2504
        assert cache.peek_seq_len(0) == 2500

        # CoW fork aliases parent storage initially, then isolates on write without mutating parent
        forked_ctx = cow_fork_context(
            {"past_key_values": cache, "kv_lens": [2500], "ropes": [1]},
            prefix_len=1500,
            cache_factory=lambda n: VmmNaiveCache(n, vmm=vmm, max_seq_len=4096),
        )
        fork_cache = forked_ctx["past_key_values"]
        assert fork_cache is not None
        k_fork_before, _, _ = fork_cache.get_layer_kv(0)
        assert int(k_fork_before.data_ptr()) == ptr_before

        k_delta = np.ones((8, 4, 128), dtype=np.float16) * np.float16(7.0)
        v_delta = np.ones((8, 4, 128), dtype=np.float16) * np.float16(-3.0)
        fork_cache.append_kv(0, k_delta, v_delta)

        k_fork_after, _, fork_len = fork_cache.get_layer_kv(0)
        assert fork_len == 1508
        assert int(k_fork_after.data_ptr()) != ptr_before
        assert np.array_equal(np.asarray(k_fork_after[:1500]), k_part1)
        assert np.array_equal(np.asarray(k_fork_after[1500:]), k_delta)
        # Parent remains completely isolated
        k_parent_check, _, parent_len = cache.get_layer_kv(0)
        assert parent_len == 2500
        assert np.array_equal(np.asarray(k_parent_check[:1500]), k_part1)
        assert np.array_equal(np.asarray(k_parent_check[1500:]), k_part2)
    finally:
        if fork_cache is not None:
            fork_cache.close()
        cache.close()
        vmm.shutdown()


def test_nested_transient_scope_and_custom_clone_fn() -> None:
    vmm = _make_sim_vmm(super_pool_mib=24, fine_kv_pool_mib=0, super_handle_mib=8)
    try:
        with pytest.raises(RuntimeError):
            vmm.allocate_transient_mib(8)

        assert vmm.scope_depth == 0
        with vmm.transient_scope():
            assert vmm.scope_depth == 1
            p_outer = vmm.allocate_transient_mib(8)
            assert p_outer != 0
            assert vmm.stats().transient_mapped_handles_current == 1

            with vmm.transient_scope():
                assert vmm.scope_depth == 2
                p_inner = vmm.allocate_transient_mib(8)
                assert p_inner != 0 and p_inner != p_outer
                assert vmm.stats().transient_mapped_handles_current == 2

            # Exiting inner scope must keep outer scope mapped (no premature bulk unmap)
            assert vmm.scope_depth == 1
            assert vmm.stats().transient_mapped_handles_current >= 1
            assert vmm.stats().transient_scope_flushes == 0

        # Exiting outermost scope flushes and reclaims all Arena-2 super handles
        assert vmm.scope_depth == 0
        assert vmm.stats().transient_mapped_handles_current == 0
        assert vmm.stats().transient_scope_flushes == 1

        # Custom `clone_fn` clones opaque outputs without `tripool.py` knowing `diffusers`
        source_buf = bytearray(b"latent-payload-0123456789")
        cloner_calls: list[str] = []

        def custom_cloner(obj: _FakeOpaqueOutput) -> _FakeOpaqueOutput:
            cloner_calls.append(obj.tag)
            return _FakeOpaqueOutput(sample=bytearray(obj.sample), tag=obj.tag)

        def produce_inside_scope() -> _FakeOpaqueOutput:
            vmm.allocate_transient_mib(8)
            return _FakeOpaqueOutput(sample=source_buf, tag="vae_out")

        cloned = vmm.run_in_transient_scope(produce_inside_scope, clone_fn=custom_cloner)
        assert cloner_calls == ["vae_out"]
        assert isinstance(cloned, _FakeOpaqueOutput)
        assert bytes(cloned.sample) == bytes(source_buf)
        source_buf[:] = b"X" * len(source_buf)
        assert bytes(cloned.sample) == b"latent-payload-0123456789"
        assert vmm.stats().transient_mapped_handles_current == 0

        # Without `clone_fn`, generic `_clone_outputs` does not inspect custom object attributes
        opaque = _FakeOpaqueOutput(sample=bytearray(b"untouched"), tag="plain")
        returned = vmm.run_in_transient_scope(lambda: opaque)
        assert returned is opaque
    finally:
        vmm.shutdown()


def test_active_turn_scope_unpinning_and_multi_session_exclusion() -> None:
    # 16 MiB fine pool -> holds 3 caches x 4 MiB = 12 MiB (75% occupancy)
    vmm = _make_sim_vmm(
        super_pool_mib=0,
        fine_kv_pool_mib=16,
        super_handle_mib=8,
        kv_swap_high_watermark=0.80,
        kv_swap_low_watermark=0.50,
        kv_swap_min_idle_s=0.0,
    )
    c1 = VmmNaiveCache(num_layers=1, vmm=vmm, max_seq_len=128, max_row_bytes=65536)
    c2 = VmmNaiveCache(num_layers=1, vmm=vmm, max_seq_len=128, max_row_bytes=65536)
    c3 = VmmNaiveCache(num_layers=1, vmm=vmm, max_seq_len=128, max_row_bytes=65536)
    try:
        k1, _ = _fill_cache_4mib(c1, tag=11)
        k2, _ = _fill_cache_4mib(c2, tag=22)
        k3, _ = _fill_cache_4mib(c3, tag=33)

        # `active_turn_scope(mark_thinking_on_exit=False)` must pin during turn and unpin in C++ on exit
        c1.mark_thinking(trigger_watermark_check=False)
        with c1.active_turn_scope(mark_thinking_on_exit=False):
            assert c1.is_pinned_active is True
            # Even with no exclude list, C++ pinned session cannot be evicted
            c2.mark_thinking(trigger_watermark_check=False)
            c3.mark_thinking(trigger_watermark_check=False)
            reclaimed = vmm.reclaim_thinking_kv_bytes(
                4 * MIB, sync=True, exclude_caches=(c2, c3)
            )
            assert reclaimed == 0
            assert not c1.is_swapped

        # After exiting with `mark_thinking_on_exit=False`, `c1` is unpinned in both Python and C++
        assert c1.is_pinned_active is False
        assert c1.is_thinking is False
        c1.mark_thinking(trigger_watermark_check=False)

        # Multi-session exclusion via `exclude_caches=(c1, c2)` must spare BOTH c1 and c2 and evict ONLY c3
        reclaimed_c3 = vmm.reclaim_thinking_kv_bytes(
            4 * MIB, sync=True, exclude_caches=(c1, c2)
        )
        assert reclaimed_c3 >= 4 * MIB
        assert not c1.is_swapped
        assert not c2.is_swapped
        assert c3.is_swapped

        # Restore c3 and verify bit-exact round-trip through Host Pinned DRAM
        assert c3.ensure_resident() is True
        k3_restored, _, _ = c3.get_layer_kv(0)
        assert np.array_equal(np.asarray(k3_restored), k3)
        c3.mark_thinking(trigger_watermark_check=False)

        # Multi-session exclusion via `exclude_session_ids` on watermark eviction must spare BOTH c1 and c3
        wm_evicted = vmm.maybe_evict_thinking_kv_on_high_watermark(
            sync=True,
            exclude_session_ids=(c1.session_id, c3.session_id),
            extra_needed_bytes=4 * MIB,
        )
        assert wm_evicted >= 4 * MIB
        assert not c1.is_swapped
        assert c2.is_swapped
        assert not c3.is_swapped

        # Restore c2 and confirm exact contents across all caches
        assert c2.ensure_resident() is True
        assert np.array_equal(np.asarray(c1.get_layer_kv(0)[0]), k1)
        assert np.array_equal(np.asarray(c2.get_layer_kv(0)[0]), k2)
    finally:
        c1.close()
        c2.close()
        c3.close()
        vmm.shutdown()


@pytest.mark.parametrize("vae_encode_restore,expected_alpha", [("sync", 1.0), ("none", 0.0)])
def test_expert_headroom_generation_mode_pacer_and_vae_restore(
    vae_encode_restore: str, expected_alpha: float
) -> None:
    # 16 MiB total pool = 2 x 8 MiB super handles (2 expert layers x 8 MiB stride)
    vmm = _make_sim_vmm(
        super_pool_mib=16,
        fine_kv_pool_mib=0,
        super_handle_mib=8,
        allow_overflow=False,
        materialize_va_bytes=True,
        kv_swap_min_idle_s=0.0,
    )
    vae = _FakeScopedVae(vmm, spike_mib=16)
    plans = [
        LayerPackPlan(
            layer_idx=lid,
            used_bytes=4096,
            params=[ParamSlice(name=f"w{lid}", offset=0, nbytes=4096, shape=(1024,), dtype_str="float32")],
        )
        for lid in range(2)
    ]
    spec = ExpertPartitionSpec(
        name=f"test_exp_{vae_encode_restore}",
        plans=plans,
        layer_stride_bytes=8 * MIB,
        hook_modules=[],
        vae_module=vae,
        install_module_hooks=False,
        vae_encode_restore=vae_encode_restore,
    )
    pager = LayerExpertPager(spec, numa_node=0)
    mirror = NumaMemfdMirror.create(nbytes=16 * MIB, numa_node=0, name=f"exp_{vae_encode_restore}")
    think_cache = VmmNaiveCache(num_layers=2, vmm=vmm, max_seq_len=128, max_row_bytes=65536)
    pacer = _SpyPacer()
    try:
        pager.attach_mirror(mirror, owns_mirror=True)
        assert pager.owns_mirror is True
        pager.bind_vmm(vmm, initial_alpha=0.5)
        assert pager.resident_alpha() == pytest.approx(0.5)

        # Occupy the remaining 8 MiB with a thinking KV cache (2 layers x 4 MiB)
        for lidx in range(2):
            k = np.full((32, 128, 128), float(lidx + 1), dtype=np.float32)
            v = np.full((32, 128, 128), float(lidx + 2), dtype=np.float32)
            think_cache.append_kv(lidx, k, v)
        think_cache.mark_thinking(trigger_watermark_check=False)

        # `generation_mode` atomically calls `ensure_expert_headroom`, acquires pacer, and streams missing layers
        with pager.generation_mode(prefetch_all=True, pacer=pacer, rank=3):
            assert pager.is_generation_active is True
            assert pager.resident_alpha() == pytest.approx(1.0)
            assert pager.all_resident_synced is True
            assert think_cache.is_swapped is True
        assert pager.is_generation_active is False
        assert pacer.entered_ranks == [3]
        assert pacer.exited_ranks == [3]
        assert pacer.active_count == 0

        # When already 100% resident, `generation_mode` must NOT acquire the H2D pacer
        with pager.generation_mode(prefetch_all=True, pacer=pacer, rank=3):
            assert pager.resident_alpha() == pytest.approx(1.0)
        assert pacer.entered_ranks == [3]

        # Declarative `vae_encode_restore`: encode triggers 16 MiB transient spike evicting unpinned expert layers
        assert vae.encode("marker") == "marker"
        assert vae.encode_calls == 1
        assert pager.resident_alpha() == pytest.approx(expected_alpha)
        assert vmm.stats().transient_mapped_handles_current == 0
    finally:
        think_cache.close()
        pager.close()
        vmm.shutdown()


def test_invalid_vae_encode_restore_rejected() -> None:
    with pytest.raises(ValueError):
        ExpertPartitionSpec(
            name="bad_spec",
            plans=[],
            layer_stride_bytes=8 * MIB,
            hook_modules=[],
            vae_encode_restore="invalid_mode",
        )


def test_vmm_out_of_memory_error_uniform_on_exhaustion() -> None:
    vmm = _make_sim_vmm(super_pool_mib=8, fine_kv_pool_mib=4, super_handle_mib=8, allow_overflow=False)
    cache = VmmNaiveCache(num_layers=3, vmm=vmm, max_seq_len=128, max_row_bytes=65536)
    try:
        with cache.active_turn_scope(mark_thinking_on_exit=False):
            for lidx in range(3):
                k = np.ones((32, 128, 128), dtype=np.float32)
                v = np.ones((32, 128, 128), dtype=np.float32)
                cache.append_kv(lidx, k, v)  # 3 x 4 MiB = 12 MiB -> pool completely full

            with pytest.raises(VmmOutOfMemoryError):
                vmm.kv_alloc_page()

            with vmm.transient_scope():
                with pytest.raises(VmmOutOfMemoryError):
                    vmm.allocate_transient_mib(8)
    finally:
        cache.close()
        vmm.shutdown()

    # Verify explicit `max_pool_bytes` cap is accepted cleanly (used by `kv_vmm_only` / `prism_tetriserve_coloc`)
    vmm_cap = TriPoolVMM(
        device=0,
        super_pool_mib=8,
        fine_kv_pool_mib=4,
        super_handle_mib=8,
        transient_va_gib=1,
        kv_va_gib=1,
        allow_overflow=False,
        simulated=True,
        max_pool_bytes=12 * MIB,
        init_torch_cuda=False,
    )
    try:
        assert vmm_cap.max_pool_bytes == 12 * MIB
        assert int(vmm_cap.stats_dict()["pool_total_bytes"]) >= 12 * MIB
    finally:
        vmm_cap.shutdown()


def test_numa_memfd_mirror_cross_fd_shared_mapping() -> None:
    payload = bytes((i * 73 + 19) & 0xFF for i in range(4096))
    owner = NumaMemfdMirror.create(
        nbytes=64 * 1024,
        numa_node=0,
        name="ms_test_shared_mirror",
        populate_bytes=payload,
    )
    attached: NumaMemfdMirror | None = None
    try:
        assert owner.is_owner is True
        assert owner.fd >= 0
        assert owner.inode != 0
        assert owner.read_bytes(0, len(payload)) == payload

        attached = NumaMemfdMirror.attach_proc_fd(os.getpid(), owner.fd, owner.nbytes, numa_node=0)
        assert attached.is_owner is False
        assert attached.inode == owner.inode
        assert attached.read_bytes(0, len(payload)) == payload

        patch = b"morphserve-shared-memfd-coherency-check"
        attached.write_bytes(8192, patch)
        assert owner.read_bytes(8192, len(patch)) == patch
    finally:
        if attached is not None:
            attached.close()
        owner.close()


def test_expert_pager_restore_free_super_layers_async_bounded_by_free_handles() -> None:
    prefetch_calls: list[tuple[int, int, int]] = []

    class _FakeVmm:
        def __init__(self, resident: int, free_super: int, handle_bytes: int = 64 * MIB) -> None:
            self.resident = resident
            self.free_super = free_super
            self.handle_bytes = handle_bytes

        def expert_resident_count(self, _eid: int) -> int:
            return self.resident

        def stats_dict(self) -> dict[str, int]:
            return {"super_pool_free_handles": self.free_super, "super_handle_bytes": self.handle_bytes}

        def prefetch_expert_async(self, eid: int, start: int, end: int) -> int:
            prefetch_calls.append((eid, start, end))
            return max(0, end - start)

    spec = ExpertPartitionSpec(
        name="bagel_test",
        plans=[LayerPackPlan(layer_idx=i, used_bytes=512 * MIB, params=[]) for i in range(28)],
        layer_stride_bytes=512 * MIB,
        hook_modules=[],
        vae_module=None,
    )
    pager = LayerExpertPager(spec)
    pager.expert_id = 0

    # 1. Partial eviction (20/28 resident) with 18 free super handles (18*64MiB = 1152MiB -> 2 layers @ 512MiB).
    pager.vmm = _FakeVmm(resident=20, free_super=18)
    assert pager._has_pending_async_prefetch is False
    q1 = pager.restore_free_super_layers_async()
    assert q1 == 2
    assert prefetch_calls == [(0, 20, 22)]
    assert pager._has_pending_async_prefetch is True

    # 2. Not enough free super handles for even 1 layer (< 8 handles) -> returns 0 without prefetching.
    prefetch_calls.clear()
    pager._has_pending_async_prefetch = False
    pager.vmm = _FakeVmm(resident=20, free_super=7)
    assert pager.restore_free_super_layers_async() == 0
    assert prefetch_calls == []
    assert pager._has_pending_async_prefetch is False

    # 3. Already 28/28 resident -> returns 0.
    pager.vmm = _FakeVmm(resident=28, free_super=64)
    assert pager.restore_free_super_layers_async() == 0
    assert prefetch_calls == []


def test_vmm_naive_cache_split_half_56mib_floor_swap_and_promotion() -> None:
    """Verify split-half shared 2 MiB K/V regions halve BAGEL's 28-layer floor from 112 MiB to 56 MiB,
    preserve 100% bit-exactness across Host Pinned DRAM swap-out/in, and promote seamlessly above 1 MiB/kind."""
    vmm = _make_sim_vmm(super_pool_mib=16, fine_kv_pool_mib=128, super_handle_mib=8)
    cache = VmmNaiveCache(num_layers=28, vmm=vmm, max_seq_len=4096)
    try:
        rng = np.random.default_rng(777)
        # BAGEL 4x128 float16 = 1024 B/token -> 256 tokens = 256 KiB <= 1 MiB half-page
        k_init = [rng.standard_normal((256, 4, 128)).astype(np.float16) for _ in range(28)]
        v_init = [rng.standard_normal((256, 4, 128)).astype(np.float16) for _ in range(28)]
        for lidx in range(28):
            cache.append_kv(lidx, k_init[lidx], v_init[lidx])

        # Exact 28 shared regions = 56 MiB physical floor (halving 112 MiB!)
        assert cache.allocated_regions == 28
        assert cache.mapped_bytes == 56 * MIB
        k0, v0, ln0 = cache.get_layer_kv(0)
        assert ln0 == 256
        assert int(v0.data_ptr()) - int(k0.data_ptr()) == 1 * MIB
        assert np.array_equal(np.asarray(k0), k_init[0])
        assert np.array_equal(np.asarray(v0), v_init[0])

        # Swap out to Host Pinned DRAM and swap back in: BOTH K and V must survive bit-exact!
        reclaimed = cache.swap_out_async()
        assert reclaimed == 56 * MIB
        assert cache.is_swapped is True
        assert cache.mapped_bytes == 0
        restored = cache.swap_in_async()
        assert restored == 56 * MIB
        assert cache.is_swapped is False
        for lidx in (0, 13, 27):
            kr, vr, lr = cache.get_layer_kv(lidx)
            assert lr == 256
            assert np.array_equal(np.asarray(kr), k_init[lidx])
            assert np.array_equal(np.asarray(vr), v_init[lidx])

        # Grow layer 0 past the 1 MiB (1,024-token) split-half boundary -> seamless promotion to 2 dedicated regions!
        k_more = rng.standard_normal((900, 4, 128)).astype(np.float16)
        v_more = rng.standard_normal((900, 4, 128)).astype(np.float16)
        cache.append_kv(0, k_more, v_more)
        assert cache.allocated_regions == 29  # 27 shared + 2 dedicated for layer 0
        assert cache.mapped_bytes == (27 * 2 + 2 * 2) * MIB
        k0_p, v0_p, ln0_p = cache.get_layer_kv(0)
        assert ln0_p == 1156
        assert np.array_equal(np.asarray(k0_p[:256]), k_init[0])
        assert np.array_equal(np.asarray(k0_p[256:]), k_more)
        assert np.array_equal(np.asarray(v0_p[:256]), v_init[0])
        assert np.array_equal(np.asarray(v0_p[256:]), v_more)

        # Fast-AR decode path works across mixed shared (layers 1..27) and promoted (layer 0) layers!
        assert cache.prepare_fast_ar_decode(reserve_tokens=16) is True
        step_k = rng.standard_normal((4, 128)).astype(np.float16)
        step_v = rng.standard_normal((4, 128)).astype(np.float16)
        for lidx in range(28):
            cache.append_ar_token_fast(lidx, step_k, step_v)
        cache.flush_fast_ar()
        assert cache.peek_seq_len(0) == 1157
        assert cache.peek_seq_len(1) == 257
        assert np.array_equal(np.asarray(cache.get_layer_kv(1)[0][-1]), step_k)
        assert np.array_equal(np.asarray(cache.get_layer_kv(1)[1][-1]), step_v)

        # Truncate to 0 releases all regions cleanly
        cache.truncate(0)
        assert cache.allocated_regions == 0
        assert cache.mapped_bytes == 0
    finally:
        cache.close()
        vmm.shutdown()


def test_lazy_host_mirror_bind_and_on_demand_materialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Fix 8: native 40 GB defers host memfd mirror creation until an eviction is actually requested,
    while quota mode / partial residency keeps eager shared NUMA mirror."""
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.engine.worker_proc import should_use_lazy_host_mirror

    monkeypatch.delenv("MORPHSERVE_LAZY_HOST_MIRROR", raising=False)
    monkeypatch.delenv("MORPHSERVE_40GB_ARENA2_VAE", raising=False)
    p_native = EnginePolicyConfig.from_preset("morphserve", num_gpus=8)
    assert should_use_lazy_host_mirror(p_native) is True
    p_frac_full = EnginePolicyConfig.from_preset("morphserve", num_gpus=8, gpu_memory_fraction=1.0)
    assert should_use_lazy_host_mirror(p_frac_full) is True
    p_frac_quota = EnginePolicyConfig.from_preset("morphserve", num_gpus=8, gpu_memory_fraction=0.875)
    assert should_use_lazy_host_mirror(p_frac_quota) is False
    p_quota = EnginePolicyConfig.from_preset("morphserve", num_gpus=8, gpu_memory_quota_mib=35840.0)
    assert should_use_lazy_host_mirror(p_quota) is False
    p_partial = EnginePolicyConfig.from_preset("morphserve", num_gpus=2, initial_alphas={0: 0.5, 1: 1.0})
    assert should_use_lazy_host_mirror(p_partial) is False
    p_partial_str = EnginePolicyConfig.from_preset("morphserve", num_gpus=2)
    p_partial_str.initial_alphas = {"0": 0.5, "1": 1.0}  # type: ignore[assignment]
    assert should_use_lazy_host_mirror(p_partial_str) is False
    monkeypatch.setenv("MORPHSERVE_40GB_ARENA2_VAE", "1")
    assert should_use_lazy_host_mirror(p_native) is False
    monkeypatch.delenv("MORPHSERVE_40GB_ARENA2_VAE", raising=False)
    monkeypatch.setenv("MORPHSERVE_LAZY_HOST_MIRROR", "0")
    assert should_use_lazy_host_mirror(p_native) is False
    monkeypatch.delenv("MORPHSERVE_LAZY_HOST_MIRROR", raising=False)

    # Simulated VMM lazy bind_vmm(mirror=None, initial_alpha=1.0) -> 0 host mirror until set_residency_alpha(<1.0)!
    vmm = _make_sim_vmm(super_pool_mib=16, fine_kv_pool_mib=4, super_handle_mib=8, allow_overflow=True)
    plans = [
        LayerPackPlan(
            layer_idx=lid,
            used_bytes=4096,
            params=[ParamSlice(name=f"l{lid}.w", offset=0, nbytes=4096, shape=(1024,), dtype_str="torch.float32")],
        )
        for lid in range(2)
    ]
    spec = ExpertPartitionSpec(name="lazy_exp", plans=plans, layer_stride_bytes=8 * MIB, hook_modules=[], install_module_hooks=False)
    pager = LayerExpertPager(spec, numa_node=0)
    try:
        info = pager.bind_vmm(vmm, initial_alpha=1.0)
        assert info["lazy_host_mirror"] is True
        assert pager.mirror is None
        assert pager.resident_alpha() == pytest.approx(1.0)
        # Generation mode without eviction must keep mirror=None (0 host SHM allocated).
        with pager.generation_mode(prefetch_all=True):
            assert pager.mirror is None
        assert pager.mirror is None

        # Scoped VAE call with sufficient Arena-2 headroom MUST keep mirror=None (no eager 12.25 GiB SHM).
        pager._should_scope_vae_predicate = lambda _is_dec: True
        wrapped_ok = pager._wrap_vae_callable(lambda x: x, is_decode=True)
        assert wrapped_ok("vae_ok") == "vae_ok"
        assert pager.mirror is None
        assert pager.resident_alpha() == pytest.approx(1.0)

        # If Arena-2 genuinely hits OOM while experts are pinned, lazy mirror materializes and retries cleanly.
        oom_attempts = [0]

        def _oom_once_vae(x: str) -> str:
            oom_attempts[0] += 1
            if oom_attempts[0] == 1:
                raise RuntimeError("CUDA out of memory in Arena-2")
            return f"retried:{x}"

        wrapped_oom = pager._wrap_vae_callable(_oom_once_vae, is_decode=True)
        assert wrapped_oom("ok") == "retried:ok"
        assert oom_attempts[0] == 2
        assert pager.mirror is not None
        assert pager.owns_mirror is True

        # Reset to a fresh lazy pager to verify:
        # (a) Failed `set_expert_host_mirror()` leaves `pager.mirror is None` and `_lazy_pinned_no_mirror is True`
        #     (never a dangling closed mirror that would allow Drop-Clean eviction of unmirrored GPU weights), and
        # (b) Successful `set_residency_alpha(<1.0)` triggers lazy materialization cleanly.
        pager.close()
        pager = LayerExpertPager(spec, numa_node=0)
        info2 = pager.bind_vmm(vmm, initial_alpha=1.0)
        assert info2["lazy_host_mirror"] is True
        assert pager.mirror is None
        orig_set_hm = vmm.set_expert_host_mirror

        def _boom_set_hm(*_a: Any, **_kw: Any) -> None:
            raise RuntimeError("injected cuMemHostRegister failure")

        monkeypatch.setattr(vmm, "set_expert_host_mirror", _boom_set_hm)
        with pytest.raises(RuntimeError, match="injected cuMemHostRegister failure"):
            pager.materialize_host_mirror_from_vmm()
        assert pager.mirror is None
        assert pager._lazy_pinned_no_mirror is True
        monkeypatch.setattr(vmm, "set_expert_host_mirror", orig_set_hm)

        # Requesting a Drop-Clean eviction lazily materializes and registers the host mirror first!
        pager.set_residency_alpha(0.5)
        assert pager.mirror is not None
        assert pager.owns_mirror is True
        assert pager.resident_alpha() == pytest.approx(0.5)

        # Verify `worker_proc._adapter_kv_free_bytes` never eagerly evaluates `available_kv_bytes`
        # when an adapter only exposes `reported_kv_free_bytes()`.
        from morphserve.engine.worker_proc import _adapter_kv_free_bytes

        class _OnlyReportedAdapter:
            def reported_kv_free_bytes(self) -> int:
                return 123456

        assert _adapter_kv_free_bytes(_OnlyReportedAdapter()) == 123456

        # Verify `suppress_vae_encode_restore()` suppresses standalone `vae_encode_restore="sync"` reload.
        spec_sync = ExpertPartitionSpec(
            name="sync_vae",
            plans=plans,
            layer_stride_bytes=8 * MIB,
            hook_modules=[],
            install_module_hooks=False,
            vae_encode_restore="sync",
        )
        p_sync = LayerExpertPager(spec_sync, numa_node=0)
        p_sync.vmm = vmm
        p_sync.expert_id = pager.expert_id
        p_sync.mirror = pager.mirror
        p_sync._should_scope_vae_predicate = lambda _is_dec: True
        wrapped_enc = p_sync._wrap_vae_callable(lambda x: x, is_decode=False)
        with p_sync.suppress_vae_encode_restore():
            assert wrapped_enc("ok") == "ok"
        assert vmm.expert_resident_count(pager.expert_id) == 1
        # Outside suppression, standalone Arena-2 encode still triggers sync restore when alpha < 1.
        assert wrapped_enc("ok") == "ok"
        assert vmm.expert_resident_count(pager.expert_id) == 2

        # Verify shape-aware `_should_scope_vae_predicate` receives (height, width, batch_size) from 4D tensors.
        seen_shapes: list[tuple[bool, int | None, int | None, int | None]] = []

        def _shape_pred(
            is_dec: bool,
            *,
            height: int | None = None,
            width: int | None = None,
            batch_size: int | None = None,
        ) -> bool:
            seen_shapes.append((bool(is_dec), height, width, batch_size))
            return False

        _shape_pred._accepts_vae_shape = True  # type: ignore[attr-defined]
        p_sync.set_scope_vae_gate(_shape_pred)
        w_dec = p_sync._wrap_vae_callable(lambda *a, **kw: (a, kw), is_decode=True)
        w_enc = p_sync._wrap_vae_callable(lambda *a, **kw: (a, kw), is_decode=False)
        _T = lambda shp: type("_FakeTensor", (), {"shape": shp})()
        w_dec(_T((1, 16, 64, 64)))
        w_dec(_T((1, 16, 128, 128)))
        w_dec(_T((2, 16, 128, 128)))
        w_dec(sample=_T((1, 16, 128, 128)))
        w_enc(latents=_T((1, 3, 1024, 1024)))
        assert seen_shapes == [
            (True, 512, 512, 1),
            (True, 1024, 1024, 1),
            (True, 1024, 1024, 2),
            (True, 1024, 1024, 1),
            (False, 1024, 1024, 1),
        ]

        # Verify Python `TriPoolVMM.fine_to_super_coalesces()` & `stats_dict()["fine_to_super_coalesces"]`.
        vmm_c = TriPoolVMM(
            device=0, super_pool_mib=24, fine_kv_pool_mib=8, super_handle_mib=8,
            transient_va_gib=1, kv_va_gib=1, allow_overflow=False, simulated=True,
        )
        try:
            sid_c = vmm_c.kv_session_create()
            rid_c = vmm_c.kv_region_alloc(32 * MIB, session_id=sid_c)
            vmm_c.kv_region_ensure(rid_c, 32 * MIB)
            assert vmm_c.stats_dict()["super_pool_total_handles"] == 0
            vmm_c.kv_region_free(rid_c)
            st_c = vmm_c.stats_dict()
            assert st_c["super_pool_total_handles"] == 3
            assert st_c["fine_to_super_coalesces"] == 3
            assert vmm_c.fine_to_super_coalesces() == 3
            vmm_c.reset_suite_stats()
            assert vmm_c.fine_to_super_coalesces() == 0
            assert vmm_c.stats_dict()["fine_to_super_coalesces"] == 0
            vmm_c.kv_session_destroy(sid_c)
        finally:
            vmm_c.shutdown()
    finally:
        pager.close()
        vmm.shutdown()


def test_vmm_naive_cache_cow_child_rebind_on_promote_mutation_gen_and_o1_swap_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug A2 & Perf B4 regressions:
    - Weakref CoW child is automatically rebound to new dedicated VAs BEFORE `_promote_shared_layer`
      frees the old split-half region (never dangling VA), preserving `_vmm_owner_ref` & bit-exactness;
    - `mutation_gen` increments on every mutating op;
    - `swapped_aligned_bytes()` reports exact granularity-aligned bytes;
    - `is_swapped` uses O(1) `kv_session_any_swapped` instead of scanning all per-layer regions."""
    import gc
    import weakref

    vmm = _make_sim_vmm(super_pool_mib=16, fine_kv_pool_mib=64, super_handle_mib=8)
    parent = VmmNaiveCache(num_layers=2, vmm=vmm, max_seq_len=4096)
    child: VmmNaiveCache | None = None
    try:
        rng = np.random.default_rng(4242)
        # 256 tokens x [4, 128] float16 = 256 KiB <= 1 MiB split-half page -> shared region per layer
        k_init = rng.standard_normal((256, 4, 128)).astype(np.float16)
        v_init = rng.standard_normal((256, 4, 128)).astype(np.float16)
        gen0 = parent.mutation_gen
        for lidx in range(2):
            parent.append_kv(lidx, k_init, v_init)
        assert parent.mutation_gen > gen0
        assert parent.allocated_regions == 2  # split-half shared regions

        # CoW fork a prefix of 180 tokens into `child`
        forked_ctx = cow_fork_context(
            {"past_key_values": parent, "kv_lens": [256], "ropes": [1]},
            prefix_len=180,
            cache_factory=lambda n: VmmNaiveCache(n, vmm=vmm, max_seq_len=4096),
        )
        child = forked_ctx["past_key_values"]
        assert child is not None
        parent.register_cow_child(child, prefix_len=180)
        ck_before, cv_before, _ = child.get_layer_kv(0)
        old_k_ptr, old_v_ptr = int(ck_before.data_ptr()), int(cv_before.data_ptr())
        assert old_v_ptr - old_k_ptr == 1 * MIB  # inside split-half shared region

        # Grow parent layer 0 past 1 MiB -> `_promote_shared_layer` reallocates K/V & frees old region!
        gen_before_promote = parent.mutation_gen
        k_more = rng.standard_normal((900, 4, 128)).astype(np.float16)
        v_more = rng.standard_normal((900, 4, 128)).astype(np.float16)
        parent.append_kv(0, k_more, v_more)
        assert parent.mutation_gen > gen_before_promote

        # Child layer 0 MUST be rebound to parent's NEW live dedicated VAs (bit-exact, owner ref intact!)
        pk_after, pv_after, _ = parent.get_layer_kv(0)
        ck_after, cv_after, c_len = child.get_layer_kv(0)
        assert c_len == 180
        assert int(ck_after.data_ptr()) == int(pk_after.data_ptr())
        assert int(cv_after.data_ptr()) == int(pv_after.data_ptr())
        assert int(ck_after.data_ptr()) != old_k_ptr
        assert int(cv_after.data_ptr()) != old_v_ptr
        assert getattr(ck_after, "_vmm_owner_ref")() is parent
        assert getattr(cv_after, "_vmm_owner_ref")() is parent
        assert np.array_equal(np.asarray(ck_after), k_init[:180])
        assert np.array_equal(np.asarray(cv_after), v_init[:180])

        # Child weakref does NOT pin child in memory once closed/dropped
        child_wref = weakref.ref(child)
        child.close()
        del forked_ctx, ck_before, cv_before, ck_after, cv_after, child
        child = None
        gc.collect()
        assert child_wref() is None

        # `swapped_aligned_bytes()` reports exact 2 MiB-aligned HBM bytes for all swapped regions
        # Layer 0 has 2 dedicated regions (4 MiB), layer 1 has 1 shared region (2 MiB) -> 6 MiB total
        reclaimed = parent.swap_out_async()
        assert reclaimed == 6 * MIB
        assert parent.swapped_aligned_bytes() == 6 * MIB
        assert parent.ensure_resident() is True
        assert parent.swapped_aligned_bytes() == 0

        # Perf B4: O(1) `kv_session_any_swapped` avoids per-region FFI scan in `is_swapped`
        region_calls = {"n": 0}
        session_calls = {"n": 0}
        orig_reg_is_swapped = vmm.kv_region_is_swapped

        def _spy_reg(rid: int) -> bool:
            region_calls["n"] += 1
            return orig_reg_is_swapped(rid)

        def _spy_sess(sid: int) -> bool:
            session_calls["n"] += 1
            assert sid == parent.session_id
            return False

        monkeypatch.setattr(vmm, "kv_region_is_swapped", _spy_reg)
        monkeypatch.setattr(vmm, "kv_session_any_swapped", _spy_sess)
        assert parent.is_swapped is False
        assert session_calls["n"] == 1
        assert region_calls["n"] == 0
    finally:
        if child is not None:
            child.close()
        parent.close()
        vmm.shutdown()


def test_pager_preemption_suspend_pacer_join_order_and_resume_oom_rollback() -> None:
    """Bug A9.1, A9.2, A9.4 & `suspend_generation_for_preemption()` regressions."""
    import threading
    import time

    events: list[str] = []
    h2d_release = threading.Event()
    pinned_history: list[bool] = []
    headroom_calls: list[int] = []

    class _MockVmm:
        device = 0
        is_simulated = False

        def __init__(self) -> None:
            self.resident = 0
            self.fail_prefetch = False

        def expert_resident_count(self, _eid: int) -> int:
            return self.resident

        def ensure_expert_headroom(self, _eid: int, needed_bytes: int, **_kw: Any) -> int:
            headroom_calls.append(int(needed_bytes))
            return 0

        def set_expert_pinned(self, _eid: int, pinned: bool) -> None:
            pinned_history.append(bool(pinned))

        def prefetch_expert_async(self, _eid: int, start: int, end: int) -> int:
            if self.fail_prefetch:
                raise VmmOutOfMemoryError("injected prefetch OOM")
            return max(0, end - start)

        def sync_expert_h2d(self, _eid: int) -> None:
            h2d_release.wait(timeout=2.0)
            events.append("h2d_done")

        def wait_expert_layer(self, _eid: int, _lid: int, _stream: int = 0) -> None:
            return None

        def run_in_transient_scope(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            self.resident = 0
            return fn(*args, **kwargs)

    class _OrderPacer:
        @contextmanager
        def acquire_process_slot(self, _rank: int):
            events.append("pacer_enter")
            try:
                yield self
            finally:
                events.append("pacer_exit")

    plans = [LayerPackPlan(layer_idx=i, used_bytes=4096, params=[]) for i in range(4)]
    spec = ExpertPartitionSpec(
        name="a9_test",
        plans=plans,
        layer_stride_bytes=8 * MIB,
        hook_modules=[],
        install_module_hooks=False,
        vae_encode_restore="async",
    )
    pager = LayerExpertPager(spec, should_wait_predicate=lambda: True)
    vmm = _MockVmm()
    pager.vmm = vmm
    pager.expert_id = 0
    pager.mirror = object()  # type: ignore[assignment]
    pacer = _OrderPacer()

    # 1) Bug A9.1: `generation_mode` finally MUST join `h2d_thread` BEFORE exiting pacer!
    def _unblock_soon() -> None:
        time.sleep(0.02)
        h2d_release.set()

    t = threading.Thread(target=_unblock_soon, daemon=True)
    t.start()
    with pager.generation_mode(prefetch_all=True, pacer=pacer, rank=0):
        assert pager.is_generation_active is True
    t.join(timeout=2.0)
    assert events == ["pacer_enter", "h2d_done", "pacer_exit"]

    # 2) `suspend_generation_for_preemption()` releases active pacer with `sync_stream=True` and clears state
    sync_flags: list[bool] = []
    pager._generation_active = True
    pager._all_resident_synced = True
    pager._waited_layers.add(0)
    pager._active_pacer_release_cb = lambda sync_stream: sync_flags.append(bool(sync_stream))
    pager.suspend_generation_for_preemption()
    assert sync_flags == [True]
    assert pager.is_generation_active is False
    assert pager.all_resident_synced is False
    assert len(pager._waited_layers) == 0

    # 3) Bug A9.2: `resume_generation_prefetch_async` rolls back pin & generation state on prefetch OOM
    pinned_history.clear()
    vmm.resident = 0
    vmm.fail_prefetch = True
    with pytest.raises(VmmOutOfMemoryError, match="injected prefetch OOM"):
        pager.resume_generation_prefetch_async(pacer=pacer, rank=0)
    assert pinned_history == [True, False]
    assert pager.is_generation_active is False

    # 4) Bug A9.4: `vae_encode_restore="async"` calls `_ensure_expert_headroom` before `prefetch_expert_async`
    vmm.fail_prefetch = False
    vmm.resident = 4
    headroom_calls.clear()
    wrapped_enc = pager._wrap_vae_callable(lambda x: x, is_decode=False)
    assert wrapped_enc("img") == "img"
    assert headroom_calls == [4 * 8 * MIB]


def test_bug_a7_numa_mirror_refcount_and_vmm_shutdown_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug A7 regression:
    - Shared `NumaMemfdMirror` refcounts `pin_cuda()`/`unpin_cuda()` so rank 0 shutting down
      keeps host memory CUDA-pinned for active rank 1 until rank 1 also shuts down;
    - `TriPoolVMM._shutdown_impl` ALWAYS invokes `ms_vmm_shutdown` BEFORE `mirror.unpin_cuda()`."""
    mirror = NumaMemfdMirror.create(nbytes=64 * 1024, numa_node=0, name="ms_test_a7_refcount")
    vmm0 = _make_sim_vmm(super_pool_mib=16, fine_kv_pool_mib=0, super_handle_mib=8)
    vmm1 = _make_sim_vmm(super_pool_mib=16, fine_kv_pool_mib=0, super_handle_mib=8)
    try:
        vmm0.register_expert(num_layers=1, layer_stride_mib=8, mirror=mirror)
        vmm1.register_expert(num_layers=1, layer_stride_mib=8, mirror=mirror)
        assert mirror.pinned is True
        assert mirror.cuda_pin_refcount == 2

        order: list[str] = []
        orig_unpin = mirror.unpin_cuda

        def _spy_unpin() -> None:
            order.append("mirror_unpin_cuda")
            orig_unpin()

        orig_lib = vmm0.lib
        orig_c_shutdown = orig_lib.ms_vmm_shutdown

        class _LibProxy:
            def __getattr__(self, name: str) -> Any:
                if name == "ms_vmm_shutdown":
                    def _wrapped(h: Any) -> int:
                        order.append("ms_vmm_shutdown")
                        return int(orig_c_shutdown(h))
                    return _wrapped
                return getattr(orig_lib, name)

        monkeypatch.setattr(mirror, "unpin_cuda", _spy_unpin)
        vmm0.lib = _LibProxy()  # type: ignore[assignment]

        # Shutting down rank 0: ms_vmm_shutdown runs FIRST, then unpin_cuda decrements 2 -> 1 (still pinned!)
        vmm0.shutdown()
        assert order == ["ms_vmm_shutdown", "mirror_unpin_cuda"]
        assert mirror.cuda_pin_refcount == 1
        assert mirror.pinned is True

        # Shutting down rank 1: decrements 1 -> 0 and unpins cleanly!
        vmm1.shutdown()
        assert mirror.cuda_pin_refcount == 0
        assert mirror.pinned is False
    finally:
        vmm0.shutdown()
        vmm1.shutdown()
        mirror.close()

