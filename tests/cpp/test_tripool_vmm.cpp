#include "morphserve/runtime/numa_mirror.hpp"
#include "morphserve/vmm/tripool_vmm.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace morphserve::vmm {

struct TriPoolVMMTestPeer {
    static void set_layer_state(TriPoolVMM& vmm, int expert_id, int layer_idx, int state_code) {
        std::lock_guard<std::mutex> lock(vmm.mu_);
        auto& lyr = vmm.experts_.at(static_cast<size_t>(expert_id)).layers.at(static_cast<size_t>(layer_idx));
        lyr.state = static_cast<TriPoolVMM::LayerState>(state_code);
    }
    static void* h2d_stream(TriPoolVMM& vmm) {
        std::lock_guard<std::mutex> lock(vmm.mu_);
        return vmm.h2d_stream_;
    }
    static void set_region_state(TriPoolVMM& vmm, int32_t region_id, int state_code) {
        std::lock_guard<std::mutex> lock(vmm.mu_);
        auto& reg = vmm.kv_regions_.at(static_cast<size_t>(region_id));
        vmm.set_region_state_locked(reg, static_cast<TriPoolVMM::KvRegionState>(state_code));
    }
};

}  // namespace morphserve::vmm

namespace {

constexpr size_t kMiB = 1ULL << 20;

int g_failures = 0;

#define MS_EXPECT(cond)                                                                         \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond "\n";           \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define MS_EXPECT_THROW(expr, ExType)                                                           \
    do {                                                                                        \
        bool caught_expected = false;                                                           \
        try {                                                                                   \
            (void)(expr);                                                                       \
        } catch (const ExType&) {                                                               \
            caught_expected = true;                                                             \
        } catch (const std::exception& ex) {                                                    \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #expr                 \
                      << " threw unexpected std::exception: " << ex.what() << "\n";             \
            ++g_failures;                                                                       \
        }                                                                                       \
        if (!caught_expected) {                                                                 \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": expected " #ExType      \
                      << " from " #expr "\n";                                                   \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

uint8_t pattern_byte(size_t tag, size_t idx) noexcept {
    return static_cast<uint8_t>(((idx * 131U) ^ (tag * 37U) ^ (idx >> 8U)) & 0xFFU);
}

void fill_pattern(void* dst, size_t len, size_t tag) {
    auto* p = static_cast<uint8_t*>(dst);
    for (size_t i = 0; i < len; ++i) {
        p[i] = pattern_byte(tag, i);
    }
}

bool verify_pattern(const void* src, size_t len, size_t tag) {
    const auto* p = static_cast<const uint8_t*>(src);
    for (size_t i = 0; i < len; ++i) {
        if (p[i] != pattern_byte(tag, i)) {
            return false;
        }
    }
    return true;
}

using morphserve::runtime::NumaMemfdMirror;
using morphserve::vmm::HostMmapPageAdapter;
using morphserve::vmm::PageBackend;
using morphserve::vmm::TriPoolVMM;
using morphserve::vmm::TriPoolVMMConfig;
using morphserve::vmm::TriPoolVMMTestPeer;
using morphserve::vmm::UnifiedVmmStatsPod;
using morphserve::vmm::VmmOutOfMemoryError;

void test_pool_conservation_carving_bundling_and_coalesce() {
    TriPoolVMMConfig cfg;
    cfg.device = 0;
    cfg.super_pool_mib = 192;   // 3 x 64 MiB super handles
    cfg.fine_kv_pool_mib = 64;  // 32 x 2 MiB fine pages -> 256 MiB total
    cfg.super_handle_mib = 64;
    cfg.transient_va_gib = 1;
    cfg.kv_va_gib = 1;
    cfg.allow_overflow = false;
    cfg.simulated = true;
    cfg.materialize_sim_va = false;

    auto vmm = TriPoolVMM::create(cfg);
    MS_EXPECT(vmm->is_simulated());

    const int eid = vmm->expert_register(3, 64, nullptr, 0);
    MS_EXPECT(eid == 0);
    MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 3) == 0);
    MS_EXPECT(vmm->expert_resident_count(eid) == 3);
    MS_EXPECT(vmm->kv_free_bytes(/*for_dit=*/false) == 256 * kMiB);
    MS_EXPECT(vmm->kv_free_bytes(/*for_dit=*/true) == 64 * kMiB);

    // Grow KV across full 256 MiB: evicts all 3 unpinned expert layers and carves 3 x 64 MiB -> 96 x 2 MiB
    const uint64_t sid = vmm->kv_session_create();
    const int32_t rid = vmm->kv_region_alloc(256 * kMiB, sid);
    MS_EXPECT(rid >= 0);
    MS_EXPECT(vmm->kv_region_ensure(rid, 256 * kMiB, nullptr) != 0);
    MS_EXPECT(vmm->expert_resident_count(eid) == 0);

    UnifiedVmmStatsPod st{};
    vmm->get_stats(&st);
    MS_EXPECT(st.pool_total_bytes == 256 * kMiB);
    MS_EXPECT(st.super_to_fine_carves == 3);
    MS_EXPECT(st.super_pool_total_handles == 0);
    MS_EXPECT(st.fine_pool_total_pages == 128);
    MS_EXPECT(st.kv_mapped_pages_current == 128);
    MS_EXPECT(st.overflow_creates == 0);

    // Free KV -> online coalescing restores 100% of carved super-handles while keeping base_fine_pages_ warm
    MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
    vmm->get_stats(&st);
    MS_EXPECT(st.super_pool_total_handles == 3);
    MS_EXPECT(st.fine_pool_total_pages == 32);
    MS_EXPECT(st.fine_pool_free_pages == 32);
    MS_EXPECT(st.pool_total_bytes == 256 * kMiB);
    MS_EXPECT(vmm->fine_to_super_coalesces() == 3);
    MS_EXPECT(vmm->coalesce_fine_to_super(0) == 0);

    // Hysteresis buffer test: holding 1 x 64 MiB KV + freeing 1 x 64 MiB carved KV leaves exactly sub_pages_
    // (32 < 2 * sub_pages_) idle fine pages, so online coalescing holds back while explicit coalesce still works.
    const int32_t rid_hold = vmm->kv_region_alloc(64 * kMiB, sid);
    const int32_t rid_buf = vmm->kv_region_alloc(64 * kMiB, sid);
    MS_EXPECT(vmm->kv_region_ensure(rid_hold, 64 * kMiB, nullptr) != 0);
    MS_EXPECT(vmm->kv_region_ensure(rid_buf, 64 * kMiB, nullptr) != 0);
    MS_EXPECT(vmm->kv_region_free(rid_buf, nullptr) == 0);
    vmm->get_stats(&st);
    MS_EXPECT(st.super_pool_total_handles == 2);
    MS_EXPECT(st.fine_pool_total_pages == 64);
    MS_EXPECT(st.fine_pool_free_pages == 32);
    MS_EXPECT(vmm->coalesce_fine_to_super(1) == 1);
    vmm->get_stats(&st);
    MS_EXPECT(st.super_pool_total_handles == 3);
    MS_EXPECT(st.fine_pool_total_pages == 32);
    MS_EXPECT(vmm->coalesce_fine_to_super(0) == 0);
    MS_EXPECT(vmm->kv_region_free(rid_hold, nullptr) == 0);
    vmm->get_stats(&st);
    MS_EXPECT(st.fine_pool_free_pages == 32);
    MS_EXPECT(st.pool_total_bytes == 256 * kMiB);

    // Pin all 3 expert layers on super handles; 64 MiB transient scratchpad bundles the 32 base fine pages
    MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 3) == 0);
    MS_EXPECT(vmm->expert_set_pinned(eid, 1) == 0);
    vmm->scope_begin();
    void* tr = vmm->transient_alloc(64 * kMiB, nullptr);
    MS_EXPECT(tr != nullptr);
    vmm->get_stats(&st);
    MS_EXPECT(st.fine_to_super_bundles == 1);
    MS_EXPECT(st.transient_fine_bundles_current == 1);
    MS_EXPECT(st.fine_pool_free_pages == 0);
    MS_EXPECT(st.pool_total_bytes == 256 * kMiB);

    vmm->transient_free(tr, 64 * kMiB, nullptr);
    MS_EXPECT(vmm->scope_end(nullptr) == 0);
    vmm->get_stats(&st);
    MS_EXPECT(st.transient_fine_bundles_current == 0);
    MS_EXPECT(st.fine_pool_free_pages == 32);
    MS_EXPECT(st.pool_total_bytes == 256 * kMiB);

    MS_EXPECT(vmm->expert_set_pinned(eid, 0) == 0);
    vmm->kv_session_destroy(sid);
    MS_EXPECT(vmm->shutdown() == 0);
}

void test_strict_cap_bundling_carve_before_overflow_and_no_phantom_overflow() {
    // 1. Strict-cap (allow_overflow=false) preserves fine-to-super bundling without eager coalescing
    //    (Module 1 Test 5 contract: fine_to_super_bundles > 0, overflow_creates == 0, explicit coalesce still works).
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 256;   // 4 x 64 MiB
        cfg.fine_kv_pool_mib = 64;  // 32 x 2 MiB (base_fine_pages_ = 32)
        cfg.super_handle_mib = 64;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.max_pool_bytes = 320 * kMiB;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const uint64_t sid_a = vmm->kv_session_create();
        const uint64_t sid_b = vmm->kv_session_create();
        const int32_t rid_a = vmm->kv_region_alloc(64 * kMiB, sid_a);
        const int32_t rid_b = vmm->kv_region_alloc(192 * kMiB, sid_b);
        MS_EXPECT(vmm->kv_region_ensure(rid_a, 64 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->kv_region_ensure(rid_b, 192 * kMiB, nullptr) != 0);

        // Session B carved 3 super handles -> super_pool_total=1, fine_pool_total=128
        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.super_to_fine_carves == 3);
        MS_EXPECT(st.super_pool_total_handles == 1);
        MS_EXPECT(st.fine_pool_total_pages == 128);
        MS_EXPECT(st.pool_total_bytes == 320 * kMiB);

        // Free Session B -> 96 free fine pages: online coalescing restores 2 super handles while keeping
        // 1 * sub_pages_ (32 pages) warm as hysteresis buffer (`super_pool_total=3`, `fine_pool_free=32`).
        MS_EXPECT(vmm->kv_region_free(rid_b, nullptr) == 0);
        vmm->get_stats(&st);
        MS_EXPECT(st.super_pool_total_handles == 3);
        MS_EXPECT(st.fine_pool_total_pages == 64);
        MS_EXPECT(st.fine_pool_free_pages == 32);
        MS_EXPECT(st.overflow_creates == 0);

        // 256 MiB transient allocation takes 3 free super handles + 1 fine-to-super bundle from the hysteresis buffer
        vmm->scope_begin();
        void* tr = vmm->transient_alloc(256 * kMiB, nullptr);
        MS_EXPECT(tr != nullptr);
        vmm->get_stats(&st);
        MS_EXPECT(st.fine_to_super_bundles == 1);
        MS_EXPECT(st.transient_fine_bundles_current == 1);
        MS_EXPECT(st.overflow_creates == 0);
        MS_EXPECT(st.pool_total_bytes == 320 * kMiB);

        vmm->transient_free(tr, 256 * kMiB, nullptr);
        MS_EXPECT(vmm->scope_end(nullptr) == 0);

        // Explicit coalesce_fine_to_super drains the remaining hysteresis-buffered super handle cleanly under strict cap
        MS_EXPECT(vmm->coalesce_fine_to_super(1) == 1);
        vmm->get_stats(&st);
        MS_EXPECT(st.super_pool_total_handles == 4);
        MS_EXPECT(st.fine_pool_total_pages == 32);
        MS_EXPECT(st.pool_total_bytes == 320 * kMiB);
        MS_EXPECT(st.overflow_creates == 0);

        MS_EXPECT(vmm->kv_region_free(rid_a, nullptr) == 0);
        vmm->kv_session_destroy(sid_a);
        vmm->kv_session_destroy(sid_b);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 2. pop_fine_handle_locked MUST carve free_super_handles_ BEFORE allocating overflow handles
    //    when allow_overflow=true && max_pool_bytes > 0.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 128;   // 2 x 64 MiB
        cfg.fine_kv_pool_mib = 4;   // 2 x 2 MiB
        cfg.super_handle_mib = 64;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = true;
        cfg.max_pool_bytes = 256 * kMiB;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(140 * kMiB, sid);
        MS_EXPECT(vmm->kv_region_ensure(rid, 6 * kMiB, nullptr) != 0);

        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.super_to_fine_carves == 1);
        MS_EXPECT(st.overflow_creates == 0);
        MS_EXPECT(st.pool_total_bytes == 132 * kMiB);

        // Only after all free super handles are carved does fallback overflow trigger
        MS_EXPECT(vmm->kv_region_ensure(rid, 134 * kMiB, nullptr) != 0);
        vmm->get_stats(&st);
        MS_EXPECT(st.super_to_fine_carves == 2);
        MS_EXPECT(st.overflow_creates == 1);
        MS_EXPECT(st.pool_total_bytes == 134 * kMiB);

        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 3. Verify HostMmapPageAdapter has no phantom 8 GiB overflow when allow_overflow=true
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 16;
        cfg.fine_kv_pool_mib = 8;
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = true;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        MS_EXPECT(vmm->kv_free_bytes(/*for_dit=*/false) == 24 * kMiB);
        MS_EXPECT(vmm->kv_free_bytes(/*for_dit=*/false, 16 * kMiB) == 40 * kMiB);
        MS_EXPECT(vmm->shutdown() == 0);
    }
}

void test_async_streamer_expert_h2d_bit_exact() {
    // 1. materialize_sim_va=true: real async streamer_thread_ bit-exact H2D payload verification
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 16;   // 4 x 4 MiB super handles
        cfg.fine_kv_pool_mib = 4;  // 2 x 2 MiB fine pages
        cfg.super_handle_mib = 4;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        constexpr int kLayers = 4;
        constexpr size_t kStrideBytes = 4 * kMiB;
        auto mirror = NumaMemfdMirror::create(kLayers * kStrideBytes, 0, "tripool_async_expert");
        for (int l = 0; l < kLayers; ++l) {
            fill_pattern(
                mirror->data() + static_cast<size_t>(l) * kStrideBytes,
                kStrideBytes,
                100U + static_cast<size_t>(l));
        }

        const int eid = vmm->expert_register(kLayers, 4, mirror->data(), mirror->nbytes());
        MS_EXPECT(eid == 0);
        MS_EXPECT(vmm->expert_layer_stride_bytes(eid) == kStrideBytes);
        for (int l = 0; l < kLayers; ++l) {
            MS_EXPECT(vmm->expert_set_layer_used_bytes(eid, l, kStrideBytes) == 0);
        }

        const int queued = vmm->expert_prefetch_async(eid, 0, kLayers);
        MS_EXPECT(queued == kLayers);
        for (int l = 0; l < kLayers; ++l) {
            MS_EXPECT(vmm->expert_wait_layer(eid, l, nullptr) == 0);
            MS_EXPECT(vmm->expert_is_resident(eid, l) == 1);
            const uint64_t lva = vmm->expert_layer_va(eid, l);
            MS_EXPECT(lva != 0);
            MS_EXPECT(verify_pattern(
                reinterpret_cast<const void*>(lva), kStrideBytes, 100U + static_cast<size_t>(l)));
        }
        MS_EXPECT(vmm->expert_sync_h2d(eid) == 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == kLayers);

        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.expert_prefetch_layers_completed == static_cast<uint64_t>(kLayers));
        MS_EXPECT(st.expert_h2d_bytes_total == static_cast<uint64_t>(kLayers) * kStrideBytes);

        // Evict range and re-prefetch single layer via wait_layer demand-load
        MS_EXPECT(vmm->expert_evict_range(eid, 2, 4, nullptr) == 2);
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);
        MS_EXPECT(vmm->expert_wait_layer(eid, 3, nullptr) == 0);
        MS_EXPECT(vmm->expert_is_resident(eid, 3) == 1);
        MS_EXPECT(verify_pattern(
            reinterpret_cast<const void*>(vmm->expert_layer_va(eid, 3)), kStrideBytes, 103U));

        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 2. materialize_sim_va=false: async streamer_thread_ must safely skip non-materialized VAs without segfault
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 128;
        cfg.fine_kv_pool_mib = 16;
        cfg.super_handle_mib = 64;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        std::vector<uint8_t> small_host(4096, 0xAB);
        const int eid = vmm->expert_register(2, 64, small_host.data(), small_host.size());
        MS_EXPECT(eid == 0);
        MS_EXPECT(vmm->expert_prefetch_async(eid, 0, 2) == 2);
        MS_EXPECT(vmm->expert_wait_layer(eid, 0, nullptr) == 0);
        MS_EXPECT(vmm->expert_wait_layer(eid, 1, nullptr) == 0);
        MS_EXPECT(vmm->expert_sync_h2d(eid) == 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);
        MS_EXPECT(vmm->shutdown() == 0);
    }
}

void test_async_kv_swap_roundtrip_and_cancel_race() {
    // 1. Bit-exact async swap-out -> kv_flush_swaps -> swap-in roundtrip + cancel_queued_swap_out race
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 32;
        cfg.fine_kv_pool_mib = 32;  // 16 x 2 MiB fine pages
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(8 * kMiB, sid);
        MS_EXPECT(rid >= 0);
        const uint64_t va = vmm->kv_region_ensure(rid, 4 * kMiB, nullptr);
        MS_EXPECT(va != 0);
        fill_pattern(reinterpret_cast<void*>(va), 4 * kMiB, 77U);

        MS_EXPECT(vmm->kv_region_swap_out_async(rid, 4 * kMiB, nullptr) == 2);
        MS_EXPECT(vmm->kv_flush_swaps() == 0);
        MS_EXPECT(vmm->kv_region_is_swapped(rid) == 1);
        MS_EXPECT(vmm->kv_region_mapped_bytes(rid) == 0);
        MS_EXPECT(vmm->kv_region_swapped_bytes(rid) == 4 * kMiB);

        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.kv_swap_outs_total == 1);
        MS_EXPECT(st.kv_swapped_pages_current == 2);
        MS_EXPECT(st.kv_swap_d2h_bytes_total == 4 * kMiB);
        MS_EXPECT(st.kv_host_pinned_pool_bytes >= 4 * kMiB);

        MS_EXPECT(vmm->kv_region_swap_in_async(rid, nullptr) == 2);
        MS_EXPECT(vmm->kv_region_is_swapped(rid) == 0);
        MS_EXPECT(vmm->kv_region_va(rid) == va);
        MS_EXPECT(vmm->kv_region_mapped_bytes(rid) == 4 * kMiB);
        MS_EXPECT(verify_pattern(reinterpret_cast<const void*>(va), 4 * kMiB, 77U));

        vmm->get_stats(&st);
        MS_EXPECT(st.kv_swap_ins_total == 1);
        MS_EXPECT(st.kv_swapped_pages_current == 0);
        MS_EXPECT(st.kv_swap_h2d_bytes_total == 4 * kMiB);
        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);

        // Race kv_region_swap_in_async against queued swap-outs across 16 regions to exercise
        // cancel_queued_swap_out_locked and SWAP_OUT_FINISHING synchronization concurrently with streamer_thread_.
        constexpr size_t kNumRegions = 16;
        std::vector<int32_t> rids(kNumRegions, -1);
        std::vector<uint64_t> vas(kNumRegions, 0);
        for (size_t i = 0; i < kNumRegions; ++i) {
            rids[i] = vmm->kv_region_alloc(2 * kMiB, sid);
            MS_EXPECT(rids[i] >= 0);
            vas[i] = vmm->kv_region_ensure(rids[i], 2 * kMiB, nullptr);
            MS_EXPECT(vas[i] != 0);
            fill_pattern(reinterpret_cast<void*>(vas[i]), 2 * kMiB, 200U + i);
        }

        UnifiedVmmStatsPod before{};
        vmm->get_stats(&before);
        for (size_t i = 0; i < kNumRegions; ++i) {
            MS_EXPECT(vmm->kv_region_swap_out_async(rids[i], 2 * kMiB, nullptr) == 1);
        }
        // Immediately swap back in reverse order so tail regions cancel while still SWAP_OUT_QUEUED
        for (size_t i = kNumRegions; i > 0; --i) {
            MS_EXPECT(vmm->kv_region_swap_in_async(rids[i - 1], nullptr) >= 1);
        }
        MS_EXPECT(vmm->kv_flush_swaps() == 0);

        UnifiedVmmStatsPod after{};
        vmm->get_stats(&after);
        MS_EXPECT(after.kv_swapped_pages_current == 0);
        MS_EXPECT(after.kv_mapped_pages_current == kNumRegions);
        MS_EXPECT(
            (after.kv_swap_outs_total - before.kv_swap_outs_total) ==
            (after.kv_swap_ins_total - before.kv_swap_ins_total));

        for (size_t i = 0; i < kNumRegions; ++i) {
            MS_EXPECT(vmm->kv_region_is_swapped(rids[i]) == 0);
            MS_EXPECT(vmm->kv_region_va(rids[i]) == vas[i]);
            MS_EXPECT(verify_pattern(reinterpret_cast<const void*>(vas[i]), 2 * kMiB, 200U + i));
            MS_EXPECT(vmm->kv_region_free(rids[i], nullptr) == 0);
        }

        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 2. Non-materialized swap-out -> flush -> swap-in completes safely with zero segfaults
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 16;
        cfg.fine_kv_pool_mib = 8;
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(8 * kMiB, sid);
        MS_EXPECT(vmm->kv_region_ensure(rid, 4 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->kv_region_swap_out_async(rid, 4 * kMiB, nullptr) == 2);
        MS_EXPECT(vmm->kv_flush_swaps() == 0);
        MS_EXPECT(vmm->kv_region_is_swapped(rid) == 1);
        MS_EXPECT(vmm->kv_region_swap_in_async(rid, nullptr) == 2);
        MS_EXPECT(vmm->kv_region_is_swapped(rid) == 0);
        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }
}

void test_session_pinned_multi_exclude_and_ensure_expert_headroom() {
    TriPoolVMMConfig cfg;
    cfg.device = 0;
    cfg.super_pool_mib = 16;   // 2 x 8 MiB
    cfg.fine_kv_pool_mib = 8;  // 4 x 2 MiB -> 24 MiB total
    cfg.super_handle_mib = 8;
    cfg.transient_va_gib = 1;
    cfg.kv_va_gib = 1;
    cfg.allow_overflow = false;
    cfg.simulated = true;
    cfg.materialize_sim_va = true;
    cfg.kv_swap_high_watermark = 0.85;
    cfg.kv_swap_low_watermark = 0.50;
    cfg.kv_swap_min_idle_s = 0.0;

    auto vmm = TriPoolVMM::create(cfg);

    // 1. kv_session_set_pinned(sid, false) makes a session evictable WITHOUT kv_session_mark_thinking
    const uint64_t sid1 = vmm->kv_session_create();
    const int32_t rid1 = vmm->kv_region_alloc(4 * kMiB, sid1);
    const uint64_t va1 = vmm->kv_region_ensure(rid1, 4 * kMiB, nullptr);
    MS_EXPECT(va1 != 0);
    fill_pattern(reinterpret_cast<void*>(va1), 4 * kMiB, 11U);
    MS_EXPECT(vmm->kv_session_mark_active(sid1, nullptr) == 0);

    MS_EXPECT(vmm->reclaim_thinking_kv_bytes(4 * kMiB, /*sync=*/true, /*exclude=*/0, nullptr) == 0);
    MS_EXPECT(vmm->kv_region_is_swapped(rid1) == 0);

    vmm->kv_session_set_pinned(sid1, false);
    MS_EXPECT(vmm->reclaim_thinking_kv_bytes(4 * kMiB, /*sync=*/true, /*exclude=*/0, nullptr) == 4 * kMiB);
    MS_EXPECT(vmm->kv_region_is_swapped(rid1) == 1);

    MS_EXPECT(vmm->kv_session_mark_active(sid1, nullptr) == 0);
    MS_EXPECT(vmm->kv_region_is_swapped(rid1) == 0);
    MS_EXPECT(verify_pattern(reinterpret_cast<const void*>(va1), 4 * kMiB, 11U));

    // 2. Multi-session exclusion in reclaim_thinking_kv_bytes_multi
    const uint64_t sid2 = vmm->kv_session_create();
    const uint64_t sid3 = vmm->kv_session_create();
    vmm->kv_session_set_pinned(sid2, true);
    vmm->kv_session_set_pinned(sid3, true);
    const int32_t rid2 = vmm->kv_region_alloc(8 * kMiB, sid2);
    const int32_t rid3 = vmm->kv_region_alloc(12 * kMiB, sid3);
    MS_EXPECT(vmm->kv_region_ensure(rid2, 8 * kMiB, nullptr) != 0);
    MS_EXPECT(vmm->kv_region_ensure(rid3, 12 * kMiB, nullptr) != 0);

    vmm->kv_session_set_pinned(sid1, false);
    vmm->kv_session_set_pinned(sid2, false);
    vmm->kv_session_set_pinned(sid3, false);

    const uint64_t excl_pair[2] = {sid1, sid2};
    const size_t reclaimed =
        vmm->reclaim_thinking_kv_bytes_multi(24 * kMiB, /*sync=*/true, excl_pair, 2, nullptr);
    MS_EXPECT(reclaimed == 12 * kMiB);
    MS_EXPECT(vmm->kv_region_is_swapped(rid1) == 0);
    MS_EXPECT(vmm->kv_region_is_swapped(rid2) == 0);
    MS_EXPECT(vmm->kv_region_is_swapped(rid3) == 1);

    // 3. Atomic ensure_expert_headroom with multi-session exclusion
    vmm->kv_session_set_pinned(sid1, true);
    vmm->kv_session_set_pinned(sid2, true);
    MS_EXPECT(vmm->kv_session_mark_active(sid3, nullptr) == 0);
    const size_t valid2 = 8 * kMiB;
    const size_t valid3 = 12 * kMiB;
    vmm->kv_session_mark_thinking(sid2, &rid2, &valid2, 1, /*trigger_watermark=*/false, nullptr);
    vmm->kv_session_mark_thinking(sid3, &rid3, &valid3, 1, /*trigger_watermark=*/false, nullptr);
    vmm->kv_session_set_pinned(sid1, false);  // Unpinned, protected ONLY via exclude_session_ids

    const int eid = vmm->expert_register(2, 8, nullptr, 0);
    MS_EXPECT(eid == 0);

    const size_t reclaimed_for_exp = vmm->ensure_expert_headroom(eid, 16 * kMiB, &sid1, 1, nullptr);
    MS_EXPECT(reclaimed_for_exp >= 16 * kMiB);
    MS_EXPECT(vmm->kv_region_is_swapped(rid1) == 0);
    MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);
    MS_EXPECT(vmm->expert_resident_count(eid) == 2);
    MS_EXPECT(vmm->kv_region_is_swapped(rid1) == 0);

    MS_EXPECT(vmm->kv_region_free(rid1, nullptr) == 0);
    MS_EXPECT(vmm->kv_region_free(rid2, nullptr) == 0);
    MS_EXPECT(vmm->kv_region_free(rid3, nullptr) == 0);
    vmm->kv_session_destroy(sid1);
    vmm->kv_session_destroy(sid2);
    vmm->kv_session_destroy(sid3);
    MS_EXPECT(vmm->shutdown() == 0);
}

void test_nested_transient_scopes() {
    TriPoolVMMConfig cfg;
    cfg.device = 0;
    cfg.super_pool_mib = 16;  // 2 x 8 MiB
    cfg.fine_kv_pool_mib = 4;
    cfg.super_handle_mib = 8;
    cfg.transient_va_gib = 1;
    cfg.kv_va_gib = 1;
    cfg.allow_overflow = false;
    cfg.simulated = true;
    cfg.materialize_sim_va = true;

    auto vmm = TriPoolVMM::create(cfg);
    UnifiedVmmStatsPod st{};

    // Underflow guard when scope_depth_ == 0
    MS_EXPECT(vmm->scope_end(nullptr) == 0);
    vmm->get_stats(&st);
    MS_EXPECT(st.transient_scope_flushes == 0);

    // Outer scope -> inner scope: inner scope_end must NOT flush even if live_allocs == 0
    vmm->scope_begin();
    void* p1 = vmm->transient_alloc(4 * kMiB, nullptr);
    MS_EXPECT(p1 != nullptr);
    vmm->scope_begin();
    void* p2 = vmm->transient_alloc(2 * kMiB, nullptr);
    MS_EXPECT(p2 != nullptr);

    vmm->transient_free(p2, 2 * kMiB, nullptr);
    MS_EXPECT(vmm->scope_end(nullptr) == 1);  // p1 still live, depth 2 -> 1
    vmm->get_stats(&st);
    MS_EXPECT(st.transient_mapped_handles_current == 1);
    MS_EXPECT(st.transient_scope_flushes == 0);

    // Second nested scope where all allocs are freed before inner scope_end: still depth 2 -> 1 => NO flush!
    vmm->scope_begin();
    vmm->transient_free(p1, 4 * kMiB, nullptr);
    MS_EXPECT(vmm->scope_end(nullptr) == 0);  // depth 2 -> 1
    vmm->get_stats(&st);
    MS_EXPECT(st.transient_live_allocs == 0);
    MS_EXPECT(st.transient_mapped_handles_current == 1);
    MS_EXPECT(st.transient_scope_flushes == 0);

    // Outer scope_end (depth 1 -> 0): flushes 100% of transient mappings
    MS_EXPECT(vmm->scope_end(nullptr) == 0);
    vmm->get_stats(&st);
    MS_EXPECT(st.transient_mapped_handles_current == 0);
    MS_EXPECT(st.transient_scope_flushes == 1);
    MS_EXPECT(st.super_pool_free_handles == 2);

    // Extra unmatched scope_end stays guarded at 0
    MS_EXPECT(vmm->scope_end(nullptr) == 0);
    vmm->get_stats(&st);
    MS_EXPECT(st.transient_scope_flushes == 1);

    MS_EXPECT(vmm->shutdown() == 0);
}

void test_oom_exceptions_strict_and_capped() {
    // 1. allow_overflow=false exhaustion throws VmmOutOfMemoryError across KV, transient, expert load/wait
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 8;    // 1 x 8 MiB
        cfg.fine_kv_pool_mib = 4;  // 2 x 2 MiB -> 12 MiB total
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(16 * kMiB, sid);
        MS_EXPECT(vmm->kv_region_ensure(rid, 12 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->kv_session_mark_active(sid, nullptr) == 0);

        MS_EXPECT_THROW(vmm->kv_region_ensure(rid, 14 * kMiB, nullptr), VmmOutOfMemoryError);
        MS_EXPECT_THROW(vmm->kv_alloc_page(), VmmOutOfMemoryError);
        MS_EXPECT_THROW(vmm->transient_alloc(8 * kMiB, nullptr), VmmOutOfMemoryError);

        const int eid = vmm->expert_register(1, 8, nullptr, 0);
        MS_EXPECT(eid == 0);
        MS_EXPECT_THROW(vmm->expert_load_layers_sync(eid, 0, 1), VmmOutOfMemoryError);
        MS_EXPECT_THROW(vmm->expert_wait_layer(eid, 0, nullptr), VmmOutOfMemoryError);

        // Verify VMM and streamer_thread_ recover cleanly once memory is freed
        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
        MS_EXPECT(vmm->expert_prefetch_async(eid, 0, 1) == 1);
        MS_EXPECT(vmm->expert_wait_layer(eid, 0, nullptr) == 0);
        MS_EXPECT(vmm->expert_sync_h2d(eid) == 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == 1);

        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 2. allow_overflow=true + max_pool_bytes hard cap throws VmmOutOfMemoryError on KV, transient, and swap-in
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 8;
        cfg.fine_kv_pool_mib = 4;  // 12 MiB initial
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = true;
        cfg.max_pool_bytes = 20 * kMiB;  // Cap at +8 MiB growth
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        const uint64_t sid1 = vmm->kv_session_create();
        const int32_t rid1 = vmm->kv_region_alloc(24 * kMiB, sid1);
        MS_EXPECT(vmm->kv_region_ensure(rid1, 20 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->kv_session_mark_active(sid1, nullptr) == 0);

        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.pool_total_bytes == 20 * kMiB);

        MS_EXPECT_THROW(vmm->kv_region_ensure(rid1, 22 * kMiB, nullptr), VmmOutOfMemoryError);
        MS_EXPECT_THROW(vmm->transient_alloc(8 * kMiB, nullptr), VmmOutOfMemoryError);

        // Swap out rid1, fill entire 20 MiB cap with pinned sid2, then verify swap-in & mark_active throw OOM
        MS_EXPECT(vmm->kv_region_swap_out_async(rid1, 2 * kMiB, nullptr) == 10);
        MS_EXPECT(vmm->kv_flush_swaps() == 0);

        const uint64_t sid2 = vmm->kv_session_create();
        const int32_t rid2 = vmm->kv_region_alloc(20 * kMiB, sid2);
        MS_EXPECT(vmm->kv_region_ensure(rid2, 20 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->kv_session_mark_active(sid2, nullptr) == 0);

        MS_EXPECT_THROW(vmm->kv_region_swap_in_async(rid1, nullptr), VmmOutOfMemoryError);
        MS_EXPECT_THROW(vmm->kv_session_mark_active(sid1, nullptr), VmmOutOfMemoryError);

        vmm->get_stats(&st);
        MS_EXPECT(st.pool_total_bytes == 20 * kMiB);

        MS_EXPECT(vmm->kv_region_free(rid1, nullptr) == 0);
        MS_EXPECT(vmm->kv_region_free(rid2, nullptr) == 0);
        vmm->kv_session_destroy(sid1);
        vmm->kv_session_destroy(sid2);
        MS_EXPECT(vmm->shutdown() == 0);
    }
}

void test_lru_multibank_eviction_and_release_free_overflow() {
    // 1. Multi-bank LRU eviction: evict the least-recently-used unpinned expert bank first.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 32;  // 4 x 8 MiB
        cfg.fine_kv_pool_mib = 4;
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        const int bank0_dec = vmm->expert_register(2, 8, nullptr, 0);
        const int bank1_vlm = vmm->expert_register(2, 8, nullptr, 0);
        MS_EXPECT(bank0_dec == 0 && bank1_vlm == 1);

        // Load VLM (older) first, then Decoder (newer); unpin both.
        MS_EXPECT(vmm->expert_load_layers_sync(bank1_vlm, 0, 2) == 0);
        MS_EXPECT(vmm->expert_load_layers_sync(bank0_dec, 0, 2) == 0);
        MS_EXPECT(vmm->expert_resident_count(bank0_dec) == 2);
        MS_EXPECT(vmm->expert_resident_count(bank1_vlm) == 2);

        // Transient scratchpad requires 1 super handle -> must evict older VLM (bank 1), NOT Decoder (bank 0).
        vmm->scope_begin();
        void* p1 = vmm->transient_alloc(8 * kMiB, nullptr);
        MS_EXPECT(p1 != nullptr);
        MS_EXPECT(vmm->expert_resident_count(bank0_dec) == 2);
        MS_EXPECT(vmm->expert_resident_count(bank1_vlm) == 1);

        // Touch VLM layer 0 so VLM is now MORE recently used than Decoder; next transient evicts Decoder.
        MS_EXPECT(vmm->expert_wait_layer(bank1_vlm, 0, nullptr) == 0);
        void* p2 = vmm->transient_alloc(8 * kMiB, nullptr);
        MS_EXPECT(p2 != nullptr);
        MS_EXPECT(vmm->expert_resident_count(bank0_dec) == 1);
        MS_EXPECT(vmm->expert_resident_count(bank1_vlm) == 1);

        vmm->transient_free(p2, 8 * kMiB, nullptr);
        vmm->transient_free(p1, 8 * kMiB, nullptr);
        MS_EXPECT(vmm->scope_end(nullptr) == 0);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 2. release_free_overflow_to_driver shrinks idle overflow handles back to initial pool floor.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 8;   // 1 x 8 MiB
        cfg.fine_kv_pool_mib = 4; // 2 x 2 MiB -> 12 MiB initial pool floor
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = true;
        cfg.max_pool_bytes = 32 * kMiB;
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(24 * kMiB, sid);
        MS_EXPECT(vmm->kv_region_ensure(rid, 20 * kMiB, nullptr) != 0);

        UnifiedVmmStatsPod st_peak{};
        vmm->get_stats(&st_peak);
        MS_EXPECT(st_peak.pool_total_bytes >= 20 * kMiB);
        MS_EXPECT(st_peak.overflow_creates > 0);

        // Free KV pages -> overflow handles sit idle in free pool until released.
        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
        const size_t trimmed = vmm->release_free_overflow_to_driver(SIZE_MAX);
        MS_EXPECT(trimmed >= 8 * kMiB);

        UnifiedVmmStatsPod st_after{};
        vmm->get_stats(&st_after);
        MS_EXPECT(st_after.pool_total_bytes == 12 * kMiB);
        MS_EXPECT(vmm->release_free_overflow_to_driver(SIZE_MAX) == 0);

        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 3. pop_fine_handle_locked grows within max_pool_bytes BEFORE evicting unpinned experts or
    //    thinking KV, and release_free_overflow_to_driver trims fine pages first without shrinking
    //    super_pool_total_ below init_super_handles_.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 16;   // 2 x 8 MiB super handles (init_super_handles_ = 2)
        cfg.fine_kv_pool_mib = 4;  // 2 x 2 MiB fine pages (base_fine_pages_ = 2)
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = true;
        cfg.max_pool_bytes = 28 * kMiB;  // +8 MiB headroom above 20 MiB initial pool
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        const int eid = vmm->expert_register(2, 8, nullptr, 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);  // Consumes both super handles (free_super=0)
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);

        const uint64_t sid_think = vmm->kv_session_create();
        const int32_t rid_think = vmm->kv_region_alloc(4 * kMiB, sid_think);
        MS_EXPECT(vmm->kv_region_ensure(rid_think, 4 * kMiB, nullptr) != 0);  // Consumes base fine pages
        const size_t valid_4m = 4 * kMiB;
        MS_EXPECT(vmm->kv_session_mark_thinking(sid_think, &rid_think, &valid_4m, 1, false, nullptr) == 0);

        // Active KV session needs 6 MiB (3 fine pages) -> must grow within max_pool_bytes (20->26 MiB)
        // WITHOUT evicting the unpinned expert layers or swapping the thinking KV region!
        const uint64_t sid_act = vmm->kv_session_create();
        const int32_t rid_act = vmm->kv_region_alloc(12 * kMiB, sid_act);
        MS_EXPECT(vmm->kv_region_ensure(rid_act, 6 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);
        UnifiedVmmStatsPod st_grow{};
        vmm->get_stats(&st_grow);
        MS_EXPECT(st_grow.overflow_creates == 3);
        MS_EXPECT(st_grow.expert_auto_evictions_for_kv == 0);
        MS_EXPECT(st_grow.kv_swap_outs_total == 0);
        MS_EXPECT(st_grow.pool_total_bytes == 26 * kMiB);

        // Exceeding max_pool_bytes (need +4 MiB -> 30 > 28 MiB): grows 2 MiB to cap, then evicts expert.
        MS_EXPECT(vmm->kv_region_ensure(rid_act, 10 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == 1);
        UnifiedVmmStatsPod st_cap{};
        vmm->get_stats(&st_cap);
        MS_EXPECT(st_cap.pool_total_bytes == 28 * kMiB);
        MS_EXPECT(st_cap.expert_auto_evictions_for_kv == 1);

        // Free active KV and evict remaining expert layer -> 1 free super handle + excess fine pages.
        // release_free_overflow_to_driver MUST release excess fine pages first and keep super_pool_total_ intact.
        MS_EXPECT(vmm->kv_region_free(rid_act, nullptr) == 0);
        MS_EXPECT(vmm->expert_evict_range(eid, 0, 2, nullptr) >= 1);
        UnifiedVmmStatsPod st_pre_trim{};
        vmm->get_stats(&st_pre_trim);
        const uint64_t super_before_trim = st_pre_trim.super_pool_total_handles;
        MS_EXPECT(super_before_trim <= 2);

        const size_t trimmed = vmm->release_free_overflow_to_driver(8 * kMiB);
        MS_EXPECT(trimmed == 8 * kMiB);
        UnifiedVmmStatsPod st_post_trim{};
        vmm->get_stats(&st_post_trim);
        MS_EXPECT(st_post_trim.super_pool_total_handles == super_before_trim);
        MS_EXPECT(st_post_trim.pool_total_bytes == 20 * kMiB);

        MS_EXPECT(vmm->kv_region_free(rid_think, nullptr) == 0);
        vmm->kv_session_destroy(sid_act);
        vmm->kv_session_destroy(sid_think);
        MS_EXPECT(vmm->shutdown() == 0);
    }
}

void test_transient_bundles_before_expert_evict_and_expert_super_reserve() {
    // 1. Short-lived Arena-2 transient allocation borrows idle fine KV pages via zero-syscall
    //    fine-to-super bundling BEFORE evicting resident Arena-0 expert layers, and NEVER triggers
    //    fine->super coalescing thrashing.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 128;   // 2 x 64 MiB (exact fit for 2 expert layers)
        cfg.fine_kv_pool_mib = 128; // 64 x 2 MiB (base_fine_pages_ = 64)
        cfg.super_handle_mib = 64;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = true;
        cfg.max_pool_bytes = 256 * kMiB;  // At cap once init pools exist
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const int eid = vmm->expert_register(2, 64, nullptr, 0);
        MS_EXPECT(eid >= 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);

        // Allocate 128 MiB transient scratchpad (2 super slots): MUST bundle the 64 idle fine pages
        // instead of evicting unpinned Arena-0 expert layers, and return them cleanly on scope_end!
        vmm->scope_begin();
        void* tr = vmm->transient_alloc(128 * kMiB, nullptr);
        MS_EXPECT(tr != nullptr);
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);
        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.expert_auto_evictions_for_transient == 0);
        MS_EXPECT(st.fine_to_super_bundles == 2);
        MS_EXPECT(st.super_to_fine_carves == 0);
        MS_EXPECT(st.super_pool_total_handles == 2);

        vmm->transient_free(tr, 128 * kMiB, nullptr);
        MS_EXPECT(vmm->scope_end(nullptr) == 0);
        vmm->get_stats(&st);
        MS_EXPECT(st.fine_pool_free_pages == 64);
        MS_EXPECT(st.super_pool_total_handles == 2);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 2. pop_fine_handle_locked protects free_super_handles_ reserved for evicted Arena-0 expert
    //    layers by growing fine overflow within max_pool_bytes (0 super-handle carves!), while
    //    still carving once max_pool_bytes cap is hit so KV never spuriously OOMs.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 128;   // 2 x 64 MiB
        cfg.fine_kv_pool_mib = 4;   // 2 x 2 MiB
        cfg.super_handle_mib = 64;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = true;
        cfg.max_pool_bytes = 140 * kMiB;  // 8 MiB fine overflow headroom
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const int eid = vmm->expert_register(2, 64, nullptr, 0);
        MS_EXPECT(eid >= 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);
        // Evict layer 1 -> 1 free super handle, 1 missing expert layer (reserved_super == 1).
        MS_EXPECT(vmm->expert_evict_range(eid, 1, 2, nullptr) == 1);

        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(80 * kMiB, sid);
        // Grow KV to 12 MiB (base 4 MiB + 8 MiB overflow): MUST NOT carve the reserved super handle!
        MS_EXPECT(vmm->kv_region_ensure(rid, 12 * kMiB, nullptr) != 0);
        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.super_to_fine_carves == 0);
        MS_EXPECT(st.super_pool_free_handles == 1);
        MS_EXPECT(st.overflow_creates == 4);
        MS_EXPECT(st.pool_total_bytes == 140 * kMiB);

        // Once max_pool_bytes is reached, growing KV to 14 MiB falls back to carving the free super handle cleanly.
        MS_EXPECT(vmm->kv_region_ensure(rid, 14 * kMiB, nullptr) != 0);
        vmm->get_stats(&st);
        MS_EXPECT(st.super_to_fine_carves == 1);
        MS_EXPECT(st.pool_total_bytes == 140 * kMiB);

        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }
}

void test_prefer_kv_swap_over_expert_evict_and_consistent_kv_budget() {
    TriPoolVMMConfig cfg;
    cfg.device = 0;
    cfg.super_pool_mib = 16;   // 2 x 8 MiB super handles (exact fit for 2 resident expert layers)
    cfg.fine_kv_pool_mib = 4;  // 2 x 2 MiB fine pages
    cfg.super_handle_mib = 8;
    cfg.transient_va_gib = 1;
    cfg.kv_va_gib = 1;
    cfg.allow_overflow = true;
    cfg.max_pool_bytes = 26 * kMiB;  // +6 MiB fine overflow headroom
    cfg.prefer_kv_swap_over_expert_evict = true;
    cfg.simulated = true;
    cfg.materialize_sim_va = true;

    auto vmm = TriPoolVMM::create(cfg);
    const int eid = vmm->expert_register(2, 8, nullptr, 0);
    MS_EXPECT(eid >= 0);
    MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);
    MS_EXPECT(vmm->expert_resident_count(eid) == 2);

    // With `prefer_kv_swap_over_expert_evict=true`, AR and DiT KV budgets agree (no AR->DiT watermark cliff).
    MS_EXPECT(vmm->kv_free_bytes(/*for_dit=*/false, 8 * kMiB) == 10 * kMiB);
    MS_EXPECT(vmm->kv_free_bytes(/*for_dit=*/true, 8 * kMiB) == 10 * kMiB);

    const uint64_t sid_think = vmm->kv_session_create();
    const int32_t rid_think = vmm->kv_region_alloc(4 * kMiB, sid_think);
    MS_EXPECT(vmm->kv_region_ensure(rid_think, 4 * kMiB, nullptr) != 0);
    const size_t valid_4m = 4 * kMiB;
    MS_EXPECT(vmm->kv_session_mark_thinking(sid_think, &rid_think, &valid_4m, 1, false, nullptr) == 0);

    // Grow active KV to 6 MiB -> fills remaining 6 MiB headroom up to `max_pool_bytes` cleanly.
    const uint64_t sid_act = vmm->kv_session_create();
    const int32_t rid_act = vmm->kv_region_alloc(16 * kMiB, sid_act);
    MS_EXPECT(vmm->kv_region_ensure(rid_act, 6 * kMiB, nullptr) != 0);
    MS_EXPECT(vmm->expert_resident_count(eid) == 2);

    // Exceeding `max_pool_bytes` by 4 MiB MUST swap out the thinking KV region BEFORE evicting
    // any resident Arena-0 expert layers or carving super handles.
    MS_EXPECT(vmm->kv_region_ensure(rid_act, 10 * kMiB, nullptr) != 0);
    MS_EXPECT(vmm->expert_resident_count(eid) == 2);
    UnifiedVmmStatsPod st_swap{};
    vmm->get_stats(&st_swap);
    MS_EXPECT(st_swap.kv_swap_outs_total >= 1);
    MS_EXPECT(st_swap.expert_auto_evictions_for_kv == 0);
    MS_EXPECT(st_swap.super_to_fine_carves == 0);
    MS_EXPECT(st_swap.pool_total_bytes == 26 * kMiB);

    // Once no thinking KV remains, further growth still falls back to tail expert eviction cleanly.
    MS_EXPECT(vmm->kv_region_ensure(rid_act, 14 * kMiB, nullptr) != 0);
    MS_EXPECT(vmm->expert_resident_count(eid) == 1);
    UnifiedVmmStatsPod st_fallback{};
    vmm->get_stats(&st_fallback);
    MS_EXPECT(st_fallback.expert_auto_evictions_for_kv == 1);

    MS_EXPECT(vmm->kv_region_free(rid_act, nullptr) == 0);
    MS_EXPECT(vmm->kv_region_free(rid_think, nullptr) == 0);
    vmm->kv_session_destroy(sid_act);
    vmm->kv_session_destroy(sid_think);
    MS_EXPECT(vmm->shutdown() == 0);
}

void test_reset_suite_stats_coalesce_and_batch_region_free() {
    // 16 MiB super (2 x 8 MiB) + 4 MiB fine (2 x 2 MiB), strict cap (allow_overflow=false).
    TriPoolVMMConfig cfg;
    cfg.device = 0;
    cfg.super_pool_mib = 16;
    cfg.fine_kv_pool_mib = 4;
    cfg.super_handle_mib = 8;
    cfg.transient_va_gib = 1;
    cfg.kv_va_gib = 1;
    cfg.allow_overflow = false;
    cfg.simulated = true;
    cfg.materialize_sim_va = true;

    auto vmm = TriPoolVMM::create(cfg);
    const int eid = vmm->expert_register(2, 8, nullptr, 0);
    MS_EXPECT(eid >= 0);
    MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);
    MS_EXPECT(vmm->expert_resident_count(eid) == 2);

    // Allocate 4 regions x 2 MiB + 1 more -> forces expert eviction + super->fine carve, then swap.
    const uint64_t sid = vmm->kv_session_create();
    std::vector<int32_t> rids;
    for (int i = 0; i < 4; ++i) {
        const int32_t rid = vmm->kv_region_alloc(4 * kMiB, sid);
        MS_EXPECT(rid >= 0);
        MS_EXPECT(vmm->kv_region_ensure(rid, 2 * kMiB, nullptr) != 0);
        rids.push_back(rid);
    }
    MS_EXPECT(vmm->kv_region_swap_out_async(rids[0], 2 * kMiB, nullptr) == 1);
    MS_EXPECT(vmm->kv_flush_swaps() == 0);

    UnifiedVmmStatsPod st_before{};
    vmm->get_stats(&st_before);
    MS_EXPECT(st_before.super_to_fine_carves >= 1);
    MS_EXPECT(st_before.expert_auto_evictions_for_kv >= 1);
    MS_EXPECT(st_before.kv_swap_outs_total == 1);
    MS_EXPECT(st_before.super_pool_total_handles < 2);

    // Batch-free all 4 regions in one call (1 resident/swapped mix), coalesce back to 2 super handles, reload experts.
    MS_EXPECT(vmm->kv_regions_free_batch(rids.data(), rids.size(), nullptr) == 0);
    vmm->kv_session_destroy(sid);
    MS_EXPECT(vmm->expert_evict_range(eid, 0, 2, nullptr) >= 0);
    const size_t coalesced = vmm->coalesce_fine_to_super(0);
    MS_EXPECT(coalesced >= 1);
    MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);

    // `reset_suite_stats()` clears cumulative counters & resets peaks to current live values without touching pool state!
    vmm->reset_suite_stats();
    UnifiedVmmStatsPod st_after{};
    vmm->get_stats(&st_after);
    MS_EXPECT(st_after.super_pool_total_handles == 2);
    MS_EXPECT(st_after.fine_pool_total_pages == 2);
    MS_EXPECT(st_after.expert_resident_layers_total == 2);
    MS_EXPECT(st_after.expert_fine_bundles_current == 0);
    MS_EXPECT(st_after.kv_mapped_pages_current == 0);
    MS_EXPECT(st_after.kv_mapped_pages_peak == 0);
    MS_EXPECT(st_after.super_to_fine_carves == 0);
    MS_EXPECT(st_after.fine_to_super_bundles == 0);
    MS_EXPECT(st_after.overflow_creates == 0);
    MS_EXPECT(st_after.expert_manual_evictions == 0);
    MS_EXPECT(st_after.expert_auto_evictions_for_transient == 0);
    MS_EXPECT(st_after.expert_auto_evictions_for_kv == 0);
    MS_EXPECT(st_after.kv_swap_outs_total == 0);
    MS_EXPECT(st_after.kv_swap_ins_total == 0);
    MS_EXPECT(st_after.kv_swap_in_sessions_total == 0);
    MS_EXPECT(vmm->shutdown() == 0);
}

void test_batch_evict_single_sync_and_host_swap_view_and_swap_in_telemetry() {
    // 1. Batch-Evict VMM (`ADOPT-2`): Evict contiguous & gapped resident ranges during transient alloc.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 48;  // 6 x 8 MiB
        cfg.fine_kv_pool_mib = 4;
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const int eid = vmm->expert_register(6, 8, nullptr, 0);
        MS_EXPECT(eid >= 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 6) == 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == 6);

        // Create a non-contiguous gap by evicting layer 3: resident = {0,1,2, 4,5}.
        MS_EXPECT(vmm->expert_evict_layer(eid, 3, nullptr) == 1);
        MS_EXPECT(vmm->expert_resident_count(eid) == 5);

        // Request 32 MiB transient (4 handles; 1 free -> needs 3 more -> evicts {4,5} + {2}).
        vmm->scope_begin();
        void* tr = vmm->transient_alloc(32 * kMiB, nullptr);
        MS_EXPECT(tr != nullptr);
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);
        MS_EXPECT(vmm->expert_is_resident(eid, 0) == 1);
        MS_EXPECT(vmm->expert_is_resident(eid, 1) == 1);
        MS_EXPECT(vmm->expert_is_resident(eid, 2) == 0);
        MS_EXPECT(vmm->expert_is_resident(eid, 4) == 0);
        MS_EXPECT(vmm->expert_is_resident(eid, 5) == 0);

        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.expert_auto_evictions_for_transient == 3);

        vmm->transient_free(tr, 32 * kMiB, nullptr);
        MS_EXPECT(vmm->scope_end(nullptr) == 0);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 1b. Batch-evict under `allow_overflow=true, max_pool_bytes=0` must still evict unpinned experts
    //     without creating unnecessary overflow handles when `try_grow_super_handle_locked` is inactive.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 32;  // 4 x 8 MiB
        cfg.fine_kv_pool_mib = 4;
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = true;
        cfg.max_pool_bytes = 0;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const int eid = vmm->expert_register(4, 8, nullptr, 0);
        MS_EXPECT(eid >= 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 4) == 0);
        vmm->scope_begin();
        void* tr = vmm->transient_alloc(24 * kMiB, nullptr);
        MS_EXPECT(tr != nullptr);
        MS_EXPECT(vmm->expert_resident_count(eid) == 1);
        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.expert_auto_evictions_for_transient == 3);
        MS_EXPECT(st.overflow_creates == 0);
        vmm->transient_free(tr, 24 * kMiB, nullptr);
        MS_EXPECT(vmm->scope_end(nullptr) == 0);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 2. `ADOPT-3` (`kv_region_host_swap_view`) + `ADOPT-9` (symmetric single-barrier batched swap-in + us stats
    //    for both full TriPool-VMM and `kv_vmm_only` / `prism_tetriserve_coloc`).
    for (const bool kv_only : {false, true}) {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = kv_only ? 0 : 16;
        cfg.fine_kv_pool_mib = 16;
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.kv_vmm_only = kv_only;
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        const uint64_t sid = vmm->kv_session_create();
        std::vector<int32_t> rids;
        std::vector<size_t> vbytes;
        for (int i = 0; i < 4; ++i) {
            const int32_t rid = vmm->kv_region_alloc(4 * kMiB, sid);
            MS_EXPECT(rid >= 0);
            const uint64_t va = vmm->kv_region_ensure(rid, 2 * kMiB, nullptr);
            MS_EXPECT(va != 0);
            uint8_t* ptr = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(va));
            std::memset(ptr, static_cast<uint8_t>(0x30 + i), 4096);
            rids.push_back(rid);
            vbytes.push_back(4096);

            uint64_t hptr = 0;
            size_t hlen = 0;
            MS_EXPECT(vmm->kv_region_host_swap_view(rid, &hptr, &hlen) == 1);
        }

        vmm->kv_session_mark_thinking(sid, rids.data(), vbytes.data(), rids.size(), false, nullptr);
        const size_t rec = vmm->reclaim_thinking_kv_bytes(8 * kMiB, true, 0, nullptr);
        MS_EXPECT(rec >= 4 * 2 * kMiB);

        vmm->kv_session_set_pinned(sid, true);
        for (size_t i = 0; i < rids.size(); ++i) {
            uint64_t hptr = 0;
            size_t hlen = 0;
            MS_EXPECT(vmm->kv_region_host_swap_view(rids[i], &hptr, &hlen) == 0);
            MS_EXPECT(hptr != 0 && hlen == 4096);
            const uint8_t* raw = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(hptr));
            MS_EXPECT(raw[0] == static_cast<uint8_t>(0x30 + i));
            MS_EXPECT(raw[4095] == static_cast<uint8_t>(0x30 + i));
        }
        UnifiedVmmStatsPod st_before_in{};
        vmm->get_stats(&st_before_in);
        MS_EXPECT(st_before_in.kv_swap_ins_total == 0);
        MS_EXPECT(st_before_in.kv_swap_in_sessions_total == 0);

        MS_EXPECT(vmm->kv_session_mark_active(sid, nullptr) == 0);
        UnifiedVmmStatsPod st_after_in{};
        vmm->get_stats(&st_after_in);
        MS_EXPECT(st_after_in.kv_swap_ins_total == 4);
        MS_EXPECT(st_after_in.kv_swap_in_sessions_total == 1);
        MS_EXPECT(st_after_in.kv_swap_in_us_total >= 0.0);

        for (size_t i = 0; i < rids.size(); ++i) {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(vmm->kv_region_va(rids[i])));
            MS_EXPECT(ptr[0] == static_cast<uint8_t>(0x30 + i));
            MS_EXPECT(ptr[4095] == static_cast<uint8_t>(0x30 + i));
        }

        MS_EXPECT(vmm->kv_regions_free_batch(rids.data(), rids.size(), nullptr) == 0);
        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }
}

void test_variable_stride_expert_copaging_and_batch_evict() {
    // Innovation 5A: Variable-stride expert bank (`[16, 64, 16, 16, 64]` MiB with 16 MiB super handles).
    TriPoolVMMConfig cfg;
    cfg.device = 0;
    cfg.super_pool_mib = 176;  // 11 x 16 MiB handles = exact fit for 16+64+16+16+64 MiB
    cfg.fine_kv_pool_mib = 4;
    cfg.super_handle_mib = 16;
    cfg.transient_va_gib = 1;
    cfg.kv_va_gib = 1;
    cfg.allow_overflow = false;
    cfg.simulated = true;
    cfg.materialize_sim_va = true;

    const std::vector<size_t> strides_mib = {16, 64, 16, 16, 64};
    const size_t total_bytes = 176 * kMiB;
    std::vector<uint8_t> host_mirror(total_bytes, 0);
    size_t off = 0;
    for (size_t l = 0; l < strides_mib.size(); ++l) {
        const size_t sb = strides_mib[l] * kMiB;
        host_mirror[off] = static_cast<uint8_t>(0xA0 + l);
        host_mirror[off + sb - 1] = static_cast<uint8_t>(0x50 + l);
        off += sb;
    }

    auto vmm = TriPoolVMM::create(cfg);
    const int eid = vmm->expert_register_variable(
        static_cast<int>(strides_mib.size()), strides_mib.data(), host_mirror.data(), host_mirror.size());
    MS_EXPECT(eid >= 0);

    const uint64_t va0 = vmm->expert_va_base(eid);
    size_t exp_off = 0;
    for (size_t l = 0; l < strides_mib.size(); ++l) {
        const size_t sb = strides_mib[l] * kMiB;
        MS_EXPECT(vmm->expert_layer_stride_bytes_at(eid, static_cast<int>(l)) == sb);
        MS_EXPECT(vmm->expert_layer_va(eid, static_cast<int>(l)) == va0 + exp_off);
        exp_off += sb;
    }

    MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 5) == 0);
    MS_EXPECT(vmm->expert_resident_count(eid) == 5);
    UnifiedVmmStatsPod st{};
    vmm->get_stats(&st);
    MS_EXPECT(st.super_pool_free_handles == 0);
    MS_EXPECT(st.expert_mapped_handles_current * st.super_handle_bytes == total_bytes);

    for (size_t l = 0; l < strides_mib.size(); ++l) {
        const size_t sb = strides_mib[l] * kMiB;
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(
            static_cast<uintptr_t>(vmm->expert_layer_va(eid, static_cast<int>(l))));
        MS_EXPECT(ptr[0] == static_cast<uint8_t>(0xA0 + l));
        MS_EXPECT(ptr[sb - 1] == static_cast<uint8_t>(0x50 + l));
    }

    MS_EXPECT(vmm->expert_evict_range(eid, 2, 5, nullptr) == 3);
    MS_EXPECT(vmm->expert_resident_count(eid) == 2);
    vmm->get_stats(&st);
    MS_EXPECT(st.super_pool_free_handles == 6);
    MS_EXPECT(st.expert_mapped_handles_current * st.super_handle_bytes == 80 * kMiB);

    vmm->scope_begin();
    void* p = vmm->transient_alloc(80 * kMiB, nullptr);
    MS_EXPECT(p != nullptr);
    MS_EXPECT(vmm->expert_resident_count(eid) == 2);
    vmm->transient_free(p, 80 * kMiB, nullptr);
    vmm->scope_end(nullptr);
    MS_EXPECT(vmm->shutdown() == 0);
}

void test_reserved_super_protection_quota_transient_kv_swap_and_wait_us() {
    // 1. Under allow_overflow=false, KV allocation MUST NOT steal super-handles reserved for missing
    //    expert layers: swap thinking KV first, and if experts are pinned with no thinking KV, throw OOM
    //    leaving the reserved super-handle intact.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 16;   // 2 x 8 MiB
        cfg.fine_kv_pool_mib = 8;  // 4 x 2 MiB
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.kv_swap_min_idle_s = 0.0;
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        std::vector<uint8_t> host_buf(16 * kMiB, 0x3C);
        const int eid = vmm->expert_register(2, 8, nullptr, 0);
        MS_EXPECT(eid >= 0);
        MS_EXPECT(vmm->expert_set_host_mirror(eid, host_buf.data(), host_buf.size()) == 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);
        // Evict layer 1 (reserved_super == 1, free_super_handles_ == 1) and pin expert bank.
        MS_EXPECT(vmm->expert_evict_range(eid, 1, 2, nullptr) == 1);
        MS_EXPECT(vmm->expert_set_pinned(eid, 1) == 0);

        const uint64_t sid_think = vmm->kv_session_create();
        const int32_t rid_think = vmm->kv_region_alloc(8 * kMiB, sid_think);
        MS_EXPECT(vmm->kv_region_ensure(rid_think, 8 * kMiB, nullptr) != 0);
        const size_t valid_b = 8 * kMiB;
        vmm->kv_session_mark_thinking(sid_think, &rid_think, &valid_b, 1, /*trigger_watermark=*/false, nullptr);

        // Active KV session needs 4 MiB -> MUST swap thinking KV rather than carving reserved_super!
        const uint64_t sid_act = vmm->kv_session_create();
        const int32_t rid_act = vmm->kv_region_alloc(16 * kMiB, sid_act);
        MS_EXPECT(vmm->kv_region_ensure(rid_act, 4 * kMiB, nullptr) != 0);
        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.super_to_fine_carves == 0);
        MS_EXPECT(st.super_pool_free_handles == 1);
        MS_EXPECT(st.kv_swap_outs_total >= 1);

        // Exhaust all 8 MiB fine pages with no thinking KV left & pinned expert -> MUST throw OOM
        // WITHOUT stealing the reserved super-handle!
        MS_EXPECT(vmm->kv_region_ensure(rid_act, 8 * kMiB, nullptr) != 0);
        MS_EXPECT_THROW(vmm->kv_region_ensure(rid_act, 10 * kMiB, nullptr), VmmOutOfMemoryError);
        vmm->get_stats(&st);
        MS_EXPECT(st.super_to_fine_carves == 0);
        MS_EXPECT(st.super_pool_free_handles == 1);

        // Reloading layer 1 succeeds immediately using its preserved super-handle and records wait telemetry cleanly.
        MS_EXPECT(vmm->expert_prefetch_async(eid, 1, 2) == 1);
        MS_EXPECT(vmm->expert_sync_h2d(eid) == 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);

        MS_EXPECT(vmm->kv_region_free(rid_act, nullptr) == 0);
        MS_EXPECT(vmm->kv_region_free(rid_think, nullptr) == 0);
        vmm->kv_session_destroy(sid_act);
        vmm->kv_session_destroy(sid_think);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 2. Under quota mode (allow_overflow=false), Arena-2 transient scratchpad swaps idle thinking KV
    //    BEFORE evicting active DiT expert layers whenever swappable thinking KV covers a super slot.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 16;   // 2 x 8 MiB (2 expert layers)
        cfg.fine_kv_pool_mib = 8;  // 4 x 2 MiB (1 super slot worth of fine pages)
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.kv_swap_min_idle_s = 0.0;
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        const int eid = vmm->expert_register(2, 8, nullptr, 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);

        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(8 * kMiB, sid);
        MS_EXPECT(vmm->kv_region_ensure(rid, 8 * kMiB, nullptr) != 0);
        const size_t valid_b = 8 * kMiB;
        vmm->kv_session_mark_thinking(sid, &rid, &valid_b, 1, /*trigger_watermark=*/false, nullptr);

        vmm->scope_begin();
        void* tr = vmm->transient_alloc(8 * kMiB, nullptr);
        MS_EXPECT(tr != nullptr);
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);
        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.expert_auto_evictions_for_transient == 0);
        MS_EXPECT(st.kv_swap_outs_total >= 1);
        vmm->transient_free(tr, 8 * kMiB, nullptr);
        MS_EXPECT(vmm->scope_end(nullptr) == 0);
        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 3. Multi-handle unpinned expert layers (e.g. BAGEL 7 handles/layer) under allow_overflow=false:
    //    KV carving must consume all freed handles from 1 evicted layer before evicting another, and
    //    must be able to use the entire unpinned super pool without false OOM.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 128;  // 16 x 8 MiB
        cfg.fine_kv_pool_mib = 8;  // 4 x 2 MiB
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const int eid = vmm->expert_register(4, 32, nullptr, 0);  // 4 layers x 4 super-handles/layer
        MS_EXPECT(eid >= 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 4) == 0);

        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(136 * kMiB, sid);
        // 32 MiB KV = 8 MiB base fine + 24 MiB (3 carved super-handles) -> MUST evict ONLY 1 layer!
        MS_EXPECT(vmm->kv_region_ensure(rid, 32 * kMiB, nullptr) != 0);
        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(vmm->expert_resident_count(eid) == 3);
        MS_EXPECT(st.expert_auto_evictions_for_kv == 1);
        MS_EXPECT(st.super_to_fine_carves == 3);
        MS_EXPECT(st.super_pool_free_handles == 1);

        // Full 136 MiB KV consumes all 16 super-handles with 0 false OOM and 0 overflow creates.
        MS_EXPECT(vmm->kv_region_ensure(rid, 136 * kMiB, nullptr) != 0);
        vmm->get_stats(&st);
        MS_EXPECT(vmm->expert_resident_count(eid) == 0);
        MS_EXPECT(st.super_to_fine_carves == 16);
        MS_EXPECT(st.overflow_creates == 0);
        MS_EXPECT(st.pool_total_bytes == 136 * kMiB);

        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 4. Unbounded-overflow lazy D2D bind (super_pool_mib=0, max_pool_bytes=0):
    //    loading expert layers grows clean super-handles without cannibalizing base fine KV pages,
    //    and release_free_overflow_to_driver preserves super-handles backing registered experts.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 0;
        cfg.fine_kv_pool_mib = 16;  // 8 x 2 MiB base fine pages
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = true;
        cfg.max_pool_bytes = 0;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const int eid = vmm->expert_register(2, 8, nullptr, 0);
        MS_EXPECT(eid >= 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);
        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.expert_fine_bundles_current == 0);
        MS_EXPECT(st.fine_pool_free_pages == 8);
        MS_EXPECT(st.super_pool_total_handles == 2);

        MS_EXPECT(vmm->expert_evict_range(eid, 1, 2, nullptr) == 1);
        MS_EXPECT(vmm->release_free_overflow_to_driver(SIZE_MAX) == 0);
        vmm->get_stats(&st);
        MS_EXPECT(st.super_pool_total_handles == 2);
        MS_EXPECT(st.super_pool_free_handles == 1);
        MS_EXPECT(vmm->shutdown() == 0);
    }
}

void test_online_coalesce_zero_ratchet_and_evict_safety() {
    // 1. Repeated online carve -> free / swap_out -> coalesce restores 100% of super-handles WITHOUT RESET_SUITE
    //    for both 64 MiB (BAGEL) and 16 MiB (InternVL-U) super-handle granularities (zero fragmentation ratcheting).
    for (const size_t super_mib : {size_t{64}, size_t{16}}) {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 3 * super_mib;   // init_super_handles_ = 3
        cfg.fine_kv_pool_mib = super_mib;     // base_fine_pages_ = sub_pages_
        cfg.super_handle_mib = super_mib;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.kv_swap_min_idle_s = 0.0;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const size_t total_mib = 4 * super_mib;
        const size_t sub_pages = super_mib / 2;
        const uint64_t sid = vmm->kv_session_create();

        for (int cycle = 0; cycle < 4; ++cycle) {
            const int32_t rid = vmm->kv_region_alloc(total_mib * kMiB, sid);
            MS_EXPECT(rid >= 0);
            MS_EXPECT(vmm->kv_region_ensure(rid, total_mib * kMiB, nullptr) != 0);

            UnifiedVmmStatsPod st_peak{};
            vmm->get_stats(&st_peak);
            MS_EXPECT(st_peak.super_pool_total_handles == 0);
            MS_EXPECT(st_peak.fine_pool_total_pages == 4 * sub_pages);

            if ((cycle % 2) == 0) {
                MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
            } else {
                MS_EXPECT(vmm->kv_region_swap_out_async(rid, super_mib * kMiB, nullptr) == static_cast<int>(4 * sub_pages));
                MS_EXPECT(vmm->kv_flush_swaps() == 0);
                MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
            }

            UnifiedVmmStatsPod st_post{};
            vmm->get_stats(&st_post);
            MS_EXPECT(st_post.super_pool_total_handles == 3);
            MS_EXPECT(st_post.super_pool_free_handles == 3);
            MS_EXPECT(st_post.fine_pool_total_pages == sub_pages);
            MS_EXPECT(st_post.fine_pool_free_pages == sub_pages);
            MS_EXPECT(st_post.pool_total_bytes == total_mib * kMiB);
            MS_EXPECT(st_post.overflow_creates == 0);
            MS_EXPECT(vmm->fine_to_super_coalesces() == static_cast<uint64_t>((cycle + 1) * 3));
        }

        // Exact hysteresis boundary check: freeing (2 * sub_pages - 1) pages does NOT coalesce;
        // freeing 1 more page crosses (2 * sub_pages) and immediately coalesces 1 super-handle online.
        const int32_t r_hold = vmm->kv_region_alloc(2 * kMiB, sid);
        const int32_t r_burst = vmm->kv_region_alloc((2 * super_mib - 2) * kMiB, sid);
        MS_EXPECT(vmm->kv_region_ensure(r_hold, 2 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->kv_region_ensure(r_burst, (2 * super_mib - 2) * kMiB, nullptr) != 0);
        // Allocated total = 2 * super_mib => carved 1 super handle (super_pool_total_ == 2, fine_pool_total_ == 2 * sub_pages).
        UnifiedVmmStatsPod st_hyst{};
        vmm->get_stats(&st_hyst);
        MS_EXPECT(st_hyst.super_pool_total_handles == 2);

        MS_EXPECT(vmm->kv_region_free(r_burst, nullptr) == 0);  // free_fine == 2 * sub_pages - 1
        vmm->get_stats(&st_hyst);
        MS_EXPECT(st_hyst.super_pool_total_handles == 2);
        MS_EXPECT(st_hyst.fine_pool_free_pages == (2 * sub_pages - 1));

        MS_EXPECT(vmm->kv_region_free(r_hold, nullptr) == 0);   // free_fine == 2 * sub_pages -> coalesces 1 online!
        vmm->get_stats(&st_hyst);
        MS_EXPECT(st_hyst.super_pool_total_handles == 3);
        MS_EXPECT(st_hyst.fine_pool_total_pages == sub_pages);

        vmm->reset_suite_stats();
        MS_EXPECT(vmm->fine_to_super_coalesces() == 0);
        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 2. Eviction safety invariants: PINNED banks and in-flight QUEUED / STREAMING layers can NEVER be auto-evicted.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 32;   // 4 x 8 MiB
        cfg.fine_kv_pool_mib = 4;  // 2 x 2 MiB
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        constexpr int kLayers = 4;
        constexpr size_t kStrideBytes = 8 * kMiB;
        auto mirror = NumaMemfdMirror::create(kLayers * kStrideBytes, 0, "tripool_evict_safety");
        for (int l = 0; l < kLayers; ++l) {
            fill_pattern(mirror->data() + static_cast<size_t>(l) * kStrideBytes, kStrideBytes, 300U + static_cast<size_t>(l));
        }

        const int eid = vmm->expert_register(kLayers, 8, mirror->data(), mirror->nbytes());
        MS_EXPECT(eid == 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, kLayers) == 0);
        MS_EXPECT(vmm->expert_set_pinned(eid, 1) == 0);

        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(12 * kMiB, sid);
        MS_EXPECT(vmm->kv_region_ensure(rid, 4 * kMiB, nullptr) != 0);
        // Pinned bank MUST resist both KV and transient auto-eviction cleanly with OOM.
        MS_EXPECT_THROW(vmm->kv_region_ensure(rid, 6 * kMiB, nullptr), VmmOutOfMemoryError);
        vmm->scope_begin();
        MS_EXPECT_THROW(vmm->transient_alloc(8 * kMiB, nullptr), VmmOutOfMemoryError);
        MS_EXPECT(vmm->scope_end(nullptr) == 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == kLayers);
        UnifiedVmmStatsPod st_pin{};
        vmm->get_stats(&st_pin);
        MS_EXPECT(st_pin.expert_auto_evictions_for_kv == 0);
        MS_EXPECT(st_pin.expert_auto_evictions_for_transient == 0);

        // Unpin and deterministically verify QUEUED & STREAMING layer protection via TriPoolVMMTestPeer
        // (zero timing races) across BOTH KV and transient auto-eviction paths.
        MS_EXPECT(vmm->expert_set_pinned(eid, 0) == 0);
        MS_EXPECT(vmm->expert_evict_range(eid, 2, kLayers, nullptr) == 2);
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);  // layers 0..1 RESIDENT (unpinned), 2 free super handles

        for (const int inflight_state : {1 /*QUEUED*/, 2 /*STREAMING*/}) {
            TriPoolVMMTestPeer::set_layer_state(*vmm, eid, 2, inflight_state);
            TriPoolVMMTestPeer::set_layer_state(*vmm, eid, 3, inflight_state);
            // Both free super handles are reserved for loading layers 2..3, and bank_has_inflight_load_locked
            // MUST block auto-evicting resident layers 0..1 for BOTH KV and transient allocations!
            MS_EXPECT_THROW(vmm->kv_region_ensure(rid, 6 * kMiB, nullptr), VmmOutOfMemoryError);
            vmm->scope_begin();
            MS_EXPECT_THROW(vmm->transient_alloc(24 * kMiB, nullptr), VmmOutOfMemoryError);
            MS_EXPECT(vmm->scope_end(nullptr) == 0);
            MS_EXPECT(vmm->expert_resident_count(eid) == 2);
            UnifiedVmmStatsPod st_inf{};
            vmm->get_stats(&st_inf);
            MS_EXPECT(st_inf.expert_auto_evictions_for_kv == 0);
            MS_EXPECT(st_inf.expert_auto_evictions_for_transient == 0);
            MS_EXPECT(st_inf.super_to_fine_carves == 0);
        }

        // Restore layers 2..3 to EVICTED and verify real async prefetch completes all 4 layers bit-exact.
        TriPoolVMMTestPeer::set_layer_state(*vmm, eid, 2, 0 /*EVICTED*/);
        TriPoolVMMTestPeer::set_layer_state(*vmm, eid, 3, 0 /*EVICTED*/);
        MS_EXPECT(vmm->expert_prefetch_async(eid, 2, kLayers) == 2);
        MS_EXPECT(vmm->expert_sync_h2d(eid) == 0);
        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == kLayers);
        for (int l = 0; l < kLayers; ++l) {
            MS_EXPECT(verify_pattern(
                reinterpret_cast<const void*>(vmm->expert_layer_va(eid, l)), kStrideBytes, 300U + static_cast<size_t>(l)));
        }

        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 3. 40 GB lazy-D2D mode (`init_super_handles_ == 0`, expert loaded via overflow): online coalescing
    //    MUST restore carved super-handles back up to the expert bank's super-handle footprint.
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 0;       // lazy-D2D starts with 0 pre-allocated super handles
        cfg.fine_kv_pool_mib = 16;    // 8 x 2 MiB (= 2 * sub_pages_ for 8 MiB super)
        cfg.super_handle_mib = 8;     // sub_pages_ = 4
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = true;
        cfg.max_pool_bytes = 40 * kMiB;  // 3 x 8 MiB expert + 16 MiB fine
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const int eid = vmm->expert_register(3, 8, nullptr, 0);
        MS_EXPECT(eid == 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 3) == 0);
        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.super_pool_total_handles == 3);
        MS_EXPECT(st.fine_pool_total_pages == 8);

        // Evict 2 layers, carve both super handles into KV, then free KV -> online coalesce restores all 3!
        MS_EXPECT(vmm->expert_evict_range(eid, 1, 3, nullptr) == 2);
        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(32 * kMiB, sid);
        MS_EXPECT(vmm->kv_region_ensure(rid, 32 * kMiB, nullptr) != 0);
        vmm->get_stats(&st);
        MS_EXPECT(st.super_pool_total_handles == 1);
        MS_EXPECT(st.fine_pool_total_pages == 16);

        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
        vmm->get_stats(&st);
        MS_EXPECT(st.super_pool_total_handles == 3);
        MS_EXPECT(st.fine_pool_total_pages == 8);
        MS_EXPECT(vmm->fine_to_super_coalesces() == 2);
        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 4. Emergency swap inside `pop_fine_handle_locked` MUST NOT online-coalesce its own reclaimed fine
    //    pages into a `reserved_super`-locked super handle (preventing thrashing & spurious Session-2 swap).
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 24;   // 3 x 8 MiB (`sub_pages_ = 4`)
        cfg.fine_kv_pool_mib = 8;  // 4 x 2 MiB
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.kv_swap_high_watermark = 1.0;
        cfg.kv_swap_low_watermark = 1.0;
        cfg.kv_swap_min_idle_s = 0.0;
        cfg.prefer_kv_swap_over_expert_evict = true;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        // Register 3-layer expert (24 MiB) and keep it evicted (`reserved_super = 3`) so any coalesced
        // super handle becomes protected behind `reserved_super` (cannot be re-carved ahead of KV swap).
        const int eid = vmm->expert_register(3, 8, nullptr, 0);
        MS_EXPECT(eid == 0);
        const uint64_t s1 = vmm->kv_session_create();
        const uint64_t s2 = vmm->kv_session_create();
        const uint64_t s3 = vmm->kv_session_create();
        // Allocate two 16 MiB (`2 * sub_pages_ = 8` pages each) regions -> consumes base 4 + carves all 3 super handles!
        const int32_t r1 = vmm->kv_region_alloc(16 * kMiB, s1);
        const int32_t r2 = vmm->kv_region_alloc(16 * kMiB, s2);
        MS_EXPECT(vmm->kv_region_ensure(r1, 16 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->kv_region_ensure(r2, 16 * kMiB, nullptr) != 0);
        UnifiedVmmStatsPod st_pre{};
        vmm->get_stats(&st_pre);
        MS_EXPECT(st_pre.super_pool_total_handles == 0);
        MS_EXPECT(st_pre.fine_pool_total_pages == 16);
        // Mark both thinking (s1 older -> victim first, s2 younger -> MUST NOT be swapped!).
        MS_EXPECT(vmm->kv_region_set_evictable(r1, 1, 16 * kMiB, nullptr) == 0);
        MS_EXPECT(vmm->kv_region_set_evictable(r2, 1, 16 * kMiB, nullptr) == 0);

        const int32_t r3 = vmm->kv_region_alloc(16 * kMiB, s3);
        MS_EXPECT(vmm->kv_region_ensure(r3, 16 * kMiB, nullptr) != 0);
        // Only r1 should have been swapped; r2 MUST remain resident and zero coalesces during pop_fine_handle!
        MS_EXPECT(vmm->kv_region_is_swapped(r1) == 1);
        MS_EXPECT(vmm->kv_region_is_swapped(r2) == 0);
        MS_EXPECT(vmm->fine_to_super_coalesces() == 0);

        MS_EXPECT(vmm->kv_region_free(r1, nullptr) == 0);
        MS_EXPECT(vmm->kv_region_free(r2, nullptr) == 0);
        MS_EXPECT(vmm->kv_region_free(r3, nullptr) == 0);
        UnifiedVmmStatsPod st_end{};
        vmm->get_stats(&st_end);
        MS_EXPECT(st_end.super_pool_total_handles == 3);
        MS_EXPECT(vmm->fine_to_super_coalesces() == 3);
        vmm->kv_session_destroy(s1);
        vmm->kv_session_destroy(s2);
        vmm->kv_session_destroy(s3);
        MS_EXPECT(vmm->shutdown() == 0);
    }

    // 5. Fault-injected `cuMemCreate(P_s)` rollback during online coalescing + `sync_stream` ordering before `unmap_range`.
    {
        struct BackendTrace {
            enum class Op { SYNC_STREAM, UNMAP_RANGE };
            struct Entry {
                Op op;
                void* stream = nullptr;
                uint64_t va = 0;
                size_t bytes = 0;
            };
            std::mutex mu;
            std::vector<Entry> log;
            std::atomic<size_t> fail_create_bytes{0};
            std::atomic<size_t> injected_failures{0};
        };

        class InterceptingPageBackend final : public PageBackend {
        public:
            InterceptingPageBackend(std::unique_ptr<PageBackend> inner, std::shared_ptr<BackendTrace> trace)
                : inner_(std::move(inner)), trace_(std::move(trace)) {}

            bool is_simulated() const noexcept override { return inner_->is_simulated(); }
            int device() const noexcept override { return inner_->device(); }
            size_t min_granularity_bytes() const noexcept override { return inner_->min_granularity_bytes(); }
            uint64_t driver_free_overflow_bytes() const noexcept override { return inner_->driver_free_overflow_bytes(); }
            void ensure_context() override { inner_->ensure_context(); }
            void sync_context() override { inner_->sync_context(); }
            uint64_t reserve_va(size_t bytes, size_t alignment) override { return inner_->reserve_va(bytes, alignment); }
            void free_va(uint64_t va, size_t bytes) noexcept override { inner_->free_va(va, bytes); }
            uint64_t create_phys_handle(size_t bytes) override {
                if (trace_->fail_create_bytes.load(std::memory_order_acquire) == bytes) {
                    trace_->injected_failures.fetch_add(1, std::memory_order_relaxed);
                    throw std::runtime_error("injected cuMemCreate(P_s) failure");
                }
                return inner_->create_phys_handle(bytes);
            }
            void release_phys_handle(uint64_t handle, size_t bytes) noexcept override { inner_->release_phys_handle(handle, bytes); }
            void map_range(uint64_t va, size_t bytes, uint64_t handle, bool need_host_access) override {
                inner_->map_range(va, bytes, handle, need_host_access);
            }
            void unmap_range(uint64_t va, size_t bytes, bool was_host_accessible) override {
                {
                    std::lock_guard<std::mutex> lk(trace_->mu);
                    trace_->log.push_back(BackendTrace::Entry{BackendTrace::Op::UNMAP_RANGE, nullptr, va, bytes});
                }
                inner_->unmap_range(va, bytes, was_host_accessible);
            }
            void set_access_rw(uint64_t va, size_t bytes, bool need_host_access) override {
                inner_->set_access_rw(va, bytes, need_host_access);
            }
            void* create_stream(bool high_priority) override { return inner_->create_stream(high_priority); }
            void destroy_stream(void* stream) noexcept override { inner_->destroy_stream(stream); }
            void sync_stream(void* stream) override {
                {
                    std::lock_guard<std::mutex> lk(trace_->mu);
                    trace_->log.push_back(BackendTrace::Entry{BackendTrace::Op::SYNC_STREAM, stream, 0, 0});
                }
                inner_->sync_stream(stream);
            }
            void* create_event() override { return inner_->create_event(); }
            void destroy_event(void* ev) noexcept override { inner_->destroy_event(ev); }
            void record_event(void* ev, void* stream) override { inner_->record_event(ev, stream); }
            void stream_wait_event(void* stream, void* ev) override { inner_->stream_wait_event(stream, ev); }
            void sync_event(void* ev) override { inner_->sync_event(ev); }
            bool sync_event_noexcept(void* ev) noexcept override { return inner_->sync_event_noexcept(ev); }
            void* alloc_host_pinned(size_t bytes) override { return inner_->alloc_host_pinned(bytes); }
            void free_host_pinned(void* ptr) noexcept override { inner_->free_host_pinned(ptr); }
            void memcpy_h2d_async(uint64_t dst_va, const void* src_host, size_t bytes, void* stream) override {
                inner_->memcpy_h2d_async(dst_va, src_host, bytes, stream);
            }
            void memcpy_d2h_async(void* dst_host, uint64_t src_va, size_t bytes, void* stream) override {
                inner_->memcpy_d2h_async(dst_host, src_va, bytes, stream);
            }

        private:
            std::unique_ptr<PageBackend> inner_;
            std::shared_ptr<BackendTrace> trace_;
        };

        auto trace = std::make_shared<BackendTrace>();
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 24;   // 3 x 8 MiB
        cfg.fine_kv_pool_mib = 8;  // 4 x 2 MiB (`sub_pages_ = 4`)
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create_with_backend(
            cfg, std::make_unique<InterceptingPageBackend>(
                     std::make_unique<HostMmapPageAdapter>(0, 2 * kMiB, false), trace));

        // 5a. Inject `cuMemCreate(8 MiB)` failure during online coalescing -> MUST roll back all 4 fine handles cleanly!
        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid = vmm->kv_region_alloc(32 * kMiB, sid);
        MS_EXPECT(vmm->kv_region_ensure(rid, 32 * kMiB, nullptr) != 0);
        trace->fail_create_bytes.store(8 * kMiB, std::memory_order_release);
        MS_EXPECT(vmm->kv_region_free(rid, nullptr) == 0);
        MS_EXPECT(trace->injected_failures.load(std::memory_order_relaxed) == 1);

        UnifiedVmmStatsPod st_rb{};
        vmm->get_stats(&st_rb);
        MS_EXPECT(st_rb.super_pool_total_handles == 0);
        MS_EXPECT(st_rb.fine_pool_total_pages == 16);
        MS_EXPECT(st_rb.fine_pool_free_pages == 16);
        MS_EXPECT(st_rb.pool_total_bytes == 32 * kMiB);
        MS_EXPECT(vmm->fine_to_super_coalesces() == 0);

        // Clear fault -> explicit coalesce restores all 3 super handles cleanly.
        trace->fail_create_bytes.store(0, std::memory_order_release);
        MS_EXPECT(vmm->coalesce_fine_to_super(0) == 3);
        vmm->get_stats(&st_rb);
        MS_EXPECT(st_rb.super_pool_total_handles == 3);
        MS_EXPECT(st_rb.fine_pool_total_pages == 4);
        MS_EXPECT(vmm->fine_to_super_coalesces() == 3);

        // 5b. Verify `sync_stream(h2d_stream)`, `sync_stream(caller_stream)`, and `sync_stream(last_compute_stream)`
        //     ALWAYS precede `unmap_range` on expert auto-eviction, including across mid-scope stream switches!
        const int eid = vmm->expert_register(3, 8, nullptr, 0);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 3) == 0);
        void* const comp_s = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1001));
        void* const tr_s1 = reinterpret_cast<void*>(static_cast<uintptr_t>(0x2001));
        void* const tr_s2 = reinterpret_cast<void*>(static_cast<uintptr_t>(0x2002));
        void* const h2d_s = TriPoolVMMTestPeer::h2d_stream(*vmm);
        MS_EXPECT(vmm->expert_wait_layer(eid, 2, comp_s) == 0);

        {
            std::lock_guard<std::mutex> lk(trace->mu);
            trace->log.clear();
        }
        vmm->scope_begin();
        // Alloc #1 (16 MiB): uses 1 fine bundle (8 MiB) + auto-evicts layer 2 on `tr_s1`.
        void* p1 = vmm->transient_alloc(16 * kMiB, tr_s1);
        MS_EXPECT(p1 != nullptr);
        const uint64_t lyr2_va = vmm->expert_layer_va(eid, 2);
        {
            std::lock_guard<std::mutex> lk(trace->mu);
            bool saw_h2d = false, saw_s1 = false, saw_comp = false, saw_unmap = false;
            for (const auto& e : trace->log) {
                if (e.op == BackendTrace::Op::UNMAP_RANGE && e.va == lyr2_va) {
                    saw_unmap = true;
                    break;
                }
                if (e.op == BackendTrace::Op::SYNC_STREAM) {
                    if (e.stream == h2d_s) saw_h2d = true;
                    if (e.stream == tr_s1) saw_s1 = true;
                    if (e.stream == comp_s) saw_comp = true;
                }
            }
            MS_EXPECT(saw_unmap && saw_h2d && saw_s1 && saw_comp);
            trace->log.clear();
        }
        // Alloc #2 (8 MiB) inside the SAME scope on a DIFFERENT stream `tr_s2`: MUST re-sync `tr_s2` before unmapping layer 1!
        void* p2 = vmm->transient_alloc(8 * kMiB, tr_s2);
        MS_EXPECT(p2 != nullptr);
        const uint64_t lyr1_va = vmm->expert_layer_va(eid, 1);
        {
            std::lock_guard<std::mutex> lk(trace->mu);
            bool saw_s2 = false, saw_unmap = false;
            for (const auto& e : trace->log) {
                if (e.op == BackendTrace::Op::UNMAP_RANGE && e.va == lyr1_va) {
                    saw_unmap = true;
                    break;
                }
                if (e.op == BackendTrace::Op::SYNC_STREAM && e.stream == tr_s2) saw_s2 = true;
            }
            MS_EXPECT(saw_unmap && saw_s2);
        }
        vmm->transient_free(p2, 8 * kMiB, tr_s2);
        vmm->transient_free(p1, 16 * kMiB, tr_s1);
        MS_EXPECT(vmm->scope_end(tr_s2) == 0);

        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }
}

void test_fast_apis_concurrent_shutdown_and_partial_rollback() {
    // 1. `quick_pool_bytes`, `kv_session_any_swapped`, TLS error state, and HostMmapPageAdapter alignment check.
    {
        HostMmapPageAdapter align_probe(0, 2 * kMiB, false);
        MS_EXPECT_THROW(align_probe.reserve_va(2 * kMiB, 6000), std::invalid_argument);

        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 32;  // 4 x 8 MiB
        cfg.fine_kv_pool_mib = 8; // 4 x 2 MiB
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = true;

        auto vmm = TriPoolVMM::create(cfg);
        uint64_t pt = 0, pf = 0, kf = 0;
        MS_EXPECT(vmm->quick_pool_bytes(&pt, &pf, &kf) == 0);
        MS_EXPECT(pt == 40 * kMiB && pf == 40 * kMiB && kf == 40 * kMiB);

        const uint64_t s1 = vmm->kv_session_create();
        const uint64_t s2 = vmm->kv_session_create();
        const int32_t r1 = vmm->kv_region_alloc(4 * kMiB, s1);
        const int32_t r2 = vmm->kv_region_alloc(4 * kMiB, s2);
        MS_EXPECT(vmm->kv_region_ensure(r1, 2 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->kv_region_ensure(r2, 2 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->kv_session_any_swapped(0) == 0);
        MS_EXPECT(vmm->kv_session_any_swapped(s1) == 0);
        MS_EXPECT(vmm->kv_session_any_swapped(s2) == 0);

        MS_EXPECT(vmm->kv_region_swap_out_async(r1, 2 * kMiB, nullptr) == 1);
        MS_EXPECT(vmm->kv_session_any_swapped(s1) == 1);
        MS_EXPECT(vmm->kv_session_any_swapped(s2) == 0);
        MS_EXPECT(vmm->kv_flush_swaps() == 0);
        MS_EXPECT(vmm->kv_session_any_swapped(s1) == 1);
        MS_EXPECT(vmm->kv_session_any_swapped(s2) == 0);

        MS_EXPECT(vmm->kv_session_mark_active(s1, nullptr) == 0);
        MS_EXPECT(vmm->kv_session_any_swapped(s1) == 0);

        // Freeing a SWAPPED region via `kv_regions_free_batch` must decrement session & global swapped counts!
        MS_EXPECT(vmm->kv_region_swap_out_async(r2, 2 * kMiB, nullptr) == 1);
        MS_EXPECT(vmm->kv_flush_swaps() == 0);
        MS_EXPECT(vmm->kv_session_any_swapped(s2) == 1);
        MS_EXPECT(vmm->kv_regions_free_batch(&r2, 1, nullptr) == 0);
        MS_EXPECT(vmm->kv_session_any_swapped(s2) == 0);

        // Null pointer guard in `kv_session_mark_thinking` sets TLS invalid-arg error without crashing.
        MS_EXPECT(vmm->kv_session_mark_thinking(s1, nullptr, nullptr, 1, false, nullptr) == 0);
        MS_EXPECT(morphserve::vmm::vmm_tls_error_code() == 3);

        MS_EXPECT(vmm->kv_region_free(r1, nullptr) == 0);
        vmm->kv_session_destroy(s1);
        vmm->kv_session_destroy(s2);
        MS_EXPECT(vmm->quick_pool_bytes(&pt, &pf, &kf) == 0);
        MS_EXPECT(pt == 40 * kMiB && pf == 40 * kMiB && kf == 40 * kMiB);
        MS_EXPECT(vmm->shutdown() == 0);
        MS_EXPECT(vmm->quick_pool_bytes(&pt, &pf, &kf) < 0);
        MS_EXPECT(pt == 0 && pf == 0 && kf == 0);
    }

    // 2. Concurrent `shutdown()` while threads wait in `expert_wait_layer`, `expert_evict_range`,
    //    `kv_region_ensure`, and `kv_region_swap_in_async` must exit cleanly without UAF!
    {
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 16;
        cfg.fine_kv_pool_mib = 8;
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create(cfg);
        const int eid = vmm->expert_register(2, 8, nullptr, 0);
        MS_EXPECT(eid >= 0);
        TriPoolVMMTestPeer::set_layer_state(*vmm, eid, 0, /*LayerState::STREAMING=*/2);

        const uint64_t sid = vmm->kv_session_create();
        const int32_t rid1 = vmm->kv_region_alloc(4 * kMiB, sid);
        const int32_t rid2 = vmm->kv_region_alloc(4 * kMiB, sid);
        MS_EXPECT(vmm->kv_region_ensure(rid1, 2 * kMiB, nullptr) != 0);
        MS_EXPECT(vmm->kv_region_ensure(rid2, 2 * kMiB, nullptr) != 0);
        TriPoolVMMTestPeer::set_region_state(*vmm, rid1, /*KvRegionState::SWAP_OUT_FINISHING=*/2);
        TriPoolVMMTestPeer::set_region_state(*vmm, rid2, /*KvRegionState::SWAP_OUT_FINISHING=*/2);

        std::atomic<int> rc_wait{0};
        std::atomic<int> rc_evict{0};
        std::atomic<uint64_t> va_ensure{1};
        std::atomic<int> rc_swap_in{0};

        std::thread t_wait([&]() { rc_wait.store(vmm->expert_wait_layer(eid, 0, nullptr)); });
        std::thread t_evict([&]() { rc_evict.store(vmm->expert_evict_range(eid, 0, 1, nullptr)); });
        std::thread t_ensure([&]() { va_ensure.store(vmm->kv_region_ensure(rid1, 4 * kMiB, nullptr)); });
        std::thread t_swapin([&]() { rc_swap_in.store(vmm->kv_region_swap_in_async(rid2, nullptr)); });

        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        MS_EXPECT(vmm->shutdown() == 0);

        t_wait.join();
        t_evict.join();
        t_ensure.join();
        t_swapin.join();

        MS_EXPECT(rc_wait.load() < 0);
        MS_EXPECT(rc_evict.load() < 0);
        MS_EXPECT(va_ensure.load() == 0);
        MS_EXPECT(rc_swap_in.load() < 0);
    }

    // 3. Fault-injected 2-phase partial rollback in `map_and_submit_contiguous_locked` and `kv_regions_free_batch`.
    {
        struct FaultState {
            std::atomic<int> fail_record_event_at{0};
            std::atomic<int> record_event_calls{0};
            std::atomic<uint64_t> fail_unmap_va{0};
            std::atomic<bool> saw_sync_before_unmap{false};
            std::atomic<bool> saw_h2d_sync{false};
            void* tracked_h2d_stream = nullptr;
        };

        class FaultPageBackend final : public PageBackend {
        public:
            FaultPageBackend(std::unique_ptr<PageBackend> inner, std::shared_ptr<FaultState> st)
                : inner_(std::move(inner)), st_(std::move(st)) {}

            bool is_simulated() const noexcept override { return inner_->is_simulated(); }
            int device() const noexcept override { return inner_->device(); }
            size_t min_granularity_bytes() const noexcept override { return inner_->min_granularity_bytes(); }
            uint64_t driver_free_overflow_bytes() const noexcept override { return inner_->driver_free_overflow_bytes(); }
            void ensure_context() override { inner_->ensure_context(); }
            void sync_context() override { inner_->sync_context(); }
            uint64_t reserve_va(size_t bytes, size_t alignment) override { return inner_->reserve_va(bytes, alignment); }
            void free_va(uint64_t va, size_t bytes) noexcept override { inner_->free_va(va, bytes); }
            uint64_t create_phys_handle(size_t bytes) override { return inner_->create_phys_handle(bytes); }
            void release_phys_handle(uint64_t handle, size_t bytes) noexcept override { inner_->release_phys_handle(handle, bytes); }
            void map_range(uint64_t va, size_t bytes, uint64_t handle, bool need_host_access) override {
                inner_->map_range(va, bytes, handle, need_host_access);
            }
            void unmap_range(uint64_t va, size_t bytes, bool was_host_accessible) override {
                if (st_->fail_unmap_va.load(std::memory_order_acquire) == va) {
                    throw std::runtime_error("injected unmap_range failure");
                }
                if (st_->saw_h2d_sync.load(std::memory_order_acquire)) {
                    st_->saw_sync_before_unmap.store(true, std::memory_order_release);
                }
                inner_->unmap_range(va, bytes, was_host_accessible);
            }
            void set_access_rw(uint64_t va, size_t bytes, bool need_host_access) override {
                inner_->set_access_rw(va, bytes, need_host_access);
            }
            void* create_stream(bool high_priority) override { return inner_->create_stream(high_priority); }
            void destroy_stream(void* stream) noexcept override { inner_->destroy_stream(stream); }
            void sync_stream(void* stream) override {
                if (stream != nullptr && stream == st_->tracked_h2d_stream) {
                    st_->saw_h2d_sync.store(true, std::memory_order_release);
                }
                inner_->sync_stream(stream);
            }
            void* create_event() override { return inner_->create_event(); }
            void destroy_event(void* ev) noexcept override { inner_->destroy_event(ev); }
            void record_event(void* ev, void* stream) override {
                const int n = st_->record_event_calls.fetch_add(1, std::memory_order_acq_rel) + 1;
                const int target = st_->fail_record_event_at.load(std::memory_order_acquire);
                if (target > 0 && n == target) {
                    throw std::runtime_error("injected record_event failure on layer 1");
                }
                inner_->record_event(ev, stream);
            }
            void stream_wait_event(void* stream, void* ev) override { inner_->stream_wait_event(stream, ev); }
            void sync_event(void* ev) override { inner_->sync_event(ev); }
            bool sync_event_noexcept(void* ev) noexcept override { return inner_->sync_event_noexcept(ev); }
            void* alloc_host_pinned(size_t bytes) override { return inner_->alloc_host_pinned(bytes); }
            void free_host_pinned(void* ptr) noexcept override { inner_->free_host_pinned(ptr); }
            void memcpy_h2d_async(uint64_t dst_va, const void* src_host, size_t bytes, void* stream) override {
                inner_->memcpy_h2d_async(dst_va, src_host, bytes, stream);
            }
            void memcpy_d2h_async(void* dst_host, uint64_t src_va, size_t bytes, void* stream) override {
                inner_->memcpy_d2h_async(dst_host, src_va, bytes, stream);
            }

        private:
            std::unique_ptr<PageBackend> inner_;
            std::shared_ptr<FaultState> st_;
        };

        auto fst = std::make_shared<FaultState>();
        TriPoolVMMConfig cfg;
        cfg.device = 0;
        cfg.super_pool_mib = 16;  // 2 x 8 MiB
        cfg.fine_kv_pool_mib = 8; // 4 x 2 MiB
        cfg.super_handle_mib = 8;
        cfg.transient_va_gib = 1;
        cfg.kv_va_gib = 1;
        cfg.allow_overflow = false;
        cfg.simulated = true;
        cfg.materialize_sim_va = false;

        auto vmm = TriPoolVMM::create_with_backend(
            cfg, std::make_unique<FaultPageBackend>(
                     std::make_unique<HostMmapPageAdapter>(0, 2 * kMiB, false), fst));
        fst->tracked_h2d_stream = TriPoolVMMTestPeer::h2d_stream(*vmm);

        // 3a. Fail record_event on layer 1 of a 2-layer batch -> ALL 2 super handles must roll back & sync before unmap!
        const int eid = vmm->expert_register(2, 8, nullptr, 0);
        MS_EXPECT(eid >= 0);
        fst->fail_record_event_at.store(2, std::memory_order_release);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) < 0);
        MS_EXPECT(morphserve::vmm::vmm_tls_error_code() == 1);
        MS_EXPECT(vmm->expert_resident_count(eid) == 0);
        MS_EXPECT(fst->saw_sync_before_unmap.load(std::memory_order_acquire));
        UnifiedVmmStatsPod st{};
        vmm->get_stats(&st);
        MS_EXPECT(st.super_pool_free_handles == 2);
        MS_EXPECT(st.expert_mapped_handles_current == 0);

        // Clear fault -> subsequent load succeeds cleanly (layers were rolled back to EVICTED, not stuck STREAMING).
        fst->fail_record_event_at.store(0, std::memory_order_release);
        MS_EXPECT(vmm->expert_load_layers_sync(eid, 0, 2) == 0);
        MS_EXPECT(vmm->expert_resident_count(eid) == 2);

        // 3b. Fail unmap_range on first region in `kv_regions_free_batch` -> second region still unmaps & returns page!
        const uint64_t sid = vmm->kv_session_create();
        const int32_t r0 = vmm->kv_region_alloc(4 * kMiB, sid);
        const int32_t r1 = vmm->kv_region_alloc(4 * kMiB, sid);
        const uint64_t va0 = vmm->kv_region_ensure(r0, 2 * kMiB, nullptr);
        const uint64_t va1 = vmm->kv_region_ensure(r1, 2 * kMiB, nullptr);
        MS_EXPECT(va0 != 0 && va1 != 0);
        vmm->get_stats(&st);
        MS_EXPECT(st.fine_pool_free_pages == 2);

        fst->fail_unmap_va.store(va0, std::memory_order_release);
        const int32_t batch[2] = {r0, r1};
        MS_EXPECT(vmm->kv_regions_free_batch(batch, 2, nullptr) < 0);
        fst->fail_unmap_va.store(0, std::memory_order_release);
        vmm->get_stats(&st);
        // r1's fine page MUST have been returned (free_pages went 2 -> 3) even though r0 threw!
        MS_EXPECT(st.fine_pool_free_pages == 3);

        vmm->kv_session_destroy(sid);
        MS_EXPECT(vmm->shutdown() == 0);
    }
}

}  // namespace

int main() {
    test_pool_conservation_carving_bundling_and_coalesce();
    test_strict_cap_bundling_carve_before_overflow_and_no_phantom_overflow();
    test_async_streamer_expert_h2d_bit_exact();
    test_async_kv_swap_roundtrip_and_cancel_race();
    test_session_pinned_multi_exclude_and_ensure_expert_headroom();
    test_nested_transient_scopes();
    test_oom_exceptions_strict_and_capped();
    test_lru_multibank_eviction_and_release_free_overflow();
    test_transient_bundles_before_expert_evict_and_expert_super_reserve();
    test_prefer_kv_swap_over_expert_evict_and_consistent_kv_budget();
    test_reset_suite_stats_coalesce_and_batch_region_free();
    test_batch_evict_single_sync_and_host_swap_view_and_swap_in_telemetry();
    test_variable_stride_expert_copaging_and_batch_evict();
    test_reserved_super_protection_quota_transient_kv_swap_and_wait_us();
    test_online_coalesce_zero_ratchet_and_evict_safety();
    test_fast_apis_concurrent_shutdown_and_partial_rollback();

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_tripool_vmm (" << g_failures << " check(s) failed)\n";
        return 1;
    }
    std::cout << "[PASS] test_tripool_vmm\n";
    return 0;
}
