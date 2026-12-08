#include "morphserve/vmm/tripool_vmm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace morphserve::vmm {

namespace {

constexpr size_t kAlign = 512;
constexpr size_t kMaxIdleHostPinnedBytes = 2ULL << 30;
constexpr int kVmmErrRuntime = 1;
constexpr int kVmmErrInvalidArg = 3;

thread_local int g_vmm_tls_error_code = 0;
thread_local std::string g_vmm_tls_error_msg;

void set_vmm_tls_error(int code, std::string msg) noexcept {
    try {
        g_vmm_tls_error_code = code;
        g_vmm_tls_error_msg = std::move(msg);
    } catch (...) {
        g_vmm_tls_error_code = code;
    }
}

uint64_t mono_now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

struct GlobalVmmRegistry {
    std::mutex mu;
    std::unordered_map<int, std::weak_ptr<TriPoolVMM>> by_device;
};

GlobalVmmRegistry& registry() {
    static GlobalVmmRegistry reg;
    return reg;
}

}  // namespace

void clear_vmm_tls_error() noexcept {
    g_vmm_tls_error_code = 0;
    g_vmm_tls_error_msg.clear();
}

int vmm_tls_error_code() noexcept {
    return g_vmm_tls_error_code;
}

const std::string& vmm_tls_error_msg() noexcept {
    return g_vmm_tls_error_msg;
}

std::shared_ptr<TriPoolVMM> TriPoolVMM::create(const TriPoolVMMConfig& cfg) {
    return create_with_backend(cfg, nullptr);
}

std::shared_ptr<TriPoolVMM> TriPoolVMM::create_with_backend(
    const TriPoolVMMConfig& cfg, std::unique_ptr<PageBackend> backend) {
    if (!(0.0 < cfg.kv_swap_low_watermark &&
          cfg.kv_swap_low_watermark <= cfg.kv_swap_high_watermark &&
          cfg.kv_swap_high_watermark <= 1.0)) {
        throw std::invalid_argument("expected 0.0 < kv_swap_low_watermark <= kv_swap_high_watermark <= 1.0");
    }
    const bool has_custom_backend = (backend != nullptr);
    std::shared_ptr<TriPoolVMM> inst(new TriPoolVMM(cfg, std::move(backend)));
    inst->init_pools();
    if (!cfg.simulated && !has_custom_backend) register_active_device_instance(cfg.device, inst);
    return inst;
}

TriPoolVMM::TriPoolVMM(const TriPoolVMMConfig& cfg, std::unique_ptr<PageBackend> backend)
    : cfg_(cfg), backend_(std::move(backend)) {}

TriPoolVMM::~TriPoolVMM() noexcept {
    unregister_active_device_instance(cfg_.device, this);
    if (atexit_teardown_.load(std::memory_order_acquire)) {
        try {
            {
                std::lock_guard<std::mutex> lock(mu_);
                stop_streamer_ = true;
                prefetch_queue_.clear();
                swap_reap_queue_.clear();
                cv_req_.notify_all();
                cv_ready_.notify_all();
            }
            if (streamer_thread_.joinable()) streamer_thread_.join();
        } catch (...) {
        }
        return;
    }
    try {
        shutdown();
    } catch (...) {
    }
}

void TriPoolVMM::notify_atexit_teardown() noexcept {
    atexit_teardown_.store(true, std::memory_order_release);
}

void TriPoolVMM::init_pools() {
    std::lock_guard<std::mutex> lock(mu_);
    try {
        if (!backend_) {
            if (cfg_.simulated) {
                backend_ = std::make_unique<HostMmapPageAdapter>(cfg_.device, 2ULL << 20, cfg_.materialize_sim_va);
            } else {
                backend_ = std::make_unique<CudaPageAdapter>(cfg_.device);
            }
        }
        min_gran_ = backend_->min_granularity_bytes();
        const size_t req_super = (cfg_.super_handle_mib > 0 ? cfg_.super_handle_mib : 64) * (1ULL << 20);
        super_bytes_ = ((req_super + min_gran_ - 1) / min_gran_) * min_gran_;
        sub_pages_ = std::max<size_t>(1, super_bytes_ / min_gran_);

        h2d_stream_ = backend_->create_stream(/*high_priority=*/true);
        swap_stream_ = backend_->create_stream(/*high_priority=*/false);
        compute_bridge_event_ = backend_->create_event();
        session_swap_event_ = backend_->create_event();

        const size_t t_va_bytes = ((std::max<size_t>(1, cfg_.transient_va_gib) * (1ULL << 30)) + super_bytes_ - 1) / super_bytes_ * super_bytes_;
        transient_va_handles_ = t_va_bytes / super_bytes_;
        transient_va_ = backend_->reserve_va(t_va_bytes, super_bytes_);

        const size_t kv_va_bytes = ((std::max<size_t>(1, cfg_.kv_va_gib) * (1ULL << 30)) + min_gran_ - 1) / min_gran_ * min_gran_;
        kv_va_slots_ = kv_va_bytes / min_gran_;
        kv_va_ = backend_->reserve_va(kv_va_bytes, min_gran_);
        kv_slot_handles_.assign(kv_va_slots_, 0);
        kv_free_slots_.reserve(kv_va_slots_);
        for (size_t i = kv_va_slots_; i > 0; --i) kv_free_slots_.push_back(static_cast<int32_t>(i - 1));

        const size_t super_n =
            (cfg_.super_pool_mib > 0) ? (((cfg_.super_pool_mib * (1ULL << 20)) + super_bytes_ - 1) / super_bytes_) : 0;
        free_super_handles_.reserve(super_n);
        for (size_t i = 0; i < super_n; ++i) free_super_handles_.push_back(backend_->create_phys_handle(super_bytes_));
        super_pool_total_ = peak_super_handles_ = init_super_handles_ = super_n;

        const size_t fine_n = (cfg_.fine_kv_pool_mib * (1ULL << 20)) / min_gran_;
        free_fine_handles_.reserve(fine_n);
        for (size_t i = 0; i < fine_n; ++i) free_fine_handles_.push_back(backend_->create_phys_handle(min_gran_));
        fine_pool_total_ = base_fine_pages_ = fine_n;

        atexit_teardown_.store(false, std::memory_order_relaxed);
        stop_streamer_ = false;
        streamer_error_ = false;
        streamer_thread_ = std::thread(&TriPoolVMM::streamer_loop, this);
        initialized_ = true;
    } catch (...) {
        cleanup_failed_init_locked();
        throw;
    }
}

void TriPoolVMM::release_backend_primitives_locked() noexcept {
    if (!backend_) return;
    for (auto h : free_super_handles_) {
        if (h) { try { backend_->release_phys_handle(h, super_bytes_); } catch (...) {} }
    }
    free_super_handles_.clear();
    for (auto h : free_fine_handles_) {
        if (h) { try { backend_->release_phys_handle(h, min_gran_); } catch (...) {} }
    }
    free_fine_handles_.clear();
    kv_slot_handles_.clear();
    kv_free_slots_.clear();
    if (kv_va_) {
        const uint64_t va = kv_va_;
        kv_va_ = 0;
        try { backend_->free_va(va, kv_va_slots_ * min_gran_); } catch (...) {}
    }
    if (transient_va_) {
        const uint64_t va = transient_va_;
        transient_va_ = 0;
        try { backend_->free_va(va, transient_va_handles_ * super_bytes_); } catch (...) {}
    }
    if (session_swap_event_) {
        void* ev = session_swap_event_;
        session_swap_event_ = nullptr;
        try { backend_->destroy_event(ev); } catch (...) {}
    }
    if (compute_bridge_event_) {
        void* ev = compute_bridge_event_;
        compute_bridge_event_ = nullptr;
        try { backend_->destroy_event(ev); } catch (...) {}
    }
    if (swap_stream_) {
        void* st = swap_stream_;
        swap_stream_ = nullptr;
        try { backend_->destroy_stream(st); } catch (...) {}
    }
    if (h2d_stream_) {
        void* st = h2d_stream_;
        h2d_stream_ = nullptr;
        try { backend_->destroy_stream(st); } catch (...) {}
    }
    try { backend_.reset(); } catch (...) {}
}

int TriPoolVMM::shutdown() {
    clear_vmm_tls_error();
    unregister_active_device_instance(cfg_.device, this);
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_) return 0;
        stop_streamer_ = true;
        prefetch_queue_.clear();
        swap_reap_queue_.clear();
        cv_req_.notify_all();
        cv_ready_.notify_all();
    }
    if (streamer_thread_.joinable()) streamer_thread_.join();

    std::unique_lock<std::mutex> lock(mu_);
    cv_ready_.wait(lock, [&] { return active_h2d_syncs_ == 0; });
    if (!initialized_) return 0;

    int rc = 0;
    std::string first_err;
    auto run_step = [&](auto&& fn) {
        try {
            fn();
        } catch (const std::exception& e) {
            if (rc == 0) {
                rc = -1;
                first_err = e.what();
            }
            std::fprintf(stderr, "[tripool_vmm] shutdown error: %s\n", e.what());
        } catch (...) {
            if (rc == 0) {
                rc = -1;
                first_err = "unknown error during shutdown";
            }
        }
    };

    if (backend_) {
        run_step([&] { backend_->ensure_context(); });
        if (h2d_stream_) run_step([&] { backend_->sync_stream(h2d_stream_); });
        if (swap_stream_) run_step([&] { backend_->sync_stream(swap_stream_); });
        run_step([&] { backend_->sync_context(); });

        for (auto& bank : experts_) {
            for (int l = 0; l < bank.num_layers; ++l) {
                auto& lyr = bank.layers[static_cast<size_t>(l)];
                if (!lyr.slots.empty()) {
                    run_step([&] { backend_->unmap_range(bank.va_base + lyr.va_offset, lyr.stride_bytes, true); });
                    for (auto& s : lyr.slots) release_super_slot_to_pool_locked(s);
                    lyr.slots.clear();
                }
                if (lyr.ready_event) {
                    void* ev = lyr.ready_event;
                    lyr.ready_event = nullptr;
                    run_step([&] { backend_->destroy_event(ev); });
                }
                lyr.state = LayerState::EVICTED;
            }
            if (bank.va_base) {
                const uint64_t va = bank.va_base;
                const size_t bytes = bank.va_bytes;
                bank.va_base = 0;
                run_step([&] { backend_->free_va(va, bytes); });
            }
        }
        experts_.clear();

        if (!transient_mapped_slots_.empty()) {
            const size_t bytes = transient_mapped_slots_.size() * super_bytes_;
            run_step([&] { backend_->unmap_range(transient_va_, bytes, true); });
            for (auto& s : transient_mapped_slots_) release_super_slot_to_pool_locked(s);
            transient_mapped_slots_.clear();
        }
        transient_live_allocs_.clear();
        transient_free_blocks_.clear();

        for (auto& reg : kv_regions_) {
            if (!reg.active) continue;
            if (!reg.handles.empty()) {
                const size_t bytes = reg.handles.size() * min_gran_;
                run_step([&] { backend_->unmap_range(reg.va_base, bytes, true); });
                for (auto h : reg.handles) free_fine_handles_.push_back(h);
                reg.handles.clear();
            }
            if (reg.swap_host_pinned) {
                void* p = reg.swap_host_pinned;
                reg.swap_host_pinned = nullptr;
                reg.swap_cap_bytes = 0;
                run_step([&] { backend_->free_host_pinned(p); });
            }
            if (reg.swap_event) {
                void* ev = reg.swap_event;
                reg.swap_event = nullptr;
                run_step([&] { backend_->destroy_event(ev); });
            }
            if (reg.va_base) {
                const uint64_t va = reg.va_base;
                const size_t cap = reg.cap_bytes;
                reg.va_base = 0;
                run_step([&] { backend_->free_va(va, cap); });
            }
            reg.active = false;
        }
        kv_regions_.clear();
        kv_free_regions_.clear();
        kv_sessions_.clear();

        for (auto& kv : free_host_blocks_) {
            for (void* p : kv.second) {
                if (p) run_step([&] { backend_->free_host_pinned(p); });
            }
        }
        free_host_blocks_.clear();

        for (size_t s = 0; s < kv_va_slots_; ++s) {
            if (kv_slot_handles_[s]) {
                run_step([&] { backend_->unmap_range(kv_va_ + s * min_gran_, min_gran_, true); });
                free_fine_handles_.push_back(kv_slot_handles_[s]);
                kv_slot_handles_[s] = 0;
            }
        }
    }

    release_backend_primitives_locked();
    reset_counters_locked();
    initialized_ = false;
    cv_ready_.notify_all();
    if (rc != 0) set_vmm_tls_error(kVmmErrRuntime, first_err);
    return rc;
}

void TriPoolVMM::cleanup_failed_init_locked() noexcept {
    release_backend_primitives_locked();
    reset_counters_locked();
    initialized_ = false;
}

void TriPoolVMM::reset_counters_locked() {
    super_pool_total_ = peak_super_handles_ = fine_pool_total_ = 0;
    init_super_handles_ = base_fine_pages_ = 0;
    transient_fine_bundles_current_ = expert_fine_bundles_current_ = 0;
    kv_mapped_pages_ = kv_swapped_pages_ = kv_swapped_bytes_current_ = 0;
    kv_swapped_regions_total_.store(0, std::memory_order_release);
    kv_host_pinned_pool_bytes_ = free_host_pinned_bytes_ = evictable_clock_ = 0;
    expert_use_clock_ = expert_mapped_handles_ = expert_resident_layers_ = 0;
    last_compute_stream_ = nullptr;
    transient_experts_synced_ = false;
    transient_synced_stream_ = nullptr;
    scope_depth_ = 0;
    streamer_error_ = false;
    sc_ = SuiteCounters{};
    kv_swap_in_us_samples_.clear();
}

TriPoolVMM::KvBudgetSnapshot TriPoolVMM::compute_kv_budget_locked(bool for_dit) const {
    KvBudgetSnapshot b;
    if (!initialized_) return b;
    b.pool_total_bytes = super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
    b.pool_free_bytes = free_super_handles_.size() * super_bytes_ + free_fine_handles_.size() * min_gran_;
    for (const auto& reg : kv_regions_) {
        if (reg.active && (reg.state == KvRegionState::SWAP_OUT_QUEUED || reg.state == KvRegionState::SWAP_OUT_FINISHING)) {
            b.inflight_swap_bytes += reg.handles.size() * min_gran_;
        }
    }
    const uint64_t raw_kv_mapped = kv_mapped_pages_ * min_gran_;
    b.active_kv_bytes = (raw_kv_mapped > b.inflight_swap_bytes) ? (raw_kv_mapped - b.inflight_swap_bytes) : 0;
    b.transient_bytes = transient_mapped_slots_.size() * super_bytes_;
    b.expert_mapped_bytes = expert_mapped_handles_ * super_bytes_;

    uint64_t pinned_expert_va_bytes = 0;
    for (const auto& bank : experts_) {
        if (bank.pinned) {
            pinned_expert_va_bytes += bank.va_bytes;
        } else {
            for (const auto& lyr : bank.layers) {
                if (lyr.state == LayerState::RESIDENT && !lyr.slots.empty()) b.expert_unpinned_bytes += lyr.stride_bytes;
            }
        }
    }
    b.expert_pinned_bytes = (b.expert_mapped_bytes > b.expert_unpinned_bytes) ? (b.expert_mapped_bytes - b.expert_unpinned_bytes) : 0;
    b.dit_expert_full_bytes = std::max<uint64_t>(experts_.empty() ? uint64_t{0} : static_cast<uint64_t>(experts_[0].va_bytes), pinned_expert_va_bytes);

    const uint64_t non_kv_expert_bytes =
        (cfg_.prefer_kv_swap_over_expert_evict && cfg_.allow_overflow && cfg_.max_pool_bytes > 0)
            ? std::max(b.expert_mapped_bytes, for_dit ? b.dit_expert_full_bytes : b.expert_pinned_bytes)
            : (for_dit ? b.dit_expert_full_bytes : b.expert_pinned_bytes);
    b.fixed_non_kv_bytes = b.transient_bytes + non_kv_expert_bytes;
    b.effective_pool_bytes =
        (cfg_.max_pool_bytes > 0)
            ? (cfg_.allow_overflow ? cfg_.max_pool_bytes : std::min(b.pool_total_bytes, cfg_.max_pool_bytes))
            : b.pool_total_bytes;

    b.kv_budget_bytes = (b.effective_pool_bytes > b.fixed_non_kv_bytes) ? (b.effective_pool_bytes - b.fixed_non_kv_bytes) : 0;
    b.high_watermark_bytes = static_cast<uint64_t>(static_cast<double>(b.kv_budget_bytes) * cfg_.kv_swap_high_watermark);
    b.low_watermark_bytes = static_cast<uint64_t>(static_cast<double>(b.kv_budget_bytes) * cfg_.kv_swap_low_watermark);
    b.kv_free_bytes = b.pool_free_bytes + b.inflight_swap_bytes + b.expert_unpinned_bytes;
    const uint64_t committed_for_dit = b.active_kv_bytes + b.transient_bytes + b.dit_expert_full_bytes;
    b.kv_dit_headroom_bytes = (b.pool_total_bytes > committed_for_dit) ? (b.pool_total_bytes - committed_for_dit) : 0;
    return b;
}

uint64_t TriPoolVMM::clamp_by_max_pool_locked(uint64_t raw_free, const KvBudgetSnapshot& b) const {
    if (cfg_.max_pool_bytes == 0) return raw_free;
    const uint64_t committed = b.active_kv_bytes + b.fixed_non_kv_bytes;
    return std::min(raw_free, (cfg_.max_pool_bytes > committed) ? (cfg_.max_pool_bytes - committed) : uint64_t{0});
}

size_t TriPoolVMM::compute_watermark_reclaim_target_locked(bool for_dit, size_t extra_needed_bytes) const {
    const KvBudgetSnapshot b = compute_kv_budget_locked(for_dit);
    if (b.effective_pool_bytes == 0) return 0;
    const uint64_t projected = b.active_kv_bytes + static_cast<uint64_t>(extra_needed_bytes);
    if (projected <= b.high_watermark_bytes && projected <= b.kv_budget_bytes) return 0;
    if (projected > b.low_watermark_bytes) return static_cast<size_t>(projected - b.low_watermark_bytes);
    return (extra_needed_bytes > 0) ? extra_needed_bytes : static_cast<size_t>(projected);
}

uint64_t TriPoolVMM::kv_free_bytes(bool for_dit, uint64_t extra_driver_free_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) return 0;
    const KvBudgetSnapshot b = compute_kv_budget_locked(for_dit);
    const uint64_t extra = (extra_driver_free_bytes == 0 && cfg_.allow_overflow)
                               ? backend_->driver_free_overflow_bytes()
                               : extra_driver_free_bytes;
    return clamp_by_max_pool_locked((for_dit ? b.kv_dit_headroom_bytes : b.kv_free_bytes) + extra, b);
}

uint64_t TriPoolVMM::sync_kv_free_bytes(bool for_dit, uint64_t extra_driver_free_bytes) {
    kv_flush_swaps();
    return kv_free_bytes(for_dit, extra_driver_free_bytes);
}

int TriPoolVMM::quick_pool_bytes(uint64_t* pool_total, uint64_t* pool_free, uint64_t* kv_free) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) {
        if (pool_total) *pool_total = 0;
        if (pool_free) *pool_free = 0;
        if (kv_free) *kv_free = 0;
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    const KvBudgetSnapshot snap = compute_kv_budget_locked(/*for_dit=*/false);
    if (pool_total) *pool_total = snap.pool_total_bytes;
    if (pool_free) *pool_free = snap.pool_free_bytes;
    if (kv_free) *kv_free = clamp_by_max_pool_locked(snap.kv_free_bytes, snap);
    return 0;
}

// ==================== Arena 2: Transient Scratchpad ====================

void TriPoolVMM::scope_begin() {
    std::lock_guard<std::mutex> lock(mu_);
    ++scope_depth_;
}

int TriPoolVMM::scope_end(void* stream) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (scope_depth_ <= 0) {
        scope_depth_ = 0;
        transient_experts_synced_ = false;
        transient_synced_stream_ = nullptr;
        return initialized_ ? static_cast<int>(transient_live_allocs_.size()) : 0;
    }
    --scope_depth_;
    if (scope_depth_ == 0) {
        transient_experts_synced_ = false;
        transient_synced_stream_ = nullptr;
    }
    if (!initialized_) return 0;
    if (scope_depth_ == 0 && transient_live_allocs_.empty() && !transient_mapped_slots_.empty()) {
        try {
            backend_->ensure_context();
            bulk_unmap_transient_locked(stream);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[tripool_vmm] scope_end error: %s\n", e.what());
            set_vmm_tls_error(kVmmErrRuntime, e.what());
            return -1;
        }
    }
    return static_cast<int>(transient_live_allocs_.size());
}

void* TriPoolVMM::alloc_transient_from_iter_locked(std::map<size_t, size_t>::iterator it, size_t aligned) {
    const size_t off = it->first;
    const size_t rem = it->second - aligned;
    transient_free_blocks_.erase(it);
    if (rem > 0) transient_free_blocks_[off + aligned] = rem;
    transient_live_allocs_[off] = aligned;
    return reinterpret_cast<void*>(transient_va_ + off);
}

void* TriPoolVMM::transient_alloc(ssize_t req_size, void* stream) {
    clear_vmm_tls_error();
    if (req_size <= 0) return nullptr;
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return nullptr;
    }
    try {
        backend_->ensure_context();
        ++sc_.transient_alloc_calls;
        const size_t aligned = (static_cast<size_t>(req_size) + kAlign - 1) & ~(kAlign - 1);
        while (true) {
            if (!initialized_ || stop_streamer_ || !backend_) {
                set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM shutting down during transient_alloc");
                return nullptr;
            }
            for (auto it = transient_free_blocks_.begin(); it != transient_free_blocks_.end(); ++it) {
                if (it->second >= aligned) return alloc_transient_from_iter_locked(it, aligned);
            }

            const size_t mapped_end = transient_mapped_slots_.size() * super_bytes_;
            size_t tail_free = 0;
            if (!transient_free_blocks_.empty()) {
                auto last = std::prev(transient_free_blocks_.end());
                if (last->first + last->second == mapped_end) tail_free = last->second;
            }
            const size_t need_bytes = (aligned > tail_free) ? (aligned - tail_free) : 0;
            const size_t add_handles = (need_bytes + super_bytes_ - 1) / super_bytes_;
            if (add_handles == 0) continue;
            if (transient_mapped_slots_.size() + add_handles > transient_va_handles_) {
                throw VmmOutOfMemoryError("Transient VA exhausted");
            }
            extend_transient_mapped_locked(add_handles, stream, &lock);
            if (!initialized_ || stop_streamer_) {
                set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM shutting down during transient_alloc");
                return nullptr;
            }
            if (!transient_free_blocks_.empty()) {
                auto last = std::prev(transient_free_blocks_.end());
                if (last->second >= aligned) return alloc_transient_from_iter_locked(last, aligned);
            }
        }
    } catch (const VmmOutOfMemoryError&) {
        throw;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] transient_alloc(%zd) error: %s\n", req_size, e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return nullptr;
    }
}

void TriPoolVMM::transient_free(void* ptr, ssize_t /*req_size*/, void* stream) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) return;
    try {
        ++sc_.transient_free_calls;
        const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
        if (addr < transient_va_) return;
        const size_t off = static_cast<size_t>(addr - transient_va_);
        auto it = transient_live_allocs_.find(off);
        if (it == transient_live_allocs_.end()) return;
        const size_t sz = it->second;
        transient_live_allocs_.erase(it);
        insert_coalesce_transient_locked(off, sz);
        if (scope_depth_ == 0 && transient_live_allocs_.empty() && !transient_mapped_slots_.empty()) {
            backend_->ensure_context();
            bulk_unmap_transient_locked(stream);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] transient_free error: %s\n", e.what());
    }
}

// ==================== Arena 1: KV Pages, Regions & Session Watermark Governance ====================

size_t TriPoolVMM::missing_expert_handles_locked() const noexcept {
    size_t missing = 0;
    for (const auto& bank : experts_) {
        for (const auto& lyr : bank.layers) {
            if (lyr.state != LayerState::RESIDENT) missing += lyr.handles_count;
        }
    }
    return missing;
}

size_t TriPoolVMM::missing_pinned_or_loading_expert_handles_locked() const noexcept {
    size_t missing = 0;
    for (const auto& bank : experts_) {
        for (const auto& lyr : bank.layers) {
            if (lyr.state != LayerState::RESIDENT &&
                (bank.pinned || lyr.state == LayerState::QUEUED || lyr.state == LayerState::STREAMING)) {
                missing += lyr.handles_count;
            }
        }
    }
    return missing;
}

void TriPoolVMM::carve_one_super_handle_locked() {
    const uint64_t super_h = free_super_handles_.back();
    free_super_handles_.pop_back();
    backend_->release_phys_handle(super_h, super_bytes_);
    --super_pool_total_;
    std::vector<uint64_t> created;
    created.reserve(sub_pages_);
    try {
        for (size_t i = 0; i < sub_pages_; ++i) {
            created.push_back(backend_->create_phys_handle(min_gran_));
        }
    } catch (...) {
        for (const uint64_t fh : created) {
            try { backend_->release_phys_handle(fh, min_gran_); } catch (...) {}
        }
        try {
            const uint64_t restored = backend_->create_phys_handle(super_bytes_);
            free_super_handles_.push_back(restored);
            ++super_pool_total_;
        } catch (...) {
            // Leave pool totals exact (`super_pool_total_` already decremented, `fine_pool_total_` unchanged).
        }
        throw;
    }
    for (const uint64_t fh : created) {
        free_fine_handles_.push_back(fh);
    }
    fine_pool_total_ += created.size();
    ++sc_.super_to_fine_carves;
}

uint64_t TriPoolVMM::pop_fine_handle_locked(void* stream, std::unique_lock<std::mutex>* opt_lock, int32_t exclude_region_id) {
    bool evicted_expert_this_call = false;
    bool drv_overflow_exhausted = false;
    while (free_fine_handles_.empty()) {
        if (drain_one_queued_swap_out_locked(/*allow_online_coalesce=*/false)) continue;
        const uint64_t cur_pool_b = super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
        const bool within_max_pool =
            cfg_.allow_overflow && cfg_.max_pool_bytes > 0 && (cur_pool_b + min_gran_) <= cfg_.max_pool_bytes;
        const size_t reserved_super = missing_expert_handles_locked();
        // Never bypass `reserved_super` via `!within_max_pool`: excess unreserved super-handles carve first,
        // while reserved super-handles are protected ahead of overflow growth and thinking-KV swap.
        if (!free_super_handles_.empty() && free_super_handles_.size() > reserved_super) {
            carve_one_super_handle_locked();
            break;
        }
        if (opt_lock && has_finishing_swap_locked()) {
            cv_ready_.wait(*opt_lock, [&] { return !initialized_ || stop_streamer_ || !has_finishing_swap_locked(); });
            if (!initialized_ || stop_streamer_) throw std::runtime_error("TriPool shutting down during KV page allocation");
            continue;
        }
        // On real CUDA devices, avoid encroaching on the driver's PyTorch/cuDNN reserve
        // (`driver_free_overflow_bytes()`) whenever idle thinking KV can be swapped instead.
        // This prevents the 40 GB thrashing loop where VMM consumes free driver headroom down
        // to ~0 MiB only to dump and recreate thousands of 2 MiB overflow handles on DiT/VAE.
        bool can_grow_fine = within_max_pool && !drv_overflow_exhausted;
        if (can_grow_fine && !backend_->is_simulated() &&
            total_evictable_thinking_pages_locked(exclude_region_id) > 0 &&
            backend_->driver_free_overflow_bytes() < min_gran_) {
            can_grow_fine = false;
        }
        if (can_grow_fine) {
            try {
                free_fine_handles_.push_back(backend_->create_phys_handle(min_gran_));
                ++fine_pool_total_;
                ++sc_.overflow_creates;
                break;
            } catch (const VmmOutOfMemoryError&) {
                drv_overflow_exhausted = true;
            }
        }
        const size_t pinned_reserved_super = missing_pinned_or_loading_expert_handles_locked();
        // Swap idle thinking KV before carving reserved super-handles or evicting experts, EXCEPT when
        // `!prefer_kv_swap_over_expert_evict` already chose to evict an unpinned expert layer in this call.
        const bool try_kv_swap_first =
            cfg_.prefer_kv_swap_over_expert_evict || (!evicted_expert_this_call && !free_super_handles_.empty());
        if (try_kv_swap_first && evict_one_thinking_kv_region_locked(stream, exclude_region_id, /*allow_online_coalesce=*/false)) {
            continue;
        }
        // Only carve free super-handles that exceed pinned / in-flight (QUEUED/STREAMING) expert reservations;
        // this strictly protects pinned/reloading experts while letting unpinned multi-handle evicted layers
        // (e.g. BAGEL 7 handles/layer) donate all their freed handles without redundant layer evictions or false OOM.
        if (free_super_handles_.size() > pinned_reserved_super) {
            carve_one_super_handle_locked();
            break;
        }
        if (evict_one_tail_expert_layer_locked(stream, /*for_kv=*/true)) {
            evicted_expert_this_call = true;
            continue;
        }
        if (!try_kv_swap_first && evict_one_thinking_kv_region_locked(stream, exclude_region_id, /*allow_online_coalesce=*/false)) {
            continue;
        }
        const uint64_t post_b = super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
        const bool over_cap = (cfg_.max_pool_bytes > 0) && ((post_b + min_gran_) > cfg_.max_pool_bytes);
        if (!cfg_.allow_overflow || over_cap || drv_overflow_exhausted) {
            throw VmmOutOfMemoryError(
                drv_overflow_exhausted ? "TriPool physical pool exhausted CUDA driver memory for KV page"
                : (over_cap ? "TriPool physical pool reached max_pool_bytes cap for KV page"
                            : "TriPool physical pool exhausted for KV page (allow_overflow=0)"));
        }
        free_fine_handles_.push_back(backend_->create_phys_handle(min_gran_));
        ++fine_pool_total_;
        ++sc_.overflow_creates;
        break;
    }
    const uint64_t fh = free_fine_handles_.back();
    free_fine_handles_.pop_back();
    return fh;
}

uint64_t TriPoolVMM::kv_va_base() {
    std::lock_guard<std::mutex> lock(mu_);
    return kv_va_;
}

int32_t TriPoolVMM::kv_alloc_page() {
    clear_vmm_tls_error();
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    try {
        backend_->ensure_context();
        if (kv_free_slots_.empty()) {
            set_vmm_tls_error(kVmmErrRuntime, "KV VA slots exhausted");
            return -2;
        }
        uint64_t fh = 0;
        try {
            fh = pop_fine_handle_locked(nullptr, &lock);
        } catch (const VmmOutOfMemoryError&) {
            reclaim_thinking_kv_locked(min_gran_, /*sync=*/true, nullptr, 0, nullptr, lock);
            fh = pop_fine_handle_locked(nullptr, &lock);
        }
        if (!initialized_ || stop_streamer_ || !backend_) {
            free_fine_handles_.push_back(fh);
            set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during kv_alloc_page");
            return -1;
        }
        if (kv_free_slots_.empty()) {
            free_fine_handles_.push_back(fh);
            set_vmm_tls_error(kVmmErrRuntime, "KV VA slots exhausted");
            return -2;
        }
        const int32_t slot = kv_free_slots_.back();
        kv_free_slots_.pop_back();
        const uint64_t addr = kv_va_ + static_cast<size_t>(slot) * min_gran_;
        bool mapped = false;
        try {
            backend_->map_range(addr, min_gran_, fh, true);
            mapped = true;
            backend_->set_access_rw(addr, min_gran_, true);
        } catch (...) {
            if (mapped) {
                try { backend_->unmap_range(addr, min_gran_, true); } catch (...) {}
            }
            free_fine_handles_.push_back(fh);
            kv_free_slots_.push_back(slot);
            throw;
        }
        kv_slot_handles_[static_cast<size_t>(slot)] = fh;
        ++kv_mapped_pages_;
        sc_.kv_mapped_pages_peak = std::max(sc_.kv_mapped_pages_peak, kv_mapped_pages_);
        return slot;
    } catch (const VmmOutOfMemoryError&) {
        throw;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] kv_alloc_page error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return -3;
    }
}

int TriPoolVMM::kv_free_page(int32_t slot_idx, void* stream) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= kv_va_slots_) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid kv slot_idx");
        return -2;
    }
    const size_t s = static_cast<size_t>(slot_idx);
    if (!kv_slot_handles_[s]) return 0;
    try {
        backend_->ensure_context();
        backend_->sync_stream(stream);
        backend_->unmap_range(kv_va_ + s * min_gran_, min_gran_, true);
        free_fine_handles_.push_back(kv_slot_handles_[s]);
        kv_slot_handles_[s] = 0;
        kv_free_slots_.push_back(slot_idx);
        if (kv_mapped_pages_ > 0) --kv_mapped_pages_;
        try_coalesce_online_locked();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] kv_free_page error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return -3;
    }
}

uint64_t TriPoolVMM::kv_session_create() {
    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t sid = next_session_id_++;
    KvSession sess;
    sess.session_id = sid;
    sess.last_access_ns = mono_now_ns();
    kv_sessions_.emplace(sid, std::move(sess));
    return sid;
}

void TriPoolVMM::kv_session_destroy(uint64_t session_id) {
    if (session_id == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = kv_sessions_.find(session_id); it != kv_sessions_.end()) {
        for (int32_t rid : it->second.region_ids) {
            if (rid >= 0 && static_cast<size_t>(rid) < kv_regions_.size()) {
                kv_regions_[static_cast<size_t>(rid)].session_id = 0;
            }
        }
        kv_sessions_.erase(it);
    }
}

void TriPoolVMM::kv_session_touch(uint64_t session_id) {
    if (session_id == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = kv_sessions_.find(session_id); it != kv_sessions_.end()) it->second.last_access_ns = mono_now_ns();
}

void TriPoolVMM::kv_session_set_pinned(uint64_t session_id, bool pinned) {
    if (session_id == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    auto it = kv_sessions_.find(session_id);
    if (it == kv_sessions_.end()) return;
    it->second.pinned_active = pinned;
    if (pinned) {
        it->second.thinking = false;
        it->second.last_access_ns = mono_now_ns();
        for (int32_t rid : it->second.region_ids) {
            if (rid >= 0 && static_cast<size_t>(rid) < kv_regions_.size()) {
                auto& reg = kv_regions_[static_cast<size_t>(rid)];
                if (reg.active) {
                    reg.evictable = false;
                    reg.evictable_stream_u64 = 0;
                }
            }
        }
    }
}

int TriPoolVMM::kv_session_mark_active(uint64_t session_id, void* stream) {
    clear_vmm_tls_error();
    if (session_id == 0) return 0;
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    auto sit = kv_sessions_.find(session_id);
    if (sit == kv_sessions_.end()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Unknown kv session_id");
        return -2;
    }

    const bool prev_pinned_active = sit->second.pinned_active;
    const bool prev_thinking = sit->second.thinking;
    sit->second.pinned_active = true;
    sit->second.thinking = false;
    sit->second.last_access_ns = mono_now_ns();

    struct SwappedTarget {
        int32_t rid = -1;
        uint64_t alloc_seq = 0;
    };
    struct RestoredRecord {
        int32_t rid = -1;
        uint64_t alloc_seq = 0;
        size_t valid_bytes = 0;
    };
    std::vector<SwappedTarget> swapped_targets;
    size_t needed_restore_bytes = 0;
    for (int32_t rid : sit->second.region_ids) {
        if (rid < 0 || static_cast<size_t>(rid) >= kv_regions_.size()) continue;
        auto& reg = kv_regions_[static_cast<size_t>(rid)];
        if (!reg.active) continue;
        reg.evictable = false;
        reg.evictable_stream_u64 = 0;
        if (reg.state != KvRegionState::RESIDENT) {
            swapped_targets.push_back(SwappedTarget{rid, reg.alloc_seq});
            needed_restore_bytes += std::max<size_t>(1, reg.swapped_pages) * min_gran_;
        }
    }
    if (swapped_targets.empty()) return 0;

    auto revert_session_flags = [&]() {
        if (auto it = kv_sessions_.find(session_id); it != kv_sessions_.end()) {
            it->second.pinned_active = prev_pinned_active;
            it->second.thinking = prev_thinking;
        }
    };

    try {
        backend_->ensure_context();
        const size_t wm_target = compute_watermark_reclaim_target_locked(/*for_dit=*/false, needed_restore_bytes);
        if (wm_target > 0) reclaim_thinking_kv_locked(wm_target, false, &session_id, 1, stream, lock);
        if (!initialized_ || stop_streamer_ || !backend_) {
            revert_session_flags();
            set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during kv_session_mark_active");
            return -1;
        }

        std::sort(swapped_targets.begin(), swapped_targets.end(), [](const SwappedTarget& a, const SwappedTarget& b) {
            return a.rid < b.rid;
        });
        std::vector<RestoredRecord> restored;
        const bool batch_barrier = true;
        bool any_h2d_submitted = false;
        const auto t_swap0 = std::chrono::steady_clock::now();
        try {
            for (const auto& target : swapped_targets) {
                const int32_t rid = target.rid;
                if (!initialized_ || stop_streamer_ || !backend_) {
                    throw std::runtime_error("TriPool shutting down during kv_session_mark_active");
                }
                if (rid < 0 || static_cast<size_t>(rid) >= kv_regions_.size()) continue;
                auto& reg_pre = kv_regions_[static_cast<size_t>(rid)];
                if (!reg_pre.active || reg_pre.alloc_seq != target.alloc_seq || reg_pre.session_id != session_id) continue;
                if (reg_pre.state == KvRegionState::SWAP_OUT_FINISHING) {
                    cv_ready_.wait(lock, [&] {
                        if (!initialized_ || stop_streamer_) return true;
                        if (static_cast<size_t>(rid) >= kv_regions_.size()) return true;
                        const auto& r = kv_regions_[static_cast<size_t>(rid)];
                        return !r.active || r.alloc_seq != target.alloc_seq ||
                               r.state != KvRegionState::SWAP_OUT_FINISHING;
                    });
                    if (!initialized_ || stop_streamer_ || !backend_) {
                        throw std::runtime_error("TriPool shutting down during kv_session_mark_active");
                    }
                }
                if (static_cast<size_t>(rid) >= kv_regions_.size()) continue;
                auto& reg = kv_regions_[static_cast<size_t>(rid)];
                if (!reg.active || reg.alloc_seq != target.alloc_seq || reg.session_id != session_id) continue;
                const size_t prev_valid = reg.swapped_valid_bytes;
                if (reg.state == KvRegionState::SWAP_OUT_QUEUED) {
                    cancel_queued_swap_out_locked(reg, stream);
                } else if (reg.state == KvRegionState::SWAPPED) {
                    bool did_h2d = false;
                    try {
                        swap_in_region_locked(rid, stream, &lock, batch_barrier, &did_h2d);
                    } catch (const VmmOutOfMemoryError&) {
                        const size_t rec = reclaim_thinking_kv_locked(
                            std::max(min_gran_, needed_restore_bytes), true, &session_id, 1, stream, lock);
                        if (!initialized_ || stop_streamer_ || !backend_) {
                            throw std::runtime_error("TriPool shutting down during kv_session_mark_active");
                        }
                        if (rec > 0) swap_in_region_locked(rid, stream, &lock, batch_barrier, &did_h2d);
                        else throw;
                    }
                    if (!initialized_ || stop_streamer_ || !backend_) {
                        throw std::runtime_error("TriPool shutting down during kv_session_mark_active");
                    }
                    if (did_h2d) any_h2d_submitted = true;
                    if (static_cast<size_t>(rid) < kv_regions_.size()) {
                        const auto& r_after = kv_regions_[static_cast<size_t>(rid)];
                        if (r_after.active && r_after.alloc_seq == target.alloc_seq &&
                            r_after.session_id == session_id && r_after.state == KvRegionState::RESIDENT) {
                            restored.push_back(RestoredRecord{rid, target.alloc_seq, prev_valid});
                        }
                    }
                }
            }
            if (batch_barrier && any_h2d_submitted) {
                if (stream) {
                    if (!session_swap_event_) session_swap_event_ = backend_->create_event();
                    backend_->record_event(session_swap_event_, swap_stream_);
                    backend_->stream_wait_event(stream, session_swap_event_);
                } else {
                    backend_->sync_stream(swap_stream_);
                }
            }
        } catch (...) {
            if (batch_barrier && any_h2d_submitted && backend_ && swap_stream_) {
                try { backend_->sync_stream(swap_stream_); } catch (...) {}
            }
            if (initialized_ && !stop_streamer_ && backend_) {
                for (const auto& rv : restored) {
                    if (rv.rid >= 0 && static_cast<size_t>(rv.rid) < kv_regions_.size()) {
                        auto& r_reg = kv_regions_[static_cast<size_t>(rv.rid)];
                        if (r_reg.active && r_reg.alloc_seq == rv.alloc_seq &&
                            r_reg.session_id == session_id && r_reg.state == KvRegionState::RESIDENT) {
                            try { submit_region_swap_out_locked(rv.rid, r_reg, rv.valid_bytes, stream); } catch (...) {}
                        }
                    }
                }
            }
            revert_session_flags();
            throw;
        }
        if (!restored.empty()) {
            const double swap_us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_swap0).count();
            ++sc_.kv_swap_in_sessions_total;
            sc_.kv_swap_in_us_total += swap_us;
            if (kv_swap_in_us_samples_.size() >= 4096) kv_swap_in_us_samples_.pop_front();
            kv_swap_in_us_samples_.push_back(swap_us);
        }
        return 0;
    } catch (const VmmOutOfMemoryError&) {
        throw;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] kv_session_mark_active error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return -3;
    }
}

size_t TriPoolVMM::kv_session_mark_thinking(
    uint64_t session_id,
    const int32_t* region_ids,
    const size_t* valid_bytes,
    size_t num_regions,
    bool trigger_watermark,
    void* stream) {
    clear_vmm_tls_error();
    if (num_regions > 0 && region_ids == nullptr) {
        set_vmm_tls_error(kVmmErrInvalidArg, "kv_session_mark_thinking: region_ids is null");
        return 0;
    }
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) return 0;
    if (session_id != 0) {
        if (auto sit = kv_sessions_.find(session_id); sit != kv_sessions_.end()) {
            sit->second.pinned_active = false;
            sit->second.thinking = true;
        }
    }
    for (size_t i = 0; i < num_regions; ++i) {
        const int32_t rid = region_ids[i];
        if (rid < 0 || static_cast<size_t>(rid) >= kv_regions_.size()) continue;
        auto& reg = kv_regions_[static_cast<size_t>(rid)];
        if (!reg.active || reg.state != KvRegionState::RESIDENT) continue;
        reg.evictable = true;
        reg.evictable_valid_bytes = valid_bytes ? valid_bytes[i] : (reg.handles.size() * min_gran_);
        reg.evictable_seq = ++evictable_clock_;
        reg.evictable_stream_u64 = reinterpret_cast<uint64_t>(stream);
    }
    if (!trigger_watermark) return 0;
    lock.unlock();
    return maybe_evict_thinking_kv_on_high_watermark(false, 0, 0, false, stream);
}

void TriPoolVMM::flush_swaps_locked(std::unique_lock<std::mutex>& lock) {
    while (initialized_ && !stop_streamer_ && drain_one_queued_swap_out_locked()) {
    }
    if (initialized_ && !stop_streamer_ && has_finishing_swap_locked()) {
        cv_ready_.wait(lock, [&] { return !initialized_ || stop_streamer_ || !has_finishing_swap_locked(); });
    }
}

size_t TriPoolVMM::reclaim_thinking_kv_locked(
    size_t target_reclaim_bytes,
    bool sync,
    const uint64_t* exclude_session_ids,
    size_t num_excludes,
    void* stream,
    std::unique_lock<std::mutex>& lock) {
    if (!initialized_ || target_reclaim_bytes == 0) return 0;
    backend_->ensure_context();

    std::unordered_set<uint64_t> excluded;
    if (exclude_session_ids && num_excludes > 0) {
        excluded.reserve(num_excludes);
        for (size_t i = 0; i < num_excludes; ++i) {
            if (exclude_session_ids[i] != 0) excluded.insert(exclude_session_ids[i]);
        }
    }
    auto is_excluded = [&](uint64_t sid) { return sid != 0 && !excluded.empty() && excluded.count(sid) > 0; };

    const uint64_t now_ns = mono_now_ns();
    const uint64_t min_idle_ns = static_cast<uint64_t>(std::max(0.0, cfg_.kv_swap_min_idle_s) * 1e9);

    struct Candidate { int priority; uint64_t last_access_ns; uint64_t session_id; };
    std::vector<Candidate> cands;
    cands.reserve(kv_sessions_.size());
    for (const auto& [sid, s] : kv_sessions_) {
        if (is_excluded(sid) || s.pinned_active) continue;
        const uint64_t idle_ns = (now_ns > s.last_access_ns) ? (now_ns - s.last_access_ns) : 0;
        const bool past_min_idle = s.thinking || idle_ns >= min_idle_ns;
        if (!past_min_idle && !sync) continue;
        bool has_resident = false;
        for (int32_t rid : s.region_ids) {
            if (rid >= 0 && static_cast<size_t>(rid) < kv_regions_.size()) {
                const auto& r = kv_regions_[static_cast<size_t>(rid)];
                if (r.active && r.state == KvRegionState::RESIDENT && !r.handles.empty()) {
                    has_resident = true;
                    break;
                }
            }
        }
        if (has_resident) {
            const int prio = s.thinking ? 0 : (past_min_idle ? 1 : 2);
            cands.push_back(Candidate{prio, s.last_access_ns, sid});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
        if (a.priority != b.priority) return a.priority < b.priority;
        if (a.last_access_ns != b.last_access_ns) return a.last_access_ns < b.last_access_ns;
        return a.session_id < b.session_id;
    });

    size_t reclaimed_bytes = 0;
    for (const auto& cand : cands) {
        if (reclaimed_bytes >= target_reclaim_bytes) break;
        auto sit = kv_sessions_.find(cand.session_id);
        if (sit == kv_sessions_.end()) continue;
        std::vector<int32_t> rids(sit->second.region_ids.begin(), sit->second.region_ids.end());
        std::sort(rids.begin(), rids.end());
        for (int32_t rid : rids) {
            if (rid < 0 || static_cast<size_t>(rid) >= kv_regions_.size()) continue;
            auto& reg = kv_regions_[static_cast<size_t>(rid)];
            if (!reg.active || reg.state != KvRegionState::RESIDENT || reg.handles.empty()) continue;
            const size_t valid_b = reg.evictable ? reg.evictable_valid_bytes : (reg.handles.size() * min_gran_);
            // `submit_region_swap_out_locked` bridges BOTH `reg.evictable_stream_u64` (when evictable)
            // and `stream` when distinct.
            const int pages = submit_region_swap_out_locked(rid, reg, valid_b, stream);
            if (pages > 0) reclaimed_bytes += static_cast<size_t>(pages) * min_gran_;
        }
    }

    while (reclaimed_bytes < target_reclaim_bytes) {
        int32_t best_rid = -1;
        uint64_t best_seq = UINT64_MAX;
        for (size_t idx = 0; idx < kv_regions_.size(); ++idx) {
            const auto& reg = kv_regions_[idx];
            if (!reg.active || !reg.evictable || reg.state != KvRegionState::RESIDENT || reg.handles.empty()) continue;
            if (is_excluded(reg.session_id)) continue;
            if (reg.session_id != 0) {
                auto sit = kv_sessions_.find(reg.session_id);
                if (sit != kv_sessions_.end() && sit->second.pinned_active) continue;
            }
            if (reg.evictable_seq < best_seq) {
                best_seq = reg.evictable_seq;
                best_rid = static_cast<int32_t>(idx);
            }
        }
        if (best_rid < 0) break;
        auto& reg = kv_regions_[static_cast<size_t>(best_rid)];
        const int pages = submit_region_swap_out_locked(best_rid, reg, reg.evictable_valid_bytes, stream);
        if (pages <= 0) break;
        reclaimed_bytes += static_cast<size_t>(pages) * min_gran_;
    }

    if (sync && reclaimed_bytes > 0) flush_swaps_locked(lock);
    return reclaimed_bytes;
}

size_t TriPoolVMM::reclaim_thinking_kv_bytes_multi(
    size_t target_reclaim_bytes, bool sync, const uint64_t* exclude_session_ids, size_t num_excludes, void* stream) {
    std::unique_lock<std::mutex> lock(mu_);
    return reclaim_thinking_kv_locked(target_reclaim_bytes, sync, exclude_session_ids, num_excludes, stream, lock);
}

size_t TriPoolVMM::reclaim_thinking_kv_bytes(
    size_t target_reclaim_bytes, bool sync, uint64_t exclude_session_id, void* stream) {
    return reclaim_thinking_kv_bytes_multi(
        target_reclaim_bytes, sync, exclude_session_id ? &exclude_session_id : nullptr, exclude_session_id ? 1 : 0, stream);
}

size_t TriPoolVMM::maybe_evict_thinking_kv_on_high_watermark_multi(
    bool sync, const uint64_t* exclude_session_ids, size_t num_excludes,
    size_t extra_needed_bytes, bool for_dit, void* stream) {
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) return 0;
    const size_t target = compute_watermark_reclaim_target_locked(for_dit, extra_needed_bytes);
    return target > 0 ? reclaim_thinking_kv_locked(target, sync, exclude_session_ids, num_excludes, stream, lock) : 0;
}

size_t TriPoolVMM::maybe_evict_thinking_kv_on_high_watermark(
    bool sync, uint64_t exclude_session_id, size_t extra_needed_bytes, bool for_dit, void* stream) {
    return maybe_evict_thinking_kv_on_high_watermark_multi(
        sync, exclude_session_id ? &exclude_session_id : nullptr, exclude_session_id ? 1 : 0, extra_needed_bytes, for_dit, stream);
}

int32_t TriPoolVMM::kv_region_alloc(size_t max_va_bytes, uint64_t session_id) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    try {
        backend_->ensure_context();
        const size_t cap = ((std::max(max_va_bytes, min_gran_) + min_gran_ - 1) / min_gran_) * min_gran_;
        KvRegion fresh;
        fresh.va_base = backend_->reserve_va(cap, min_gran_);
        fresh.cap_bytes = cap;
        fresh.session_id = session_id;
        fresh.alloc_seq = next_region_alloc_seq_++;
        fresh.active = true;

        int32_t rid = -1;
        if (!kv_free_regions_.empty()) {
            rid = kv_free_regions_.back();
            kv_free_regions_.pop_back();
            fresh.generation = kv_regions_[static_cast<size_t>(rid)].generation + 1;
            kv_regions_[static_cast<size_t>(rid)] = std::move(fresh);
        } else {
            rid = static_cast<int32_t>(kv_regions_.size());
            kv_regions_.push_back(std::move(fresh));
        }
        if (session_id != 0) {
            if (auto sit = kv_sessions_.find(session_id); sit != kv_sessions_.end()) sit->second.region_ids.insert(rid);
        }
        return rid;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] kv_region_alloc error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return -2;
    }
}

int TriPoolVMM::kv_region_set_evictable(int32_t region_id, int evictable, size_t valid_bytes, void* compute_stream) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid kv region_id");
        return -2;
    }
    auto& reg = kv_regions_[static_cast<size_t>(region_id)];
    if (!reg.active) {
        set_vmm_tls_error(kVmmErrInvalidArg, "KV region is not active");
        return -2;
    }
    reg.evictable = (evictable != 0);
    reg.evictable_valid_bytes = reg.evictable ? valid_bytes : 0;
    if (reg.evictable) {
        reg.evictable_seq = ++evictable_clock_;
        reg.evictable_stream_u64 = reinterpret_cast<uint64_t>(compute_stream);
    } else {
        reg.evictable_stream_u64 = 0;
    }
    return 0;
}

uint64_t TriPoolVMM::kv_region_ensure(int32_t region_id, size_t needed_bytes, void* stream) {
    clear_vmm_tls_error();
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return 0;
    }
    if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid kv region_id");
        return 0;
    }
    if (!kv_regions_[static_cast<size_t>(region_id)].active) {
        set_vmm_tls_error(kVmmErrInvalidArg, "KV region is not active");
        return 0;
    }
    const uint64_t initial_alloc_seq = kv_regions_[static_cast<size_t>(region_id)].alloc_seq;
    const size_t needed_pages = (std::max<size_t>(needed_bytes, 1) + min_gran_ - 1) / min_gran_;
    if (needed_pages * min_gran_ > kv_regions_[static_cast<size_t>(region_id)].cap_bytes) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Requested kv_region_ensure bytes exceed region VA capacity");
        return 0;
    }

    auto valid_region = [&]() -> KvRegion* {
        if (!initialized_ || stop_streamer_ || !backend_) return nullptr;
        if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) return nullptr;
        auto& r = kv_regions_[static_cast<size_t>(region_id)];
        if (!r.active || r.alloc_seq != initial_alloc_seq) return nullptr;
        return &r;
    };

    try {
        backend_->ensure_context();
        while (true) {
            KvRegion* rp = valid_region();
            if (!rp) {
                set_vmm_tls_error(kVmmErrRuntime, "KV region became inactive or TriPool shutting down");
                return 0;
            }
            rp->evictable = false;
            rp->evictable_stream_u64 = 0;

            if (rp->state == KvRegionState::SWAP_OUT_FINISHING) {
                cv_ready_.wait(lock, [&] {
                    if (!initialized_ || stop_streamer_) return true;
                    if (static_cast<size_t>(region_id) >= kv_regions_.size()) return true;
                    const auto& r = kv_regions_[static_cast<size_t>(region_id)];
                    return !r.active || r.alloc_seq != initial_alloc_seq ||
                           r.state != KvRegionState::SWAP_OUT_FINISHING;
                });
                continue;
            }
            if (rp->state == KvRegionState::SWAP_OUT_QUEUED) {
                cancel_queued_swap_out_locked(*rp, stream);
            } else if (rp->state == KvRegionState::SWAPPED) {
                swap_in_region_locked(region_id, stream, &lock);
                continue;
            }

            const size_t old_pages = rp->handles.size();
            if (needed_pages <= old_pages) return rp->va_base;
            const size_t delta = needed_pages - old_pages;
            const size_t delta_bytes = delta * min_gran_;
            const uint64_t expected_gen = rp->generation;

            if (const size_t wm = compute_watermark_reclaim_target_locked(false, delta_bytes); wm > 0) {
                const uint64_t ex = rp->session_id;
                reclaim_thinking_kv_locked(wm, false, ex ? &ex : nullptr, ex ? 1 : 0, stream, lock);
                rp = valid_region();
                if (!rp) {
                    set_vmm_tls_error(kVmmErrRuntime, "KV region became inactive or TriPool shutting down");
                    return 0;
                }
                if (rp->state != KvRegionState::RESIDENT || rp->generation != expected_gen ||
                    rp->handles.size() != old_pages) {
                    continue;
                }
            }

            std::vector<uint64_t> staged;
            staged.reserve(delta);
            size_t mapped_now = 0;
            uint64_t map_base_va = 0;
            try {
                for (size_t i = 0; i < delta; ++i) {
                    try {
                        staged.push_back(pop_fine_handle_locked(stream, &lock, region_id));
                    } catch (const VmmOutOfMemoryError&) {
                        KvRegion* r_oom = valid_region();
                        if (!r_oom) {
                            for (auto h : staged) free_fine_handles_.push_back(h);
                            set_vmm_tls_error(kVmmErrRuntime, "KV region became inactive or TriPool shutting down");
                            return 0;
                        }
                        const uint64_t ex = r_oom->session_id;
                        if (reclaim_thinking_kv_locked(std::max(min_gran_, delta_bytes), true, ex ? &ex : nullptr, ex ? 1 : 0, stream, lock) > 0) {
                            staged.push_back(pop_fine_handle_locked(stream, &lock, region_id));
                        } else {
                            throw;
                        }
                    }
                }
                rp = valid_region();
                if (!rp) {
                    for (auto h : staged) free_fine_handles_.push_back(h);
                    set_vmm_tls_error(kVmmErrRuntime, "KV region became inactive or TriPool shutting down");
                    return 0;
                }
                if (rp->state != KvRegionState::RESIDENT || rp->generation != expected_gen) {
                    for (auto h : staged) free_fine_handles_.push_back(h);
                    continue;
                }
                const size_t cur_pages = rp->handles.size();
                if (needed_pages <= cur_pages) {
                    for (auto h : staged) free_fine_handles_.push_back(h);
                    return rp->va_base;
                }
                const size_t cur_delta = needed_pages - cur_pages;
                if (cur_delta > staged.size()) {
                    for (auto h : staged) free_fine_handles_.push_back(h);
                    continue;
                }
                while (staged.size() > cur_delta) {
                    free_fine_handles_.push_back(staged.back());
                    staged.pop_back();
                }
                map_base_va = rp->va_base + cur_pages * min_gran_;
                for (size_t i = 0; i < cur_delta; ++i) {
                    backend_->map_range(map_base_va + i * min_gran_, min_gran_, staged[i], true);
                    ++mapped_now;
                }
                backend_->set_access_rw(map_base_va, cur_delta * min_gran_, true);
                for (auto h : staged) rp->handles.push_back(h);
                kv_mapped_pages_ += cur_delta;
                sc_.kv_mapped_pages_peak = std::max(sc_.kv_mapped_pages_peak, kv_mapped_pages_);
                return rp->va_base;
            } catch (...) {
                if (mapped_now > 0 && backend_) {
                    try { backend_->unmap_range(map_base_va, mapped_now * min_gran_, true); } catch (...) {}
                }
                for (auto h : staged) free_fine_handles_.push_back(h);
                throw;
            }
        }
    } catch (const VmmOutOfMemoryError&) {
        throw;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] kv_region_ensure error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return 0;
    }
}

void TriPoolVMM::set_region_state_locked(KvRegion& reg, KvRegionState new_state) noexcept {
    const bool was_swapped = (reg.state != KvRegionState::RESIDENT);
    const bool now_swapped = (new_state != KvRegionState::RESIDENT);
    reg.state = new_state;
    if (was_swapped == now_swapped) return;
    if (now_swapped) {
        if (reg.session_id != 0) {
            if (auto sit = kv_sessions_.find(reg.session_id); sit != kv_sessions_.end()) {
                ++sit->second.swapped_region_count;
            }
        }
        const uint64_t prev = kv_swapped_regions_total_.load(std::memory_order_relaxed);
        kv_swapped_regions_total_.store(prev + 1, std::memory_order_release);
    } else {
        if (reg.session_id != 0) {
            if (auto sit = kv_sessions_.find(reg.session_id); sit != kv_sessions_.end()) {
                if (sit->second.swapped_region_count > 0) --sit->second.swapped_region_count;
            }
        }
        const uint64_t prev = kv_swapped_regions_total_.load(std::memory_order_relaxed);
        if (prev > 0) kv_swapped_regions_total_.store(prev - 1, std::memory_order_release);
    }
}

void TriPoolVMM::prepare_swap_host_buffer_locked(KvRegion& reg, size_t copy_bytes) {
    if (!reg.swap_event) reg.swap_event = backend_->create_event();
    if (reg.swap_host_pinned && reg.swap_cap_bytes < copy_bytes) {
        backend_->sync_event(reg.swap_event);
        release_host_pinned_locked(reg.swap_host_pinned, reg.swap_cap_bytes);
        reg.swap_host_pinned = nullptr;
        reg.swap_cap_bytes = 0;
    }
    if (!reg.swap_host_pinned) reg.swap_host_pinned = acquire_host_pinned_locked(copy_bytes, reg.swap_cap_bytes);
}

void TriPoolVMM::finalize_region_swap_out_locked(
    KvRegion& reg, size_t n_pages, size_t copy_bytes, bool allow_online_coalesce) {
    const size_t cur_n = reg.handles.size();
    if (cur_n > 0) {
        backend_->unmap_range(reg.va_base, cur_n * min_gran_, true);
        for (auto fh : reg.handles) free_fine_handles_.push_back(fh);
        reg.handles.clear();
        kv_mapped_pages_ = (kv_mapped_pages_ >= cur_n) ? (kv_mapped_pages_ - cur_n) : 0;
        if (allow_online_coalesce) try_coalesce_online_locked();
    }
    reg.swapped_valid_bytes = copy_bytes;
    reg.swapped_pages = n_pages;
    reg.evictable = false;
    reg.evictable_stream_u64 = 0;
    set_region_state_locked(reg, KvRegionState::SWAPPED);
    ++reg.generation;
    kv_swapped_pages_ += n_pages;
    kv_swapped_bytes_current_ += copy_bytes;
    ++sc_.kv_swap_outs_total;
    sc_.kv_swap_d2h_bytes_total += copy_bytes;
    cv_ready_.notify_all();
}

int TriPoolVMM::submit_region_swap_out_locked(int32_t region_id, KvRegion& reg, size_t valid_bytes, void* compute_stream) {
    const bool was_evictable = reg.evictable;
    void* ev_stream = was_evictable ? reinterpret_cast<void*>(reg.evictable_stream_u64) : compute_stream;
    reg.evictable = false;
    reg.evictable_stream_u64 = 0;
    if (reg.state != KvRegionState::RESIDENT || reg.handles.empty()) return 0;
    const size_t n_pages = reg.handles.size();
    const size_t copy_bytes = std::min(valid_bytes, n_pages * min_gran_);
    if (copy_bytes == 0) {
        backend_->sync_stream(ev_stream);
        if (was_evictable && compute_stream != ev_stream) backend_->sync_stream(compute_stream);
        if (reg.swap_event) backend_->sync_event(reg.swap_event);
        finalize_region_swap_out_locked(reg, n_pages, 0);
        return static_cast<int>(n_pages);
    }

    prepare_swap_host_buffer_locked(reg, copy_bytes);
    backend_->record_event(compute_bridge_event_, ev_stream);
    backend_->stream_wait_event(swap_stream_, compute_bridge_event_);
    if (was_evictable && compute_stream != ev_stream) {
        backend_->record_event(compute_bridge_event_, compute_stream);
        backend_->stream_wait_event(swap_stream_, compute_bridge_event_);
    }
    backend_->memcpy_d2h_async(reg.swap_host_pinned, reg.va_base, copy_bytes, swap_stream_);
    backend_->record_event(reg.swap_event, swap_stream_);

    reg.swapped_valid_bytes = copy_bytes;
    reg.swapped_pages = n_pages;
    set_region_state_locked(reg, KvRegionState::SWAP_OUT_QUEUED);
    ++reg.generation;
    swap_reap_queue_.push_back(SwapReapJob{region_id, reg.generation});
    cv_req_.notify_all();
    return static_cast<int>(n_pages);
}

int TriPoolVMM::kv_region_swap_out_async(int32_t region_id, size_t valid_bytes, void* compute_stream) {
    clear_vmm_tls_error();
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid kv region_id");
        return -2;
    }
    auto& reg = kv_regions_[static_cast<size_t>(region_id)];
    if (!reg.active) {
        set_vmm_tls_error(kVmmErrInvalidArg, "KV region is not active");
        return -2;
    }
    try {
        backend_->ensure_context();
        return submit_region_swap_out_locked(region_id, reg, valid_bytes, compute_stream);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] kv_region_swap_out_async error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return -3;
    }
}

int TriPoolVMM::kv_region_swap_in_async(int32_t region_id, void* target_stream) {
    clear_vmm_tls_error();
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid kv region_id");
        return -2;
    }
    if (!kv_regions_[static_cast<size_t>(region_id)].active) {
        set_vmm_tls_error(kVmmErrInvalidArg, "KV region is not active");
        return -2;
    }
    const uint64_t initial_alloc_seq = kv_regions_[static_cast<size_t>(region_id)].alloc_seq;
    kv_regions_[static_cast<size_t>(region_id)].evictable = false;
    kv_regions_[static_cast<size_t>(region_id)].evictable_stream_u64 = 0;
    try {
        backend_->ensure_context();
        if (kv_regions_[static_cast<size_t>(region_id)].state == KvRegionState::SWAP_OUT_FINISHING) {
            cv_ready_.wait(lock, [&] {
                if (!initialized_ || stop_streamer_) return true;
                if (static_cast<size_t>(region_id) >= kv_regions_.size()) return true;
                const auto& r = kv_regions_[static_cast<size_t>(region_id)];
                return !r.active || r.alloc_seq != initial_alloc_seq ||
                       r.state != KvRegionState::SWAP_OUT_FINISHING;
            });
            if (!initialized_ || stop_streamer_ || !backend_) {
                set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during kv_region_swap_in_async");
                return -2;
            }
        }
        if (static_cast<size_t>(region_id) >= kv_regions_.size()) {
            set_vmm_tls_error(kVmmErrInvalidArg, "KV region no longer exists");
            return -2;
        }
        auto& reg = kv_regions_[static_cast<size_t>(region_id)];
        if (!reg.active || reg.alloc_seq != initial_alloc_seq) {
            set_vmm_tls_error(kVmmErrInvalidArg, "KV region is not active");
            return -2;
        }
        if (reg.state == KvRegionState::RESIDENT) return 0;
        if (reg.state == KvRegionState::SWAP_OUT_QUEUED) {
            cancel_queued_swap_out_locked(reg, target_stream);
            return static_cast<int>(reg.handles.size());
        }
        const size_t pages = reg.swapped_pages;
        swap_in_region_locked(region_id, target_stream, &lock);
        return static_cast<int>(pages);
    } catch (const VmmOutOfMemoryError&) {
        throw;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] kv_region_swap_in_async error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return -3;
    }
}

int TriPoolVMM::kv_region_is_swapped(int32_t region_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_ || region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) return 0;
    const auto& reg = kv_regions_[static_cast<size_t>(region_id)];
    return (reg.active && reg.state != KvRegionState::RESIDENT) ? 1 : 0;
}

int TriPoolVMM::kv_session_any_swapped(uint64_t session_id) {
    clear_vmm_tls_error();
    if (session_id == 0) return 0;
    if (kv_swapped_regions_total_.load(std::memory_order_acquire) == 0) return 0;
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) return 0;
    auto sit = kv_sessions_.find(session_id);
    if (sit == kv_sessions_.end()) return 0;
    return (sit->second.swapped_region_count > 0) ? 1 : 0;
}

size_t TriPoolVMM::kv_region_swapped_bytes(int32_t region_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_ || region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) return 0;
    const auto& reg = kv_regions_[static_cast<size_t>(region_id)];
    return (reg.active && reg.state != KvRegionState::RESIDENT) ? reg.swapped_valid_bytes : 0;
}

int TriPoolVMM::kv_region_host_swap_view(int32_t region_id, uint64_t* out_host_ptr, size_t* out_valid_bytes) {
    clear_vmm_tls_error();
    if (out_host_ptr) *out_host_ptr = 0;
    if (out_valid_bytes) *out_valid_bytes = 0;
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid kv region_id");
        return -2;
    }
    auto& reg = kv_regions_[static_cast<size_t>(region_id)];
    if (!reg.active) {
        set_vmm_tls_error(kVmmErrInvalidArg, "KV region is not active");
        return -2;
    }
    const uint64_t initial_alloc_seq = reg.alloc_seq;
    if (reg.state == KvRegionState::SWAP_OUT_FINISHING) {
        cv_ready_.wait(lock, [&] {
            if (!initialized_ || stop_streamer_) return true;
            if (static_cast<size_t>(region_id) >= kv_regions_.size()) return true;
            const auto& r = kv_regions_[static_cast<size_t>(region_id)];
            return !r.active || r.alloc_seq != initial_alloc_seq ||
                   r.state != KvRegionState::SWAP_OUT_FINISHING;
        });
        if (!initialized_ || stop_streamer_ || !backend_) {
            set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during kv_region_host_swap_view");
            return -1;
        }
    }
    if (static_cast<size_t>(region_id) >= kv_regions_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "KV region is not active");
        return -2;
    }
    auto& cur = kv_regions_[static_cast<size_t>(region_id)];
    if (!cur.active || cur.alloc_seq != initial_alloc_seq) {
        set_vmm_tls_error(kVmmErrInvalidArg, "KV region is not active");
        return -2;
    }
    if (cur.state == KvRegionState::RESIDENT) return 1;
    if (cur.state == KvRegionState::SWAP_OUT_QUEUED && cur.swap_event) {
        try {
            backend_->ensure_context();
            backend_->sync_event(cur.swap_event);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[tripool_vmm] kv_region_host_swap_view sync error: %s\n", e.what());
            set_vmm_tls_error(kVmmErrRuntime, e.what());
            return -3;
        }
    }
    if (cur.swapped_valid_bytes > 0 && !cur.swap_host_pinned) {
        set_vmm_tls_error(kVmmErrRuntime, "KV region swap host buffer is null");
        return -3;
    }
    if (out_host_ptr) *out_host_ptr = reinterpret_cast<uint64_t>(cur.swap_host_pinned);
    if (out_valid_bytes) *out_valid_bytes = cur.swapped_valid_bytes;
    return 0;
}

int TriPoolVMM::kv_flush_swaps() {
    clear_vmm_tls_error();
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    try {
        backend_->ensure_context();
        flush_swaps_locked(lock);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] kv_flush_swaps error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return -2;
    }
}

uint64_t TriPoolVMM::kv_region_va(int32_t region_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_ || region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) return 0;
    const auto& reg = kv_regions_[static_cast<size_t>(region_id)];
    return reg.active ? reg.va_base : 0;
}

size_t TriPoolVMM::kv_region_mapped_bytes(int32_t region_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_ || region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) return 0;
    const auto& reg = kv_regions_[static_cast<size_t>(region_id)];
    return (reg.active && reg.state == KvRegionState::RESIDENT) ? (reg.handles.size() * min_gran_) : 0;
}

int TriPoolVMM::kv_region_free(int32_t region_id, void* stream) {
    return kv_regions_free_batch(&region_id, 1, stream);
}

int TriPoolVMM::kv_regions_free_batch(const int32_t* region_ids, size_t count, void* stream) {
    clear_vmm_tls_error();
    struct DetachedRegion {
        int32_t rid = -1;
        uint64_t va_base = 0;
        size_t cap_bytes = 0;
        std::vector<uint64_t> handles;
        void* swap_event = nullptr;
        void* swap_host_pinned = nullptr;
        size_t swap_cap_bytes = 0;
        bool unmapped = false;
    };

    std::vector<DetachedRegion> detached;
    bool any_handles = false;
    int early_rc = 0;
    {
        std::unique_lock<std::mutex> lock(mu_);
        if (!initialized_) {
            set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
            return -1;
        }
        if (count == 0) return 0;
        if (!region_ids) {
            set_vmm_tls_error(kVmmErrInvalidArg, "kv_regions_free_batch: region_ids is null");
            return -2;
        }
        if (count == 1 && (region_ids[0] < 0 || static_cast<size_t>(region_ids[0]) >= kv_regions_.size())) {
            set_vmm_tls_error(kVmmErrInvalidArg, "Invalid kv region_id");
            return -2;
        }
        ++active_h2d_syncs_;

        detached.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const int32_t rid = region_ids[i];
            if (rid < 0 || static_cast<size_t>(rid) >= kv_regions_.size()) continue;
            auto& reg = kv_regions_[static_cast<size_t>(rid)];
            if (!reg.active) continue;
            const uint64_t initial_alloc_seq = reg.alloc_seq;
            reg.evictable = false;
            reg.evictable_stream_u64 = 0;
            if (reg.state == KvRegionState::SWAP_OUT_FINISHING) {
                cv_ready_.wait(lock, [&] {
                    if (!initialized_ || stop_streamer_) return true;
                    if (static_cast<size_t>(rid) >= kv_regions_.size()) return true;
                    const auto& r = kv_regions_[static_cast<size_t>(rid)];
                    return !r.active || r.alloc_seq != initial_alloc_seq ||
                           r.state != KvRegionState::SWAP_OUT_FINISHING;
                });
                if (!initialized_ || stop_streamer_) { early_rc = -1; break; }
                if (static_cast<size_t>(rid) >= kv_regions_.size()) continue;
                const auto& r_chk = kv_regions_[static_cast<size_t>(rid)];
                if (!r_chk.active || r_chk.alloc_seq != initial_alloc_seq) continue;
            }
            auto& cur = kv_regions_[static_cast<size_t>(rid)];
            if (cur.state == KvRegionState::SWAPPED) {
                kv_swapped_pages_ = (kv_swapped_pages_ >= cur.swapped_pages) ? (kv_swapped_pages_ - cur.swapped_pages) : 0;
                kv_swapped_bytes_current_ = (kv_swapped_bytes_current_ >= cur.swapped_valid_bytes)
                                                ? (kv_swapped_bytes_current_ - cur.swapped_valid_bytes)
                                                : 0;
            }
            // Transition state BEFORE clearing cur.session_id so session swapped_region_count decrements accurately.
            set_region_state_locked(cur, KvRegionState::RESIDENT);
            if (cur.session_id != 0) {
                if (auto sit = kv_sessions_.find(cur.session_id); sit != kv_sessions_.end()) sit->second.region_ids.erase(rid);
                cur.session_id = 0;
            }

            DetachedRegion d;
            d.rid = rid;
            d.va_base = cur.va_base;
            d.cap_bytes = cur.cap_bytes;
            d.handles = std::move(cur.handles);
            d.swap_event = cur.swap_event;
            d.swap_host_pinned = cur.swap_host_pinned;
            d.swap_cap_bytes = cur.swap_cap_bytes;
            d.unmapped = d.handles.empty();
            if (!d.handles.empty()) any_handles = true;

            cur.va_base = 0;
            cur.cap_bytes = 0;
            cur.handles.clear();
            cur.swap_event = nullptr;
            cur.swap_host_pinned = nullptr;
            cur.swap_cap_bytes = 0;
            cur.swapped_valid_bytes = 0;
            cur.swapped_pages = 0;
            cur.evictable_valid_bytes = 0;
            ++cur.generation;
            cur.active = false;
            detached.push_back(std::move(d));
        }
        if (detached.empty()) {
            if (active_h2d_syncs_ > 0) --active_h2d_syncs_;
            lock.unlock();
            cv_ready_.notify_all();
            if (early_rc != 0) set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during kv_regions_free_batch");
            return early_rc;
        }
    }

    int rc = 0;
    std::string first_err;
    auto record_err = [&](const char* msg) {
        if (rc == 0) {
            rc = -3;
            first_err = msg ? msg : "kv_regions_free_batch error";
        }
        std::fprintf(stderr, "[tripool_vmm] kv_regions_free_batch error: %s\n", msg ? msg : "unknown");
    };

    try {
        backend_->ensure_context();
    } catch (const std::exception& e) {
        record_err(e.what());
    } catch (...) {
        record_err("unknown ensure_context error");
    }
    for (auto& d : detached) {
        if (d.swap_event) {
            try {
                backend_->sync_event(d.swap_event);
            } catch (const std::exception& e) {
                record_err(e.what());
            } catch (...) {
                record_err("unknown sync_event error");
            }
        }
    }
    if (any_handles) {
        try {
            backend_->sync_stream(stream);
        } catch (const std::exception& e) {
            record_err(e.what());
        } catch (...) {
            record_err("unknown sync_stream error");
        }
    }
    for (auto& d : detached) {
        if (!d.handles.empty()) {
            try {
                backend_->unmap_range(d.va_base, d.handles.size() * min_gran_, true);
                d.unmapped = true;
            } catch (const std::exception& e) {
                record_err(e.what());
            } catch (...) {
                record_err("unknown unmap_range error");
            }
        }
        if (d.swap_event) {
            void* ev = d.swap_event;
            d.swap_event = nullptr;
            try {
                backend_->destroy_event(ev);
            } catch (const std::exception& e) {
                record_err(e.what());
            } catch (...) {
                record_err("unknown destroy_event error");
            }
        }
        if (d.va_base && d.unmapped) {
            const uint64_t va = d.va_base;
            d.va_base = 0;
            try {
                backend_->free_va(va, d.cap_bytes);
            } catch (const std::exception& e) {
                record_err(e.what());
            } catch (...) {
                record_err("unknown free_va error");
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto& d : detached) {
            if (!d.handles.empty()) {
                const size_t n = d.handles.size();
                if (d.unmapped) for (auto h : d.handles) free_fine_handles_.push_back(h);
                kv_mapped_pages_ = (kv_mapped_pages_ >= n) ? (kv_mapped_pages_ - n) : 0;
            }
            if (d.swap_host_pinned) release_host_pinned_locked(d.swap_host_pinned, d.swap_cap_bytes);
            kv_free_regions_.push_back(d.rid);
        }
        if (rc == 0 && any_handles) try_coalesce_online_locked();
        if (active_h2d_syncs_ > 0) --active_h2d_syncs_;
    }
    cv_ready_.notify_all();
    if (rc != 0) {
        set_vmm_tls_error(kVmmErrRuntime, first_err);
        return rc;
    }
    if (early_rc != 0) set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during kv_regions_free_batch");
    return early_rc;
}

// ==================== Arena 3: Opportunistic Expert Cache ====================

int TriPoolVMM::expert_register(int num_layers, size_t layer_stride_mib, void* host_pinned_base, size_t host_bytes) {
    clear_vmm_tls_error();
    if (num_layers <= 0 || layer_stride_mib == 0) {
        set_vmm_tls_error(kVmmErrInvalidArg, "expert_register: num_layers and layer_stride_mib must be > 0");
        return -1;
    }
    std::vector<size_t> uniform(static_cast<size_t>(num_layers), layer_stride_mib);
    return expert_register_variable(num_layers, uniform.data(), host_pinned_base, host_bytes);
}

int TriPoolVMM::expert_register_variable(
    int num_layers, const size_t* layer_strides_mib, void* host_pinned_base, size_t host_bytes) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    if (num_layers <= 0 || layer_strides_mib == nullptr) {
        set_vmm_tls_error(kVmmErrInvalidArg, "expert_register_variable: invalid num_layers or null layer_strides_mib");
        return -1;
    }
    try {
        backend_->ensure_context();
        std::vector<size_t> aligned_strides(static_cast<size_t>(num_layers), 0);
        size_t total_va = 0;
        size_t max_stride = 0;
        for (int l = 0; l < num_layers; ++l) {
            const size_t smib = layer_strides_mib[static_cast<size_t>(l)];
            if (smib == 0) {
                set_vmm_tls_error(kVmmErrInvalidArg, "expert_register_variable: layer stride must be > 0");
                return -1;
            }
            const size_t aligned = (((smib * (1ULL << 20)) + super_bytes_ - 1) / super_bytes_) * super_bytes_;
            aligned_strides[static_cast<size_t>(l)] = aligned;
            total_va += aligned;
            max_stride = std::max(max_stride, aligned);
        }
        ExpertBank bank;
        bank.id = static_cast<int>(experts_.size());
        bank.num_layers = num_layers;
        bank.layer_stride_bytes = max_stride;
        bank.handles_per_layer = max_stride / super_bytes_;
        bank.va_bytes = total_va;
        bank.host_pinned_base = static_cast<uint8_t*>(host_pinned_base);
        bank.host_bytes = host_bytes;
        bank.last_used_seq = ++expert_use_clock_;
        try {
            bank.va_base = backend_->reserve_va(bank.va_bytes, super_bytes_);
            bank.layers.resize(static_cast<size_t>(num_layers));
            size_t cur_off = 0;
            for (int l = 0; l < num_layers; ++l) {
                auto& lyr = bank.layers[static_cast<size_t>(l)];
                lyr.va_offset = cur_off;
                lyr.stride_bytes = aligned_strides[static_cast<size_t>(l)];
                lyr.handles_count = lyr.stride_bytes / super_bytes_;
                lyr.ready_event = backend_->create_event();
                cur_off += lyr.stride_bytes;
            }
            experts_.push_back(std::move(bank));
            return static_cast<int>(experts_.size() - 1);
        } catch (...) {
            for (auto& lyr : bank.layers) {
                if (lyr.ready_event) {
                    try { backend_->destroy_event(lyr.ready_event); } catch (...) {}
                    lyr.ready_event = nullptr;
                }
            }
            if (bank.va_base) {
                try { backend_->free_va(bank.va_base, bank.va_bytes); } catch (...) {}
                bank.va_base = 0;
            }
            throw;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] expert_register_variable error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return -2;
    }
}

uint64_t TriPoolVMM::expert_va_base(int expert_id) {
    std::lock_guard<std::mutex> lock(mu_);
    return (expert_id >= 0 && static_cast<size_t>(expert_id) < experts_.size()) ? experts_[static_cast<size_t>(expert_id)].va_base : 0;
}

uint64_t TriPoolVMM::expert_layer_va(int expert_id, int layer_idx) {
    std::lock_guard<std::mutex> lock(mu_);
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) return 0;
    const auto& b = experts_[static_cast<size_t>(expert_id)];
    return (layer_idx >= 0 && layer_idx < b.num_layers) ? (b.va_base + b.layers[static_cast<size_t>(layer_idx)].va_offset) : 0;
}

size_t TriPoolVMM::expert_layer_stride_bytes(int expert_id) {
    std::lock_guard<std::mutex> lock(mu_);
    return (expert_id >= 0 && static_cast<size_t>(expert_id) < experts_.size()) ? experts_[static_cast<size_t>(expert_id)].layer_stride_bytes : 0;
}

size_t TriPoolVMM::expert_layer_stride_bytes_at(int expert_id, int layer_idx) {
    std::lock_guard<std::mutex> lock(mu_);
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) return 0;
    const auto& b = experts_[static_cast<size_t>(expert_id)];
    return (layer_idx >= 0 && layer_idx < b.num_layers) ? b.layers[static_cast<size_t>(layer_idx)].stride_bytes : 0;
}

int TriPoolVMM::expert_set_pinned(int expert_id, int pinned) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid expert_id");
        return -1;
    }
    auto& bank = experts_[static_cast<size_t>(expert_id)];
    bank.pinned = (pinned != 0);
    if (bank.pinned) bank.last_used_seq = ++expert_use_clock_;
    return 0;
}

int TriPoolVMM::expert_set_host_mirror(int expert_id, void* host_pinned_base, size_t host_bytes) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid expert_id");
        return -1;
    }
    auto& bank = experts_[static_cast<size_t>(expert_id)];
    bank.host_pinned_base = static_cast<uint8_t*>(host_pinned_base);
    bank.host_bytes = host_bytes;
    return 0;
}

int TriPoolVMM::expert_set_layer_used_bytes(int expert_id, int layer_idx, size_t used_bytes) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid expert_id");
        return -1;
    }
    auto& bank = experts_[static_cast<size_t>(expert_id)];
    if (layer_idx < 0 || layer_idx >= bank.num_layers) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid layer_idx");
        return -2;
    }
    auto& lyr = bank.layers[static_cast<size_t>(layer_idx)];
    if (used_bytes > lyr.stride_bytes) {
        set_vmm_tls_error(kVmmErrInvalidArg, "used_bytes exceeds layer stride_bytes");
        return -3;
    }
    lyr.used_bytes = used_bytes;
    return 0;
}

int TriPoolVMM::expert_load_layers_sync(int expert_id, int start_layer, int end_layer_exclusive) {
    clear_vmm_tls_error();
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid expert_id");
        return -1;
    }
    experts_[static_cast<size_t>(expert_id)].last_used_seq = ++expert_use_clock_;
    transient_experts_synced_ = false;
    transient_synced_stream_ = nullptr;
    start_layer = std::max(0, start_layer);
    end_layer_exclusive = std::min(experts_[static_cast<size_t>(expert_id)].num_layers, end_layer_exclusive);
    try {
        backend_->ensure_context();
        experts_[static_cast<size_t>(expert_id)].clear_error();
        cv_ready_.wait(lock, [&] {
            if (!initialized_ || stop_streamer_ || streamer_error_) return true;
            if (static_cast<size_t>(expert_id) >= experts_.size()) return true;
            const auto& b = experts_[static_cast<size_t>(expert_id)];
            const int hi = std::min(end_layer_exclusive, b.num_layers);
            for (int i = start_layer; i < hi; ++i) {
                const auto st = b.layers[static_cast<size_t>(i)].state;
                if (st == LayerState::QUEUED || st == LayerState::STREAMING) return false;
            }
            return true;
        });
        if (!initialized_ || stop_streamer_ || streamer_error_ || !backend_ ||
            static_cast<size_t>(expert_id) >= experts_.size()) {
            set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down or streamer error during expert_load_layers_sync");
            return -2;
        }
        {
            auto& bank_clr = experts_[static_cast<size_t>(expert_id)];
            for (int i = start_layer; i < end_layer_exclusive; ++i) bank_clr.layers[static_cast<size_t>(i)].clear_error();
        }

        bool any_loaded = false;
        for (int l = start_layer; l < end_layer_exclusive;) {
            if (!initialized_ || stop_streamer_ || !backend_ || static_cast<size_t>(expert_id) >= experts_.size()) {
                set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during expert_load_layers_sync");
                return -2;
            }
            auto& bank_cur = experts_[static_cast<size_t>(expert_id)];
            while (l < end_layer_exclusive && bank_cur.layers[static_cast<size_t>(l)].state != LayerState::EVICTED) ++l;
            const int run_start = l;
            while (l < end_layer_exclusive && bank_cur.layers[static_cast<size_t>(l)].state == LayerState::EVICTED) ++l;
            if (l > run_start) {
                // Claim layers as STREAMING before map_and_submit_contiguous_locked may unlock mu_,
                // preventing concurrent prefetch/streamer races on the same range.
                for (int k = run_start; k < l; ++k) {
                    bank_cur.layers[static_cast<size_t>(k)].state = LayerState::STREAMING;
                }
                try {
                    map_and_submit_contiguous_locked(expert_id, run_start, l, &lock);
                } catch (...) {
                    if (initialized_ && static_cast<size_t>(expert_id) < experts_.size()) {
                        auto& bank_rb = experts_[static_cast<size_t>(expert_id)];
                        for (int k = run_start; k < l; ++k) {
                            auto& lyr = bank_rb.layers[static_cast<size_t>(k)];
                            if (lyr.state == LayerState::STREAMING) lyr.state = LayerState::EVICTED;
                        }
                    }
                    cv_ready_.notify_all();
                    throw;
                }
                cv_ready_.notify_all();
                any_loaded = true;
            }
        }
        if (!initialized_ || stop_streamer_ || !backend_ || static_cast<size_t>(expert_id) >= experts_.size()) {
            set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during expert_load_layers_sync");
            return -2;
        }
        const auto tw_sync0 = std::chrono::steady_clock::now();
        backend_->sync_stream(h2d_stream_);
        auto& bank_done = experts_[static_cast<size_t>(expert_id)];
        if (any_loaded && bank_done.host_pinned_base != nullptr) {
            const auto sync_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - tw_sync0).count();
            if (sync_us > 0) sc_.expert_wait_us += static_cast<uint64_t>(sync_us);
        }
        for (int i = start_layer; i < end_layer_exclusive; ++i) {
            bank_done.layers[static_cast<size_t>(i)].needs_stream_wait = false;
        }
        return 0;
    } catch (const VmmOutOfMemoryError&) {
        throw;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] expert_load_layers_sync error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return -2;
    }
}

int TriPoolVMM::expert_prefetch_async(int expert_id, int start_layer, int end_layer_exclusive) {
    clear_vmm_tls_error();
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid expert_id");
        return -1;
    }
    auto& bank = experts_[static_cast<size_t>(expert_id)];
    bank.last_used_seq = ++expert_use_clock_;
    transient_experts_synced_ = false;
    transient_synced_stream_ = nullptr;
    start_layer = std::max(0, start_layer);
    end_layer_exclusive = std::min(bank.num_layers, end_layer_exclusive);
    bank.clear_error();

    int queued = 0;
    for (int l = start_layer; l < end_layer_exclusive; ++l) {
        auto& lyr = bank.layers[static_cast<size_t>(l)];
        if (lyr.state == LayerState::EVICTED) {
            lyr.clear_error();
            lyr.state = LayerState::QUEUED;
            prefetch_queue_.push_back(PrefetchJob{expert_id, l});
            ++queued;
        }
    }
    if (queued > 0) cv_req_.notify_all();
    return queued;
}

int TriPoolVMM::expert_wait_layer(int expert_id, int layer_idx, void* compute_stream) {
    clear_vmm_tls_error();
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid expert_id");
        return -1;
    }
    if (layer_idx < 0 || layer_idx >= experts_[static_cast<size_t>(expert_id)].num_layers) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid layer_idx");
        return -2;
    }
    experts_[static_cast<size_t>(expert_id)].last_used_seq = ++expert_use_clock_;
    ++sc_.expert_wait_calls;

    last_compute_stream_ = compute_stream;
    transient_experts_synced_ = false;
    transient_synced_stream_ = nullptr;
    {
        auto& lyr_pre = experts_[static_cast<size_t>(expert_id)].layers[static_cast<size_t>(layer_idx)];
        if (lyr_pre.state == LayerState::RESIDENT && !lyr_pre.needs_stream_wait) return 0;
        if (lyr_pre.state == LayerState::EVICTED) {
            lyr_pre.clear_error();
            lyr_pre.state = LayerState::QUEUED;
            prefetch_queue_.push_front(PrefetchJob{expert_id, layer_idx});
            cv_req_.notify_all();
        }
    }
    if (experts_[static_cast<size_t>(expert_id)].layers[static_cast<size_t>(layer_idx)].state != LayerState::RESIDENT) {
        ++sc_.expert_wait_stalls;
        const auto tw0 = std::chrono::steady_clock::now();
        cv_ready_.wait(lock, [&] {
            if (!initialized_ || stop_streamer_ || streamer_error_) return true;
            if (static_cast<size_t>(expert_id) >= experts_.size()) return true;
            const auto& b = experts_[static_cast<size_t>(expert_id)];
            if (layer_idx < 0 || layer_idx >= b.num_layers) return true;
            const auto& l = b.layers[static_cast<size_t>(layer_idx)];
            return l.state == LayerState::RESIDENT || l.state == LayerState::EVICTED || l.failed;
        });
        const auto wait_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - tw0).count();
        if (wait_us > 0) sc_.expert_wait_us += static_cast<uint64_t>(wait_us);
        if (!initialized_ || stop_streamer_ || !backend_ || static_cast<size_t>(expert_id) >= experts_.size()) {
            set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during expert_wait_layer");
            return -3;
        }
        auto& bank_after = experts_[static_cast<size_t>(expert_id)];
        if (layer_idx < 0 || layer_idx >= bank_after.num_layers) {
            set_vmm_tls_error(kVmmErrInvalidArg, "Invalid layer_idx");
            return -2;
        }
        auto& lyr_after = bank_after.layers[static_cast<size_t>(layer_idx)];
        if (lyr_after.failed) {
            const bool is_oom = lyr_after.failed_oom;
            const std::string msg = lyr_after.failed_msg;
            lyr_after.clear_error();
            if (std::none_of(bank_after.layers.begin(), bank_after.layers.end(), [](const auto& o) { return o.failed; })) {
                bank_after.clear_error();
            }
            if (is_oom) throw VmmOutOfMemoryError(msg);
            set_vmm_tls_error(kVmmErrRuntime, msg);
            return -3;
        }
        if (lyr_after.state != LayerState::RESIDENT) {
            set_vmm_tls_error(kVmmErrRuntime, "Expert layer not resident after wait");
            return -3;
        }
    }
    if (!initialized_ || !backend_ || static_cast<size_t>(expert_id) >= experts_.size()) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during expert_wait_layer");
        return -3;
    }
    auto& lyr_final = experts_[static_cast<size_t>(expert_id)].layers[static_cast<size_t>(layer_idx)];
    if (lyr_final.needs_stream_wait) {
        try {
            backend_->ensure_context();
            backend_->stream_wait_event(compute_stream, lyr_final.ready_event);
            lyr_final.needs_stream_wait = false;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[tripool_vmm] expert_wait_layer error: %s\n", e.what());
            set_vmm_tls_error(kVmmErrRuntime, e.what());
            return -4;
        }
    }
    return 0;
}

int TriPoolVMM::expert_sync_h2d(int expert_id) {
    clear_vmm_tls_error();
    const auto tw0 = std::chrono::steady_clock::now();
    bool waited_streamer = false;
    void* ev = nullptr;
    {
        std::unique_lock<std::mutex> lock(mu_);
        if (!initialized_) {
            set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
            return -1;
        }
        if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
            set_vmm_tls_error(kVmmErrInvalidArg, "Invalid expert_id");
            return -1;
        }
        auto has_pending = [&]() {
            if (!initialized_ || static_cast<size_t>(expert_id) >= experts_.size()) return false;
            const auto& b = experts_[static_cast<size_t>(expert_id)];
            return std::any_of(b.layers.begin(), b.layers.end(), [](const auto& lyr) {
                return lyr.state == LayerState::QUEUED || lyr.state == LayerState::STREAMING;
            });
        };
        if (has_pending()) {
            waited_streamer = true;
            cv_ready_.wait(lock, [&] {
                return !initialized_ || stop_streamer_ || streamer_error_ || !has_pending();
            });
        }
        if (!initialized_ || stop_streamer_ || streamer_error_ || !backend_ ||
            static_cast<size_t>(expert_id) >= experts_.size()) {
            set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down or streamer error during expert_sync_h2d");
            return -2;
        }
        auto& bank = experts_[static_cast<size_t>(expert_id)];
        if (bank.last_async_error) {
            const bool is_oom = bank.last_async_error_oom;
            const std::string msg = bank.last_async_error_msg;
            bank.clear_error();
            for (auto& lyr : bank.layers) lyr.clear_error();
            if (is_oom) throw VmmOutOfMemoryError(msg);
            set_vmm_tls_error(kVmmErrRuntime, msg);
            return -2;
        }
        ev = bank.last_h2d_event;
        if (!ev) {
            if (waited_streamer) {
                const auto wait_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - tw0).count();
                if (wait_us > 0) sc_.expert_wait_us += static_cast<uint64_t>(wait_us);
            }
            return 0;
        }
        ++active_h2d_syncs_;
    }
    int rc = 0;
    std::string sync_err;
    try {
        backend_->ensure_context();
        if (!backend_->sync_event_noexcept(ev)) {
            rc = -3;
            sync_err = "expert_sync_h2d: sync_event failed";
        }
    } catch (const std::exception& e) {
        rc = -3;
        sync_err = e.what();
    } catch (...) {
        rc = -3;
        sync_err = "expert_sync_h2d: unknown sync error";
    }
    const auto total_wait_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - tw0).count();
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (total_wait_us > 0) sc_.expert_wait_us += static_cast<uint64_t>(total_wait_us);
        if (rc == 0 && expert_id >= 0 && static_cast<size_t>(expert_id) < experts_.size()) {
            auto& bank = experts_[static_cast<size_t>(expert_id)];
            const bool any_inflight = std::any_of(bank.layers.begin(), bank.layers.end(), [](const auto& lyr) {
                return lyr.state == LayerState::QUEUED || lyr.state == LayerState::STREAMING;
            });
            if (!any_inflight && bank.last_h2d_event == ev) {
                bank.last_h2d_event = nullptr;
            }
        }
        if (active_h2d_syncs_ > 0) --active_h2d_syncs_;
        cv_ready_.notify_all();
    }
    if (rc != 0) set_vmm_tls_error(kVmmErrRuntime, sync_err);
    return rc;
}

size_t TriPoolVMM::coalesce_fine_to_super(size_t max_super) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) return 0;
    try {
        backend_->ensure_context();
        return try_coalesce_fine_to_super_locked(max_super == 0 ? SIZE_MAX : max_super);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] coalesce_fine_to_super error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return 0;
    }
}

uint64_t TriPoolVMM::fine_to_super_coalesces() {
    std::lock_guard<std::mutex> lock(mu_);
    return sc_.fine_to_super_coalesces;
}

size_t TriPoolVMM::release_free_overflow_to_driver(size_t target_bytes) {
    clear_vmm_tls_error();
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_ || !cfg_.allow_overflow || target_bytes == 0) return 0;
    size_t expert_needed_super = 0;
    for (const auto& bank : experts_) {
        for (const auto& lyr : bank.layers) expert_needed_super += lyr.handles_count;
    }
    const size_t min_super_floor = std::max(init_super_handles_, expert_needed_super);
    const uint64_t cur_pool_b = super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
    const uint64_t init_pool_b = static_cast<uint64_t>(min_super_floor) * super_bytes_ +
                                 static_cast<uint64_t>(base_fine_pages_) * min_gran_;
    if (cur_pool_b <= init_pool_b) return 0;

    size_t excess_b = static_cast<size_t>(cur_pool_b - init_pool_b);
    size_t released = 0;
    try {
        backend_->ensure_context();
        auto drain_pool = [&](std::vector<uint64_t>& free_vec, uint64_t& total_cnt, size_t floor_cnt, size_t unit_b) {
            while (released < target_bytes && excess_b >= unit_b && !free_vec.empty() && total_cnt > floor_cnt) {
                const uint64_t h = free_vec.back();
                free_vec.pop_back();
                backend_->release_phys_handle(h, unit_b);
                if (total_cnt > 0) --total_cnt;
                released += unit_b;
                excess_b -= unit_b;
            }
        };
        drain_pool(free_fine_handles_, fine_pool_total_, base_fine_pages_, min_gran_);
        drain_pool(free_super_handles_, super_pool_total_, min_super_floor, super_bytes_);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] release_free_overflow_to_driver error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
    }
    return released;
}

int TriPoolVMM::expert_evict_layer(int expert_id, int layer_idx, void* stream) {
    clear_vmm_tls_error();
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_) {
            set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
            return -1;
        }
        if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
            set_vmm_tls_error(kVmmErrInvalidArg, "Invalid expert_id");
            return -1;
        }
        if (layer_idx < 0 || layer_idx >= experts_[static_cast<size_t>(expert_id)].num_layers) {
            set_vmm_tls_error(kVmmErrInvalidArg, "Invalid layer_idx");
            return -2;
        }
    }
    const int rc = expert_evict_range(expert_id, layer_idx, layer_idx + 1, stream);
    return (rc < 0) ? -3 : rc;
}

int TriPoolVMM::expert_evict_range(int expert_id, int start_layer, int end_layer_exclusive, void* stream) {
    clear_vmm_tls_error();
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPoolVMM is not initialized");
        return -1;
    }
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
        set_vmm_tls_error(kVmmErrInvalidArg, "Invalid expert_id");
        return -1;
    }
    start_layer = std::max(0, start_layer);
    end_layer_exclusive = std::min(experts_[static_cast<size_t>(expert_id)].num_layers, end_layer_exclusive);

    bool cancelled_any = false;
    {
        auto& bank = experts_[static_cast<size_t>(expert_id)];
        prefetch_queue_.erase(
            std::remove_if(prefetch_queue_.begin(), prefetch_queue_.end(), [&](const PrefetchJob& j) {
                if (j.expert_id == expert_id && j.layer_idx >= start_layer && j.layer_idx < end_layer_exclusive) {
                    if (bank.layers[static_cast<size_t>(j.layer_idx)].state == LayerState::QUEUED) {
                        bank.layers[static_cast<size_t>(j.layer_idx)].state = LayerState::EVICTED;
                        cancelled_any = true;
                    }
                    return true;
                }
                return false;
            }),
            prefetch_queue_.end());
    }
    if (cancelled_any) cv_ready_.notify_all();
    cv_ready_.wait(lock, [&] {
        if (!initialized_ || stop_streamer_) return true;
        if (static_cast<size_t>(expert_id) >= experts_.size()) return true;
        const auto& b = experts_[static_cast<size_t>(expert_id)];
        const int hi = std::min(end_layer_exclusive, b.num_layers);
        for (int l = start_layer; l < hi; ++l) {
            if (b.layers[static_cast<size_t>(l)].state == LayerState::STREAMING) return false;
        }
        return true;
    });
    if (!initialized_ || stop_streamer_ || !backend_ || static_cast<size_t>(expert_id) >= experts_.size()) {
        set_vmm_tls_error(kVmmErrRuntime, "TriPool shutting down during expert_evict_range");
        return -1;
    }

    auto& bank = experts_[static_cast<size_t>(expert_id)];
    end_layer_exclusive = std::min(end_layer_exclusive, bank.num_layers);
    try {
        backend_->ensure_context();
        backend_->sync_stream(h2d_stream_);
        backend_->sync_stream(stream);
        if (last_compute_stream_ && last_compute_stream_ != stream) backend_->sync_stream(last_compute_stream_);
        int evicted = 0;
        int l = end_layer_exclusive - 1;
        while (l >= start_layer) {
            while (l >= start_layer &&
                   (bank.layers[static_cast<size_t>(l)].state != LayerState::RESIDENT ||
                    bank.layers[static_cast<size_t>(l)].slots.empty())) {
                --l;
            }
            if (l < start_layer) break;
            const int run_hi = l;
            while (l >= start_layer &&
                   bank.layers[static_cast<size_t>(l)].state == LayerState::RESIDENT &&
                   !bank.layers[static_cast<size_t>(l)].slots.empty()) {
                --l;
            }
            const int run_lo = l + 1;
            if (evict_contiguous_layer_run_locked(bank, run_lo, run_hi, false, false) > 0) {
                evicted += (run_hi - run_lo + 1);
            }
        }
        return evicted;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tripool_vmm] expert_evict_range error: %s\n", e.what());
        set_vmm_tls_error(kVmmErrRuntime, e.what());
        return -2;
    }
}

int TriPoolVMM::expert_is_resident(int expert_id, int layer_idx) {
    std::lock_guard<std::mutex> lock(mu_);
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) return 0;
    const auto& b = experts_[static_cast<size_t>(expert_id)];
    return (layer_idx >= 0 && layer_idx < b.num_layers && b.layers[static_cast<size_t>(layer_idx)].state == LayerState::RESIDENT) ? 1 : 0;
}

int TriPoolVMM::expert_resident_count(int expert_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) return 0;
    int cnt = 0;
    for (const auto& lyr : experts_[static_cast<size_t>(expert_id)].layers) {
        if (lyr.state == LayerState::RESIDENT) ++cnt;
    }
    return cnt;
}

size_t TriPoolVMM::ensure_expert_headroom(
    int expert_id, size_t needed_bytes, const uint64_t* exclude_session_ids, size_t num_excludes, void* stream) {
    std::unique_lock<std::mutex> lock(mu_);
    if (!initialized_ || needed_bytes == 0) return 0;
    if (expert_id >= 0 && static_cast<size_t>(expert_id) >= experts_.size()) return 0;

    const uint64_t aligned_needed =
        ((static_cast<uint64_t>(needed_bytes) + super_bytes_ - 1) / super_bytes_) * super_bytes_;

    auto compute_avail = [&](uint64_t& out_avail_now, uint64_t& out_inflight, uint64_t& out_rem_fine_b) {
        const KvBudgetSnapshot snap = compute_kv_budget_locked(/*for_dit=*/true);
        uint64_t other_unpinned = 0;
        for (const auto& bank : experts_) {
            if (bank.pinned || bank.id == expert_id) continue;
            for (const auto& lyr : bank.layers) {
                if (lyr.state == LayerState::RESIDENT && !lyr.slots.empty()) other_unpinned += lyr.stride_bytes;
            }
        }
        uint64_t growth = 0;
        if (cfg_.allow_overflow) {
            const uint64_t drv_free = backend_->driver_free_overflow_bytes();
            if (cfg_.max_pool_bytes > 0) {
                const uint64_t cap_rem = (cfg_.max_pool_bytes > snap.pool_total_bytes) ? (cfg_.max_pool_bytes - snap.pool_total_bytes) : 0;
                growth = backend_->is_simulated() ? cap_rem : std::min(cap_rem, drv_free);
            } else {
                growth = drv_free;
            }
            growth = (growth / super_bytes_) * super_bytes_;
        }
        // Only full super-handles or complete `sub_pages_` fine bundles can back an expert super-slot;
        // counting stranded `< sub_pages_` fine pages can leave the final missing layer 1 slot short.
        const uint64_t usable_free_slots =
            static_cast<uint64_t>(free_super_handles_.size()) +
            static_cast<uint64_t>(free_fine_handles_.size() / sub_pages_);
        out_rem_fine_b = static_cast<uint64_t>(free_fine_handles_.size() % sub_pages_) * min_gran_;
        out_avail_now = usable_free_slots * super_bytes_ + other_unpinned + growth;
        out_inflight = snap.inflight_swap_bytes;
    };

    size_t total_reclaimed = 0;
    if (const size_t wm = compute_watermark_reclaim_target_locked(true, 0); wm > 0) {
        total_reclaimed += reclaim_thinking_kv_locked(wm, false, exclude_session_ids, num_excludes, stream, lock);
    }
    uint64_t avail_now = 0, inflight_swap = 0, rem_fine_b = 0;
    compute_avail(avail_now, inflight_swap, rem_fine_b);
    if (avail_now < aligned_needed && (inflight_swap > 0 || has_finishing_swap_locked())) {
        backend_->ensure_context();
        flush_swaps_locked(lock);
        compute_avail(avail_now, inflight_swap, rem_fine_b);
    }
    if (avail_now < aligned_needed) {
        const uint64_t slot_deficit_b = aligned_needed - avail_now;
        const uint64_t fine_reclaim_b = (slot_deficit_b > rem_fine_b) ? (slot_deficit_b - rem_fine_b) : min_gran_;
        total_reclaimed += reclaim_thinking_kv_locked(
            static_cast<size_t>(fine_reclaim_b), true, exclude_session_ids, num_excludes, stream, lock);
        compute_avail(avail_now, inflight_swap, rem_fine_b);
    }
    if (avail_now < aligned_needed && (inflight_swap > 0 || has_finishing_swap_locked())) {
        backend_->ensure_context();
        flush_swaps_locked(lock);
    }
    try_coalesce_online_locked();
    return total_reclaimed;
}

void TriPoolVMM::get_stats(UnifiedVmmStatsPod* out) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->min_granularity_bytes = min_gran_;
    out->super_handle_bytes = super_bytes_;
    out->super_pool_total_handles = super_pool_total_;
    out->super_pool_free_handles = free_super_handles_.size();
    out->fine_pool_total_pages = fine_pool_total_;
    out->fine_pool_free_pages = free_fine_handles_.size();
    out->kv_mapped_pages_current = kv_mapped_pages_;
    out->kv_mapped_pages_peak = sc_.kv_mapped_pages_peak;
    out->super_to_fine_carves = sc_.super_to_fine_carves;
    out->transient_mapped_handles_current = transient_mapped_slots_.size();
    out->transient_mapped_handles_peak = sc_.transient_mapped_handles_peak;
    out->transient_live_allocs = transient_live_allocs_.size();
    out->transient_alloc_calls = sc_.transient_alloc_calls;
    out->transient_free_calls = sc_.transient_free_calls;
    out->transient_scope_flushes = sc_.transient_scope_flushes;
    out->expert_mapped_handles_current = expert_mapped_handles_;
    out->expert_resident_layers_total = expert_resident_layers_;
    out->expert_prefetch_layers_completed = sc_.expert_prefetch_layers_completed;
    out->expert_wait_calls = sc_.expert_wait_calls;
    out->expert_wait_stalls = sc_.expert_wait_stalls;
    out->expert_manual_evictions = sc_.expert_manual_evictions;
    out->expert_auto_evictions_for_transient = sc_.expert_auto_evictions_for_transient;
    out->expert_auto_evictions_for_kv = sc_.expert_auto_evictions_for_kv;
    out->expert_h2d_bytes_total = sc_.expert_h2d_bytes_total;
    out->overflow_creates = sc_.overflow_creates;
    out->transient_map_us = sc_.transient_map_us;
    out->transient_unmap_us = sc_.transient_unmap_us;
    out->expert_map_us = sc_.expert_map_us;
    out->expert_unmap_us = sc_.expert_unmap_us;
    out->expert_h2d_submit_us = sc_.expert_h2d_submit_us;
    out->fine_to_super_bundles = sc_.fine_to_super_bundles;
    out->transient_fine_bundles_current = transient_fine_bundles_current_;
    out->expert_fine_bundles_current = expert_fine_bundles_current_;

    const KvBudgetSnapshot snap_ar = compute_kv_budget_locked(false);
    const KvBudgetSnapshot snap_dit = compute_kv_budget_locked(true);
    const uint64_t extra = (initialized_ && cfg_.allow_overflow) ? backend_->driver_free_overflow_bytes() : 0ULL;
    out->pool_total_bytes = snap_ar.pool_total_bytes;
    out->pool_free_bytes = snap_ar.pool_free_bytes;
    out->expert_unpinned_bytes = snap_ar.expert_unpinned_bytes;
    out->kv_free_bytes = clamp_by_max_pool_locked(snap_ar.kv_free_bytes + extra, snap_ar);
    out->kv_dit_headroom_bytes = clamp_by_max_pool_locked(snap_dit.kv_dit_headroom_bytes + extra, snap_dit);

    out->kv_swapped_pages_current = kv_swapped_pages_;
    out->kv_swapped_bytes_current = kv_swapped_bytes_current_;
    out->kv_swap_outs_total = sc_.kv_swap_outs_total;
    out->kv_swap_ins_total = sc_.kv_swap_ins_total;
    out->kv_swap_d2h_bytes_total = sc_.kv_swap_d2h_bytes_total;
    out->kv_swap_h2d_bytes_total = sc_.kv_swap_h2d_bytes_total;
    out->kv_host_pinned_pool_bytes = kv_host_pinned_pool_bytes_;
    out->kv_swap_in_sessions_total = sc_.kv_swap_in_sessions_total;
    out->kv_swap_in_us_total = sc_.kv_swap_in_us_total;
    if (!kv_swap_in_us_samples_.empty()) {
        std::vector<double> sorted_s(kv_swap_in_us_samples_.begin(), kv_swap_in_us_samples_.end());
        std::sort(sorted_s.begin(), sorted_s.end());
        const double idx = static_cast<double>(sorted_s.size() - 1) * 0.95;
        const size_t lo = static_cast<size_t>(idx);
        const size_t hi = std::min(sorted_s.size() - 1, lo + 1);
        const double frac = idx - static_cast<double>(lo);
        out->kv_swap_in_p95_us = sorted_s[lo] * (1.0 - frac) + sorted_s[hi] * frac;
    } else {
        out->kv_swap_in_p95_us = 0.0;
    }
    out->expert_wait_us = sc_.expert_wait_us;
}

void TriPoolVMM::reset_suite_stats() {
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) return;
    sc_ = SuiteCounters{};
    kv_swap_in_us_samples_.clear();
    sc_.kv_mapped_pages_peak = kv_mapped_pages_;
    sc_.transient_mapped_handles_peak = static_cast<uint64_t>(transient_mapped_slots_.size());
}

// ==================== Internal Helpers ====================

void TriPoolVMM::trim_idle_host_pinned_locked(size_t max_idle_bytes) {
    while (free_host_pinned_bytes_ > max_idle_bytes && !free_host_blocks_.empty()) {
        auto it = std::prev(free_host_blocks_.end());
        const size_t blk_cap = it->first;
        if (it->second.empty()) { free_host_blocks_.erase(it); continue; }
        void* p = it->second.back();
        it->second.pop_back();
        if (it->second.empty()) free_host_blocks_.erase(it);
        if (p) backend_->free_host_pinned(p);
        free_host_pinned_bytes_ = (free_host_pinned_bytes_ >= blk_cap) ? (free_host_pinned_bytes_ - blk_cap) : 0;
        kv_host_pinned_pool_bytes_ = (kv_host_pinned_pool_bytes_ >= blk_cap) ? (kv_host_pinned_pool_bytes_ - blk_cap) : 0;
    }
}

void* TriPoolVMM::acquire_host_pinned_locked(size_t min_bytes, size_t& out_cap) {
    const size_t cap = ((std::max<size_t>(min_bytes, 1) + min_gran_ - 1) / min_gran_) * min_gran_;
    auto it = free_host_blocks_.lower_bound(cap);
    if (it != free_host_blocks_.end() && !it->second.empty() && it->first <= cap * 2) {
        void* p = it->second.back();
        it->second.pop_back();
        out_cap = it->first;
        free_host_pinned_bytes_ = (free_host_pinned_bytes_ >= out_cap) ? (free_host_pinned_bytes_ - out_cap) : 0;
        if (it->second.empty()) free_host_blocks_.erase(it);
        return p;
    }
    if (free_host_pinned_bytes_ + cap > kMaxIdleHostPinnedBytes) {
        trim_idle_host_pinned_locked((kMaxIdleHostPinnedBytes > cap) ? (kMaxIdleHostPinnedBytes - cap) : 0);
    }
    void* p = backend_->alloc_host_pinned(cap);
    kv_host_pinned_pool_bytes_ += cap;
    out_cap = cap;
    return p;
}

void TriPoolVMM::release_host_pinned_locked(void* p, size_t cap) {
    if (!p || cap == 0) return;
    free_host_blocks_[cap].push_back(p);
    free_host_pinned_bytes_ += cap;
    trim_idle_host_pinned_locked(kMaxIdleHostPinnedBytes);
}

size_t TriPoolVMM::total_evictable_thinking_pages_locked(int32_t exclude_region_id) const {
    size_t total = 0;
    for (size_t idx = 0; idx < kv_regions_.size(); ++idx) {
        if (static_cast<int32_t>(idx) == exclude_region_id) continue;
        const auto& reg = kv_regions_[idx];
        if (!reg.active || !reg.evictable || reg.state != KvRegionState::RESIDENT) continue;
        if (reg.session_id != 0) {
            auto sit = kv_sessions_.find(reg.session_id);
            if (sit != kv_sessions_.end() && sit->second.pinned_active) continue;
        }
        total += reg.handles.size();
    }
    return total;
}

bool TriPoolVMM::evict_one_thinking_kv_region_locked(
    void* caller_stream, int32_t exclude_region_id, bool allow_online_coalesce) {
    int32_t victim_id = -1;
    uint64_t best_seq = UINT64_MAX;
    for (size_t idx = 0; idx < kv_regions_.size(); ++idx) {
        if (static_cast<int32_t>(idx) == exclude_region_id) continue;
        const auto& reg = kv_regions_[idx];
        if (!reg.active || !reg.evictable || reg.state != KvRegionState::RESIDENT || reg.handles.empty()) continue;
        if (reg.session_id != 0) {
            auto sit = kv_sessions_.find(reg.session_id);
            if (sit != kv_sessions_.end() && sit->second.pinned_active) continue;
        }
        if (reg.evictable_seq < best_seq) {
            best_seq = reg.evictable_seq;
            victim_id = static_cast<int32_t>(idx);
        }
    }
    if (victim_id < 0) return false;

    auto& reg = kv_regions_[static_cast<size_t>(victim_id)];
    const size_t n_pages = reg.handles.size();
    const size_t copy_bytes = std::min(reg.evictable_valid_bytes, n_pages * min_gran_);
    void* reg_stream = reinterpret_cast<void*>(reg.evictable_stream_u64);
    if (copy_bytes > 0) {
        prepare_swap_host_buffer_locked(reg, copy_bytes);
        backend_->record_event(compute_bridge_event_, reg_stream);
        backend_->stream_wait_event(swap_stream_, compute_bridge_event_);
        if (caller_stream != reg_stream) {
            backend_->record_event(compute_bridge_event_, caller_stream);
            backend_->stream_wait_event(swap_stream_, compute_bridge_event_);
        }
        backend_->memcpy_d2h_async(reg.swap_host_pinned, reg.va_base, copy_bytes, swap_stream_);
        backend_->record_event(reg.swap_event, swap_stream_);
        backend_->sync_event(reg.swap_event);
    } else {
        backend_->sync_stream(reg_stream);
        if (caller_stream != reg_stream) backend_->sync_stream(caller_stream);
        if (reg.swap_event) backend_->sync_event(reg.swap_event);
    }
    finalize_region_swap_out_locked(reg, n_pages, copy_bytes, allow_online_coalesce);
    return true;
}

bool TriPoolVMM::has_finishing_swap_locked() const {
    return std::any_of(kv_regions_.begin(), kv_regions_.end(), [](const auto& r) {
        return r.active && r.state == KvRegionState::SWAP_OUT_FINISHING;
    });
}

bool TriPoolVMM::drain_one_queued_swap_out_locked(bool allow_online_coalesce) {
    for (auto& reg : kv_regions_) {
        if (!reg.active || reg.state != KvRegionState::SWAP_OUT_QUEUED) continue;
        if (reg.swap_event) backend_->sync_event(reg.swap_event);
        finalize_region_swap_out_locked(reg, reg.swapped_pages, reg.swapped_valid_bytes, allow_online_coalesce);
        return true;
    }
    return false;
}

void TriPoolVMM::cancel_queued_swap_out_locked(KvRegion& reg, void* target_stream) {
    if (reg.swap_event) {
        if (target_stream) backend_->stream_wait_event(target_stream, reg.swap_event);
        else backend_->sync_event(reg.swap_event);
    }
    set_region_state_locked(reg, KvRegionState::RESIDENT);
    ++reg.generation;
}

void TriPoolVMM::swap_in_region_locked(
    int32_t region_id,
    void* target_stream,
    std::unique_lock<std::mutex>* opt_lock,
    bool defer_event_sync,
    bool* out_submitted_h2d) {
    if (out_submitted_h2d) *out_submitted_h2d = false;
    if (!initialized_ || stop_streamer_ || !backend_) return;
    if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) return;
    auto& initial_reg = kv_regions_[static_cast<size_t>(region_id)];
    if (!initial_reg.active || initial_reg.state != KvRegionState::SWAPPED) return;
    const uint64_t expected_gen = initial_reg.generation;
    const uint64_t expected_alloc_seq = initial_reg.alloc_seq;
    const size_t pages = initial_reg.swapped_pages;
    const size_t valid_bytes = initial_reg.swapped_valid_bytes;
    if (pages == 0) {
        set_region_state_locked(initial_reg, KvRegionState::RESIDENT);
        ++initial_reg.generation;
        return;
    }
    std::vector<uint64_t> staged;
    staged.reserve(pages);
    size_t mapped_now = 0;
    bool h2d_submitted = false;
    uint64_t mapped_va = 0;
    try {
        for (size_t i = 0; i < pages; ++i) staged.push_back(pop_fine_handle_locked(target_stream, opt_lock, region_id));
        if (!initialized_ || stop_streamer_ || !backend_ || static_cast<size_t>(region_id) >= kv_regions_.size()) {
            for (auto fh : staged) free_fine_handles_.push_back(fh);
            return;
        }
        auto& reg = kv_regions_[static_cast<size_t>(region_id)];
        if (!reg.active || reg.alloc_seq != expected_alloc_seq ||
            reg.generation != expected_gen || reg.state != KvRegionState::SWAPPED ||
            !reg.handles.empty()) {
            for (auto fh : staged) free_fine_handles_.push_back(fh);
            return;
        }
        mapped_va = reg.va_base;
        for (size_t i = 0; i < pages; ++i) {
            backend_->map_range(mapped_va + i * min_gran_, min_gran_, staged[i], true);
            ++mapped_now;
        }
        backend_->set_access_rw(mapped_va, pages * min_gran_, true);

        if (valid_bytes > 0 && reg.swap_host_pinned) {
            backend_->memcpy_h2d_async(mapped_va, reg.swap_host_pinned, valid_bytes, swap_stream_);
            h2d_submitted = true;
            if (!defer_event_sync) {
                if (!reg.swap_event) reg.swap_event = backend_->create_event();
                backend_->record_event(reg.swap_event, swap_stream_);
                if (target_stream) backend_->stream_wait_event(target_stream, reg.swap_event);
                else backend_->sync_stream(swap_stream_);
            }
            if (out_submitted_h2d) *out_submitted_h2d = true;
        }

        reg.handles = std::move(staged);
        set_region_state_locked(reg, KvRegionState::RESIDENT);
        ++reg.generation;
        kv_mapped_pages_ += pages;
        sc_.kv_mapped_pages_peak = std::max(sc_.kv_mapped_pages_peak, kv_mapped_pages_);
        kv_swapped_pages_ = (kv_swapped_pages_ >= pages) ? (kv_swapped_pages_ - pages) : 0;
        kv_swapped_bytes_current_ = (kv_swapped_bytes_current_ >= valid_bytes) ? (kv_swapped_bytes_current_ - valid_bytes) : 0;
        ++sc_.kv_swap_ins_total;
        sc_.kv_swap_h2d_bytes_total += valid_bytes;
    } catch (...) {
        if (h2d_submitted && backend_ && swap_stream_) {
            try { backend_->sync_stream(swap_stream_); } catch (...) {}
        }
        if (mapped_now > 0 && backend_ && mapped_va != 0) {
            try { backend_->unmap_range(mapped_va, mapped_now * min_gran_, true); } catch (...) {}
        }
        for (auto fh : staged) free_fine_handles_.push_back(fh);
        throw;
    }
}

size_t TriPoolVMM::try_coalesce_fine_to_super_locked(size_t max_super) {
    const size_t limit = (max_super == 0) ? SIZE_MAX : max_super;
    size_t coalesced = 0;
    while (coalesced < limit &&
           free_fine_handles_.size() >= sub_pages_ &&
           fine_pool_total_ >= base_fine_pages_ + sub_pages_) {
        std::vector<uint64_t> batch;
        batch.reserve(sub_pages_);
        for (size_t j = 0; j < sub_pages_; ++j) {
            batch.push_back(free_fine_handles_.back());
            free_fine_handles_.pop_back();
        }
        // Release all fine handles BEFORE allocating 1 super handle so peak pool bytes never grow.
        for (uint64_t fh : batch) backend_->release_phys_handle(fh, min_gran_);
        fine_pool_total_ -= sub_pages_;
        try {
            free_super_handles_.push_back(backend_->create_phys_handle(super_bytes_));
            ++super_pool_total_;
            peak_super_handles_ = std::max(peak_super_handles_, super_pool_total_);
            ++coalesced;
            ++sc_.fine_to_super_coalesces;
        } catch (...) {
            for (size_t j = 0; j < sub_pages_; ++j) {
                try {
                    free_fine_handles_.push_back(backend_->create_phys_handle(min_gran_));
                    ++fine_pool_total_;
                } catch (...) {
                    break;
                }
            }
            break;
        }
    }
    return coalesced;
}

size_t TriPoolVMM::online_coalesce_target_super_locked() const noexcept {
    size_t expert_needed_super = 0;
    for (const auto& bank : experts_) {
        for (const auto& lyr : bank.layers) expert_needed_super += lyr.handles_count;
    }
    const size_t lazy_expert_target = std::min(static_cast<size_t>(peak_super_handles_), expert_needed_super);
    return std::max(init_super_handles_, lazy_expert_target);
}

size_t TriPoolVMM::try_coalesce_online_locked() noexcept {
    if (!initialized_ || !backend_ || sub_pages_ == 0) return 0;
    const size_t target_super = online_coalesce_target_super_locked();
    if (super_pool_total_ >= target_super) return 0;
    if (free_fine_handles_.size() < 2 * sub_pages_) return 0;
    if (fine_pool_total_ < base_fine_pages_ + sub_pages_) return 0;
    const size_t missing_super = static_cast<size_t>(target_super - super_pool_total_);
    const size_t surplus_super = (free_fine_handles_.size() - sub_pages_) / sub_pages_;
    const size_t max_online = std::min(missing_super, surplus_super);
    if (max_online == 0) return 0;
    try {
        backend_->ensure_context();
        return try_coalesce_fine_to_super_locked(max_online);
    } catch (...) {
        return 0;
    }
}

bool TriPoolVMM::bank_has_inflight_load_locked(const ExpertBank& bank) const noexcept {
    return std::any_of(bank.layers.begin(), bank.layers.end(), [](const auto& lyr) {
        return lyr.state == LayerState::QUEUED || lyr.state == LayerState::STREAMING;
    });
}

void TriPoolVMM::release_super_slot_to_pool_locked(SuperSlot& slot) {
    if (slot.is_fine_bundle()) {
        for (auto fh : slot.fine_hs) free_fine_handles_.push_back(fh);
        slot.fine_hs.clear();
    } else if (slot.super_h) {
        free_super_handles_.push_back(slot.super_h);
        slot.super_h = 0;
    }
}

void TriPoolVMM::map_super_slot_locked(uint64_t slot_va, const SuperSlot& slot, bool host_access) {
    if (!slot.is_fine_bundle()) {
        backend_->map_range(slot_va, super_bytes_, slot.super_h, host_access);
        return;
    }
    size_t mapped_sub = 0;
    try {
        for (size_t j = 0; j < slot.fine_hs.size(); ++j) {
            backend_->map_range(slot_va + j * min_gran_, min_gran_, slot.fine_hs[j], host_access);
            ++mapped_sub;
        }
    } catch (...) {
        if (mapped_sub > 0 && backend_) {
            try { backend_->unmap_range(slot_va, mapped_sub * min_gran_, host_access); } catch (...) {}
        }
        throw;
    }
}

bool TriPoolVMM::evict_layer_locked(
    ExpertBank& bank, int layer_idx, void* stream, bool is_auto, bool for_kv, bool already_synced) {
    if (is_auto && (bank.pinned || bank_has_inflight_load_locked(bank))) return false;
    auto& lyr = bank.layers[static_cast<size_t>(layer_idx)];
    if (lyr.state != LayerState::RESIDENT || lyr.slots.empty()) return false;

    if (!already_synced) {
        backend_->sync_stream(h2d_stream_);
        backend_->sync_stream(stream);
        if (last_compute_stream_ && last_compute_stream_ != stream) backend_->sync_stream(last_compute_stream_);
    }

    const uint64_t base = bank.va_base + lyr.va_offset;
    const auto t0 = std::chrono::steady_clock::now();
    backend_->unmap_range(base, lyr.stride_bytes, true);
    sc_.expert_unmap_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

    const size_t n = lyr.slots.size();
    size_t bundles_freed = 0;
    for (auto& s : lyr.slots) {
        if (s.is_fine_bundle()) ++bundles_freed;
        release_super_slot_to_pool_locked(s);
    }
    lyr.slots.clear();
    lyr.state = LayerState::EVICTED;
    lyr.needs_stream_wait = false;
    if (expert_mapped_handles_ >= n) expert_mapped_handles_ -= n;
    if (expert_fine_bundles_current_ >= bundles_freed) expert_fine_bundles_current_ -= bundles_freed;
    if (expert_resident_layers_ > 0) --expert_resident_layers_;
    if (is_auto) {
        ++(for_kv ? sc_.expert_auto_evictions_for_kv : sc_.expert_auto_evictions_for_transient);
    } else {
        ++sc_.expert_manual_evictions;
    }
    return true;
}

size_t TriPoolVMM::evict_contiguous_layer_run_locked(
    ExpertBank& bank, int l_lo, int l_hi_inclusive, bool is_auto, bool for_kv) {
    if (l_lo < 0 || l_hi_inclusive < l_lo || l_hi_inclusive >= bank.num_layers) return 0;
    if (is_auto && (bank.pinned || bank_has_inflight_load_locked(bank))) return 0;
    for (int l = l_lo; l <= l_hi_inclusive; ++l) {
        const auto& lyr = bank.layers[static_cast<size_t>(l)];
        if (lyr.state != LayerState::RESIDENT || lyr.slots.empty()) return 0;
    }
    const uint64_t base = bank.va_base + bank.layers[static_cast<size_t>(l_lo)].va_offset;
    size_t total_bytes = 0;
    for (int l = l_lo; l <= l_hi_inclusive; ++l) total_bytes += bank.layers[static_cast<size_t>(l)].stride_bytes;

    const auto t0 = std::chrono::steady_clock::now();
    backend_->unmap_range(base, total_bytes, true);
    sc_.expert_unmap_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

    size_t freed_handles = 0;
    for (int l = l_hi_inclusive; l >= l_lo; --l) {
        auto& lyr = bank.layers[static_cast<size_t>(l)];
        const size_t n = lyr.slots.size();
        size_t bundles_freed = 0;
        for (auto& s : lyr.slots) {
            if (s.is_fine_bundle()) ++bundles_freed;
            release_super_slot_to_pool_locked(s);
        }
        lyr.slots.clear();
        lyr.state = LayerState::EVICTED;
        lyr.needs_stream_wait = false;
        freed_handles += n;
        if (expert_mapped_handles_ >= n) expert_mapped_handles_ -= n;
        if (expert_fine_bundles_current_ >= bundles_freed) expert_fine_bundles_current_ -= bundles_freed;
        if (expert_resident_layers_ > 0) --expert_resident_layers_;
        if (is_auto) {
            ++(for_kv ? sc_.expert_auto_evictions_for_kv : sc_.expert_auto_evictions_for_transient);
        } else {
            ++sc_.expert_manual_evictions;
        }
    }
    return freed_handles;
}

size_t TriPoolVMM::evict_tail_expert_layers_batch_locked(
    size_t deficit_handles, void* stream, bool for_kv, int exclude_expert_id) {
    if (deficit_handles == 0) return 0;
    std::vector<ExpertBank*> candidates;
    candidates.reserve(experts_.size());
    for (auto& bank : experts_) {
        if (bank.pinned || bank.id == exclude_expert_id || bank_has_inflight_load_locked(bank)) continue;
        const bool has_res = std::any_of(bank.layers.begin(), bank.layers.end(), [](const auto& lyr) {
            return lyr.state == LayerState::RESIDENT && !lyr.slots.empty();
        });
        if (has_res) candidates.push_back(&bank);
    }
    if (candidates.empty()) return 0;
    std::sort(candidates.begin(), candidates.end(), [](const ExpertBank* a, const ExpertBank* b) {
        if (a->last_used_seq != b->last_used_seq) return a->last_used_seq < b->last_used_seq;
        return a->id < b->id;
    });

    const bool use_scope_sync_cache = (!for_kv && scope_depth_ > 0);
    if (!use_scope_sync_cache || !transient_experts_synced_ || transient_synced_stream_ != stream) {
        backend_->sync_stream(h2d_stream_);
        backend_->sync_stream(stream);
        if (last_compute_stream_ && last_compute_stream_ != stream) backend_->sync_stream(last_compute_stream_);
        if (use_scope_sync_cache) {
            transient_experts_synced_ = true;
            transient_synced_stream_ = stream;
        }
    }

    size_t reclaimed = 0;
    for (ExpertBank* bank : candidates) {
        if (reclaimed >= deficit_handles) break;
        int l = bank->num_layers - 1;
        while (l >= 0 && reclaimed < deficit_handles) {
            while (l >= 0 &&
                   (bank->layers[static_cast<size_t>(l)].state != LayerState::RESIDENT ||
                    bank->layers[static_cast<size_t>(l)].slots.empty())) {
                --l;
            }
            if (l < 0) break;
            const int run_hi = l;
            size_t run_handles = bank->layers[static_cast<size_t>(l)].slots.size();
            --l;
            while (l >= 0 &&
                   reclaimed + run_handles < deficit_handles &&
                   bank->layers[static_cast<size_t>(l)].state == LayerState::RESIDENT &&
                   !bank->layers[static_cast<size_t>(l)].slots.empty()) {
                run_handles += bank->layers[static_cast<size_t>(l)].slots.size();
                --l;
            }
            const int run_lo = l + 1;
            reclaimed += evict_contiguous_layer_run_locked(*bank, run_lo, run_hi, true, for_kv);
        }
    }
    return reclaimed;
}

bool TriPoolVMM::evict_one_tail_expert_layer_locked(void* stream, bool for_kv, int exclude_expert_id) {
    ExpertBank* victim_bank = nullptr;
    int victim_layer = -1;
    for (auto& bank : experts_) {
        if (bank.pinned || bank.id == exclude_expert_id || bank_has_inflight_load_locked(bank)) continue;
        int tail_res = -1;
        for (int l = bank.num_layers - 1; l >= 0; --l) {
            const auto& lyr = bank.layers[static_cast<size_t>(l)];
            if (lyr.state == LayerState::RESIDENT && !lyr.slots.empty()) { tail_res = l; break; }
        }
        if (tail_res < 0) continue;
        if (!victim_bank || bank.last_used_seq < victim_bank->last_used_seq ||
            (bank.last_used_seq == victim_bank->last_used_seq && bank.id < victim_bank->id)) {
            victim_bank = &bank;
            victim_layer = tail_res;
        }
    }
    if (victim_bank && victim_layer >= 0) {
        const bool use_scope_sync = (!for_kv && scope_depth_ > 0);
        const bool already_synced = use_scope_sync && transient_experts_synced_ && transient_synced_stream_ == stream;
        const bool ok = evict_layer_locked(*victim_bank, victim_layer, stream, true, for_kv, already_synced);
        if (ok && use_scope_sync) {
            transient_experts_synced_ = true;
            transient_synced_stream_ = stream;
        }
        return ok;
    }
    return false;
}

TriPoolVMM::SuperSlot TriPoolVMM::pop_fine_bundle_locked() {
    SuperSlot s;
    s.fine_hs.reserve(sub_pages_);
    for (size_t j = 0; j < sub_pages_; ++j) {
        s.fine_hs.push_back(free_fine_handles_.back());
        free_fine_handles_.pop_back();
    }
    ++sc_.fine_to_super_bundles;
    return s;
}

bool TriPoolVMM::try_grow_super_handle_locked(SuperSlot& out) {
    if (!cfg_.allow_overflow || cfg_.max_pool_bytes == 0) return false;
    const uint64_t cur_pool_b = super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
    if (cur_pool_b + super_bytes_ > cfg_.max_pool_bytes) return false;
    // On real CUDA devices, never throw out of `acquire_super_slot_locked` before trying
    // zero-syscall fine bundling, thinking-KV swap, and Drop-Clean Arena-3 expert eviction!
    if (!backend_->is_simulated() && backend_->driver_free_overflow_bytes() < super_bytes_) {
        return false;
    }
    try {
        out = SuperSlot{backend_->create_phys_handle(super_bytes_), {}};
    } catch (const VmmOutOfMemoryError&) {
        return false;
    }
    ++super_pool_total_;
    peak_super_handles_ = std::max(peak_super_handles_, super_pool_total_);
    ++sc_.overflow_creates;
    return true;
}

TriPoolVMM::SuperSlot TriPoolVMM::acquire_super_slot_locked(
    void* stream, bool for_kv, int exclude_expert_id, std::unique_lock<std::mutex>* opt_lock, bool for_transient) {
    const bool allow_base_fine_bundle = for_transient || !cfg_.allow_overflow || cfg_.max_pool_bytes > 0;
    SuperSlot grown;
    while (true) {
        if (!free_super_handles_.empty()) {
            const uint64_t h = free_super_handles_.back();
            free_super_handles_.pop_back();
            return SuperSlot{h, {}};
        }
        if (free_fine_handles_.size() >= base_fine_pages_ + sub_pages_) return pop_fine_bundle_locked();
        if (for_transient && try_grow_super_handle_locked(grown)) return grown;
        if (drain_one_queued_swap_out_locked()) continue;
        if (opt_lock && has_finishing_swap_locked()) {
            cv_ready_.wait(*opt_lock, [&] { return !initialized_ || stop_streamer_ || !has_finishing_swap_locked(); });
            if (!initialized_ || stop_streamer_) throw std::runtime_error("TriPool shutting down during super-slot acquisition");
            continue;
        }
        if (try_grow_super_handle_locked(grown)) return grown;
        if (for_transient && free_fine_handles_.size() >= sub_pages_) return pop_fine_bundle_locked();
        if (for_transient &&
            (free_fine_handles_.size() + total_evictable_thinking_pages_locked() >= sub_pages_) &&
            evict_one_thinking_kv_region_locked(stream, -1)) {
            continue;
        }
        if (evict_one_tail_expert_layer_locked(stream, for_kv, exclude_expert_id)) continue;
        if (allow_base_fine_bundle && free_fine_handles_.size() >= sub_pages_) {
            return pop_fine_bundle_locked();
        }
        if (allow_base_fine_bundle &&
            (cfg_.allow_overflow || (free_fine_handles_.size() + total_evictable_thinking_pages_locked() >= sub_pages_)) &&
            evict_one_thinking_kv_region_locked(stream, -1)) {
            continue;
        }
        // Final synchronous reclaim of any remaining unpinned idle KV sessions (e.g., recently unpinned
        // sessions whose `reg.evictable` flag wasn't set yet) before declaring fixed-pool exhaustion.
        if (allow_base_fine_bundle && opt_lock != nullptr) {
            void* kv_sync_stream = (stream == h2d_stream_) ? nullptr : stream;
            if (reclaim_thinking_kv_locked(super_bytes_, /*sync=*/true, nullptr, 0, kv_sync_stream, *opt_lock) > 0) {
                continue;
            }
        }
        break;
    }

    if (!cfg_.allow_overflow) throw VmmOutOfMemoryError("TriPool super-handle pool exhausted (allow_overflow=0)");
    const uint64_t cur_pool_b = super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
    if (allow_base_fine_bundle && !free_fine_handles_.empty() && free_fine_handles_.size() < sub_pages_) {
        const size_t deficit = sub_pages_ - free_fine_handles_.size();
        if (cfg_.max_pool_bytes > 0 && (cur_pool_b + static_cast<uint64_t>(deficit) * min_gran_ > cfg_.max_pool_bytes)) {
            throw VmmOutOfMemoryError("TriPool super-handle pool reached max_pool_bytes cap");
        }
        for (size_t j = 0; j < deficit; ++j) {
            free_fine_handles_.push_back(backend_->create_phys_handle(min_gran_));
            ++fine_pool_total_;
            ++sc_.overflow_creates;
        }
        return pop_fine_bundle_locked();
    }
    if (cfg_.max_pool_bytes > 0 && (cur_pool_b + super_bytes_ > cfg_.max_pool_bytes)) {
        throw VmmOutOfMemoryError("TriPool super-handle pool reached max_pool_bytes cap");
    }
    const uint64_t h = backend_->create_phys_handle(super_bytes_);
    ++super_pool_total_;
    peak_super_handles_ = std::max(peak_super_handles_, super_pool_total_);
    ++sc_.overflow_creates;
    return SuperSlot{h, {}};
}

void TriPoolVMM::map_and_submit_contiguous_locked(
    int expert_id, int start_layer, int end_layer, std::unique_lock<std::mutex>* opt_lock) {
    if (start_layer >= end_layer) return;
    if (!initialized_ || stop_streamer_ || !backend_ ||
        expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
        throw std::runtime_error("TriPool shutting down or invalid expert_id during map_and_submit");
    }
    transient_experts_synced_ = false;
    transient_synced_stream_ = nullptr;
    const int count = end_layer - start_layer;
    size_t total_handles = 0;
    size_t batch_bytes = 0;
    uint64_t batch_va = 0;
    {
        const auto& bank_pre = experts_[static_cast<size_t>(expert_id)];
        for (int l = start_layer; l < end_layer; ++l) {
            const auto& lyr = bank_pre.layers[static_cast<size_t>(l)];
            total_handles += lyr.handles_count;
            batch_bytes += lyr.stride_bytes;
        }
        batch_va = bank_pre.va_base + bank_pre.layers[static_cast<size_t>(start_layer)].va_offset;
    }

    std::vector<SuperSlot> all_slots;
    all_slots.reserve(total_handles);
    size_t mapped_slots = 0;
    bool any_h2d_submitted = false;
    try {
        for (size_t i = 0; i < total_handles; ++i) {
            all_slots.push_back(acquire_super_slot_locked(nullptr, false, expert_id, opt_lock));
        }
        if (!initialized_ || stop_streamer_ || !backend_ ||
            static_cast<size_t>(expert_id) >= experts_.size()) {
            throw std::runtime_error("TriPool shutting down during expert load");
        }
        auto& bank = experts_[static_cast<size_t>(expert_id)];
        const auto tm0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < total_handles; ++i) {
            map_super_slot_locked(batch_va + i * super_bytes_, all_slots[i], true);
            ++mapped_slots;
        }
        backend_->set_access_rw(batch_va, batch_bytes, true);
        sc_.expert_map_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tm0).count();

        // Phase 1: submit ALL H2D copies & record ALL ready events and pre-reserve vectors
        // BEFORE mutating any layer slots/state/counters so partial failures roll back atomically.
        const auto th0 = std::chrono::steady_clock::now();
        void* final_h2d_event = bank.last_h2d_event;
        std::vector<size_t> layer_copy_bytes(static_cast<size_t>(count), 0);
        for (int idx = 0; idx < count; ++idx) {
            const int l = start_layer + idx;
            auto& lyr = bank.layers[static_cast<size_t>(l)];
            const size_t byte_off = lyr.va_offset;
            const size_t copy_bytes =
                (lyr.used_bytes > 0 && lyr.used_bytes <= lyr.stride_bytes) ? lyr.used_bytes : lyr.stride_bytes;
            layer_copy_bytes[static_cast<size_t>(idx)] = copy_bytes;
            if (bank.host_pinned_base && byte_off < bank.host_bytes) {
                const size_t avail = std::min(copy_bytes, bank.host_bytes - byte_off);
                if (avail > 0) {
                    any_h2d_submitted = true;
                    backend_->memcpy_h2d_async(bank.va_base + byte_off, bank.host_pinned_base + byte_off, avail, h2d_stream_);
                }
            }
            any_h2d_submitted = true;
            backend_->record_event(lyr.ready_event, h2d_stream_);
            final_h2d_event = lyr.ready_event;
            lyr.slots.reserve(lyr.handles_count);
        }
        sc_.expert_h2d_submit_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - th0).count();

        // Phase 2: noexcept metadata commit — every handle is already mapped & queued.
        bank.last_h2d_event = final_h2d_event;
        size_t slot_cursor = 0;
        for (int idx = 0; idx < count; ++idx) {
            const int l = start_layer + idx;
            auto& lyr = bank.layers[static_cast<size_t>(l)];
            lyr.slots.clear();
            size_t layer_bundles = 0;
            for (size_t k = 0; k < lyr.handles_count; ++k) {
                auto& sl = all_slots[slot_cursor + k];
                if (sl.is_fine_bundle()) ++layer_bundles;
                lyr.slots.push_back(std::move(sl));
            }
            slot_cursor += lyr.handles_count;
            lyr.state = LayerState::RESIDENT;
            lyr.needs_stream_wait = true;
            lyr.clear_error();
            expert_mapped_handles_ += lyr.handles_count;
            expert_fine_bundles_current_ += layer_bundles;
            ++expert_resident_layers_;
            ++sc_.expert_prefetch_layers_completed;
            sc_.expert_h2d_bytes_total += layer_copy_bytes[static_cast<size_t>(idx)];
        }
    } catch (...) {
        if (any_h2d_submitted && backend_ && h2d_stream_) {
            try { backend_->sync_stream(h2d_stream_); } catch (...) {}
        }
        if (mapped_slots > 0 && backend_) {
            try { backend_->unmap_range(batch_va, mapped_slots * super_bytes_, true); } catch (...) {}
        }
        for (auto& s : all_slots) release_super_slot_to_pool_locked(s);
        throw;
    }
}

void TriPoolVMM::extend_transient_mapped_locked(size_t add_handles, void* stream, std::unique_lock<std::mutex>* opt_lock) {
    if (add_handles == 0) return;
    const size_t add_bytes = add_handles * super_bytes_;

    auto compute_avail_before_expert_evict = [&]() -> size_t {
        size_t avail = free_super_handles_.size() + (free_fine_handles_.size() / sub_pages_);
        if (cfg_.allow_overflow && cfg_.max_pool_bytes > 0) {
            const uint64_t cur_pool_b = super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
            if (cfg_.max_pool_bytes > cur_pool_b) {
                uint64_t grow_b = cfg_.max_pool_bytes - cur_pool_b;
                if (!backend_->is_simulated()) {
                    grow_b = std::min(grow_b, backend_->driver_free_overflow_bytes());
                }
                avail += static_cast<size_t>(grow_b / super_bytes_);
            }
        }
        const size_t rem_fine = free_fine_handles_.size() % sub_pages_;
        avail += (rem_fine + total_evictable_thinking_pages_locked()) / sub_pages_;
        return avail;
    };

    if (compute_avail_before_expert_evict() < add_handles) {
        while (compute_avail_before_expert_evict() < add_handles && drain_one_queued_swap_out_locked()) {
        }
        if (opt_lock && compute_avail_before_expert_evict() < add_handles && has_finishing_swap_locked()) {
            cv_ready_.wait(*opt_lock, [&] { return !initialized_ || stop_streamer_ || !has_finishing_swap_locked(); });
            if (!initialized_ || stop_streamer_) throw std::runtime_error("TriPool shutting down during transient extension");
        }
        const size_t avail_now = compute_avail_before_expert_evict();
        if (avail_now < add_handles) {
            evict_tail_expert_layers_batch_locked(add_handles - avail_now, stream, false, -1);
        }
    }

    std::vector<SuperSlot> acquired;
    acquired.reserve(add_handles);
    size_t mapped_now = 0;
    size_t old_end = 0;
    try {
        for (size_t i = 0; i < add_handles; ++i) {
            acquired.push_back(acquire_super_slot_locked(stream, false, -1, opt_lock, true));
        }
        if (!initialized_ || stop_streamer_ || !backend_) {
            throw std::runtime_error("TriPool shutting down during transient extension");
        }
        // Re-read current mapped count AFTER all potential mutex unlocks in acquire_super_slot_locked.
        const size_t start_idx = transient_mapped_slots_.size();
        if (start_idx + add_handles > transient_va_handles_) {
            throw VmmOutOfMemoryError("Transient VA exhausted");
        }
        old_end = start_idx * super_bytes_;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < add_handles; ++i) {
            map_super_slot_locked(transient_va_ + (start_idx + i) * super_bytes_, acquired[i], true);
            ++mapped_now;
        }
        backend_->set_access_rw(transient_va_ + old_end, add_bytes, true);
        sc_.transient_map_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

        for (auto& s : acquired) {
            if (s.is_fine_bundle()) ++transient_fine_bundles_current_;
            transient_mapped_slots_.push_back(std::move(s));
        }
        sc_.transient_mapped_handles_peak = std::max(
            sc_.transient_mapped_handles_peak, static_cast<uint64_t>(transient_mapped_slots_.size()));
        insert_coalesce_transient_locked(old_end, add_bytes);
    } catch (...) {
        if (mapped_now > 0 && backend_) {
            try { backend_->unmap_range(transient_va_ + old_end, mapped_now * super_bytes_, true); } catch (...) {}
        }
        for (auto& s : acquired) release_super_slot_to_pool_locked(s);
        throw;
    }
}

void TriPoolVMM::insert_coalesce_transient_locked(size_t off, size_t sz) {
    auto next = transient_free_blocks_.lower_bound(off);
    if (next != transient_free_blocks_.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == off) {
            off = prev->first;
            sz += prev->second;
            transient_free_blocks_.erase(prev);
        }
    }
    if (next != transient_free_blocks_.end() && off + sz == next->first) {
        sz += next->second;
        transient_free_blocks_.erase(next);
    }
    transient_free_blocks_[off] = sz;
}

void TriPoolVMM::bulk_unmap_transient_locked(void* stream) {
    backend_->sync_stream(stream);
    const auto t0 = std::chrono::steady_clock::now();
    backend_->unmap_range(transient_va_, transient_mapped_slots_.size() * super_bytes_, true);
    sc_.transient_unmap_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    for (auto& s : transient_mapped_slots_) release_super_slot_to_pool_locked(s);
    transient_mapped_slots_.clear();
    transient_fine_bundles_current_ = 0;
    transient_free_blocks_.clear();
    ++sc_.transient_scope_flushes;
    try_coalesce_online_locked();
}

void TriPoolVMM::streamer_loop() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stop_streamer_) { cv_ready_.notify_all(); return; }
        try {
            backend_->ensure_context();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[tripool_vmm] streamer ctx error: %s\n", e.what());
            streamer_error_ = true;
            cv_ready_.notify_all();
            return;
        }
    }

    while (true) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_req_.wait(lock, [&] { return stop_streamer_ || !prefetch_queue_.empty() || !swap_reap_queue_.empty(); });
        if (stop_streamer_) return;

        if (!prefetch_queue_.empty()) {
            const PrefetchJob first = prefetch_queue_.front();
            prefetch_queue_.pop_front();
            if (first.expert_id < 0 || static_cast<size_t>(first.expert_id) >= experts_.size()) continue;
            auto& bank = experts_[static_cast<size_t>(first.expert_id)];
            if (first.layer_idx < 0 || first.layer_idx >= bank.num_layers) continue;
            if (bank.layers[static_cast<size_t>(first.layer_idx)].state != LayerState::QUEUED) continue;

            const int start_l = first.layer_idx;
            int end_l = start_l + 1;
            while (!prefetch_queue_.empty()) {
                const auto& nxt = prefetch_queue_.front();
                if (nxt.expert_id == first.expert_id && nxt.layer_idx == end_l && end_l < bank.num_layers &&
                    bank.layers[static_cast<size_t>(end_l)].state == LayerState::QUEUED) {
                    prefetch_queue_.pop_front();
                    ++end_l;
                } else {
                    break;
                }
            }
            for (int l = start_l; l < end_l; ++l) bank.layers[static_cast<size_t>(l)].state = LayerState::STREAMING;

            auto record_fail = [&](bool is_oom, const char* msg) {
                std::fprintf(stderr, "[tripool_vmm] streamer layers [%d,%d) %s: %s\n", start_l, end_l, is_oom ? "OOM" : "error", msg);
                if (static_cast<size_t>(first.expert_id) < experts_.size()) {
                    auto& b_fail = experts_[static_cast<size_t>(first.expert_id)];
                    for (int l = start_l; l < end_l; ++l) {
                        auto& lyr = b_fail.layers[static_cast<size_t>(l)];
                        if (lyr.state != LayerState::RESIDENT) {
                            lyr.state = LayerState::EVICTED;
                            lyr.failed = true;
                            lyr.failed_oom = is_oom;
                            lyr.failed_msg = msg;
                        }
                    }
                    b_fail.last_async_error = true;
                    b_fail.last_async_error_oom = is_oom;
                    b_fail.last_async_error_msg = msg;
                }
                if (!is_oom) streamer_error_ = true;
            };
            try {
                backend_->ensure_context();
                map_and_submit_contiguous_locked(first.expert_id, start_l, end_l, &lock);
            } catch (const VmmOutOfMemoryError& e) {
                record_fail(true, e.what());
            } catch (const std::exception& e) {
                record_fail(false, e.what());
            }
            lock.unlock();
            cv_ready_.notify_all();
            continue;
        }

        if (!swap_reap_queue_.empty()) {
            const SwapReapJob job = swap_reap_queue_.front();
            swap_reap_queue_.pop_front();
            if (job.region_id < 0 || static_cast<size_t>(job.region_id) >= kv_regions_.size()) continue;
            auto& reg = kv_regions_[static_cast<size_t>(job.region_id)];
            if (!reg.active || reg.generation != job.generation || reg.state != KvRegionState::SWAP_OUT_QUEUED) continue;
            void* ev = reg.swap_event;
            set_region_state_locked(reg, KvRegionState::SWAP_OUT_FINISHING);
            const uint64_t fin_gen = reg.generation;
            lock.unlock();

            const bool sync_ok = (!ev || atexit_teardown_.load(std::memory_order_acquire))
                                     ? true
                                     : backend_->sync_event_noexcept(ev);

            lock.lock();
            if (stop_streamer_) {
                lock.unlock();
                cv_ready_.notify_all();
                return;
            }
            if (static_cast<size_t>(job.region_id) < kv_regions_.size()) {
                auto& reg_after = kv_regions_[static_cast<size_t>(job.region_id)];
                if (reg_after.active && reg_after.generation == fin_gen && reg_after.state == KvRegionState::SWAP_OUT_FINISHING) {
                    if (sync_ok) {
                        try {
                            backend_->ensure_context();
                            finalize_region_swap_out_locked(reg_after, reg_after.swapped_pages, reg_after.swapped_valid_bytes);
                        } catch (const std::exception& e) {
                            std::fprintf(stderr, "[tripool_vmm] async swap_out unmap error: %s\n", e.what());
                            set_region_state_locked(reg_after, KvRegionState::RESIDENT);
                            ++reg_after.generation;
                        }
                    } else {
                        set_region_state_locked(reg_after, KvRegionState::RESIDENT);
                        ++reg_after.generation;
                    }
                }
            }
            lock.unlock();
            cv_ready_.notify_all();
        }
    }
}

// ==================== Active Device Registry ====================

void TriPoolVMM::register_active_device_instance(int device, const std::shared_ptr<TriPoolVMM>& inst) {
    auto& reg = registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    reg.by_device[device] = inst;
}

void TriPoolVMM::unregister_active_device_instance(int device, const TriPoolVMM* inst) {
    auto& reg = registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    if (auto it = reg.by_device.find(device); it != reg.by_device.end()) {
        auto sp = it->second.lock();
        if (!sp || sp.get() == inst) reg.by_device.erase(it);
    }
}

std::shared_ptr<TriPoolVMM> TriPoolVMM::active_device_instance(int device) {
    auto& reg = registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    if (auto it = reg.by_device.find(device); it != reg.by_device.end()) return it->second.lock();
    return nullptr;
}

}  // namespace morphserve::vmm
