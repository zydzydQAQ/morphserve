// Copyright 2026 Crossfade Authors.

#include "tripool_vmm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>

namespace crossfade::runtime {

namespace {

constexpr size_t kMiB = 1ULL << 20;
constexpr size_t kGiB = 1ULL << 30;
constexpr size_t kMaxIdleHostPinnedBytes = 512ULL << 20;

inline size_t AlignUp(size_t v, size_t a) noexcept {
  return (a <= 1) ? v : ((v + a - 1) / a) * a;
}

inline uint64_t MonoNowNs() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

struct DeviceRegistry {
  std::mutex mu;
  std::unordered_map<int, std::weak_ptr<TriPoolVMM>> by_device;
};

DeviceRegistry& ActiveDeviceRegistry() {
  static DeviceRegistry reg;
  return reg;
}

}  // namespace

// ==================== Lifecycle ====================

TriPoolVMM::TriPoolVMM(const VmmConfig& cfg,
                       std::unique_ptr<PageBackend> backend)
    : cfg_(cfg), backend_(std::move(backend)) {}

TriPoolVMM::~TriPoolVMM() noexcept { (void)Shutdown(); }

Status TriPoolVMM::Create(const VmmConfig& cfg,
                          std::shared_ptr<TriPoolVMM>* out) {
  if (!out) return Status::InvalidArg("null out TriPoolVMM");
  std::unique_ptr<PageBackend> backend;
  if (cfg.simulated) {
    backend = std::make_unique<HostMmapPageAdapter>(
        cfg.device, 2ULL * kMiB, cfg.materialize_sim_va);
  } else {
    Status st = CudaPageAdapter::Create(cfg.device, &backend);
    if (!st.ok()) return st;
  }
  return CreateWithBackend(cfg, std::move(backend), out);
}

Status TriPoolVMM::CreateWithBackend(const VmmConfig& cfg,
                                     std::unique_ptr<PageBackend> backend,
                                     std::shared_ptr<TriPoolVMM>* out) {
  if (!out || !backend) return Status::InvalidArg("null backend or out");
  auto inst =
      std::shared_ptr<TriPoolVMM>(new TriPoolVMM(cfg, std::move(backend)));
  Status st = inst->InitPools();
  if (!st.ok()) {
    (void)inst->Shutdown();
    return st;
  }
  if (!inst->backend_->IsSimulated()) {
    RegisterActiveDevice(cfg.device, inst);
  }
  *out = std::move(inst);
  return Status::Ok();
}

Status TriPoolVMM::InitPools() {
  std::lock_guard<std::mutex> lock(mu_);
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;

  min_gran_ = std::max<size_t>(4096, backend_->MinGranularityBytes());
  const size_t req_super = std::max<size_t>(1, cfg_.super_handle_mib) * kMiB;
  super_bytes_ = std::max(min_gran_, AlignUp(req_super, min_gran_));
  sub_pages_ = std::max<size_t>(1, super_bytes_ / min_gran_);

  st = backend_->CreateStream(/*high_priority=*/true, &h2d_stream_);
  if (!st.ok()) return st;
  st = backend_->CreateStream(/*high_priority=*/false, &swap_stream_);
  if (!st.ok()) return st;

  const size_t trans_va_bytes =
      AlignUp(std::max<size_t>(1, cfg_.transient_va_gib) * kGiB, super_bytes_);
  transient_va_handles_ = trans_va_bytes / super_bytes_;
  st = backend_->ReserveVa(trans_va_bytes, super_bytes_, &transient_va_);
  if (!st.ok()) return st;

  const size_t n_super =
      (cfg_.super_pool_mib * kMiB) / super_bytes_;
  const size_t n_fine = (cfg_.fine_kv_pool_mib * kMiB) / min_gran_;
  free_super_handles_.reserve(n_super);
  free_fine_handles_.reserve(n_fine);
  for (size_t i = 0; i < n_super; ++i) {
    uint64_t h = 0;
    st = backend_->CreatePhysHandle(super_bytes_, &h);
    if (!st.ok()) return st;
    free_super_handles_.push_back(h);
    ++super_pool_total_;
  }
  peak_super_handles_ = super_pool_total_;
  init_super_handles_ = n_super;

  for (size_t i = 0; i < n_fine; ++i) {
    uint64_t h = 0;
    st = backend_->CreatePhysHandle(min_gran_, &h);
    if (!st.ok()) return st;
    free_fine_handles_.push_back(h);
    ++fine_pool_total_;
  }
  base_fine_pages_ = n_fine;

  initialized_ = true;
  stop_streamer_ = false;
  streamer_thread_ = std::thread(&TriPoolVMM::StreamerLoop, this);
  return Status::Ok();
}

void TriPoolVMM::ReleaseBackendPrimitivesLocked() noexcept {
  if (!backend_) return;
  for (auto& reg : kv_regions_) {
    if (reg.active && !reg.handles.empty()) {
      (void)backend_->UnmapRange(reg.va_base, reg.handles.size() * min_gran_,
                                 true);
      for (uint64_t fh : reg.handles) backend_->ReleasePhysHandle(fh, min_gran_);
      reg.handles.clear();
    }
    if (reg.va_base && reg.cap_bytes > 0) {
      backend_->FreeVa(reg.va_base, reg.cap_bytes);
      reg.va_base = 0;
    }
    if (reg.swap_host_pinned) {
      backend_->FreeHostPinned(reg.swap_host_pinned);
      reg.swap_host_pinned = nullptr;
    }
    if (reg.swap_event) {
      backend_->DestroyEvent(reg.swap_event);
      reg.swap_event = nullptr;
    }
    reg.active = false;
  }
  kv_regions_.clear();
  kv_free_regions_.clear();
  kv_sessions_.clear();

  for (auto& [cap, vec] : free_host_blocks_) {
    (void)cap;
    for (void* p : vec) backend_->FreeHostPinned(p);
  }
  free_host_blocks_.clear();
  free_host_pinned_bytes_ = 0;

  if (transient_va_ && !transient_mapped_slots_.empty()) {
    (void)backend_->UnmapRange(
        transient_va_, transient_mapped_slots_.size() * super_bytes_, true);
    for (auto& sl : transient_mapped_slots_) ReleaseSuperSlotLocked(&sl);
    transient_mapped_slots_.clear();
  }
  if (transient_va_ && transient_va_handles_ > 0) {
    backend_->FreeVa(transient_va_, transient_va_handles_ * super_bytes_);
    transient_va_ = 0;
  }
  transient_free_blocks_.clear();
  transient_live_allocs_.clear();

  for (auto& bank : experts_) {
    for (auto& lyr : bank.layers) {
      if (!lyr.slots.empty()) {
        (void)backend_->UnmapRange(bank.va_base + lyr.va_offset,
                                   lyr.stride_bytes, true);
        for (auto& sl : lyr.slots) ReleaseSuperSlotLocked(&sl);
        lyr.slots.clear();
      }
      if (lyr.ready_event) {
        backend_->DestroyEvent(lyr.ready_event);
        lyr.ready_event = nullptr;
      }
      lyr.state = LayerState::kEvicted;
    }
    if (bank.va_base && bank.va_bytes > 0) {
      backend_->FreeVa(bank.va_base, bank.va_bytes);
      bank.va_base = 0;
    }
  }
  experts_.clear();

  for (uint64_t h : free_super_handles_) backend_->ReleasePhysHandle(h, super_bytes_);
  free_super_handles_.clear();
  for (uint64_t h : free_fine_handles_) backend_->ReleasePhysHandle(h, min_gran_);
  free_fine_handles_.clear();
  super_pool_total_ = 0;
  fine_pool_total_ = 0;

  if (compute_bridge_event_) {
    backend_->DestroyEvent(compute_bridge_event_);
    compute_bridge_event_ = nullptr;
  }
  if (session_swap_event_) {
    backend_->DestroyEvent(session_swap_event_);
    session_swap_event_ = nullptr;
  }
  if (h2d_stream_) {
    backend_->DestroyStream(h2d_stream_);
    h2d_stream_ = nullptr;
  }
  if (swap_stream_) {
    backend_->DestroyStream(swap_stream_);
    swap_stream_ = nullptr;
  }
}

Status TriPoolVMM::Shutdown() {
  UnregisterActiveDevice(cfg_.device, this);
  std::thread to_join;
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_streamer_ = true;
    initialized_ = false;
    to_join = std::move(streamer_thread_);
  }
  cv_req_.notify_all();
  cv_ready_.notify_all();
  if (to_join.joinable()) to_join.join();

  std::unique_lock<std::mutex> lock(mu_);
  cv_ready_.wait(lock, [&] { return active_h2d_syncs_ == 0; });
  if (backend_) {
    (void)backend_->EnsureContext();
    if (h2d_stream_) (void)backend_->SyncStream(h2d_stream_);
    if (swap_stream_) (void)backend_->SyncStream(swap_stream_);
    ReleaseBackendPrimitivesLocked();
  }
  kv_swapped_regions_total_.store(0, std::memory_order_relaxed);
  return Status::Ok();
}

// ==================== Telemetry & Budgeting ====================

TriPoolVMM::BudgetSnapshot TriPoolVMM::ComputeBudgetLocked(
    bool for_dit) const noexcept {
  BudgetSnapshot b;
  b.pool_total_bytes =
      super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
  b.pool_free_bytes = free_super_handles_.size() * super_bytes_ +
                      free_fine_handles_.size() * min_gran_;
  b.active_kv_bytes = kv_mapped_pages_ * min_gran_;
  uint64_t unpinned = 0;
  uint64_t pinned = 0;
  uint64_t missing_expert_bytes = 0;
  for (const auto& bank : experts_) {
    uint64_t res_b = 0;
    for (const auto& lyr : bank.layers) {
      if (lyr.state == LayerState::kResident) {
        res_b += lyr.stride_bytes;
      } else {
        missing_expert_bytes += lyr.stride_bytes;
      }
    }
    if (bank.pinned) {
      pinned += res_b;
    } else {
      unpinned += res_b;
    }
  }
  b.expert_unpinned_bytes = unpinned;
  const uint64_t transient_b = transient_mapped_slots_.size() * super_bytes_;
  const uint64_t fixed = pinned + transient_b;
  const uint64_t eff_total = (cfg_.max_pool_bytes > 0)
                                 ? std::max(b.pool_total_bytes, cfg_.max_pool_bytes)
                                 : b.pool_total_bytes;
  b.kv_budget_bytes = (eff_total > fixed) ? (eff_total - fixed) : 0ULL;
  b.high_wm_bytes = static_cast<uint64_t>(
      static_cast<double>(b.kv_budget_bytes) *
      std::clamp(cfg_.kv_swap_high_watermark, 0.1, 0.99));
  b.low_wm_bytes = static_cast<uint64_t>(
      static_cast<double>(b.kv_budget_bytes) *
      std::clamp(cfg_.kv_swap_low_watermark, 0.05, 0.95));
  uint64_t avail = b.pool_free_bytes;
  if (!for_dit) avail += unpinned;
  if (cfg_.allow_overflow && cfg_.max_pool_bytes > b.pool_total_bytes) {
    avail += (cfg_.max_pool_bytes - b.pool_total_bytes);
  }
  if (for_dit && missing_expert_bytes > 0) {
    avail = (avail > missing_expert_bytes) ? (avail - missing_expert_bytes) : 0ULL;
  }
  b.kv_free_bytes = avail;
  return b;
}

size_t TriPoolVMM::WatermarkReclaimTargetLocked(
    bool for_dit, size_t extra_bytes) const noexcept {
  const BudgetSnapshot b = ComputeBudgetLocked(for_dit);
  const uint64_t projected = b.active_kv_bytes + extra_bytes;
  if (b.high_wm_bytes == 0 || projected <= b.high_wm_bytes) return 0;
  return (projected > b.low_wm_bytes)
             ? static_cast<size_t>(projected - b.low_wm_bytes)
             : 0;
}

VmmStats TriPoolVMM::GetStats() {
  std::lock_guard<std::mutex> lock(mu_);
  const BudgetSnapshot b = ComputeBudgetLocked(false);
  VmmStats s;
  s.pool_total_bytes = b.pool_total_bytes;
  s.pool_free_bytes = b.pool_free_bytes;
  s.kv_free_bytes = b.kv_free_bytes;
  s.kv_mapped_pages = kv_mapped_pages_;
  s.kv_swapped_pages = kv_swapped_pages_;
  s.kv_swap_outs = kv_swap_outs_;
  s.kv_swap_ins = kv_swap_ins_;
  s.kv_swap_d2h_bytes = kv_swap_d2h_bytes_;
  s.kv_swap_h2d_bytes = kv_swap_h2d_bytes_;
  s.transient_live_allocs = transient_live_allocs_.size();
  s.transient_peak_handles = transient_peak_handles_;
  s.expert_resident_layers = expert_resident_layers_;
  s.expert_evictions_kv = expert_evictions_kv_;
  s.expert_evictions_transient = expert_evictions_transient_;
  s.expert_wait_stalls = expert_wait_stalls_;
  s.expert_h2d_bytes = expert_h2d_bytes_;
  s.super_to_fine_carves = super_to_fine_carves_;
  s.fine_to_super_coalesces = fine_to_super_coalesces_;
  s.expert_map_ns = expert_map_ns_;
  return s;
}

void TriPoolVMM::ResetSuiteStats() {
  std::lock_guard<std::mutex> lock(mu_);
  super_to_fine_carves_ = 0;
  fine_to_super_coalesces_ = 0;
  transient_peak_handles_ = transient_mapped_slots_.size();
  expert_evictions_kv_ = 0;
  expert_evictions_transient_ = 0;
  expert_wait_stalls_ = 0;
  expert_h2d_bytes_ = 0;
  expert_map_ns_ = 0;
  kv_swap_outs_ = 0;
  kv_swap_ins_ = 0;
  kv_swap_d2h_bytes_ = 0;
  kv_swap_h2d_bytes_ = 0;
}

void TriPoolVMM::QuickPoolBytes(uint64_t* pool_total, uint64_t* pool_free,
                                uint64_t* kv_free) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!initialized_) {
    if (pool_total) *pool_total = 0;
    if (pool_free) *pool_free = 0;
    if (kv_free) *kv_free = 0;
    return;
  }
  const BudgetSnapshot b = ComputeBudgetLocked(false);
  if (pool_total) *pool_total = b.pool_total_bytes;
  if (pool_free) *pool_free = b.pool_free_bytes;
  if (kv_free) *kv_free = b.kv_free_bytes;
}

uint64_t TriPoolVMM::KvFreeBytes(bool for_dit,
                                 uint64_t extra_driver_free_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  const BudgetSnapshot b = ComputeBudgetLocked(for_dit);
  uint64_t out = b.kv_free_bytes;
  if (cfg_.allow_overflow && extra_driver_free_bytes > 0) {
    out += extra_driver_free_bytes;
  }
  return out;
}

// ==================== Physical Page Pool Internals ====================

size_t TriPoolVMM::MissingExpertHandlesLocked(
    bool pinned_or_loading_only) const noexcept {
  size_t missing = 0;
  for (const auto& bank : experts_) {
    for (const auto& lyr : bank.layers) {
      if (lyr.state == LayerState::kResident) continue;
      if (!pinned_or_loading_only || bank.pinned ||
          lyr.state == LayerState::kQueued ||
          lyr.state == LayerState::kStreaming) {
        missing += lyr.handles_count;
      }
    }
  }
  return missing;
}

Status TriPoolVMM::CarveOneSuperHandleLocked() {
  if (free_super_handles_.empty()) return Status::Oom("no super handle to carve");
  const uint64_t super_h = free_super_handles_.back();
  free_super_handles_.pop_back();
  backend_->ReleasePhysHandle(super_h, super_bytes_);
  --super_pool_total_;

  std::vector<uint64_t> created;
  created.reserve(sub_pages_);
  Status fail = Status::Ok();
  for (size_t i = 0; i < sub_pages_; ++i) {
    uint64_t fh = 0;
    fail = backend_->CreatePhysHandle(min_gran_, &fh);
    if (!fail.ok()) break;
    created.push_back(fh);
  }
  if (!fail.ok()) {
    for (uint64_t fh : created) backend_->ReleasePhysHandle(fh, min_gran_);
    uint64_t restored = 0;
    if (backend_->CreatePhysHandle(super_bytes_, &restored).ok()) {
      free_super_handles_.push_back(restored);
      ++super_pool_total_;
    }
    return fail;
  }
  for (uint64_t fh : created) free_fine_handles_.push_back(fh);
  fine_pool_total_ += created.size();
  ++super_to_fine_carves_;
  return Status::Ok();
}

size_t TriPoolVMM::TryCoalesceFineToSuperLocked(size_t max_super) {
  const size_t limit = (max_super == 0) ? SIZE_MAX : max_super;
  size_t coalesced = 0;
  while (coalesced < limit && free_fine_handles_.size() >= sub_pages_ &&
         fine_pool_total_ >= base_fine_pages_ + sub_pages_) {
    std::vector<uint64_t> batch;
    batch.reserve(sub_pages_);
    for (size_t j = 0; j < sub_pages_; ++j) {
      batch.push_back(free_fine_handles_.back());
      free_fine_handles_.pop_back();
    }
    for (uint64_t fh : batch) backend_->ReleasePhysHandle(fh, min_gran_);
    fine_pool_total_ -= sub_pages_;
    uint64_t sh = 0;
    if (backend_->CreatePhysHandle(super_bytes_, &sh).ok()) {
      free_super_handles_.push_back(sh);
      ++super_pool_total_;
      peak_super_handles_ = std::max(peak_super_handles_, super_pool_total_);
      ++coalesced;
      ++fine_to_super_coalesces_;
    } else {
      for (size_t j = 0; j < sub_pages_; ++j) {
        uint64_t fh = 0;
        if (!backend_->CreatePhysHandle(min_gran_, &fh).ok()) break;
        free_fine_handles_.push_back(fh);
        ++fine_pool_total_;
      }
      break;
    }
  }
  return coalesced;
}

size_t TriPoolVMM::TryCoalesceOnlineLocked() noexcept {
  if (!initialized_ || !backend_ || sub_pages_ == 0) return 0;
  size_t expert_needed = 0;
  for (const auto& bank : experts_) {
    for (const auto& lyr : bank.layers) expert_needed += lyr.handles_count;
  }
  const size_t target_super =
      std::max(init_super_handles_,
               std::min(static_cast<size_t>(peak_super_handles_), expert_needed));
  if (super_pool_total_ >= target_super) return 0;
  if (free_fine_handles_.size() < 2 * sub_pages_) return 0;
  if (fine_pool_total_ < base_fine_pages_ + sub_pages_) return 0;
  const size_t max_online = std::min(
      static_cast<size_t>(target_super - super_pool_total_),
      (free_fine_handles_.size() - sub_pages_) / sub_pages_);
  if (max_online == 0) return 0;
  if (!backend_->EnsureContext().ok()) return 0;
  return TryCoalesceFineToSuperLocked(max_online);
}

size_t TriPoolVMM::CoalesceFineToSuper(size_t max_super) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!initialized_ || !backend_->EnsureContext().ok()) return 0;
  return TryCoalesceFineToSuperLocked(max_super);
}

size_t TriPoolVMM::ReleaseFreeOverflow(size_t target_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!initialized_ || !cfg_.allow_overflow || !backend_->EnsureContext().ok()) {
    return 0;
  }
  size_t released = 0;
  while (released < target_bytes && !free_fine_handles_.empty() &&
         fine_pool_total_ > base_fine_pages_) {
    backend_->ReleasePhysHandle(free_fine_handles_.back(), min_gran_);
    free_fine_handles_.pop_back();
    --fine_pool_total_;
    released += min_gran_;
  }
  while (released < target_bytes && !free_super_handles_.empty() &&
         super_pool_total_ > init_super_handles_) {
    backend_->ReleasePhysHandle(free_super_handles_.back(), super_bytes_);
    free_super_handles_.pop_back();
    --super_pool_total_;
    released += super_bytes_;
  }
  return released;
}

TriPoolVMM::SuperSlot TriPoolVMM::PopFineBundleLocked() {
  SuperSlot s;
  s.fine_hs.reserve(sub_pages_);
  for (size_t j = 0; j < sub_pages_; ++j) {
    s.fine_hs.push_back(free_fine_handles_.back());
    free_fine_handles_.pop_back();
  }
  return s;
}

bool TriPoolVMM::TryGrowSuperHandleLocked(SuperSlot* out) {
  if (!cfg_.allow_overflow || cfg_.max_pool_bytes == 0) return false;
  const uint64_t cur_b =
      super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
  if (cur_b + super_bytes_ > cfg_.max_pool_bytes) return false;
  if (!backend_->IsSimulated() &&
      backend_->DriverFreeOverflowBytes() < super_bytes_) {
    return false;
  }
  uint64_t h = 0;
  if (!backend_->CreatePhysHandle(super_bytes_, &h).ok()) return false;
  ++super_pool_total_;
  peak_super_handles_ = std::max(peak_super_handles_, super_pool_total_);
  *out = SuperSlot{h, {}};
  return true;
}

void TriPoolVMM::ReleaseSuperSlotLocked(SuperSlot* slot) {
  if (slot->IsFineBundle()) {
    for (uint64_t fh : slot->fine_hs) free_fine_handles_.push_back(fh);
    slot->fine_hs.clear();
  } else if (slot->super_h) {
    free_super_handles_.push_back(slot->super_h);
    slot->super_h = 0;
  }
}

Status TriPoolVMM::MapSuperSlotLocked(uint64_t slot_va, const SuperSlot& slot,
                                      bool host_access) {
  if (!slot.IsFineBundle()) {
    return backend_->MapRange(slot_va, super_bytes_, slot.super_h, host_access);
  }
  size_t mapped = 0;
  for (size_t j = 0; j < slot.fine_hs.size(); ++j) {
    Status st = backend_->MapRange(slot_va + j * min_gran_, min_gran_,
                                   slot.fine_hs[j], host_access);
    if (!st.ok()) {
      if (mapped > 0) (void)backend_->UnmapRange(slot_va, mapped * min_gran_, host_access);
      return st;
    }
    ++mapped;
  }
  return Status::Ok();
}

Status TriPoolVMM::PopFineHandleLocked(void* stream,
                                       std::unique_lock<std::mutex>* opt_lock,
                                       int32_t exclude_region_id,
                                       uint64_t* out_fh) {
  bool drv_oom = false;
  while (free_fine_handles_.empty()) {
    if (DrainOneQueuedSwapOutLocked(/*allow_online_coalesce=*/false)) continue;
    const uint64_t cur_b =
        super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
    const bool within_cap =
        cfg_.allow_overflow && cfg_.max_pool_bytes > 0 &&
        (cur_b + min_gran_) <= cfg_.max_pool_bytes;
    const size_t reserved_super = MissingExpertHandlesLocked(false);
    if (!free_super_handles_.empty() &&
        free_super_handles_.size() > reserved_super) {
      Status st = CarveOneSuperHandleLocked();
      if (!st.ok()) return st;
      break;
    }
    if (opt_lock && HasFinishingSwapLocked()) {
      cv_ready_.wait(*opt_lock, [&] {
        return !initialized_ || stop_streamer_ || !HasFinishingSwapLocked();
      });
      if (!initialized_ || stop_streamer_) {
        return Status::Runtime("TriPoolVMM shutting down");
      }
      continue;
    }
    bool can_grow = within_cap && !drv_oom;
    if (can_grow && !backend_->IsSimulated() &&
        TotalEvictableThinkingPagesLocked(exclude_region_id) > 0 &&
        backend_->DriverFreeOverflowBytes() < min_gran_) {
      can_grow = false;
    }
    if (can_grow) {
      uint64_t fh = 0;
      Status st = backend_->CreatePhysHandle(min_gran_, &fh);
      if (st.ok()) {
        free_fine_handles_.push_back(fh);
        ++fine_pool_total_;
        break;
      }
      if (st.is_oom()) {
        drv_oom = true;
      } else {
        return st;
      }
    }
    // Unified physical-cost reclamation order (zero regime toggles):
    // 1. Carve any non-pinned free super-handle.
    // 2. Drop-Clean tail read-only expert layer (~2 ms, zero D2H).
    // 3. Demand-driven LRU reclamation of thinking KV pages.
    const size_t pinned_reserved = MissingExpertHandlesLocked(true);
    if (free_super_handles_.size() > pinned_reserved) {
      Status st = CarveOneSuperHandleLocked();
      if (!st.ok()) return st;
      break;
    }
    if (EvictOneTailExpertLocked(stream, /*for_kv=*/true, -1)) {
      continue;
    }
    if (EvictOneThinkingKvLocked(stream, exclude_region_id, false)) {
      continue;
    }
    const uint64_t post_b =
        super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
    const bool over_cap =
        cfg_.max_pool_bytes > 0 && (post_b + min_gran_) > cfg_.max_pool_bytes;
    if (!cfg_.allow_overflow || over_cap || drv_oom) {
      return Status::Oom("TriPoolVMM physical pool exhausted for KV page");
    }
    uint64_t fh = 0;
    Status st = backend_->CreatePhysHandle(min_gran_, &fh);
    if (!st.ok()) return st;
    free_fine_handles_.push_back(fh);
    ++fine_pool_total_;
    break;
  }
  *out_fh = free_fine_handles_.back();
  free_fine_handles_.pop_back();
  return Status::Ok();
}

Status TriPoolVMM::AcquireSuperSlotLocked(
    void* stream, bool for_kv, int exclude_expert_id,
    std::unique_lock<std::mutex>* opt_lock, bool for_transient, SuperSlot* out) {
  const bool allow_base_bundle =
      for_transient || !cfg_.allow_overflow || cfg_.max_pool_bytes > 0;
  SuperSlot grown;
  while (true) {
    if (!free_super_handles_.empty()) {
      *out = SuperSlot{free_super_handles_.back(), {}};
      free_super_handles_.pop_back();
      return Status::Ok();
    }
    if (free_fine_handles_.size() >= base_fine_pages_ + sub_pages_) {
      *out = PopFineBundleLocked();
      return Status::Ok();
    }
    if (for_transient && TryGrowSuperHandleLocked(&grown)) {
      *out = std::move(grown);
      return Status::Ok();
    }
    if (DrainOneQueuedSwapOutLocked()) continue;
    if (opt_lock && HasFinishingSwapLocked()) {
      cv_ready_.wait(*opt_lock, [&] {
        return !initialized_ || stop_streamer_ || !HasFinishingSwapLocked();
      });
      if (!initialized_ || stop_streamer_) {
        return Status::Runtime("TriPoolVMM shutting down");
      }
      continue;
    }
    if (TryGrowSuperHandleLocked(&grown)) {
      *out = std::move(grown);
      return Status::Ok();
    }
    if (for_transient && free_fine_handles_.size() >= sub_pages_) {
      *out = PopFineBundleLocked();
      return Status::Ok();
    }
    if (for_transient &&
        (free_fine_handles_.size() + TotalEvictableThinkingPagesLocked() >=
         sub_pages_) &&
        EvictOneThinkingKvLocked(stream, -1)) {
      continue;
    }
    if (EvictOneTailExpertLocked(stream, for_kv, exclude_expert_id)) continue;
    if (allow_base_bundle && free_fine_handles_.size() >= sub_pages_) {
      *out = PopFineBundleLocked();
      return Status::Ok();
    }
    if (allow_base_bundle &&
        (cfg_.allow_overflow ||
         free_fine_handles_.size() + TotalEvictableThinkingPagesLocked() >=
             sub_pages_) &&
        EvictOneThinkingKvLocked(stream, -1)) {
      continue;
    }
    if (allow_base_bundle && opt_lock) {
      void* kv_stream = (stream == h2d_stream_) ? nullptr : stream;
      if (ReclaimThinkingKvLocked(super_bytes_, true, nullptr, 0, kv_stream,
                                  *opt_lock) > 0) {
        continue;
      }
    }
    break;
  }

  if (!cfg_.allow_overflow) {
    return Status::Oom("TriPoolVMM super-handle pool exhausted");
  }
  const uint64_t cur_b =
      super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
  if (cfg_.max_pool_bytes > 0 && cur_b + super_bytes_ > cfg_.max_pool_bytes) {
    return Status::Oom("TriPoolVMM reached max_pool_bytes cap");
  }
  uint64_t h = 0;
  Status st = backend_->CreatePhysHandle(super_bytes_, &h);
  if (!st.ok()) return st;
  ++super_pool_total_;
  peak_super_handles_ = std::max(peak_super_handles_, super_pool_total_);
  *out = SuperSlot{h, {}};
  return Status::Ok();
}

// ==================== Arena 2: Scoped Transient ====================

void TriPoolVMM::ScopeBegin() {
  std::lock_guard<std::mutex> lock(mu_);
  ++scope_depth_;
  transient_experts_synced_ = false;
  transient_synced_stream_ = nullptr;
}

Status TriPoolVMM::ScopeEnd(void* stream) {
  std::lock_guard<std::mutex> lock(mu_);
  if (scope_depth_ > 0) --scope_depth_;
  transient_experts_synced_ = false;
  transient_synced_stream_ = nullptr;
  if (scope_depth_ == 0 && transient_live_allocs_.empty() &&
      !transient_mapped_slots_.empty()) {
    Status st = backend_->EnsureContext();
    if (!st.ok()) return st;
    return BulkUnmapTransientLocked(stream);
  }
  return Status::Ok();
}

void* TriPoolVMM::AllocTransientFromIterLocked(
    std::map<size_t, size_t>::iterator it, size_t aligned) {
  const size_t off = it->first;
  const size_t sz = it->second;
  transient_free_blocks_.erase(it);
  if (sz > aligned) transient_free_blocks_[off + aligned] = sz - aligned;
  transient_live_allocs_[off] = aligned;
  return reinterpret_cast<void*>(transient_va_ + off);
}

void TriPoolVMM::InsertCoalesceTransientLocked(size_t off, size_t sz) {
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

Status TriPoolVMM::ExtendTransientLocked(
    size_t add_handles, void* stream, std::unique_lock<std::mutex>* opt_lock) {
  if (add_handles == 0) return Status::Ok();
  const size_t add_bytes = add_handles * super_bytes_;
  auto avail_before_evict = [&]() -> size_t {
    size_t avail =
        free_super_handles_.size() + (free_fine_handles_.size() / sub_pages_);
    if (cfg_.allow_overflow && cfg_.max_pool_bytes > 0) {
      const uint64_t cur_b =
          super_pool_total_ * super_bytes_ + fine_pool_total_ * min_gran_;
      if (cfg_.max_pool_bytes > cur_b) {
        uint64_t grow = cfg_.max_pool_bytes - cur_b;
        if (!backend_->IsSimulated()) {
          grow = std::min(grow, backend_->DriverFreeOverflowBytes());
        }
        avail += static_cast<size_t>(grow / super_bytes_);
      }
    }
    return avail +
           ((free_fine_handles_.size() % sub_pages_) +
            TotalEvictableThinkingPagesLocked()) /
               sub_pages_;
  };

  if (avail_before_evict() < add_handles) {
    while (avail_before_evict() < add_handles && DrainOneQueuedSwapOutLocked()) {
    }
    if (opt_lock && avail_before_evict() < add_handles &&
        HasFinishingSwapLocked()) {
      cv_ready_.wait(*opt_lock, [&] {
        return !initialized_ || stop_streamer_ || !HasFinishingSwapLocked();
      });
      if (!initialized_ || stop_streamer_) return Status::Runtime("shutting down");
    }
    const size_t avail_now = avail_before_evict();
    if (avail_now < add_handles) {
      EvictTailExpertsBatchLocked(add_handles - avail_now, stream, false, -1);
    }
  }

  std::vector<SuperSlot> acquired;
  acquired.reserve(add_handles);
  Status st = Status::Ok();
  for (size_t i = 0; i < add_handles; ++i) {
    SuperSlot sl;
    st = AcquireSuperSlotLocked(stream, false, -1, opt_lock, true, &sl);
    if (!st.ok()) break;
    acquired.push_back(std::move(sl));
  }
  if (!st.ok() || !initialized_ || stop_streamer_) {
    for (auto& s : acquired) ReleaseSuperSlotLocked(&s);
    return st.ok() ? Status::Runtime("shutting down") : st;
  }
  const size_t start_idx = transient_mapped_slots_.size();
  if (start_idx + add_handles > transient_va_handles_) {
    for (auto& s : acquired) ReleaseSuperSlotLocked(&s);
    return Status::Oom("Transient VA exhausted");
  }
  const size_t old_end = start_idx * super_bytes_;
  size_t mapped = 0;
  for (size_t i = 0; i < add_handles; ++i) {
    st = MapSuperSlotLocked(transient_va_ + (start_idx + i) * super_bytes_,
                            acquired[i], true);
    if (!st.ok()) break;
    ++mapped;
  }
  if (st.ok()) {
    st = backend_->SetAccessRw(transient_va_ + old_end, add_bytes, true);
  }
  if (!st.ok()) {
    if (mapped > 0) {
      (void)backend_->UnmapRange(transient_va_ + old_end, mapped * super_bytes_,
                                 true);
    }
    for (auto& s : acquired) ReleaseSuperSlotLocked(&s);
    return st;
  }
  for (auto& s : acquired) transient_mapped_slots_.push_back(std::move(s));
  transient_peak_handles_ = std::max(
      transient_peak_handles_,
      static_cast<uint64_t>(transient_mapped_slots_.size()));
  InsertCoalesceTransientLocked(old_end, add_bytes);
  return Status::Ok();
}

Status TriPoolVMM::BulkUnmapTransientLocked(void* stream) {
  Status st = backend_->SyncStream(stream);
  if (!st.ok()) return st;
  st = backend_->UnmapRange(
      transient_va_, transient_mapped_slots_.size() * super_bytes_, true);
  if (!st.ok()) return st;
  for (auto& s : transient_mapped_slots_) ReleaseSuperSlotLocked(&s);
  transient_mapped_slots_.clear();
  transient_free_blocks_.clear();
  TryCoalesceOnlineLocked();
  return Status::Ok();
}

Status TriPoolVMM::TransientAlloc(ssize_t req_size, void* stream,
                                  void** out_ptr) {
  if (!out_ptr) return Status::InvalidArg("null out_ptr");
  *out_ptr = nullptr;
  if (req_size <= 0) return Status::Ok();
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;
  const size_t aligned = AlignUp(static_cast<size_t>(req_size), 512);

  auto find_best = [&]() {
    auto best = transient_free_blocks_.end();
    for (auto it = transient_free_blocks_.begin();
         it != transient_free_blocks_.end(); ++it) {
      if (it->second >= aligned &&
          (best == transient_free_blocks_.end() || it->second < best->second)) {
        best = it;
      }
    }
    return best;
  };

  auto it = find_best();
  if (it != transient_free_blocks_.end()) {
    *out_ptr = AllocTransientFromIterLocked(it, aligned);
    return Status::Ok();
  }
  const size_t mapped_end = transient_mapped_slots_.size() * super_bytes_;
  size_t trailing_free = 0;
  if (!transient_free_blocks_.empty()) {
    auto last = std::prev(transient_free_blocks_.end());
    if (last->first + last->second == mapped_end) trailing_free = last->second;
  }
  const size_t deficit = (aligned > trailing_free) ? (aligned - trailing_free) : 0;
  const size_t add_h = (deficit + super_bytes_ - 1) / super_bytes_;
  st = ExtendTransientLocked(std::max<size_t>(1, add_h), stream, &lock);
  if (!st.ok()) return st;
  it = find_best();
  if (it == transient_free_blocks_.end()) return Status::Oom("transient alloc failed");
  *out_ptr = AllocTransientFromIterLocked(it, aligned);
  return Status::Ok();
}

void TriPoolVMM::TransientFree(void* ptr, ssize_t, void* stream) {
  if (!ptr) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (!initialized_) return;
  const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  if (addr < transient_va_) return;
  const size_t off = static_cast<size_t>(addr - transient_va_);
  auto it = transient_live_allocs_.find(off);
  if (it == transient_live_allocs_.end()) return;
  const size_t sz = it->second;
  transient_live_allocs_.erase(it);
  InsertCoalesceTransientLocked(off, sz);
  if (scope_depth_ == 0 && transient_live_allocs_.empty() &&
      !transient_mapped_slots_.empty()) {
    if (backend_->EnsureContext().ok()) (void)BulkUnmapTransientLocked(stream);
  }
}

// ==================== Arena 1: KV Regions & Session Swap ====================

Status TriPoolVMM::WaitRegionSwapFinishingLocked(
    int32_t region_id, uint64_t alloc_seq, std::unique_lock<std::mutex>& lock) {
  if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size()) {
    return Status::InvalidArg("invalid region_id");
  }
  if (kv_regions_[static_cast<size_t>(region_id)].state ==
      KvState::kSwapFinishing) {
    cv_ready_.wait(lock, [&] {
      if (!initialized_ || stop_streamer_) return true;
      if (static_cast<size_t>(region_id) >= kv_regions_.size()) return true;
      const auto& r = kv_regions_[static_cast<size_t>(region_id)];
      return !r.active || r.alloc_seq != alloc_seq ||
             r.state != KvState::kSwapFinishing;
    });
  }
  if (!initialized_ || stop_streamer_ || !backend_) {
    return Status::Runtime("TriPoolVMM shutting down");
  }
  return Status::Ok();
}

void TriPoolVMM::SetRegionStateLocked(KvRegion& reg,
                                      KvState new_state) noexcept {
  const bool was_non_res = (reg.state != KvState::kResident);
  const bool is_non_res = (new_state != KvState::kResident);
  reg.state = new_state;
  if (was_non_res != is_non_res) {
    if (is_non_res) {
      kv_swapped_regions_total_.fetch_add(1, std::memory_order_release);
    } else {
      uint64_t cur = kv_swapped_regions_total_.load(std::memory_order_relaxed);
      while (cur > 0 && !kv_swapped_regions_total_.compare_exchange_weak(
                            cur, cur - 1, std::memory_order_release,
                            std::memory_order_relaxed)) {
      }
    }
    if (reg.session_id != 0) {
      if (auto it = kv_sessions_.find(reg.session_id); it != kv_sessions_.end()) {
        if (is_non_res) {
          ++it->second.swapped_region_count;
        } else if (it->second.swapped_region_count > 0) {
          --it->second.swapped_region_count;
        }
      }
    }
  }
}

Status TriPoolVMM::AcquireHostPinnedLocked(size_t min_bytes, void** out_ptr,
                                           size_t* out_cap) {
  const size_t cap = AlignUp(std::max<size_t>(4096, min_bytes), min_gran_);
  auto it = free_host_blocks_.lower_bound(cap);
  if (it != free_host_blocks_.end() && !it->second.empty()) {
    void* p = it->second.back();
    it->second.pop_back();
    const size_t blk_cap = it->first;
    if (it->second.empty()) free_host_blocks_.erase(it);
    if (free_host_pinned_bytes_ >= blk_cap) free_host_pinned_bytes_ -= blk_cap;
    *out_ptr = p;
    *out_cap = blk_cap;
    return Status::Ok();
  }
  void* p = nullptr;
  Status st = backend_->AllocHostPinned(cap, &p);
  if (!st.ok()) return st;
  *out_ptr = p;
  *out_cap = cap;
  return Status::Ok();
}

void TriPoolVMM::ReleaseHostPinnedLocked(void* ptr, size_t cap) {
  if (!ptr || cap == 0) return;
  free_host_blocks_[cap].push_back(ptr);
  free_host_pinned_bytes_ += cap;
  TrimIdleHostPinnedLocked(kMaxIdleHostPinnedBytes);
}

void TriPoolVMM::TrimIdleHostPinnedLocked(size_t max_idle_bytes) {
  while (free_host_pinned_bytes_ > max_idle_bytes && !free_host_blocks_.empty()) {
    auto it = std::prev(free_host_blocks_.end());
    void* p = it->second.back();
    it->second.pop_back();
    const size_t cap = it->first;
    if (it->second.empty()) free_host_blocks_.erase(it);
    if (free_host_pinned_bytes_ >= cap) free_host_pinned_bytes_ -= cap;
    backend_->FreeHostPinned(p);
  }
}

Status TriPoolVMM::FinalizeSwapOutLocked(KvRegion& reg, size_t n_pages,
                                         size_t copy_bytes,
                                         bool allow_online_coalesce) {
  if (!reg.handles.empty()) {
    Status st =
        backend_->UnmapRange(reg.va_base, reg.handles.size() * min_gran_, true);
    if (!st.ok()) return st;
    for (uint64_t fh : reg.handles) free_fine_handles_.push_back(fh);
    if (kv_mapped_pages_ >= reg.handles.size()) {
      kv_mapped_pages_ -= reg.handles.size();
    }
    reg.handles.clear();
  }
  reg.swapped_pages = n_pages;
  reg.swapped_valid_bytes = copy_bytes;
  kv_swapped_pages_ += n_pages;
  ++kv_swap_outs_;
  kv_swap_d2h_bytes_ += copy_bytes;
  SetRegionStateLocked(reg, KvState::kSwapped);
  if (allow_online_coalesce) TryCoalesceOnlineLocked();
  return Status::Ok();
}

Status TriPoolVMM::SubmitSwapOutLocked(int32_t region_id, KvRegion& reg,
                                       size_t valid_bytes,
                                       void* compute_stream) {
  if (!reg.active || reg.state != KvState::kResident || reg.handles.empty()) {
    return Status::Ok();
  }
  const size_t n_pages = reg.handles.size();
  const size_t mapped_b = n_pages * min_gran_;
  const size_t copy_b =
      (valid_bytes > 0 && valid_bytes <= mapped_b) ? valid_bytes : mapped_b;

  if (!reg.swap_host_pinned || reg.swap_cap_bytes < copy_b) {
    if (reg.swap_host_pinned) {
      if (reg.swap_event) (void)backend_->SyncEvent(reg.swap_event);
      ReleaseHostPinnedLocked(reg.swap_host_pinned, reg.swap_cap_bytes);
      reg.swap_host_pinned = nullptr;
      reg.swap_cap_bytes = 0;
    }
    Status st =
        AcquireHostPinnedLocked(copy_b, &reg.swap_host_pinned, &reg.swap_cap_bytes);
    if (!st.ok()) return st;
  }
  if (!reg.swap_event) {
    Status st = backend_->CreateEvent(&reg.swap_event);
    if (!st.ok()) return st;
  }
  auto bridge_stream = [&](void* src_stream) -> Status {
    if (!src_stream) return Status::Ok();
    if (!compute_bridge_event_) {
      Status bst = backend_->CreateEvent(&compute_bridge_event_);
      if (!bst.ok()) return bst;
    }
    Status bst = backend_->RecordEvent(compute_bridge_event_, src_stream);
    if (!bst.ok()) return bst;
    return backend_->StreamWaitEvent(swap_stream_, compute_bridge_event_);
  };
  {
    Status bst = bridge_stream(compute_stream);
    if (!bst.ok()) return bst;
    void* evict_stream = reg.evictable_stream_u64
                             ? reinterpret_cast<void*>(reg.evictable_stream_u64)
                             : nullptr;
    if (evict_stream && evict_stream != compute_stream) {
      bst = bridge_stream(evict_stream);
      if (!bst.ok()) return bst;
    }
  }
  Status st = backend_->MemcpyD2hAsync(reg.swap_host_pinned, reg.va_base, copy_b,
                                       swap_stream_);
  if (!st.ok()) return st;
  st = backend_->RecordEvent(reg.swap_event, swap_stream_);
  if (!st.ok()) return st;

  reg.swapped_pages = n_pages;
  reg.swapped_valid_bytes = copy_b;
  reg.evictable = false;
  ++reg.generation;
  SetRegionStateLocked(reg, KvState::kSwapQueued);
  swap_reap_queue_.push_back(SwapReapJob{region_id, reg.generation});
  cv_req_.notify_one();
  return Status::Ok();
}

bool TriPoolVMM::HasFinishingSwapLocked() const noexcept {
  for (const auto& r : kv_regions_) {
    if (r.active && r.state == KvState::kSwapFinishing) return true;
  }
  return false;
}

bool TriPoolVMM::DrainOneQueuedSwapOutLocked(bool allow_online_coalesce) {
  while (!swap_reap_queue_.empty()) {
    const SwapReapJob job = swap_reap_queue_.front();
    swap_reap_queue_.pop_front();
    if (job.region_id < 0 ||
        static_cast<size_t>(job.region_id) >= kv_regions_.size()) {
      continue;
    }
    auto& reg = kv_regions_[static_cast<size_t>(job.region_id)];
    if (!reg.active || reg.generation != job.generation ||
        reg.state != KvState::kSwapQueued) {
      continue;
    }
    if (reg.swap_event && !backend_->SyncEvent(reg.swap_event).ok()) {
      SetRegionStateLocked(reg, KvState::kResident);
      continue;
    }
    if (!FinalizeSwapOutLocked(reg, reg.swapped_pages, reg.swapped_valid_bytes,
                               allow_online_coalesce)
             .ok()) {
      SetRegionStateLocked(reg, KvState::kResident);
      continue;
    }
    return true;
  }
  return false;
}

void TriPoolVMM::CancelQueuedSwapOutLocked(KvRegion& reg, void* target_stream) {
  if (reg.swap_event) {
    if (target_stream) {
      (void)backend_->StreamWaitEvent(target_stream, reg.swap_event);
    } else {
      (void)backend_->SyncEvent(reg.swap_event);
    }
  }
  ++reg.generation;
  SetRegionStateLocked(reg, KvState::kResident);
}

Status TriPoolVMM::SwapInRegionLocked(int32_t region_id, void* target_stream,
                                      std::unique_lock<std::mutex>* opt_lock,
                                      bool defer_event_sync,
                                      bool* out_submitted_h2d) {
  auto& reg0 = kv_regions_[static_cast<size_t>(region_id)];
  if (!reg0.active || reg0.state != KvState::kSwapped) return Status::Ok();
  const size_t n_pages = std::max<size_t>(1, reg0.swapped_pages);
  const size_t copy_b = reg0.swapped_valid_bytes;
  const uint64_t alloc_seq = reg0.alloc_seq;

  std::vector<uint64_t> new_handles;
  new_handles.reserve(n_pages);
  Status st = Status::Ok();
  for (size_t i = 0; i < n_pages; ++i) {
    uint64_t fh = 0;
    st = PopFineHandleLocked(target_stream, opt_lock, region_id, &fh);
    if (!st.ok()) break;
    new_handles.push_back(fh);
  }
  if (!st.ok() || !initialized_ || stop_streamer_) {
    for (uint64_t fh : new_handles) free_fine_handles_.push_back(fh);
    return st.ok() ? Status::Runtime("shutting down") : st;
  }
  auto& reg = kv_regions_[static_cast<size_t>(region_id)];
  if (!reg.active || reg.alloc_seq != alloc_seq || reg.state != KvState::kSwapped) {
    for (uint64_t fh : new_handles) free_fine_handles_.push_back(fh);
    return Status::Ok();
  }

  size_t mapped = 0;
  for (size_t i = 0; i < n_pages; ++i) {
    st = backend_->MapRange(reg.va_base + i * min_gran_, min_gran_,
                            new_handles[i], true);
    if (!st.ok()) break;
    ++mapped;
  }
  if (st.ok()) st = backend_->SetAccessRw(reg.va_base, n_pages * min_gran_, true);
  if (st.ok() && copy_b > 0 && reg.swap_host_pinned) {
    st = backend_->MemcpyH2dAsync(reg.va_base, reg.swap_host_pinned, copy_b,
                                  swap_stream_);
    if (st.ok() && out_submitted_h2d) *out_submitted_h2d = true;
    if (st.ok() && !defer_event_sync) {
      if (target_stream) {
        if (!reg.swap_event) st = backend_->CreateEvent(&reg.swap_event);
        if (st.ok()) st = backend_->RecordEvent(reg.swap_event, swap_stream_);
        if (st.ok()) st = backend_->StreamWaitEvent(target_stream, reg.swap_event);
      } else {
        st = backend_->SyncStream(swap_stream_);
      }
    }
  }
  if (!st.ok()) {
    if (mapped > 0) (void)backend_->UnmapRange(reg.va_base, mapped * min_gran_, true);
    for (uint64_t fh : new_handles) free_fine_handles_.push_back(fh);
    return st;
  }

  reg.handles = std::move(new_handles);
  kv_mapped_pages_ += n_pages;
  if (kv_swapped_pages_ >= reg.swapped_pages) kv_swapped_pages_ -= reg.swapped_pages;
  reg.swapped_pages = 0;
  reg.swapped_valid_bytes = 0;
  ++kv_swap_ins_;
  kv_swap_h2d_bytes_ += copy_b;
  SetRegionStateLocked(reg, KvState::kResident);
  return Status::Ok();
}

size_t TriPoolVMM::TotalEvictableThinkingPagesLocked(
    int32_t exclude_region_id) const {
  size_t total = 0;
  for (size_t i = 0; i < kv_regions_.size(); ++i) {
    const auto& r = kv_regions_[i];
    if (!r.active || static_cast<int32_t>(i) == exclude_region_id ||
        r.state != KvState::kResident || !r.evictable || r.handles.empty()) {
      continue;
    }
    if (r.session_id != 0) {
      auto sit = kv_sessions_.find(r.session_id);
      if (sit != kv_sessions_.end() && sit->second.pinned_active) continue;
    }
    total += r.handles.size();
  }
  return total;
}

bool TriPoolVMM::EvictOneThinkingKvLocked(void* caller_stream,
                                          int32_t exclude_region_id,
                                          bool allow_online_coalesce) {
  int32_t victim_id = -1;
  uint64_t best_seq = UINT64_MAX;
  for (size_t i = 0; i < kv_regions_.size(); ++i) {
    const auto& r = kv_regions_[i];
    if (!r.active || static_cast<int32_t>(i) == exclude_region_id ||
        r.state != KvState::kResident || !r.evictable || r.handles.empty()) {
      continue;
    }
    if (r.session_id != 0) {
      auto sit = kv_sessions_.find(r.session_id);
      if (sit != kv_sessions_.end() && sit->second.pinned_active) continue;
    }
    if (r.evictable_seq < best_seq) {
      best_seq = r.evictable_seq;
      victim_id = static_cast<int32_t>(i);
    }
  }
  if (victim_id < 0) return false;
  auto& reg = kv_regions_[static_cast<size_t>(victim_id)];
  void* strm = reg.evictable_stream_u64
                   ? reinterpret_cast<void*>(reg.evictable_stream_u64)
                   : caller_stream;
  if (!SubmitSwapOutLocked(victim_id, reg, reg.evictable_valid_bytes, strm).ok()) {
    return false;
  }
  return DrainOneQueuedSwapOutLocked(allow_online_coalesce);
}

void TriPoolVMM::FlushSwapsLocked(std::unique_lock<std::mutex>& lock) {
  while (initialized_ && !stop_streamer_ && DrainOneQueuedSwapOutLocked()) {
  }
  cv_ready_.wait(lock, [&] {
    return !initialized_ || stop_streamer_ || !HasFinishingSwapLocked();
  });
}

size_t TriPoolVMM::ReclaimThinkingKvLocked(
    size_t target_bytes, bool sync, const uint64_t* exclude_sessions,
    size_t n_excludes, void* stream, std::unique_lock<std::mutex>& lock) {
  if (target_bytes == 0 || !initialized_) return 0;
  std::unordered_set<uint64_t> excludes;
  if (exclude_sessions) {
    excludes.insert(exclude_sessions, exclude_sessions + n_excludes);
  }
  struct ReclaimCand {
    int tier;
    uint64_t last_access_ns;
    uint64_t sid;
  };
  const uint64_t now_ns = MonoNowNs();
  const uint64_t min_idle_ns = static_cast<uint64_t>(
      std::max(0.0, cfg_.kv_swap_min_idle_s) * 1e9);
  std::vector<ReclaimCand> candidates;
  candidates.reserve(kv_sessions_.size());
  for (const auto& [sid, sess] : kv_sessions_) {
    if (sess.pinned_active || excludes.count(sid)) continue;
    const bool idle_ok =
        (min_idle_ns == 0) ||
        (now_ns >= sess.last_access_ns &&
         (now_ns - sess.last_access_ns) >= min_idle_ns);
    const int tier = (sess.thinking && idle_ok) ? 0 : (sess.thinking ? 1 : 2);
    candidates.push_back(ReclaimCand{tier, sess.last_access_ns, sid});
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const ReclaimCand& a, const ReclaimCand& b) {
              if (a.tier != b.tier) return a.tier < b.tier;
              if (a.last_access_ns != b.last_access_ns) {
                return a.last_access_ns < b.last_access_ns;
              }
              return a.sid < b.sid;
            });

  size_t reclaimed = 0;
  for (const auto& cand : candidates) {
    const uint64_t sid = cand.sid;
    if (reclaimed >= target_bytes) break;
    auto sit = kv_sessions_.find(sid);
    if (sit == kv_sessions_.end()) continue;
    std::vector<int32_t> rids(sit->second.region_ids.begin(),
                              sit->second.region_ids.end());
    std::sort(rids.begin(), rids.end());
    for (int32_t rid : rids) {
      if (reclaimed >= target_bytes) break;
      if (rid < 0 || static_cast<size_t>(rid) >= kv_regions_.size()) continue;
      auto& reg = kv_regions_[static_cast<size_t>(rid)];
      if (!reg.active || reg.state != KvState::kResident || reg.handles.empty()) {
        continue;
      }
      const size_t reg_bytes = reg.handles.size() * min_gran_;
      const size_t valid_b =
          reg.evictable_valid_bytes > 0 ? reg.evictable_valid_bytes : reg_bytes;
      if (SubmitSwapOutLocked(rid, reg, valid_b, stream).ok()) {
        reclaimed += reg_bytes;
      }
    }
  }
  if (sync && reclaimed > 0) FlushSwapsLocked(lock);
  return reclaimed;
}

uint64_t TriPoolVMM::KvSessionCreate() {
  std::lock_guard<std::mutex> lock(mu_);
  const uint64_t sid = next_session_id_++;
  KvSession s;
  s.session_id = sid;
  s.last_access_ns = MonoNowNs();
  kv_sessions_.emplace(sid, std::move(s));
  return sid;
}

void TriPoolVMM::KvSessionDestroy(uint64_t session_id) {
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

void TriPoolVMM::KvSessionSetPinned(uint64_t session_id, bool pinned) {
  if (session_id == 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  auto it = kv_sessions_.find(session_id);
  if (it == kv_sessions_.end()) return;
  it->second.pinned_active = pinned;
  if (pinned) {
    it->second.thinking = false;
    it->second.last_access_ns = MonoNowNs();
    for (int32_t rid : it->second.region_ids) {
      if (rid >= 0 && static_cast<size_t>(rid) < kv_regions_.size()) {
        kv_regions_[static_cast<size_t>(rid)].evictable = false;
      }
    }
  }
}

Status TriPoolVMM::KvSessionMarkActive(uint64_t session_id, void* stream) {
  if (session_id == 0) return Status::Ok();
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  auto sit = kv_sessions_.find(session_id);
  if (sit == kv_sessions_.end()) return Status::InvalidArg("unknown session_id");

  const bool prev_pinned = sit->second.pinned_active;
  const bool prev_thinking = sit->second.thinking;
  sit->second.pinned_active = true;
  sit->second.thinking = false;
  sit->second.last_access_ns = MonoNowNs();

  struct Target { int32_t rid; uint64_t alloc_seq; };
  std::vector<Target> targets;
  size_t need_bytes = 0;
  for (int32_t rid : sit->second.region_ids) {
    if (rid < 0 || static_cast<size_t>(rid) >= kv_regions_.size()) continue;
    auto& reg = kv_regions_[static_cast<size_t>(rid)];
    if (!reg.active) continue;
    reg.evictable = false;
    if (reg.state != KvState::kResident) {
      targets.push_back(Target{rid, reg.alloc_seq});
      need_bytes += std::max<size_t>(1, reg.swapped_pages) * min_gran_;
    }
  }
  if (targets.empty()) return Status::Ok();

  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;
  const size_t wm = WatermarkReclaimTargetLocked(false, need_bytes);
  if (wm > 0) ReclaimThinkingKvLocked(wm, false, &session_id, 1, stream, lock);

  std::sort(targets.begin(), targets.end(),
            [](const Target& a, const Target& b) { return a.rid < b.rid; });
  struct Restored {
    int32_t rid;
    uint64_t alloc_seq;
    size_t prev_valid;
  };
  bool any_h2d = false;
  std::vector<Restored> restored;
  for (const auto& t : targets) {
    st = WaitRegionSwapFinishingLocked(t.rid, t.alloc_seq, lock);
    if (!st.ok()) break;
    if (!initialized_ || stop_streamer_ || !backend_) {
      st = Status::Runtime("shutting down");
      break;
    }
    auto& reg = kv_regions_[static_cast<size_t>(t.rid)];
    if (!reg.active || reg.alloc_seq != t.alloc_seq) continue;
    if (reg.state == KvState::kSwapQueued) {
      CancelQueuedSwapOutLocked(reg, stream);
    } else if (reg.state == KvState::kSwapped) {
      const size_t prev_valid = reg.swapped_valid_bytes;
      bool did_h2d = false;
      st = SwapInRegionLocked(t.rid, stream, &lock, /*defer_event_sync=*/true,
                              &did_h2d);
      if (st.is_oom()) {
        const size_t rec = ReclaimThinkingKvLocked(
            std::max(min_gran_, need_bytes), true, &session_id, 1, stream, lock);
        if (rec > 0) {
          st = SwapInRegionLocked(t.rid, stream, &lock, true, &did_h2d);
        }
      }
      if (!st.ok()) break;
      if (did_h2d) any_h2d = true;
      restored.push_back(Restored{t.rid, t.alloc_seq, prev_valid});
    }
  }
  if (!st.ok()) {
    if (any_h2d && backend_ && swap_stream_) (void)backend_->SyncStream(swap_stream_);
    for (const auto& r : restored) {
      if (r.rid >= 0 && static_cast<size_t>(r.rid) < kv_regions_.size()) {
        auto& reg_r = kv_regions_[static_cast<size_t>(r.rid)];
        if (reg_r.active && reg_r.alloc_seq == r.alloc_seq &&
            reg_r.session_id == session_id) {
          (void)SubmitSwapOutLocked(r.rid, reg_r, r.prev_valid, stream);
        }
      }
    }
    if (auto it = kv_sessions_.find(session_id); it != kv_sessions_.end()) {
      it->second.pinned_active = prev_pinned;
      it->second.thinking = prev_thinking;
    }
    return st;
  }
  if (any_h2d) {
    if (stream) {
      if (!session_swap_event_) st = backend_->CreateEvent(&session_swap_event_);
      if (st.ok()) st = backend_->RecordEvent(session_swap_event_, swap_stream_);
      if (st.ok()) st = backend_->StreamWaitEvent(stream, session_swap_event_);
    } else {
      st = backend_->SyncStream(swap_stream_);
    }
  }
  return st;
}

size_t TriPoolVMM::KvSessionMarkThinking(
    uint64_t session_id, const int32_t* region_ids, const size_t* valid_bytes,
    size_t num_regions, bool trigger_watermark, void* stream) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return 0;
  if (session_id != 0) {
    if (auto it = kv_sessions_.find(session_id); it != kv_sessions_.end()) {
      it->second.pinned_active = false;
      it->second.thinking = true;
    }
  }
  for (size_t i = 0; i < num_regions && region_ids; ++i) {
    const int32_t rid = region_ids[i];
    if (rid < 0 || static_cast<size_t>(rid) >= kv_regions_.size()) continue;
    auto& reg = kv_regions_[static_cast<size_t>(rid)];
    if (!reg.active || reg.state != KvState::kResident) continue;
    reg.evictable = true;
    reg.evictable_valid_bytes =
        valid_bytes ? valid_bytes[i] : (reg.handles.size() * min_gran_);
    reg.evictable_seq = ++evictable_clock_;
    reg.evictable_stream_u64 = reinterpret_cast<uint64_t>(stream);
  }
  if (!trigger_watermark) return 0;
  const size_t wm = WatermarkReclaimTargetLocked(false, 0);
  if (wm == 0 || !backend_->EnsureContext().ok()) return 0;
  return ReclaimThinkingKvLocked(wm, false, nullptr, 0, stream, lock);
}

bool TriPoolVMM::KvSessionAnySwapped(uint64_t session_id) {
  if (kv_swapped_regions_total_.load(std::memory_order_acquire) == 0) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  auto it = kv_sessions_.find(session_id);
  return it != kv_sessions_.end() && it->second.swapped_region_count > 0;
}

size_t TriPoolVMM::ReclaimThinkingKv(size_t target_bytes, bool sync,
                                     const uint64_t* exclude_sessions,
                                     size_t n_excludes, void* stream) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_ || !backend_->EnsureContext().ok()) return 0;
  return ReclaimThinkingKvLocked(target_bytes, sync, exclude_sessions,
                                 n_excludes, stream, lock);
}

size_t TriPoolVMM::MaybeEvictWatermark(bool sync,
                                       const uint64_t* exclude_sessions,
                                       size_t n_excludes,
                                       size_t extra_needed_bytes, bool for_dit,
                                       void* stream) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_ || !backend_->EnsureContext().ok()) return 0;
  const size_t wm = WatermarkReclaimTargetLocked(for_dit, extra_needed_bytes);
  return (wm > 0) ? ReclaimThinkingKvLocked(wm, sync, exclude_sessions,
                                            n_excludes, stream, lock)
                  : 0;
}

Status TriPoolVMM::KvRegionAlloc(size_t max_va_bytes, uint64_t session_id,
                                 int32_t* out_region_id) {
  if (!out_region_id) return Status::InvalidArg("null out_region_id");
  std::lock_guard<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;
  const size_t cap = AlignUp(std::max(min_gran_, max_va_bytes), min_gran_);
  uint64_t va = 0;
  st = backend_->ReserveVa(cap, min_gran_, &va);
  if (!st.ok()) return st;

  int32_t rid = -1;
  if (!kv_free_regions_.empty()) {
    rid = kv_free_regions_.back();
    kv_free_regions_.pop_back();
    kv_regions_[static_cast<size_t>(rid)] = KvRegion{};
  } else {
    rid = static_cast<int32_t>(kv_regions_.size());
    kv_regions_.emplace_back();
  }
  auto& reg = kv_regions_[static_cast<size_t>(rid)];
  reg.va_base = va;
  reg.cap_bytes = cap;
  reg.session_id = session_id;
  reg.alloc_seq = next_region_alloc_seq_++;
  reg.active = true;
  if (session_id != 0) {
    if (auto sit = kv_sessions_.find(session_id); sit != kv_sessions_.end()) {
      sit->second.region_ids.insert(rid);
    }
  }
  *out_region_id = rid;
  return Status::Ok();
}

Status TriPoolVMM::KvRegionEnsure(int32_t region_id, size_t needed_bytes,
                                  void* stream, uint64_t* out_va) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size() ||
      !kv_regions_[static_cast<size_t>(region_id)].active) {
    return Status::InvalidArg("invalid kv region_id");
  }
  const uint64_t alloc_seq = kv_regions_[static_cast<size_t>(region_id)].alloc_seq;
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;

  const size_t target_pages =
      (needed_bytes == 0) ? 0 : ((needed_bytes + min_gran_ - 1) / min_gran_);

  while (true) {
    st = WaitRegionSwapFinishingLocked(region_id, alloc_seq, lock);
    if (!st.ok()) return st;
    if (!initialized_ || stop_streamer_ || !backend_) {
      return Status::Runtime("shutting down");
    }
    auto& reg = kv_regions_[static_cast<size_t>(region_id)];
    if (!reg.active || reg.alloc_seq != alloc_seq) {
      return Status::InvalidArg("kv region freed concurrently");
    }
    if (reg.state == KvState::kSwapQueued) {
      CancelQueuedSwapOutLocked(reg, stream);
      continue;
    }
    if (reg.state == KvState::kSwapped) {
      st = SwapInRegionLocked(region_id, stream, &lock, false, nullptr);
      if (!st.ok()) return st;
      continue;
    }
    if (target_pages * min_gran_ > reg.cap_bytes) {
      return Status::InvalidArg("KvRegionEnsure exceeds reserved VA capacity");
    }
    const size_t cur_pages = reg.handles.size();
    if (target_pages <= cur_pages) {
      if (out_va) *out_va = reg.va_base;
      return Status::Ok();
    }

    const size_t add = target_pages - cur_pages;
    const uint64_t excl_sid = reg.session_id;
    std::vector<uint64_t> added;
    added.reserve(add);
    st = Status::Ok();
    for (size_t i = 0; i < add; ++i) {
      uint64_t fh = 0;
      st = PopFineHandleLocked(stream, &lock, region_id, &fh);
      if (st.is_oom()) {
        ReclaimThinkingKvLocked((add - i) * min_gran_, true,
                                excl_sid ? &excl_sid : nullptr,
                                excl_sid ? 1 : 0, stream, lock);
        st = PopFineHandleLocked(stream, &lock, region_id, &fh);
      }
      if (!st.ok()) break;
      added.push_back(fh);
    }
    if (!st.ok() || !initialized_ || stop_streamer_ || !backend_) {
      for (uint64_t fh : added) free_fine_handles_.push_back(fh);
      return st.ok() ? Status::Runtime("shutting down") : st;
    }

    auto& reg3 = kv_regions_[static_cast<size_t>(region_id)];
    if (!reg3.active || reg3.alloc_seq != alloc_seq) {
      for (uint64_t fh : added) free_fine_handles_.push_back(fh);
      return Status::InvalidArg("kv region freed concurrently");
    }
    if (reg3.state != KvState::kResident) {
      for (uint64_t fh : added) free_fine_handles_.push_back(fh);
      continue;
    }
    const size_t start_p = reg3.handles.size();
    if (target_pages <= start_p) {
      for (uint64_t fh : added) free_fine_handles_.push_back(fh);
      if (out_va) *out_va = reg3.va_base;
      return Status::Ok();
    }
    const size_t need_now = target_pages - start_p;
    if (need_now < added.size()) {
      for (size_t i = need_now; i < added.size(); ++i) {
        free_fine_handles_.push_back(added[i]);
      }
      added.resize(need_now);
    }
    if ((start_p + added.size()) * min_gran_ > reg3.cap_bytes) {
      for (uint64_t fh : added) free_fine_handles_.push_back(fh);
      return Status::InvalidArg("KvRegionEnsure exceeds reserved VA capacity");
    }
    size_t mapped = 0;
    for (size_t i = 0; i < added.size(); ++i) {
      st = backend_->MapRange(reg3.va_base + (start_p + i) * min_gran_,
                              min_gran_, added[i], true);
      if (!st.ok()) break;
      ++mapped;
    }
    if (st.ok()) {
      st = backend_->SetAccessRw(reg3.va_base + start_p * min_gran_,
                                 added.size() * min_gran_, true);
    }
    if (!st.ok()) {
      if (mapped > 0) {
        (void)backend_->UnmapRange(reg3.va_base + start_p * min_gran_,
                                   mapped * min_gran_, true);
      }
      for (uint64_t fh : added) free_fine_handles_.push_back(fh);
      return st;
    }
    for (uint64_t fh : added) reg3.handles.push_back(fh);
    kv_mapped_pages_ += added.size();
    if (reg3.handles.size() >= target_pages) {
      if (out_va) *out_va = reg3.va_base;
      return Status::Ok();
    }
  }
}

uint64_t TriPoolVMM::KvRegionVa(int32_t region_id) {
  std::lock_guard<std::mutex> lock(mu_);
  if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size() ||
      !kv_regions_[static_cast<size_t>(region_id)].active) {
    return 0;
  }
  return kv_regions_[static_cast<size_t>(region_id)].va_base;
}

size_t TriPoolVMM::KvRegionMappedBytes(int32_t region_id) {
  std::lock_guard<std::mutex> lock(mu_);
  if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size() ||
      !kv_regions_[static_cast<size_t>(region_id)].active) {
    return 0;
  }
  return kv_regions_[static_cast<size_t>(region_id)].handles.size() * min_gran_;
}

Status TriPoolVMM::KvRegionsFreeBatch(const int32_t* region_ids, size_t count,
                                      void* stream) {
  if (count == 0) return Status::Ok();
  if (!region_ids) return Status::InvalidArg("null region_ids");
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;

  bool synced = false;
  for (size_t i = 0; i < count; ++i) {
    const int32_t rid = region_ids[i];
    if (rid < 0 || static_cast<size_t>(rid) >= kv_regions_.size()) continue;
    if (!kv_regions_[static_cast<size_t>(rid)].active) continue;
    const uint64_t seq = kv_regions_[static_cast<size_t>(rid)].alloc_seq;
    st = WaitRegionSwapFinishingLocked(rid, seq, lock);
    if (!st.ok()) return st;
    auto& reg = kv_regions_[static_cast<size_t>(rid)];
    if (!reg.active || reg.alloc_seq != seq) continue;

    if (reg.state == KvState::kSwapQueued && reg.swap_event) {
      (void)backend_->SyncEvent(reg.swap_event);
    }
    if (!reg.handles.empty()) {
      if (!synced) {
        st = backend_->SyncStream(stream);
        if (!st.ok()) return st;
        synced = true;
      }
      st = backend_->UnmapRange(reg.va_base, reg.handles.size() * min_gran_, true);
      if (!st.ok()) return st;
      for (uint64_t fh : reg.handles) free_fine_handles_.push_back(fh);
      if (kv_mapped_pages_ >= reg.handles.size()) {
        kv_mapped_pages_ -= reg.handles.size();
      }
      reg.handles.clear();
    }
    if (reg.state == KvState::kSwapped && kv_swapped_pages_ >= reg.swapped_pages) {
      kv_swapped_pages_ -= reg.swapped_pages;
    }
    SetRegionStateLocked(reg, KvState::kResident);
    if (reg.session_id != 0) {
      if (auto sit = kv_sessions_.find(reg.session_id); sit != kv_sessions_.end()) {
        sit->second.region_ids.erase(rid);
      }
    }
    if (reg.swap_host_pinned) {
      ReleaseHostPinnedLocked(reg.swap_host_pinned, reg.swap_cap_bytes);
      reg.swap_host_pinned = nullptr;
      reg.swap_cap_bytes = 0;
    }
    if (reg.swap_event) {
      backend_->DestroyEvent(reg.swap_event);
      reg.swap_event = nullptr;
    }
    if (reg.va_base && reg.cap_bytes > 0) {
      backend_->FreeVa(reg.va_base, reg.cap_bytes);
    }
    reg.active = false;
    reg.va_base = 0;
    kv_free_regions_.push_back(rid);
  }
  TryCoalesceOnlineLocked();
  return Status::Ok();
}

Status TriPoolVMM::KvRegionSwapOutAsync(int32_t region_id, size_t valid_bytes,
                                        void* compute_stream) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size() ||
      !kv_regions_[static_cast<size_t>(region_id)].active) {
    return Status::InvalidArg("invalid kv region_id");
  }
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;
  return SubmitSwapOutLocked(region_id, kv_regions_[static_cast<size_t>(region_id)],
                             valid_bytes, compute_stream);
}

Status TriPoolVMM::KvRegionSwapInAsync(int32_t region_id, void* target_stream) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size() ||
      !kv_regions_[static_cast<size_t>(region_id)].active) {
    return Status::InvalidArg("invalid kv region_id");
  }
  const uint64_t seq = kv_regions_[static_cast<size_t>(region_id)].alloc_seq;
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;
  st = WaitRegionSwapFinishingLocked(region_id, seq, lock);
  if (!st.ok()) return st;
  if (!initialized_ || stop_streamer_ || !backend_) {
    return Status::Runtime("shutting down");
  }
  auto& reg = kv_regions_[static_cast<size_t>(region_id)];
  if (!reg.active || reg.alloc_seq != seq) {
    return Status::InvalidArg("kv region freed concurrently");
  }
  if (reg.state == KvState::kSwapQueued) {
    CancelQueuedSwapOutLocked(reg, target_stream);
    return Status::Ok();
  }
  return SwapInRegionLocked(region_id, target_stream, &lock, false, nullptr);
}

bool TriPoolVMM::KvRegionIsSwapped(int32_t region_id) {
  std::lock_guard<std::mutex> lock(mu_);
  if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size() ||
      !kv_regions_[static_cast<size_t>(region_id)].active) {
    return false;
  }
  return kv_regions_[static_cast<size_t>(region_id)].state != KvState::kResident;
}

Status TriPoolVMM::KvRegionHostSwapView(int32_t region_id,
                                        uint64_t* out_host_ptr,
                                        size_t* out_valid_bytes) {
  if (!out_host_ptr || !out_valid_bytes) return Status::InvalidArg("null out");
  *out_host_ptr = 0;
  *out_valid_bytes = 0;
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  if (region_id < 0 || static_cast<size_t>(region_id) >= kv_regions_.size() ||
      !kv_regions_[static_cast<size_t>(region_id)].active) {
    return Status::InvalidArg("invalid kv region_id");
  }
  const uint64_t seq = kv_regions_[static_cast<size_t>(region_id)].alloc_seq;
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;
  st = WaitRegionSwapFinishingLocked(region_id, seq, lock);
  if (!st.ok()) return st;
  if (!initialized_ || stop_streamer_ || !backend_) {
    return Status::Runtime("shutting down");
  }
  auto& reg = kv_regions_[static_cast<size_t>(region_id)];
  if (!reg.active || reg.alloc_seq != seq) {
    return Status::InvalidArg("kv region freed concurrently");
  }
  if (reg.state == KvState::kSwapQueued) {
    if (reg.swap_event) {
      st = backend_->SyncEvent(reg.swap_event);
      if (!st.ok()) return st;
    }
    st = FinalizeSwapOutLocked(reg, reg.swapped_pages, reg.swapped_valid_bytes);
    if (!st.ok()) return st;
  }
  if (reg.state == KvState::kSwapped && reg.swap_host_pinned) {
    *out_host_ptr = reinterpret_cast<uint64_t>(reg.swap_host_pinned);
    *out_valid_bytes = reg.swapped_valid_bytes;
  }
  return Status::Ok();
}

Status TriPoolVMM::KvFlushSwaps() {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;
  FlushSwapsLocked(lock);
  return Status::Ok();
}

// ==================== Arena 3: Variable-Stride Experts ====================

bool TriPoolVMM::BankHasInflightLoadLocked(const ExpertBank& bank) const noexcept {
  return std::any_of(bank.layers.begin(), bank.layers.end(), [](const auto& l) {
    return l.state == LayerState::kQueued || l.state == LayerState::kStreaming;
  });
}

size_t TriPoolVMM::EvictContiguousRunLocked(ExpertBank& bank, int l_lo, int l_hi,
                                            bool is_auto, bool for_kv) {
  if (l_lo < 0 || l_hi < l_lo || l_hi >= bank.num_layers) return 0;
  if (is_auto && (bank.pinned || BankHasInflightLoadLocked(bank))) return 0;
  for (int l = l_lo; l <= l_hi; ++l) {
    const auto& lyr = bank.layers[static_cast<size_t>(l)];
    if (lyr.state != LayerState::kResident || lyr.slots.empty()) return 0;
  }
  const uint64_t base = bank.va_base + bank.layers[static_cast<size_t>(l_lo)].va_offset;
  size_t total_b = 0;
  for (int l = l_lo; l <= l_hi; ++l) {
    total_b += bank.layers[static_cast<size_t>(l)].stride_bytes;
  }
  if (!backend_->UnmapRange(base, total_b, true).ok()) return 0;

  size_t freed = 0;
  for (int l = l_hi; l >= l_lo; --l) {
    auto& lyr = bank.layers[static_cast<size_t>(l)];
    const size_t n = lyr.slots.size();
    for (auto& s : lyr.slots) ReleaseSuperSlotLocked(&s);
    lyr.slots.clear();
    lyr.state = LayerState::kEvicted;
    lyr.needs_stream_wait = false;
    freed += n;
    if (expert_mapped_handles_ >= n) expert_mapped_handles_ -= n;
    if (expert_resident_layers_ > 0) --expert_resident_layers_;
    if (is_auto) {
      ++(for_kv ? expert_evictions_kv_ : expert_evictions_transient_);
    }
  }
  return freed;
}

size_t TriPoolVMM::EvictTailExpertsBatchLocked(size_t deficit_handles,
                                               void* stream, bool for_kv,
                                               int exclude_expert_id) {
  if (deficit_handles == 0) return 0;
  std::vector<ExpertBank*> cands;
  for (auto& bank : experts_) {
    if (bank.pinned || bank.id == exclude_expert_id ||
        BankHasInflightLoadLocked(bank)) {
      continue;
    }
    const bool has_res = std::any_of(
        bank.layers.begin(), bank.layers.end(), [](const auto& lyr) {
          return lyr.state == LayerState::kResident && !lyr.slots.empty();
        });
    if (has_res) cands.push_back(&bank);
  }
  if (cands.empty()) return 0;
  std::sort(cands.begin(), cands.end(), [](const ExpertBank* a, const ExpertBank* b) {
    return (a->last_used_seq != b->last_used_seq) ? (a->last_used_seq < b->last_used_seq)
                                                  : (a->id < b->id);
  });

  const bool use_cache = (!for_kv && scope_depth_ > 0);
  if (!use_cache || !transient_experts_synced_ ||
      transient_synced_stream_ != stream) {
    (void)backend_->SyncStream(h2d_stream_);
    (void)backend_->SyncStream(stream);
    if (last_compute_stream_ && last_compute_stream_ != stream) {
      (void)backend_->SyncStream(last_compute_stream_);
    }
    if (use_cache) {
      transient_experts_synced_ = true;
      transient_synced_stream_ = stream;
    }
  }

  size_t reclaimed = 0;
  for (ExpertBank* bank : cands) {
    int l = bank->num_layers - 1;
    while (l >= 0 && reclaimed < deficit_handles) {
      while (l >= 0 &&
             (bank->layers[static_cast<size_t>(l)].state != LayerState::kResident ||
              bank->layers[static_cast<size_t>(l)].slots.empty())) {
        --l;
      }
      if (l < 0) break;
      const int hi = l;
      size_t run_h = bank->layers[static_cast<size_t>(l)].slots.size();
      --l;
      while (l >= 0 && reclaimed + run_h < deficit_handles &&
             bank->layers[static_cast<size_t>(l)].state == LayerState::kResident &&
             !bank->layers[static_cast<size_t>(l)].slots.empty()) {
        run_h += bank->layers[static_cast<size_t>(l)].slots.size();
        --l;
      }
      reclaimed += EvictContiguousRunLocked(*bank, l + 1, hi, true, for_kv);
    }
  }
  return reclaimed;
}

bool TriPoolVMM::EvictOneTailExpertLocked(void* stream, bool for_kv,
                                          int exclude_expert_id) {
  return EvictTailExpertsBatchLocked(1, stream, for_kv, exclude_expert_id) > 0;
}

Status TriPoolVMM::MapAndSubmitContiguousLocked(
    int expert_id, int start_layer, int end_layer,
    std::unique_lock<std::mutex>* opt_lock) {
  if (start_layer >= end_layer) return Status::Ok();
  if (!initialized_ || stop_streamer_ || !backend_ || expert_id < 0 ||
      static_cast<size_t>(expert_id) >= experts_.size()) {
    return Status::InvalidArg("invalid expert bank");
  }
  transient_experts_synced_ = false;
  transient_synced_stream_ = nullptr;
  const int count = end_layer - start_layer;
  size_t total_handles = 0;
  size_t batch_bytes = 0;
  uint64_t batch_va = 0;
  {
    const auto& bp = experts_[static_cast<size_t>(expert_id)];
    for (int l = start_layer; l < end_layer; ++l) {
      total_handles += bp.layers[static_cast<size_t>(l)].handles_count;
      batch_bytes += bp.layers[static_cast<size_t>(l)].stride_bytes;
    }
    batch_va = bp.va_base + bp.layers[static_cast<size_t>(start_layer)].va_offset;
  }

  std::vector<SuperSlot> all_slots;
  all_slots.reserve(total_handles);
  Status st = Status::Ok();
  for (size_t i = 0; i < total_handles; ++i) {
    SuperSlot sl;
    st = AcquireSuperSlotLocked(nullptr, false, expert_id, opt_lock, false, &sl);
    if (!st.ok()) break;
    all_slots.push_back(std::move(sl));
  }
  if (!st.ok() || !initialized_ || stop_streamer_) {
    for (auto& s : all_slots) ReleaseSuperSlotLocked(&s);
    return st.ok() ? Status::Runtime("shutting down") : st;
  }

  auto& bank = experts_[static_cast<size_t>(expert_id)];
  const uint64_t t_map0_ns = MonoNowNs();
  size_t mapped = 0;
  for (size_t i = 0; i < total_handles; ++i) {
    st = MapSuperSlotLocked(batch_va + i * super_bytes_, all_slots[i], true);
    if (!st.ok()) break;
    ++mapped;
  }
  if (st.ok()) st = backend_->SetAccessRw(batch_va, batch_bytes, true);
  if (st.ok()) {
    const uint64_t t_map1_ns = MonoNowNs();
    if (t_map1_ns >= t_map0_ns) expert_map_ns_ += (t_map1_ns - t_map0_ns);
  }

  bool any_h2d = false;
  void* final_ev = bank.last_h2d_event;
  std::vector<size_t> copy_sz(static_cast<size_t>(count), 0);
  if (st.ok()) {
    for (int idx = 0; idx < count; ++idx) {
      auto& lyr = bank.layers[static_cast<size_t>(start_layer + idx)];
      const size_t cb = (lyr.used_bytes > 0 && lyr.used_bytes <= lyr.stride_bytes)
                            ? lyr.used_bytes
                            : lyr.stride_bytes;
      copy_sz[static_cast<size_t>(idx)] = cb;
      if (bank.host_pinned_base && lyr.va_offset < bank.host_bytes) {
        const size_t avail = std::min(cb, bank.host_bytes - lyr.va_offset);
        if (avail > 0) {
          any_h2d = true;
          st = backend_->MemcpyH2dAsync(bank.va_base + lyr.va_offset,
                                        bank.host_pinned_base + lyr.va_offset,
                                        avail, h2d_stream_);
          if (!st.ok()) break;
        }
      }
      any_h2d = true;
      st = backend_->RecordEvent(lyr.ready_event, h2d_stream_);
      if (!st.ok()) break;
      final_ev = lyr.ready_event;
    }
  }
  if (!st.ok()) {
    if (any_h2d && h2d_stream_) (void)backend_->SyncStream(h2d_stream_);
    if (mapped > 0) (void)backend_->UnmapRange(batch_va, mapped * super_bytes_, true);
    for (auto& s : all_slots) ReleaseSuperSlotLocked(&s);
    return st;
  }

  bank.last_h2d_event = final_ev;
  size_t cursor = 0;
  for (int idx = 0; idx < count; ++idx) {
    auto& lyr = bank.layers[static_cast<size_t>(start_layer + idx)];
    lyr.slots.clear();
    for (size_t k = 0; k < lyr.handles_count; ++k) {
      lyr.slots.push_back(std::move(all_slots[cursor + k]));
    }
    cursor += lyr.handles_count;
    lyr.state = LayerState::kResident;
    lyr.needs_stream_wait = true;
    lyr.async_status = Status::Ok();
    expert_mapped_handles_ += lyr.handles_count;
    ++expert_resident_layers_;
    expert_h2d_bytes_ += copy_sz[static_cast<size_t>(idx)];
  }
  return Status::Ok();
}

Status TriPoolVMM::ExpertRegister(int num_layers,
                                  const size_t* layer_strides_mib,
                                  void* host_pinned_base, size_t host_bytes,
                                  int* out_expert_id) {
  if (!out_expert_id || num_layers <= 0 || !layer_strides_mib) {
    return Status::InvalidArg("ExpertRegister invalid args");
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;

  ExpertBank bank;
  bank.id = static_cast<int>(experts_.size());
  bank.num_layers = num_layers;
  bank.host_pinned_base = static_cast<uint8_t*>(host_pinned_base);
  bank.host_bytes = host_bytes;
  bank.last_used_seq = ++expert_use_clock_;
  bank.layers.resize(static_cast<size_t>(num_layers));

  size_t offset = 0;
  for (int l = 0; l < num_layers; ++l) {
    const size_t stride_b =
        AlignUp(std::max<size_t>(1, layer_strides_mib[l]) * kMiB, super_bytes_);
    auto& lyr = bank.layers[static_cast<size_t>(l)];
    lyr.va_offset = offset;
    lyr.stride_bytes = stride_b;
    lyr.handles_count = stride_b / super_bytes_;
    st = backend_->CreateEvent(&lyr.ready_event);
    if (!st.ok()) {
      for (int j = 0; j < l; ++j) backend_->DestroyEvent(bank.layers[j].ready_event);
      return st;
    }
    offset += stride_b;
  }
  bank.va_bytes = offset;
  st = backend_->ReserveVa(bank.va_bytes, super_bytes_, &bank.va_base);
  if (!st.ok()) {
    for (auto& lyr : bank.layers) backend_->DestroyEvent(lyr.ready_event);
    return st;
  }
  experts_.push_back(std::move(bank));
  *out_expert_id = experts_.back().id;
  return Status::Ok();
}

uint64_t TriPoolVMM::ExpertLayerVa(int expert_id, int layer_idx) {
  std::lock_guard<std::mutex> lock(mu_);
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) return 0;
  const auto& bank = experts_[static_cast<size_t>(expert_id)];
  if (layer_idx < 0 || layer_idx >= bank.num_layers) return 0;
  return bank.va_base + bank.layers[static_cast<size_t>(layer_idx)].va_offset;
}

size_t TriPoolVMM::ExpertLayerStrideBytes(int expert_id, int layer_idx) {
  std::lock_guard<std::mutex> lock(mu_);
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) return 0;
  const auto& bank = experts_[static_cast<size_t>(expert_id)];
  if (layer_idx < 0 || layer_idx >= bank.num_layers) return 0;
  return bank.layers[static_cast<size_t>(layer_idx)].stride_bytes;
}

Status TriPoolVMM::ExpertSetPinned(int expert_id, bool pinned) {
  std::lock_guard<std::mutex> lock(mu_);
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
    return Status::InvalidArg("invalid expert_id");
  }
  experts_[static_cast<size_t>(expert_id)].pinned = pinned;
  if (pinned) experts_[static_cast<size_t>(expert_id)].last_used_seq = ++expert_use_clock_;
  return Status::Ok();
}

Status TriPoolVMM::ExpertSetHostMirror(int expert_id, void* host_pinned_base,
                                       size_t host_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
    return Status::InvalidArg("invalid expert_id");
  }
  auto& bank = experts_[static_cast<size_t>(expert_id)];
  bank.host_pinned_base = static_cast<uint8_t*>(host_pinned_base);
  bank.host_bytes = host_bytes;
  return Status::Ok();
}

Status TriPoolVMM::ExpertSetLayerUsedBytes(int expert_id, int layer_idx,
                                           size_t used_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
    return Status::InvalidArg("invalid expert_id");
  }
  auto& bank = experts_[static_cast<size_t>(expert_id)];
  if (layer_idx < 0 || layer_idx >= bank.num_layers) {
    return Status::InvalidArg("invalid layer_idx");
  }
  bank.layers[static_cast<size_t>(layer_idx)].used_bytes = used_bytes;
  return Status::Ok();
}

Status TriPoolVMM::ExpertLoadSync(int expert_id, int start_layer, int end_layer) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
    return Status::InvalidArg("invalid expert_id");
  }
  auto& bank = experts_[static_cast<size_t>(expert_id)];
  const int lo = std::max(0, start_layer);
  const int hi = std::min(bank.num_layers, end_layer);
  if (lo >= hi) return Status::Ok();
  bank.last_used_seq = ++expert_use_clock_;
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;

  int l = lo;
  while (l < hi) {
    if (bank.layers[static_cast<size_t>(l)].state == LayerState::kResident) {
      ++l;
      continue;
    }
    if (bank.layers[static_cast<size_t>(l)].state == LayerState::kQueued ||
        bank.layers[static_cast<size_t>(l)].state == LayerState::kStreaming) {
      cv_ready_.wait(lock, [&] {
        return !initialized_ || stop_streamer_ ||
               bank.layers[static_cast<size_t>(l)].state == LayerState::kResident ||
               bank.layers[static_cast<size_t>(l)].state == LayerState::kEvicted;
      });
      if (!initialized_ || stop_streamer_) return Status::Runtime("shutting down");
      if (!bank.layers[static_cast<size_t>(l)].async_status.ok()) {
        return bank.layers[static_cast<size_t>(l)].async_status;
      }
      continue;
    }
    int run_end = l + 1;
    while (run_end < hi &&
           bank.layers[static_cast<size_t>(run_end)].state == LayerState::kEvicted) {
      ++run_end;
    }
    st = MapAndSubmitContiguousLocked(expert_id, l, run_end, &lock);
    if (!st.ok()) return st;
    l = run_end;
  }
  return backend_->SyncStream(h2d_stream_);
}

Status TriPoolVMM::ExpertPrefetchAsync(int expert_id, int start_layer,
                                       int end_layer) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
    return Status::InvalidArg("invalid expert_id");
  }
  auto& bank = experts_[static_cast<size_t>(expert_id)];
  bank.last_used_seq = ++expert_use_clock_;
  bank.last_async_status = Status::Ok();
  const int lo = std::max(0, start_layer);
  const int hi = std::min(bank.num_layers, end_layer);
  bool enqueued = false;
  for (int l = lo; l < hi; ++l) {
    auto& lyr = bank.layers[static_cast<size_t>(l)];
    if (lyr.state == LayerState::kEvicted) {
      lyr.state = LayerState::kQueued;
      lyr.async_status = Status::Ok();
      prefetch_queue_.push_back(PrefetchJob{expert_id, l});
      enqueued = true;
    }
  }
  if (enqueued) cv_req_.notify_one();
  return Status::Ok();
}

Status TriPoolVMM::ExpertWaitLayer(int expert_id, int layer_idx,
                                   void* compute_stream) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
    return Status::InvalidArg("invalid expert_id");
  }
  auto& bank = experts_[static_cast<size_t>(expert_id)];
  if (layer_idx < 0 || layer_idx >= bank.num_layers) {
    return Status::InvalidArg("invalid layer_idx");
  }
  bank.last_used_seq = ++expert_use_clock_;
  last_compute_stream_ = compute_stream;

  auto& lyr = bank.layers[static_cast<size_t>(layer_idx)];
  if (lyr.state == LayerState::kQueued || lyr.state == LayerState::kStreaming) {
    ++expert_wait_stalls_;
    cv_ready_.wait(lock, [&] {
      return !initialized_ || stop_streamer_ ||
             lyr.state == LayerState::kResident ||
             lyr.state == LayerState::kEvicted;
    });
    if (!initialized_ || stop_streamer_) return Status::Runtime("shutting down");
    if (!lyr.async_status.ok()) return lyr.async_status;
  }
  if (lyr.state == LayerState::kEvicted) {
    Status st = backend_->EnsureContext();
    if (!st.ok()) return st;
    st = MapAndSubmitContiguousLocked(expert_id, layer_idx, layer_idx + 1, &lock);
    if (!st.ok()) return st;
  }
  auto& lyr2 = bank.layers[static_cast<size_t>(layer_idx)];
  if (lyr2.needs_stream_wait) {
    Status st = backend_->EnsureContext();
    if (!st.ok()) return st;
    if (compute_stream) {
      st = backend_->StreamWaitEvent(compute_stream, lyr2.ready_event);
    } else {
      st = backend_->SyncEvent(lyr2.ready_event);
    }
    if (!st.ok()) return st;
    lyr2.needs_stream_wait = false;
  }
  return Status::Ok();
}

Status TriPoolVMM::ExpertSyncH2d(int expert_id) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
    return Status::InvalidArg("invalid expert_id");
  }
  cv_ready_.wait(lock, [&] {
    return !initialized_ || stop_streamer_ ||
           static_cast<size_t>(expert_id) >= experts_.size() ||
           !BankHasInflightLoadLocked(experts_[static_cast<size_t>(expert_id)]);
  });
  if (!initialized_ || stop_streamer_ || !backend_) {
    return Status::Runtime("shutting down");
  }
  if (static_cast<size_t>(expert_id) >= experts_.size()) {
    return Status::InvalidArg("invalid expert_id");
  }
  auto& bank = experts_[static_cast<size_t>(expert_id)];
  if (!bank.last_async_status.ok()) {
    Status err = bank.last_async_status;
    bank.last_async_status = Status::Ok();
    return err;
  }
  void* ev = bank.last_h2d_event;
  if (!ev) return Status::Ok();
  Status ctx_st = backend_->EnsureContext();
  if (!ctx_st.ok()) return ctx_st;
  bank.last_h2d_event = nullptr;
  ++active_h2d_syncs_;
  struct SyncGuard {
    TriPoolVMM* self;
    ~SyncGuard() noexcept {
      std::lock_guard<std::mutex> g(self->mu_);
      if (self->active_h2d_syncs_ > 0) --self->active_h2d_syncs_;
      if (self->active_h2d_syncs_ == 0) self->cv_ready_.notify_all();
    }
  } guard{this};
  lock.unlock();
  return backend_->SyncEvent(ev);
}

Status TriPoolVMM::ExpertEvictRange(int expert_id, int start_layer,
                                    int end_layer, void* stream) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_) return Status::Runtime("TriPoolVMM not initialized");
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
    return Status::InvalidArg("invalid expert_id");
  }
  auto& bank = experts_[static_cast<size_t>(expert_id)];
  cv_ready_.wait(lock, [&] {
    return !initialized_ || stop_streamer_ || !BankHasInflightLoadLocked(bank);
  });
  if (!initialized_ || stop_streamer_) return Status::Runtime("shutting down");
  Status st = backend_->EnsureContext();
  if (!st.ok()) return st;
  (void)backend_->SyncStream(h2d_stream_);
  (void)backend_->SyncStream(stream);
  if (last_compute_stream_ && last_compute_stream_ != stream) {
    (void)backend_->SyncStream(last_compute_stream_);
  }

  const int lo = std::max(0, start_layer);
  const int hi = std::min(bank.num_layers, end_layer);
  int l = lo;
  while (l < hi) {
    while (l < hi &&
           (bank.layers[static_cast<size_t>(l)].state != LayerState::kResident ||
            bank.layers[static_cast<size_t>(l)].slots.empty())) {
      ++l;
    }
    if (l >= hi) break;
    int run_hi = l;
    while (run_hi + 1 < hi &&
           bank.layers[static_cast<size_t>(run_hi + 1)].state ==
               LayerState::kResident &&
           !bank.layers[static_cast<size_t>(run_hi + 1)].slots.empty()) {
      ++run_hi;
    }
    EvictContiguousRunLocked(bank, l, run_hi, /*is_auto=*/false, false);
    l = run_hi + 1;
  }
  return Status::Ok();
}

bool TriPoolVMM::ExpertIsResident(int expert_id, int layer_idx) {
  std::lock_guard<std::mutex> lock(mu_);
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) {
    return false;
  }
  const auto& bank = experts_[static_cast<size_t>(expert_id)];
  if (layer_idx < 0 || layer_idx >= bank.num_layers) return false;
  return bank.layers[static_cast<size_t>(layer_idx)].state ==
         LayerState::kResident;
}

int TriPoolVMM::ExpertResidentCount(int expert_id) {
  std::lock_guard<std::mutex> lock(mu_);
  if (expert_id < 0 || static_cast<size_t>(expert_id) >= experts_.size()) return 0;
  int cnt = 0;
  for (const auto& lyr : experts_[static_cast<size_t>(expert_id)].layers) {
    if (lyr.state == LayerState::kResident) ++cnt;
  }
  return cnt;
}

size_t TriPoolVMM::EnsureExpertHeadroom(int expert_id, size_t needed_bytes,
                                        const uint64_t* exclude_sessions,
                                        size_t n_excludes, void* stream) {
  std::unique_lock<std::mutex> lock(mu_);
  if (!initialized_ || needed_bytes == 0 || !backend_->EnsureContext().ok()) {
    return 0;
  }
  FlushSwapsLocked(lock);
  const size_t free_b =
      free_super_handles_.size() * super_bytes_ +
      (free_fine_handles_.size() / sub_pages_) * super_bytes_;
  if (free_b >= needed_bytes) return 0;
  size_t deficit = needed_bytes - free_b;
  size_t reclaimed = ReclaimThinkingKvLocked(
      deficit, true, exclude_sessions, n_excludes, stream, lock);
  if (reclaimed < deficit) {
    const size_t def_h = (deficit - reclaimed + super_bytes_ - 1) / super_bytes_;
    reclaimed +=
        EvictTailExpertsBatchLocked(def_h, stream, false, expert_id) *
        super_bytes_;
  }
  TryCoalesceOnlineLocked();
  return reclaimed;
}

// ==================== Background Streamer Thread ====================

void TriPoolVMM::StreamerLoop() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_streamer_ || !backend_->EnsureContext().ok()) {
      cv_ready_.notify_all();
      return;
    }
  }
  while (true) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_req_.wait(lock, [&] {
      return stop_streamer_ || !prefetch_queue_.empty() ||
             !swap_reap_queue_.empty();
    });
    if (stop_streamer_) return;

    if (!prefetch_queue_.empty()) {
      const PrefetchJob first = prefetch_queue_.front();
      prefetch_queue_.pop_front();
      if (first.expert_id < 0 ||
          static_cast<size_t>(first.expert_id) >= experts_.size()) {
        continue;
      }
      auto& bank = experts_[static_cast<size_t>(first.expert_id)];
      if (first.layer_idx < 0 || first.layer_idx >= bank.num_layers ||
          bank.layers[static_cast<size_t>(first.layer_idx)].state !=
              LayerState::kQueued) {
        continue;
      }
      const int start_l = first.layer_idx;
      int end_l = start_l + 1;
      while (!prefetch_queue_.empty()) {
        const auto& nxt = prefetch_queue_.front();
        if (nxt.expert_id == first.expert_id && nxt.layer_idx == end_l &&
            end_l < bank.num_layers &&
            bank.layers[static_cast<size_t>(end_l)].state == LayerState::kQueued) {
          prefetch_queue_.pop_front();
          ++end_l;
        } else {
          break;
        }
      }
      for (int l = start_l; l < end_l; ++l) {
        bank.layers[static_cast<size_t>(l)].state = LayerState::kStreaming;
      }
      Status st = backend_->EnsureContext();
      if (st.ok()) {
        st = MapAndSubmitContiguousLocked(first.expert_id, start_l, end_l, &lock);
      }
      if (!st.ok() && static_cast<size_t>(first.expert_id) < experts_.size()) {
        auto& b_fail = experts_[static_cast<size_t>(first.expert_id)];
        for (int l = start_l; l < end_l; ++l) {
          auto& lyr = b_fail.layers[static_cast<size_t>(l)];
          if (lyr.state != LayerState::kResident) {
            lyr.state = LayerState::kEvicted;
            lyr.async_status = st;
          }
        }
        b_fail.last_async_status = st;
      }
      lock.unlock();
      cv_ready_.notify_all();
      continue;
    }

    if (!swap_reap_queue_.empty()) {
      const SwapReapJob job = swap_reap_queue_.front();
      swap_reap_queue_.pop_front();
      if (job.region_id < 0 ||
          static_cast<size_t>(job.region_id) >= kv_regions_.size()) {
        continue;
      }
      auto& reg = kv_regions_[static_cast<size_t>(job.region_id)];
      if (!reg.active || reg.generation != job.generation ||
          reg.state != KvState::kSwapQueued) {
        continue;
      }
      void* ev = reg.swap_event;
      SetRegionStateLocked(reg, KvState::kSwapFinishing);
      const uint64_t fin_gen = reg.generation;
      lock.unlock();

      const bool sync_ok = (!ev) || backend_->SyncEvent(ev).ok();

      lock.lock();
      if (stop_streamer_) {
        lock.unlock();
        cv_ready_.notify_all();
        return;
      }
      if (static_cast<size_t>(job.region_id) < kv_regions_.size()) {
        auto& ra = kv_regions_[static_cast<size_t>(job.region_id)];
        if (ra.active && ra.generation == fin_gen &&
            ra.state == KvState::kSwapFinishing) {
          if (!sync_ok || !backend_->EnsureContext().ok() ||
              !FinalizeSwapOutLocked(ra, ra.swapped_pages, ra.swapped_valid_bytes)
                   .ok()) {
            SetRegionStateLocked(ra, KvState::kResident);
            ++ra.generation;
          }
        }
      }
      lock.unlock();
      cv_ready_.notify_all();
    }
  }
}

// ==================== Active Device Registry ====================

void TriPoolVMM::RegisterActiveDevice(
    int device, const std::shared_ptr<TriPoolVMM>& inst) {
  auto& reg = ActiveDeviceRegistry();
  std::lock_guard<std::mutex> lock(reg.mu);
  reg.by_device[device] = inst;
}

void TriPoolVMM::UnregisterActiveDevice(int device, const TriPoolVMM* inst) {
  auto& reg = ActiveDeviceRegistry();
  std::lock_guard<std::mutex> lock(reg.mu);
  auto it = reg.by_device.find(device);
  if (it != reg.by_device.end()) {
    auto sp = it->second.lock();
    if (!sp || sp.get() == inst) reg.by_device.erase(it);
  }
}

std::shared_ptr<TriPoolVMM> TriPoolVMM::ActiveDevice(int device) {
  auto& reg = ActiveDeviceRegistry();
  std::lock_guard<std::mutex> lock(reg.mu);
  auto it = reg.by_device.find(device);
  return (it != reg.by_device.end()) ? it->second.lock() : nullptr;
}

}  // namespace crossfade::runtime
