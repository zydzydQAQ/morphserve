// Copyright 2026 Crossfade Authors.
// Dual-tier (2 MiB fine / 16|64 MiB super) unified virtual memory pool across
// three arenas: Persistent KV (Arena 1), Scoped Transient Scratchpads (Arena 2,
// CUDAPluggableAllocator), and Opportunistic Secondary Experts (Arena 3).

#ifndef CROSSFADE_RUNTIME_TRIPOOL_VMM_H_
#define CROSSFADE_RUNTIME_TRIPOOL_VMM_H_

#include "page_backend.h"
#include "status.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sys/types.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace crossfade::runtime {

// Lean 19-field telemetry POD shared byte-for-byte across C++, C ABI & Python.
struct VmmStats {
  uint64_t pool_total_bytes = 0;
  uint64_t pool_free_bytes = 0;
  uint64_t kv_free_bytes = 0;
  uint64_t kv_mapped_pages = 0;
  uint64_t kv_swapped_pages = 0;
  uint64_t kv_swap_outs = 0;
  uint64_t kv_swap_ins = 0;
  uint64_t kv_swap_d2h_bytes = 0;
  uint64_t kv_swap_h2d_bytes = 0;
  uint64_t transient_live_allocs = 0;
  uint64_t transient_peak_handles = 0;
  uint64_t expert_resident_layers = 0;
  uint64_t expert_evictions_kv = 0;
  uint64_t expert_evictions_transient = 0;
  uint64_t expert_wait_stalls = 0;
  uint64_t expert_h2d_bytes = 0;
  uint64_t super_to_fine_carves = 0;
  uint64_t fine_to_super_coalesces = 0;
  uint64_t expert_map_ns = 0;
};

struct VmmConfig {
  int device = 0;
  size_t super_pool_mib = 14336;
  size_t fine_kv_pool_mib = 256;
  size_t super_handle_mib = 64;
  size_t transient_va_gib = 16;
  size_t kv_va_gib = 16;
  bool allow_overflow = false;
  bool simulated = false;
  bool materialize_sim_va = false;
  double kv_swap_high_watermark = 0.85;
  double kv_swap_low_watermark = 0.65;
  double kv_swap_min_idle_s = 1.0;
  uint64_t max_pool_bytes = 0;
};

class TriPoolVMM : public std::enable_shared_from_this<TriPoolVMM> {
 public:
  static Status Create(const VmmConfig& cfg, std::shared_ptr<TriPoolVMM>* out);
  static Status CreateWithBackend(const VmmConfig& cfg,
                                  std::unique_ptr<PageBackend> backend,
                                  std::shared_ptr<TriPoolVMM>* out);

  TriPoolVMM(const TriPoolVMM&) = delete;
  TriPoolVMM& operator=(const TriPoolVMM&) = delete;
  ~TriPoolVMM() noexcept;

  // --- Lifecycle & Telemetry ---
  Status Shutdown();
  VmmStats GetStats();
  void ResetSuiteStats();
  void QuickPoolBytes(uint64_t* pool_total, uint64_t* pool_free,
                      uint64_t* kv_free);
  uint64_t KvFreeBytes(bool for_dit, uint64_t extra_driver_free_bytes = 0);
  size_t CoalesceFineToSuper(size_t max_super = SIZE_MAX);
  size_t ReleaseFreeOverflow(size_t target_bytes = SIZE_MAX);

  // --- Arena 2: Scoped Transient Scratchpad (`CUDAPluggableAllocator`) ---
  void ScopeBegin();
  Status ScopeEnd(void* stream);
  Status TransientAlloc(ssize_t req_size, void* stream, void** out_ptr);
  void TransientFree(void* ptr, ssize_t req_size, void* stream);

  // --- Arena 1: Growable 2 MiB KV Regions & Session LRU Host Swap ---
  uint64_t KvSessionCreate();
  void KvSessionDestroy(uint64_t session_id);
  void KvSessionSetPinned(uint64_t session_id, bool pinned);
  Status KvSessionMarkActive(uint64_t session_id, void* stream);
  size_t KvSessionMarkThinking(uint64_t session_id, const int32_t* region_ids,
                               const size_t* valid_bytes, size_t num_regions,
                               bool trigger_watermark, void* stream);
  bool KvSessionAnySwapped(uint64_t session_id);
  size_t ReclaimThinkingKv(size_t target_bytes, bool sync,
                           const uint64_t* exclude_sessions, size_t n_excludes,
                           void* stream);
  size_t MaybeEvictWatermark(bool sync, const uint64_t* exclude_sessions,
                             size_t n_excludes, size_t extra_needed_bytes,
                             bool for_dit, void* stream);

  Status KvRegionAlloc(size_t max_va_bytes, uint64_t session_id,
                       int32_t* out_region_id);
  Status KvRegionEnsure(int32_t region_id, size_t needed_bytes, void* stream,
                        uint64_t* out_va);
  uint64_t KvRegionVa(int32_t region_id);
  size_t KvRegionMappedBytes(int32_t region_id);
  Status KvRegionsFreeBatch(const int32_t* region_ids, size_t count,
                            void* stream);
  Status KvRegionSwapOutAsync(int32_t region_id, size_t valid_bytes,
                              void* compute_stream);
  Status KvRegionSwapInAsync(int32_t region_id, void* target_stream);
  bool KvRegionIsSwapped(int32_t region_id);
  Status KvRegionHostSwapView(int32_t region_id, uint64_t* out_host_ptr,
                              size_t* out_valid_bytes);
  Status KvFlushSwaps();

  // --- Arena 3: Variable-Stride Expert Banks & Async Streamer ---
  Status ExpertRegister(int num_layers, const size_t* layer_strides_mib,
                        void* host_pinned_base, size_t host_bytes,
                        int* out_expert_id);
  uint64_t ExpertLayerVa(int expert_id, int layer_idx);
  size_t ExpertLayerStrideBytes(int expert_id, int layer_idx);
  Status ExpertSetPinned(int expert_id, bool pinned);
  Status ExpertSetHostMirror(int expert_id, void* host_pinned_base,
                             size_t host_bytes);
  Status ExpertSetLayerUsedBytes(int expert_id, int layer_idx,
                                 size_t used_bytes);
  Status ExpertLoadSync(int expert_id, int start_layer, int end_layer);
  Status ExpertPrefetchAsync(int expert_id, int start_layer, int end_layer);
  Status ExpertWaitLayer(int expert_id, int layer_idx, void* compute_stream);
  Status ExpertSyncH2d(int expert_id);
  Status ExpertEvictRange(int expert_id, int start_layer, int end_layer,
                          void* stream);
  bool ExpertIsResident(int expert_id, int layer_idx);
  int ExpertResidentCount(int expert_id);
  size_t EnsureExpertHeadroom(int expert_id, size_t needed_bytes,
                              const uint64_t* exclude_sessions,
                              size_t n_excludes, void* stream);

  // Active device registry for PyTorch `cf_alloc` / `cf_free` hooks.
  static void RegisterActiveDevice(int device,
                                   const std::shared_ptr<TriPoolVMM>& inst);
  static void UnregisterActiveDevice(int device, const TriPoolVMM* inst);
  static std::shared_ptr<TriPoolVMM> ActiveDevice(int device);

 private:
  enum class LayerState : int { kEvicted = 0, kQueued = 1, kStreaming = 2, kResident = 3 };
  enum class KvState : int { kResident = 0, kSwapQueued = 1, kSwapFinishing = 2, kSwapped = 3 };

  struct SuperSlot {
    uint64_t super_h = 0;
    std::vector<uint64_t> fine_hs;
    bool IsFineBundle() const noexcept { return !fine_hs.empty(); }
  };

  struct ExpertLayer {
    LayerState state = LayerState::kEvicted;
    bool needs_stream_wait = false;
    Status async_status = Status::Ok();
    size_t va_offset = 0;
    size_t stride_bytes = 0;
    size_t handles_count = 0;
    size_t used_bytes = 0;
    std::vector<SuperSlot> slots;
    void* ready_event = nullptr;
  };

  struct ExpertBank {
    int id = -1;
    int num_layers = 0;
    uint64_t va_base = 0;
    size_t va_bytes = 0;
    uint8_t* host_pinned_base = nullptr;
    size_t host_bytes = 0;
    bool pinned = false;
    uint64_t last_used_seq = 0;
    Status last_async_status = Status::Ok();
    void* last_h2d_event = nullptr;
    std::vector<ExpertLayer> layers;
  };

  struct KvRegion {
    uint64_t va_base = 0;
    size_t cap_bytes = 0;
    uint64_t session_id = 0;
    std::vector<uint64_t> handles;
    void* swap_host_pinned = nullptr;
    size_t swap_cap_bytes = 0;
    size_t swapped_valid_bytes = 0;
    size_t swapped_pages = 0;
    void* swap_event = nullptr;
    uint64_t generation = 0;
    uint64_t alloc_seq = 0;
    KvState state = KvState::kResident;
    bool evictable = false;
    size_t evictable_valid_bytes = 0;
    uint64_t evictable_seq = 0;
    uint64_t evictable_stream_u64 = 0;
    bool active = false;
  };

  struct KvSession {
    uint64_t session_id = 0;
    bool pinned_active = false;
    bool thinking = false;
    uint64_t last_access_ns = 0;
    size_t swapped_region_count = 0;
    std::unordered_set<int32_t> region_ids;
  };

  struct BudgetSnapshot {
    uint64_t pool_total_bytes = 0;
    uint64_t pool_free_bytes = 0;
    uint64_t active_kv_bytes = 0;
    uint64_t expert_unpinned_bytes = 0;
    uint64_t kv_budget_bytes = 0;
    uint64_t high_wm_bytes = 0;
    uint64_t low_wm_bytes = 0;
    uint64_t kv_free_bytes = 0;
  };

  struct PrefetchJob { int expert_id = -1; int layer_idx = -1; };
  struct SwapReapJob { int32_t region_id = -1; uint64_t generation = 0; };

  TriPoolVMM(const VmmConfig& cfg, std::unique_ptr<PageBackend> backend);
  Status InitPools();
  void ReleaseBackendPrimitivesLocked() noexcept;

  // --- Physical Page Pool internals ---
  BudgetSnapshot ComputeBudgetLocked(bool for_dit) const noexcept;
  size_t WatermarkReclaimTargetLocked(bool for_dit, size_t extra_bytes) const noexcept;
  size_t MissingExpertHandlesLocked(bool pinned_or_loading_only) const noexcept;
  Status CarveOneSuperHandleLocked();
  Status PopFineHandleLocked(void* stream, std::unique_lock<std::mutex>* opt_lock,
                             int32_t exclude_region_id, uint64_t* out_fh);
  SuperSlot PopFineBundleLocked();
  bool TryGrowSuperHandleLocked(SuperSlot* out);
  Status AcquireSuperSlotLocked(void* stream, bool for_kv, int exclude_expert_id,
                                std::unique_lock<std::mutex>* opt_lock,
                                bool for_transient, SuperSlot* out);
  void ReleaseSuperSlotLocked(SuperSlot* slot);
  Status MapSuperSlotLocked(uint64_t slot_va, const SuperSlot& slot,
                            bool host_access);
  size_t TryCoalesceFineToSuperLocked(size_t max_super);
  size_t TryCoalesceOnlineLocked() noexcept;

  // --- KV Arena & Swapper internals ---
  Status WaitRegionSwapFinishingLocked(int32_t region_id, uint64_t alloc_seq,
                                       std::unique_lock<std::mutex>& lock);
  void SetRegionStateLocked(KvRegion& reg, KvState new_state) noexcept;
  Status AcquireHostPinnedLocked(size_t min_bytes, void** out_ptr,
                                 size_t* out_cap);
  void ReleaseHostPinnedLocked(void* ptr, size_t cap);
  void TrimIdleHostPinnedLocked(size_t max_idle_bytes);
  Status FinalizeSwapOutLocked(KvRegion& reg, size_t n_pages, size_t copy_bytes,
                               bool allow_online_coalesce = true);
  Status SubmitSwapOutLocked(int32_t region_id, KvRegion& reg,
                             size_t valid_bytes, void* compute_stream);
  Status SwapInRegionLocked(int32_t region_id, void* target_stream,
                            std::unique_lock<std::mutex>* opt_lock,
                            bool defer_event_sync, bool* out_submitted_h2d);
  bool HasFinishingSwapLocked() const noexcept;
  bool DrainOneQueuedSwapOutLocked(bool allow_online_coalesce = true);
  void CancelQueuedSwapOutLocked(KvRegion& reg, void* target_stream);
  size_t TotalEvictableThinkingPagesLocked(int32_t exclude_region_id = -1) const;
  bool EvictOneThinkingKvLocked(void* caller_stream, int32_t exclude_region_id,
                                bool allow_online_coalesce = true);
  size_t ReclaimThinkingKvLocked(size_t target_bytes, bool sync,
                                 const uint64_t* exclude_sessions,
                                 size_t n_excludes, void* stream,
                                 std::unique_lock<std::mutex>& lock);
  void FlushSwapsLocked(std::unique_lock<std::mutex>& lock);

  // --- Expert & Transient Arena internals ---
  bool BankHasInflightLoadLocked(const ExpertBank& bank) const noexcept;
  size_t EvictContiguousRunLocked(ExpertBank& bank, int l_lo, int l_hi,
                                  bool is_auto, bool for_kv);
  size_t EvictTailExpertsBatchLocked(size_t deficit_handles, void* stream,
                                     bool for_kv, int exclude_expert_id);
  bool EvictOneTailExpertLocked(void* stream, bool for_kv,
                                int exclude_expert_id);
  Status MapAndSubmitContiguousLocked(int expert_id, int start_layer,
                                      int end_layer,
                                      std::unique_lock<std::mutex>* opt_lock);
  void* AllocTransientFromIterLocked(std::map<size_t, size_t>::iterator it,
                                     size_t aligned);
  Status ExtendTransientLocked(size_t add_handles, void* stream,
                               std::unique_lock<std::mutex>* opt_lock);
  void InsertCoalesceTransientLocked(size_t off, size_t sz);
  Status BulkUnmapTransientLocked(void* stream);
  void StreamerLoop();

  VmmConfig cfg_;
  std::unique_ptr<PageBackend> backend_;

  std::mutex mu_;
  std::condition_variable cv_req_;
  std::condition_variable cv_ready_;
  std::thread streamer_thread_;
  bool stop_streamer_ = false;
  bool initialized_ = false;
  int active_h2d_syncs_ = 0;
  int scope_depth_ = 0;

  void* h2d_stream_ = nullptr;
  void* swap_stream_ = nullptr;
  void* compute_bridge_event_ = nullptr;
  void* session_swap_event_ = nullptr;
  void* last_compute_stream_ = nullptr;
  bool transient_experts_synced_ = false;
  void* transient_synced_stream_ = nullptr;

  size_t min_gran_ = 2ULL << 20;
  size_t super_bytes_ = 64ULL << 20;
  size_t sub_pages_ = 32;

  // Physical pool state (guarded by mu_).
  std::vector<uint64_t> free_super_handles_;
  std::vector<uint64_t> free_fine_handles_;
  uint64_t super_pool_total_ = 0;
  uint64_t peak_super_handles_ = 0;
  uint64_t fine_pool_total_ = 0;
  size_t init_super_handles_ = 0;
  size_t base_fine_pages_ = 0;

  // Arena 1 KV state (guarded by mu_).
  std::deque<KvRegion> kv_regions_;
  std::vector<int32_t> kv_free_regions_;
  std::deque<SwapReapJob> swap_reap_queue_;
  std::unordered_map<uint64_t, KvSession> kv_sessions_;
  uint64_t next_session_id_ = 1;
  uint64_t next_region_alloc_seq_ = 1;
  std::map<size_t, std::vector<void*>> free_host_blocks_;
  uint64_t free_host_pinned_bytes_ = 0;
  uint64_t evictable_clock_ = 0;
  uint64_t kv_mapped_pages_ = 0;
  uint64_t kv_swapped_pages_ = 0;
  std::atomic<uint64_t> kv_swapped_regions_total_{0};

  // Arena 2 Transient state (guarded by mu_).
  uint64_t transient_va_ = 0;
  size_t transient_va_handles_ = 0;
  std::vector<SuperSlot> transient_mapped_slots_;
  std::map<size_t, size_t> transient_free_blocks_;
  std::unordered_map<size_t, size_t> transient_live_allocs_;

  // Arena 3 Expert state (guarded by mu_).
  std::deque<ExpertBank> experts_;
  std::deque<PrefetchJob> prefetch_queue_;
  uint64_t expert_use_clock_ = 0;
  uint64_t expert_mapped_handles_ = 0;
  uint64_t expert_resident_layers_ = 0;

  // Suite-resettable counters (guarded by mu_).
  uint64_t super_to_fine_carves_ = 0;
  uint64_t fine_to_super_coalesces_ = 0;
  uint64_t transient_peak_handles_ = 0;
  uint64_t expert_evictions_kv_ = 0;
  uint64_t expert_evictions_transient_ = 0;
  uint64_t expert_wait_stalls_ = 0;
  uint64_t expert_h2d_bytes_ = 0;
  uint64_t expert_map_ns_ = 0;
  uint64_t kv_swap_outs_ = 0;
  uint64_t kv_swap_ins_ = 0;
  uint64_t kv_swap_d2h_bytes_ = 0;
  uint64_t kv_swap_h2d_bytes_ = 0;
};

}  // namespace crossfade::runtime

#endif  // CROSSFADE_RUNTIME_TRIPOOL_VMM_H_
