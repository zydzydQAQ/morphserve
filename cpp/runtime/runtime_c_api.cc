// Copyright 2026 Crossfade Authors.

#include "runtime_c_api.h"

#include "cuda_driver.h"
#include "numa_mirror.h"
#include "peer_transport.h"
#include "status.h"
#include "tripool_vmm.h"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <unordered_map>

using namespace crossfade::runtime;

static_assert(sizeof(CfVmmStatsC) == sizeof(VmmStats),
              "CfVmmStatsC layout must match VmmStats");

struct cf_vmm_handle {
  std::shared_ptr<TriPoolVMM> impl;
};
struct cf_mirror_handle {
  std::unique_ptr<NumaMirror> impl;
};
struct cf_h2d_lock_handle {
  std::unique_ptr<H2dLock> impl;
};
struct cf_transport_handle {
  std::unique_ptr<PeerTransport> impl;
};
struct cf_mem_bus_handle {
  std::shared_ptr<InMemoryPeerBus> impl;
};

namespace {

int RecordStatus(const Status& st) noexcept {
  if (st.ok()) {
    ClearTlsError();
    return CF_OK;
  }
  SetTlsError(st);
  return static_cast<int>(st.code());
}

template <typename Fn>
int GuardStatus(Fn&& fn) noexcept {
  try {
    return fn();
  } catch (const std::bad_alloc&) {
    return RecordStatus(Status::Oom("host bad_alloc"));
  } catch (const std::exception& e) {
    return RecordStatus(Status::Runtime(e.what()));
  } catch (...) {
    return RecordStatus(Status::Runtime("unknown C++ exception"));
  }
}

template <typename Ret, typename Fn>
Ret GuardValue(Ret fallback, Fn&& fn) noexcept {
  try {
    return fn();
  } catch (const std::bad_alloc&) {
    SetTlsError(Status::Oom("host bad_alloc"));
    return fallback;
  } catch (const std::exception& e) {
    SetTlsError(Status::Runtime(e.what()));
    return fallback;
  } catch (...) {
    SetTlsError(Status::Runtime("unknown C++ exception"));
    return fallback;
  }
}

template <typename Fn>
void GuardVoid(Fn&& fn) noexcept {
  try {
    fn();
  } catch (const std::bad_alloc&) {
    SetTlsError(Status::Oom("host bad_alloc"));
  } catch (const std::exception& e) {
    SetTlsError(Status::Runtime(e.what()));
  } catch (...) {
    SetTlsError(Status::Runtime("unknown C++ exception"));
  }
}

}  // namespace

extern "C" {

const char* cf_last_error(void) { return TlsErrorMessage(); }
int cf_last_error_code(void) { return TlsErrorCode(); }
void cf_free_bytes(uint8_t* p) { std::free(p); }

// --- TriPoolVMM ---

cf_vmm_t* cf_vmm_create(const CfVmmConfigC* cfg) {
  return GuardValue<cf_vmm_t*>(nullptr, [&]() -> cf_vmm_t* {
    ClearTlsError();
    VmmConfig vc;
    if (cfg) {
      vc.device = cfg->device;
      vc.super_pool_mib = cfg->super_pool_mib;
      vc.fine_kv_pool_mib = cfg->fine_kv_pool_mib;
      vc.super_handle_mib = cfg->super_handle_mib;
      vc.transient_va_gib = cfg->transient_va_gib;
      vc.kv_va_gib = cfg->kv_va_gib;
      vc.allow_overflow = cfg->allow_overflow != 0;
      vc.simulated = cfg->simulated != 0;
      vc.materialize_sim_va = cfg->materialize_sim_va != 0;
      vc.kv_swap_high_watermark = cfg->kv_swap_high_watermark;
      vc.kv_swap_low_watermark = cfg->kv_swap_low_watermark;
      vc.kv_swap_min_idle_s = cfg->kv_swap_min_idle_s;
      vc.max_pool_bytes = cfg->max_pool_bytes;
    }
    std::shared_ptr<TriPoolVMM> inst;
    Status st = TriPoolVMM::Create(vc, &inst);
    if (!st.ok()) {
      SetTlsError(st);
      return nullptr;
    }
    return new cf_vmm_handle{std::move(inst)};
  });
}

void cf_vmm_destroy(cf_vmm_t* h) {
  GuardVoid([&]() { delete h; });
}

int cf_vmm_shutdown(cf_vmm_t* h) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(h->impl->Shutdown());
  });
}

void cf_vmm_get_stats(cf_vmm_t* h, CfVmmStatsC* out) {
  static_assert(sizeof(VmmStats) == sizeof(CfVmmStatsC),
                "VmmStats and CfVmmStatsC layout mismatch");
  GuardVoid([&]() {
    if (!h || !h->impl || !out) return;
    const VmmStats s = h->impl->GetStats();
    std::memcpy(out, &s, sizeof(CfVmmStatsC));
  });
}

void cf_vmm_reset_suite_stats(cf_vmm_t* h) {
  GuardVoid([&]() {
    if (h && h->impl) h->impl->ResetSuiteStats();
  });
}

int cf_vmm_quick_pool_bytes(cf_vmm_t* h, uint64_t* pool_total,
                            uint64_t* pool_free, uint64_t* kv_free) {
  return GuardStatus([&]() -> int {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    h->impl->QuickPoolBytes(pool_total, pool_free, kv_free);
    return CF_OK;
  });
}

uint64_t cf_vmm_kv_free_bytes(cf_vmm_t* h, int for_dit,
                              uint64_t extra_driver_free_bytes) {
  return GuardValue<uint64_t>(0, [&]() -> uint64_t {
    return (h && h->impl)
               ? h->impl->KvFreeBytes(for_dit != 0, extra_driver_free_bytes)
               : 0;
  });
}

size_t cf_vmm_coalesce_fine_to_super(cf_vmm_t* h, size_t max_super) {
  return GuardValue<size_t>(0, [&]() -> size_t {
    return (h && h->impl) ? h->impl->CoalesceFineToSuper(max_super) : 0;
  });
}

size_t cf_vmm_release_free_overflow(cf_vmm_t* h, size_t target_bytes) {
  return GuardValue<size_t>(0, [&]() -> size_t {
    return (h && h->impl) ? h->impl->ReleaseFreeOverflow(target_bytes) : 0;
  });
}

void cf_vmm_scope_begin(cf_vmm_t* h) {
  GuardVoid([&]() {
    if (h && h->impl) h->impl->ScopeBegin();
  });
}

int cf_vmm_scope_end(cf_vmm_t* h, void* stream) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(h->impl->ScopeEnd(stream));
  });
}

void* cf_vmm_transient_alloc(cf_vmm_t* h, ssize_t size, void* stream) {
  return GuardValue<void*>(nullptr, [&]() -> void* {
    if (!h || !h->impl) {
      SetTlsError(Status::InvalidArg("null vmm"));
      return nullptr;
    }
    void* ptr = nullptr;
    Status st = h->impl->TransientAlloc(size, stream, &ptr);
    (void)RecordStatus(st);
    return st.ok() ? ptr : nullptr;
  });
}

void cf_vmm_transient_free(cf_vmm_t* h, void* ptr, ssize_t size, void* stream) {
  GuardVoid([&]() {
    if (h && h->impl) h->impl->TransientFree(ptr, size, stream);
  });
}

uint64_t cf_vmm_kv_session_create(cf_vmm_t* h) {
  return GuardValue<uint64_t>(0, [&]() -> uint64_t {
    return (h && h->impl) ? h->impl->KvSessionCreate() : 0;
  });
}

void cf_vmm_kv_session_destroy(cf_vmm_t* h, uint64_t session_id) {
  GuardVoid([&]() {
    if (h && h->impl) h->impl->KvSessionDestroy(session_id);
  });
}

void cf_vmm_kv_session_set_pinned(cf_vmm_t* h, uint64_t session_id,
                                  int pinned) {
  GuardVoid([&]() {
    if (h && h->impl) h->impl->KvSessionSetPinned(session_id, pinned != 0);
  });
}

int cf_vmm_kv_session_mark_active(cf_vmm_t* h, uint64_t session_id,
                                  void* stream) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(h->impl->KvSessionMarkActive(session_id, stream));
  });
}

size_t cf_vmm_kv_session_mark_thinking(cf_vmm_t* h, uint64_t session_id,
                                       const int32_t* region_ids,
                                       const size_t* valid_bytes,
                                       size_t num_regions,
                                       int trigger_watermark, void* stream) {
  return GuardValue<size_t>(0, [&]() -> size_t {
    return (h && h->impl)
               ? h->impl->KvSessionMarkThinking(session_id, region_ids,
                                                valid_bytes, num_regions,
                                                trigger_watermark != 0, stream)
               : 0;
  });
}

int cf_vmm_kv_session_any_swapped(cf_vmm_t* h, uint64_t session_id) {
  return GuardValue<int>(0, [&]() {
    return (h && h->impl && h->impl->KvSessionAnySwapped(session_id)) ? 1 : 0;
  });
}

size_t cf_vmm_reclaim_thinking_kv(cf_vmm_t* h, size_t target_bytes, int sync,
                                  const uint64_t* exclude_sessions,
                                  size_t n_excludes, void* stream) {
  return GuardValue<size_t>(0, [&]() -> size_t {
    return (h && h->impl)
               ? h->impl->ReclaimThinkingKv(target_bytes, sync != 0,
                                            exclude_sessions, n_excludes, stream)
               : 0;
  });
}

size_t cf_vmm_maybe_evict_watermark(cf_vmm_t* h, int sync,
                                    const uint64_t* exclude_sessions,
                                    size_t n_excludes,
                                    size_t extra_needed_bytes, int for_dit,
                                    void* stream) {
  return GuardValue<size_t>(0, [&]() -> size_t {
    return (h && h->impl)
               ? h->impl->MaybeEvictWatermark(sync != 0, exclude_sessions,
                                              n_excludes, extra_needed_bytes,
                                              for_dit != 0, stream)
               : 0;
  });
}

int32_t cf_vmm_kv_region_alloc(cf_vmm_t* h, size_t max_va_bytes,
                               uint64_t session_id) {
  return GuardValue<int32_t>(-1, [&]() -> int32_t {
    if (!h || !h->impl) {
      SetTlsError(Status::InvalidArg("null vmm"));
      return -1;
    }
    int32_t rid = -1;
    Status st = h->impl->KvRegionAlloc(max_va_bytes, session_id, &rid);
    (void)RecordStatus(st);
    return st.ok() ? rid : -1;
  });
}

uint64_t cf_vmm_kv_region_ensure(cf_vmm_t* h, int32_t region_id,
                                 size_t needed_bytes, void* stream) {
  return GuardValue<uint64_t>(0, [&]() -> uint64_t {
    if (!h || !h->impl) {
      SetTlsError(Status::InvalidArg("null vmm"));
      return 0;
    }
    uint64_t va = 0;
    Status st = h->impl->KvRegionEnsure(region_id, needed_bytes, stream, &va);
    (void)RecordStatus(st);
    return st.ok() ? va : 0;
  });
}

uint64_t cf_vmm_kv_region_va(cf_vmm_t* h, int32_t region_id) {
  return GuardValue<uint64_t>(0, [&]() -> uint64_t {
    return (h && h->impl) ? h->impl->KvRegionVa(region_id) : 0;
  });
}

size_t cf_vmm_kv_region_mapped_bytes(cf_vmm_t* h, int32_t region_id) {
  return GuardValue<size_t>(0, [&]() -> size_t {
    return (h && h->impl) ? h->impl->KvRegionMappedBytes(region_id) : 0;
  });
}

int cf_vmm_kv_regions_free_batch(cf_vmm_t* h, const int32_t* region_ids,
                                 size_t count, void* stream) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(h->impl->KvRegionsFreeBatch(region_ids, count, stream));
  });
}

int cf_vmm_kv_region_swap_out_async(cf_vmm_t* h, int32_t region_id,
                                    size_t valid_bytes, void* compute_stream) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(
        h->impl->KvRegionSwapOutAsync(region_id, valid_bytes, compute_stream));
  });
}

int cf_vmm_kv_region_swap_in_async(cf_vmm_t* h, int32_t region_id,
                                   void* target_stream) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(h->impl->KvRegionSwapInAsync(region_id, target_stream));
  });
}

int cf_vmm_kv_region_is_swapped(cf_vmm_t* h, int32_t region_id) {
  return GuardValue<int>(0, [&]() {
    return (h && h->impl && h->impl->KvRegionIsSwapped(region_id)) ? 1 : 0;
  });
}

int cf_vmm_kv_region_host_swap_view(cf_vmm_t* h, int32_t region_id,
                                    uint64_t* out_host_ptr,
                                    size_t* out_valid_bytes) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(
        h->impl->KvRegionHostSwapView(region_id, out_host_ptr, out_valid_bytes));
  });
}

int cf_vmm_kv_flush_swaps(cf_vmm_t* h) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(h->impl->KvFlushSwaps());
  });
}

int cf_vmm_expert_register(cf_vmm_t* h, int num_layers,
                           const size_t* layer_strides_mib,
                           void* host_pinned_base, size_t host_bytes) {
  return GuardValue<int>(-1, [&]() {
    if (!h || !h->impl) {
      SetTlsError(Status::InvalidArg("null vmm"));
      return -1;
    }
    int eid = -1;
    Status st = h->impl->ExpertRegister(num_layers, layer_strides_mib,
                                        host_pinned_base, host_bytes, &eid);
    (void)RecordStatus(st);
    return st.ok() ? eid : -1;
  });
}

uint64_t cf_vmm_expert_layer_va(cf_vmm_t* h, int expert_id, int layer_idx) {
  return GuardValue<uint64_t>(0, [&]() -> uint64_t {
    return (h && h->impl) ? h->impl->ExpertLayerVa(expert_id, layer_idx) : 0;
  });
}

size_t cf_vmm_expert_layer_stride_bytes(cf_vmm_t* h, int expert_id,
                                        int layer_idx) {
  return GuardValue<size_t>(0, [&]() -> size_t {
    return (h && h->impl) ? h->impl->ExpertLayerStrideBytes(expert_id, layer_idx)
                          : 0;
  });
}

int cf_vmm_expert_set_pinned(cf_vmm_t* h, int expert_id, int pinned) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(h->impl->ExpertSetPinned(expert_id, pinned != 0));
  });
}

int cf_vmm_expert_set_host_mirror(cf_vmm_t* h, int expert_id,
                                  void* host_pinned_base, size_t host_bytes) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(
        h->impl->ExpertSetHostMirror(expert_id, host_pinned_base, host_bytes));
  });
}

int cf_vmm_expert_set_layer_used_bytes(cf_vmm_t* h, int expert_id,
                                       int layer_idx, size_t used_bytes) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(
        h->impl->ExpertSetLayerUsedBytes(expert_id, layer_idx, used_bytes));
  });
}

int cf_vmm_expert_load_sync(cf_vmm_t* h, int expert_id, int start_layer,
                            int end_layer) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(
        h->impl->ExpertLoadSync(expert_id, start_layer, end_layer));
  });
}

int cf_vmm_expert_prefetch_async(cf_vmm_t* h, int expert_id, int start_layer,
                                 int end_layer) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(
        h->impl->ExpertPrefetchAsync(expert_id, start_layer, end_layer));
  });
}

int cf_vmm_expert_wait_layer(cf_vmm_t* h, int expert_id, int layer_idx,
                             void* compute_stream) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(
        h->impl->ExpertWaitLayer(expert_id, layer_idx, compute_stream));
  });
}

int cf_vmm_expert_sync_h2d(cf_vmm_t* h, int expert_id) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(h->impl->ExpertSyncH2d(expert_id));
  });
}

int cf_vmm_expert_evict_range(cf_vmm_t* h, int expert_id, int start_layer,
                              int end_layer, void* stream) {
  return GuardStatus([&]() {
    if (!h || !h->impl) return RecordStatus(Status::InvalidArg("null vmm"));
    return RecordStatus(
        h->impl->ExpertEvictRange(expert_id, start_layer, end_layer, stream));
  });
}

int cf_vmm_expert_is_resident(cf_vmm_t* h, int expert_id, int layer_idx) {
  return GuardValue<int>(0, [&]() {
    return (h && h->impl && h->impl->ExpertIsResident(expert_id, layer_idx)) ? 1
                                                                             : 0;
  });
}

int cf_vmm_expert_resident_count(cf_vmm_t* h, int expert_id) {
  return GuardValue<int>(0, [&]() {
    return (h && h->impl) ? h->impl->ExpertResidentCount(expert_id) : 0;
  });
}

size_t cf_vmm_ensure_expert_headroom(cf_vmm_t* h, int expert_id,
                                     size_t needed_bytes,
                                     const uint64_t* exclude_sessions,
                                     size_t n_excludes, void* stream) {
  return GuardValue<size_t>(0, [&]() -> size_t {
    return (h && h->impl)
               ? h->impl->EnsureExpertHeadroom(expert_id, needed_bytes,
                                               exclude_sessions, n_excludes,
                                               stream)
               : 0;
  });
}

// --- CUDA Driver memcpy & PyTorch CUDAPluggableAllocator hooks ---

int cf_cuda_memcpy_htod(int device, uint64_t dst_va, const void* src_host,
                        size_t nbytes) {
  return GuardStatus([&]() {
    Status st;
    CudaDriver* drv = CudaDriver::Get(&st);
    if (!drv) return RecordStatus(st);
    return RecordStatus(drv->MemcpyHtoD(device, dst_va, src_host, nbytes));
  });
}

int cf_cuda_memcpy_dtoh(int device, void* dst_host, uint64_t src_va,
                        size_t nbytes) {
  return GuardStatus([&]() {
    Status st;
    CudaDriver* drv = CudaDriver::Get(&st);
    if (!drv) return RecordStatus(st);
    return RecordStatus(drv->MemcpyDtoH(device, dst_host, src_va, nbytes));
  });
}

void* cf_alloc(ssize_t size, int device, void* stream) {
  return GuardValue<void*>(nullptr, [&]() -> void* {
    auto inst = TriPoolVMM::ActiveDevice(device);
    if (!inst) return nullptr;
    void* ptr = nullptr;
    Status st = inst->TransientAlloc(size, stream, &ptr);
    (void)RecordStatus(st);
    return st.ok() ? ptr : nullptr;
  });
}

void cf_free(void* ptr, ssize_t size, int device, void* stream) {
  GuardVoid([&]() {
    if (auto inst = TriPoolVMM::ActiveDevice(device)) {
      inst->TransientFree(ptr, size, stream);
    }
  });
}

// --- NumaMirror & H2dLock ---

cf_mirror_t* cf_mirror_create(size_t nbytes, int numa_node, const char* name,
                              const void* populate_data, size_t populate_len) {
  return GuardValue<cf_mirror_t*>(nullptr, [&]() -> cf_mirror_t* {
    std::unique_ptr<NumaMirror> m;
    Status st = NumaMirror::Create(nbytes, numa_node,
                                   name ? std::string(name) : "cf_mirror",
                                   populate_data, populate_len, &m);
    if (!st.ok()) {
      SetTlsError(st);
      return nullptr;
    }
    ClearTlsError();
    return new cf_mirror_handle{std::move(m)};
  });
}

cf_mirror_t* cf_mirror_attach_proc_fd(int leader_pid, int leader_fd,
                                      size_t nbytes, int numa_node) {
  return GuardValue<cf_mirror_t*>(nullptr, [&]() -> cf_mirror_t* {
    std::unique_ptr<NumaMirror> m;
    Status st =
        NumaMirror::AttachProcFd(leader_pid, leader_fd, nbytes, numa_node, &m);
    if (!st.ok()) {
      SetTlsError(st);
      return nullptr;
    }
    ClearTlsError();
    return new cf_mirror_handle{std::move(m)};
  });
}

void cf_mirror_destroy(cf_mirror_t* m) {
  GuardVoid([&]() { delete m; });
}

int cf_mirror_info(const cf_mirror_t* m, CfMirrorInfoC* out) {
  return GuardStatus([&]() -> int {
    if (!m || !m->impl || !out) {
      return RecordStatus(Status::InvalidArg("null mirror or out"));
    }
    const MirrorInfo info = m->impl->Info();
    out->ptr = info.ptr;
    out->nbytes = info.nbytes;
    out->fd = info.fd;
    out->numa_node = info.numa_node;
    out->inode = info.inode;
    out->numa_bound = info.numa_bound ? 1 : 0;
    out->is_pinned = info.is_pinned ? 1 : 0;
    return CF_OK;
  });
}

int cf_mirror_pin_cuda(cf_mirror_t* m, int simulated) {
  return GuardStatus([&]() {
    if (!m || !m->impl) return RecordStatus(Status::InvalidArg("null mirror"));
    return RecordStatus(m->impl->PinCuda(simulated != 0));
  });
}

void cf_mirror_unpin_cuda(cf_mirror_t* m) {
  GuardVoid([&]() {
    if (m && m->impl) m->impl->UnpinCuda();
  });
}

int cf_mirror_write(cf_mirror_t* m, size_t offset, const void* src,
                    size_t len) {
  return GuardStatus([&]() {
    if (!m || !m->impl) return RecordStatus(Status::InvalidArg("null mirror"));
    return RecordStatus(m->impl->Write(offset, src, len));
  });
}

int cf_mirror_read(const cf_mirror_t* m, size_t offset, void* dst, size_t len) {
  return GuardStatus([&]() {
    if (!m || !m->impl) return RecordStatus(Status::InvalidArg("null mirror"));
    return RecordStatus(m->impl->Read(offset, dst, len));
  });
}

double cf_mirror_stream_h2d_gbps(cf_mirror_t* m, uint64_t dst_dev_ptr,
                                 size_t dst_nbytes, size_t chunk_bytes,
                                 void* cuda_stream) {
  return GuardValue<double>(-1.0, [&]() {
    if (!m || !m->impl) return -1.0;
    double gbps = 0.0;
    Status st = m->impl->StreamH2dGbps(dst_dev_ptr, dst_nbytes, chunk_bytes,
                                       cuda_stream, &gbps);
    (void)RecordStatus(st);
    return st.ok() ? gbps : -1.0;
  });
}

cf_h2d_lock_t* cf_h2d_lock_create(const int* gpu_ids, const int* group_ids,
                                  size_t count, int max_concurrent_per_half,
                                  const char* lock_dir) {
  return GuardValue<cf_h2d_lock_t*>(nullptr, [&]() -> cf_h2d_lock_t* {
    std::unordered_map<int, int> mapping;
    for (size_t i = 0; i < count && gpu_ids && group_ids; ++i) {
      mapping[gpu_ids[i]] = group_ids[i];
    }
    return new cf_h2d_lock_handle{std::make_unique<H2dLock>(
        std::move(mapping), max_concurrent_per_half,
        lock_dir ? std::string(lock_dir) : "/tmp/crossfade_h2d_locks")};
  });
}

void cf_h2d_lock_destroy(cf_h2d_lock_t* l) {
  GuardVoid([&]() { delete l; });
}

int cf_h2d_lock_acquire_thread(cf_h2d_lock_t* l, int gpu_id) {
  return GuardStatus([&]() {
    if (!l || !l->impl) return RecordStatus(Status::InvalidArg("null h2d_lock"));
    return RecordStatus(l->impl->AcquireThread(gpu_id));
  });
}

void cf_h2d_lock_release_thread(cf_h2d_lock_t* l, int gpu_id) {
  GuardVoid([&]() {
    if (l && l->impl) l->impl->ReleaseThread(gpu_id);
  });
}

int cf_h2d_lock_acquire_flock(cf_h2d_lock_t* l, int gpu_id, int* out_group_id) {
  return GuardValue<int>(-1, [&]() {
    if (!l || !l->impl) return -1;
    int fd = -1;
    Status st = l->impl->AcquireFlock(gpu_id, &fd, out_group_id);
    (void)RecordStatus(st);
    return st.ok() ? fd : -1;
  });
}

void cf_h2d_lock_release_flock(int fd) {
  GuardVoid([&]() { H2dLock::ReleaseFlock(fd); });
}

// --- PeerTransport ---

int cf_nccl_generate_uid(const char* hint_lib_path, uint8_t out_uid_128[128]) {
  return GuardStatus([&]() {
    return RecordStatus(
        NcclPeerAdapter::GenerateUniqueId(hint_lib_path, out_uid_128));
  });
}

cf_transport_t* cf_nccl_create(int rank, int world_size,
                               const uint8_t uid_128[128], int device_index,
                               const char* hint_lib_path) {
  return GuardValue<cf_transport_t*>(nullptr, [&]() -> cf_transport_t* {
    std::unique_ptr<PeerTransport> t;
    Status st = NcclPeerAdapter::Create(rank, world_size, uid_128, device_index,
                                        hint_lib_path, &t);
    if (!st.ok()) {
      SetTlsError(st);
      return nullptr;
    }
    ClearTlsError();
    return new cf_transport_handle{std::move(t)};
  });
}

cf_transport_t* cf_tcp_create(int rank, int world_size, const char* bind_host) {
  return GuardValue<cf_transport_t*>(nullptr, [&]() -> cf_transport_t* {
    std::unique_ptr<PeerTransport> t;
    Status st = TcpPeerAdapter::Create(
        rank, world_size, bind_host ? std::string(bind_host) : "127.0.0.1", &t);
    if (!st.ok()) {
      SetTlsError(st);
      return nullptr;
    }
    ClearTlsError();
    return new cf_transport_handle{std::move(t)};
  });
}

int cf_tcp_bound_port(const cf_transport_t* t) {
  return GuardValue<int>(-1, [&]() {
    return (t && t->impl) ? t->impl->BoundPort() : -1;
  });
}

int cf_tcp_set_peer(cf_transport_t* t, int peer_rank, const char* host,
                    int port) {
  return GuardStatus([&]() {
    if (!t || !t->impl || !host) {
      return RecordStatus(Status::InvalidArg("null tcp transport or host"));
    }
    return RecordStatus(t->impl->SetPeerEndpoint(peer_rank, host, port));
  });
}

cf_mem_bus_t* cf_mem_bus_create(int world_size) {
  return GuardValue<cf_mem_bus_t*>(nullptr, [&]() -> cf_mem_bus_t* {
    return new cf_mem_bus_handle{std::make_shared<InMemoryPeerBus>(world_size)};
  });
}

void cf_mem_bus_destroy(cf_mem_bus_t* b) {
  GuardVoid([&]() { delete b; });
}

cf_transport_t* cf_mem_bus_endpoint(cf_mem_bus_t* b, int rank) {
  return GuardValue<cf_transport_t*>(nullptr, [&]() -> cf_transport_t* {
    if (!b || !b->impl) {
      SetTlsError(Status::InvalidArg("null mem_bus"));
      return nullptr;
    }
    std::unique_ptr<PeerTransport> t;
    Status st = b->impl->CreateEndpoint(rank, &t);
    if (!st.ok()) {
      SetTlsError(st);
      return nullptr;
    }
    ClearTlsError();
    return new cf_transport_handle{std::move(t)};
  });
}

int cf_mem_bus_put_shm(cf_mem_bus_t* b, const char* name, const void* data,
                       size_t nbytes) {
  return GuardStatus([&]() -> int {
    if (!b || !b->impl || !name) {
      return RecordStatus(Status::InvalidArg("null mem_bus or name"));
    }
    b->impl->PutShm(name, data, nbytes);
    return CF_OK;
  });
}

size_t cf_mem_bus_pop_shm(cf_mem_bus_t* b, const char* name,
                          uint8_t** out_buf) {
  return GuardValue<size_t>(0, [&]() -> size_t {
    if (!b || !b->impl || !name || !out_buf) return 0;
    *out_buf = nullptr;
    std::vector<uint8_t> raw = b->impl->PopShm(name);
    if (raw.empty()) return 0;
    auto* buf = static_cast<uint8_t*>(std::malloc(raw.size()));
    if (!buf) return 0;
    std::memcpy(buf, raw.data(), raw.size());
    *out_buf = buf;
    return raw.size();
  });
}

double cf_transport_send(cf_transport_t* t, const void* src_ptr, size_t nbytes,
                         int dst_rank, void* cuda_stream, int sync_stream) {
  return GuardValue<double>(-1.0, [&]() {
    if (!t || !t->impl) {
      SetTlsError(Status::InvalidArg("null transport"));
      return -1.0;
    }
    double ms = 0.0;
    Status st = t->impl->SendBytes(src_ptr, nbytes, dst_rank, cuda_stream,
                                   sync_stream != 0, &ms);
    (void)RecordStatus(st);
    return st.ok() ? ms : -1.0;
  });
}

int cf_transport_recv(cf_transport_t* t, void* dst_ptr, size_t nbytes,
                      int src_rank, void* cuda_stream, int sync_stream,
                      size_t* out_actual_bytes, double* out_elapsed_ms) {
  return GuardStatus([&]() {
    if (!t || !t->impl) return RecordStatus(Status::InvalidArg("null transport"));
    return RecordStatus(t->impl->RecvBytes(dst_ptr, nbytes, src_rank, cuda_stream,
                                           sync_stream != 0, out_actual_bytes,
                                           out_elapsed_ms));
  });
}

int cf_transport_wait_event(cf_transport_t* t, void* cu_event,
                            void* cuda_stream) {
  return GuardStatus([&]() {
    if (!t || !t->impl) return RecordStatus(Status::InvalidArg("null transport"));
    return RecordStatus(t->impl->WaitCudaEvent(cu_event, cuda_stream));
  });
}

int cf_transport_record_event(cf_transport_t* t, void* cu_event,
                              void* cuda_stream) {
  return GuardStatus([&]() {
    if (!t || !t->impl) return RecordStatus(Status::InvalidArg("null transport"));
    return RecordStatus(t->impl->RecordCudaEvent(cu_event, cuda_stream));
  });
}

int cf_transport_sync_stream(cf_transport_t* t, void* cuda_stream) {
  return GuardStatus([&]() {
    if (!t || !t->impl) return RecordStatus(Status::InvalidArg("null transport"));
    return RecordStatus(t->impl->SyncTransferStream(cuda_stream));
  });
}

void cf_transport_close(cf_transport_t* t) {
  GuardVoid([&]() {
    if (t && t->impl) t->impl->Close();
  });
}

void cf_transport_destroy(cf_transport_t* t) {
  GuardVoid([&]() { delete t; });
}

}  // extern "C"
