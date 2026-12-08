// Copyright 2026 Crossfade Authors.

#include "page_backend.h"

#include "cuda_driver.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

namespace crossfade::runtime {

namespace {

CUmemAllocationProp MakeDeviceProp(int device) noexcept {
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  return prop;
}

CUmemAccessDesc MakeDeviceRwAccess(int device) noexcept {
  CUmemAccessDesc acc = {};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = device;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return acc;
}

}  // namespace

// ==================== CudaPageAdapter ====================

Status CudaPageAdapter::Create(int device, std::unique_ptr<PageBackend>* out) {
  if (!out) return Status::InvalidArg("null out PageBackend");
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  st = drv->Check(drv->cuInit(0), "cuInit");
  if (!st.ok()) return st;
  CUdevice dev = 0;
  st = drv->Check(drv->cuDeviceGet(&dev, device), "cuDeviceGet");
  if (!st.ok()) return st;
  CUcontext ctx = nullptr;
  st = drv->Check(drv->cuDevicePrimaryCtxRetain(&ctx, dev),
                  "cuDevicePrimaryCtxRetain");
  if (!st.ok()) return st;

  std::unique_ptr<CudaPageAdapter> adapter(new CudaPageAdapter(device));
  adapter->cu_dev_ = dev;
  adapter->primary_ctx_ = ctx;

  CUcontext cur = nullptr;
  st = drv->Check(drv->cuCtxGetCurrent(&cur), "cuCtxGetCurrent");
  if (st.ok() && cur != ctx) {
    st = drv->Check(drv->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
  }
  if (st.ok()) {
    const CUmemAllocationProp prop = MakeDeviceProp(device);
    st = drv->Check(drv->cuMemGetAllocationGranularity(
                        &adapter->min_gran_, &prop,
                        CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                    "cuMemGetAllocationGranularity");
  }
  if (!st.ok()) return st;
  *out = std::move(adapter);
  return Status::Ok();
}

CudaPageAdapter::~CudaPageAdapter() noexcept {
  if (primary_ctx_) {
    if (CudaDriver* drv = CudaDriver::Get()) {
      drv->cuDevicePrimaryCtxRelease(static_cast<CUdevice>(cu_dev_));
    }
    primary_ctx_ = nullptr;
  }
}

uint64_t CudaPageAdapter::DriverFreeOverflowBytes() const noexcept {
  if (!primary_ctx_) return 0;
  CudaDriver* drv = CudaDriver::Get();
  if (!drv) return 0;
  CUcontext prev = nullptr;
  const bool got_prev = (drv->cuCtxGetCurrent(&prev) == CUDA_SUCCESS);
  const auto target = reinterpret_cast<CUcontext>(primary_ctx_);
  bool switched = false;
  if (!got_prev || prev != target) {
    if (drv->cuCtxSetCurrent(target) != CUDA_SUCCESS) return 0;
    switched = true;
  }
  size_t free_b = 0;
  size_t total_b = 0;
  const CUresult rc = drv->cuMemGetInfo(&free_b, &total_b);
  if (switched && got_prev) drv->cuCtxSetCurrent(prev);
  if (rc != CUDA_SUCCESS) return 0;
  const uint64_t reserve =
      std::min<uint64_t>(1536ULL << 20, static_cast<uint64_t>(total_b) / 16ULL);
  return (free_b > reserve) ? (static_cast<uint64_t>(free_b) - reserve) : 0ULL;
}

Status CudaPageAdapter::EnsureContext() {
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  CUcontext cur = nullptr;
  st = drv->Check(drv->cuCtxGetCurrent(&cur), "cuCtxGetCurrent");
  if (!st.ok()) return st;
  if (cur != reinterpret_cast<CUcontext>(primary_ctx_) && primary_ctx_) {
    return drv->Check(drv->cuCtxSetCurrent(reinterpret_cast<CUcontext>(primary_ctx_)),
                      "cuCtxSetCurrent");
  }
  return Status::Ok();
}

Status CudaPageAdapter::SyncContext() {
  Status st = EnsureContext();
  if (!st.ok()) return st;
  CudaDriver* drv = CudaDriver::Get(&st);
  return drv ? drv->Check(drv->cuCtxSynchronize(), "cuCtxSynchronize") : st;
}

Status CudaPageAdapter::ReserveVa(size_t bytes, size_t alignment,
                                  uint64_t* out_va) {
  if (!out_va) return Status::InvalidArg("null out_va");
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  CUdeviceptr va = 0;
  st = drv->Check(drv->cuMemAddressReserve(&va, bytes, alignment, 0, 0),
                  "cuMemAddressReserve");
  if (st.ok()) *out_va = static_cast<uint64_t>(va);
  return st;
}

void CudaPageAdapter::FreeVa(uint64_t va, size_t bytes) noexcept {
  if (va && bytes > 0) {
    if (CudaDriver* drv = CudaDriver::Get()) {
      drv->cuMemAddressFree(static_cast<CUdeviceptr>(va), bytes);
    }
  }
}

Status CudaPageAdapter::CreatePhysHandle(size_t bytes, uint64_t* out_handle) {
  if (!out_handle) return Status::InvalidArg("null out_handle");
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  const CUmemAllocationProp prop = MakeDeviceProp(device_);
  CUmemGenericAllocationHandle h = 0;
  st = drv->Check(drv->cuMemCreate(&h, bytes, &prop, 0), "cuMemCreate");
  if (st.ok()) *out_handle = static_cast<uint64_t>(h);
  return st;
}

void CudaPageAdapter::ReleasePhysHandle(uint64_t handle, size_t) noexcept {
  if (handle) {
    if (CudaDriver* drv = CudaDriver::Get()) {
      drv->cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handle));
    }
  }
}

Status CudaPageAdapter::MapRange(uint64_t va, size_t bytes, uint64_t handle,
                                 bool) {
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  return drv->Check(
      drv->cuMemMap(static_cast<CUdeviceptr>(va), bytes, 0,
                    static_cast<CUmemGenericAllocationHandle>(handle), 0),
      "cuMemMap");
}

Status CudaPageAdapter::UnmapRange(uint64_t va, size_t bytes, bool) {
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  return drv->Check(drv->cuMemUnmap(static_cast<CUdeviceptr>(va), bytes),
                    "cuMemUnmap");
}

Status CudaPageAdapter::SetAccessRw(uint64_t va, size_t bytes, bool) {
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  const CUmemAccessDesc acc = MakeDeviceRwAccess(device_);
  return drv->Check(
      drv->cuMemSetAccess(static_cast<CUdeviceptr>(va), bytes, &acc, 1),
      "cuMemSetAccess");
}

Status CudaPageAdapter::CreateStream(bool high_priority, void** out_stream) {
  if (!out_stream) return Status::InvalidArg("null out_stream");
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  CUstream s = nullptr;
  if (high_priority) {
    int least = 0;
    int greatest = 0;
    if (drv->cuCtxGetStreamPriorityRange(&least, &greatest) == CUDA_SUCCESS) {
      st = drv->Check(
          drv->cuStreamCreateWithPriority(&s, CU_STREAM_NON_BLOCKING, greatest),
          "cuStreamCreateWithPriority");
      if (st.ok()) *out_stream = s;
      return st;
    }
  }
  st = drv->Check(drv->cuStreamCreate(&s, CU_STREAM_NON_BLOCKING),
                  "cuStreamCreate");
  if (st.ok()) *out_stream = s;
  return st;
}

void CudaPageAdapter::DestroyStream(void* stream) noexcept {
  if (stream) {
    if (CudaDriver* drv = CudaDriver::Get()) {
      drv->cuStreamDestroy(reinterpret_cast<CUstream>(stream));
    }
  }
}

Status CudaPageAdapter::SyncStream(void* stream) {
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  return drv->Check(drv->cuStreamSynchronize(reinterpret_cast<CUstream>(stream)),
                    "cuStreamSynchronize");
}

Status CudaPageAdapter::CreateEvent(void** out_event) {
  if (!out_event) return Status::InvalidArg("null out_event");
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  CUevent ev = nullptr;
  st = drv->Check(drv->cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING),
                  "cuEventCreate");
  if (st.ok()) *out_event = ev;
  return st;
}

void CudaPageAdapter::DestroyEvent(void* ev) noexcept {
  if (ev) {
    if (CudaDriver* drv = CudaDriver::Get()) {
      drv->cuEventDestroy(reinterpret_cast<CUevent>(ev));
    }
  }
}

Status CudaPageAdapter::RecordEvent(void* ev, void* stream) {
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  return drv->Check(drv->cuEventRecord(reinterpret_cast<CUevent>(ev),
                                       reinterpret_cast<CUstream>(stream)),
                    "cuEventRecord");
}

Status CudaPageAdapter::StreamWaitEvent(void* stream, void* ev) {
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  return drv->Check(drv->cuStreamWaitEvent(reinterpret_cast<CUstream>(stream),
                                           reinterpret_cast<CUevent>(ev), 0),
                    "cuStreamWaitEvent");
}

Status CudaPageAdapter::SyncEvent(void* ev) {
  if (!ev) return Status::Ok();
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  return drv->Check(drv->cuEventSynchronize(reinterpret_cast<CUevent>(ev)),
                    "cuEventSynchronize");
}

Status CudaPageAdapter::AllocHostPinned(size_t bytes, void** out_ptr) {
  if (!out_ptr) return Status::InvalidArg("null out_ptr");
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  void* ptr = nullptr;
  st = drv->Check(drv->cuMemHostAlloc(&ptr, bytes, CU_MEMHOSTALLOC_PORTABLE),
                  "cuMemHostAlloc");
  if (st.ok()) *out_ptr = ptr;
  return st;
}

void CudaPageAdapter::FreeHostPinned(void* ptr) noexcept {
  if (ptr) {
    if (CudaDriver* drv = CudaDriver::Get()) drv->cuMemFreeHost(ptr);
  }
}

Status CudaPageAdapter::MemcpyH2dAsync(uint64_t dst_va, const void* src_host,
                                       size_t bytes, void* stream) {
  if (bytes == 0) return Status::Ok();
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  return drv->Check(
      drv->cuMemcpyHtoDAsync(static_cast<CUdeviceptr>(dst_va), src_host, bytes,
                             reinterpret_cast<CUstream>(stream)),
      "cuMemcpyHtoDAsync");
}

Status CudaPageAdapter::MemcpyD2hAsync(void* dst_host, uint64_t src_va,
                                       size_t bytes, void* stream) {
  if (bytes == 0) return Status::Ok();
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  return drv->Check(
      drv->cuMemcpyDtoHAsync(dst_host, static_cast<CUdeviceptr>(src_va), bytes,
                             reinterpret_cast<CUstream>(stream)),
      "cuMemcpyDtoHAsync");
}

// ==================== HostMmapPageAdapter ====================

HostMmapPageAdapter::HostMmapPageAdapter(int device, size_t min_gran_bytes,
                                         bool materialize_va)
    : device_(device),
      min_gran_(std::max<size_t>(4096, min_gran_bytes)),
      materialize_va_(materialize_va) {}

HostMmapPageAdapter::~HostMmapPageAdapter() noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  for (const auto& [va, len] : reserved_vas_) {
    ::munmap(reinterpret_cast<void*>(va), len);
  }
  reserved_vas_.clear();
  mapped_rw_ranges_.clear();
  active_streams_.clear();
  event_epochs_.clear();
}

void HostMmapPageAdapter::AddRwRangeLocked(uint64_t start, uint64_t end) {
  if (start >= end) return;
  auto it = mapped_rw_ranges_.upper_bound(start);
  if (it != mapped_rw_ranges_.begin()) {
    auto prev = std::prev(it);
    if (prev->second >= start) {
      start = prev->first;
      end = std::max(end, prev->second);
      mapped_rw_ranges_.erase(prev);
    }
  }
  while (it != mapped_rw_ranges_.end() && it->first <= end) {
    end = std::max(end, it->second);
    it = mapped_rw_ranges_.erase(it);
  }
  mapped_rw_ranges_[start] = end;
}

bool HostMmapPageAdapter::RemoveRwRangeLocked(uint64_t start, uint64_t end) {
  if (start >= end) return false;
  bool any = false;
  auto it = mapped_rw_ranges_.upper_bound(start);
  if (it != mapped_rw_ranges_.begin()) {
    auto prev = std::prev(it);
    if (prev->second > start) it = prev;
  }
  while (it != mapped_rw_ranges_.end() && it->first < end) {
    any = true;
    const uint64_t s = it->first;
    const uint64_t e = it->second;
    it = mapped_rw_ranges_.erase(it);
    if (s < start) mapped_rw_ranges_[s] = start;
    if (e > end) mapped_rw_ranges_[end] = e;
  }
  return any;
}

bool HostMmapPageAdapter::IsRwCoveredLocked(uint64_t start,
                                            uint64_t end) const {
  if (start >= end) return true;
  auto it = mapped_rw_ranges_.upper_bound(start);
  if (it == mapped_rw_ranges_.begin()) return false;
  --it;
  return it->first <= start && it->second >= end;
}

Status HostMmapPageAdapter::ReserveVa(size_t bytes, size_t alignment,
                                      uint64_t* out_va) {
  if (!out_va) return Status::InvalidArg("null out_va");
  if (alignment > 0 && (alignment & (alignment - 1)) != 0) {
    return Status::InvalidArg("alignment must be a power of 2");
  }
  const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  const size_t eff_align = std::max({page_sz, size_t{4096}, alignment});
  const size_t eff_bytes =
      ((std::max<size_t>(1, bytes) + page_sz - 1) / page_sz) * page_sz;
  const size_t over_bytes = eff_bytes + eff_align;
  int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
  flags |= MAP_NORESERVE;
#endif
  void* raw = ::mmap(nullptr, over_bytes, PROT_NONE, flags, -1, 0);
  if (raw == MAP_FAILED) {
    return Status::Runtime(std::string("mmap(PROT_NONE) failed: ") +
                           std::strerror(errno));
  }
  const uintptr_t raw_u = reinterpret_cast<uintptr_t>(raw);
  const uintptr_t aligned_u = (raw_u + eff_align - 1) & ~(eff_align - 1);
  const size_t lead = aligned_u - raw_u;
  const size_t trail = over_bytes - lead - eff_bytes;
  if (lead > 0) ::munmap(reinterpret_cast<void*>(raw_u), lead);
  if (trail > 0) ::munmap(reinterpret_cast<void*>(aligned_u + eff_bytes), trail);

  const uint64_t va = static_cast<uint64_t>(aligned_u);
  std::lock_guard<std::mutex> lock(mu_);
  reserved_vas_[va] = eff_bytes;
  *out_va = va;
  return Status::Ok();
}

void HostMmapPageAdapter::FreeVa(uint64_t va, size_t bytes) noexcept {
  if (!va) return;
  size_t len = bytes;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = reserved_vas_.find(va);
    if (it != reserved_vas_.end()) {
      len = it->second;
      reserved_vas_.erase(it);
    }
    if (len > 0) RemoveRwRangeLocked(va, va + len);
  }
  if (len > 0) ::munmap(reinterpret_cast<void*>(va), len);
}

Status HostMmapPageAdapter::CreatePhysHandle(size_t, uint64_t* out_handle) {
  if (!out_handle) return Status::InvalidArg("null out_handle");
  std::lock_guard<std::mutex> lock(mu_);
  *out_handle = next_id_++;
  return Status::Ok();
}

void HostMmapPageAdapter::ReleasePhysHandle(uint64_t, size_t) noexcept {}

Status HostMmapPageAdapter::MapRange(uint64_t va, size_t bytes, uint64_t,
                                     bool need_host_access) {
  if (bytes == 0 || !va) return Status::Ok();
  std::lock_guard<std::mutex> lock(mu_);
  if (!materialize_va_ || !need_host_access) return Status::Ok();
  if (::mprotect(reinterpret_cast<void*>(va), bytes, PROT_READ | PROT_WRITE) !=
      0) {
    return Status::Runtime(std::string("mprotect(RW) failed: ") +
                           std::strerror(errno));
  }
  AddRwRangeLocked(va, va + bytes);
  return Status::Ok();
}

Status HostMmapPageAdapter::UnmapRange(uint64_t va, size_t bytes,
                                       bool was_host_accessible) {
  if (bytes == 0 || !va) return Status::Ok();
  std::lock_guard<std::mutex> lock(mu_);
  const bool had_rw = RemoveRwRangeLocked(va, va + bytes);
  if (!had_rw && (!materialize_va_ || !was_host_accessible)) return Status::Ok();
  ::madvise(reinterpret_cast<void*>(va), bytes, MADV_DONTNEED);
  ::mprotect(reinterpret_cast<void*>(va), bytes, PROT_NONE);
  return Status::Ok();
}

Status HostMmapPageAdapter::SetAccessRw(uint64_t, size_t, bool) {
  return Status::Ok();
}

Status HostMmapPageAdapter::CreateStream(bool, void** out_stream) {
  if (!out_stream) return Status::InvalidArg("null out_stream");
  std::lock_guard<std::mutex> lock(mu_);
  const uint64_t id = next_id_++;
  active_streams_.insert(id);
  *out_stream = reinterpret_cast<void*>(static_cast<uintptr_t>(id));
  return Status::Ok();
}

void HostMmapPageAdapter::DestroyStream(void* stream) noexcept {
  if (!stream) return;
  std::lock_guard<std::mutex> lock(mu_);
  active_streams_.erase(
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream)));
}

Status HostMmapPageAdapter::SyncStream(void*) {
  std::lock_guard<std::mutex> lock(mu_);
  return Status::Ok();
}

Status HostMmapPageAdapter::CreateEvent(void** out_event) {
  if (!out_event) return Status::InvalidArg("null out_event");
  std::lock_guard<std::mutex> lock(mu_);
  const uint64_t id = next_id_++;
  event_epochs_[id] = 0;
  *out_event = reinterpret_cast<void*>(static_cast<uintptr_t>(id));
  return Status::Ok();
}

void HostMmapPageAdapter::DestroyEvent(void* ev) noexcept {
  if (!ev) return;
  std::lock_guard<std::mutex> lock(mu_);
  event_epochs_.erase(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ev)));
}

Status HostMmapPageAdapter::RecordEvent(void* ev, void*) {
  if (!ev) return Status::Ok();
  std::lock_guard<std::mutex> lock(mu_);
  auto it =
      event_epochs_.find(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ev)));
  if (it != event_epochs_.end()) ++it->second;
  return Status::Ok();
}

Status HostMmapPageAdapter::StreamWaitEvent(void*, void*) {
  std::lock_guard<std::mutex> lock(mu_);
  return Status::Ok();
}

Status HostMmapPageAdapter::SyncEvent(void*) {
  std::lock_guard<std::mutex> lock(mu_);
  return Status::Ok();
}

Status HostMmapPageAdapter::AllocHostPinned(size_t bytes, void** out_ptr) {
  if (!out_ptr) return Status::InvalidArg("null out_ptr");
  void* ptr = nullptr;
  const size_t sz = std::max<size_t>(64, bytes);
  if (::posix_memalign(&ptr, 4096, sz) != 0 || !ptr) {
    return Status::Oom("HostMmapPageAdapter::AllocHostPinned OOM");
  }
  if (materialize_va_) std::memset(ptr, 0, sz);
  *out_ptr = ptr;
  return Status::Ok();
}

void HostMmapPageAdapter::FreeHostPinned(void* ptr) noexcept { std::free(ptr); }

Status HostMmapPageAdapter::MemcpyH2dAsync(uint64_t dst_va,
                                           const void* src_host, size_t bytes,
                                           void*) {
  if (bytes == 0 || !dst_va || !src_host) return Status::Ok();
  std::lock_guard<std::mutex> lock(mu_);
  if (materialize_va_ && IsRwCoveredLocked(dst_va, dst_va + bytes)) {
    std::memcpy(reinterpret_cast<void*>(dst_va), src_host, bytes);
  }
  return Status::Ok();
}

Status HostMmapPageAdapter::MemcpyD2hAsync(void* dst_host, uint64_t src_va,
                                           size_t bytes, void*) {
  if (bytes == 0 || !dst_host || !src_va) return Status::Ok();
  std::lock_guard<std::mutex> lock(mu_);
  if (materialize_va_ && IsRwCoveredLocked(src_va, src_va + bytes)) {
    std::memcpy(dst_host, reinterpret_cast<const void*>(src_va), bytes);
  }
  return Status::Ok();
}

}  // namespace crossfade::runtime
