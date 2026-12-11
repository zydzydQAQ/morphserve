// Copyright 2026 Crossfade Authors.

#include "crossfade/vmm/page_backend.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

namespace crossfade::vmm {

namespace {

template <typename Fn>
Status LoadRequiredSym(void* lib, Fn& out, const char* primary,
                       const char* fallback = nullptr) {
  out = LoadDlSym<Fn>(lib, primary, fallback);
  if (!out) {
    return Status::Runtime(std::string("missing CUDA driver symbol: ") +
                           primary);
  }
  return Status::Ok();
}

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

// ==================== CudaDriver ====================

Status CudaDriver::Init() {
  lib_ = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!lib_) lib_ = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
  if (!lib_) {
    const char* err = dlerror();
    return Status::Runtime(std::string("dlopen libcuda.so.1 failed: ") +
                           (err ? err : "unknown"));
  }
  Status st;
#define CF_LOAD(field, name)                  \
  do {                                        \
    st = LoadRequiredSym(lib_, field, name);  \
    if (!st.ok()) return st;                  \
  } while (0)
#define CF_LOAD2(field, primary, fallback)                 \
  do {                                                     \
    st = LoadRequiredSym(lib_, field, primary, fallback);  \
    if (!st.ok()) return st;                               \
  } while (0)
  CF_LOAD(cuInit, "cuInit");
  CF_LOAD(cuGetErrorName, "cuGetErrorName");
  CF_LOAD(cuGetErrorString, "cuGetErrorString");
  CF_LOAD(cuDeviceGetCount, "cuDeviceGetCount");
  CF_LOAD(cuDeviceGet, "cuDeviceGet");
  CF_LOAD(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
  CF_LOAD2(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2",
           "cuDevicePrimaryCtxRelease");
  CF_LOAD(cuCtxSetCurrent, "cuCtxSetCurrent");
  CF_LOAD(cuCtxGetCurrent, "cuCtxGetCurrent");
  CF_LOAD2(cuMemGetInfo, "cuMemGetInfo_v2", "cuMemGetInfo");
  CF_LOAD(cuMemGetAllocationGranularity, "cuMemGetAllocationGranularity");
  CF_LOAD(cuMemCreate, "cuMemCreate");
  CF_LOAD(cuMemRelease, "cuMemRelease");
  CF_LOAD(cuMemAddressReserve, "cuMemAddressReserve");
  CF_LOAD(cuMemAddressFree, "cuMemAddressFree");
  CF_LOAD(cuMemMap, "cuMemMap");
  CF_LOAD(cuMemUnmap, "cuMemUnmap");
  CF_LOAD(cuMemSetAccess, "cuMemSetAccess");
  CF_LOAD(cuMemHostAlloc, "cuMemHostAlloc");
  CF_LOAD(cuMemFreeHost, "cuMemFreeHost");
  CF_LOAD2(cuMemHostRegister, "cuMemHostRegister_v2", "cuMemHostRegister");
  CF_LOAD(cuMemHostUnregister, "cuMemHostUnregister");
  CF_LOAD2(cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
  CF_LOAD2(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
  CF_LOAD2(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
  CF_LOAD(cuCtxGetStreamPriorityRange, "cuCtxGetStreamPriorityRange");
  CF_LOAD(cuStreamCreate, "cuStreamCreate");
  CF_LOAD(cuStreamCreateWithPriority, "cuStreamCreateWithPriority");
  CF_LOAD2(cuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy");
  CF_LOAD(cuStreamSynchronize, "cuStreamSynchronize");
  CF_LOAD(cuStreamWaitEvent, "cuStreamWaitEvent");
  CF_LOAD(cuEventCreate, "cuEventCreate");
  CF_LOAD2(cuEventDestroy, "cuEventDestroy_v2", "cuEventDestroy");
  CF_LOAD(cuEventRecord, "cuEventRecord");
  CF_LOAD(cuEventSynchronize, "cuEventSynchronize");
#undef CF_LOAD
#undef CF_LOAD2
  return Status::Ok();
}

CudaDriver* CudaDriver::Get(Status* out_status) noexcept {
  static std::once_flag once;
  static CudaDriver drv;
  std::call_once(once, [&]() { drv.init_status_ = drv.Init(); });
  if (out_status) *out_status = drv.init_status_;
  return drv.init_status_.ok() ? &drv : nullptr;
}

std::string CudaDriver::ErrStr(CUresult res) const {
  const char* name = nullptr;
  const char* desc = nullptr;
  if (cuGetErrorName) cuGetErrorName(res, &name);
  if (cuGetErrorString) cuGetErrorString(res, &desc);
  return std::string(name ? name : ("CUresult(" + std::to_string(res) + ")")) +
         ": " + (desc ? desc : "unknown");
}

Status CudaDriver::Check(CUresult res, const char* what) const {
  if (res == CUDA_SUCCESS) return Status::Ok();
  const std::string msg = std::string(what) + " failed: " + ErrStr(res);
  return (res == CUDA_ERROR_OUT_OF_MEMORY) ? Status::Oom(msg)
                                           : Status::Runtime(msg);
}

Status CudaDriver::MemcpyDtoH(int device, void* dst_host, uint64_t src_va,
                              size_t nbytes) const {
  if (nbytes == 0) return Status::Ok();
  if (!dst_host || !src_va) return Status::InvalidArg("null DtoH pointer");
  Status st = Check(cuInit(0), "cuInit");
  if (!st.ok()) return st;
  CUdevice dev = 0;
  st = Check(cuDeviceGet(&dev, device), "cuDeviceGet");
  if (!st.ok()) return st;
  CUcontext ctx = nullptr;
  st = Check(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
  if (!st.ok()) return st;
  {
    ScopedCudaCtx guard(this, ctx);
    st = guard.ok()
             ? Check(cuMemcpyDtoH(dst_host, static_cast<CUdeviceptr>(src_va),
                                  nbytes),
                     "cuMemcpyDtoH")
             : Status::Runtime("cuCtxSetCurrent failed");
  }
  cuDevicePrimaryCtxRelease(dev);
  return st;
}

// ==================== ScopedCudaCtx ====================

ScopedCudaCtx::ScopedCudaCtx(const CudaDriver* drv, CUcontext target,
                             bool clear_if_prev_is_target) noexcept
    : drv_(drv),
      target_(target),
      clear_if_prev_is_target_(clear_if_prev_is_target) {
  if (!drv_ || !target_) return;
  got_prev_ = (drv_->cuCtxGetCurrent(&prev_) == CUDA_SUCCESS);
  if (got_prev_ && prev_ == target_) {
    ok_ = true;
    return;
  }
  if (drv_->cuCtxSetCurrent(target_) == CUDA_SUCCESS) {
    switched_ = true;
    ok_ = true;
  }
}

ScopedCudaCtx::~ScopedCudaCtx() noexcept {
  if (!drv_ || !got_prev_) return;
  if (clear_if_prev_is_target_ && prev_ == target_) {
    drv_->cuCtxSetCurrent(nullptr);
  } else if (switched_) {
    drv_->cuCtxSetCurrent(prev_);
  }
}

// ==================== HostCudaPinner ====================

HostCudaPinner& HostCudaPinner::Instance() {
  static HostCudaPinner pinner;
  return pinner;
}

Status HostCudaPinner::EnsureCtxLocked(CudaDriver* drv, int device) {
  Status st = drv->Check(drv->cuInit(0), "cuInit");
  if (!st.ok()) return st;
  CUcontext cur = nullptr;
  st = drv->Check(drv->cuCtxGetCurrent(&cur), "cuCtxGetCurrent");
  if (!st.ok()) return st;
  if (cur) return Status::Ok();
  if (!retained_ctx_) {
    CUdevice dev = 0;
    st = drv->Check(drv->cuDeviceGet(&dev, device >= 0 ? device : 0),
                    "cuDeviceGet");
    if (!st.ok()) return st;
    st = drv->Check(drv->cuDevicePrimaryCtxRetain(&retained_ctx_, dev),
                    "cuDevicePrimaryCtxRetain");
    if (!st.ok()) return st;
    retained_dev_ = dev;
  }
  return drv->Check(drv->cuCtxSetCurrent(retained_ctx_), "cuCtxSetCurrent");
}

void HostCudaPinner::ReleaseCtxIfIdleLocked(CudaDriver* drv) noexcept {
  if (pinned_.empty() && retained_ctx_) {
    CUcontext cur = nullptr;
    if (drv->cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == retained_ctx_) {
      drv->cuCtxSetCurrent(nullptr);
    }
    drv->cuDevicePrimaryCtxRelease(retained_dev_);
    retained_ctx_ = nullptr;
  }
}

Status HostCudaPinner::RegisterHost(void* ptr, size_t nbytes, int device) {
  if (!ptr || nbytes == 0) return Status::InvalidArg("invalid host pin buffer");
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  std::lock_guard<std::mutex> lock(mu_);
  st = EnsureCtxLocked(drv, device);
  if (!st.ok()) return st;
  st = drv->Check(drv->cuMemHostRegister(ptr, nbytes, CU_MEMHOSTREGISTER_PORTABLE),
                  "cuMemHostRegister");
  if (!st.ok()) {
    ReleaseCtxIfIdleLocked(drv);
    return st;
  }
  pinned_.insert(ptr);
  return Status::Ok();
}

Status HostCudaPinner::UnregisterHost(void* ptr) noexcept {
  if (!ptr) return Status::InvalidArg("null unpin pointer");
  CudaDriver* drv = CudaDriver::Get();
  if (!drv) return Status::Runtime("CUDA driver unavailable");
  std::lock_guard<std::mutex> lock(mu_);
  CUcontext cur = nullptr;
  if (drv->cuCtxGetCurrent(&cur) == CUDA_SUCCESS && !cur && retained_ctx_) {
    drv->cuCtxSetCurrent(retained_ctx_);
  }
  const CUresult rc = drv->cuMemHostUnregister(ptr);
  if (pinned_.erase(ptr) > 0) ReleaseCtxIfIdleLocked(drv);
  return drv->Check(rc, "cuMemHostUnregister");
}

// ==================== PageBackend Shared Helper ====================

Status PageBackend::MapPages(uint64_t base_va, size_t page_bytes,
                             const uint64_t* handles, size_t count,
                             bool set_rw) {
  if (count == 0) return Status::Ok();
  if (!handles || page_bytes == 0) {
    return Status::InvalidArg("MapPages invalid handles/page_bytes");
  }
  size_t mapped = 0;
  Status st = Status::Ok();
  for (size_t i = 0; i < count; ++i) {
    st = MapRange(base_va + i * page_bytes, page_bytes, handles[i]);
    if (!st.ok()) break;
    ++mapped;
  }
  if (st.ok() && set_rw) {
    st = SetAccessRw(base_va, count * page_bytes);
  }
  if (!st.ok() && mapped > 0) {
    (void)UnmapRange(base_va, mapped * page_bytes);
  }
  return st;
}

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

  std::unique_ptr<CudaPageAdapter> adapter(new CudaPageAdapter(device, drv));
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
  if (primary_ctx_ && drv_) {
    drv_->cuDevicePrimaryCtxRelease(cu_dev_);
    primary_ctx_ = nullptr;
  }
}

uint64_t CudaPageAdapter::DriverFreeOverflowBytes() const noexcept {
  if (!primary_ctx_ || !drv_) return 0;
  ScopedCudaCtx guard(drv_, primary_ctx_);
  if (!guard.ok()) return 0;
  size_t free_b = 0;
  size_t total_b = 0;
  return (drv_->cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS)
             ? static_cast<uint64_t>(free_b)
             : 0ULL;
}

Status CudaPageAdapter::EnsureContext() {
  CUcontext cur = nullptr;
  Status st = drv_->Check(drv_->cuCtxGetCurrent(&cur), "cuCtxGetCurrent");
  if (!st.ok()) return st;
  if (cur != primary_ctx_ && primary_ctx_) {
    return drv_->Check(drv_->cuCtxSetCurrent(primary_ctx_), "cuCtxSetCurrent");
  }
  return Status::Ok();
}

Status CudaPageAdapter::ReserveVa(size_t bytes, size_t alignment,
                                  uint64_t* out_va) {
  if (!out_va) return Status::InvalidArg("null out_va");
  CUdeviceptr va = 0;
  Status st = drv_->Check(drv_->cuMemAddressReserve(&va, bytes, alignment, 0, 0),
                          "cuMemAddressReserve");
  if (st.ok()) *out_va = static_cast<uint64_t>(va);
  return st;
}

void CudaPageAdapter::FreeVa(uint64_t va, size_t bytes) noexcept {
  if (va && bytes > 0) {
    drv_->cuMemAddressFree(static_cast<CUdeviceptr>(va), bytes);
  }
}

Status CudaPageAdapter::CreatePhysHandle(size_t bytes, uint64_t* out_handle) {
  if (!out_handle) return Status::InvalidArg("null out_handle");
  const CUmemAllocationProp prop = MakeDeviceProp(device_);
  CUmemGenericAllocationHandle h = 0;
  Status st = drv_->Check(drv_->cuMemCreate(&h, bytes, &prop, 0), "cuMemCreate");
  if (st.ok()) *out_handle = static_cast<uint64_t>(h);
  return st;
}

void CudaPageAdapter::ReleasePhysHandle(uint64_t handle, size_t) noexcept {
  if (handle) {
    drv_->cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handle));
  }
}

Status CudaPageAdapter::MapRange(uint64_t va, size_t bytes, uint64_t handle) {
  return drv_->Check(
      drv_->cuMemMap(static_cast<CUdeviceptr>(va), bytes, 0,
                     static_cast<CUmemGenericAllocationHandle>(handle), 0),
      "cuMemMap");
}

Status CudaPageAdapter::UnmapRange(uint64_t va, size_t bytes) {
  return drv_->Check(drv_->cuMemUnmap(static_cast<CUdeviceptr>(va), bytes),
                     "cuMemUnmap");
}

Status CudaPageAdapter::SetAccessRw(uint64_t va, size_t bytes) {
  const CUmemAccessDesc acc = MakeDeviceRwAccess(device_);
  return drv_->Check(
      drv_->cuMemSetAccess(static_cast<CUdeviceptr>(va), bytes, &acc, 1),
      "cuMemSetAccess");
}

Status CudaPageAdapter::CreateStream(bool high_priority, void** out_stream) {
  if (!out_stream) return Status::InvalidArg("null out_stream");
  CUstream s = nullptr;
  if (high_priority) {
    int least = 0;
    int greatest = 0;
    if (drv_->cuCtxGetStreamPriorityRange(&least, &greatest) == CUDA_SUCCESS) {
      Status st = drv_->Check(
          drv_->cuStreamCreateWithPriority(&s, CU_STREAM_NON_BLOCKING, greatest),
          "cuStreamCreateWithPriority");
      if (st.ok()) *out_stream = s;
      return st;
    }
  }
  Status st = drv_->Check(drv_->cuStreamCreate(&s, CU_STREAM_NON_BLOCKING),
                          "cuStreamCreate");
  if (st.ok()) *out_stream = s;
  return st;
}

void CudaPageAdapter::DestroyStream(void* stream) noexcept {
  if (stream) drv_->cuStreamDestroy(reinterpret_cast<CUstream>(stream));
}

Status CudaPageAdapter::SyncStream(void* stream) {
  return drv_->Check(drv_->cuStreamSynchronize(reinterpret_cast<CUstream>(stream)),
                     "cuStreamSynchronize");
}

Status CudaPageAdapter::CreateEvent(void** out_event) {
  if (!out_event) return Status::InvalidArg("null out_event");
  CUevent ev = nullptr;
  Status st = drv_->Check(drv_->cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING),
                          "cuEventCreate");
  if (st.ok()) *out_event = ev;
  return st;
}

void CudaPageAdapter::DestroyEvent(void* ev) noexcept {
  if (ev) drv_->cuEventDestroy(reinterpret_cast<CUevent>(ev));
}

Status CudaPageAdapter::RecordEvent(void* ev, void* stream) {
  return drv_->Check(drv_->cuEventRecord(reinterpret_cast<CUevent>(ev),
                                         reinterpret_cast<CUstream>(stream)),
                     "cuEventRecord");
}

Status CudaPageAdapter::StreamWaitEvent(void* stream, void* ev) {
  return drv_->Check(drv_->cuStreamWaitEvent(reinterpret_cast<CUstream>(stream),
                                             reinterpret_cast<CUevent>(ev), 0),
                     "cuStreamWaitEvent");
}

Status CudaPageAdapter::SyncEvent(void* ev) {
  if (!ev) return Status::Ok();
  return drv_->Check(drv_->cuEventSynchronize(reinterpret_cast<CUevent>(ev)),
                     "cuEventSynchronize");
}

Status CudaPageAdapter::AllocHostPinned(size_t bytes, void** out_ptr) {
  if (!out_ptr) return Status::InvalidArg("null out_ptr");
  void* ptr = nullptr;
  Status st = drv_->Check(
      drv_->cuMemHostAlloc(&ptr, bytes, CU_MEMHOSTALLOC_PORTABLE),
      "cuMemHostAlloc");
  if (st.ok()) *out_ptr = ptr;
  return st;
}

void CudaPageAdapter::FreeHostPinned(void* ptr) noexcept {
  if (ptr) drv_->cuMemFreeHost(ptr);
}

Status CudaPageAdapter::MemcpyH2dAsync(uint64_t dst_va, const void* src_host,
                                       size_t bytes, void* stream) {
  if (bytes == 0) return Status::Ok();
  return drv_->Check(
      drv_->cuMemcpyHtoDAsync(static_cast<CUdeviceptr>(dst_va), src_host, bytes,
                              reinterpret_cast<CUstream>(stream)),
      "cuMemcpyHtoDAsync");
}

Status CudaPageAdapter::MemcpyD2hAsync(void* dst_host, uint64_t src_va,
                                       size_t bytes, void* stream) {
  if (bytes == 0) return Status::Ok();
  return drv_->Check(
      drv_->cuMemcpyDtoHAsync(dst_host, static_cast<CUdeviceptr>(src_va), bytes,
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

Status HostMmapPageAdapter::MapRange(uint64_t va, size_t bytes, uint64_t) {
  if (bytes == 0 || !va) return Status::Ok();
  std::lock_guard<std::mutex> lock(mu_);
  if (!materialize_va_) return Status::Ok();
  if (::mprotect(reinterpret_cast<void*>(va), bytes, PROT_READ | PROT_WRITE) !=
      0) {
    return Status::Runtime(std::string("mprotect(RW) failed: ") +
                           std::strerror(errno));
  }
  AddRwRangeLocked(va, va + bytes);
  return Status::Ok();
}

Status HostMmapPageAdapter::UnmapRange(uint64_t va, size_t bytes) {
  if (bytes == 0 || !va) return Status::Ok();
  std::lock_guard<std::mutex> lock(mu_);
  const bool had_rw = RemoveRwRangeLocked(va, va + bytes);
  if (!had_rw && !materialize_va_) return Status::Ok();
  ::madvise(reinterpret_cast<void*>(va), bytes, MADV_DONTNEED);
  ::mprotect(reinterpret_cast<void*>(va), bytes, PROT_NONE);
  return Status::Ok();
}

Status HostMmapPageAdapter::SetAccessRw(uint64_t, size_t) {
  return Status::Ok();
}

Status HostMmapPageAdapter::CreateStream(bool, void** out_stream) {
  if (!out_stream) return Status::InvalidArg("null out_stream");
  std::lock_guard<std::mutex> lock(mu_);
  *out_stream = reinterpret_cast<void*>(static_cast<uintptr_t>(next_id_++));
  return Status::Ok();
}

Status HostMmapPageAdapter::CreateEvent(void** out_event) {
  if (!out_event) return Status::InvalidArg("null out_event");
  std::lock_guard<std::mutex> lock(mu_);
  *out_event = reinterpret_cast<void*>(static_cast<uintptr_t>(next_id_++));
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

}  // namespace crossfade::vmm
