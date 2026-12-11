// Copyright 2026 Crossfade Authors.
// Zero-nvcc dynamic CUDA Driver loader, RAII context guard, portable host
// pinner, and virtual-memory page-backend seam (`CudaPageAdapter` /
// `HostMmapPageAdapter`).

#ifndef CROSSFADE_VMM_PAGE_BACKEND_H_
#define CROSSFADE_VMM_PAGE_BACKEND_H_

#include "crossfade/vmm/common.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#if __has_include(<cuda.h>)
#include <cuda.h>
#else
typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef unsigned long long CUdeviceptr;
typedef unsigned long long CUmemGenericAllocationHandle;

inline constexpr CUresult CUDA_SUCCESS = 0;
inline constexpr CUresult CUDA_ERROR_OUT_OF_MEMORY = 2;

typedef enum CUmemAllocationType_enum {
  CU_MEM_ALLOCATION_TYPE_INVALID = 0x0,
  CU_MEM_ALLOCATION_TYPE_PINNED = 0x1,
  CU_MEM_ALLOCATION_TYPE_MAX = 0x7FFFFFFF,
} CUmemAllocationType;

typedef enum CUmemAllocationHandleType_enum {
  CU_MEM_HANDLE_TYPE_NONE = 0x0,
  CU_MEM_HANDLE_TYPE_MAX = 0x7FFFFFFF,
} CUmemAllocationHandleType;

typedef enum CUmemLocationType_enum {
  CU_MEM_LOCATION_TYPE_INVALID = 0x0,
  CU_MEM_LOCATION_TYPE_DEVICE = 0x1,
  CU_MEM_LOCATION_TYPE_MAX = 0x7FFFFFFF,
} CUmemLocationType;

typedef struct CUmemLocation_st {
  CUmemLocationType type;
  int id;
} CUmemLocation;

typedef struct CUmemAllocationProp_st {
  CUmemAllocationType type;
  CUmemAllocationHandleType requestedHandleTypes;
  CUmemLocation location;
  void* win32HandleMetaData;
  struct {
    unsigned char compressionType;
    unsigned char gpuDirectRDMACapable;
    unsigned short usage;
    unsigned char reserved[4];
  } allocFlags;
} CUmemAllocationProp;

typedef enum CUmemAccess_flags_enum {
  CU_MEM_ACCESS_FLAGS_PROT_NONE = 0x0,
  CU_MEM_ACCESS_FLAGS_PROT_READ = 0x1,
  CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 0x3,
  CU_MEM_ACCESS_FLAGS_PROT_MAX = 0x7FFFFFFF,
} CUmemAccess_flags;

typedef struct CUmemAccessDesc_st {
  CUmemLocation location;
  CUmemAccess_flags flags;
} CUmemAccessDesc;

typedef enum CUmemAllocationGranularity_flags_enum {
  CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0x0,
  CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 0x1,
} CUmemAllocationGranularity_flags;

inline constexpr unsigned int CU_STREAM_NON_BLOCKING = 0x1;
inline constexpr unsigned int CU_EVENT_DISABLE_TIMING = 0x2;
inline constexpr unsigned int CU_MEMHOSTALLOC_PORTABLE = 0x1;
inline constexpr unsigned int CU_MEMHOSTREGISTER_PORTABLE = 0x1;
#endif  // __has_include(<cuda.h>)

namespace crossfade::vmm {

class CudaDriver {
 public:
  static CudaDriver* Get(Status* out_status = nullptr) noexcept;

  CUresult (*cuInit)(unsigned int) = nullptr;
  CUresult (*cuGetErrorName)(CUresult, const char**) = nullptr;
  CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;
  CUresult (*cuDeviceGetCount)(int*) = nullptr;
  CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
  CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
  CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
  CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
  CUresult (*cuCtxGetCurrent)(CUcontext*) = nullptr;
  CUresult (*cuMemGetInfo)(size_t*, size_t*) = nullptr;

  CUresult (*cuMemGetAllocationGranularity)(
      size_t*, const CUmemAllocationProp*,
      CUmemAllocationGranularity_flags) = nullptr;
  CUresult (*cuMemCreate)(CUmemGenericAllocationHandle*, size_t,
                          const CUmemAllocationProp*,
                          unsigned long long) = nullptr;
  CUresult (*cuMemRelease)(CUmemGenericAllocationHandle) = nullptr;
  CUresult (*cuMemAddressReserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr,
                                  unsigned long long) = nullptr;
  CUresult (*cuMemAddressFree)(CUdeviceptr, size_t) = nullptr;
  CUresult (*cuMemMap)(CUdeviceptr, size_t, size_t,
                       CUmemGenericAllocationHandle,
                       unsigned long long) = nullptr;
  CUresult (*cuMemUnmap)(CUdeviceptr, size_t) = nullptr;
  CUresult (*cuMemSetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc*,
                             size_t) = nullptr;

  CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
  CUresult (*cuMemFreeHost)(void*) = nullptr;
  CUresult (*cuMemHostRegister)(void*, size_t, unsigned int) = nullptr;
  CUresult (*cuMemHostUnregister)(void*) = nullptr;
  CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
  CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t,
                                CUstream) = nullptr;
  CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;

  CUresult (*cuCtxGetStreamPriorityRange)(int*, int*) = nullptr;
  CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
  CUresult (*cuStreamCreateWithPriority)(CUstream*, unsigned int,
                                         int) = nullptr;
  CUresult (*cuStreamDestroy)(CUstream) = nullptr;
  CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
  CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;
  CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
  CUresult (*cuEventDestroy)(CUevent) = nullptr;
  CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
  CUresult (*cuEventSynchronize)(CUevent) = nullptr;

  std::string ErrStr(CUresult res) const;
  Status Check(CUresult res, const char* what) const;
  Status MemcpyDtoH(int device, void* dst_host, uint64_t src_va,
                    size_t nbytes) const;

 private:
  CudaDriver() = default;
  Status Init();

  void* lib_ = nullptr;
  Status init_status_ = Status::Runtime("uninitialized");
};

// RAII guard temporarily switching the calling thread's current CUDA context.
class ScopedCudaCtx {
 public:
  ScopedCudaCtx(const CudaDriver* drv, CUcontext target,
                bool clear_if_prev_is_target = false) noexcept;
  ~ScopedCudaCtx() noexcept;

  ScopedCudaCtx(const ScopedCudaCtx&) = delete;
  ScopedCudaCtx& operator=(const ScopedCudaCtx&) = delete;

  bool ok() const noexcept { return ok_; }

 private:
  const CudaDriver* drv_ = nullptr;
  CUcontext target_ = nullptr;
  CUcontext prev_ = nullptr;
  bool got_prev_ = false;
  bool switched_ = false;
  bool clear_if_prev_is_target_ = false;
  bool ok_ = false;
};

class HostCudaPinner {
 public:
  static HostCudaPinner& Instance();

  Status RegisterHost(void* ptr, size_t nbytes, int device = -1);
  Status UnregisterHost(void* ptr) noexcept;

 private:
  HostCudaPinner() = default;
  Status EnsureCtxLocked(CudaDriver* drv, int device);
  void ReleaseCtxIfIdleLocked(CudaDriver* drv) noexcept;

  std::mutex mu_;
  CUdevice retained_dev_ = 0;
  CUcontext retained_ctx_ = nullptr;
  std::unordered_set<void*> pinned_;
};

class PageBackend {
 public:
  virtual ~PageBackend() noexcept = default;

  virtual bool IsSimulated() const noexcept = 0;
  virtual int Device() const noexcept = 0;
  virtual size_t MinGranularityBytes() const noexcept = 0;
  virtual uint64_t DriverFreeOverflowBytes() const noexcept { return 0; }

  virtual Status EnsureContext() = 0;

  virtual Status ReserveVa(size_t bytes, size_t alignment, uint64_t* out_va) = 0;
  virtual void FreeVa(uint64_t va, size_t bytes) noexcept = 0;

  virtual Status CreatePhysHandle(size_t bytes, uint64_t* out_handle) = 0;
  virtual void ReleasePhysHandle(uint64_t handle, size_t bytes) noexcept = 0;

  virtual Status MapRange(uint64_t va, size_t bytes, uint64_t handle) = 0;
  virtual Status UnmapRange(uint64_t va, size_t bytes) = 0;
  virtual Status SetAccessRw(uint64_t va, size_t bytes) = 0;

  // Maps `count` contiguous `page_bytes`-sized physical handles with rollback
  // on failure and optional read/write access grant.
  Status MapPages(uint64_t base_va, size_t page_bytes, const uint64_t* handles,
                  size_t count, bool set_rw = true);

  virtual Status CreateStream(bool high_priority, void** out_stream) = 0;
  virtual void DestroyStream(void* stream) noexcept = 0;
  virtual Status SyncStream(void* stream) = 0;

  virtual Status CreateEvent(void** out_event) = 0;
  virtual void DestroyEvent(void* ev) noexcept = 0;
  virtual Status RecordEvent(void* ev, void* stream) = 0;
  virtual Status StreamWaitEvent(void* stream, void* ev) = 0;
  virtual Status SyncEvent(void* ev) = 0;

  virtual Status AllocHostPinned(size_t bytes, void** out_ptr) = 0;
  virtual void FreeHostPinned(void* ptr) noexcept = 0;
  virtual Status MemcpyH2dAsync(uint64_t dst_va, const void* src_host,
                                size_t bytes, void* stream) = 0;
  virtual Status MemcpyD2hAsync(void* dst_host, uint64_t src_va, size_t bytes,
                                void* stream) = 0;
};

class CudaPageAdapter final : public PageBackend {
 public:
  static Status Create(int device, std::unique_ptr<PageBackend>* out);
  ~CudaPageAdapter() noexcept override;

  bool IsSimulated() const noexcept override { return false; }
  int Device() const noexcept override { return device_; }
  size_t MinGranularityBytes() const noexcept override { return min_gran_; }
  uint64_t DriverFreeOverflowBytes() const noexcept override;

  Status EnsureContext() override;
  Status ReserveVa(size_t bytes, size_t alignment, uint64_t* out_va) override;
  void FreeVa(uint64_t va, size_t bytes) noexcept override;
  Status CreatePhysHandle(size_t bytes, uint64_t* out_handle) override;
  void ReleasePhysHandle(uint64_t handle, size_t bytes) noexcept override;
  Status MapRange(uint64_t va, size_t bytes, uint64_t handle) override;
  Status UnmapRange(uint64_t va, size_t bytes) override;
  Status SetAccessRw(uint64_t va, size_t bytes) override;
  Status CreateStream(bool high_priority, void** out_stream) override;
  void DestroyStream(void* stream) noexcept override;
  Status SyncStream(void* stream) override;
  Status CreateEvent(void** out_event) override;
  void DestroyEvent(void* ev) noexcept override;
  Status RecordEvent(void* ev, void* stream) override;
  Status StreamWaitEvent(void* stream, void* ev) override;
  Status SyncEvent(void* ev) override;
  Status AllocHostPinned(size_t bytes, void** out_ptr) override;
  void FreeHostPinned(void* ptr) noexcept override;
  Status MemcpyH2dAsync(uint64_t dst_va, const void* src_host, size_t bytes,
                        void* stream) override;
  Status MemcpyD2hAsync(void* dst_host, uint64_t src_va, size_t bytes,
                        void* stream) override;

 private:
  CudaPageAdapter(int device, CudaDriver* drv) : device_(device), drv_(drv) {}

  int device_ = 0;
  CUdevice cu_dev_ = 0;
  CudaDriver* drv_ = nullptr;
  CUcontext primary_ctx_ = nullptr;
  size_t min_gran_ = 2ULL << 20;
};

class HostMmapPageAdapter final : public PageBackend {
 public:
  HostMmapPageAdapter(int device, size_t min_gran_bytes = 2ULL << 20,
                      bool materialize_va = false);
  ~HostMmapPageAdapter() noexcept override;

  bool IsSimulated() const noexcept override { return true; }
  int Device() const noexcept override { return device_; }
  size_t MinGranularityBytes() const noexcept override { return min_gran_; }

  Status EnsureContext() override { return Status::Ok(); }
  Status ReserveVa(size_t bytes, size_t alignment, uint64_t* out_va) override;
  void FreeVa(uint64_t va, size_t bytes) noexcept override;
  Status CreatePhysHandle(size_t bytes, uint64_t* out_handle) override;
  void ReleasePhysHandle(uint64_t handle, size_t bytes) noexcept override;
  Status MapRange(uint64_t va, size_t bytes, uint64_t handle) override;
  Status UnmapRange(uint64_t va, size_t bytes) override;
  Status SetAccessRw(uint64_t va, size_t bytes) override;
  Status CreateStream(bool high_priority, void** out_stream) override;
  void DestroyStream(void*) noexcept override {}
  Status SyncStream(void*) override { return Status::Ok(); }
  Status CreateEvent(void** out_event) override;
  void DestroyEvent(void*) noexcept override {}
  Status RecordEvent(void*, void*) override { return Status::Ok(); }
  Status StreamWaitEvent(void*, void*) override { return Status::Ok(); }
  Status SyncEvent(void*) override { return Status::Ok(); }
  Status AllocHostPinned(size_t bytes, void** out_ptr) override;
  void FreeHostPinned(void* ptr) noexcept override;
  Status MemcpyH2dAsync(uint64_t dst_va, const void* src_host, size_t bytes,
                        void* stream) override;
  Status MemcpyD2hAsync(void* dst_host, uint64_t src_va, size_t bytes,
                        void* stream) override;

 private:
  void AddRwRangeLocked(uint64_t start, uint64_t end);
  bool RemoveRwRangeLocked(uint64_t start, uint64_t end);
  bool IsRwCoveredLocked(uint64_t start, uint64_t end) const;

  int device_ = 0;
  size_t min_gran_ = 2ULL << 20;
  bool materialize_va_ = false;
  mutable std::mutex mu_;
  uint64_t next_id_ = 1;
  std::unordered_map<uint64_t, size_t> reserved_vas_;
  std::map<uint64_t, uint64_t> mapped_rw_ranges_;
};

}  // namespace crossfade::vmm

#endif  // CROSSFADE_VMM_PAGE_BACKEND_H_
