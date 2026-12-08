// Copyright 2026 Crossfade Authors.
// Virtual memory page-backend seam: `CudaPageAdapter` (GPU `cuMemMap`) and
// `HostMmapPageAdapter` (CPU POSIX `mmap` simulation for GPU-free tests).

#ifndef CROSSFADE_RUNTIME_PAGE_BACKEND_H_
#define CROSSFADE_RUNTIME_PAGE_BACKEND_H_

#include "status.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace crossfade::runtime {

class PageBackend {
 public:
  virtual ~PageBackend() noexcept = default;

  virtual bool IsSimulated() const noexcept = 0;
  virtual int Device() const noexcept = 0;
  virtual size_t MinGranularityBytes() const noexcept = 0;
  virtual uint64_t DriverFreeOverflowBytes() const noexcept { return 0; }

  virtual Status EnsureContext() = 0;
  virtual Status SyncContext() = 0;

  virtual Status ReserveVa(size_t bytes, size_t alignment, uint64_t* out_va) = 0;
  virtual void FreeVa(uint64_t va, size_t bytes) noexcept = 0;

  virtual Status CreatePhysHandle(size_t bytes, uint64_t* out_handle) = 0;
  virtual void ReleasePhysHandle(uint64_t handle, size_t bytes) noexcept = 0;

  virtual Status MapRange(uint64_t va, size_t bytes, uint64_t handle,
                          bool need_host_access) = 0;
  virtual Status UnmapRange(uint64_t va, size_t bytes,
                            bool was_host_accessible) = 0;
  virtual Status SetAccessRw(uint64_t va, size_t bytes,
                             bool need_host_access) = 0;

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
  Status SyncContext() override;
  Status ReserveVa(size_t bytes, size_t alignment, uint64_t* out_va) override;
  void FreeVa(uint64_t va, size_t bytes) noexcept override;
  Status CreatePhysHandle(size_t bytes, uint64_t* out_handle) override;
  void ReleasePhysHandle(uint64_t handle, size_t bytes) noexcept override;
  Status MapRange(uint64_t va, size_t bytes, uint64_t handle,
                  bool need_host_access) override;
  Status UnmapRange(uint64_t va, size_t bytes,
                    bool was_host_accessible) override;
  Status SetAccessRw(uint64_t va, size_t bytes, bool need_host_access) override;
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
  explicit CudaPageAdapter(int device) : device_(device) {}

  int device_ = 0;
  int cu_dev_ = 0;
  void* primary_ctx_ = nullptr;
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
  Status SyncContext() override { return Status::Ok(); }
  Status ReserveVa(size_t bytes, size_t alignment, uint64_t* out_va) override;
  void FreeVa(uint64_t va, size_t bytes) noexcept override;
  Status CreatePhysHandle(size_t bytes, uint64_t* out_handle) override;
  void ReleasePhysHandle(uint64_t handle, size_t bytes) noexcept override;
  Status MapRange(uint64_t va, size_t bytes, uint64_t handle,
                  bool need_host_access) override;
  Status UnmapRange(uint64_t va, size_t bytes,
                    bool was_host_accessible) override;
  Status SetAccessRw(uint64_t va, size_t bytes, bool need_host_access) override;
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
  void AddRwRangeLocked(uint64_t start, uint64_t end);
  bool RemoveRwRangeLocked(uint64_t start, uint64_t end);
  bool IsRwCoveredLocked(uint64_t start, uint64_t end) const;

  int device_ = 0;
  size_t min_gran_ = 2ULL << 20;
  bool materialize_va_ = false;
  mutable std::mutex mu_;
  uint64_t next_id_ = 1;                             // Guarded by mu_.
  std::unordered_map<uint64_t, size_t> reserved_vas_;  // Guarded by mu_.
  std::map<uint64_t, uint64_t> mapped_rw_ranges_;      // Guarded by mu_.
  std::unordered_set<uint64_t> active_streams_;        // Guarded by mu_.
  std::unordered_map<uint64_t, uint64_t> event_epochs_;  // Guarded by mu_.
};

}  // namespace crossfade::runtime

#endif  // CROSSFADE_RUNTIME_PAGE_BACKEND_H_
