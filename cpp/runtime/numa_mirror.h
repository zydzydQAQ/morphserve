// Copyright 2026 Crossfade Authors.
// Cross-process NUMA-pinned Linux `memfd` host weight mirror and PCIe half-node
// OS `flock` serializer (analytical H2D timeline lives in Control Plane).

#ifndef CROSSFADE_RUNTIME_NUMA_MIRROR_H_
#define CROSSFADE_RUNTIME_NUMA_MIRROR_H_

#include "status.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace crossfade::runtime {

struct MirrorInfo {
  uint64_t ptr = 0;
  size_t nbytes = 0;
  int fd = -1;
  int numa_node = 0;
  uint64_t inode = 0;
  bool numa_bound = false;
  bool is_pinned = false;
};

class NumaMirror {
 public:
  static Status Create(size_t nbytes, int numa_node, const std::string& name,
                       const void* populate_data, size_t populate_len,
                       std::unique_ptr<NumaMirror>* out);
  static Status AttachProcFd(int leader_pid, int leader_fd, size_t nbytes,
                             int numa_node, std::unique_ptr<NumaMirror>* out);

  NumaMirror(const NumaMirror&) = delete;
  NumaMirror& operator=(const NumaMirror&) = delete;
  ~NumaMirror() noexcept;

  MirrorInfo Info() const noexcept;
  Status Write(size_t offset, const void* src, size_t len);
  Status Read(size_t offset, void* dst, size_t len) const;
  Status PinCuda(bool simulated);
  void UnpinCuda() noexcept;
  Status StreamH2dGbps(uint64_t dst_dev_ptr, size_t dst_nbytes,
                       size_t chunk_bytes, void* cuda_stream,
                       double* out_gbps);
  void Close() noexcept;

 private:
  NumaMirror() = default;

  int fd_ = -1;
  void* addr_ = nullptr;
  size_t nbytes_ = 0;
  uint64_t inode_ = 0;
  int numa_node_ = 0;
  bool numa_bound_ = false;
  bool pinned_ = false;
  bool cuda_pinned_ = false;
};

// Pure OS-level PCIe half-node H2D lock (thread semaphore + POSIX `flock`).
class H2dLock {
 public:
  H2dLock(std::unordered_map<int, int> gpu_to_group,
          int max_concurrent_per_half = 1,
          std::string lock_dir = "/tmp/crossfade_h2d_locks");

  Status AcquireThread(int gpu_id);
  void ReleaseThread(int gpu_id);
  Status AcquireFlock(int gpu_id, int* out_fd, int* out_group_id = nullptr);
  static void ReleaseFlock(int fd) noexcept;

 private:
  int GroupOf(int gpu_id) const noexcept;

  std::unordered_map<int, int> gpu_to_group_;
  int max_concurrent_ = 1;
  std::string lock_dir_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_map<int, int> active_threads_;  // Guarded by mu_.
};

}  // namespace crossfade::runtime

#endif  // CROSSFADE_RUNTIME_NUMA_MIRROR_H_
