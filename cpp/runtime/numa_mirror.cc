// Copyright 2026 Crossfade Authors.

#include "numa_mirror.h"

#include "cuda_driver.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace crossfade::runtime {

namespace {

constexpr size_t kPrefaultStride = 2ULL << 20;

template <typename Fn>
Fn LoadFnSym(void* handle, const char* name) noexcept {
  void* sym = dlsym(handle, name);
  Fn fn = nullptr;
  if (sym) {
    static_assert(sizeof(Fn) == sizeof(void*),
                  "POSIX dlsym requires function pointer size == void*");
    std::memcpy(&fn, &sym, sizeof(fn));
  }
  return fn;
}

Status CreateLinuxMemfd(const std::string& name, int* out_fd) {
  if (name.empty() || name.find('\0') != std::string::npos) {
    return Status::InvalidArg("invalid memfd name");
  }
  using MemfdFn = int (*)(const char*, unsigned int);
  static const MemfdFn libc_memfd = LoadFnSym<MemfdFn>(RTLD_DEFAULT, "memfd_create");
  int fd = -1;
  errno = 0;
  if (libc_memfd) {
    fd = libc_memfd(name.c_str(), 0U);
  } else {
#ifdef SYS_memfd_create
    fd = static_cast<int>(::syscall(SYS_memfd_create, name.c_str(), 0U));
#elif defined(__x86_64__)
    fd = static_cast<int>(::syscall(319L, name.c_str(), 0U));
#elif defined(__aarch64__)
    fd = static_cast<int>(::syscall(279L, name.c_str(), 0U));
#else
    errno = ENOSYS;
#endif
  }
  if (fd < 0) {
    return Status::Runtime(std::string("memfd_create failed: ") +
                           std::strerror(errno ? errno : EINVAL));
  }
  *out_fd = fd;
  return Status::Ok();
}

struct LibNumaApi {
  using AvailFn = int (*)();
  using ToNodeFn = void (*)(void*, size_t, int);
  void* handle = nullptr;
  AvailFn numa_available = nullptr;
  ToNodeFn numa_tonode_memory = nullptr;
  bool available = false;

  LibNumaApi() noexcept {
    handle = dlopen("libnuma.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) return;
    numa_available = LoadFnSym<AvailFn>(handle, "numa_available");
    numa_tonode_memory = LoadFnSym<ToNodeFn>(handle, "numa_tonode_memory");
    available =
        (numa_available && numa_tonode_memory && numa_available() >= 0);
  }
};

bool TryBindNumaNode(void* ptr, size_t nbytes, int numa_node) noexcept {
  if (!ptr || nbytes == 0 || numa_node < 0) return false;
  static const LibNumaApi api;
  if (!api.available) return false;
  api.numa_tonode_memory(ptr, nbytes, numa_node);
  return true;
}

}  // namespace

// ==================== NumaMirror ====================

Status NumaMirror::Create(size_t nbytes, int numa_node, const std::string& name,
                          const void* populate_data, size_t populate_len,
                          std::unique_ptr<NumaMirror>* out) {
  if (!out || nbytes == 0 || populate_len > nbytes ||
      (populate_len > 0 && !populate_data)) {
    return Status::InvalidArg("NumaMirror::Create invalid arguments");
  }
  int fd = -1;
  Status st = CreateLinuxMemfd(name, &fd);
  if (!st.ok()) return st;
  if (::ftruncate(fd, static_cast<off_t>(nbytes)) != 0) {
    const int err = errno;
    ::close(fd);
    return Status::Runtime(std::string("ftruncate(memfd) failed: ") +
                           std::strerror(err));
  }
  void* addr = ::mmap(nullptr, nbytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (addr == MAP_FAILED) {
    const int err = errno;
    ::close(fd);
    return Status::Runtime(std::string("mmap(memfd) failed: ") +
                           std::strerror(err));
  }
  struct stat st_buf = {};
  if (::fstat(fd, &st_buf) != 0) {
    const int err = errno;
    ::munmap(addr, nbytes);
    ::close(fd);
    return Status::Runtime(std::string("fstat(memfd) failed: ") +
                           std::strerror(err));
  }

  std::unique_ptr<NumaMirror> m(new NumaMirror());
  m->fd_ = fd;
  m->addr_ = addr;
  m->nbytes_ = nbytes;
  m->inode_ = static_cast<uint64_t>(st_buf.st_ino);
  m->numa_node_ = numa_node;
  m->numa_bound_ = TryBindNumaNode(addr, nbytes, numa_node);

  auto* bytes = static_cast<volatile uint8_t*>(addr);
  for (size_t off = 0; off < nbytes; off += kPrefaultStride) bytes[off] = 0;
  if (populate_data && populate_len > 0) {
    std::memcpy(addr, populate_data, populate_len);
  }
  *out = std::move(m);
  return Status::Ok();
}

Status NumaMirror::AttachProcFd(int leader_pid, int leader_fd, size_t nbytes,
                                int numa_node,
                                std::unique_ptr<NumaMirror>* out) {
  if (!out || nbytes == 0 || leader_pid <= 0 || leader_fd < 0) {
    return Status::InvalidArg("NumaMirror::AttachProcFd invalid arguments");
  }
  const std::string path =
      "/proc/" + std::to_string(leader_pid) + "/fd/" + std::to_string(leader_fd);
  const int fd = ::open(path.c_str(), O_RDWR);
  if (fd < 0) {
    return Status::Runtime("open(" + path + ") failed: " + std::strerror(errno));
  }
  struct stat st_buf = {};
  if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < 0 ||
      static_cast<uint64_t>(st_buf.st_size) < static_cast<uint64_t>(nbytes)) {
    ::close(fd);
    return Status::Runtime("backing memfd size smaller than requested nbytes");
  }
  void* addr = ::mmap(nullptr, nbytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (addr == MAP_FAILED) {
    const int err = errno;
    ::close(fd);
    return Status::Runtime("mmap(" + path + ") failed: " + std::strerror(err));
  }
  std::unique_ptr<NumaMirror> m(new NumaMirror());
  m->fd_ = fd;
  m->addr_ = addr;
  m->nbytes_ = nbytes;
  m->inode_ = static_cast<uint64_t>(st_buf.st_ino);
  m->numa_node_ = numa_node;
  *out = std::move(m);
  return Status::Ok();
}

NumaMirror::~NumaMirror() noexcept { Close(); }

MirrorInfo NumaMirror::Info() const noexcept {
  return MirrorInfo{reinterpret_cast<uint64_t>(addr_), nbytes_, fd_,
                    numa_node_, inode_, numa_bound_, pinned_};
}

Status NumaMirror::Write(size_t offset, const void* src, size_t len) {
  if (!addr_) return Status::Runtime("NumaMirror is closed");
  if (offset > nbytes_ || len > nbytes_ - offset || (len > 0 && !src)) {
    return Status::InvalidArg("NumaMirror::Write out of bounds");
  }
  if (len > 0) std::memcpy(static_cast<uint8_t*>(addr_) + offset, src, len);
  return Status::Ok();
}

Status NumaMirror::Read(size_t offset, void* dst, size_t len) const {
  if (!addr_) return Status::Runtime("NumaMirror is closed");
  if (offset > nbytes_ || len > nbytes_ - offset || (len > 0 && !dst)) {
    return Status::InvalidArg("NumaMirror::Read out of bounds");
  }
  if (len > 0) std::memcpy(dst, static_cast<const uint8_t*>(addr_) + offset, len);
  return Status::Ok();
}

Status NumaMirror::PinCuda(bool simulated) {
  if (!addr_) return Status::Runtime("NumaMirror is closed");
  if (cuda_pinned_) return Status::Ok();
  if (simulated) {
    pinned_ = true;
    return Status::Ok();
  }
  Status st = HostCudaPinner::Instance().RegisterHost(addr_, nbytes_);
  if (!st.ok()) return st;
  cuda_pinned_ = true;
  pinned_ = true;
  return Status::Ok();
}

void NumaMirror::UnpinCuda() noexcept {
  if (cuda_pinned_ && addr_) {
    (void)HostCudaPinner::Instance().UnregisterHost(addr_);
    cuda_pinned_ = false;
  }
  pinned_ = false;
}

Status NumaMirror::StreamH2dGbps(uint64_t dst_dev_ptr, size_t dst_nbytes,
                                 size_t chunk_bytes, void* cuda_stream,
                                 double* out_gbps) {
  if (!addr_) return Status::Runtime("NumaMirror is closed");
  if (!cuda_pinned_) {
    Status st = PinCuda(false);
    if (!st.ok()) return st;
  }
  return HostCudaPinner::Instance().StreamH2dChunksGbps(
      dst_dev_ptr, addr_, std::min(nbytes_, dst_nbytes), chunk_bytes,
      cuda_stream, out_gbps);
}

void NumaMirror::Close() noexcept {
  UnpinCuda();
  if (addr_) {
    ::munmap(addr_, nbytes_);
    addr_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

// ==================== H2dLock ====================

H2dLock::H2dLock(std::unordered_map<int, int> gpu_to_group,
                 int max_concurrent_per_half, std::string lock_dir)
    : gpu_to_group_(std::move(gpu_to_group)),
      max_concurrent_(std::max(1, max_concurrent_per_half)),
      lock_dir_(std::move(lock_dir)) {
  for (const auto& [gpu, gid] : gpu_to_group_) {
    (void)gpu;
    active_threads_[gid] = 0;
  }
}

int H2dLock::GroupOf(int gpu_id) const noexcept {
  auto it = gpu_to_group_.find(gpu_id);
  return (it != gpu_to_group_.end()) ? it->second : -1;
}

Status H2dLock::AcquireThread(int gpu_id) {
  const int gid = GroupOf(gpu_id);
  if (gid < 0) return Status::InvalidArg("unmapped gpu_id in H2dLock");
  std::unique_lock<std::mutex> lock(mu_);
  cv_.wait(lock, [&] { return active_threads_[gid] < max_concurrent_; });
  ++active_threads_[gid];
  return Status::Ok();
}

void H2dLock::ReleaseThread(int gpu_id) {
  const int gid = GroupOf(gpu_id);
  if (gid < 0) return;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (active_threads_[gid] > 0) --active_threads_[gid];
  }
  cv_.notify_all();
}

Status H2dLock::AcquireFlock(int gpu_id, int* out_fd, int* out_group_id) {
  if (!out_fd) return Status::InvalidArg("null out_fd");
  const int gid = GroupOf(gpu_id);
  if (gid < 0) return Status::InvalidArg("unmapped gpu_id in H2dLock");
  if (out_group_id) *out_group_id = gid;
  std::error_code ec;
  std::filesystem::create_directories(lock_dir_, ec);
  const std::string path = lock_dir_ + "/pcie_half_" + std::to_string(gid) + ".lock";
  const int fd = ::open(path.c_str(), O_CREAT | O_RDWR, 0666);
  if (fd < 0) {
    return Status::Runtime("open(" + path + ") failed: " + std::strerror(errno));
  }
  while (::flock(fd, LOCK_EX) != 0) {
    if (errno == EINTR) continue;
    const int err = errno;
    ::close(fd);
    return Status::Runtime("flock(" + path + ") failed: " + std::strerror(err));
  }
  *out_fd = fd;
  return Status::Ok();
}

void H2dLock::ReleaseFlock(int fd) noexcept {
  if (fd >= 0) {
    while (::flock(fd, LOCK_UN) != 0 && errno == EINTR) {
    }
    ::close(fd);
  }
}

}  // namespace crossfade::runtime
