// Copyright 2026 Crossfade Authors.

#include "peer_transport.h"

#include "cuda_driver.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace crossfade::runtime {

namespace {

struct RawNcclUniqueId {
  char internal[128];
};

Status OpenLibNccl(const char* hint_path, void** out_handle) {
  static std::mutex mu;
  static void* cached = nullptr;
  std::lock_guard<std::mutex> lock(mu);
  if (cached) {
    *out_handle = cached;
    return Status::Ok();
  }
  if (hint_path && hint_path[0] != '\0') {
    if (void* h = dlopen(hint_path, RTLD_LAZY | RTLD_LOCAL)) {
      cached = h;
      *out_handle = h;
      return Status::Ok();
    }
  }
  if (const char* env_path = std::getenv("CROSSFADE_NCCL_LIB");
      env_path && env_path[0] != '\0') {
    if (void* h = dlopen(env_path, RTLD_LAZY | RTLD_LOCAL)) {
      cached = h;
      *out_handle = h;
      return Status::Ok();
    }
  }
  for (const char* cand : {
           "libnccl.so.2",
           "libnccl.so",
           "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2",
           "/usr/local/lib/python3.11/dist-packages/nvidia/nccl/lib/libnccl.so.2",
           "/usr/local/lib/python3.10/dist-packages/nvidia/nccl/lib/libnccl.so.2",
       }) {
    if (void* h = dlopen(cand, RTLD_LAZY | RTLD_LOCAL)) {
      cached = h;
      *out_handle = h;
      return Status::Ok();
    }
  }
  const char* err = dlerror();
  return Status::Runtime(std::string("dlopen libnccl.so.2 failed: ") +
                         (err ? err : "not found"));
}

bool SendAllExact(int fd, const void* buf, size_t len) noexcept {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t sent = 0;
  while (sent < len) {
    const ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool RecvAllExact(int fd, void* buf, size_t len) noexcept {
  auto* p = static_cast<uint8_t*>(buf);
  size_t got = 0;
  while (got < len) {
    const ssize_t n = ::recv(fd, p + got, len - got, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    got += static_cast<size_t>(n);
  }
  return true;
}

uint64_t HostToBe64(uint64_t x) noexcept {
  uint64_t out = 0;
  auto* b = reinterpret_cast<uint8_t*>(&out);
  for (int i = 7; i >= 0; --i) {
    b[i] = static_cast<uint8_t>(x & 0xFFU);
    x >>= 8U;
  }
  return out;
}

uint64_t Be64ToHost(uint64_t net) noexcept {
  const auto* b = reinterpret_cast<const uint8_t*>(&net);
  uint64_t out = 0;
  for (int i = 0; i < 8; ++i) out = (out << 8U) | static_cast<uint64_t>(b[i]);
  return out;
}

template <typename Fn>
Fn LoadNcclSym(void* handle, const char* name) noexcept {
  void* sym = dlsym(handle, name);
  Fn fn = nullptr;
  if (sym) {
    static_assert(sizeof(Fn) == sizeof(void*),
                  "POSIX dlsym requires function pointer size == void*");
    std::memcpy(&fn, &sym, sizeof(fn));
  }
  return fn;
}

}  // namespace

// ==================== NcclPeerAdapter ====================

Status NcclPeerAdapter::GenerateUniqueId(
    const char* hint_lib_path, uint8_t out_uid_128[kUniqueIdBytes]) {
  if (!out_uid_128) return Status::InvalidArg("null out_uid_128");
  void* lib = nullptr;
  Status st = OpenLibNccl(hint_lib_path, &lib);
  if (!st.ok()) return st;
  using GetUidFn = int (*)(RawNcclUniqueId*);
  const GetUidFn fn = LoadNcclSym<GetUidFn>(lib, "ncclGetUniqueId");
  if (!fn) return Status::Runtime("missing ncclGetUniqueId symbol");
  RawNcclUniqueId uid = {};
  const int rc = fn(&uid);
  if (rc != 0) {
    return Status::Runtime("ncclGetUniqueId failed: rc=" + std::to_string(rc));
  }
  std::memcpy(out_uid_128, uid.internal, kUniqueIdBytes);
  return Status::Ok();
}

Status NcclPeerAdapter::Create(int rank, int world_size, const uint8_t* uid_128,
                               int device_index, const char* hint_lib_path,
                               std::unique_ptr<PeerTransport>* out) {
  if (!out || !uid_128 || world_size <= 0 || rank < 0 || rank >= world_size) {
    return Status::InvalidArg("NcclPeerAdapter invalid arguments");
  }
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  st = drv->Check(drv->cuInit(0), "cuInit");
  if (!st.ok()) return st;
  CUdevice dev = 0;
  st = drv->Check(drv->cuDeviceGet(&dev, device_index), "cuDeviceGet");
  if (!st.ok()) return st;
  CUcontext ctx = nullptr;
  st = drv->Check(drv->cuDevicePrimaryCtxRetain(&ctx, dev),
                  "cuDevicePrimaryCtxRetain");
  if (!st.ok()) return st;

  std::unique_ptr<NcclPeerAdapter> adapter(
      new NcclPeerAdapter(rank, world_size, device_index));
  adapter->primary_ctx_ = ctx;

  st = drv->Check(drv->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
  if (!st.ok()) return st;
  CUstream stream = nullptr;
  st = drv->Check(drv->cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING),
                  "cuStreamCreate");
  if (!st.ok()) return st;
  adapter->transfer_stream_ = stream;

  st = OpenLibNccl(hint_lib_path, &adapter->nccl_lib_);
  if (!st.ok()) return st;
  using InitRankFn = int (*)(void**, int, RawNcclUniqueId, int);
  using CommDestroyFn = int (*)(void*);
  using SendFn = int (*)(const void*, size_t, int, int, void*, void*);
  using RecvFn = int (*)(void*, size_t, int, int, void*, void*);
  const InitRankFn init_fn = LoadNcclSym<InitRankFn>(adapter->nccl_lib_, "ncclCommInitRank");
  adapter->nccl_comm_destroy_ = LoadNcclSym<CommDestroyFn>(adapter->nccl_lib_, "ncclCommDestroy");
  adapter->nccl_send_ = LoadNcclSym<SendFn>(adapter->nccl_lib_, "ncclSend");
  adapter->nccl_recv_ = LoadNcclSym<RecvFn>(adapter->nccl_lib_, "ncclRecv");
  if (!init_fn || !adapter->nccl_comm_destroy_ || !adapter->nccl_send_ ||
      !adapter->nccl_recv_) {
    return Status::Runtime("missing required NCCL symbols");
  }
  RawNcclUniqueId raw_uid = {};
  std::memcpy(raw_uid.internal, uid_128, kUniqueIdBytes);
  const int rc = init_fn(&adapter->comm_, world_size, raw_uid, rank);
  if (rc != 0) {
    return Status::Runtime("ncclCommInitRank failed: rc=" + std::to_string(rc));
  }
  *out = std::move(adapter);
  return Status::Ok();
}

NcclPeerAdapter::~NcclPeerAdapter() noexcept { Close(); }

Status NcclPeerAdapter::SyncStreamTracked(void* ctx_local, void* eff_stream) {
  struct Guard {
    NcclPeerAdapter* self;
    ~Guard() noexcept {
      std::lock_guard<std::mutex> lk(self->comm_mu_);
      if (self->active_syncs_ > 0) --self->active_syncs_;
      if (self->active_syncs_ == 0) self->close_cv_.notify_all();
    }
  } guard{this};

  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  st = drv->Check(drv->cuCtxSetCurrent(reinterpret_cast<CUcontext>(ctx_local)),
                  "nccl sync ctx");
  if (!st.ok()) return st;
  return drv->Check(
      drv->cuStreamSynchronize(reinterpret_cast<CUstream>(eff_stream)),
      "nccl sync stream");
}

Status NcclPeerAdapter::RunP2p(bool is_send, void* ptr, size_t nbytes,
                               int peer_rank, void* cuda_stream,
                               bool sync_stream, double* out_ms) {
  if (peer_rank < 0 || peer_rank >= world_size_ || peer_rank == rank_) {
    return Status::InvalidArg("NcclPeerAdapter invalid peer rank");
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (nbytes > 0) {
    if (!ptr) return Status::InvalidArg("NcclPeerAdapter null buffer");
    Status st;
    CudaDriver* drv = CudaDriver::Get(&st);
    if (!drv) return st;
    void* ctx_local = nullptr;
    void* eff_stream = nullptr;
    {
      std::lock_guard<std::mutex> lock(comm_mu_);
      if (closed_ || !comm_ || !primary_ctx_) {
        return Status::Runtime("NcclPeerAdapter is closed");
      }
      ctx_local = primary_ctx_;
      eff_stream = cuda_stream ? cuda_stream : transfer_stream_;
      if (!eff_stream) return Status::Runtime("no active NCCL transfer stream");
      st = drv->Check(drv->cuCtxSetCurrent(reinterpret_cast<CUcontext>(ctx_local)),
                      "nccl ctx");
      if (!st.ok()) return st;
      const int rc =
          is_send ? nccl_send_(ptr, nbytes, /*ncclInt8=*/0, peer_rank, comm_,
                               eff_stream)
                  : nccl_recv_(ptr, nbytes, /*ncclInt8=*/0, peer_rank, comm_,
                               eff_stream);
      if (rc != 0) {
        return Status::Runtime(
            std::string(is_send ? "ncclSend" : "ncclRecv") +
            " failed: rc=" + std::to_string(rc));
      }
      if (sync_stream) ++active_syncs_;
    }
    if (sync_stream) {
      st = SyncStreamTracked(ctx_local, eff_stream);
      if (!st.ok()) return st;
    }
  }
  if (out_ms) {
    *out_ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
  }
  return Status::Ok();
}

Status NcclPeerAdapter::SendBytes(const void* src_ptr, size_t nbytes,
                                  int dst_rank, void* cuda_stream,
                                  bool sync_stream, double* out_elapsed_ms) {
  return RunP2p(true, const_cast<void*>(src_ptr), nbytes, dst_rank, cuda_stream,
                sync_stream, out_elapsed_ms);
}

Status NcclPeerAdapter::RecvBytes(void* dst_ptr, size_t nbytes, int src_rank,
                                  void* cuda_stream, bool sync_stream,
                                  size_t* out_actual_bytes,
                                  double* out_elapsed_ms) {
  Status st = RunP2p(false, dst_ptr, nbytes, src_rank, cuda_stream, sync_stream,
                     out_elapsed_ms);
  if (st.ok() && out_actual_bytes) *out_actual_bytes = nbytes;
  return st;
}

Status NcclPeerAdapter::WaitCudaEvent(void* cu_event, void* cuda_stream) {
  if (!cu_event) return Status::Ok();
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  std::lock_guard<std::mutex> lock(comm_mu_);
  if (closed_ || !comm_ || !primary_ctx_) return Status::Runtime("closed");
  void* eff = cuda_stream ? cuda_stream : transfer_stream_;
  if (!eff) return Status::Runtime("no transfer stream");
  st = drv->Check(drv->cuCtxSetCurrent(reinterpret_cast<CUcontext>(primary_ctx_)),
                  "wait event ctx");
  if (!st.ok()) return st;
  return drv->Check(drv->cuStreamWaitEvent(reinterpret_cast<CUstream>(eff),
                                           reinterpret_cast<CUevent>(cu_event), 0),
                    "cuStreamWaitEvent");
}

Status NcclPeerAdapter::RecordCudaEvent(void* cu_event, void* cuda_stream) {
  if (!cu_event) return Status::Ok();
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  std::lock_guard<std::mutex> lock(comm_mu_);
  if (closed_ || !comm_ || !primary_ctx_) return Status::Runtime("closed");
  void* eff = cuda_stream ? cuda_stream : transfer_stream_;
  if (!eff) return Status::Runtime("no transfer stream");
  st = drv->Check(drv->cuCtxSetCurrent(reinterpret_cast<CUcontext>(primary_ctx_)),
                  "record event ctx");
  if (!st.ok()) return st;
  return drv->Check(drv->cuEventRecord(reinterpret_cast<CUevent>(cu_event),
                                       reinterpret_cast<CUstream>(eff)),
                    "cuEventRecord");
}

Status NcclPeerAdapter::SyncTransferStream(void* cuda_stream) {
  void* ctx_local = nullptr;
  void* eff = nullptr;
  {
    std::lock_guard<std::mutex> lock(comm_mu_);
    if (closed_ || !comm_ || !primary_ctx_) return Status::Runtime("closed");
    ctx_local = primary_ctx_;
    eff = cuda_stream ? cuda_stream : transfer_stream_;
    if (!eff) return Status::Runtime("no transfer stream");
    ++active_syncs_;
  }
  return SyncStreamTracked(ctx_local, eff);
}

void NcclPeerAdapter::Close() noexcept {
  std::unique_lock<std::mutex> lock(comm_mu_);
  closed_ = true;
  close_cv_.wait(lock, [&] { return active_syncs_ == 0; });
  if (CudaDriver* drv = CudaDriver::Get()) {
    CUcontext prev = nullptr;
    const bool got_prev = (drv->cuCtxGetCurrent(&prev) == CUDA_SUCCESS);
    bool switched = false;
    if (primary_ctx_) {
      auto target = reinterpret_cast<CUcontext>(primary_ctx_);
      if (!got_prev || prev != target) {
        switched = (drv->cuCtxSetCurrent(target) == CUDA_SUCCESS);
      }
    }
    if (transfer_stream_) {
      drv->cuStreamSynchronize(reinterpret_cast<CUstream>(transfer_stream_));
    }
    if (comm_ && nccl_comm_destroy_) {
      nccl_comm_destroy_(comm_);
      comm_ = nullptr;
    }
    if (transfer_stream_) {
      drv->cuStreamDestroy(reinterpret_cast<CUstream>(transfer_stream_));
      transfer_stream_ = nullptr;
    }
    if (got_prev &&
        (switched || prev == reinterpret_cast<CUcontext>(primary_ctx_))) {
      drv->cuCtxSetCurrent(
          (prev == reinterpret_cast<CUcontext>(primary_ctx_)) ? nullptr : prev);
    }
    if (primary_ctx_) {
      CUdevice dev = 0;
      if (drv->cuDeviceGet(&dev, device_index_) == CUDA_SUCCESS) {
        drv->cuDevicePrimaryCtxRelease(dev);
      }
      primary_ctx_ = nullptr;
    }
  }
  nccl_lib_ = nullptr;
}

// ==================== TcpPeerAdapter ====================

Status TcpPeerAdapter::Create(int rank, int world_size, std::string bind_host,
                              std::unique_ptr<PeerTransport>* out) {
  if (!out || world_size <= 0 || rank < 0 || rank >= world_size) {
    return Status::InvalidArg("TcpPeerAdapter invalid rank/world_size");
  }
  std::unique_ptr<TcpPeerAdapter> tcp(
      new TcpPeerAdapter(rank, world_size, std::move(bind_host)));
  for (int r = 0; r < world_size; ++r) {
    if (r != rank) {
      tcp->out_locks_[r] = std::make_unique<std::mutex>();
      tcp->inboxes_[r] = std::make_unique<InboxQueue>();
    }
  }
  tcp->srv_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (tcp->srv_fd_ < 0) {
    return Status::Runtime(std::string("socket() failed: ") + std::strerror(errno));
  }
  int one = 1;
  ::setsockopt(tcp->srv_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr = {};
  addr.sin_family = AF_INET;
  if (::inet_pton(AF_INET, tcp->bind_host_.c_str(), &addr.sin_addr) != 1) {
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  }
  addr.sin_port = 0;
  if (::bind(tcp->srv_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(tcp->srv_fd_, std::max(16, world_size * 2)) != 0) {
    const int err = errno;
    ::close(tcp->srv_fd_);
    tcp->srv_fd_ = -1;
    return Status::Runtime(std::string("TCP bind/listen failed: ") +
                           std::strerror(err));
  }
  socklen_t slen = sizeof(addr);
  ::getsockname(tcp->srv_fd_, reinterpret_cast<sockaddr*>(&addr), &slen);
  tcp->bound_port_ = ntohs(addr.sin_port);
  tcp->accept_thread_ = std::thread(&TcpPeerAdapter::AcceptLoop, tcp.get());
  *out = std::move(tcp);
  return Status::Ok();
}

TcpPeerAdapter::~TcpPeerAdapter() noexcept { Close(); }

Status TcpPeerAdapter::SetPeerEndpoint(int peer_rank, const std::string& host,
                                       int port) {
  if (peer_rank < 0 || peer_rank >= world_size_ || peer_rank == rank_ ||
      port <= 0) {
    return Status::InvalidArg("TcpPeerAdapter::SetPeerEndpoint invalid args");
  }
  std::lock_guard<std::mutex> lock(dir_mu_);
  directory_[peer_rank] = {host, port};
  return Status::Ok();
}

void TcpPeerAdapter::AcceptLoop() {
  while (!closed_.load(std::memory_order_acquire)) {
    sockaddr_in cli = {};
    socklen_t clen = sizeof(cli);
    const int cfd = ::accept(srv_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
    if (cfd < 0) {
      if (errno == EINTR && !closed_.load(std::memory_order_acquire)) continue;
      break;
    }
    int one = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::lock_guard<std::mutex> lock(in_mu_);
    if (closed_.load(std::memory_order_acquire)) {
      ::close(cfd);
      break;
    }
    in_socks_.push_back(cfd);
    readers_.emplace_back(&TcpPeerAdapter::PeerReaderLoop, this, cfd);
  }
}

void TcpPeerAdapter::PeerReaderLoop(int conn_fd) {
  constexpr uint64_t kMaxFrameBytes = 4ULL << 30;
  uint32_t net_src = 0;
  if (!RecvAllExact(conn_fd, &net_src, sizeof(net_src))) return;
  auto it = inboxes_.find(static_cast<int>(ntohl(net_src)));
  if (it == inboxes_.end()) return;
  InboxQueue& inbox = *it->second;
  while (!closed_.load(std::memory_order_acquire)) {
    uint64_t net_len = 0;
    if (!RecvAllExact(conn_fd, &net_len, sizeof(net_len))) break;
    const uint64_t raw_len = Be64ToHost(net_len);
    if (raw_len > kMaxFrameBytes) break;
    const size_t nbytes = static_cast<size_t>(raw_len);
    std::vector<uint8_t> buf(nbytes);
    if (nbytes > 0 && !RecvAllExact(conn_fd, buf.data(), nbytes)) break;
    {
      std::lock_guard<std::mutex> lock(inbox.mu);
      inbox.msgs.push_back(std::move(buf));
    }
    inbox.cv.notify_one();
  }
}

Status TcpPeerAdapter::ConnectPeerLocked(int dst_rank, int* out_sock) {
  std::pair<std::string, int> target;
  {
    std::lock_guard<std::mutex> dlock(dir_mu_);
    auto dit = directory_.find(dst_rank);
    if (dit == directory_.end()) {
      return Status::Runtime("TCP directory missing peer rank");
    }
    target = dit->second;
  }
  const int sock = ::socket(AF_INET, SOCK_STREAM, 0);
  if (sock < 0) {
    return Status::Runtime(std::string("connect socket() failed: ") +
                           std::strerror(errno));
  }
  int one = 1;
  ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  sockaddr_in addr = {};
  addr.sin_family = AF_INET;
  if (::inet_pton(AF_INET, target.first.c_str(), &addr.sin_addr) != 1) {
    ::close(sock);
    return Status::InvalidArg("invalid IPv4 host: " + target.first);
  }
  addr.sin_port = htons(static_cast<uint16_t>(target.second));
  int connect_err = 0;
  if (::connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    connect_err = errno;
    while (connect_err == EINTR || connect_err == EINPROGRESS ||
           connect_err == EALREADY) {
      if (closed_.load(std::memory_order_acquire)) {
        ::close(sock);
        return Status::Runtime("TcpPeerAdapter closed during connect");
      }
      pollfd pfd{sock, POLLOUT, 0};
      const int prc = ::poll(&pfd, 1, 100);
      if (prc < 0) {
        if (errno == EINTR) continue;
        connect_err = errno;
        break;
      }
      if (prc == 0) continue;
      int so_err = 0;
      socklen_t so_len = sizeof(so_err);
      connect_err =
          (::getsockopt(sock, SOL_SOCKET, SO_ERROR, &so_err, &so_len) == 0)
              ? so_err
              : errno;
      break;
    }
  }
  if (connect_err != 0 && connect_err != EISCONN) {
    ::close(sock);
    return Status::Runtime(std::string("TCP connect() failed: ") +
                           std::strerror(connect_err));
  }
  const uint32_t net_rank = htonl(static_cast<uint32_t>(rank_));
  if (!SendAllExact(sock, &net_rank, sizeof(net_rank))) {
    ::close(sock);
    return Status::Runtime("TCP handshake send failed");
  }
  *out_sock = sock;
  return Status::Ok();
}

Status TcpPeerAdapter::SendBytes(const void* src_ptr, size_t nbytes,
                                 int dst_rank, void*, bool,
                                 double* out_elapsed_ms) {
  if (nbytes > 0 && !src_ptr) return Status::InvalidArg("null src_ptr");
  if (closed_.load(std::memory_order_acquire)) return Status::Runtime("closed");
  auto lock_it = out_locks_.find(dst_rank);
  if (lock_it == out_locks_.end()) return Status::InvalidArg("invalid dst_rank");

  const auto t0 = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(*lock_it->second);
  if (closed_.load(std::memory_order_acquire)) return Status::Runtime("closed");
  int sock = -1;
  {
    std::lock_guard<std::mutex> sm(out_socks_mu_);
    auto sit = out_socks_.find(dst_rank);
    if (sit != out_socks_.end()) sock = sit->second;
  }
  if (sock < 0) {
    Status st = ConnectPeerLocked(dst_rank, &sock);
    if (!st.ok()) return st;
    std::lock_guard<std::mutex> sm(out_socks_mu_);
    out_socks_[dst_rank] = sock;
  }
  const uint64_t net_len = HostToBe64(static_cast<uint64_t>(nbytes));
  if (!SendAllExact(sock, &net_len, sizeof(net_len)) ||
      (nbytes > 0 && !SendAllExact(sock, src_ptr, nbytes))) {
    ::shutdown(sock, SHUT_RDWR);
    ::close(sock);
    std::lock_guard<std::mutex> sm(out_socks_mu_);
    out_socks_.erase(dst_rank);
    return Status::Runtime("TCP frame send failed");
  }
  if (out_elapsed_ms) {
    *out_elapsed_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
  }
  return Status::Ok();
}

Status TcpPeerAdapter::RecvBytes(void* dst_ptr, size_t nbytes, int src_rank,
                                 void*, bool, size_t* out_actual_bytes,
                                 double* out_elapsed_ms) {
  auto it = inboxes_.find(src_rank);
  if (it == inboxes_.end()) return Status::InvalidArg("invalid src_rank");
  const auto t0 = std::chrono::steady_clock::now();
  InboxQueue& inbox = *it->second;
  std::vector<uint8_t> msg;
  {
    std::unique_lock<std::mutex> lock(inbox.mu);
    if (!inbox.cv.wait_for(lock, std::chrono::seconds(60), [&] {
          return !inbox.msgs.empty() || closed_.load(std::memory_order_acquire);
        })) {
      return Status::Runtime("TcpPeerAdapter::RecvBytes timed out");
    }
    if (inbox.msgs.empty()) return Status::Runtime("TcpPeerAdapter closed");
    msg = std::move(inbox.msgs.front());
    inbox.msgs.pop_front();
  }
  const size_t copy_len = std::min(nbytes, msg.size());
  if (copy_len > 0 && dst_ptr) std::memcpy(dst_ptr, msg.data(), copy_len);
  if (out_actual_bytes) *out_actual_bytes = copy_len;
  if (out_elapsed_ms) {
    *out_elapsed_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
  }
  return Status::Ok();
}

void TcpPeerAdapter::Close() noexcept {
  if (closed_.exchange(true, std::memory_order_acq_rel)) return;
  if (srv_fd_ >= 0) ::shutdown(srv_fd_, SHUT_RDWR);
  {
    std::lock_guard<std::mutex> lock(in_mu_);
    for (int fd : in_socks_) {
      if (fd >= 0) ::shutdown(fd, SHUT_RDWR);
    }
  }
  for (auto& [r, q] : inboxes_) {
    (void)r;
    {
      std::lock_guard<std::mutex> ilock(q->mu);
    }
    q->cv.notify_all();
  }
  if (accept_thread_.joinable()) accept_thread_.join();
  std::vector<std::thread> readers;
  std::vector<int> fds;
  {
    std::lock_guard<std::mutex> lock(in_mu_);
    for (int fd : in_socks_) {
      if (fd >= 0) ::shutdown(fd, SHUT_RDWR);
    }
    readers.swap(readers_);
    fds.swap(in_socks_);
  }
  for (auto& t : readers) {
    if (t.joinable()) t.join();
  }
  if (srv_fd_ >= 0) {
    ::close(srv_fd_);
    srv_fd_ = -1;
  }
  for (int fd : fds) {
    if (fd >= 0) ::close(fd);
  }
  for (auto& [rank, mu_ptr] : out_locks_) {
    std::lock_guard<std::mutex> lk(*mu_ptr);
    int fd = -1;
    {
      std::lock_guard<std::mutex> sm(out_socks_mu_);
      auto sit = out_socks_.find(rank);
      if (sit != out_socks_.end()) {
        fd = sit->second;
        out_socks_.erase(sit);
      }
    }
    if (fd >= 0) {
      ::shutdown(fd, SHUT_RDWR);
      ::close(fd);
    }
  }
}

// ==================== InMemoryPeerBus & Adapter ====================

InMemoryPeerBus::InMemoryPeerBus(int world_size)
    : world_size_(std::max(1, world_size)),
      pipes_(static_cast<size_t>(world_size_ * world_size_)) {
  for (auto& p : pipes_) p = std::make_unique<PipeQueue>();
}

Status InMemoryPeerBus::CreateEndpoint(int rank,
                                       std::unique_ptr<PeerTransport>* out) {
  if (!out || rank < 0 || rank >= world_size_) {
    return Status::InvalidArg("invalid InMemoryPeerBus rank");
  }
  *out = std::make_unique<InMemoryPeerAdapter>(shared_from_this(), rank);
  return Status::Ok();
}

Status InMemoryPeerBus::PushMessage(int src_rank, int dst_rank,
                                    const void* data, size_t nbytes) {
  if (src_rank < 0 || src_rank >= world_size_ || dst_rank < 0 ||
      dst_rank >= world_size_ || src_rank == dst_rank) {
    return Status::InvalidArg("invalid InMemoryPeerBus rank pair");
  }
  PipeQueue& pq = *pipes_[static_cast<size_t>(src_rank * world_size_ + dst_rank)];
  std::vector<uint8_t> buf(nbytes);
  if (nbytes > 0 && data) std::memcpy(buf.data(), data, nbytes);
  {
    std::lock_guard<std::mutex> lock(pq.mu);
    pq.q.push_back(std::move(buf));
  }
  pq.cv.notify_one();
  return Status::Ok();
}

Status InMemoryPeerBus::PopMessage(int src_rank, int dst_rank, double timeout_s,
                                   std::vector<uint8_t>* out) {
  if (!out || src_rank < 0 || src_rank >= world_size_ || dst_rank < 0 ||
      dst_rank >= world_size_ || src_rank == dst_rank) {
    return Status::InvalidArg("invalid InMemoryPeerBus rank pair");
  }
  PipeQueue& pq = *pipes_[static_cast<size_t>(src_rank * world_size_ + dst_rank)];
  std::unique_lock<std::mutex> lock(pq.mu);
  if (!pq.cv.wait_for(lock, std::chrono::duration<double>(timeout_s),
                      [&] { return !pq.q.empty(); })) {
    return Status::Runtime("InMemoryPeerBus::PopMessage timed out");
  }
  *out = std::move(pq.q.front());
  pq.q.pop_front();
  return Status::Ok();
}

void InMemoryPeerBus::PutShm(const std::string& name, const void* data,
                             size_t nbytes) {
  std::vector<uint8_t> buf(nbytes);
  if (nbytes > 0 && data) std::memcpy(buf.data(), data, nbytes);
  std::lock_guard<std::mutex> lock(shm_mu_);
  shm_blobs_[name] = std::move(buf);
}

std::vector<uint8_t> InMemoryPeerBus::PopShm(const std::string& name) {
  std::lock_guard<std::mutex> lock(shm_mu_);
  auto it = shm_blobs_.find(name);
  if (it == shm_blobs_.end()) return {};
  std::vector<uint8_t> out = std::move(it->second);
  shm_blobs_.erase(it);
  return out;
}

Status InMemoryPeerAdapter::SendBytes(const void* src_ptr, size_t nbytes,
                                      int dst_rank, void*, bool,
                                      double* out_elapsed_ms) {
  Status st = bus_->PushMessage(rank_, dst_rank, src_ptr, nbytes);
  if (st.ok() && out_elapsed_ms) *out_elapsed_ms = 0.15;
  return st;
}

Status InMemoryPeerAdapter::RecvBytes(void* dst_ptr, size_t nbytes,
                                      int src_rank, void*, bool,
                                      size_t* out_actual_bytes,
                                      double* out_elapsed_ms) {
  std::vector<uint8_t> raw;
  Status st = bus_->PopMessage(src_rank, rank_, 60.0, &raw);
  if (!st.ok()) return st;
  const size_t copy_len = std::min(nbytes, raw.size());
  if (copy_len > 0 && dst_ptr) std::memcpy(dst_ptr, raw.data(), copy_len);
  if (out_actual_bytes) *out_actual_bytes = copy_len;
  if (out_elapsed_ms) *out_elapsed_ms = 0.15;
  return Status::Ok();
}

}  // namespace crossfade::runtime
