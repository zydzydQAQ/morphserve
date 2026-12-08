// Copyright 2026 Crossfade Authors.
// Unified P2P byte-transport seam (`NcclPeerAdapter`, `TcpPeerAdapter`,
// `InMemoryPeerAdapter`) with zero exceptions and zero `dynamic_cast`.

#ifndef CROSSFADE_RUNTIME_PEER_TRANSPORT_H_
#define CROSSFADE_RUNTIME_PEER_TRANSPORT_H_

#include "status.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace crossfade::runtime {

class PeerTransport {
 public:
  virtual ~PeerTransport() noexcept = default;

  virtual int Rank() const noexcept = 0;
  virtual int WorldSize() const noexcept = 0;

  virtual Status SendBytes(const void* src_ptr, size_t nbytes, int dst_rank,
                           void* cuda_stream, bool sync_stream,
                           double* out_elapsed_ms) = 0;
  virtual Status RecvBytes(void* dst_ptr, size_t nbytes, int src_rank,
                           void* cuda_stream, bool sync_stream,
                           size_t* out_actual_bytes,
                           double* out_elapsed_ms) = 0;

  virtual Status WaitCudaEvent(void*, void*) { return Status::Ok(); }
  virtual Status RecordCudaEvent(void*, void*) { return Status::Ok(); }
  virtual Status SyncTransferStream(void*) { return Status::Ok(); }
  virtual int BoundPort() const noexcept { return -1; }
  virtual Status SetPeerEndpoint(int, const std::string&, int) {
    return Status::InvalidArg("endpoint directory only supported on TCP");
  }
  virtual void Close() noexcept = 0;
};

class NcclPeerAdapter final : public PeerTransport {
 public:
  static constexpr size_t kUniqueIdBytes = 128;

  static Status GenerateUniqueId(const char* hint_lib_path,
                                 uint8_t out_uid_128[kUniqueIdBytes]);
  static Status Create(int rank, int world_size, const uint8_t* uid_128,
                       int device_index, const char* hint_lib_path,
                       std::unique_ptr<PeerTransport>* out);

  ~NcclPeerAdapter() noexcept override;

  int Rank() const noexcept override { return rank_; }
  int WorldSize() const noexcept override { return world_size_; }

  Status SendBytes(const void* src_ptr, size_t nbytes, int dst_rank,
                   void* cuda_stream, bool sync_stream,
                   double* out_elapsed_ms) override;
  Status RecvBytes(void* dst_ptr, size_t nbytes, int src_rank,
                   void* cuda_stream, bool sync_stream,
                   size_t* out_actual_bytes, double* out_elapsed_ms) override;
  Status WaitCudaEvent(void* cu_event, void* cuda_stream) override;
  Status RecordCudaEvent(void* cu_event, void* cuda_stream) override;
  Status SyncTransferStream(void* cuda_stream) override;
  void Close() noexcept override;

 private:
  NcclPeerAdapter(int rank, int world_size, int device_index)
      : rank_(rank), world_size_(world_size), device_index_(device_index) {}

  Status RunP2p(bool is_send, void* ptr, size_t nbytes, int peer_rank,
                void* cuda_stream, bool sync_stream, double* out_ms);
  Status SyncStreamTracked(void* ctx_local, void* eff_stream);

  int rank_ = 0;
  int world_size_ = 1;
  int device_index_ = 0;
  void* primary_ctx_ = nullptr;
  void* transfer_stream_ = nullptr;
  void* nccl_lib_ = nullptr;
  void* comm_ = nullptr;
  int (*nccl_comm_destroy_)(void*) = nullptr;
  int (*nccl_send_)(const void*, size_t, int, int, void*, void*) = nullptr;
  int (*nccl_recv_)(void*, size_t, int, int, void*, void*) = nullptr;

  std::mutex comm_mu_;
  std::condition_variable close_cv_;
  size_t active_syncs_ = 0;  // Guarded by comm_mu_.
  bool closed_ = false;      // Guarded by comm_mu_.
};

class TcpPeerAdapter final : public PeerTransport {
 public:
  static Status Create(int rank, int world_size, std::string bind_host,
                       std::unique_ptr<PeerTransport>* out);
  ~TcpPeerAdapter() noexcept override;

  int Rank() const noexcept override { return rank_; }
  int WorldSize() const noexcept override { return world_size_; }
  int BoundPort() const noexcept override { return bound_port_; }
  Status SetPeerEndpoint(int peer_rank, const std::string& host,
                         int port) override;

  Status SendBytes(const void* src_ptr, size_t nbytes, int dst_rank,
                   void* cuda_stream, bool sync_stream,
                   double* out_elapsed_ms) override;
  Status RecvBytes(void* dst_ptr, size_t nbytes, int src_rank,
                   void* cuda_stream, bool sync_stream,
                   size_t* out_actual_bytes, double* out_elapsed_ms) override;
  void Close() noexcept override;

 private:
  struct InboxQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::vector<uint8_t>> msgs;
  };

  TcpPeerAdapter(int rank, int world_size, std::string bind_host)
      : rank_(rank), world_size_(world_size), bind_host_(std::move(bind_host)) {}

  void AcceptLoop();
  void PeerReaderLoop(int conn_fd);
  Status ConnectPeerLocked(int dst_rank, int* out_sock);

  int rank_ = 0;
  int world_size_ = 1;
  std::string bind_host_;
  int srv_fd_ = -1;
  int bound_port_ = -1;
  std::atomic<bool> closed_{false};
  std::thread accept_thread_;

  std::mutex in_mu_;
  std::vector<int> in_socks_;            // Guarded by in_mu_.
  std::vector<std::thread> readers_;     // Guarded by in_mu_.

  std::mutex dir_mu_;
  std::unordered_map<int, std::pair<std::string, int>> directory_;

  std::unordered_map<int, std::unique_ptr<std::mutex>> out_locks_;
  std::mutex out_socks_mu_;
  std::unordered_map<int, int> out_socks_;  // Guarded by out_socks_mu_.
  std::unordered_map<int, std::unique_ptr<InboxQueue>> inboxes_;
};

class InMemoryPeerBus : public std::enable_shared_from_this<InMemoryPeerBus> {
 public:
  explicit InMemoryPeerBus(int world_size);

  int WorldSize() const noexcept { return world_size_; }
  Status CreateEndpoint(int rank, std::unique_ptr<PeerTransport>* out);
  Status PushMessage(int src_rank, int dst_rank, const void* data,
                     size_t nbytes);
  Status PopMessage(int src_rank, int dst_rank, double timeout_s,
                    std::vector<uint8_t>* out);
  void PutShm(const std::string& name, const void* data, size_t nbytes);
  std::vector<uint8_t> PopShm(const std::string& name);

 private:
  struct PipeQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::vector<uint8_t>> q;
  };

  int world_size_ = 1;
  std::vector<std::unique_ptr<PipeQueue>> pipes_;
  std::mutex shm_mu_;
  std::unordered_map<std::string, std::vector<uint8_t>> shm_blobs_;
};

class InMemoryPeerAdapter final : public PeerTransport {
 public:
  InMemoryPeerAdapter(std::shared_ptr<InMemoryPeerBus> bus, int rank)
      : bus_(std::move(bus)), rank_(rank) {}

  int Rank() const noexcept override { return rank_; }
  int WorldSize() const noexcept override { return bus_->WorldSize(); }

  Status SendBytes(const void* src_ptr, size_t nbytes, int dst_rank,
                   void* cuda_stream, bool sync_stream,
                   double* out_elapsed_ms) override;
  Status RecvBytes(void* dst_ptr, size_t nbytes, int src_rank,
                   void* cuda_stream, bool sync_stream,
                   size_t* out_actual_bytes, double* out_elapsed_ms) override;
  void Close() noexcept override {}

 private:
  std::shared_ptr<InMemoryPeerBus> bus_;
  int rank_ = 0;
};

}  // namespace crossfade::runtime

#endif  // CROSSFADE_RUNTIME_PEER_TRANSPORT_H_
