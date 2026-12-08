// Copyright 2026 Crossfade Authors.
// Three-bucket causal Moore-Hodgson EDF/SRPT per-GPU wait queue scheduler
// with deadline-safe memory-fit bypass and bounded anti-starvation aging.

#ifndef CROSSFADE_CONTROL_GPU_WAIT_QUEUE_H_
#define CROSSFADE_CONTROL_GPU_WAIT_QUEUE_H_

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

namespace crossfade::control {

enum class QueueMode : int {
  kMemorySlack = 0,
  kFcfs = 1,
};

struct QueuePolicy {
  QueueMode mode = QueueMode::kMemorySlack;
  double max_wait_aging_ms = 45000.0;
  int max_bypasses = 5;
};

struct QueueWaiter {
  uint64_t waiter_id = 0;
  double enqueue_ms = 0.0;
  int64_t est_mem_bytes = 0;
  double est_exec_ms = 0.0;
  double slo_deadline_ms = 0.0;
  int op_priority = 1;  // 0 = AR, 1 = DiT
  int bypass_count = 0;
  bool session_slo_intact = true;
  int completed_turns = 0;
};

struct QueueSelection {
  uint64_t waiter_id = 0;
  size_t chosen_index = 0;
  bool reordered = false;
  bool memory_bypass = false;
  bool starvation_promoted = false;
};

struct QueueStats {
  uint64_t dispatches_total = 0;
  uint64_t reorders_total = 0;
  uint64_t memory_bypasses_total = 0;
  uint64_t starvation_promotions_total = 0;
};

class GpuWaitQueue {
 public:
  explicit GpuWaitQueue(QueuePolicy policy = QueuePolicy{}) : policy_(policy) {}

  QueuePolicy Policy() const;
  void SetPolicy(QueuePolicy policy);
  QueueStats Stats() const;
  void ResetStats();

  std::optional<QueueSelection> PeekNext(const std::vector<QueueWaiter>& waiters,
                                         double now_ms,
                                         int64_t live_free_mem_bytes) const;

  // Selects next waiter, removes it from `waiters`, increments `bypass_count`
  // on jumped older waiters, and updates dispatch statistics.
  std::optional<QueueSelection> SelectAndPop(std::vector<QueueWaiter>& waiters,
                                             double now_ms,
                                             int64_t live_free_mem_bytes);

 private:
  std::optional<QueueSelection> PeekNextLocked(
      const std::vector<QueueWaiter>& waiters, double now_ms,
      int64_t live_free_mem_bytes) const;

  mutable std::mutex mu_;
  QueuePolicy policy_;   // Guarded by mu_.
  QueueStats stats_{};   // Guarded by mu_.
};

}  // namespace crossfade::control

#endif  // CROSSFADE_CONTROL_GPU_WAIT_QUEUE_H_
