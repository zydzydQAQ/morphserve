// Copyright 2026 Crossfade Authors.

#include "gpu_wait_queue.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace crossfade::control {

namespace {

inline double FiniteOr(double v, double fallback) noexcept {
  return std::isfinite(v) ? v : fallback;
}

inline double FiniteNonNeg(double v) noexcept {
  return (std::isfinite(v) && v > 0.0) ? v : 0.0;
}

inline double SafeEnqueueMs(const QueueWaiter& w) noexcept {
  return FiniteOr(w.enqueue_ms, 0.0);
}

inline double SafeDeadlineMs(const QueueWaiter& w) noexcept {
  return (std::isfinite(w.slo_deadline_ms) && w.slo_deadline_ms > 0.0)
             ? w.slo_deadline_ms
             : 0.0;
}

bool IsOlder(const QueueWaiter& a, const QueueWaiter& b) noexcept {
  const double a_enq = SafeEnqueueMs(a);
  const double b_enq = SafeEnqueueMs(b);
  return std::tie(a_enq, a.waiter_id) < std::tie(b_enq, b.waiter_id);
}

size_t FindFifoHead(const std::vector<QueueWaiter>& waiters) noexcept {
  size_t best = 0;
  for (size_t i = 1; i < waiters.size(); ++i) {
    if (IsOlder(waiters[i], waiters[best])) best = i;
  }
  return best;
}

// Exact Moore-Hodgson (1968) algorithm maximizing on-time jobs (1 || sum U_j):
// walk jobs in EDF order; whenever cumulative finish exceeds d_j, evict the
// longest-processing-time job in the selected set (breaking ties against fewer
// completed turns and later arrivals). Returns the earliest-deadline job in the
// resulting maximum-cardinality feasible subset.
size_t SelectMooreHodgson(const std::vector<QueueWaiter>& waiters,
                          const std::vector<size_t>& group, double now_ms) {
  auto edf_key = [&](size_t idx) noexcept {
    const auto& w = waiters[idx];
    const double raw_dl = SafeDeadlineMs(w);
    const double dl =
        (raw_dl > 0.0) ? raw_dl : std::numeric_limits<double>::infinity();
    return std::make_tuple(dl, FiniteNonNeg(w.est_exec_ms), SafeEnqueueMs(w),
                           w.waiter_id);
  };
  std::vector<size_t> order = group;
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return edf_key(a) < edf_key(b); });

  auto evict_key = [&](size_t idx) noexcept {
    const auto& w = waiters[idx];
    return std::make_tuple(FiniteNonNeg(w.est_exec_ms),
                           -std::max(0, w.completed_turns), SafeEnqueueMs(w),
                           w.waiter_id);
  };

  std::vector<size_t> selected;
  selected.reserve(order.size());
  double t_cursor = now_ms;
  for (size_t idx : order) {
    selected.push_back(idx);
    t_cursor += FiniteNonNeg(waiters[idx].est_exec_ms);
    const double dl = SafeDeadlineMs(waiters[idx]);
    if (dl > 0.0 && t_cursor > dl) {
      auto victim = std::max_element(
          selected.begin(), selected.end(),
          [&](size_t a, size_t b) { return evict_key(a) < evict_key(b); });
      t_cursor -= FiniteNonNeg(waiters[*victim].est_exec_ms);
      selected.erase(victim);
    }
  }
  return selected.empty() ? order.front() : selected.front();
}

}  // namespace

QueuePolicy GpuWaitQueue::Policy() const {
  std::lock_guard<std::mutex> lock(mu_);
  return policy_;
}

void GpuWaitQueue::SetPolicy(QueuePolicy policy) {
  std::lock_guard<std::mutex> lock(mu_);
  policy_ = policy;
}

QueueStats GpuWaitQueue::Stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  return stats_;
}

void GpuWaitQueue::ResetStats() {
  std::lock_guard<std::mutex> lock(mu_);
  stats_ = QueueStats{};
}

std::optional<QueueSelection> GpuWaitQueue::PeekNext(
    const std::vector<QueueWaiter>& waiters, double now_ms,
    int64_t live_free_mem_bytes) const {
  std::lock_guard<std::mutex> lock(mu_);
  return PeekNextLocked(waiters, now_ms, live_free_mem_bytes);
}

std::optional<QueueSelection> GpuWaitQueue::PeekNextLocked(
    const std::vector<QueueWaiter>& waiters, double raw_now_ms,
    int64_t live_free_mem_bytes) const {
  if (waiters.empty()) return std::nullopt;

  const double now_ms = FiniteOr(raw_now_ms, 0.0);
  const size_t fifo_idx = FindFifoHead(waiters);

  if (waiters.size() == 1 || policy_.mode == QueueMode::kFcfs) {
    return QueueSelection{waiters[fifo_idx].waiter_id, fifo_idx, false, false,
                          false};
  }

  auto fits_mem = [&](const QueueWaiter& w) noexcept {
    return w.est_mem_bytes <= 0 || w.est_mem_bytes <= live_free_mem_bytes;
  };
  auto is_feasible = [&](const QueueWaiter& w) noexcept {
    const double dl = SafeDeadlineMs(w);
    return dl <= 0.0 || (now_ms + FiniteNonNeg(w.est_exec_ms)) <= dl;
  };
  // Dimensionless self-scaled anti-starvation: overdue time >= own SLO budget
  // (t_now - d_j >= d_j - e_j, equivalently total wait >= 2 * SLO budget).
  auto is_overdue_starving = [&](const QueueWaiter& w) noexcept {
    const double dl = SafeDeadlineMs(w);
    const double enq = SafeEnqueueMs(w);
    if (dl <= enq) return false;
    return (now_ms - dl) >= (dl - enq);
  };

  // 1. Self-scaled overdue anti-starvation promotion tier.
  std::vector<size_t> promoted;
  for (size_t i = 0; i < waiters.size(); ++i) {
    if (is_overdue_starving(waiters[i])) promoted.push_back(i);
  }
  if (!promoted.empty()) {
    size_t best = promoted.front();
    for (size_t idx : promoted) {
      const auto& a = waiters[idx];
      const auto& b = waiters[best];
      const int a_fit = fits_mem(a) ? 0 : 1;
      const int b_fit = fits_mem(b) ? 0 : 1;
      const double a_enq = SafeEnqueueMs(a);
      const double b_enq = SafeEnqueueMs(b);
      if (std::tie(a.op_priority, a_fit, a_enq, a.waiter_id) <
          std::tie(b.op_priority, b_fit, b_enq, b.waiter_id)) {
        best = idx;
      }
    }
    const bool reordered = (best != fifo_idx);
    const bool mem_bypass =
        reordered && !fits_mem(waiters[fifo_idx]) && fits_mem(waiters[best]);
    return QueueSelection{waiters[best].waiter_id, best, reordered, mem_bypass,
                          true};
  }

  // 2. 0-OOM memory-fit guard + 3-bucket Moore-Hodgson (1968).
  std::vector<size_t> fitting;
  fitting.reserve(waiters.size());
  for (size_t i = 0; i < waiters.size(); ++i) {
    if (fits_mem(waiters[i])) fitting.push_back(i);
  }

  size_t chosen = fifo_idx;
  if (!fitting.empty()) {
    auto bucket_of = [&](const QueueWaiter& w) noexcept {
      return is_feasible(w) ? (w.session_slo_intact ? 0 : 1) : 2;
    };
    int best_prio = std::numeric_limits<int>::max();
    int best_bucket = 3;
    for (size_t idx : fitting) {
      const int b = bucket_of(waiters[idx]);
      if (std::tie(waiters[idx].op_priority, b) <
          std::tie(best_prio, best_bucket)) {
        best_prio = waiters[idx].op_priority;
        best_bucket = b;
      }
    }
    std::vector<size_t> top_group;
    top_group.reserve(fitting.size());
    for (size_t idx : fitting) {
      if (waiters[idx].op_priority == best_prio &&
          bucket_of(waiters[idx]) == best_bucket) {
        top_group.push_back(idx);
      }
    }

    if (best_bucket <= 1) {
      chosen = SelectMooreHodgson(waiters, top_group, now_ms);
    } else {
      // Bucket 2 (already late): drain shortest jobs first, FIFO tie-break.
      auto late_key = [&](size_t idx) noexcept {
        const auto& w = waiters[idx];
        return std::make_tuple(FiniteNonNeg(w.est_exec_ms), SafeEnqueueMs(w),
                               w.waiter_id);
      };
      chosen = *std::min_element(
          top_group.begin(), top_group.end(),
          [&](size_t a, size_t b) { return late_key(a) < late_key(b); });
    }
  } else {
    // Deadlock-free fallback: smallest memory footprint, FIFO tie-break.
    chosen = 0;
    for (size_t i = 1; i < waiters.size(); ++i) {
      const auto& a = waiters[i];
      const auto& b = waiters[chosen];
      const double a_enq = SafeEnqueueMs(a);
      const double b_enq = SafeEnqueueMs(b);
      if (std::tie(a.est_mem_bytes, a_enq, a.waiter_id) <
          std::tie(b.est_mem_bytes, b_enq, b.waiter_id)) {
        chosen = i;
      }
    }
  }

  const bool reordered = (chosen != fifo_idx);
  const bool mem_bypass =
      reordered && !fits_mem(waiters[fifo_idx]) && fits_mem(waiters[chosen]);
  return QueueSelection{waiters[chosen].waiter_id, chosen, reordered,
                        mem_bypass, false};
}

std::optional<QueueSelection> GpuWaitQueue::SelectAndPop(
    std::vector<QueueWaiter>& waiters, double now_ms,
    int64_t live_free_mem_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  auto sel = PeekNextLocked(waiters, now_ms, live_free_mem_bytes);
  if (!sel.has_value()) return std::nullopt;

  waiters.erase(waiters.begin() + static_cast<std::ptrdiff_t>(sel->chosen_index));

  ++stats_.dispatches_total;
  if (sel->reordered) ++stats_.reorders_total;
  if (sel->memory_bypass) ++stats_.memory_bypasses_total;
  if (sel->starvation_promoted) ++stats_.starvation_promotions_total;
  return sel;
}

}  // namespace crossfade::control
